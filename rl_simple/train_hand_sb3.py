"""BC warm start + PPO for *card play*: which hand to play, when to discard.

The shop is held fixed at the scripted teacher (:class:`HeuristicShopper`), so
the only thing that changes between this run and the greedy baseline is who
decides the cards.  The action set is
:func:`~rl_simple.hand_candidates.hand_actions`: one slot the greedy itself
would pick, one proposal per poker hand type (so a lower-scoring hand that
feeds a scaling joker is reachable), and the greedy's discard shortlist.

Warm start: the teacher's choice is a label over those same slots, so BC is a
cross-entropy over masked logits -- 90%+ of decisions are copyable and the run
starts at the teacher's level instead of below it.  ``--bc-teacher greedy``
(the default) copies the baseline the run is graded against;
``--bc-teacher search`` copies :class:`~rl_upgrade.player.SearchPlayer`, which
beats that baseline by ~0.32 mean ante on identical seeds, and which the
candidate set already contains.

    python -m rl_simple.train_hand_sb3 --steps 200000 --out rl_simple/runs/hand_s0
    python -m rl_simple.train_hand_sb3 --steps 200000 --bc-teacher search \
        --out rl_simple/runs/hand_s0_search
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from rl_upgrade.evaluate import TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS
from rl_upgrade.features import NUM_JOKER_IDS
from rl_upgrade.player import GreedyScorePlayer, SearchPlayer
from rl_upgrade.runner import ScriptedAgent, play_run
from rl_upgrade.shopper import HeuristicShopper

from .hand_candidates import MAX_ACTIONS, OBS_DIM, joker_id_columns
from .hand_gym import BalatroHandEnv, greedy_slot, search_slot


class HandObsExtractor(BaseFeaturesExtractor):
    """Numeric observation through the trunk; joker ids through an embedding.

    The same shape as :class:`~rl_upgrade.ppo.ShopPolicyNet`: a raw id is not a
    number an MLP can use (id 146 is not "more" than id 3), so the ~150
    identities cost one lookup instead of 150 nearly-always-zero inputs, and
    the id columns are dropped from the numeric block so nothing is counted
    twice.  ``padding_idx=0`` pins the empty slot to a zero vector.
    """

    def __init__(self, observation_space, features_dim: int = 128,
                 id_emb: int = 8) -> None:
        super().__init__(observation_space, features_dim)
        cols = torch.as_tensor(joker_id_columns(), dtype=torch.long)
        keep = torch.ones(int(observation_space.shape[0]), dtype=torch.bool)
        keep[cols] = False
        self.register_buffer("id_cols", cols, persistent=False)
        self.register_buffer("keep_cols", keep, persistent=False)
        self.id_table = nn.Embedding(NUM_JOKER_IDS, id_emb, padding_idx=0)
        width = int(keep.sum()) + len(cols) * id_emb
        self.trunk = nn.Sequential(
            nn.Linear(width, features_dim), nn.ReLU(),
            nn.Linear(features_dim, features_dim), nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        ids = obs.index_select(1, self.id_cols).long().clamp_(0, NUM_JOKER_IDS - 1)
        emb = self.id_table(ids).flatten(1)
        return self.trunk(torch.cat([obs[:, self.keep_cols], emb], dim=1))


@dataclass
class HandConfig:
    bc_games: int = 60
    bc_epochs: int = 8
    bc_lr: float = 1e-3
    bc_batch: int = 256
    # Which player the warm start copies.  The greedy is the baseline this run
    # is graded against, but lookahead search beats it by ~0.32 mean ante on the
    # same seeds (rl_simple/runs/ab_card_*.json), so search labels aim the BC at
    # a stronger target than the thing the policy is compared to.
    bc_teacher: str = "greedy"
    # The ab_card search-novalue arm's settings: 8 samples, 32 simulations.
    bc_search_samples: int = 8
    bc_search_budget: int = 32
    steps: int = 200_000
    envs: int = 2
    rollout: int = 256
    batch_size: int = 128
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    ent_coef: float = 0.005
    clip_range: float = 0.2
    eval_every: int = 20_000
    eval_games: int = 40
    eval_seed_offset: int = 0
    # restart from <out>/last.zip after a crash instead of redoing the greedy
    # collection and the BC fit; the gate baseline is restored from state.json
    # so a resumed run does not re-accept a worse checkpoint.
    resume: bool = False
    # The gate *picks* the checkpoint, so the reported score has to come from
    # seeds the selection never saw.  Gates stay on VAL and the report defaults
    # to TEST; _final_seeds rejects "val" (the selection slice) and "train"
    # (where the BC demonstrations came from) outright.
    final_seed_set: str = "test"
    final_games: int = 100
    seed: int = 0
    out_dir: str = "rl_simple/runs/hand_sb3"
    # reward, identical to the shop env
    blind_reward: float = 0.15
    boss_bonus: float = 0.10
    hands_left_reward: float = 0.0025
    interest_reward: float = 0.006
    score_progress: float = 0.002
    win_bonus: float = 1.25
    gate_history: list[dict[str, Any]] = field(default_factory=list)


def log(msg: str) -> None:
    print(f"[hand {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Seed split
# ---------------------------------------------------------------------------


def _gate_seeds(cfg: HandConfig) -> list[str]:
    """The slice the gate selects on: VAL only, never the reported pool.

    Asking for more games than VAL holds used to silently shrink the gate to
    ``VAL_SEEDS`` or less, so a run that believed it gated on 120 games was
    really gating on 100 (`--eval-games` above the pool size).
    """
    start = int(cfg.eval_seed_offset)
    count = int(cfg.eval_games)
    if start < 0 or count < 1:
        raise ValueError(f"bad gate slice: offset {start}, games {count}")
    pool = list(VAL_SEEDS)
    if start + count > len(pool):
        raise ValueError(
            f"gate slice VAL[{start}:{start + count}] runs past the VAL seed "
            f"set ({len(pool)} seeds)"
        )
    return pool[start:start + count]


def _final_seeds(cfg: HandConfig) -> list[str]:
    """Seeds for the reported score: the TEST set, and nothing else.

    VAL is the slice the gate selects on and TRAIN is where the BC
    demonstrations were recorded, so neither can score a policy honestly: one
    turns the report into a max-of-gates number, the other measures the warm
    start on data it was cloned from.  TEST is the only pool left.
    """
    if cfg.final_seed_set != "test":
        raise ValueError(
            f"final_seed_set={cfg.final_seed_set!r} is not allowed: the gate "
            "selects on VAL and the BC data came from TRAIN, so only 'test' "
            "gives a score the selection and the cloning never saw"
        )
    if int(cfg.final_games) > len(TEST_SEEDS):
        raise ValueError(
            f"--final-games {cfg.final_games} is more than the "
            f"{cfg.final_seed_set} seed set ({len(TEST_SEEDS)} seeds)"
        )
    return list(TEST_SEEDS[: int(cfg.final_games)])


def _check_seed_split(gate: Sequence[str], final: Sequence[str]) -> None:
    """No seed may both choose a checkpoint and then score it."""
    gate_set, final_set = set(map(str, gate)), set(map(str, final))
    overlap = gate_set & final_set
    if overlap:
        raise ValueError(
            f"{len(overlap)} seed(s) are in both the gate and the report "
            f"({sorted(overlap)[:3]}...): the gate would select on the seeds "
            "it reports"
        )
    train = set(map(str, TRAIN_SEEDS))
    for name, pool in (("gate", gate_set), ("report", final_set)):
        bad = pool & train
        if bad:
            raise ValueError(
                f"{len(bad)} {name} seed(s) are TRAIN seeds, where the BC "
                f"demonstrations came from ({sorted(bad)[:3]}...)"
            )


# ---------------------------------------------------------------------------
# Env / eval
# ---------------------------------------------------------------------------


def make_env(cfg: HandConfig, seeds: Sequence[str], index: int = 0) -> BalatroHandEnv:
    return BalatroHandEnv(
        seeds=seeds,
        seed=cfg.seed + 1013 * index,
        blind_reward=cfg.blind_reward,
        boss_bonus=cfg.boss_bonus,
        hands_left_reward=cfg.hands_left_reward,
        interest_reward=cfg.interest_reward,
        score_progress=cfg.score_progress,
        win_bonus=cfg.win_bonus,
    )


def play_episode(policy: Any, env: BalatroHandEnv) -> tuple[int, dict]:
    """One run; ``policy(obs, mask) -> slot``."""
    obs, info = env.reset()
    done = False
    while not done:
        mask = env.action_masks()
        slot = int(policy(obs, mask))
        obs, _r, term, trunc, info = env.step(slot)
        done = term or trunc
    return int(env.run.ante), info


def greedy_policy(_obs: np.ndarray, _mask: np.ndarray) -> int:
    return 0


def _summarise(antes: Sequence[int], wins: int = 0) -> dict:
    arr = np.asarray(antes)
    return {
        "games": int(len(arr)),
        "mean_ante": float(arr.mean()),
        "median_ante": float(np.median(arr)),
        "a5": float((arr >= 5).mean()),
        "a6": float((arr >= 6).mean()),
        "wins": int(wins),
        "antes": [int(a) for a in antes],
    }


def _paired(policy: Sequence[int], baseline: Sequence[int]) -> dict:
    """Per-seed difference, so two arms are compared on identical runs."""
    a, b = np.asarray(policy, dtype=float), np.asarray(baseline, dtype=float)
    d = a - b
    n = len(d)
    return {
        "games": int(n),
        "delta_mean": float(d.mean()) if n else 0.0,
        "delta_se": float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        "better": int((d > 0).sum()),
        "worse": int((d < 0).sum()),
        "same": int((d == 0).sum()),
    }


def evaluate_model(model: Any, seeds: Sequence[str], cfg: HandConfig) -> dict:
    """Mean ante of the policy, argmax over the mask, one fresh env per seed."""
    antes = []
    wins = 0
    for seed in seeds:
        env = make_env(cfg, [str(seed)])
        env.reset()
        done = False
        while not done:
            obs, mask = env._obs(), env.action_masks()
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            _o, _r, term, trunc, info = env.step(int(action))
            done = term or trunc
        antes.append(int(env.run.ante))
        wins += int(bool(info.get("won")))
    return _summarise(antes, wins)


def evaluate_greedy(seeds: Sequence[str]) -> dict:
    antes = [int(play_run(ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()), s).ante_reached)
             for s in seeds]
    return _summarise(antes)


# ---------------------------------------------------------------------------
# BC
# ---------------------------------------------------------------------------


def bc_teacher(cfg: HandConfig):
    """The labeler the warm start copies: ``(run, actions) -> (slot, exact)``.

    ``exact`` is False when the teacher named an action the candidate set cannot
    represent; the trajectory then takes the greedy's slot, because BC can only
    clone what the policy is allowed to pick.  The count is reported with the
    BC fit, so a search-teacher run that is really cloning the greedy says so
    instead of looking like a success.
    """
    if cfg.bc_teacher == "greedy":
        return lambda run, actions: (greedy_slot(run, actions), True)
    if cfg.bc_teacher == "search":
        # The arm that beat the greedy in ab_card: lookahead on clear chance, no
        # fortune teller, so it plays the round out rather than pricing it.
        search = SearchPlayer(
            value=None, fallback_when_no_value=False,
            samples=cfg.bc_search_samples, budget=cfg.bc_search_budget,
            seed=cfg.seed,
        )

        def label(run, actions):
            slot = search_slot(run, actions, search)
            if slot is None:
                return greedy_slot(run, actions), False
            return slot, True

        return label
    raise ValueError(
        f"bc_teacher={cfg.bc_teacher!r} is not a teacher: use 'greedy' or 'search'"
    )


def collect_bc(cfg: HandConfig, games: int,
               teacher=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """(obs, mask, teacher's slot) triples from TRAIN runs the teacher plays."""
    env = make_env(cfg, TRAIN_SEEDS)
    label = teacher or bc_teacher(cfg)
    rows: list[tuple[np.ndarray, np.ndarray, int]] = []
    unrepresentable = 0
    t0 = time.perf_counter()
    for i in range(games):
        obs, _info = env.reset()
        done = False
        # Label before stepping: the state must be the one the label is for.
        while not done:
            actions = env.legal_actions()
            slot, exact = label(env.run, actions)
            rows.append((obs, env.action_masks(), slot))
            unrepresentable += int(not exact)
            obs, _r, term, trunc, _i = env.step(slot)
            done = term or trunc
        if (i + 1) % 20 == 0:
            log(f"bc: {i + 1}/{games} runs, {len(rows)} decisions, "
                f"{unrepresentable} unrepresentable")
    obs_t = torch.as_tensor(np.stack([r[0] for r in rows]), dtype=torch.float32)
    mask_t = torch.as_tensor(np.stack([r[1] for r in rows]), dtype=torch.bool)
    label_t = torch.as_tensor([r[2] for r in rows], dtype=torch.long)
    stats = {
        "teacher": cfg.bc_teacher,
        "runs": int(games),
        "decisions": len(rows),
        "unrepresentable": int(unrepresentable),
        "representable": 1.0 - unrepresentable / max(1, len(rows)),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return obs_t, mask_t, label_t, stats


def bc_fit(model: MaskablePPO, cfg: HandConfig,
           obs: torch.Tensor, mask: torch.Tensor, label: torch.Tensor) -> dict:
    opt = torch.optim.Adam(model.policy.parameters(), lr=cfg.bc_lr)
    n = len(obs)
    history = []
    for epoch in range(cfg.bc_epochs):
        perm = torch.randperm(n)
        total, correct = 0.0, 0
        for start in range(0, n, cfg.bc_batch):
            idx = perm[start:start + cfg.bc_batch]
            dist = model.policy.get_distribution(obs[idx], action_masks=mask[idx])
            loss = -dist.log_prob(label[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            correct += int((dist.distribution.probs.argmax(dim=1) == label[idx]).sum())
        history.append({"epoch": epoch + 1, "loss": total / n, "accuracy": correct / n})
        log(f"bc epoch {epoch + 1}/{cfg.bc_epochs}: loss {total / n:.4f} "
            f"match {correct / n:.1%}")
    return {"history": history, "accuracy": history[-1]["accuracy"],
            "loss": history[-1]["loss"], "rows": n}


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class HeartbeatCallback(BaseCallback):
    def __init__(self, path: Path) -> None:
        super().__init__(verbose=0)
        self.path = Path(path)

    def _on_step(self) -> bool:
        if self.n_calls % 128 == 0:
            self.path.write_text(json.dumps(
                {"step": int(self.num_timesteps), "ts": time.time()}))
        return True


class GateCallback(BaseCallback):
    """Evaluate on the gate seeds and keep the best checkpoint.

    The gate seeds are handed in, not looked up here: they are a fixed VAL
    slice that :func:`_check_seed_split` has already proven disjoint from the
    TEST slice the run reports on, so the selection can never be a maximum
    over the seeds that end up in ``report.json``.
    """

    def __init__(self, cfg: HandConfig, out: Path, gate_seeds: Sequence[str]) -> None:
        super().__init__(verbose=0)
        self.cfg = cfg
        self.out = Path(out)
        self.gate_seeds = list(gate_seeds)
        self.best = -1.0
        self.best_step = 0
        self.next_eval = int(cfg.eval_every)
        #: Extra state to persist alongside the gate's own (BC summary, the
        #: gate-slice greedy baseline) so a resume can restore it.
        self.meta: dict[str, Any] = {}

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += int(self.cfg.eval_every)
        report = evaluate_model(self.model, self.gate_seeds, self.cfg)
        accepted = report["mean_ante"] > self.best
        if accepted:
            self.best = report["mean_ante"]
            self.best_step = int(self.num_timesteps)
            self.model.save(str(self.out / "best.zip"))
        self.cfg.gate_history.append({
            "step": int(self.num_timesteps), **report,
            "accepted": bool(accepted), "best": self.best,
        })
        self.model.save(str(self.out / "last.zip"))
        state = {
            "step": int(self.num_timesteps), "best": self.best,
            "best_step": self.best_step,
            "gate_history": self.cfg.gate_history,
        }
        state.update(self.meta)
        (self.out / "state.json").write_text(json.dumps(state, default=str))
        log(f"gate {self.num_timesteps:7d}: mean ante {report['mean_ante']:.2f} "
            f"a5 {report['a5']:.0%} -> "
            f"{'new best' if accepted else f'keep {self.best:.2f} @ {self.best_step}'}")
        return True


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------


def train(cfg: HandConfig) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Before anything is trained: the gate selects and the report scores, so
    # the two pools must be disjoint and neither may be a BC seed.
    gate_seeds = _gate_seeds(cfg)
    final_seeds = _final_seeds(cfg)
    _check_seed_split(gate_seeds, final_seeds)
    log(f"gate {len(gate_seeds)} VAL seeds {gate_seeds[0]}..{gate_seeds[-1]}; "
        f"report {len(final_seeds)} {cfg.final_seed_set.upper()} seeds "
        f"{final_seeds[0]}..{final_seeds[-1]} (disjoint)")
    # Built here so a mistyped teacher fails before the BC collection, not after.
    teacher = bc_teacher(cfg)

    venv = VecMonitor(DummyVecEnv([lambda i=i: make_env(cfg, TRAIN_SEEDS, i)
                                   for i in range(max(1, cfg.envs))]))
    state_path = out / "state.json"
    prior: dict[str, Any] = {}
    resuming = bool(cfg.resume) and (out / "last.zip").exists()
    if resuming:
        # A 1M-step run is 12+ h of wall clock, so a crash must cost one eval
        # interval, not the BC fit.  The gate baseline is restored from
        # state.json (see GateCallback) so a resumed run keeps comparing
        # against the best checkpoint it already accepted instead of
        # re-accepting a worse one.
        prior = json.loads(state_path.read_text()) if state_path.exists() else {}
        model = MaskablePPO.load(str(out / "last.zip"), env=venv, device="cpu")
        bc = dict(prior.get("bc") or {"resumed": True})
        log(f"resume {out / 'last.zip'} at step {int(model.num_timesteps)}")
    else:
        model = MaskablePPO(
            "MlpPolicy", venv,
            learning_rate=cfg.lr, n_steps=max(32, cfg.rollout), batch_size=cfg.batch_size,
            gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, ent_coef=cfg.ent_coef,
            clip_range=cfg.clip_range, n_epochs=4,
            # Joker identity is embedded, so it is learnable rather than one
            # more rescaled scalar the MLP has to threshold on.  Checkpoints
            # saved before the observation grew (hand_s0*, hand1m_s0) no
            # longer load: the layout changed, not just the weights.
            policy_kwargs=dict(
                features_extractor_class=HandObsExtractor,
                features_extractor_kwargs=dict(features_dim=128, id_emb=8),
                net_arch=[128, 128],
            ),
            verbose=0, seed=cfg.seed,
        )
        obs, mask, label, bc_labels = collect_bc(cfg, cfg.bc_games, teacher)
        bc = bc_fit(model, cfg, obs, mask, label)
        bc["labels"] = bc_labels
        model.save(str(out / "bc.zip"))
        log(f"bc match {bc['accuracy']:.1%} (teacher {cfg.bc_teacher}: "
            f"{bc_labels['representable']:.1%} of labels were slots)")

    greedy_val = evaluate_greedy(gate_seeds)
    log(f"greedy on the gate {greedy_val['mean_ante']:.2f}")

    gate = GateCallback(cfg, out, gate_seeds)
    gate.meta["bc"] = bc
    gate.meta["greedy_gate"] = {k: v for k, v in greedy_val.items() if k != "antes"}
    if resuming:
        gate.best = float(prior.get("best", -1.0))
        gate.best_step = int(prior.get("best_step", 0))
        cfg.gate_history = list(prior.get("gate_history") or [])
        done = int(model.num_timesteps)
        gate.next_eval = (done // max(1, int(cfg.eval_every)) + 1) * int(cfg.eval_every)
        budget = max(0, int(cfg.steps) - done)
        log(f"resume: {done}/{cfg.steps} steps done, {budget} left, best "
            f"{gate.best:.2f}@{gate.best_step}, next gate {gate.next_eval}")
    else:
        budget = int(cfg.steps)
    model.learn(total_timesteps=budget,
                callback=CallbackList([HeartbeatCallback(out / "heartbeat.json"), gate]),
                reset_num_timesteps=not resuming, progress_bar=False)
    model.save(str(out / "last.zip"))

    # Score the checkpoint the gate actually picked, not the weights PPO
    # happened to stop on: the gate's whole purpose is to keep the best one it
    # saw, and a report on ``last.zip`` measures something the run never
    # selected for.  Both arms play the same TEST seeds, so the comparison is
    # paired per run.
    greedy_final = evaluate_greedy(final_seeds)
    selected = out / "best.zip"
    if selected.exists():
        policy = MaskablePPO.load(str(selected), device="cpu")
        source = f"best.zip@{gate.best_step}"
    else:
        policy, source = model, "last.zip"
    policy_final = evaluate_model(policy, final_seeds, cfg)
    paired = _paired(policy_final["antes"], greedy_final["antes"])
    report = {
        "config": dict(cfg.__dict__),
        "bc": bc,
        "gate_seeds": list(gate_seeds),
        "final_seeds": list(final_seeds),
        # Gate-slice number: where the greedy sits on the seeds the gate
        # selects with.  Deliberately not comparable to final_* below.
        "greedy_gate": greedy_val,
        "gate_history": cfg.gate_history,
        "best_step": gate.best_step,
        "best_gate": gate.best,
        "final_policy_source": source,
        "final_policy": policy_final,
        "final_greedy": greedy_final,
        "paired_policy_vs_greedy": paired,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    log(f"final policy ({source}) {policy_final['mean_ante']:.3f} "
        f"a5 {policy_final['a5']:.0%} vs greedy {greedy_final['mean_ante']:.3f} "
        f"a5 {greedy_final['a5']:.0%} on {len(final_seeds)} "
        f"{cfg.final_seed_set.upper()} seeds: paired "
        f"{paired['delta_mean']:+.3f} +- {paired['delta_se']:.3f} "
        f"({paired['better']}W/{paired['worse']}L/{paired['same']}T)")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--bc-games", type=int, default=60)
    ap.add_argument("--bc-epochs", type=int, default=8)
    ap.add_argument("--bc-teacher", choices=("greedy", "search"), default="greedy")
    ap.add_argument("--envs", type=int, default=2)
    ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--eval-every", type=int, default=20_000)
    ap.add_argument("--eval-games", type=int, default=40)
    ap.add_argument("--final-games", type=int, default=100)
    ap.add_argument("--eval-seed-offset", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="rl_simple/runs/hand_sb3")
    args = ap.parse_args(argv)
    cfg = HandConfig(
        bc_games=args.bc_games, bc_epochs=args.bc_epochs, bc_teacher=args.bc_teacher,
        steps=args.steps,
        envs=args.envs, rollout=args.rollout, batch_size=args.batch_size,
        lr=args.lr, ent_coef=args.ent_coef, eval_every=args.eval_every,
        eval_games=args.eval_games, eval_seed_offset=args.eval_seed_offset,
        final_games=args.final_games, resume=args.resume,
        seed=args.seed, out_dir=args.out,
    )
    report = train(cfg)
    print(json.dumps({k: v for k, v in report.items() if k != "gate_history"},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
