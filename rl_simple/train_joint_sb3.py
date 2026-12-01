"""Train one policy that shops *and* plays the cards.

Split training could not express the coupling the game actually has: a build and
the hands that use it are chosen by different agents, and the scripted shopper's
planet rule deliberately spreads levels across hand types.  This trainer gives
one MaskablePPO policy every decision (see :mod:`rl_simple.joint_gym`).

Warm start
----------
BC distils the best *pair* we already have -- the trained card policy on hands,
a trained shopper on shops -- into the joint action space, so PPO starts from
roughly the current system's behaviour instead of from nothing.  Both teachers
are queried through their own observation encoders and their answers are mapped
into the joint action index; a teacher label is always inside the live mask.

    python -m rl_simple.train_joint_sb3 --steps 500000 \\
        --out rl_simple/runs/joint_s0 \\
        --card-teacher rl_simple/runs/hand_s0_search_obs2/best.zip \\
        --shop-teacher rl_simple/runs/shop_long600k/best.zip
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
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from rl_upgrade.evaluate import TRAIN_SEEDS
from rl_upgrade.features import NUM_JOKER_IDS
from rl_upgrade.shopper import ACTION_DIM, identity_columns

from .hand_candidates import OBS_DIM as HAND_OBS_DIM
from .hand_candidates import action_mask as hand_action_mask
from .hand_candidates import encode as hand_encode
from .hand_candidates import joker_id_columns
from .joint_gym import BalatroJointEnv, JOINT_OBS_DIM, SHOP_OFFSET
from .train_hand_sb3 import (
    _check_seed_split,
    _final_seeds,
    _gate_seeds,
    _paired,
    _summarise,
    evaluate_greedy,
    log,
)


@dataclass
class JointConfig:
    # BC warm start: how many TRAIN runs the teacher pair plays, and how hard we
    # fit them.  The joint label space is two action spaces wide, so this wants
    # more passes than the card-only warm start used.
    bc_runs: int = 80
    bc_epochs: int = 12
    bc_lr: float = 1e-3
    bc_batch: int = 256
    card_teacher: str = "rl_simple/runs/hand_s0_search_obs2/best.zip"
    shop_teacher: str = "rl_simple/runs/shop_long600k/best.zip"
    steps: int = 500_000
    envs: int = 2
    rollout: int = 256
    batch_size: int = 128
    n_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    clip_range: float = 0.2
    eval_every: int = 25_000
    eval_games: int = 40
    eval_seed_offset: int = 0
    final_seed_set: str = "test"
    final_games: int = 300
    resume: bool = False
    seed: int = 0
    out_dir: str = "rl_simple/runs/joint_s0"
    blind_reward: float = 0.15
    boss_bonus: float = 0.10
    hands_left_reward: float = 0.0025
    interest_reward: float = 0.006
    score_progress: float = 0.002
    win_bonus: float = 1.25
    gate_history: list[dict[str, Any]] = field(default_factory=list)


class JointObsExtractor(BaseFeaturesExtractor):
    """Numeric observation through the trunk, both joker-id blocks embedded.

    The hand block ends with its five joker ids and the shop block has its own
    id columns; both name the same catalogue, so one table serves both and the
    ids never enter the numeric trunk (a raw id is not a quantity).
    """

    def __init__(self, observation_space, features_dim: int = 192,
                 id_emb: int = 8) -> None:
        super().__init__(observation_space, features_dim)
        hand_cols = joker_id_columns()
        shop_cols = HAND_OBS_DIM + identity_columns()
        cols = torch.as_tensor(np.concatenate([hand_cols, shop_cols]), dtype=torch.long)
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


def make_env(cfg: JointConfig, seeds: Sequence[str], index: int = 0) -> BalatroJointEnv:
    return BalatroJointEnv(
        seeds=seeds,
        seed=cfg.seed + 1013 * index,
        blind_reward=cfg.blind_reward,
        boss_bonus=cfg.boss_bonus,
        hands_left_reward=cfg.hands_left_reward,
        interest_reward=cfg.interest_reward,
        score_progress=cfg.score_progress,
        win_bonus=cfg.win_bonus,
    )


def evaluate_model(model: Any, seeds: Sequence[str], cfg: JointConfig) -> dict:
    antes, wins = [], 0
    for seed in seeds:
        env = make_env(cfg, [str(seed)])
        env.reset()
        done = False
        while not done:
            mask = env.action_masks()
            action, _ = model.predict(env._obs(), action_masks=mask, deterministic=True)
            _o, _r, term, trunc, info = env.step(int(action))
            done = term or trunc
        antes.append(int(env.run.ante))
        wins += int(bool(info.get("won")))
    return _summarise(antes, wins)


# ---------------------------------------------------------------------------
# BC: distil the best card policy and the best shopper into one action space
# ---------------------------------------------------------------------------


def teacher_label(env: BalatroJointEnv, card_model: Any, shop_model: Any) -> int:
    """The teacher's action for the current decision, as a joint index."""
    if env.is_hand_phase:
        acts = list(env.hand_acts)
        if not acts:
            return 0
        obs = hand_encode(env.run, acts)
        mask = hand_action_mask(acts)
        action, _ = card_model.predict(obs, action_masks=mask, deterministic=True)
        return int(action)
    acts = dict(env.shop_acts)
    if not acts:
        return SHOP_OFFSET
    obs = env.features.encode(env.run, acts)
    mask = np.zeros(ACTION_DIM, dtype=bool)
    mask[list(acts)] = True
    action, _ = shop_model.predict(obs, action_masks=mask, deterministic=True)
    return SHOP_OFFSET + int(action)


def collect_bc(cfg: JointConfig, card_model: Any, shop_model: Any) -> tuple:
    env = make_env(cfg, TRAIN_SEEDS)
    rows: list[tuple[np.ndarray, np.ndarray, int]] = []
    hand_rows = shop_rows = 0
    t0 = time.perf_counter()
    for i in range(cfg.bc_runs):
        obs, _info = env.reset()
        done = False
        while not done:
            mask = env.action_masks()
            label = teacher_label(env, card_model, shop_model)
            if not (0 <= label < len(mask) and mask[label]):
                # A teacher that names a masked action cannot be cloned; take
                # the first legal one and count it, like the card BC does.
                label = int(np.argmax(mask))
            rows.append((obs, mask, label))
            if label >= SHOP_OFFSET:
                shop_rows += 1
            else:
                hand_rows += 1
            obs, _r, term, trunc, _i = env.step(label)
            done = term or trunc
        if (i + 1) % 20 == 0:
            log(f"bc: {i + 1}/{cfg.bc_runs} runs, {len(rows)} decisions "
                f"({hand_rows} hand, {shop_rows} shop)")
    obs_t = torch.as_tensor(np.stack([r[0] for r in rows]), dtype=torch.float32)
    mask_t = torch.as_tensor(np.stack([r[1] for r in rows]), dtype=torch.bool)
    label_t = torch.as_tensor([r[2] for r in rows], dtype=torch.long)
    stats = {
        "runs": cfg.bc_runs,
        "decisions": len(rows),
        "hand_decisions": hand_rows,
        "shop_decisions": shop_rows,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return obs_t, mask_t, label_t, stats


def bc_fit(model: MaskablePPO, cfg: JointConfig,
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
    """Gate on VAL, keep the best checkpoint, report on a disjoint TEST slice."""

    def __init__(self, cfg: JointConfig, out: Path, gate_seeds: Sequence[str]) -> None:
        super().__init__(verbose=0)
        self.cfg = cfg
        self.out = Path(out)
        self.gate_seeds = list(gate_seeds)
        self.best = -1.0
        self.best_step = 0
        self.next_eval = int(cfg.eval_every)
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
            "best_step": self.best_step, "gate_history": self.cfg.gate_history,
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


def train(cfg: JointConfig) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    gate_seeds = _gate_seeds(cfg)          # VAL slice
    final_seeds = _final_seeds(cfg)        # TEST slice, disjoint by construction
    _check_seed_split(gate_seeds, final_seeds)
    log(f"gate {len(gate_seeds)} VAL seeds; report {len(final_seeds)} TEST seeds "
        f"(disjoint)")

    venv = VecMonitor(DummyVecEnv([lambda i=i: make_env(cfg, TRAIN_SEEDS, i)
                                   for i in range(max(1, cfg.envs))]))
    state_path = out / "state.json"
    prior: dict[str, Any] = {}
    resuming = bool(cfg.resume) and (out / "last.zip").exists()
    if resuming:
        prior = json.loads(state_path.read_text()) if state_path.exists() else {}
        model = MaskablePPO.load(str(out / "last.zip"), env=venv, device="cpu")
        bc = dict(prior.get("bc") or {"resumed": True})
        log(f"resume {out / 'last.zip'} at step {int(model.num_timesteps)}")
    else:
        model = MaskablePPO(
            "MlpPolicy", venv,
            learning_rate=cfg.lr, n_steps=max(32, cfg.rollout),
            batch_size=cfg.batch_size, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
            ent_coef=cfg.ent_coef, clip_range=cfg.clip_range, n_epochs=cfg.n_epochs,
            policy_kwargs=dict(
                features_extractor_class=JointObsExtractor,
                features_extractor_kwargs=dict(features_dim=192, id_emb=8),
                net_arch=[192, 192],
            ),
            verbose=0, seed=cfg.seed,
        )
        card_model = MaskablePPO.load(str(cfg.card_teacher), device="cpu")
        shop_model = MaskablePPO.load(str(cfg.shop_teacher), device="cpu")
        log(f"teachers: cards {cfg.card_teacher} | shop {cfg.shop_teacher}")
        obs, mask, label, bc_stats = collect_bc(cfg, card_model, shop_model)
        bc = bc_fit(model, cfg, obs, mask, label)
        bc["labels"] = bc_stats
        model.save(str(out / "bc.zip"))
        log(f"bc match {bc['accuracy']:.1%} on {bc['rows']} decisions "
            f"({bc_stats['hand_decisions']} hand / {bc_stats['shop_decisions']} shop)")

    greedy_val = evaluate_greedy(gate_seeds)
    log(f"scripted (greedy + heuristic shopper) on the gate {greedy_val['mean_ante']:.2f}")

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
        log(f"resume: {done}/{cfg.steps} steps done, {budget} left")
    else:
        budget = int(cfg.steps)
    model.learn(total_timesteps=budget,
                callback=CallbackList([HeartbeatCallback(out / "heartbeat.json"), gate]),
                reset_num_timesteps=not resuming, progress_bar=False)
    model.save(str(out / "last.zip"))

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
        "scripted_gate": greedy_val,
        "gate_history": cfg.gate_history,
        "best_step": gate.best_step,
        "best_gate": gate.best,
        "final_policy_source": source,
        "final_policy": policy_final,
        "final_scripted": greedy_final,
        "final_greedy": greedy_final,
        "paired_policy_vs_scripted": paired,
        "paired_policy_vs_greedy": paired,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    log(f"final joint policy ({source}) {policy_final['mean_ante']:.3f} "
        f"a5 {policy_final['a5']:.0%} vs scripted {greedy_final['mean_ante']:.3f} "
        f"on {len(final_seeds)} TEST seeds: paired {paired['delta_mean']:+.3f} "
        f"+- {paired['delta_se']:.3f} ({paired['better']}W/{paired['worse']}L/"
        f"{paired['same']}T)")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--bc-runs", type=int, default=80)
    ap.add_argument("--bc-epochs", type=int, default=12)
    ap.add_argument("--card-teacher", default=JointConfig.card_teacher)
    ap.add_argument("--shop-teacher", default=JointConfig.shop_teacher)
    ap.add_argument("--envs", type=int, default=2)
    ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--eval-games", type=int, default=40)
    ap.add_argument("--eval-seed-offset", type=int, default=0)
    ap.add_argument("--final-games", type=int, default=300)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="rl_simple/runs/joint_s0")
    args = ap.parse_args(argv)
    cfg = JointConfig(
        steps=args.steps, bc_runs=args.bc_runs, bc_epochs=args.bc_epochs,
        card_teacher=args.card_teacher, shop_teacher=args.shop_teacher,
        envs=args.envs, rollout=args.rollout, batch_size=args.batch_size,
        lr=args.lr, ent_coef=args.ent_coef, eval_every=args.eval_every,
        eval_games=args.eval_games, eval_seed_offset=args.eval_seed_offset,
        final_games=args.final_games, resume=args.resume, seed=args.seed,
        out_dir=args.out,
    )
    report = train(cfg)
    print(json.dumps({k: v for k, v in report.items() if k != "gate_history"},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
