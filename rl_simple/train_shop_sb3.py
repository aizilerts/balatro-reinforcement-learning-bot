"""BC warm start + PPO for the shop policy, on Stable-Baselines3.

This is the "split the job" path end to end:

1. record the greedy shopper's shop / pack / blind decisions and fit the
   policy to them with cross-entropy (:mod:`rl_simple.shop_bc`);
2. fine-tune the same network with ``sb3_contrib``'s ``MaskablePPO`` on
   :class:`~rl_simple.shop_gym.BalatroShopEnv`, where the greedy player keeps
   playing every hand and the reward is paid per blind cleared (ante-scaled),
   with money held and hands saved as strictly smaller auxiliaries;
3. evaluate on fixed validation seeds at intervals and keep the best
   checkpoint only when it does not regress (paired ratchet, as in
   :mod:`rl_upgrade.loop`).

The scripted shopper is the reference.  A BC policy should land near it; PPO
is only interesting when it gets past it.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from rl_upgrade.evaluate import TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS, EvalReport, evaluate
from rl_upgrade.loop import ratchet_decision
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.runner import ScriptedAgent
from .handoff import CriticWarmupCallback, KLAnchoredMaskablePPO
from .shop_bc import ShopDataset, behaviour_clone, collect_greedy_shops
from .shop_gym import ACTION_DIM, BalatroShopEnv, ShopObsExtractor
from rl_upgrade.shopper import A_CONTINUE, HeuristicShopper, ShopFeatures, legal_actions_indexed


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class Sb3ShopConfig:
    # behaviour cloning (the greedy warm start).  25 epochs at 3e-3 reaches
    # ~99% teacher-match on 60 runs; fewer epochs leave the policy visibly
    # below the scripted shopper it is supposed to copy.
    bc_games: int = 60
    bc_epochs: int = 25
    bc_lr: float = 3e-3
    bc_batch: int = 256
    # Smoothing keeps BC from saturating: a deterministic teacher otherwise
    # drives every other legal shop action to ~0 probability.
    bc_label_smoothing: float = 0.05
    # Early stopping on held-out TRAIN runs.  TRAIN_0000..0199 fit the policy;
    # the next ``bc_val_games`` seeds are never trained on, and VAL is left
    # alone so it stays a clean evaluation set.
    bc_val_games: int = 25
    bc_patience: int = 4
    # Softmax temperature applied to the action head after BC and *before* the
    # KL anchor is frozen: 1.0 = untouched, 2.0 halves the logit spread so the
    # deterministic policy starts near 0.65 confidence instead of 0.86.
    policy_temp: float = 1.0
    # PPO
    total_steps: int = 20_000
    n_envs: int = 2
    n_steps: int = 512
    batch_size: int = 128
    n_epochs: int = 6
    lr: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    target_kl: float = 0.02
    net_arch: tuple[int, ...] = (128, 128)
    features_dim: int = 192
    # reward: a blind clear is the unit.  bosses add to it; hands left,
    # interest and chip progress are each (and together) below an ante-1 blind.
    blind_reward: float = 0.15
    boss_bonus: float = 0.10
    hands_left_reward: float = 0.0025
    interest_reward: float = 0.006      # flat, continuous, never ante-scaled
    score_progress: float = 0.002
    win_bonus: float = 1.25             # 5x an ante-8 boss clear
    # BC -> RL handoff
    critic_warmup_rollouts: int = 5      # actor frozen for at least this many
    critic_warmup_max_rollouts: int = 10  # ... and forcibly unfrozen here
    critic_warmup_ev: float = 0.5        # unfreeze early once EV clears this
    kl_beta: float = 0.02                # BC-KL weight at step 0
    kl_frac: float = 0.15                # anneal to 0 over this fraction
    # evaluation / gating
    eval_every: int = 10_000
    # 20 gate games: 10 was noisy enough to install a worse checkpoint.
    eval_games: int = 20
    eval_seed_offset: int = 20
    # The gate *picks* the checkpoint, so the reported score has to come from
    # seeds the selection never saw.  With both on VAL_SEEDS[:100] the final
    # numbers were the maximum of the twenty gate draws: s0 read 3.84 on that
    # slice and 3.66 on untouched seeds.  Gates stay on VAL; the report
    # defaults to the TEST set, and "val" is rejected outright.
    final_seed_set: str = "test"
    final_games: int = 20
    patience: int = 3
    ante_gain: float = 0.2
    # resume from <out>/last.zip (or bc.zip) after a crash, instead of redoing
    # the greedy collection and the BC fit from scratch.
    resume: bool = False
    # bookkeeping
    seed: int = 0
    out_dir: str = "rl_simple/runs/shop_sb3"


def _final_seeds(cfg: Sb3ShopConfig) -> list[str]:
    """Seeds for the reported score: the TEST set, and nothing else.

    VAL is the slice the gate selects on, and TRAIN is where the BC
    demonstrations were recorded, so neither can score a policy honestly: one
    turns the report into a max-of-gates number, the other measures the
    warm start on data it was cloned from.  TEST is the only pool left.
    """
    if cfg.final_seed_set != "test":
        raise ValueError(
            f"final_seed_set={cfg.final_seed_set!r} is not allowed: the gate "
            "selects on VAL and the BC data came from TRAIN, so only 'test' "
            "gives a score the selection and the cloning never saw"
        )
    pool = TEST_SEEDS
    if cfg.final_games > len(pool):
        raise ValueError(
            f"--final-games {cfg.final_games} is more than the {cfg.final_seed_set} "
            f"seed set ({len(pool)} seeds)"
        )
    return list(pool[: cfg.final_games])


# ---------------------------------------------------------------------------
# Policy as a shopper
# ---------------------------------------------------------------------------


class Sb3ShopPolicy:
    """Routes blind / shop / pack decisions through a trained SB3 policy."""

    def __init__(self, model: Any, features: ShopFeatures | None = None,
                 deterministic: bool = True) -> None:
        self.model = model
        self.features = features or ShopFeatures()
        self.deterministic = bool(deterministic)
        self.decisions = 0

    def select_blind(self, run: Any) -> None:
        self._act(run)

    def shop_action(self, run: Any) -> None:
        self._act(run)

    def pack_action(self, run: Any) -> None:
        self._act(run)

    def _act(self, run: Any) -> None:
        acts = legal_actions_indexed(run)
        if not acts:
            return
        obs = self.features.encode(run, acts)
        mask = np.zeros(ACTION_DIM, dtype=bool)
        mask[list(acts)] = True
        choices, _ = self.model.predict(
            np.asarray(obs, dtype=np.float32)[None, :],
            deterministic=self.deterministic,
            action_masks=mask,
        )
        self.decisions += 1
        idx = int(np.asarray(choices).reshape(-1)[0])
        action = acts.get(idx)
        if action is None:  # never pick an illegal action in a real run
            action = acts.get(A_CONTINUE) or next(iter(acts.values()))
        run.step(action)


def shop_agent_factory(model: Any) -> Callable[[], ScriptedAgent]:
    def make() -> ScriptedAgent:
        return ScriptedAgent(GreedyScorePlayer(), Sb3ShopPolicy(model))

    return make


def evaluate_shop_policy(
    model: Any,
    seeds: Sequence[str],
    name: str = "shop-sb3",
    progress: bool = False,
) -> EvalReport:
    """Play fixed seeds with the greedy player and the learned shopper."""
    return evaluate(
        shop_agent_factory(model), list(seeds), name=name,
        max_games=len(seeds), progress=progress,
    )


# ---------------------------------------------------------------------------
# Vec env / model
# ---------------------------------------------------------------------------


def make_vec_env(cfg: Sb3ShopConfig, seeds: Sequence[str] | None = None) -> VecMonitor:
    def thunk(index: int) -> Callable[[], BalatroShopEnv]:
        def _init() -> BalatroShopEnv:
            return BalatroShopEnv(
                seeds=seeds,
                seed=cfg.seed + 1013 * index,
                blind_reward=cfg.blind_reward,
                boss_bonus=cfg.boss_bonus,
                hands_left_reward=cfg.hands_left_reward,
                interest_reward=cfg.interest_reward,
                score_progress=cfg.score_progress,
                win_bonus=cfg.win_bonus,
            )

        return _init

    venv = DummyVecEnv([thunk(i) for i in range(max(1, int(cfg.n_envs)))])
    return VecMonitor(venv)


def build_model(cfg: Sb3ShopConfig, venv: Any) -> KLAnchoredMaskablePPO:
    policy_kwargs = dict(
        features_extractor_class=ShopObsExtractor,
        features_extractor_kwargs=dict(features_dim=cfg.features_dim),
        net_arch=list(cfg.net_arch),
    )
    return KLAnchoredMaskablePPO(
        "MlpPolicy",
        venv,
        learning_rate=cfg.lr,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        target_kl=cfg.target_kl,
        kl_beta=cfg.kl_beta,
        kl_frac=cfg.kl_frac,
        policy_kwargs=policy_kwargs,
        seed=cfg.seed,
        device="cpu",
        verbose=0,
    )


# ---------------------------------------------------------------------------
# Periodic ratcheted validation
# ---------------------------------------------------------------------------


def mean_confidence(policy: Any, obs: np.ndarray, masks: np.ndarray,
                    chunk: int = 2048) -> float:
    """Mean probability of the masked argmax -- the number T is meant to cut."""
    obs = np.asarray(obs, dtype=np.float32)
    masks = np.asarray(masks, dtype=bool)
    if not len(obs):
        return float("nan")
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(obs), chunk):
            probs = policy.get_distribution(
                torch.as_tensor(obs[start : start + chunk]),
                action_masks=masks[start : start + chunk],
            ).distribution.probs
            total += float(probs.max(dim=-1).values.sum())
            count += int(probs.shape[0])
    return total / max(count, 1)


def temper_policy(model: Any, temperature: float) -> None:
    """Divide the action head by ``temperature`` -- a softmax temperature.

    Scaling the final linear layer scales every logit by ``1/T``, so the
    ranking is untouched and only the confidence changes.  Applied after BC
    (which would otherwise re-sharpen the head) and before the anchor is
    copied, so a KL penalty cannot silently undo it.
    """
    if not float(temperature) > 0.0:
        raise ValueError("policy_temp must be > 0")
    if abs(float(temperature) - 1.0) < 1e-9:
        return
    head = model.policy.action_net
    with torch.no_grad():
        head.weight.div_(float(temperature))
        if head.bias is not None:
            head.bias.div_(float(temperature))


class HeartbeatCallback(BaseCallback):
    """Writes ``<out>/heartbeat.json`` every ``every`` steps of training.

    A hung engine call and a merely slow deep run look the same from outside:
    no log line for hours.  They differ underneath, because a slow run keeps
    advancing ``num_timesteps``.  The supervisor watches this file's mtime, so
    it kills a genuinely stuck process without killing a slow one.
    """

    def __init__(self, path: Path, every: int = 256, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.path = Path(path)
        self.every = int(every)
        self._last = -1

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last < self.every:
            return True
        self._last = self.num_timesteps
        try:
            self.path.write_text(
                json.dumps({"step": self.num_timesteps, "ts": time.time()}),
                encoding="utf-8",
            )
        except OSError:
            pass  # never let bookkeeping break training
        return True


class ShopMetricsCallback(BaseCallback):
    """Logs what the shopper does with money, once per rollout.

    Three numbers the ante cannot show: the bankroll it carries out of a shop,
    how often it buys versus leaves, and how far the policy has drifted from
    the frozen BC anchor (split by phase, so an eroding *shop* skill is
    visible before it shows up as a worse ante two hours later).
    """

    KINDS = {"shop": 0, "blind_select": 1, "pack_opening": 2}

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.history: list[dict[str, Any]] = []
        self._reset()

    def _reset(self) -> None:
        self.kinds: list[int] = []
        self.exit_sum = 0.0
        self.exit_n = 0
        self.buy = 0
        self.next_round = 0
        self.shop_steps = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []) or []:
            kind = self.KINDS.get(str(info.get("kind", "")), -1)
            self.kinds.append(kind)
            if info.get("shop_exit"):
                self.exit_sum += float(info.get("dollars", 0.0))
                self.exit_n += 1
            act = str(info.get("act", ""))
            if act == "BuyCard":
                self.buy += 1
            elif act == "NextRound":
                self.next_round += 1
            if kind == 0:
                self.shop_steps += 1
        return True

    @staticmethod
    def _argmax(policy: Any, obs: torch.Tensor, masks: np.ndarray,
                chunk: int = 4096) -> np.ndarray:
        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, obs.shape[0], chunk):
                dist = policy.get_distribution(
                    obs[start : start + chunk], action_masks=masks[start : start + chunk]
                )
                out.append(dist.distribution.probs.argmax(dim=-1).numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

    def _on_rollout_end(self) -> None:
        buffer = self.model.rollout_buffer
        obs = np.asarray(buffer.observations, dtype=np.float32)
        obs = obs.reshape(-1, obs.shape[-1])
        masks = np.asarray(buffer.action_masks).reshape(-1, ACTION_DIM).astype(bool)
        acts = np.asarray(buffer.actions).reshape(-1).astype(np.int64)
        kinds = np.asarray(self.kinds, dtype=np.int64)

        row: dict[str, Any] = {
            "step": int(self.num_timesteps),
            "decisions": int(len(kinds)),
            "shop_exits": int(self.exit_n),
            "bankroll_at_exit": (self.exit_sum / self.exit_n) if self.exit_n else float("nan"),
            "buy_rate": (self.buy / self.shop_steps) if self.shop_steps else float("nan"),
            "next_round_rate": (
                self.next_round / self.shop_steps if self.shop_steps else float("nan")
            ),
        }

        anchor = getattr(self.model, "_bc_anchor", None)
        if anchor is not None and len(kinds) and kinds.shape[0] == acts.shape[0]:
            pred = self._argmax(anchor, torch.as_tensor(obs), masks)
            hit = pred == acts
            row["bc_match"] = float(hit.mean())
            for code, label in ((0, "shop"), (1, "blind"), (2, "pack")):
                selected = kinds == code
                if selected.any():
                    row[f"bc_match_{label}"] = float(hit[selected].mean())

        for key, value in row.items():
            if key in ("step", "decisions", "shop_exits"):
                continue
            if isinstance(value, float) and value == value:  # skip NaN
                self.logger.record(f"shop/{key}", value)
        self.history.append(row)
        self._reset()


class RatchetEvalCallback(BaseCallback):
    """Evaluate on fixed seeds every ``eval_every`` steps; keep the best.

    A candidate is installed only if it does not lose ante-5/6 reach or mean
    ante (paired per seed), and training stops after ``patience`` evaluations
    without a genuine improvement.
    """

    def __init__(
        self,
        cfg: Sb3ShopConfig,
        out_dir: Path,
        gate_seeds: Sequence[str],
        incumbent: EvalReport,
        verbose: bool = False,
    ) -> None:
        super().__init__(verbose=0)
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.gate_seeds = list(gate_seeds)
        self.incumbent = incumbent
        self.best_results = list(incumbent.results)
        self.best_step = 0
        self.misses = 0
        self.next_eval = int(cfg.eval_every)
        self.history: list[dict[str, Any]] = []
        self.verbose = bool(verbose)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += int(self.cfg.eval_every)
        report = evaluate_shop_policy(
            self.model, self.gate_seeds, name=f"ppo-{self.num_timesteps}"
        )
        decision = ratchet_decision(
            self.best_results, report.results,
            tolerance=0.05, ante_guard=0.4, ante_gain=self.cfg.ante_gain,
        )
        improved = bool(
            decision.accepted and (decision.reach_improved or decision.ante_improved)
        )
        self.history.append({
            "step": int(self.num_timesteps),
            "a56": decision.candidate_a56,
            "mean_ante": decision.candidate_ante,
            "paired_delta": decision.paired_delta,
            "paired_ante_delta": decision.paired_ante_delta,
            "accepted": decision.accepted,
            "improved": improved,
            "wins": sum(r.won for r in report.results),
            "best_mean_ante": float(decision.incumbent_ante),
        })
        self._log(
            f"[ppo {self.num_timesteps:6d}] a5/6 {decision.incumbent_a56:.2f} -> "
            f"{decision.candidate_a56:.2f} (paired {decision.paired_delta:+.2f}), "
            f"mean ante {decision.incumbent_ante:.2f} -> {decision.candidate_ante:.2f} "
            f"-> {'new best' if improved else 'keep best'}"
        )
        if improved:
            self.misses = 0
            self.best_results = list(report.results)
            self.best_step = int(self.num_timesteps)
            self.model.save(str(self.out_dir / "best.zip"))
        # Keep the current weights unconditionally: a long run can be killed
        # (or crash) at any gate without losing everything since the last
        # improvement -- which on a flat curve may be the BC start itself.
        self.model.save(str(self.out_dir / "last.zip"))
        self._save_state()
        if not improved:
            self.misses += 1
            if self.misses >= int(self.cfg.patience):
                self._log(f"[ppo] no best in {self.misses} evals -> stop")
                return False
        return True

    def _save_state(self) -> None:
        """Persist what a restart cannot re-derive from the checkpoint alone.

        Gate baselines are re-evaluated on resume instead of stored, so this
        stays small: how far training got, whether the ratchet had already
        stopped improving, and when the BC-KL anneal began (restoring it wrong
        would either re-anchor a converged policy or leave it unanchored).
        """
        state = {
            "step": int(self.num_timesteps),
            "best_step": int(self.best_step),
            "misses": int(self.misses),
            "kl_start_step": getattr(self.model, "kl_start_step", None),
            "bc": getattr(self, "bc_summary", {}),
        }
        (self.out_dir / "state.json").write_text(json.dumps(state, default=str))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_shop_sb3(cfg: Sb3ShopConfig | None = None, verbose: bool = True) -> dict[str, Any]:
    cfg = cfg or Sb3ShopConfig()
    t0 = time.perf_counter()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    # 0. Resume? ----------------------------------------------------------
    # A long run takes hours; a crash four hours in must not throw the work
    # away.  ``--resume`` reuses the BC checkpoint and the last per-gate
    # checkpoint, and rebuilds the callback state from the small state.json
    # written beside each checkpoint.  Gate baselines are re-evaluated rather
    # than deserialised, which costs one gate and trusts nothing stale.
    state_path = out / "state.json"
    prior: dict[str, Any] = {}
    resuming = bool(cfg.resume) and (out / "bc.zip").exists()
    if resuming and state_path.exists():
        try:
            prior = json.loads(state_path.read_text())
        except (OSError, ValueError):
            prior = {}
    if cfg.resume and not resuming:
        log(f"[resume] no bc.zip under {out} -> starting from scratch")

    # 1. Greedy warm start ------------------------------------------------
    if resuming:
        dataset = (ShopDataset.load(out / "greedy_shop.npz")
                   if (out / "greedy_shop.npz").exists() else None)
        val_dataset = (ShopDataset.load(out / "greedy_shop_val.npz")
                       if (out / "greedy_shop_val.npz").exists() else None)
        ds_summary = dataset.summary() if dataset is not None else {}
        bc = dict(prior.get("bc") or {})
        venv = make_vec_env(cfg)
        start_path = out / "last.zip" if (out / "last.zip").exists() else out / "bc.zip"
        model = KLAnchoredMaskablePPO.load(str(start_path), env=venv, device="cpu")
        # Rebuild the anchor from the loaded weights and restore the anneal
        # clock exactly: re-anchoring mid-run would undo hours of learning, and
        # leaving kl_start_step unset would silently disable a penalty that is
        # still meant to be active.
        model.set_bc_anchor(copy.deepcopy(model.policy))
        model.kl_start_step = prior.get("kl_start_step")
        # The anneal horizon must stay the original run length: SB3 resets
        # _total_timesteps to whatever budget is passed to learn().
        model._kl_total = int(cfg.total_steps)
        if model.kl_start_step is None and float(cfg.kl_beta) > 0.0:
            # Crashed before the first gate, so no state was written and the
            # warmup callback never recorded the unfreeze.  Start the anneal
            # here rather than silently running the rest with no anchor.
            model.start_kl_anneal(int(model.num_timesteps))
        log(f"[resume] continuing {start_path.name} from step {model.num_timesteps}"
            f"/{cfg.total_steps}; BC-KL anneal started at {model.kl_start_step}")
    else:
        teacher_seeds = list(TRAIN_SEEDS[: cfg.bc_games])
        bc_val_seeds = list(
            TRAIN_SEEDS[cfg.bc_games : cfg.bc_games + max(0, cfg.bc_val_games)]
        )
        log(f"[bc] recording greedy shop decisions over {len(teacher_seeds)} train runs")
        dataset = collect_greedy_shops(teacher_seeds, progress=verbose)
        if not len(dataset):
            raise RuntimeError("greedy collection produced no shop decisions")
        dataset.save(out / "greedy_shop.npz")
        val_dataset = None
        if bc_val_seeds:
            val_dataset = collect_greedy_shops(bc_val_seeds, progress=verbose)
            val_dataset.save(out / "greedy_shop_val.npz")
            log(f"[bc] held out {len(bc_val_seeds)} runs ({len(val_dataset)} decisions) "
                f"for early stopping")
        ds_summary = dataset.summary()
        log(f"[bc] {ds_summary['decisions']} decisions, "
            f"mean bosses {ds_summary['mean_bosses']:.2f} (the BC ceiling)")

        venv = make_vec_env(cfg)
        model = build_model(cfg, venv)
        bc = behaviour_clone(
            model, dataset, epochs=cfg.bc_epochs, batch_size=cfg.bc_batch,
            lr=cfg.bc_lr, label_smoothing=cfg.bc_label_smoothing,
            val_dataset=val_dataset, patience=cfg.bc_patience,
            seed=cfg.seed, verbose=verbose,
        )
        log(f"[bc] fitted {bc['epochs']} epochs (best {bc['best_epoch']}"
            f"{' early-stopped' if bc['stopped_early'] else ''}), "
            f"loss {bc['loss']:.4f}, greedy-match {bc['accuracy']:.1%}, "
            f"entropy {bc['entropy']:.3f} nats (smoothing {bc['label_smoothing']:g})")
        if "val_accuracy" in bc:
            log(f"[bc] held-out: loss {bc['val_loss']:.4f}, "
                f"greedy-match {bc['val_accuracy']:.1%} on {bc['val_rows']} decisions")

        # Soften before the anchor is taken, so the KL is measured against the
        # tempered policy rather than fighting it back to sharp for 6k steps.
        probe = val_dataset if val_dataset is not None and len(val_dataset) else dataset
        if abs(float(cfg.policy_temp) - 1.0) > 1e-9:
            before = mean_confidence(model.policy, probe.obs, probe.masks)
            temper_policy(model, cfg.policy_temp)
            after = mean_confidence(model.policy, probe.obs, probe.masks)
            log(f"[bc] action head divided by T={cfg.policy_temp:g}: mean confidence "
                f"{before:.3f} -> {after:.3f} (ranking unchanged)")
        model.save(str(out / "bc.zip"))

        # The KL anchor is a frozen copy of exactly the weights PPO starts from,
        # not a separately reloaded file, so the penalty is measured against the
        # policy that was cloned.
        anchor = copy.deepcopy(model.policy)
        model.set_bc_anchor(anchor)

    gate_seeds = list(
        VAL_SEEDS[cfg.eval_seed_offset : cfg.eval_seed_offset + cfg.eval_games]
    )
    final_seeds = _final_seeds(cfg)

    teacher_gate = evaluate(
        lambda: ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()),
        gate_seeds, name="scripted-gate", max_games=len(gate_seeds),
    )
    if resuming:
        # The ratchet's baseline is whatever was already accepted: the best
        # checkpoint if there is one, else the BC policy the run started from.
        baseline_path = out / "best.zip" if (out / "best.zip").exists() else out / "bc.zip"
        baseline = MaskablePPO.load(str(baseline_path), device="cpu")
        bc_gate = evaluate_shop_policy(baseline, gate_seeds, name="resume-baseline")
    else:
        bc_gate = evaluate_shop_policy(model, gate_seeds, name="bc-init")
    log(f"[gate] scripted {teacher_gate.summary()}")
    log(f"[gate] {'baseline' if resuming else 'bc-init '} {bc_gate.summary()}")

    # 2. PPO from the warm start -----------------------------------------
    ratchet = RatchetEvalCallback(cfg, out, gate_seeds, bc_gate, verbose=verbose)
    ratchet.bc_summary = {k: v for k, v in bc.items() if k != "history"}
    metrics = ShopMetricsCallback()
    heartbeat = HeartbeatCallback(out / "heartbeat.json")
    if resuming:
        # No second critic warmup: hours of PPO have already calibrated the
        # value head, and re-freezing would waste the resume point.
        ratchet.best_step = int(prior.get("best_step", 0) or 0)
        ratchet.misses = int(prior.get("misses", 0) or 0)
        done = int(model.num_timesteps)
        ratchet.next_eval = (done // max(1, int(cfg.eval_every)) + 1) * int(cfg.eval_every)
        warmup = None
        callback = CallbackList([heartbeat, metrics, ratchet])
    else:
        warmup = CriticWarmupCallback(
            min_rollouts=cfg.critic_warmup_rollouts,
            max_rollouts=cfg.critic_warmup_max_rollouts,
            ev_target=cfg.critic_warmup_ev,
        )
        callback = CallbackList([heartbeat, warmup, metrics, ratchet])
    log(f"[ppo] next gate at step {ratchet.next_eval}, prior misses {ratchet.misses}")
    log(f"[ppo] {cfg.total_steps} steps, {cfg.n_envs} envs, reward = "
        f"{cfg.blind_reward:g}*ante/8 per blind + {cfg.boss_bonus:g}*ante/8 boss "
        f"+ {cfg.hands_left_reward:g}/hand + {cfg.interest_reward:g}*$/25 "
        f"+ {cfg.score_progress:g}*chips/target + {cfg.win_bonus:g} win")
    log(f"[ppo] handoff: critic-only for {cfg.critic_warmup_rollouts}-"
        f"{cfg.critic_warmup_max_rollouts} rollouts (EV>{cfg.critic_warmup_ev:g} "
        f"unfreezes early), then KL<= {cfg.kl_beta:g} annealed to 0 over "
        f"{cfg.kl_frac:.0%} of the run; lr {cfg.lr:g}, target_kl {cfg.target_kl:g}")
    # With reset_num_timesteps=False SB3 treats the budget as *additional*
    # steps, so a resume must be handed only what is left of the run.
    budget = int(cfg.total_steps) - (int(model.num_timesteps) if resuming else 0)
    if budget <= 0:
        log(f"[ppo] already at {model.num_timesteps} >= {cfg.total_steps} steps; "
            f"skipping training and re-running the final evaluation")
        budget = 0
    model.learn(total_timesteps=budget, callback=callback,
                progress_bar=False, reset_num_timesteps=not resuming)
    for record in (warmup.history if warmup is not None else []):
        log(f"[warmup] rollout {record['rollout']:d} step {record['step']:d} "
            f"actor {'frozen' if record['frozen'] else 'trainable'} "
            f"(EV {record['explained_variance']})")
    model.save(str(out / "last.zip"))

    # 3. Final held-out validation ---------------------------------------
    best_path = out / "best.zip"
    best = MaskablePPO.load(str(best_path), device="cpu") if best_path.exists() else model
    bc_model = MaskablePPO.load(str(out / "bc.zip"), device="cpu")
    best_final = evaluate_shop_policy(best, final_seeds, name="best-final")
    last_final = evaluate_shop_policy(model, final_seeds, name="last-final")
    bc_final = evaluate_shop_policy(bc_model, final_seeds, name="bc-final")
    teacher_final = evaluate(
        lambda: ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()),
        final_seeds, name="scripted-final", max_games=len(final_seeds),
    )
    log(f"[final] scripted {teacher_final.summary()}")
    log(f"[final] bc       {bc_final.summary()}")
    log(f"[final] last     {last_final.summary()}")
    log(f"[final] best     {best_final.summary()}")

    report: dict[str, Any] = {
        "config": dict(cfg.__dict__),
        "resumed": resuming,
        "dataset": ds_summary,
        "bc": {k: v for k, v in bc.items() if k != "history"},
        "bc_history": bc.get("history", []),
        "gate_history": ratchet.history,
        "metrics_history": metrics.history,
        "warmup_history": warmup.history if warmup is not None else [],
        "bc_kl_mean": float(np.mean(model.bc_kls)) if model.bc_kls else 0.0,
        "best_step": ratchet.best_step,
        "scripted_gate": teacher_gate.as_dict(),
        "bc_gate": bc_gate.as_dict(),
        "scripted_final": teacher_final.as_dict(),
        "bc_final": bc_final.as_dict(),
        "last_final": last_final.as_dict(),
        "best_final": best_final.as_dict(),
        "elapsed_s": time.perf_counter() - t0,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def load_shop_model(path: str | Path) -> MaskablePPO:
    return MaskablePPO.load(str(path), device="cpu")


__all__ = [
    "RatchetEvalCallback",
    "Sb3ShopConfig",
    "Sb3ShopPolicy",
    "ShopMetricsCallback",
    "build_model",
    "evaluate_shop_policy",
    "load_shop_model",
    "make_vec_env",
    "shop_agent_factory",
    "temper_policy",
    "train_shop_sb3",
]
