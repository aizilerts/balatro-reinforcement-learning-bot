"""Behaviour cloning: copy the greedy shopper before any RL happens.

The nudge from the plan: the scripted shopper is not a stranger to the policy,
it is the starting point.  Play a batch of runs with
``ScriptedAgent(GreedyScorePlayer(), HeuristicShopper())``, record
``(observation, legal mask, action)`` at every shop / blind / pack decision,
and fit the same network PPO will use with plain cross-entropy.  The policy
then starts near greedy instead of near random, and PPO only has to improve it.

Recording needs to know *which* flat action the shopper took.  The shopper's
API steps the run directly, so :class:`_LegalCachedRun` is a transparent proxy
that caches ``legal()`` for the duration of one decision and remembers the
action it was handed; the action is then matched by identity against the flat
table built from that same cached list.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut, NextRound, PlayHand, SelectBlind, SkipPack

from rl_upgrade.player import GreedyScorePlayer
from .shop_gym import POLICY_PHASES
from rl_upgrade.shopper import (
    ACTION_DIM,
    HeuristicShopper,
    ShopFeatures,
    legal_actions_indexed,
)
from rl_upgrade.sim import Run


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


@dataclass
class ShopDataset:
    """``(obs, mask, action)`` rows collected from the scripted shopper."""

    obs: np.ndarray
    masks: np.ndarray
    actions: np.ndarray
    seeds: list[str] = field(default_factory=list)
    bosses: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    def concat(self, other: "ShopDataset") -> "ShopDataset":
        return ShopDataset(
            obs=np.concatenate([self.obs, other.obs], axis=0),
            masks=np.concatenate([self.masks, other.masks], axis=0),
            actions=np.concatenate([self.actions, other.actions], axis=0),
            seeds=self.seeds + other.seeds,
            bosses=self.bosses + other.bosses,
        )

    @classmethod
    def empty(cls) -> "ShopDataset":
        return cls(
            obs=np.zeros((0, 0), dtype=np.float32),
            masks=np.zeros((0, ACTION_DIM), dtype=bool),
            actions=np.zeros((0,), dtype=np.int64),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            obs=self.obs,
            masks=self.masks,
            actions=self.actions,
            seeds=np.array(self.seeds, dtype=object),
            bosses=np.array(self.bosses, dtype=np.int64),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ShopDataset":
        with np.load(Path(path), allow_pickle=True) as d:
            return cls(
                obs=d["obs"].astype(np.float32),
                masks=d["masks"].astype(bool),
                actions=d["actions"].astype(np.int64),
                seeds=[str(s) for s in d["seeds"]],
                bosses=[int(b) for b in d["bosses"]],
            )

    def summary(self) -> dict[str, Any]:
        if not len(self):
            return {"decisions": 0, "games": len(self.bosses)}
        return {
            "decisions": len(self),
            "games": len(self.bosses),
            "mean_bosses": float(np.mean(self.bosses)) if self.bosses else 0.0,
            "mean_legal_actions": float(self.masks.sum(axis=1).mean()),
            "action_histogram": {
                int(k): int(v) for k, v in zip(*np.unique(self.actions, return_counts=True))
            },
        }


# ---------------------------------------------------------------------------
# Recording proxy
# ---------------------------------------------------------------------------


class _LegalCachedRun:
    """Stand-in for :class:`Run` that remembers the action the shopper takes.

    ``legal()`` is cached for one decision, so the flat table built by
    :func:`legal_actions_indexed` and the object handed to ``step`` are the
    same instance -- that is what makes the recorded action unambiguous.
    """

    def __init__(self, run: Run) -> None:
        self._run = run
        self._legal: list[Any] | None = None
        self.action: Any = None

    def legal(self) -> list[Any]:
        if self._legal is None:
            self._legal = list(self._run.legal())
        return self._legal

    def step(self, action: Any) -> None:
        self.action = action
        self._run.step(action)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._run, name)


def _index_of(acts: dict[int, Any], action: Any) -> int | None:
    if action is None:
        return None
    for idx, candidate in acts.items():
        if candidate is action:
            return idx
    for idx, candidate in acts.items():  # frozen dataclasses compare by value
        try:
            if candidate == action:
                return idx
        except Exception:
            continue
    return None


def _force_progress(run: Run) -> None:
    phase = run.phase
    defaults = {
        "round_eval": CashOut,
        "shop": NextRound,
        "blind_select": SelectBlind,
        "pack_opening": SkipPack,
    }
    try:
        if phase == "selecting_hand":
            run.step(PlayHand(card_indices=(0,)))
        elif phase in defaults:
            run.step(defaults[phase]())
    except IllegalActionError:
        pass


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


def collect_greedy_shops(
    seeds: Sequence[str],
    features: ShopFeatures | None = None,
    shopper: Any = None,
    player: Any = None,
    max_engine_steps: int = 4000,
    progress: bool = False,
) -> ShopDataset:
    """Play ``seeds`` with the scripted shopper and record its decisions.

    The player (greedy) plays every hand; only the shopper's decisions become
    samples.  Every run is exactly as strong as the recorded greedy baseline,
    so the dataset's mean bosses is the BC ceiling, not a guess.
    """
    features = features or ShopFeatures()
    shopper = shopper or HeuristicShopper()
    player = player or GreedyScorePlayer()

    obs_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    act_rows: list[int] = []
    game_seeds: list[str] = []
    game_bosses: list[int] = []

    for gi, seed in enumerate(seeds):
        run = Run.new(seed)
        stalls = 0
        while not run.done and run.steps < max_engine_steps:
            phase = run.phase
            before = run.steps
            if phase in POLICY_PHASES:
                rec = _LegalCachedRun(run)
                acts = legal_actions_indexed(rec)
                if acts:
                    obs = features.encode(rec, acts)
                    mask = np.zeros(ACTION_DIM, dtype=bool)
                    mask[list(acts)] = True
                    try:
                        if phase == "blind_select":
                            shopper.select_blind(rec)
                        elif phase == "shop":
                            shopper.shop_action(rec)
                        else:
                            shopper.pack_action(rec)
                    except IllegalActionError:
                        pass
                    idx = _index_of(acts, rec.action)
                    if idx is not None:
                        obs_rows.append(np.asarray(obs, dtype=np.float32))
                        mask_rows.append(mask)
                        act_rows.append(idx)
            elif phase == "selecting_hand":
                try:
                    player.act(run)
                except IllegalActionError:
                    pass
            elif phase == "round_eval":
                try:
                    run.step(CashOut())
                except IllegalActionError:
                    pass
            else:
                break
            if run.steps == before:
                stalls += 1
                _force_progress(run)
                if stalls > 20:
                    break
            else:
                stalls = 0

        game_seeds.append(str(seed))
        game_bosses.append(int(getattr(run, "_bosses_cleared", 0)))
        if progress and (gi + 1) % 10 == 0:
            print(f"  [bc] {gi + 1}/{len(seeds)} games, {len(act_rows)} decisions")

    if not act_rows:
        return ShopDataset.empty()
    return ShopDataset(
        obs=np.stack(obs_rows).astype(np.float32),
        masks=np.stack(mask_rows).astype(bool),
        actions=np.asarray(act_rows, dtype=np.int64),
        seeds=game_seeds,
        bosses=game_bosses,
    )


# ---------------------------------------------------------------------------
# Supervised fit on the SB3 policy
# ---------------------------------------------------------------------------


def masked_accuracy(
    policy: Any,
    obs: torch.Tensor,
    masks: np.ndarray,
    actions: torch.Tensor,
    chunk: int = 4096,
) -> float:
    """Fraction of rows where the policy's masked argmax matches the teacher."""
    n = int(actions.shape[0])
    if n == 0:
        return 0.0
    correct = 0
    was_training = policy.training
    policy.set_training_mode(False)
    try:
        with torch.no_grad():
            for start in range(0, n, chunk):
                o = obs[start : start + chunk]
                m = masks[start : start + chunk]
                a = actions[start : start + chunk]
                out = policy(o, deterministic=True, action_masks=m)
                raw = out[0] if isinstance(out, tuple) else out
                pred = raw if raw.dtype in (torch.int64, torch.int32) else raw.argmax(dim=-1)
                correct += int((pred.reshape(-1) == a).sum().item())
    finally:
        policy.set_training_mode(was_training)
    return correct / n


def masked_entropy(policy: Any, obs: torch.Tensor, masks: np.ndarray, chunk: int = 4096) -> float:
    """Mean entropy of the masked policy over a dataset, in nats.

    The number that says whether BC left room to explore: a near-zero entropy
    means the policy is ~certain about every shop action and PPO will never
    sample the alternatives the interest reward is meant to pay for.
    """
    n = int(obs.shape[0])
    if n == 0:
        return 0.0
    was_training = policy.training
    policy.set_training_mode(False)
    total = 0.0
    try:
        with torch.no_grad():
            for start in range(0, n, chunk):
                dist = policy.get_distribution(
                    obs[start : start + chunk], action_masks=masks[start : start + chunk]
                )
                probs = dist.distribution.probs.clamp_min(1e-12)
                total += float((-probs * torch.log(probs)).sum(dim=-1).sum().item())
    finally:
        policy.set_training_mode(was_training)
    return total / n


def _masked_ce(policy: Any, dataset: ShopDataset, label_smoothing: float) -> float:
    """Smoothed cross-entropy on a held-out set, without touching the weights."""
    if not len(dataset):
        return float("nan")
    obs = torch.as_tensor(np.asarray(dataset.obs, dtype=np.float32))
    actions = torch.as_tensor(np.asarray(dataset.actions, dtype=np.int64))
    masks = np.asarray(dataset.masks, dtype=bool)
    eps = float(label_smoothing)
    was_training = policy.training
    policy.set_training_mode(False)
    total, seen = 0.0, 0
    try:
        with torch.no_grad():
            for start in range(0, len(dataset), 2048):
                b_obs = obs[start : start + 2048]
                b_actions = actions[start : start + 2048]
                b_masks = masks[start : start + 2048]
                _, log_prob, _ = policy.evaluate_actions(
                    b_obs, b_actions, action_masks=b_masks
                )
                nll = -log_prob.mean()
                if eps > 0.0:
                    probs = policy.get_distribution(
                        b_obs, action_masks=b_masks
                    ).distribution.probs.clamp_min(1e-8)
                    legal = torch.as_tensor(np.asarray(b_masks, dtype=bool))
                    mean_logp = (torch.log(probs) * legal).sum(dim=-1) / legal.sum(dim=-1)
                    loss = (1.0 - eps) * nll + eps * (-mean_logp.mean())
                else:
                    loss = nll
                total += float(loss.item()) * len(b_actions)
                seen += len(b_actions)
    finally:
        policy.set_training_mode(was_training)
    return total / max(seen, 1)


def behaviour_clone(
    model: Any,
    dataset: ShopDataset,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 1e-3,
    max_grad_norm: float = 0.5,
    label_smoothing: float = 0.0,
    val_dataset: ShopDataset | None = None,
    patience: int = 0,
    min_delta: float = 0.0,
    seed: int = 0,
    verbose: bool = False,
) -> dict[str, Any]:
    """Fit ``model.policy`` to the recorded greedy actions (cross-entropy).

    Runs on the policy SB3 will train, so there is no weight surgery and no
    second network: the BC warm start *is* the PPO starting point.
    """
    if not len(dataset):
        return {"epochs": 0, "loss": float("nan"), "accuracy": 0.0, "history": []}

    policy = model.policy
    policy.set_training_mode(True)
    eps = float(label_smoothing)
    if not 0.0 <= eps < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(lr), eps=1e-5)
    obs = torch.as_tensor(np.asarray(dataset.obs, dtype=np.float32))
    actions = torch.as_tensor(np.asarray(dataset.actions, dtype=np.int64))
    masks = np.asarray(dataset.masks, dtype=bool)
    rng = np.random.default_rng(seed)
    n = len(dataset)
    history: list[dict[str, float]] = []
    # Early stopping on held-out runs.  A deterministic teacher lets plain BC
    # keep polishing the runs it has seen while drifting off the ones it has
    # not -- the gap the VAL diagnostic measured at ~15 points.
    use_val = val_dataset is not None and len(val_dataset) > 0
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    stale = 0
    stopped_early = False

    for epoch in range(1, int(epochs) + 1):
        order = rng.permutation(n)
        total, seen = 0.0, 0
        for start in range(0, n, int(batch_size)):
            idx = order[start : start + int(batch_size)]
            b_obs = obs[idx]
            b_actions = actions[idx]
            b_masks = masks[idx]
            # evaluate_actions applies the mask inside the categorical, so the
            # loss only ever moves probability between legal actions.
            _, log_prob, _ = policy.evaluate_actions(
                b_obs, b_actions, action_masks=b_masks
            )
            nll = -log_prob.mean()
            if eps > 0.0:
                # Smooth over the *legal* set only.  The greed teacher is
                # deterministic, so plain cross-entropy drives every other
                # legal shop action to ~0 probability, and PPO can then never
                # sample "leave the shop with $15" to discover the interest
                # term it is paid for.
                probs = policy.get_distribution(
                    b_obs, action_masks=b_masks
                ).distribution.probs.clamp_min(1e-8)
                legal = torch.as_tensor(np.asarray(b_masks, dtype=bool))
                mean_logp = (torch.log(probs) * legal).sum(dim=-1) / legal.sum(dim=-1)
                loss = (1.0 - eps) * nll + eps * (-mean_logp.mean())
            else:
                loss = nll
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()
            total += float(loss.item()) * len(idx)
            seen += len(idx)
        acc = masked_accuracy(policy, obs, masks, actions)
        row: dict[str, float] = {
            "epoch": epoch, "loss": total / max(seen, 1), "accuracy": acc,
        }
        if use_val:
            val_loss = _masked_ce(policy, val_dataset, eps)
            row["val_loss"] = val_loss
            row["val_accuracy"] = masked_accuracy(
                policy,
                torch.as_tensor(np.asarray(val_dataset.obs, dtype=np.float32)),
                np.asarray(val_dataset.masks, dtype=bool),
                torch.as_tensor(np.asarray(val_dataset.actions, dtype=np.int64)),
            )
            if val_loss < best_val - float(min_delta):
                best_val, best_epoch, stale = val_loss, epoch, 0
                best_state = copy.deepcopy(policy.state_dict())
            else:
                stale += 1
        history.append(row)
        if verbose:
            extra = ""
            if use_val:
                extra = (f" | val loss {row['val_loss']:.4f}"
                         f" match {row['val_accuracy']:.1%}")
            print(f"  [bc] epoch {epoch:2d}/{epochs} loss {row['loss']:.4f} "
                  f"greedy-match {acc:.1%}{extra}")
        policy.set_training_mode(True)
        if use_val and patience > 0 and stale >= int(patience):
            stopped_early = True
            break

    # Keep the epoch that generalised, not the last one that fit hardest.
    if best_state is not None:
        policy.load_state_dict(best_state)
        policy.set_training_mode(True)

    stats: dict[str, Any] = {
        "epochs": len(history),
        "loss": history[-1]["loss"],
        "accuracy": history[-1]["accuracy"],
        "entropy": masked_entropy(policy, obs, masks),
        "label_smoothing": eps,
        "history": history,
        "rows": n,
        "games": len(dataset.bosses),
        "best_epoch": best_epoch or len(history),
        "stopped_early": stopped_early,
    }
    if use_val:
        stats["val_rows"] = len(val_dataset)
        stats["val_loss"] = best_val
        stats["val_accuracy"] = masked_accuracy(
            policy,
            torch.as_tensor(np.asarray(val_dataset.obs, dtype=np.float32)),
            np.asarray(val_dataset.masks, dtype=bool),
            torch.as_tensor(np.asarray(val_dataset.actions, dtype=np.int64)),
        )
    return stats


__all__ = [
    "ShopDataset",
    "behaviour_clone",
    "collect_greedy_shops",
    "masked_accuracy",
    "masked_entropy",
]
