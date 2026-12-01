"""The training loop: bootstrap -> train V -> search -> retrain -> repeat.

```
data = play_games(greedy_player, heuristic_shopper)      # bootstrap
V = train_value(data)
for k in range(iterations):
    games = play_games(search_player(V), shopper,
                       starts=full_runs + checkpoint_restarts)
    V = train_value(recent(games))        # outcome labels at every boundary
    shopper = improve_shopper(shopper, games, lookahead_with(V))
    evaluate(on=validation_seeds)
```

Fresh games and checkpoint restarts are both collected: without restarts the
agent almost never practises antes 7-8, because the early agent never gets
there.  Old generations are kept in a replay deque and mixed with the recent
games, and training seeds are weighted toward the ones the agent recently
lost on.  Validation seeds only; the test seeds are never touched here.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .evaluate import VAL_SEEDS, EvalReport, evaluate, greedy_agent_factory
from .features import StateEncoder, context_from_run
from .player import GreedyScorePlayer, SearchPlayer
from .runner import EpisodeResult, ScriptedAgent, play_run
from .shopper import HeuristicShopper, ShopEnv, ShopFeatures
from .value import SampleBatch, ValueEnsemble, train_value


# ---------------------------------------------------------------------------
# Per-blind runway labels
# ---------------------------------------------------------------------------


def runway_labels(
    ratios: Sequence[float],
    cap: float = 16.0,
    floor_slope: float = 0.02,
) -> list[float]:
    """Blinds of surplus left at each blind, from the run's log-surplus slope.

    A build that clears at 3x and decays 40% per blind has little runway even
    while it looks strong; one at 1.3x with a flat slope has a lot.  This is
    the per-blind counterpart of "ante reached": dense, and it distinguishes a
    build that is about to stall from one that is merely close.

    ``ratios`` are cleared-blind scores over their targets, in play order.
    """
    vals = [math.log(max(float(r), 1e-6)) for r in ratios]
    if len(vals) < 2:
        return [cap] * len(vals)
    xs = list(range(len(vals)))
    mx = sum(xs) / len(xs)
    my = sum(vals) / len(vals)
    denom = sum((i - mx) ** 2 for i in xs)
    slope = (sum((i - mx) * (v - my) for i, v in zip(xs, vals)) / denom) if denom else 0.0
    if slope >= -floor_slope:
        return [cap] * len(vals)
    return [min(cap, max(0.0, v / (-slope))) for v in vals]


# ---------------------------------------------------------------------------
# Dataset collection
# ---------------------------------------------------------------------------


class GameCollector:
    """Observer that turns a run into outcome-labelled training samples.

    Records at every blind select / shop / pack decision and every ``stride``-th
    hand decision.  Also saves at most one mid-run snapshot per ante >= 5 into
    the checkpoint archive, which is where restart games come from.
    """

    def __init__(
        self,
        encoder: StateEncoder,
        game_id: int,
        stride: int = 4,
        max_samples: int = 64,
        archive: "CheckpointArchive | None" = None,
        label_ante: int = 6,
        label_mode: str = "ante",
    ) -> None:
        self.encoder = encoder
        self.game_id = game_id
        self.stride = stride
        self.max_samples = max_samples
        self.archive = archive
        self.label_ante = int(label_ante)
        self.label_mode = str(label_mode)
        self.features: list[Any] = []
        self.antes: list[int] = []
        self.decisions = 0
        self._saved_antes: set[int] = set()
        # Per-blind tracking for the runway label.  `blind.chips` is empty at
        # blind select and zeroed by round_eval, so the target is captured
        # during the first hand and paired with the score when the blind ends.
        self._targets: dict[tuple[int, int], float] = {}
        self._rows: list[dict[str, Any]] = []
        self._row_index: dict[tuple[int, int], int] = {}
        self._sample_keys: list[tuple[int, int]] = []

    def __call__(self, run: Any) -> None:
        if run.done:
            return
        phase = run.phase
        key = (int(run.ante), int(run.round))
        # Track every blind, even after the sample cap: the runway label is a
        # property of the whole run, so a truncated sample list must not
        # truncate the surplus trajectory.
        # Archive before the sample cap.  ``max_samples`` is reached around
        # ante 2-3, so checking it first silently suppressed every ante >= 5
        # snapshot -- exactly the states restart training exists to practise.
        if (
            self.archive is not None
            and phase == "blind_select"
            and run.ante >= 5
            and run.ante not in self._saved_antes
        ):
            self._saved_antes.add(run.ante)
            try:
                self.archive.add(run.snapshot(), run.ante, run.seed)
            except Exception:
                pass
        if phase == "selecting_hand":
            if key not in self._targets:
                try:
                    target = float(run.game.blind.chips)
                    if target > 0:
                        self._targets[key] = target
                except Exception:
                    pass
        elif phase == "round_eval" and key not in self._row_index:
            target = self._targets.get(key)
            if target:
                try:
                    score = float(run.game.chips)
                    hands = int(getattr(run.game, "hands_left", 0) or 0)
                except Exception:
                    score, hands = 0.0, 0
                self._row_index[key] = len(self._rows)
                self._rows.append({"key": key, "ratio": score / target,
                                   "hands_left": hands})

        if len(self.features) >= self.max_samples:
            return
        self.decisions += 1
        if phase == "selecting_hand" and (self.decisions % self.stride) != 0:
            return
        try:
            self.features.append(self.encoder.encode(run, context_from_run(run)))
            self.antes.append(int(run.ante))
            self._sample_keys.append(key)
        except Exception:
            return

    def finish(self, result: EpisodeResult, weight: float = 1.0) -> SampleBatch | None:
        if not self.features:
            return None
        n = len(self.features)
        if self.label_mode == "win":
            labels = [1.0 if result.won else 0.0] * n
        elif self.label_mode == "ante":
            labels = [1.0 if result.ante_reached >= self.label_ante else 0.0] * n
        else:  # relative: did the run get past the ante this state was in?
            cur = self.antes[:n]
            labels = [1.0 if (result.ante_reached > a or result.won) else 0.0 for a in cur]
            labels.extend([0.0] * (n - len(labels)))
        ratios = [r["ratio"] for r in self._rows]
        runways = runway_labels(ratios)
        runway_by_key = {r["key"]: runways[i] for i, r in enumerate(self._rows)}
        ratio_by_key = {r["key"]: r["ratio"] for r in self._rows}
        keys = self._sample_keys[:n]
        return SampleBatch.from_features(
            self.features,
            labels=labels,
            antes=[result.ante_reached] * n,
            game_ids=[self.game_id] * n,
            weights=[weight] * n,
            cur_antes=self.antes[:n],
            # A state in the blind where the run died has no cleared ratio:
            # its runway is zero, which is the label that says "this is it".
            runways=[runway_by_key.get(k, 0.0) for k in keys],
            surpluses=[ratio_by_key.get(k, float("nan")) for k in keys],
        )


class CheckpointArchive:
    """Bounded store of mid-run snapshots for restart training."""

    def __init__(self, maxlen: int = 24) -> None:
        self.items: deque[tuple[dict, int, str]] = deque(maxlen=maxlen)

    def add(self, snapshot: dict, ante: int, seed: str) -> None:
        self.items.append((snapshot, ante, seed))

    def sample(self, rng: random.Random, k: int) -> list[tuple[dict, int, str]]:
        if not self.items:
            return []
        k = min(k, len(self.items))
        return rng.sample(list(self.items), k)

    def __len__(self) -> int:
        return len(self.items)


def play_game(
    agent: Any,
    seed: str,
    encoder: StateEncoder,
    game_id: int,
    archive: CheckpointArchive | None = None,
    stride: int = 4,
    weight: float = 1.0,
    run: Any = None,
    label_ante: int = 6,
    label_mode: str = "ante",
) -> tuple[EpisodeResult, SampleBatch | None]:
    collector = GameCollector(encoder, game_id, stride=stride, archive=archive,
                              label_ante=label_ante, label_mode=label_mode)
    result = play_run(agent, seed, run=run, observer=collector)
    return result, collector.finish(result, weight=weight)


def play_many(
    agent_factory: Callable[[], Any],
    seeds: Sequence[str],
    encoder: StateEncoder,
    game_id_start: int = 0,
    archive: CheckpointArchive | None = None,
    weight_fn: Callable[[str], float] | None = None,
    progress: bool = False,
    name: str = "",
    label_ante: int = 6,
    label_mode: str = "ante",
) -> tuple[list[EpisodeResult], SampleBatch | None]:
    results: list[EpisodeResult] = []
    batches: list[SampleBatch] = []
    for i, seed in enumerate(seeds):
        w = weight_fn(seed) if weight_fn else 1.0
        res, batch = play_game(
            agent_factory(), seed, encoder, game_id_start + i, archive=archive, weight=w,
            label_ante=label_ante, label_mode=label_mode,
        )
        results.append(res)
        if batch is not None and len(batch):
            batches.append(batch)
        if progress and (i + 1) % 10 == 0:
            print(f"  {name or 'runs'}: {i + 1}/{len(seeds)}")
    return results, (SampleBatch.concat(batches) if batches else None)


def play_restarts(
    agent_factory: Callable[[], Any],
    archive: CheckpointArchive,
    n: int,
    encoder: StateEncoder,
    rng: random.Random,
    game_id_start: int = 10_000,
    label_ante: int = 6,
    label_mode: str = "ante",
) -> tuple[list[EpisodeResult], SampleBatch | None]:
    """Resume saved mid-run situations so antes 5-8 get practised."""
    picks = archive.sample(rng, n)
    results: list[EpisodeResult] = []
    batches: list[SampleBatch] = []
    for i, (snap, ante, seed) in enumerate(picks):
        collector = GameCollector(encoder, game_id_start + i, stride=3,
                                  label_ante=label_ante, label_mode=label_mode)
        from .sim import Run

        try:
            run = Run.from_snapshot(snap)
        except Exception:
            continue
        res = play_run(agent_factory(), f"{seed}_restart_{i}", run=run, observer=collector)
        results.append(res)
        b = collector.finish(res)
        if b is not None and len(b):
            batches.append(b)
    return results, (SampleBatch.concat(batches) if batches else None)


# ---------------------------------------------------------------------------
# Seed weighting
# ---------------------------------------------------------------------------


class SeedWeights:
    """Weight training seeds toward the ones the agent recently lost."""

    def __init__(self, lost_boost: float = 3.0) -> None:
        self.lost_boost = lost_boost
        self.lost: Counter[str] = Counter()

    def update(self, results: Iterable[EpisodeResult]) -> None:
        for r in results:
            if not r.won:
                self.lost[r.seed] += 1

    def weight(self, seed: str) -> float:
        return self.lost_boost if self.lost.get(seed, 0) > 0 else 1.0

    def prioritised(self, seeds: Sequence[str], n: int, rng: random.Random) -> list[str]:
        """A batch that always includes some recently-lost seeds."""
        seeds = list(seeds)
        lost = [s for s in seeds if self.lost.get(s, 0) > 0]
        take_lost = min(len(lost), max(1, n // 3))
        chosen = rng.sample(lost, take_lost) if lost and take_lost else []
        rest = [s for s in seeds if s not in set(chosen)]
        rng.shuffle(rest)
        chosen.extend(rest[: max(0, n - len(chosen))])
        return chosen[:n]


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------


@dataclass
class LoopConfig:
    bootstrap_games: int = 40
    iterations: int = 3
    games_per_iter: int = 40
    val_games: int = 20
    value_models: int = 3
    value_epochs: int = 30
    value_lr: float = 1e-3
    replay_generations: int = 2
    checkpoint_restarts: int = 8
    shopper_steps: int = 0          # 0 keeps the scripted shopper
    shopper_lookahead_games: int = 0
    shopper_rollout: int = 256
    shopper_bc_games: int = 6       # behaviour-clone the scripted shopper
    gate_games: int = 30            # held-out validation games for the gate
    gate_tolerance: float = 0.05    # a5/6 score units (game = 2 if a6, 1 if a5)
    gate_ante_guard: float = 0.4    # still reject a big mean-ante drop
    label_ante: int = 6             # for label_mode="ante": reached this ante
    label_mode: str = "ante"        # win | ante | relative (advance one ante)
    rank_coef: float = 0.5          # within-ante pairwise ranking loss weight
    gate_seed_offset: int = 20      # gate seeds start here in VAL_SEEDS
    search_samples: int = 8
    search_budget: int = 32
    epsilon: float = 0.10
    seed: int = 0
    out_dir: str = "rl_upgrade/runs"
    train_seeds: Sequence[str] | None = None


def shopper_accepted(incumbent_mean: float, candidate_mean: float, tolerance: float) -> bool:
    """Install a new shopper only if it does not drop the gate's mean ante."""
    return float(candidate_mean) >= float(incumbent_mean) - float(tolerance)


def _a56(ante: int) -> int:
    """Per-game reach score: 2 for ante 6+, 1 for ante 5, 0 below."""
    return 2 if ante >= 6 else (1 if ante >= 5 else 0)


def _a56_mean(results: Sequence[EpisodeResult]) -> float:
    return float(np.mean([_a56(r.ante_reached) for r in results])) if results else 0.0


@dataclass
class RatchetDecision:
    accepted: bool
    incumbent_a56: float
    candidate_a56: float
    paired_delta: float
    paired_ante_delta: float
    incumbent_ante: float
    candidate_ante: float
    reach_improved: bool
    ante_improved: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def ratchet_decision(
    incumbent: Sequence[EpisodeResult],
    candidate: Sequence[EpisodeResult],
    tolerance: float = 0.05,
    ante_guard: float = 0.4,
    ante_gain: float = 0.2,
) -> RatchetDecision:
    """Paired ratchet on ante-5/6 reach and mean ante.

    Both lists must come from the same seeds in the same order, so the delta is
    per seed and seed luck cancels.  A candidate is accepted only if it does
    not lose more than ``tolerance`` of the 0-2 reach score and does not drop
    mean ante by more than ``ante_guard``.  It counts as a genuine improvement
    if it gains reach, or if the *paired* mean ante rises by ``ante_gain``.
    """
    if not incumbent or len(incumbent) != len(candidate):
        return RatchetDecision(False, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, False, False, "unpaired")
    inc_score = _a56_mean(incumbent)
    cand_score = _a56_mean(candidate)
    inc_ante = float(np.mean([r.ante_reached for r in incumbent]))
    cand_ante = float(np.mean([r.ante_reached for r in candidate]))
    delta = cand_score - inc_score
    ante_delta = cand_ante - inc_ante
    reach_improved = delta > 1e-9
    ante_improved = ante_delta >= float(ante_gain)
    if delta < -float(tolerance):
        return RatchetDecision(False, inc_score, cand_score, delta, ante_delta, inc_ante,
                               cand_ante, reach_improved, ante_improved, "ante 5/6 reach down")
    if ante_delta < -float(ante_guard):
        return RatchetDecision(False, inc_score, cand_score, delta, ante_delta, inc_ante,
                               cand_ante, reach_improved, ante_improved, "mean ante down")
    return RatchetDecision(True, inc_score, cand_score, delta, ante_delta, inc_ante,
                           cand_ante, reach_improved, ante_improved, "ok")


def run_loop(cfg: LoopConfig | None = None, verbose: bool = True) -> dict[str, Any]:
    cfg = cfg or LoopConfig()
    rng = random.Random(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    encoder = StateEncoder()
    archive = CheckpointArchive()
    weights = SeedWeights()
    train_seeds = list(cfg.train_seeds or [f"TRAIN_{i:04d}" for i in range(400)])
    history: list[dict[str, Any]] = []
    replay: deque[SampleBatch] = deque(maxlen=max(1, cfg.replay_generations))
    t_start = time.perf_counter()

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    # ---- bootstrap -------------------------------------------------------
    log(f"[bootstrap] {cfg.bootstrap_games} games with the scripted player + shopper")
    boot_factory = greedy_agent_factory(shopper=True)
    seeds = train_seeds[: cfg.bootstrap_games]
    results, batch = play_many(boot_factory, seeds, encoder, 0, archive=archive,
                               progress=verbose, name="bootstrap",
                               label_ante=cfg.label_ante, label_mode=cfg.label_mode)
    weights.update(results)
    if batch is None or len(batch) < 8:
        raise RuntimeError("bootstrap produced no training samples")
    log(f"[bootstrap] win rate {sum(r.won for r in results)}/{len(results)}, "
        f"{len(batch)} samples")

    value, rep = train_value(
        batch, n_models=cfg.value_models, epochs=cfg.value_epochs, lr=cfg.value_lr,
        seed=cfg.seed, verbose=False, label_mode=cfg.label_mode,
        label_ante=cfg.label_ante, rank_coef=cfg.rank_coef,
    )
    value.save(str(out / "value_0.pt"))
    log(f"[value 0] brier={rep.val_brier:.4f} ece={rep.val_ece:.4f} "
        f"auc={rep.val_auc:.3f} T={rep.temperature:.2f}")

    shopper: Any = HeuristicShopper()

    # ---- iterations ------------------------------------------------------
    for it in range(1, cfg.iterations + 1):
        player = SearchPlayer(
            value=value, samples=cfg.search_samples, budget=cfg.search_budget,
            epsilon=cfg.epsilon, seed=cfg.seed + it,
        )
        factory = lambda p=player, s=shopper: ScriptedAgent(p, s)  # noqa: E731

        chosen = weights.prioritised(train_seeds, cfg.games_per_iter, rng)
        log(f"\n[iter {it}] {len(chosen)} full runs + "
            f"{cfg.checkpoint_restarts} checkpoint restarts")
        results, batch = play_many(
            factory, chosen, encoder, 1000 * it, archive=archive,
            weight_fn=weights.weight, progress=verbose, name=f"iter{it}",
            label_ante=cfg.label_ante, label_mode=cfg.label_mode,
        )
        restarts, rb = play_restarts(
            factory, archive, cfg.checkpoint_restarts, encoder, rng,
            game_id_start=500_000 + 1000 * it, label_ante=cfg.label_ante,
            label_mode=cfg.label_mode,
        )
        results.extend(restarts)
        weights.update(results)
        batches = [b for b in (batch, rb) if b is not None and len(b)]
        if not batches:
            log("[iter] no samples; stopping")
            break
        recent = SampleBatch.concat(batches)
        replay.append(recent)
        training = SampleBatch.concat([recent] + list(replay))

        value, rep = train_value(
            training, n_models=cfg.value_models, epochs=cfg.value_epochs,
            lr=cfg.value_lr, seed=cfg.seed + it, verbose=False,
            label_mode=cfg.label_mode, label_ante=cfg.label_ante,
            rank_coef=cfg.rank_coef,
        )
        value.save(str(out / f"value_{it}.pt"))
        log(f"[value {it}] {len(training)} samples (recent {len(recent)}) "
            f"brier={rep.val_brier:.4f} ece={rep.val_ece:.4f} auc={rep.val_auc:.3f} "
            f"T={rep.temperature:.2f}")

        gate_info: dict[str, Any] | None = None
        if cfg.shopper_steps > 0:
            candidate = improve_shopper(
                cfg, value, archive, encoder, rng, out, it, log,
                previous=shopper,
            )
            if cfg.gate_games > 0:
                gate_seeds = list(VAL_SEEDS[
                    cfg.gate_seed_offset: cfg.gate_seed_offset + cfg.gate_games
                ])
                incumbent_rep = evaluate(
                    lambda p=player, s=shopper: ScriptedAgent(p, s),
                    gate_seeds, name="gate-incumbent", max_games=cfg.gate_games,
                )
                cand_rep = evaluate(
                    lambda p=player, s=candidate: ScriptedAgent(p, s),
                    gate_seeds, name="gate-candidate", max_games=cfg.gate_games,
                )
                dec = ratchet_decision(
                    incumbent_rep.results, cand_rep.results,
                    tolerance=cfg.gate_tolerance, ante_guard=cfg.gate_ante_guard,
                )
                gate_info = dec.as_dict()
                gate_info["seeds"] = len(gate_seeds)
                gate_info["new_best"] = bool(dec.accepted and dec.paired_delta > 0)
                log(f"[gate {it}] a5/6 {dec.incumbent_a56:.2f} -> {dec.candidate_a56:.2f} "
                    f"(paired {dec.paired_delta:+.2f}), mean ante {dec.incumbent_ante:.2f} -> "
                    f"{dec.candidate_ante:.2f} -> "
                    f"{'accept' if dec.accepted else 'keep incumbent (' + dec.reason + ')'}")
                if dec.accepted:
                    shopper = candidate
            else:
                shopper = candidate

        val = evaluate(
            lambda p=player, s=shopper: ScriptedAgent(p, s),
            VAL_SEEDS, name=f"iter{it}", max_games=cfg.val_games,
        )
        log(f"[val {it}] {val.summary()}")
        log(f"[val {it}] ante reach: " +
            " ".join(f"a{a}:{val.ante_reach.get(a, 0):.0%}" for a in range(1, 9)))
        if val.death_blinds:
            top = list(val.death_blinds.items())[:5]
            log(f"[val {it}] deaths: " + ", ".join(f"{k or '?'}x{v}" for k, v in top))

        history.append({
            "iteration": it,
            "train_games": len(results),
            "train_wins": sum(r.won for r in results),
            "restart_games": len(restarts),
            "samples": len(training),
            "value": rep.as_dict(),
            "gate": gate_info,
            "val": val.as_dict(),
            "elapsed_s": time.perf_counter() - t_start,
        })
        (out / "history.json").write_text(json.dumps(history, indent=2, default=str))

    return {
        "history": history,
        "value": value,
        "shopper": shopper,
        "archive": archive,
        "elapsed_s": time.perf_counter() - t_start,
    }


def improve_shopper(
    cfg: LoopConfig,
    value: ValueEnsemble,
    archive: CheckpointArchive,
    encoder: StateEncoder,
    rng: random.Random,
    out: Path,
    iteration: int,
    log: Callable[[str], None],
    previous: Any = None,
) -> Any:
    """PPO + lookahead behaviour cloning, starting from the current policy."""
    from .ppo import (
        PPOConfig, ShopPolicyAgent, ShopPolicyNet, concat_bc, heuristic_bc_dataset,
        lookahead_dataset, train_shop_ppo,
    )

    env = ShopEnv(
        GreedyScorePlayer(), value=value,
        features=ShopFeatures(n_test_drive=0), seed=cfg.seed + iteration,
    )
    labels = None
    if cfg.shopper_lookahead_games > 0:
        log(f"[shopper {iteration}] collecting lookahead labels "
            f"({cfg.shopper_lookahead_games} games)")
        labels = lookahead_dataset(
            lambda: ShopEnv(GreedyScorePlayer(), value=value, seed=cfg.seed + iteration),
            value, GreedyScorePlayer(),
            n_games=cfg.shopper_lookahead_games, top_k=4,
            seed_prefix=f"LOOK{iteration}",
        )
        log(f"[shopper {iteration}] {len(labels[2])} lookahead labels")

    expert_bc = None
    if cfg.shopper_bc_games > 0:
        expert_bc = heuristic_bc_dataset(
            n_games=cfg.shopper_bc_games, seed=cfg.seed + iteration,
        )
        log(f"[shopper {iteration}] {len(expert_bc[2])} expert labels")

    # The expert labels are the prior; lookahead labels are the improvement.
    bc = concat_bc(labels, expert_bc)

    ppo_cfg = PPOConfig(
        rollout_steps=cfg.shopper_rollout,
        total_steps=cfg.shopper_steps,
        seed=cfg.seed + iteration,
        bc_coef=0.5 if bc is not None else 0.0,
    )
    policy, hist = train_shop_ppo(env, ppo_cfg, seed_prefix=f"SHOP{iteration}",
                                  bc_samples=bc, verbose=False)
    torch_path = out / f"shopper_{iteration}.pt"
    import torch

    torch.save({"state_dict": policy.state_dict(), "obs_dim": policy.obs_dim,
                "n_actions": policy.n_actions, "history": hist}, str(torch_path))
    log(f"[shopper {iteration}] trained {cfg.shopper_steps} steps, "
        f"{hist[-1]['wins'] if hist else 0} wins in the last rollout; saved {torch_path.name}")
    return ShopPolicyAgent(policy, greedy=True)


@dataclass
class LongShopperConfig:
    """One long, persistent PPO run with periodic ratcheted validation."""

    total_steps: int = 100_000
    rollout_steps: int = 512
    eval_every: int = 20_000
    eval_games: int = 30
    eval_seed_offset: int = 20
    final_games: int = 20
    bc_games: int = 20
    value_path: str = ""
    search_player: bool = False
    ante_gain: float = 0.2      # paired mean-ante gain that counts as better
    eval_patience: int = 2      # stop after this many evals without a best
    lr: float = 3e-4
    lr_final_frac: float = 0.1
    seed: int = 0
    out_dir: str = "runs/shopper_long"


def _eval_shopper(shopper: Any, seeds: Sequence[str], player_factory: Callable[[], Any],
                  name: str) -> EvalReport:
    def make(s: Any = shopper, pf: Callable[[], Any] = player_factory) -> Any:
        return ScriptedAgent(pf(), s)

    return evaluate(make, seeds, name=name, max_games=len(seeds))


def train_persistent_shopper(cfg: LongShopperConfig, verbose: bool = True) -> dict[str, Any]:
    """Train one shopper for a long budget, keeping the best by a5/6 reach.

    Unlike :func:`run_loop`, the policy and optimizer persist for the whole run
    and validation never replaces them with something worse: the scripted
    shopper is the starting best, and a checkpoint is saved only when a
    periodic candidate strictly improves ante-5/6 reach on the gate seeds.
    """
    import torch

    from .ppo import (
        PPOConfig, ShopPolicyAgent, ShopPolicyNet, heuristic_bc_dataset, train_shop_ppo,
    )

    t0 = time.perf_counter()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    value = ValueEnsemble.load(cfg.value_path) if cfg.value_path else None

    def player_factory() -> Any:
        if cfg.search_player:
            return SearchPlayer(value=value, samples=4, budget=16)
        return GreedyScorePlayer()

    eval_seeds = list(VAL_SEEDS[cfg.eval_seed_offset: cfg.eval_seed_offset + cfg.eval_games])
    final_seeds = list(VAL_SEEDS[: cfg.final_games])

    scripted = HeuristicShopper()
    base_gate = _eval_shopper(scripted, eval_seeds, player_factory, "scripted-gate")
    base_final = _eval_shopper(scripted, final_seeds, player_factory, "scripted-final")
    best_results = list(base_gate.results)
    best_a56 = _a56_mean(best_results)
    best_state: dict[str, Any] | None = None
    best_step = 0
    history: list[dict[str, Any]] = []
    if verbose:
        print(f"[long] scripted gate a5/6 {best_a56:.2f}, mean ante {base_gate.mean_ante:.2f}")

    bc = heuristic_bc_dataset(n_games=cfg.bc_games, seed=cfg.seed)
    if verbose:
        print(f"[long] {len(bc[2])} expert labels")

    policy = ShopPolicyNet()
    ppo_cfg = PPOConfig(
        total_steps=cfg.total_steps, rollout_steps=cfg.rollout_steps,
        lr=cfg.lr, lr_final_frac=cfg.lr_final_frac, seed=cfg.seed, bc_coef=0.3,
    )
    env = ShopEnv(GreedyScorePlayer(), value=value, seed=cfg.seed)

    bc_rep = _eval_shopper(ShopPolicyAgent(policy, greedy=True), eval_seeds, player_factory, "bc-init")
    if verbose:
        print(f"[long] BC init gate a5/6 {_a56_mean(bc_rep.results):.2f}, "
              f"mean ante {bc_rep.mean_ante:.2f}")

    next_eval = [cfg.eval_every]
    misses = [0]

    def on_rollout(rollout_id: int, steps: int, pol: Any, rec: dict[str, Any]) -> bool:
        nonlocal best_state, best_step, best_results, best_a56
        if steps < next_eval[0]:
            return True
        next_eval[0] += cfg.eval_every
        rep = _eval_shopper(ShopPolicyAgent(pol, greedy=True), eval_seeds,
                            player_factory, f"ppo-{steps}")
        dec = ratchet_decision(best_results, rep.results, tolerance=0.05,
                               ante_guard=0.4, ante_gain=cfg.ante_gain)
        improved = bool(dec.accepted and (dec.reach_improved or dec.ante_improved))
        history.append({
            "step": steps, "a56": dec.candidate_a56, "mean_ante": dec.candidate_ante,
            "paired_delta": dec.paired_delta, "paired_ante_delta": dec.paired_ante_delta,
            "accepted": dec.accepted, "improved": improved, "lr": rec.get("lr"),
            "elapsed_s": time.perf_counter() - t0,
        })
        if verbose:
            print(f"[long {steps:6d}] a5/6 {dec.incumbent_a56:.2f} -> {dec.candidate_a56:.2f} "
                  f"(paired {dec.paired_delta:+.2f}), mean ante {dec.incumbent_ante:.2f} -> "
                  f"{dec.candidate_ante:.2f} (paired {dec.paired_ante_delta:+.2f}) -> "
                  f"{'new best' if improved else 'keep best'}")
        if improved:
            misses[0] = 0
            best_a56 = dec.candidate_a56
            best_results = list(rep.results)
            best_step = steps
            best_state = {k: v.detach().clone() for k, v in pol.state_dict().items()}
            torch.save({"state_dict": best_state, "obs_dim": pol.obs_dim,
                        "n_actions": pol.n_actions, "step": steps}, str(out / "best.pt"))
        else:
            misses[0] += 1
            if misses[0] >= cfg.eval_patience:
                if verbose:
                    print(f"[long] no best in {misses[0]} evals -> early stop at {steps} steps")
                return False
        return True

    policy, hist = train_shop_ppo(
        env, ppo_cfg, seed_prefix="LONG", bc_samples=bc,
        verbose=verbose, on_rollout=on_rollout,
    )
    torch.save({"state_dict": policy.state_dict(), "obs_dim": policy.obs_dim,
                "n_actions": policy.n_actions, "history": hist}, str(out / "final.pt"))

    best_final = None
    if best_state is not None:
        net = ShopPolicyNet(obs_dim=policy.obs_dim, n_actions=policy.n_actions)
        net.load_state_dict(best_state)
        net.eval()
        best_final = _eval_shopper(ShopPolicyAgent(net, greedy=True), final_seeds,
                                   player_factory, "best-final")
        if verbose:
            print(f"[long] best checkpoint (step {best_step}): {best_final.summary()}")
            print(f"[long] best a5 reach {best_final.ante_reach.get(5, 0):.0%}, "
                  f"a6 reach {best_final.ante_reach.get(6, 0):.0%}")
    if verbose:
        print(f"[long] scripted final: {base_final.summary()}")
        print(f"[long] scripted a5 reach {base_final.ante_reach.get(5, 0):.0%}, "
              f"a6 reach {base_final.ante_reach.get(6, 0):.0%}")

    result: dict[str, Any] = {
        "scripted_gate": base_gate.as_dict(),
        "scripted_final": base_final.as_dict(),
        "bc_init": bc_rep.as_dict(),
        "best_final": best_final.as_dict() if best_final else None,
        "best_step": best_step,
        "best_a56_gate": best_a56,
        "history": history,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out / "report.json").write_text(json.dumps(result, indent=2, default=str))
    return result


__all__ = [
    "CheckpointArchive",
    "GameCollector",
    "LongShopperConfig",
    "LoopConfig",
    "RatchetDecision",
    "SeedWeights",
    "improve_shopper",
    "play_game",
    "play_many",
    "play_restarts",
    "ratchet_decision",
    "run_loop",
    "train_persistent_shopper",
]
