"""Evaluation harness: fixed seeds, Wilson intervals, death analysis.

Build this before any learning, so every later change is measured the same
way.  Test seeds are never used for tuning; the loop only ever looks at
validation seeds.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .player import GreedyScorePlayer, SearchPlayer
from .runner import EpisodeResult, ScriptedAgent, play_run
from .shopper import HeuristicShopper


def make_seeds(prefix: str, n: int) -> list[str]:
    return [f"{prefix}_{i:04d}" for i in range(n)]


#: Fixed, disjoint seed sets.  Test is never touched by :mod:`rl_upgrade.loop`.
#: TEST grew to 300: at 100-200 games a mean-ante difference under ~0.15 is
#: indistinguishable from noise, which is the size of every effect being chased.
TRAIN_SEEDS = make_seeds("TRAIN", 400)
VAL_SEEDS = make_seeds("VAL", 100)
TEST_SEEDS = make_seeds("TEST", 300)

SEED_SETS = {"train": TRAIN_SEEDS, "val": VAL_SEEDS, "test": TEST_SEEDS}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class EvalReport:
    name: str
    games: int
    wins: int
    win_rate: float
    ci_lo: float
    ci_hi: float
    mean_ante: float
    median_ante: float
    ante_reach: dict[int, float]
    death_antes: dict[int, int]
    death_blinds: dict[str, int]
    mean_steps: float
    mean_seconds: float
    results: list[EpisodeResult] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d.pop("results", None)
        return d

    def summary(self) -> str:
        return (
            f"{self.name}: {self.wins}/{self.games} wins = {self.win_rate:.1%} "
            f"(95% CI {self.ci_lo:.1%}-{self.ci_hi:.1%}), mean ante {self.mean_ante:.2f}, "
            f"{self.mean_seconds:.2f}s/run"
        )


def evaluate(
    agent_factory: Callable[[], Any],
    seeds: Sequence[str],
    name: str = "agent",
    max_games: int | None = None,
    observer_factory: Callable[[], Any] | None = None,
    progress: bool = False,
) -> EvalReport:
    """Play every seed with a fresh agent and summarise the outcomes."""
    chosen = list(seeds)[: max_games] if max_games else list(seeds)
    results: list[EpisodeResult] = []
    for i, seed in enumerate(chosen):
        agent = agent_factory()
        observer = observer_factory() if observer_factory else None
        results.append(play_run(agent, seed, observer=observer, name=name))
        if progress and (i + 1) % 10 == 0:
            print(f"  {name}: {i + 1}/{len(chosen)} runs")
    return summarise(results, name)


def summarise(results: Sequence[EpisodeResult], name: str) -> EvalReport:
    n = len(results)
    wins = sum(1 for r in results if r.won)
    antes = [r.ante_reached for r in results]
    lo, hi = wilson_interval(wins, n)
    reach = {a: sum(1 for x in antes if x >= a) / n for a in range(1, 9)} if n else {}
    death_antes = Counter(r.death_ante for r in results if r.death_ante is not None)
    death_blinds = Counter(r.death_blind for r in results if r.death_blind)
    return EvalReport(
        name=name,
        games=n,
        wins=wins,
        win_rate=wins / n if n else 0.0,
        ci_lo=lo,
        ci_hi=hi,
        mean_ante=float(statistics.fmean(antes)) if antes else 0.0,
        median_ante=float(statistics.median(antes)) if antes else 0.0,
        ante_reach=reach,
        death_antes=dict(sorted(death_antes.items())),
        death_blinds=dict(death_blinds.most_common()),
        mean_steps=float(statistics.fmean([r.steps for r in results])) if n else 0.0,
        mean_seconds=float(statistics.fmean([r.duration_s for r in results])) if n else 0.0,
        results=list(results),
    )


# ---------------------------------------------------------------------------
# Repeatability
# ---------------------------------------------------------------------------


def repeatability_check(
    agent_factory: Callable[[], Any],
    seeds: Sequence[str],
) -> dict[str, Any]:
    """Same seeds twice -> identical ante, win flag and step count."""
    rows = []
    ok = True
    for seed in seeds:
        a = play_run(agent_factory(), seed)
        b = play_run(agent_factory(), seed)
        same = (a.won == b.won) and (a.ante_reached == b.ante_reached) and (a.steps == b.steps)
        ok = ok and same
        rows.append({"seed": seed, "same": same, "a": (a.won, a.ante_reached, a.steps),
                     "b": (b.won, b.ante_reached, b.steps)})
    return {"deterministic": ok, "rows": rows}


# ---------------------------------------------------------------------------
# Agent factories (baselines)
# ---------------------------------------------------------------------------


def random_agent_factory(seed: int = 0) -> Callable[[], Any]:
    from .player import RandomPlayer

    counter = {"n": seed}

    def make() -> Any:
        counter["n"] += 1
        return ScriptedAgent(RandomPlayer(counter["n"]), HeuristicShopper())

    return make


def greedy_agent_factory(shopper: bool = True) -> Callable[[], Any]:
    def make() -> Any:
        return ScriptedAgent(GreedyScorePlayer(), HeuristicShopper() if shopper else None)

    return make


def search_agent_factory(
    value: Any = None,
    shopper: bool = True,
    **player_kwargs: Any,
) -> Callable[[], Any]:
    def make() -> Any:
        return ScriptedAgent(SearchPlayer(value=value, **player_kwargs),
                             HeuristicShopper() if shopper else None)

    return make


def repo_ppo_factory(checkpoint: str = "checkpoints/best_policy.pt") -> Callable[[], Any] | None:
    """The repository's flat MaskablePPO baseline, if torch + checkpoints exist.

    Imported lazily so the rest of the package has no dependency on the
    baseline's modules.  Returns ``None`` when the checkpoint is unavailable.
    """
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    if not (root / "ppo_agent").exists() or not (root / checkpoint).exists():
        return None
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        import torch

        from ppo_agent.config import PPOConfig
        from ppo_agent.policy import CARD_SELECT_TYPES, ENTITY_ONLY_TYPES, HierarchicalPolicy
    except Exception:
        return None

    def make() -> Any:
        cfg = PPOConfig()
        policy = HierarchicalPolicy(cfg)
        ckpt = torch.load(str(root / checkpoint), map_location="cpu", weights_only=False)
        policy.load_state_dict(ckpt["state_dict"])
        policy.eval()
        return _RepoPPOAgent(policy, cfg)

    return make


class _RepoPPOAgent:
    """Runs the repo's hierarchical policy through the direct engine."""

    def __init__(self, policy: Any, cfg: Any) -> None:
        self.policy = policy
        self.cfg = cfg
        self.steps = 0

    def act(self, run: Any) -> None:
        import numpy as np
        import torch

        from ppo_agent.policy import CARD_SELECT_TYPES, ENTITY_ONLY_TYPES

        from .shopper import HeuristicShopper  # noqa: F401  (kept as documentation)

        game = run.game
        obs = run.game.observation_buffer() if hasattr(run.game, "observation_buffer") else None
        # Build the tensor batch with the baseline's own encoder path.
        from jackdaw.env.observation import encode_observation

        o = encode_observation(game)
        glob = torch.from_numpy(np.asarray(o.global_context, dtype=np.float32)).unsqueeze(0)
        # The baseline pads every entity row to its configured maximum and
        # passes the real counts separately (ppo_agent/env_runner.py does the
        # same); handing it the raw rows makes the attention masks mismatch.
        entities = {}
        counts = {}
        for name, rows in (
            ("hand_card", o.hand_cards),
            ("joker", o.jokers),
            ("consumable", o.consumables),
            ("shop_item", o.shop_cards),
            ("pack_card", o.pack_cards),
        ):
            max_n = int(self.cfg.entity_max_counts.get(name, 8))
            arr = np.asarray(rows, dtype=np.float32)
            padded = np.zeros((1, max_n, arr.shape[-1]), dtype=np.float32)
            n = min(len(arr), max_n)
            if n:
                padded[0, :n] = arr[:n]
            entities[name] = torch.from_numpy(padded)
            counts[name] = torch.tensor([n])
        from jackdaw.env import get_action_mask

        m = get_action_mask(game)
        tm = np.array(m.type_mask, dtype=bool)
        tm[list(self.cfg.disabled_action_types)] = False
        if not tm.any():
            from jackdaw.engine.actions import CashOut, NextRound, SelectBlind, SkipPack, PlayHand

            defaults = {"round_eval": CashOut, "shop": NextRound,
                        "blind_select": SelectBlind, "pack_opening": SkipPack}
            cls = defaults.get(game.phase.value)
            if cls:
                run.step(cls())
            elif game.phase.value == "selecting_hand":
                run.step(PlayHand(card_indices=(0,)))
            return
        type_mask = torch.from_numpy(tm).unsqueeze(0)
        max_hand = self.cfg.entity_max_counts["hand_card"]
        card_mask = torch.zeros(1, max_hand, dtype=torch.bool)
        if len(m.card_mask):
            card_mask[0, : min(len(m.card_mask), max_hand)] = torch.from_numpy(
                np.asarray(m.card_mask[:max_hand], dtype=bool)
            )
        entity_masks = {}
        for at in ENTITY_ONLY_TYPES:
            kind = {8: "shop_item", 9: "joker", 10: "consumable", 11: "consumable",
                    12: "shop_item", 13: "shop_item", 14: "pack_card", 15: "joker",
                    16: "joker", 17: "hand_card", 18: "hand_card", 22: "shop_item"}[at]
            nmax = self.cfg.entity_max_counts[kind]
            arr = torch.zeros(1, nmax, dtype=torch.bool)
            if at in m.entity_masks:
                raw = np.asarray(m.entity_masks[at], dtype=bool)
                arr[0, : min(len(raw), nmax)] = torch.from_numpy(raw[:nmax])
            entity_masks[at] = arr
        with torch.no_grad():
            res = self.policy(
                glob, entities, counts, type_mask, card_mask, entity_masks,
                torch.tensor([int(m.min_card_select)]), torch.tensor([int(m.max_card_select)]),
                torch.tensor([m.forced_card if m.forced_card is not None else -1]),
                deterministic=True,
            )
        from jackdaw.env import FactoredAction, factored_to_engine_action

        at = int(res.action_type.item())
        et = int(res.entity_target.item())
        ct = tuple(int(i) for i in np.nonzero(res.card_target[0].numpy())[0])
        fa = FactoredAction(action_type=at, entity_target=et if et >= 0 else None,
                            card_target=ct if at in CARD_SELECT_TYPES else None)
        try:
            action = factored_to_engine_action(fa, game)
            run.step(action)
        except Exception:
            from jackdaw.engine.actions import CashOut, NextRound, SelectBlind, SkipPack, PlayHand

            defaults = {"round_eval": CashOut, "shop": NextRound,
                        "blind_select": SelectBlind, "pack_opening": SkipPack}
            cls = defaults.get(game.phase.value)
            if cls:
                run.step(cls())
            elif game.phase.value == "selecting_hand":
                run.step(PlayHand(card_indices=(0,)))


__all__ = [
    "EvalReport",
    "SEED_SETS",
    "TEST_SEEDS",
    "TRAIN_SEEDS",
    "VAL_SEEDS",
    "evaluate",
    "greedy_agent_factory",
    "make_seeds",
    "random_agent_factory",
    "repeatability_check",
    "repo_ppo_factory",
    "search_agent_factory",
    "summarise",
    "wilson_interval",
]
