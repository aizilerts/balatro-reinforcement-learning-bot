"""Simulator verification and speed measurements (the plan's Part 1).

Run with ``python -m rl_upgrade.cli check`` and ``... bench``.  Each check is a
hard assertion: if the engine cannot copy state, reproduce results, score
without stepping, or sample draws without disturbing the real run, the rest of
the stack is built on sand and this module fails loudly.
"""

from __future__ import annotations

import time
from itertools import combinations
from typing import Any

import numpy as np

from jackdaw.core.game import Game
from jackdaw.engine.actions import CashOut, Discard, NextRound, PlayHand, SelectBlind, SkipPack
from jackdaw.env.observation import encode_observation

from .features import StateEncoder, context_from_run
from .player import GreedyScorePlayer
from .runner import ScriptedAgent, play_run
from .shopper import HeuristicShopper
from .sim import Run, ShuffleSampler, phase_of, play_round


def _pct(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def check_snapshot_roundtrip() -> dict[str, Any]:
    run = Run.new("CHECK_SNAPSHOT")
    run.step(SelectBlind())
    snap = run.game.to_dict()
    restored = Game.from_dict(snap)
    cloned = run.game.clone()
    hashes = {run.game.state_hash(), restored.state_hash(), cloned.state_hash()}
    rng_same = restored.to_dict()["rng"] == snap["rng"]
    return {
        "name": "copy/restore full state including RNG",
        "ok": len(hashes) == 1 and rng_same,
        "hashes": len(hashes),
        "rng_matches": rng_same,
    }


def check_determinism() -> dict[str, Any]:
    run = Run.new("CHECK_DET")
    run.step(SelectBlind())
    a = run.game.clone()
    b = run.game.clone()
    for g in (a, b):
        g.step(PlayHand(card_indices=(0, 1)))
        if phase_of(g) == "selecting_hand":
            g.step(Discard(card_indices=(0,)))
    return {
        "name": "identical inputs -> identical results",
        "ok": a.state_hash() == b.state_hash() and a.to_dict()["rng"] == b.to_dict()["rng"],
    }


def check_preview_pure() -> dict[str, Any]:
    run = Run.new("CHECK_PREVIEW")
    run.step(SelectBlind())
    before = run.game.state_hash()
    combos = [c for k in range(1, 6) for c in combinations(range(8), k)]
    scores_a = [run.game.preview_play(c).total for c in combos]
    after = run.game.state_hash()
    scores_b = [run.game.preview_play(c).total for c in combos]
    return {
        "name": "score a play without steppping (and it is pure)",
        "ok": before == after and scores_a == scores_b,
        "combos": len(combos),
    }


def check_sampling_isolation() -> dict[str, Any]:
    run = Run.new("CHECK_SAMPLE")
    run.step(SelectBlind())
    before = run.game.state_hash()
    sampler = ShuffleSampler(run, 4, seed=1234)
    base0 = sampler.base_cached(0)
    base1 = sampler.base_cached(1)
    d1 = base0.clone()
    d2 = base0.clone()
    d1.step(Discard(card_indices=(0, 1)))
    d2.step(Discard(card_indices=(2, 3, 4, 5)))

    def drawn(after_hand: Any, n_before: int, n_disc: int) -> list[tuple[str, str]]:
        # The hand keeps size n_before; the last n_disc cards are the new ones
        # only when the engine appends draws; safer: compare sets.
        return []

    h1 = [(c.rank, c.suit) for c in d1.hand]
    h2 = [(c.rank, c.suit) for c in d2.hand]
    # Both discarded (0,1) resp. (2,3,4,5) from the same base, so their new
    # cards must come from the same shuffled top: the overlap is at least the
    # shared prefix of draws.
    new1 = set(h1) - {(c.rank, c.suit) for c in base0.hand}
    new2 = set(h2) - {(c.rank, c.suit) for c in base0.hand}
    shared_prefix = bool(new1 & new2)
    parent_unchanged = run.game.state_hash() == before
    different_bases = base0.state_hash() != base1.state_hash()
    return {
        "name": "imagined draws share one shuffle and leave the real run alone",
        "ok": parent_unchanged and different_bases and shared_prefix,
        "parent_unchanged": parent_unchanged,
        "bases_differ": different_bases,
        "shared_draws": shared_prefix,
    }


def check_observations() -> dict[str, Any]:
    run = Run.new("CHECK_OBS")
    run.step(SelectBlind())
    encoder = StateEncoder()
    f0 = encoder.encode(run, context_from_run(run))
    deck_sum = int(sum(run.deck_counts))
    real_deck = len(run.game.deck)
    boss_ok = f0.boss_id > 0

    # Play a hand and make sure the joker counters and deck tracking move.
    from jackdaw.engine.actions import PlayHand as PH

    run.step(PH(card_indices=(0,)))
    f1 = encoder.encode(run, context_from_run(run))
    deck_after = int(sum(run.deck_counts))
    real_after = len(run.game.deck)
    return {
        "name": "observation exposes deck contents, boss and joker counters",
        "ok": deck_sum == real_deck and deck_after == real_after and boss_ok,
        "deck_counts": (deck_sum, real_deck, deck_after, real_after),
        "boss_id": f0.boss_id,
        "global_dim": f0.global_dim,
        "hand_changed": not np.array_equal(f0.globals, f1.globals),
        "joker_table": f0.jokers.shape,
    }


def check_joker_counters() -> dict[str, Any]:
    """A Green Joker's stored mult must appear in the observation."""
    run = Run.new("CHECK_GREEN")
    run.step(SelectBlind())
    run.game.debug_add("j_green_joker")
    encoder = StateEncoder()
    f0 = encoder.encode(run, context_from_run(run))
    run.step(PlayHand(card_indices=(0,)))
    f1 = encoder.encode(run, context_from_run(run))
    masked = bool(f0.joker_mask[0]) and bool(f1.joker_mask[0])
    changed = not np.array_equal(f0.jokers[0], f1.jokers[0])
    return {
        "name": "joker internal counters reach the encoder (Green Joker)",
        "ok": masked and changed,
        "joker_id": int(f0.joker_ids[0]),
        "changed": changed,
    }


def check_full_run_features() -> dict[str, Any]:
    """A Red Deck / White Stake run must walk every phase without a refusal."""
    phases = set()
    run = Run.new("CHECK_RUN")

    class Watch:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def act(self, r: Run) -> Any:
            phases.add(r.phase)
            return self.inner.act(r)

    agent = Watch(ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()))
    res = play_run(agent, "CHECK_RUN")
    required = {"blind_select", "selecting_hand", "round_eval", "shop"}
    missing = required - phases
    return {
        "name": "every Red Deck / White Stake feature reachable",
        "ok": not missing and res.steps > 0,
        "phases": sorted(phases),
        "missing": sorted(missing),
        "ante_reached": res.ante_reached,
        "steps": res.steps,
    }


def check_pack_opening() -> dict[str, Any]:
    """A Buffoon pack opens, shows cards and resolves a pick (no vacuous pass)."""
    from jackdaw.engine.actions import NextRound, OpenBooster, PickPackCard

    from .player import GreedyScorePlayer

    player = GreedyScorePlayer()
    for si in range(12):
        run = Run.new(f"CHECK_PACK_{si}")
        for _ in range(240):
            if run.done:
                break
            phase = run.phase
            if phase == "shop":
                for i, b in enumerate(run.game.shop_boosters):
                    if "buffoon" not in str(b.key):
                        continue
                    run.game.debug_set(money=50)
                    run.step(OpenBooster(card_index=i))
                    opened = run.phase == "pack_opening"
                    picked = False
                    if opened and run.game.pack_cards:
                        run.step(PickPackCard(card_index=0))
                        picked = True
                    return {
                        "name": "booster pack opens and resolves",
                        "ok": bool(opened and picked),
                        "seed": run.seed,
                        "opened": opened,
                        "picked": picked,
                    }
                run.step(NextRound())
            elif phase == "blind_select":
                run.step(SelectBlind())
            elif phase == "selecting_hand":
                player.act(run)
            elif phase == "round_eval":
                run.step(CashOut())
            elif phase == "pack_opening":
                from jackdaw.engine.actions import SkipPack

                run.step(SkipPack())
            else:
                break
    return {
        "name": "booster pack opens and resolves",
        "ok": False,
        "error": "no Buffoon pack found in 12 runs",
    }


CHECKS = [
    check_snapshot_roundtrip,
    check_determinism,
    check_preview_pure,
    check_sampling_isolation,
    check_observations,
    check_joker_counters,
    check_full_run_features,
    check_pack_opening,
]


def run_simulator_checks(verbose: bool = True) -> dict[str, Any]:
    results = []
    for fn in CHECKS:
        try:
            r = fn()
        except Exception as exc:  # a check that crashes is a failed check
            r = {"name": fn.__name__, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        results.append(r)
        if verbose:
            print(f"[{_pct(bool(r.get('ok')))}] {r.get('name')}")
            detail = {k: v for k, v in r.items() if k not in ("name", "ok")}
            if detail:
                print(f"       {detail}")
    ok = all(r.get("ok") for r in results)
    if verbose:
        print("\nSIMULATOR:", "OK" if ok else "FAILED")
    return {"ok": ok, "results": results}


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------


def benchmark(verbose: bool = True) -> dict[str, float]:
    run = Run.new("BENCH")
    run.step(SelectBlind())
    game = run.game
    N = 2000

    def timeit(fn, n: int) -> float:
        t = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t) / n

    out: dict[str, float] = {}
    out["clone_us"] = timeit(lambda: game.clone(), N) * 1e6
    out["step_us"] = timeit(lambda: game.clone().step(PlayHand(card_indices=(0,))), 500) * 1e6
    combos = [c for k in range(1, 6) for c in combinations(range(8), k)]
    out["preview_us"] = timeit(lambda: game.preview_play(combos[10]), 2000) * 1e6
    out["scan_218_ms"] = timeit(lambda: [game.preview_play(c) for c in combos], 3) * 1e3
    out["encode_obs_us"] = timeit(lambda: encode_observation(game), 2000) * 1e6
    enc = StateEncoder()
    ctx = context_from_run(run)
    out["encode_features_us"] = timeit(lambda: enc.encode(game, ctx), 2000) * 1e6
    out["to_dict_ms"] = timeit(lambda: game.to_dict(), 100) * 1e3
    out["state_hash_us"] = timeit(lambda: game.state_hash(), 200) * 1e6

    sampler = ShuffleSampler(run, 4, seed=1)
    out["sample_base_ms"] = timeit(lambda: ShuffleSampler(run, 1, seed=2).base(0), 20) * 1e3

    def rollout() -> None:
        g = sampler.base_cached(0)
        play_round(g)

    out["rollout_round_ms"] = timeit(rollout, 20) * 1e3

    if verbose:
        print("Speed (per call):")
        for k, v in out.items():
            print(f"  {k:24s} {v:10.3f}")
    return out


__all__ = ["CHECKS", "benchmark", "run_simulator_checks"]
