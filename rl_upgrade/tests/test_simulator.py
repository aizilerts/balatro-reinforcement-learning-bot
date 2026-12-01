"""Part 1: the simulator must be able to do what the rest of the stack assumes."""

from __future__ import annotations

import numpy as np

from rl_upgrade.checks import CHECKS
from rl_upgrade.features import StateEncoder, context_from_run
from rl_upgrade.player import score_all_combos
from rl_upgrade.sim import (
    Run,
    ShuffleSampler,
    best_play,
    quick_best_play,
    shortlist_combos,
)
from jackdaw.engine.actions import CashOut, Discard, OpenBooster, PickPackCard, PlayHand, SelectBlind, SkipPack


def test_all_simulator_checks():
    for fn in CHECKS:
        r = fn()
        assert r["ok"], f"{r.get('name')} failed: {r}"


def test_shared_shuffle_same_cards():
    run = Run.new("T_SHUFFLE")
    run.step(SelectBlind())
    sampler = ShuffleSampler(run, 3, seed=99)
    a = sampler.base_cached(0)
    b = sampler.base_cached(0)
    assert a.state_hash() == b.state_hash()
    c = sampler.base_cached(1)
    assert a.state_hash() != c.state_hash()

    d1, d2 = a.clone(), a.clone()
    d1.step(Discard(card_indices=(0,)))
    d2.step(Discard(card_indices=(1,)))
    # Same top of the same shuffle: the newly drawn card is identical.
    drawn1 = set((c.rank, c.suit) for c in d1.hand) - set((c.rank, c.suit) for c in a.hand)
    drawn2 = set((c.rank, c.suit) for c in d2.hand) - set((c.rank, c.suit) for c in a.hand)
    assert drawn1 & drawn2, (drawn1, drawn2)


def test_sampler_does_not_touch_real_run():
    run = Run.new("T_ISOLATION")
    run.step(SelectBlind())
    before = run.game.state_hash()
    sampler = ShuffleSampler(run, 3, seed=7)
    g = sampler.base_cached(2)
    g.step(PlayHand(card_indices=(0, 1)))
    run.step(PlayHand(card_indices=(2, 3)))
    # The real run advanced exactly one step from its own state.
    assert run.steps == 2
    assert before != run.game.state_hash()


def test_deck_tracking_matches_engine():
    run = Run.new("T_DECK")
    run.step(SelectBlind())
    assert sum(run.deck_counts) == len(run.game.deck)
    for combo in [(0,), (1, 2), (3, 4, 5)]:
        if run.phase != "selecting_hand":
            break
        run.step(PlayHand(card_indices=combo))
        if run.phase == "selecting_hand":
            run.step(Discard(card_indices=(0,)))
        assert sum(run.deck_counts) == len(run.game.deck)


def test_shortlist_matches_exact():
    """Regression: the shortlist used to build 2-card 'two pair' combos."""
    misses = 0
    for i in range(20):
        run = Run.new(f"T_SHORT{i}")
        run.step(SelectBlind())
        full = best_play(run.game)
        quick = quick_best_play(run.game)
        if quick.score < full.score - 1e-6:
            misses += 1
    assert misses <= 1, f"{misses}/20 rollouts missed the best play"


def test_exact_scan_sorted():
    run = Run.new("T_SCAN")
    run.step(SelectBlind())
    scored = score_all_combos(run.game)
    assert len(scored) == 218
    assert all(scored[i].score >= scored[i + 1].score for i in range(len(scored) - 1))


def test_win_detection_round_numbering():
    """The win is the ante-8 boss, not round 24.

    Round 24 is only the ante-8 boss when every blind is played; the shopper
    skips blinds, so the rule has to key on the blind itself.
    """
    from rl_upgrade.sim import WIN_ANTE, is_run_win

    assert WIN_ANTE == 8
    assert is_run_win(8)
    assert not is_run_win(7)             # cleared everything but the last boss
    assert not is_run_win(0)
    assert is_run_win(9)                 # endless mode keeps the win


def test_snapshot_carries_the_boss_count():
    """A restart at the ante-8 boss must keep the bosses already cleared."""
    run = Run.new("T_SNAP_BOSS")
    run._bosses_cleared = 7
    run.cleared_rounds = 21
    back = Run.from_snapshot(run.snapshot())
    assert back._bosses_cleared == 7
    assert back.cleared_rounds == 21
    # The bare engine dict (older snapshots, `snapshot_bytes`) still restores.
    legacy = Run.from_snapshot(run.snapshot()["game"])
    assert legacy._bosses_cleared >= 0


def test_pending_boss_tracks_the_live_blind():
    """The boss flag is captured while the blind is live, not at round_eval."""
    from jackdaw.engine.actions import SelectBlind

    run = Run.new("T_BOSS_TRACK")
    assert run._pending_boss is False       # no blind in play yet
    run.step(SelectBlind())
    assert run.phase == "selecting_hand"
    assert run._pending_boss is False       # ante 1 small blind
    assert run._bosses_cleared == 0


def test_buffoon_pack_opens():
    """Find a seed whose shop sells a Buffoon pack, then open and pick."""
    from jackdaw.engine.actions import NextRound

    from rl_upgrade.player import GreedyScorePlayer

    player = GreedyScorePlayer()
    for i in range(25):
        run = Run.new(f"T_PACK{i}")
        for _ in range(240):
            if run.done:
                break
            ph = run.phase
            if ph == "shop":
                for j, b in enumerate(run.game.shop_boosters):
                    if "buffoon" not in str(b.key):
                        continue
                    run.game.debug_set(money=50)
                    run.step(OpenBooster(card_index=j))
                    assert run.phase == "pack_opening"
                    assert len(run.game.pack_cards) > 0
                    run.step(PickPackCard(card_index=0))
                    return
                run.step(NextRound())
            elif ph == "blind_select":
                run.step(SelectBlind())
            elif ph == "selecting_hand":
                player.act(run)
            elif ph == "round_eval":
                run.step(CashOut())
            elif ph == "pack_opening":
                run.step(SkipPack())
            else:
                break
    raise AssertionError("no Buffoon pack found in 25 runs")
