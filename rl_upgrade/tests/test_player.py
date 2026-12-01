"""The lookahead player: clearing, growth jokers, epsilon, joker order."""

from __future__ import annotations

import copy
from types import SimpleNamespace

from jackdaw.engine.actions import CashOut, NextRound, PlayHand, SelectBlind, SkipPack

from rl_upgrade.player import (
    SearchPlayer,
    enumerate_candidates,
    optimize_joker_order,
    score_all_combos,
)
from rl_upgrade.sim import Run, best_play, score_play, shortlist_combos


def test_guaranteed_clear_plays_best():
    run = Run.new("T_CLEAR")
    run.step(SelectBlind())
    run.game.debug_set(chips=float(run.game.blind.chips) - 1.0)
    player = SearchPlayer(value=None, samples=4, budget=20)
    info = player.act(run)
    assert info.early_exit
    assert "play" in info.chosen


def test_two_pair_in_shortlist():
    """Regression: two pair used to be built as a 2-card combo."""
    hand = [
        SimpleNamespace(rank="King", suit="Spades", edition=None, seal=None, key="c_base", debuff=False),
        SimpleNamespace(rank="King", suit="Hearts", edition=None, seal=None, key="c_base", debuff=False),
        SimpleNamespace(rank="9", suit="Clubs", edition=None, seal=None, key="c_base", debuff=False),
        SimpleNamespace(rank="9", suit="Diamonds", edition=None, seal=None, key="c_base", debuff=False),
        SimpleNamespace(rank="4", suit="Clubs", edition=None, seal=None, key="c_base", debuff=False),
        SimpleNamespace(rank="4", suit="Diamonds", edition=None, seal=None, key="c_base", debuff=False),
        SimpleNamespace(rank="2", suit="Spades", edition=None, seal=None, key="c_base", debuff=False),
        SimpleNamespace(rank="7", suit="Hearts", edition=None, seal=None, key="c_base", debuff=False),
    ]
    combos = shortlist_combos(hand)
    assert any(len(c) == 4 for c in combos)


class _GreenHater:
    """Toy fortune teller: the *smaller* the Green Joker counter, the better."""

    def __call__(self, game, ctx=None):
        if game.phase.value == "game_over":
            return 0.0
        mult = 0.0
        for j in game.jokers:
            if str(j.key) == "j_green_joker":
                try:
                    mult = float(j.ability.get("mult", 0.0))
                except Exception:
                    pass
        return max(0.0, 1.0 - 0.1 * mult)


def test_fortune_teller_drives_the_choice():
    """With a V that dislikes the counter, a discard (which decrements it) wins."""
    run = Run.new("T_GREEN")
    run.step(SelectBlind())
    run.game.debug_add("j_green_joker")
    # Raise the counter first: it is clamped at 0, so a discard from 0 is a
    # no-op and the test would not distinguish the two lines.
    run.step(PlayHand(card_indices=(0,)))
    run.game.debug_set(chips=float(run.game.blind.chips) - 5.0)
    player = SearchPlayer(value=_GreenHater(), samples=4, budget=40, epsilon=0.6)
    info = player.act(run)
    assert "discard" in info.chosen, info


def test_growth_joker_forces_search():
    """A clearing play is not auto-played when a growth joker is held."""
    run = Run.new("T_GROWTH")
    run.step(SelectBlind())
    run.game.debug_add("j_green_joker")
    run.game.debug_set(chips=float(run.game.blind.chips) - 1.0)
    player = SearchPlayer(value=lambda g, ctx=None: 0.5, samples=2, budget=12)
    info = player.act(run)
    assert not info.early_exit


def test_epsilon_shrinks_with_ante():
    p = SearchPlayer(epsilon=0.2)
    assert p.epsilon_for_ante(1) == 0.2
    assert p.epsilon_for_ante(8) < p.epsilon_for_ante(1)
    assert p.epsilon_for_ante(20) >= 0.2 * 0.15 - 1e-9


def test_joker_order_improves_score():
    run = Run.new("T_ORDER")
    run.step(SelectBlind())
    # Bad order on purpose: x3 before +20 mult.
    run.game.debug_add("j_cavendish")
    run.game.debug_add("j_half")
    best = best_play(run.game)
    before = score_play(run.game, best.combo)
    swaps = optimize_joker_order(run.game, best.combo)
    for a in swaps:
        run.step(a)
    after = score_play(run.game, best.combo)
    assert after > before, (before, after, swaps)


def _reach_verdant_leaf(max_seeds: int = 40) -> Run:
    """Play to an ante-8 Verdant Leaf boss, clearing every blind by force.

    The boss only takes effect at ante 8 (``bl_final_leaf``), so a patched
    ante-1 snapshot is not enough.  Forced clears keep this to a few seconds.
    """
    for si in range(max_seeds):
        run = Run.new(f"VL_{si:03d}")
        for _ in range(400):
            if run.done:
                break
            phase = run.phase
            if phase == "blind_select":
                run.step(SelectBlind())
            elif phase == "selecting_hand":
                if str(run.game.blind.key) == "bl_final_leaf":
                    return run
                run.game.debug_set(chips=float(run.game.blind.chips))
                run.step(PlayHand(card_indices=(0,)))
            elif phase == "round_eval":
                run.step(CashOut())
            elif phase == "shop":
                run.step(NextRound())
            elif phase == "pack_opening":
                run.step(SkipPack())
    raise AssertionError("no Verdant Leaf boss found")


def test_verdant_leaf_sell_is_legal_and_chosen():
    """The boss debuffs every card until a joker is sold, so the sale wins."""
    run = _reach_verdant_leaf()
    game = run.game
    assert str(game.blind.key) == "bl_final_leaf"
    assert all(c.debuff for c in game.hand)

    game.debug_add("j_joker")
    game.debug_add("j_half")
    sells = [c for c in enumerate_candidates(game, best_play(game)) if c.kind == "sell"]
    assert len(sells) == 1, [c.kind for c in enumerate_candidates(game, best_play(game))]

    # The sale is legal, removes the joker and lifts the debuff.
    branch = run.clone()
    branch.step(sells[0].action)
    assert [j.key for j in branch.game.jokers] == ["j_half"]
    assert not any(c.debuff for c in branch.game.hand)

    # 1,800 left: four debuffed hands cannot get there, one sale can.
    game.debug_set(chips=float(game.blind.chips) - 1800.0)
    player = SearchPlayer(value=lambda g, ctx=None: 0.5, samples=3, budget=24)
    info = player.act(run)
    assert info.chosen.startswith("sell:"), info.chosen


def test_sell_only_on_the_active_boss():
    """A patched upcoming boss must not offer a sale on the small blind."""
    run = Run.new("TRAIN_0000")
    # The engine half of the snapshot: this test patches engine state, not
    # run bookkeeping.
    snap = copy.deepcopy(run.snapshot()["game"])
    snap["round_resets"]["blind_choices"]["Boss"] = "bl_final_leaf"
    run = Run.from_snapshot(snap)
    run.game.debug_add("j_joker")
    run.step(SelectBlind())
    assert str(run.game.blind.key) == "bl_small"
    assert run.boss_key() == "bl_final_leaf"  # the upcoming boss
    assert not [c for c in enumerate_candidates(run.game, best_play(run.game)) if c.kind == "sell"]


def test_no_value_player_matches_scripted_rule():
    """Without a fortune teller the player uses the scripted clear-now rule."""
    run = Run.new("T_GAMBLE")
    run.step(SelectBlind())
    run.game.debug_set(chips=0.0)
    player = SearchPlayer(value=None, samples=2, budget=16)
    info = player.act(run)
    assert info.early_exit
    assert "discard" in info.chosen  # far behind -> dig for a better hand


class _FixedStats:
    def __init__(self, values):
        self.values = values

    def mean_value(self, ci):
        return self.values[ci]


def test_tiebreak_ignores_noisy_mean_value():
    """Inside the value band the fixed rule takes evidence, not a lucky sample.

    ``legacy_tiebreak`` is the ablation switch for the old ``max(mean_value)``
    key: it picked the noisiest candidate even after the leaked growth play
    was gone, which is exactly what this test distinguishes.
    """
    cands = [SimpleNamespace(score=10.0), SimpleNamespace(score=4.0)]
    stats = _FixedStats([0.500, 0.505])
    p_eff = {0: 0.8, 1: 0.8}
    fixed = SearchPlayer()
    assert fixed._break_tie([0, 1], cands, p_eff, stats, hopeless=False) == 0
    assert fixed._break_tie([0, 1], cands, p_eff, stats, hopeless=True) == 0
    legacy = SearchPlayer(legacy_tiebreak=True)
    assert legacy._break_tie([0, 1], cands, p_eff, stats, hopeless=False) == 1
    assert legacy._break_tie([0, 1], cands, p_eff, stats, hopeless=True) == 1


def test_zero_play_budget_offers_no_plays():
    """Asking for zero plays must not leak the growth singleton.

    ``enumerate_candidates`` asks for zero plays in exactly the state where the
    player is behind and has to dig.  The trailing single-card play used to
    survive that request, and since a play scores >= 0 against every discard's
    -1 it won the tie-break: the player threw one lone card instead of digging.
    """
    run = Run.new("T_DIG")
    run.step(SelectBlind())
    cands = enumerate_candidates(
        run.game, best_play(run.game), max_plays=0, max_discards=4,
        allow_sells=False,
    )
    assert cands, "expected discard candidates"
    assert all(c.kind == "discard" for c in cands), [c.kind for c in cands]
