"""Unit tests for CheckpointArchive roundtrip and Tarot Targeter legality."""

from __future__ import annotations

import tempfile
from pathlib import Path

from jackdaw.core.game import Game
from jackdaw.engine.actions import CashOut, NextRound, OpenBooster, PlayHand, SelectBlind, UseConsumable

from rl_upgrade.sim import Run
from rl_simple.archive import CheckpointArchive, CheckpointRecord
from rl_simple.tarot_targeter import (
    choose_card_targets,
    is_tarot_or_spectral,
    tarot_action_for_consumable,
    tarot_action_for_pack,
    validate_action,
)
from rl_simple.archetype_shoppers import ARCHETYPES, get_shopper


def test_archive_roundtrip() -> None:
    """Verifies that CheckpointRecord and CheckpointArchive losslessly restore game state."""
    run = Run.new("TEST_ARCH_SEED")
    run.step(SelectBlind())
    run.game.debug_set(chips=run.game.blind.chips)
    run.step(PlayHand(card_indices=(0,)))
    run.step(CashOut())
    assert run.phase == "shop"
    assert run.ante == 1

    archive = CheckpointArchive()
    state_id = f"heuristic_TEST_ARCH_SEED_a1_r1_{run.steps}"
    record = CheckpointRecord(
        state_id=state_id,
        root_seed=run.seed,
        ante=int(run.ante),
        round=int(run.round),
        archetype="heuristic",
        snapshot=run.snapshot(),
        dollars=int(run.dollars),
        jokers=[str(j.key) for j in run.game.jokers],
        bosses_cleared=int(getattr(run, "_bosses_cleared", 0)),
        cleared_rounds=int(run.cleared_rounds),
    )
    archive.add(record)
    assert len(archive) == 1

    # Test file roundtrip (json and gzip)
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "archive.json"
        gz_path = Path(tmpdir) / "archive.json.gz"
        archive.save(json_path)
        archive.save(gz_path)

        loaded_json = CheckpointArchive.load(json_path)
        loaded_gz = CheckpointArchive.load(gz_path)
        assert len(loaded_json) == 1
        assert len(loaded_gz) == 1

        rec = loaded_gz.get(state_id)
        assert rec is not None
        assert rec.root_seed == "TEST_ARCH_SEED"
        assert rec.ante == 1
        assert rec.dollars == run.dollars

        # Restore Run from archive
        restored = loaded_gz.restore(rec)
        assert restored.seed == run.seed
        assert restored.ante == run.ante
        assert restored.round == run.round
        assert restored.phase == run.phase
        assert restored.dollars == run.dollars
        assert restored.cleared_rounds == run.cleared_rounds
        assert restored._bosses_cleared == run._bosses_cleared

        # Test cached restore returns an independent clone
        clone1 = loaded_gz.restore(rec)
        clone2 = loaded_gz.restore(rec)
        clone1.step(NextRound())
        assert clone1.phase != clone2.phase


def test_tarot_targeter_legality() -> None:
    """Verifies that all Tarot/Spectral card targets are valid and legal."""
    # 1. No-target tarots and spectrals
    for key in ("c_hermit", "c_temperance", "c_judgement", "c_wraith", "c_sigil"):
        assert is_tarot_or_spectral(key)
        g = Game.new(seed="TEST_TAROT")
        g.step(SelectBlind())
        targets = choose_card_targets(g, key)
        assert targets is None
        g.debug_add(key)
        act = UseConsumable(card_index=0, target_indices=targets)
        assert validate_action(g, act), f"No-target action failed for {key}"

    # 1a. Wheel of Fortune (requires at least 1 joker)
    assert is_tarot_or_spectral("c_wheel_of_fortune")
    g = Game.new(seed="TEST_WHEEL")
    g.step(SelectBlind())
    g.debug_add("j_joker")
    g.debug_add("c_wheel_of_fortune")
    targets = choose_card_targets(g, "c_wheel_of_fortune")
    assert targets is None
    act = UseConsumable(card_index=0, target_indices=targets)
    assert validate_action(g, act), "Wheel of fortune action failed"

    # 1b. The Fool (duplicates last tarot/planet used)
    assert is_tarot_or_spectral("c_fool")
    g = Game.new(seed="TEST_FOOL")
    g.step(SelectBlind())
    g.debug_add("c_hermit")
    g.step(UseConsumable(card_index=0, target_indices=None))
    g.debug_add("c_fool")
    targets = choose_card_targets(g, "c_fool")
    assert targets is None
    act = UseConsumable(card_index=0, target_indices=targets)
    assert validate_action(g, act), "The Fool action failed"

    # 2. Death (2 cards: left converted to right)
    g = Game.new(seed="TEST_DEATH")
    g.step(SelectBlind())
    targets = choose_card_targets(g, "c_death")
    assert targets is not None and len(targets) == 2
    assert targets[0] != targets[1]
    g.debug_add("c_death")
    act = UseConsumable(card_index=0, target_indices=targets)
    assert validate_action(g, act), "Death action failed"

    # 3. Hanged Man (destroy up to 2 cards)
    g = Game.new(seed="TEST_HANGED")
    g.step(SelectBlind())
    targets = choose_card_targets(g, "c_hanged_man")
    assert targets is not None and len(targets) == 2
    g.debug_add("c_hanged_man")
    act = UseConsumable(card_index=0, target_indices=targets)
    assert validate_action(g, act), "Hanged man action failed"

    # 4. Strength (increase rank of up to 2 cards)
    g = Game.new(seed="TEST_STR")
    g.step(SelectBlind())
    targets = choose_card_targets(g, "c_strength")
    assert targets is not None and len(targets) == 2
    g.debug_add("c_strength")
    act = UseConsumable(card_index=0, target_indices=targets)
    assert validate_action(g, act), "Strength action failed"

    # 5. Enhancements (1-card: Chariot, Justice, Tower, Lovers, Devil)
    for key in ("c_chariot", "c_justice", "c_tower", "c_lovers", "c_devil", "c_talisman"):
        g = Game.new(seed="TEST_ENH1")
        g.step(SelectBlind())
        targets = choose_card_targets(g, key)
        assert targets is not None and len(targets) == 1
        g.debug_add(key)
        act = UseConsumable(card_index=0, target_indices=targets)
        assert validate_action(g, act), f"1-target enhancement failed for {key}"

    # 6. Enhancements (2-card: Magician, Empress, Heirophant)
    for key in ("c_magician", "c_empress", "c_heirophant"):
        g = Game.new(seed="TEST_ENH2")
        g.step(SelectBlind())
        targets = choose_card_targets(g, key)
        assert targets is not None and len(targets) == 2
        g.debug_add(key)
        act = UseConsumable(card_index=0, target_indices=targets)
        assert validate_action(g, act), f"2-target enhancement failed for {key}"

    # 7. Suit changers (up to 3 cards)
    for key in ("c_world", "c_sun", "c_moon", "c_star"):
        g = Game.new(seed="TEST_SUIT")
        g.step(SelectBlind())
        targets = choose_card_targets(g, key)
        assert targets is not None and 1 <= len(targets) <= 3
        g.debug_add(key)
        act = UseConsumable(card_index=0, target_indices=targets)
        assert validate_action(g, act), f"Suit changer failed for {key}"


def test_archetype_shoppers_instantiation() -> None:
    """Verifies that all 7 archetype shoppers instantiate and run without crashing."""
    assert len(ARCHETYPES) == 7
    for name in ARCHETYPES:
        shopper = get_shopper(name, seed=42) if name == "random_param" else get_shopper(name)
        assert hasattr(shopper, "select_blind")
        assert hasattr(shopper, "shop_action")
        assert hasattr(shopper, "pack_action")

        run = Run.new(f"TEST_ARCH_{name}")
        shopper.select_blind(run)
        assert run.phase == "selecting_hand"
