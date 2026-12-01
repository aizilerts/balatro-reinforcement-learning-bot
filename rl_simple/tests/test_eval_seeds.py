"""The reported score must never come from a pool that trained or selected it.

Keeping these apart is what turned the last long run into a false positive: the
gate and the final evaluation both read ``VAL_SEEDS[:100]``, so ``best_final``
was the maximum of twenty draws on the selecting seeds (3.84 there, 3.66 on
seeds the selection never saw).  The tests below pin the invariant instead of
trusting the next config to be careful.
"""

from __future__ import annotations

from rl_upgrade.evaluate import TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS
from rl_simple.train_shop_sb3 import Sb3ShopConfig, _final_seeds


def gate_slice(cfg: Sb3ShopConfig) -> list[str]:
    """Exactly what :class:`RatchetEvalCallback` evaluates each gate on."""
    return list(VAL_SEEDS[cfg.eval_seed_offset: cfg.eval_seed_offset + cfg.eval_games])


def test_final_seeds_never_overlap_the_gate_slice():
    for offset in (0, 1, 20, 50):
        for games in (1, 20, 50, 100):
            cfg = Sb3ShopConfig(eval_seed_offset=offset, eval_games=games,
                                final_games=300)
            overlap = set(_final_seeds(cfg)) & set(gate_slice(cfg))
            assert not overlap, (
                f"gate(val offset={offset} games={games}) shares {len(overlap)} "
                f"seeds with the reported score, e.g. {sorted(overlap)[:3]}"
            )


def test_final_seeds_come_from_test_only():
    cfg = Sb3ShopConfig(eval_seed_offset=0, eval_games=100, final_games=300)
    final = _final_seeds(cfg)
    assert len(final) == 300
    assert set(final) <= set(TEST_SEEDS)
    # Neither of the pools that saw the policy while it was being made.
    assert not set(final) & set(VAL_SEEDS)
    assert not set(final) & set(TRAIN_SEEDS)


def test_plan_config_is_disjoint():
    """The layout plan.sh actually runs: 100 VAL gates, 300 TEST reports."""
    cfg = Sb3ShopConfig(eval_seed_offset=0, eval_games=100, final_games=300)
    assert not set(_final_seeds(cfg)) & set(gate_slice(cfg))


def test_val_and_train_final_sets_are_refused():
    for bad in ("val", "train"):
        try:
            _final_seeds(Sb3ShopConfig(final_seed_set=bad))
        except ValueError as exc:
            assert "not allowed" in str(exc)
        else:
            raise AssertionError(f"final_seed_set={bad!r} was accepted")


def test_oversized_final_games_is_refused():
    too_many = len(TEST_SEEDS) + 1
    try:
        _final_seeds(Sb3ShopConfig(final_games=too_many))
    except ValueError as exc:
        assert "more than" in str(exc)
    else:
        raise AssertionError(f"final_games={too_many} was accepted")
