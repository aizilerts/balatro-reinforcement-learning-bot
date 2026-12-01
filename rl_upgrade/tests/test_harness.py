"""Part 2: fixed seeds, confidence intervals, repeatability."""

from __future__ import annotations

from rl_upgrade.evaluate import (
    TEST_SEEDS,
    TRAIN_SEEDS,
    VAL_SEEDS,
    evaluate,
    greedy_agent_factory,
    repeatability_check,
    summarise,
    wilson_interval,
)
from rl_upgrade.runner import EpisodeResult


def test_seed_sets_disjoint_and_fixed():
    assert len(TRAIN_SEEDS) == len(set(TRAIN_SEEDS)) == 400
    assert len(VAL_SEEDS) == len(set(VAL_SEEDS)) == 100
    assert len(TEST_SEEDS) == len(set(TEST_SEEDS)) == 200
    assert not (set(TRAIN_SEEDS) & set(VAL_SEEDS))
    assert not (set(TRAIN_SEEDS) & set(TEST_SEEDS))
    assert not (set(VAL_SEEDS) & set(TEST_SEEDS))


def test_wilson_interval():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.28
    lo, hi = wilson_interval(10, 10)
    assert 0.72 < lo < 0.73 and hi == 1.0
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi


def test_repeatability():
    rep = repeatability_check(greedy_agent_factory(), TRAIN_SEEDS[:2])
    assert rep["deterministic"], rep


def test_evaluate_reports_intervals():
    report = evaluate(greedy_agent_factory(), TRAIN_SEEDS[:2], "greedy")
    assert report.games == 2
    assert 0.0 <= report.win_rate <= 1.0
    assert report.ci_lo <= report.win_rate <= report.ci_hi
    assert report.mean_ante > 0
    assert isinstance(report.as_dict(), dict)
    assert "greedy" in report.summary()


def test_summarise_death_antes():
    rows = [
        EpisodeResult(seed="a", won=False, ante_reached=3, death_ante=3, death_blind="bl_big",
                      steps=100, duration_s=0.1, dollars=4, agent="p"),
        EpisodeResult(seed="b", won=True, ante_reached=9, death_ante=None, death_blind=None,
                      steps=300, duration_s=0.1, dollars=10, agent="p"),
    ]
    rep = summarise(rows, "unit")
    assert rep.games == 2 and rep.wins == 1
    assert rep.death_antes.get(3) == 1
