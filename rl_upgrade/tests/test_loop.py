"""Part 7: a tiny end-to-end training loop (slow)."""

from __future__ import annotations

from rl_upgrade.loop import LoopConfig, run_loop


def test_gate_accepts_and_rejects():
    from rl_upgrade.loop import shopper_accepted

    # The collapse that actually happened must be rejected...
    assert not shopper_accepted(3.65, 1.30, 0.4)
    assert not shopper_accepted(3.65, 3.20, 0.4)
    # ...while a candidate at or above the incumbent is installed.
    assert shopper_accepted(3.65, 3.30, 0.4)
    assert shopper_accepted(3.65, 4.10, 0.4)


def test_runway_labels_decay_and_cap():
    from rl_upgrade.loop import runway_labels

    decay = runway_labels([2.0, 1.6, 1.3])
    assert decay[0] > decay[-1] > 0
    assert all(v <= 16 for v in decay)
    # A flat or growing surplus has no projected expiry.
    assert runway_labels([1.2, 1.3, 1.5]) == [16.0, 16.0, 16.0]
    assert runway_labels([1.5]) == [16.0]
    assert runway_labels([]) == []


def test_collector_attaches_runway():
    from rl_upgrade.evaluate import TRAIN_SEEDS, greedy_agent_factory
    from rl_upgrade.features import StateEncoder
    from rl_upgrade.loop import play_many

    results, batch = play_many(greedy_agent_factory(), list(TRAIN_SEEDS[:2]),
                               StateEncoder(), 0)
    assert batch is not None and len(batch) > 0
    assert batch.runway is not None and batch.runway.shape == (len(batch),)
    assert batch.blind_surplus is not None
    assert batch.runway.max() > 0.0


def test_archive_survives_sample_cap():
    """Late-ante snapshots must be archived after the sample budget is spent."""
    from rl_upgrade.features import StateEncoder
    from rl_upgrade.loop import CheckpointArchive, GameCollector
    from rl_upgrade.sim import Run

    archive = CheckpointArchive()
    collector = GameCollector(StateEncoder(), 0, stride=1000, max_samples=4, archive=archive)
    run = Run.new("T_ARCHIVE")
    for _ in range(10):
        collector(run)
    assert len(collector.features) == 4, "sample cap should stop feature collection"

    run.game.debug_set(ante=5)
    collector(run)
    assert archive.items, "ante-5 snapshot was dropped because the sample cap was hit"
    assert archive.items[0][1] == 5


def test_loop_smoke():
    cfg = LoopConfig(
        bootstrap_games=2,
        iterations=1,
        games_per_iter=2,
        checkpoint_restarts=0,
        val_games=2,
        replay_generations=1,
        value_epochs=8,
        value_models=1,
        search_samples=2,
        search_budget=12,
        out_dir="runs/test_smoke",
    )
    result = run_loop(cfg, verbose=False)
    history = result["history"]
    assert history
    assert history[0]["val"]["games"] == 2
    assert history[0]["samples"] > 0


test_loop_smoke.__slow__ = True


def _rep(antes: list[int]) -> list:
    from rl_upgrade.runner import EpisodeResult

    return [
        EpisodeResult(seed=f"S{i}", won=False, ante_reached=a, death_ante=a,
                      death_blind=None, steps=0, duration_s=0.0, dollars=0)
        for i, a in enumerate(antes)
    ]


def test_paired_ratchet_keeps_best() -> None:
    from rl_upgrade.loop import ratchet_decision

    inc = _rep([4, 5, 5, 6, 3])
    # swap one a5 for one a6: paired delta 0 -> accepted, but no improvement
    dec = ratchet_decision(inc, _rep([4, 5, 6, 5, 3]))
    assert dec.accepted and abs(dec.paired_delta) < 1e-9, dec

    # losing two a5 games is a regression, even if mean ante looks similar
    dec = ratchet_decision(inc, _rep([4, 4, 4, 5, 3]))
    assert not dec.accepted, dec
    assert dec.reason == "ante 5/6 reach down"

    # same reach score, but mean ante drops 0.5 -> guard rejects
    dec = ratchet_decision(_rep([5, 5, 7, 7]), _rep([5, 5, 6, 6]))
    assert not dec.accepted, dec
    assert dec.reason == "mean ante down"

    # strictly better reach is accepted and flagged as an improvement
    dec = ratchet_decision(_rep([4, 4, 5, 5]), _rep([5, 5, 6, 6]))
    assert dec.accepted and dec.paired_delta > 0, dec


def test_train_shop_ppo_resumes_policy() -> None:
    import torch

    from rl_upgrade.player import GreedyScorePlayer
    from rl_upgrade.ppo import PPOConfig, ShopPolicyNet, train_shop_ppo
    from rl_upgrade.shopper import ShopEnv

    env = ShopEnv(GreedyScorePlayer(), value=None, seed=0)
    policy = ShopPolicyNet()
    list(policy.parameters())[0].detach().add_(0.05)  # make the step visible
    before = [p.detach().clone() for p in policy.parameters()]
    out, hist = train_shop_ppo(
        env, PPOConfig(total_steps=64, rollout_steps=32, seed=0),
        verbose=False, policy=policy,
    )
    assert out is policy and hist
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters()))


def test_ratchet_counts_paired_mean_ante() -> None:
    from rl_upgrade.loop import ratchet_decision

    # same reach band, but a paired mean-ante gain of 2 counts as better
    dec = ratchet_decision(_rep([2, 2, 2, 2]), _rep([4, 4, 4, 4]))
    assert dec.accepted and not dec.reach_improved and dec.ante_improved, dec
    assert dec.paired_ante_delta == 2.0

    # +0.1 mean ante is below the 0.2 bar and no seed crossed ante 5
    dec = ratchet_decision(_rep([3] * 10), _rep([3] * 9 + [4]))
    assert dec.accepted and not dec.ante_improved and not dec.reach_improved, dec


def test_collector_labels_by_ante() -> None:
    from rl_upgrade.evaluate import greedy_agent_factory
    from rl_upgrade.features import StateEncoder
    from rl_upgrade.loop import play_game

    enc = StateEncoder()
    for seed in ("VAL_0000", "VAL_0001", "VAL_0006"):
        res, batch = play_game(greedy_agent_factory()(), seed, enc, 0, label_ante=6,
                               label_mode="ante")
        if batch is None or not len(batch):
            continue
        want = 1.0 if res.ante_reached >= 6 else 0.0
        assert set(batch.label.tolist()) == {want}, (seed, res.ante_reached, set(batch.label.tolist()))


def test_relative_labels_track_advance() -> None:
    import numpy as np

    from rl_upgrade.evaluate import greedy_agent_factory
    from rl_upgrade.features import StateEncoder
    from rl_upgrade.loop import play_game

    enc = StateEncoder()
    for seed in ("VAL_0000", "VAL_0004"):
        res, batch = play_game(greedy_agent_factory()(), seed, enc, 0, label_mode="relative")
        if batch is None or not len(batch):
            continue
        cur = batch.cur_ante
        want = np.asarray([1.0 if (res.ante_reached > a or res.won) else 0.0 for a in cur])
        assert np.array_equal(batch.label, want), (seed, res.ante_reached)
        if not res.won:
            assert np.all(batch.label[cur >= res.ante_reached] == 0.0)


def test_value_checkpoint_stores_label_target() -> None:
    import tempfile
    from pathlib import Path

    from rl_upgrade.value import ValueEnsemble

    ens = ValueEnsemble.untrained(276, n_models=1)
    ens.meta = {"label_mode": "relative", "label_ante": 6}
    path = Path(tempfile.mkdtemp()) / "v.pt"
    ens.save(str(path))
    back = ValueEnsemble.load(str(path))
    assert back.meta == {"label_mode": "relative", "label_ante": 6}


def test_within_ante_auc_and_rank_loss() -> None:
    import numpy as np
    import torch

    from rl_upgrade.value import _within_ante_rank_loss, within_ante_auc

    labels = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    scores = np.array([3.0, 1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    antes = np.array([2, 2, 3, 3, 4, 4, 4, 4])
    assert within_ante_auc(labels, scores, antes) == 1.0
    assert within_ante_auc(labels, -scores, antes) == 0.0

    lab = torch.tensor([1.0, 0.0, 1.0, 0.0])
    ant = torch.tensor([3, 3, 4, 4])
    good = _within_ante_rank_loss(torch.tensor([2.0, 0.0, 2.0, 0.0]), lab, ant)
    bad = _within_ante_rank_loss(torch.tensor([0.0, 2.0, 0.0, 2.0]), lab, ant)
    assert good is not None and bad is not None and good < bad
    assert _within_ante_rank_loss(torch.ones(4), torch.ones(4), ant) is None
