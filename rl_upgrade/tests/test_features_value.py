"""Feature encoder + fortune teller."""

from __future__ import annotations

import os
import tempfile

import numpy as np

from rl_upgrade.features import (
    JOKER_KEYS,
    MAX_JOKERS,
    StateEncoder,
    context_from_run,
)
from rl_upgrade.sim import Run
from rl_upgrade.value import (
    SampleBatch,
    ValueEnsemble,
    calibration_report,
    fit_temperature,
    train_value,
)
from jackdaw.engine.actions import SelectBlind


def test_feature_shapes():
    run = Run.new("T_FEAT")
    run.step(SelectBlind())
    enc = StateEncoder()
    f = enc.encode(run, context_from_run(run))
    assert f.globals.shape == (276,)
    assert f.jokers.shape == (MAX_JOKERS, 15)
    assert f.joker_ids.shape == (MAX_JOKERS,)
    assert np.isfinite(f.globals).all()
    assert f.joker_mask.sum() == 0
    assert f.boss_id > 0


def test_joker_encoder_sees_counters():
    run = Run.new("T_FEAT_J")
    run.step(SelectBlind())
    run.game.debug_add("j_green_joker")
    run.step(__import__("jackdaw.engine.actions", fromlist=["PlayHand"]).PlayHand(card_indices=(0,)))
    f = StateEncoder().encode(run, context_from_run(run))
    assert f.joker_mask[0] == 1.0
    assert f.joker_ids[0] > 0
    assert f.joker_ids[0] <= len(JOKER_KEYS)


def test_synthetic_batch_learns():
    n_games, per = 60, 8
    n = n_games * per
    rng = np.random.default_rng(0)
    antes = np.tile(np.arange(1, 9, dtype=np.float32), n_games)[:n]
    globals_ = np.zeros((n, 276), np.float32)
    globals_[:, 0] = antes / 8.0
    globals_[:, 1:10] = rng.normal(0, 0.1, (n, 9))
    batch = SampleBatch(
        globals=globals_,
        jokers=np.zeros((n, MAX_JOKERS, 15), np.float32),
        joker_ids=np.zeros((n, MAX_JOKERS), np.int64),
        joker_mask=np.zeros((n, MAX_JOKERS), np.float32),
        boss_id=np.zeros(n, np.int64),
        blind_id=np.zeros(n, np.int64),
        label=(antes >= 6).astype(np.float32),
        ante=antes,
        game_id=np.repeat(np.arange(n_games), per),
        weight=np.ones(n, np.float32),
    )
    ens, rep = train_value(batch, n_models=2, epochs=25, lr=3e-3, hidden=32, emb=16)
    assert rep.val_auc > 0.85, rep
    assert len(ens.models) == 2
    # A late-ante state must score higher than an early-ante one.
    hi = batch.subset(np.array([np.argmax(antes)]))
    lo = batch.subset(np.array([np.argmin(antes)]))
    assert ens.predict_batch(hi)[0][0] > ens.predict_batch(lo)[0][0]


def test_calibration_math():
    probs = np.full(10, 0.1)
    labels = np.ones(10)
    rep = calibration_report(probs, labels)
    assert abs(rep["brier"] - 0.81) < 1e-6
    assert abs(rep["ece"] - 0.9) < 1e-6
    assert rep["auc"] == 0.5  # one class only

    logits = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    t = fit_temperature(logits, np.array([0, 0, 0, 1, 1]))
    assert 0.2 < t < 5.0


def test_save_load_roundtrip():
    ens = ValueEnsemble.untrained(276, n_models=2, hidden=32, emb=16)
    feats = StateEncoder().encode(Run.new("T_SAVE"))
    before = ens.predict_features(feats)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v.pt")
        ens.save(path)
        loaded = ValueEnsemble.load(path)
    after = loaded.predict_features(feats)
    assert abs(before - after) < 1e-5
