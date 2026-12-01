"""Part 6: shopper features, action mapping and the PPO baseline."""

from __future__ import annotations

import numpy as np

from jackdaw.engine.actions import CashOut, NextRound, SelectBlind, SkipPack

from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.shopper import (
    ACTION_DIM,
    OBS_DIM,
    HeuristicShopper,
    ShopEnv,
    ShopFeatures,
    heuristic_potential,
    joker_power,
    legal_actions_indexed,
    lookahead_scores,
    test_drive,
)
from rl_upgrade.sim import Run


def _to_shop(run: Run) -> None:
    player = GreedyScorePlayer()
    for _ in range(400):
        if run.done or run.phase == "shop":
            return
        ph = run.phase
        if ph == "blind_select":
            run.step(SelectBlind())
        elif ph == "selecting_hand":
            player.act(run)
        elif ph == "round_eval":
            run.step(CashOut())
        elif ph == "pack_opening":
            run.step(SkipPack())
        else:
            return


def test_joker_power_ordering():
    assert joker_power("j_cavendish", 0.0, 4) > joker_power("j_joker", 0.0, 4)
    assert joker_power("j_joker", 0.0, 4) > joker_power("j_matador", 0.0, 4)
    assert 0.0 <= joker_power("j_matador", 0.0, 1) <= 40.0


def test_shop_actions_are_legal():
    run = Run.new("T_SHOP_LEGAL")
    _to_shop(run)
    assert run.phase == "shop"
    acts = legal_actions_indexed(run)
    assert acts
    for idx, action in acts.items():
        branch = run.clone()
        before = branch.steps
        branch.step(action)
        assert branch.steps > before, idx


def test_test_drive_returns_numbers():
    run = Run.new("T_DRIVE")
    _to_shop(run)
    assert run.phase == "shop"
    cands = [a for a in legal_actions_indexed(run).values()
             if type(a).__name__ in ("BuyCard", "NextRound")]
    for action in cands[:3]:
        td = test_drive(run, action, n_rounds=3)
        assert td is not None
        assert 0.0 <= td.clear_rate <= 1.0
        assert td.n == 3
        assert len(td.vector()) == 4


def test_lookahead_scores_rank_actions():
    run = Run.new("T_LOOK")
    _to_shop(run)
    player = GreedyScorePlayer()
    scores = lookahead_scores(run, heuristic_potential, player, top_k=3)
    assert scores
    assert scores == sorted(scores, key=lambda kv: kv[1], reverse=True)
    assert all(isinstance(i, int) for i, _ in scores)


def test_shop_identity_distinguishes_jokers():
    """Identity reaches the observation without any effect table."""
    from rl_upgrade.ppo import ShopPolicyNet
    from rl_upgrade.shopper import (
        D_GLOBAL, D_JOKER, D_SHOP, N_JOKER, N_PACK, N_SHOP,
        identity_columns, joker_id,
    )

    names = ["j_blueprint", "j_brainstorm", "j_mime"]
    ids = [joker_id(k) for k in names]
    assert all(ids), "a known joker lost its id"
    assert len(set(ids)) == 3, "two jokers share an id"
    assert joker_id("c_mercury") == 0
    assert joker_id("not_a_joker") == 0

    cols = identity_columns()
    assert cols.size == N_SHOP + N_PACK
    assert int(cols.max()) < OBS_DIM
    assert ShopPolicyNet().id_table.num_embeddings == 151

    # And the block is actually written into the shelf rows.
    run = Run.new("T_IDENT")
    _to_shop(run)
    for i in range(40):
        if any(str(c.key).startswith("j_") for c in run.game.shop_jokers):
            break
        run = Run.new(f"T_IDENT{i}")
        _to_shop(run)
    obs = ShopFeatures().encode(run, {})
    assert obs.shape == (OBS_DIM,)
    start = D_GLOBAL + N_JOKER * D_JOKER + N_SHOP * D_SHOP
    for k, card in enumerate(run.game.shop_jokers[:N_SHOP]):
        assert obs[start + k] == joker_id(card.key)


def test_shop_env_rollout():
    env = ShopEnv(GreedyScorePlayer(), seed=3)
    obs, mask = env.reset("T_ENV")
    assert obs.shape == (OBS_DIM,)
    assert mask.shape == (ACTION_DIM,)
    assert mask.any()
    total = 0.0
    for _ in range(30):
        legal = np.nonzero(mask)[0]
        a = int(legal[0])
        obs, mask, r, done, info = env.step(a)
        assert np.isfinite(r)
        assert obs.shape == (OBS_DIM,)
        total += r
        if done:
            break
    assert env.run is not None


def test_heuristic_bc_bootstraps_policy():
    """The scripted shopper's actions are recoverable and learnable."""
    import torch

    from rl_upgrade.ppo import PPOConfig, heuristic_bc_dataset, train_shop_ppo

    obs, mask, target = heuristic_bc_dataset(n_games=1, seed=0)
    assert len(target) >= 8, len(target)
    assert obs.shape == (len(target), OBS_DIM)
    assert mask.shape == (len(target), ACTION_DIM)
    assert mask[np.arange(len(target)), target].all(), "a target is not legal"

    env = ShopEnv(GreedyScorePlayer(), seed=2)
    cfg = PPOConfig(total_steps=0, bc_pretrain_epochs=120, minibatch=64, seed=0)
    policy, _ = train_shop_ppo(env, cfg, bc_samples=(obs, mask, target), verbose=False)
    with torch.no_grad():
        logits, _ = policy(torch.as_tensor(obs), torch.as_tensor(mask))
        acc = float((logits.argmax(-1) == torch.as_tensor(target)).float().mean())
    assert acc > 0.7, f"BC pretrain did not fit the expert labels (acc={acc:.2f})"


def test_train_shopper_cli_end_to_end():
    """The shipped command, not just the library call: it must run and save."""
    import os
    import subprocess
    import sys
    import tempfile

    import torch

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "shopper.pt")
        proc = subprocess.run(
            [sys.executable, "-m", "rl_upgrade.cli", "train-shopper",
             "--steps", "64", "--rollout", "64", "--seed", "3", "--out", out],
            cwd=root, capture_output=True, text=True, timeout=240,
        )
        assert proc.returncode == 0, proc.stderr[-3000:]
        assert os.path.exists(out), proc.stdout[-2000:]
        ckpt = torch.load(out, map_location="cpu", weights_only=False)
    assert ckpt["obs_dim"] == OBS_DIM
    assert ckpt["n_actions"] == ACTION_DIM
    assert ckpt["history"], "no training history written"


def test_ppo_smoke():
    from rl_upgrade.ppo import PPOConfig, ShopPolicyNet, train_shop_ppo

    env = ShopEnv(GreedyScorePlayer(), seed=5)
    cfg = PPOConfig(rollout_steps=16, total_steps=32, epochs=1, minibatch=8, lr=1e-3)
    policy, stats = train_shop_ppo(env, cfg)
    assert isinstance(policy, ShopPolicyNet)
    assert isinstance(stats, list) and stats
    assert any("loss" in h for h in stats)
    obs, mask = env.reset("T_PPO")
    a, logp, v = policy.act(obs, mask)
    assert 0 <= a < ACTION_DIM
    assert np.isfinite(logp) and np.isfinite(v)
