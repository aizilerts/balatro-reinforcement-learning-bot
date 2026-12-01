"""Tests for the SB3 shop-policy path (env, greedy BC dataset, BC fit).

Fast: one run per test.  The PPO loop itself is exercised by
``python -m rl_simple.cli train --steps 256``, not here.
"""

from __future__ import annotations

import copy
import importlib.util
import tempfile
from pathlib import Path

import numpy as np

from rl_upgrade.evaluate import TRAIN_SEEDS, VAL_SEEDS
from rl_simple.shop_bc import ShopDataset, behaviour_clone, collect_greedy_shops
from rl_simple.shop_gym import ACTION_DIM, BalatroShopEnv


HAS_SB3 = importlib.util.find_spec("sb3_contrib") is not None
SEED = [TRAIN_SEEDS[0]]


def _roll(env: BalatroShopEnv, choose) -> tuple[list[float], dict]:
    obs, info = env.reset()
    rewards: list[float] = []
    done = False
    while not done:
        mask = env.action_masks()
        assert mask.shape == (ACTION_DIM,)
        assert mask.any(), "a decision point must have at least one legal action"
        action = choose(obs, mask)
        assert mask[action], "test chose an illegal action"
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
        if not done:
            assert np.all(np.isfinite(obs))
    return rewards, info


def test_env_contract_and_masks() -> None:
    env = BalatroShopEnv(seeds=SEED, seed=0)
    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert info["seed"] == SEED[0]
    mask = env.action_masks()
    assert mask.dtype == bool and mask.shape == (ACTION_DIM,)
    # the first decision of a run is the blind select: play or skip
    assert mask.any()
    obs2, reward, terminated, truncated, info2 = env.step(int(np.argmax(mask)))
    assert obs2.shape == obs.shape
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert {"seed", "ante", "bosses", "won"} <= set(info2)
    # at the new decision point the mask must match the engine's legal set
    if not (terminated or truncated):
        legal = env.legal_actions()
        assert legal, "non-terminal decision points expose legal actions"
        fresh = env.action_masks()
        assert all(fresh[i] for i in legal)
        assert int(fresh.sum()) == len(legal)


def test_reward_is_per_blind_clears_plus_win_bonus() -> None:
    env = BalatroShopEnv(seeds=SEED, seed=1, win_bonus=7.0)
    rewards, info = _roll(env, lambda obs, mask: int(np.argmax(mask)))
    assert env.clears, "a full run clears at least one blind"

    expected = 0.0
    for c in env.clears:
        scale = c.ante / 8.0
        expected += env.blind_reward * scale
        if c.boss:
            expected += env.boss_bonus * scale
        expected += env.hands_left_reward * c.hands_left
        expected += env.interest_reward * min(c.dollars, 25) / 25.0
        if c.target > 0.0:
            expected += env.score_progress * min(c.chips_scored / c.target, 1.0)
    if env.run.won:
        expected += 7.0
    assert abs(sum(rewards) - expected) < 1e-6

    # The old boss-count term is gone: bosses are paid once, as blind events.
    bosses = int(env.run._bosses_cleared)
    assert sum(1 for c in env.clears if c.boss) == bosses
    assert len(env.clears) >= bosses
    assert info["bosses"] == bosses


def test_auxiliary_rewards_cannot_out_earn_a_blind() -> None:
    """The priority ordering is a config invariant, not a hope."""
    if not HAS_SB3:
        return
    from rl_simple.train_shop_sb3 import Sb3ShopConfig

    cfg = Sb3ShopConfig()
    ante1 = cfg.blind_reward / 8.0
    assert cfg.hands_left_reward * 3 < ante1
    assert cfg.interest_reward < ante1
    assert cfg.score_progress < ante1
    aux = cfg.hands_left_reward * 3 + cfg.interest_reward + cfg.score_progress
    assert aux < ante1, "no mix of auxiliaries may out-earn a blind clear"
    assert cfg.boss_bonus > 0.0
    assert cfg.win_bonus > cfg.blind_reward + cfg.boss_bonus


def test_greedy_dataset_actions_are_legal() -> None:
    ds = collect_greedy_shops(SEED)
    assert isinstance(ds, ShopDataset)
    assert len(ds) > 5, "a full run makes dozens of shop decisions"
    assert ds.obs.shape[0] == ds.actions.shape[0] == ds.masks.shape[0]
    assert all(ds.masks[i, a] for i, a in enumerate(ds.actions))
    assert ds.masks.sum(axis=1).min() >= 1
    assert len(ds.bosses) == len(SEED)


def test_dataset_roundtrip() -> None:
    ds = collect_greedy_shops(SEED)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shop_bc.npz"
        ds.save(path)
        back = ShopDataset.load(path)
    assert len(back) == len(ds)
    assert np.array_equal(back.actions, ds.actions)
    assert np.allclose(back.obs, ds.obs)
    assert back.bosses == ds.bosses


def test_bc_fits_the_policy_toward_the_teacher() -> None:
    if not HAS_SB3:
        return
    from rl_simple.train_shop_sb3 import Sb3ShopConfig, build_model, make_vec_env

    ds = collect_greedy_shops(SEED)
    cfg = Sb3ShopConfig(bc_games=1, features_dim=32, net_arch=(32,))
    model = build_model(cfg, make_vec_env(cfg, seeds=SEED))
    stats = behaviour_clone(model, ds, epochs=3, batch_size=32, seed=0)
    assert stats["rows"] == len(ds)
    assert 0.0 <= stats["accuracy"] <= 1.0
    assert stats["loss"] == stats["loss"]  # not NaN
    assert stats["entropy"] > 0.0
    # three epochs on one run should already fit most of it
    assert stats["accuracy"] >= 0.5


def test_handoff_freezes_then_anneals() -> None:
    """Critic warmup freezes the actor, then the KL weight reaches exactly 0."""
    if not HAS_SB3:
        return
    from rl_simple.handoff import CriticWarmupCallback
    from rl_simple.train_shop_sb3 import Sb3ShopConfig, build_model, make_vec_env

    cfg = Sb3ShopConfig(
        bc_games=1, n_steps=32, batch_size=16, n_epochs=1, total_steps=128,
        kl_beta=0.02, kl_frac=0.5, critic_warmup_rollouts=1,
        critic_warmup_max_rollouts=1,
    )
    model = build_model(cfg, make_vec_env(cfg, seeds=SEED))
    model.set_bc_anchor(copy.deepcopy(model.policy))
    warmup = CriticWarmupCallback(min_rollouts=1, max_rollouts=1, ev_target=0.5)
    model.learn(total_timesteps=128, callback=warmup, progress_bar=False)

    assert warmup.history[0]["frozen"] is True
    assert warmup.history[-1]["frozen"] is False
    assert model.kl_beta0 == 0.02
    # The anneal starts at the unfreeze, not at step 0, or its whole budget is
    # spent on a policy that cannot move.
    assert model.kl_start_step == warmup.history[-1]["step"]
    assert model.kl_beta() == 0.0, "beta must end at 0, not merely shrink"


def test_sb3_policy_plays_a_validation_run() -> None:
    if not HAS_SB3:
        return
    from rl_simple.train_shop_sb3 import (
        Sb3ShopConfig, build_model, evaluate_shop_policy, make_vec_env,
    )

    ds = collect_greedy_shops(SEED)
    cfg = Sb3ShopConfig(bc_games=1, features_dim=32, net_arch=(32,))
    model = build_model(cfg, make_vec_env(cfg, seeds=SEED))
    behaviour_clone(model, ds, epochs=1, batch_size=32, seed=0)
    report = evaluate_shop_policy(model, [VAL_SEEDS[0]], name="test-bc", progress=False)
    assert report.games == 1
    assert report.results[0].ante_reached >= 1
    assert report.results[0].steps > 0


def test_bc_uses_held_out_validation() -> None:
    """Early stopping keeps the best-generalising epoch and reports both sets."""
    if not HAS_SB3:
        return
    from rl_simple.train_shop_sb3 import Sb3ShopConfig, build_model, make_vec_env

    ds = collect_greedy_shops(SEED)
    cfg = Sb3ShopConfig(bc_games=1, features_dim=32, net_arch=(32,))
    model = build_model(cfg, make_vec_env(cfg, seeds=SEED))
    stats = behaviour_clone(
        model, ds, epochs=4, batch_size=32, seed=0, val_dataset=ds, patience=0
    )
    assert stats["val_rows"] == len(ds)
    assert stats["val_loss"] > 0.0
    assert 1 <= stats["best_epoch"] <= stats["epochs"]
    assert all("val_loss" in row for row in stats["history"])
    # patience=0 disables the stop; the option must still be reported
    assert stats["stopped_early"] is False


def test_temper_policy_flattens_without_reordering() -> None:
    """T=2 halves the logit spread: confidence drops, the ranking does not."""
    if not HAS_SB3:
        return
    import torch

    from rl_simple.train_shop_sb3 import (
        Sb3ShopConfig, build_model, make_vec_env, temper_policy,
    )

    cfg = Sb3ShopConfig(bc_games=1, features_dim=32, net_arch=(32,))
    model = build_model(cfg, make_vec_env(cfg, seeds=SEED))
    obs = torch.zeros((8, model.observation_space.shape[0]))
    masks = np.ones((8, ACTION_DIM), dtype=bool)
    masks[:, ACTION_DIM - 1] = False
    # Set the head explicitly: a fresh policy is near-uniform (SB3 uses gain
    # 0.01), and an all-zero observation leaves no signal to test with.  With a
    # fixed bias the logits are known, so "halving them" is checkable.
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.copy_(torch.linspace(-2.0, 4.0, ACTION_DIM))
        model.policy.action_net.bias[ACTION_DIM - 1] = -50.0
    with torch.no_grad():
        before = model.policy.get_distribution(obs, action_masks=masks).distribution.probs
    temper_policy(model, 2.0)
    with torch.no_grad():
        after = model.policy.get_distribution(obs, action_masks=masks).distribution.probs
    # flatter, but still pointing at the same action
    assert float(after.max(dim=-1).values.mean()) < float(before.max(dim=-1).values.mean()) - 1e-3
    assert torch.equal(before.argmax(-1), after.argmax(-1))
    # masking still holds after the rescale
    assert float(after[:, ACTION_DIM - 1].sum()) == 0.0


def test_env_info_reports_kind_and_shop_exits() -> None:
    """The metrics callback needs kind/act/shop_exit on every step."""
    env = BalatroShopEnv(seeds=SEED, seed=2)
    obs, info = env.reset()
    kinds: set[str] = set()
    exits = 0
    done = False
    while not done:
        mask = env.action_masks()
        obs, _reward, terminated, truncated, info = env.step(int(np.argmax(mask)))
        kinds.add(info["kind"])
        assert isinstance(info["act"], str)
        if info["shop_exit"]:
            exits += 1
            assert info["act"] == "NextRound"
        done = terminated or truncated
    assert "shop" in kinds
    assert exits >= 1, "a full run leaves at least one shop"
