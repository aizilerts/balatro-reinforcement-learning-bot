"""Contract tests for the joint MDP: one policy, both halves.

The risk this guards against is silent phase bleed -- a mask that leaves the
wrong half live, or a joint index that lands on a shop action while the engine
is asking for cards.  Both would train a policy on meaningless actions and look
fine in the logs.
"""

from __future__ import annotations

import numpy as np

from rl_upgrade.shopper import ACTION_DIM, OBS_DIM as SHOP_OBS_DIM

from rl_simple.hand_candidates import MAX_ACTIONS, OBS_DIM as HAND_OBS_DIM
from rl_simple.joint_gym import (
    HAND_PHASE,
    JOINT_ACTION_DIM,
    JOINT_OBS_DIM,
    PHASE_BLOCK,
    PHASE_INDEX,
    SHOP_OFFSET,
    BalatroJointEnv,
    assert_layout,
)
from rl_simple.train_joint_sb3 import JointObsExtractor, teacher_label

SEEDS = ["VAL_0000", "VAL_0001"]


def env_for(seed: str) -> BalatroJointEnv:
    env = BalatroJointEnv(seeds=[seed], seed=0)
    env.reset()
    return env


def test_layout_adds_up():
    assert_layout()
    assert JOINT_OBS_DIM == HAND_OBS_DIM + SHOP_OBS_DIM + PHASE_BLOCK
    assert JOINT_ACTION_DIM == MAX_ACTIONS + ACTION_DIM
    assert SHOP_OFFSET == MAX_ACTIONS


def test_masks_never_mix_the_two_halves():
    for seed in SEEDS:
        env = env_for(seed)
        hand_seen = shop_seen = 0
        done = False
        while not done:
            mask = env.action_masks()
            hand_live = mask[:MAX_ACTIONS].any()
            shop_live = mask[SHOP_OFFSET:].any()
            assert hand_live or shop_live, f"{seed}: no legal action at {env.phase}"
            assert not (hand_live and shop_live), f"{seed}: both halves live at {env.phase}"
            assert env.is_hand_phase == hand_live, f"{seed}: phase {env.phase} vs mask"
            if hand_live:
                hand_seen += 1
            else:
                shop_seen += 1
                # A shop index must resolve to a real engine action.
                idx = int(np.argmax(mask)) - SHOP_OFFSET
                assert idx in env.shop_acts, (seed, idx)
            _o, _r, term, trunc, _i = env.step(int(np.argmax(mask)))
            done = term or trunc
        assert hand_seen > 0 and shop_seen > 0, (seed, hand_seen, shop_seen)


def test_observation_shape_and_phase_block():
    env = env_for(SEEDS[0])
    obs = env._obs()
    assert obs.shape == (JOINT_OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()
    phase = obs[HAND_OBS_DIM + SHOP_OBS_DIM:]
    assert phase.sum() == 1.0, "exactly one phase is live"
    # The joint policy owns blind selection too, so the first decision of a run
    # may be a blind choice; whatever it is, the one-hot must name it.
    assert phase[PHASE_INDEX[env.phase]] == 1.0, (env.phase, phase)
    for _ in range(6):
        mask = env.action_masks()
        assert env._obs()[HAND_OBS_DIM + SHOP_OBS_DIM + PHASE_INDEX[env.phase]] == 1.0
        _o, _r, term, trunc, _i = env.step(int(np.argmax(mask)))
        if term or trunc:
            break


def test_auxiliary_rewards_stay_under_an_ante_one_blind():
    env = BalatroJointEnv(seeds=[SEEDS[0]], seed=0)
    ante1 = env.blind_reward / 8.0
    aux = env.hands_left_reward * 3 + env.interest_reward + env.score_progress
    assert aux < ante1, aux
    assert env.win_bonus > env.blind_reward + env.boss_bonus


def test_teacher_labels_are_inside_the_live_mask():
    class _FirstLegal:
        """Stands in for a teacher model: always names the first legal action."""

        def predict(self, obs, action_masks=None, action_mask=None,
                    deterministic=True):
            mask = action_masks if action_masks is not None else action_mask
            return int(np.argmax(mask)), None

    card = shop = _FirstLegal()
    for seed in SEEDS:
        env = env_for(seed)
        for _ in range(8):
            label = teacher_label(env, card, shop)
            mask = env.action_masks()
            assert 0 <= label < JOINT_ACTION_DIM, (seed, label)
            assert mask[label], f"{seed}: teacher label {label} is masked out at {env.phase}"
            if env.is_hand_phase:
                assert label < SHOP_OFFSET
            else:
                assert label >= SHOP_OFFSET
            _o, _r, term, trunc, _i = env.step(label)
            if term or trunc:
                break


def test_extractor_embeds_both_id_blocks():
    import torch
    from gymnasium import spaces

    from rl_upgrade.shopper import identity_columns

    from rl_simple.hand_candidates import joker_id_columns

    space = spaces.Box(-1e6, 1e6, shape=(JOINT_OBS_DIM,), dtype=np.float32)
    extractor = JointObsExtractor(space, features_dim=32, id_emb=4)
    obs = torch.zeros(2, JOINT_OBS_DIM)
    hand_col = int(joker_id_columns()[0])
    shop_col = HAND_OBS_DIM + int(identity_columns()[0])
    obs[:, hand_col] = 7.0
    obs[:, shop_col] = 9.0
    out = extractor(obs)
    assert out.shape == (2, 32)
    assert not bool(extractor.keep_cols[hand_col])
    assert not bool(extractor.keep_cols[shop_col])
    other = obs.clone()
    other[:, shop_col] = 11.0
    assert not torch.allclose(out, extractor(other)), "shop identity must matter"
    other2 = obs.clone()
    other2[:, hand_col] = 12.0
    assert not torch.allclose(out, extractor(other2)), "joker identity must matter"


def test_hand_decisions_still_come_from_the_card_action_set():
    env = env_for(SEEDS[0])
    # A run opens on a blind choice, so step through the shop phase first.
    for _ in range(20):
        if env.is_hand_phase:
            break
        mask = env.action_masks()
        _o, _r, term, trunc, _i = env.step(int(np.argmax(mask)))
        assert not (term or trunc), "run ended before the first hand decision"
    assert env.phase == HAND_PHASE
    acts = env.legal_actions()
    assert 1 <= len(acts) <= MAX_ACTIONS
    # Slot 0 stays the greedy-style best play, exactly as in the card-only env.
    assert acts[0].kind == "play"
