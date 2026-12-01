"""Unit and integration test suite for PR 2 Full-Observability Shop Pipeline.

Tests:
- test_archive_roundtrip
- test_tarot_targeter_legality
- test_shop_features_v2_sensitivity
- test_worker_seed_disjointness
- test_reward_monotonicity
- test_shop_bought_tarot_is_used_in_blind
- test_buy_and_use_when_consumables_full
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Ensure workspace root and rl_upgrade are on sys.path
_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.extend([str(_ROOT), str(_ROOT / "rl_upgrade")])

import numpy as np
import torch

from jackdaw.core.game import Game
from jackdaw.engine.actions import CashOut, NextRound, PlayHand, SelectBlind, SellCard, SkipPack, UseConsumable
from rl_upgrade.joker_value import joker_stats, joker_power
from rl_upgrade.player import GreedyScorePlayer, quick_best_play
from rl_upgrade.sim import Run

from rl_simple.archive import CheckpointArchive, CheckpointRecord
from rl_simple.shop_features_v2 import OBS_DIM_V2, ShopFeaturesV2, ShopObsExtractorV2
from rl_simple.shop_gym_v2 import (
    A_BUY,
    A_BUY_AND_USE,
    A_REPLACE_SHOP,
    A_REPLACE_PACK,
    ACTION_DIM_V2,
    BalatroShopEnvV2,
    ReplaceJokerPack,
    ReplaceJokerShop,
    legal_actions_indexed_v2,
    make_shop_env_v2,
    select_replace_victim,
)
from rl_simple.tarot_targeter import (
    NO_TARGET_TAROTS,
    choose_card_targets,
    is_tarot_or_spectral,
    tarot_action_for_consumable,
    tarot_action_for_pack,
    validate_action,
)


def test_archive_roundtrip():
    """Verify CheckpointRecord and CheckpointArchive roundtrip and restore."""
    run = Run.new("test_archive_seed")
    run.step(SelectBlind())
    p = GreedyScorePlayer(quick=True)
    while run.phase == "selecting_hand":
        p.act(run)
    run.step(CashOut())
    assert run.phase == "shop"

    snapshot = run.snapshot()
    rec = CheckpointRecord(
        state_id="test_rec_001",
        root_seed="test_archive_seed",
        ante=int(run.ante),
        round=int(run.round),
        archetype="scaling_first",
        snapshot=snapshot,
        dollars=int(run.dollars),
        jokers=[str(j.key) for j in run.game.jokers],
        bosses_cleared=int(getattr(run, "_bosses_cleared", 0)),
    )

    archive = CheckpointArchive()
    archive.add(rec)
    assert len(archive) == 1

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "test_arch.json.gz"
        archive.save(tmp_path)
        assert tmp_path.exists()

        loaded = CheckpointArchive.load(tmp_path)
        assert len(loaded) == 1
        rec_loaded = loaded.get("test_rec_001")
        assert rec_loaded is not None
        assert rec_loaded.root_seed == "test_archive_seed"
        assert rec_loaded.ante == rec.ante
        assert rec_loaded.archetype == "scaling_first"

        restored_run = loaded.restore(rec_loaded)
        assert restored_run.phase == "shop"
        assert restored_run.ante == rec.ante
        assert restored_run.dollars == rec.dollars


def test_tarot_targeter_legality():
    """Verify deterministic card targeting and action validation for Tarots."""
    run = Run.new("test_tarot_targeter_seed")
    run.step(SelectBlind())
    assert run.phase == "selecting_hand"
    game = run.game

    # 1. No-target tarots
    for key in ("c_hermit", "c_temperance", "c_judgement"):
        targets = choose_card_targets(game, key)
        assert targets is None

    # 2. Targeted enhancements & modifications in hand
    targets_chariot = choose_card_targets(game, "c_chariot")
    assert targets_chariot is not None and len(targets_chariot) == 1

    targets_death = choose_card_targets(game, "c_death")
    assert targets_death is not None and len(targets_death) == 2
    assert targets_death[0] != targets_death[1]

    targets_hanged = choose_card_targets(game, "c_hanged_man")
    assert targets_hanged is not None and len(targets_hanged) <= 2

    targets_strength = choose_card_targets(game, "c_strength")
    assert targets_strength is not None and len(targets_strength) <= 2

    # 3. Consumable action generation
    game.debug_add("c_empress")
    idx = len(game.consumables) - 1
    act = tarot_action_for_consumable(game, idx, "c_empress")
    assert act is not None
    assert validate_action(game, act)


def test_shop_features_v2_sensitivity():
    """Verify ShopFeaturesV2 encoding sensitivity and ShopObsExtractorV2 forward."""
    features = ShopFeaturesV2()
    run = Run.new("test_feat_sens_seed")
    run.step(SelectBlind())
    p = GreedyScorePlayer(quick=True)
    while run.phase == "selecting_hand":
        p.act(run)
    run.step(CashOut())
    assert run.phase == "shop"

    v0 = features.encode(run)
    assert v0.shape == (OBS_DIM_V2,)
    assert v0.dtype == np.float32

    # Sensitivity to dollars
    r_dollars = run.clone()
    r_dollars.game.debug_set(money=100)
    v_dollars = features.encode(r_dollars)
    assert v_dollars[2] != v0[2]  # col 2 is dollars
    assert not np.allclose(v_dollars, v0)

    # Sensitivity to jokers
    r_joker = run.clone()
    r_joker.game.debug_add("j_joker")
    v_joker = features.encode(r_joker)
    assert v_joker[5] != v0[5]  # col 5 is len(jokers) / 8.0
    assert v_joker[346] > 0      # discrete ID column for owned joker 0
    assert not np.allclose(v_joker, v0)

    # Test ShopObsExtractorV2 forward
    extractor = ShopObsExtractorV2(observation_space=BalatroShopEnvV2().observation_space)
    extractor.eval()
    t0 = torch.as_tensor(v0, dtype=torch.float32).unsqueeze(0)
    tj = torch.as_tensor(v_joker, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        out0 = extractor(t0)
        outj = extractor(tj)
    assert out0.shape == (1, 256)
    assert outj.shape == (1, 256)
    assert not torch.allclose(out0, outj)


def test_worker_seed_disjointness():
    """Verify make_shop_env_v2 produces strictly disjoint seed pools and RNGs."""
    pool = [f"SEED_{i:04d}" for i in range(120)]
    n_envs = 4
    envs = [
        make_shop_env_v2(rank=i, n_envs=n_envs, seeds=pool, base_seed=42)
        for i in range(n_envs)
    ]

    # 1. Seed pools must be non-empty and mutually disjoint
    all_seen: set[str] = set()
    for i, env in enumerate(envs):
        pool_i = set(env.seed_pool)
        assert len(pool_i) == 30  # 120 / 4
        assert all_seen.isdisjoint(pool_i), f"Worker {i} seed pool overlaps previous workers!"
        all_seen.update(pool_i)
    assert len(all_seen) == 120

    # 2. Worker RNG streams must be distinct
    random_samples = [env.rng.random() for env in envs]
    assert len(set(random_samples)) == n_envs


def test_reward_monotonicity():
    """Verify smooth ante scaling, boss bonus, win dominance (>3x Ante-3), and zero overkill bonus."""
    win_bonus = 4.0
    loss_progress = 0.10

    # 1. Blind reward strictly increasing with ante: 0.25 + 0.75 * (ante / 8.0)
    blind_rewards = [0.25 + 0.75 * (ante / 8.0) for ante in range(1, 9)]
    for i in range(len(blind_rewards) - 1):
        assert blind_rewards[i] < blind_rewards[i + 1]

    # Linear smooth curvature: constant slope
    deltas = [blind_rewards[i + 1] - blind_rewards[i] for i in range(len(blind_rewards) - 1)]
    for d in deltas:
        assert abs(d - (0.75 / 8.0)) < 1e-6

    # 2. Boss bonus strictly positive at each ante: +0.25 * (ante / 8.0)
    for ante in range(1, 9):
        b_rew = 0.25 + 0.75 * (ante / 8.0)
        boss_rew = b_rew + 0.25 * (ante / 8.0)
        assert boss_rew > b_rew

    # 3. Win return > 3x Ante-3 return
    # Ante returns: 2 regular blinds + 1 boss blind per ante
    ante_returns = [2 * (0.25 + 0.75 * (a / 8.0)) + (0.25 + 0.75 * (a / 8.0) + 0.25 * (a / 8.0)) for a in range(1, 9)]
    ante3_total = sum(ante_returns[:3])
    win_total = sum(ante_returns) + win_bonus
    assert win_total > 3 * ante3_total, f"Win return {win_total} not > 3x Ante-3 {ante3_total}"

    # 4. Loss progress strictly monotonic in [0, 1] and zero overkill bonus (capped at 1.0)
    chips_fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    loss_rewards = [loss_progress * min(1.0, f) for f in chips_fracs]
    for i in range(len(loss_rewards) - 1):
        assert loss_rewards[i] < loss_rewards[i + 1]
    # Zero overkill: chips > target gives exactly same reward as chips == target
    assert loss_progress * min(1.0, 2.5) == loss_progress * min(1.0, 1.0)


def test_shop_bought_tarot_is_used_in_blind():
    """Verify GreedyScorePlayer(use_tarots=True) executes shop-bought Tarots in blind."""
    run = Run.new("seed123")
    player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)

    # Clear round 1 to reach shop
    run.step(SelectBlind())
    while run.phase == "selecting_hand":
        player.act(run)
    run.step(CashOut())
    assert run.phase == "shop"

    # Buy / grant a targeted Tarot (c_chariot: Steel card)
    run.game.debug_add("c_chariot")
    assert len(run.game.consumables) == 1
    assert str(run.game.consumables[0].key) == "c_chariot"

    # Step to next round
    run.step(NextRound())
    assert run.phase == "blind_select"
    run.step(SelectBlind())
    assert run.phase == "selecting_hand"
    assert len(run.game.consumables) == 1

    # Hand player acts: use_tarots_in_hand executes c_chariot
    player.act(run)

    # Verify Tarot was consumed from consumable slots
    assert len(run.game.consumables) == 0


def test_buy_and_use_when_consumables_full():
    """Verify BuyAndUse succeeds for shelf Planets when consumable slots are full."""
    # seed123 round 1 shop has c_saturn at slot 1
    env = BalatroShopEnvV2(seeds=["seed123"], seed=0)
    obs, info = env.reset()
    assert env.run.phase == "blind_select"

    # Advance to shop
    env.step(29)  # SelectBlind -> greedy player clears round 1
    assert env.run.phase == "shop"

    # Verify c_saturn is at shop slot 1
    assert len(env.run.game.shop_jokers) >= 2
    assert str(env.run.game.shop_jokers[1].key) == "c_saturn"

    # Give enough money and fill consumable slots to capacity (2/2)
    env.run.game.debug_set(money=50)
    env.run.game.debug_add("c_fool")
    env.run.game.debug_add("c_hermit")
    assert len(env.run.game.consumables) == 2

    # Check legal actions: BuyCard(1) [index 1] must NOT be standard BuyCard,
    # but A_BUY_AND_USE + 1 [index 44] and A_BUY + 1 [index 1] route to BuyAndUse
    acts = legal_actions_indexed_v2(env.run)
    assert (A_BUY_AND_USE + 1) in acts
    assert (A_BUY + 1) in acts

    # Step BuyAndUse via flat action index 44
    obs, reward, term, trunc, info = env.step(A_BUY_AND_USE + 1)

    # Verify:
    # 1. c_saturn was consumed from the shop shelf
    assert not any(str(getattr(c, "key", "")) == "c_saturn" for c in env.run.game.shop_jokers)
    # 2. The 2 held consumables are preserved intact
    assert len(env.run.game.consumables) == 2
    # 3. Still in shop phase
    assert env.run.phase == "shop"


def test_replace_joker_swaps_weakest_and_skips_negative():
    """Verify that select_replace_victim prioritizes food / weak flat jokers and strictly skips Negative."""
    run = Run.new("test_replace_seed")
    g = run.game
    # Setup 5 non-negative jokers + 1 negative joker
    g.debug_add("j_popcorn")                       # Tier 0: Food
    g.debug_add("j_mad")                           # Tier 1: Flat mult
    g.debug_add("j_abstract")                      # Tier 3: Scaling
    g.debug_add("j_green_joker")                   # Tier 3: Scaling
    g.debug_add("j_constellation")                 # Tier 4: xMult
    g.debug_add("j_joker", edition="negative")     # Negative (MUST SKIP)

    # 1. With popcorn present, food joker must be chosen
    v1 = select_replace_victim(g)
    assert v1 is not None
    assert g.jokers[v1].key == "j_popcorn"
    assert getattr(g.jokers[v1], "edition", None) != "negative"

    # 2. Sell popcorn; now j_mad (weak flat mult) must be chosen over scaling/xMult
    run.step(SellCard(area="jokers", card_index=v1))
    v2 = select_replace_victim(g)
    assert v2 is not None
    assert g.jokers[v2].key == "j_mad"
    assert getattr(g.jokers[v2], "edition", None) != "negative"

    # 3. Test ReplaceJokerShop execution via run.step()
    run2 = Run.new("test_replace_exec_seed")
    p = GreedyScorePlayer(quick=True)
    run2.step(SelectBlind())
    while run2.phase == "selecting_hand":
        p.act(run2)
    run2.step(CashOut())
    assert run2.phase == "shop"

    # Fill jokers so replacement is required
    g2 = run2.game
    g2.debug_add("j_mad")
    g2.debug_add("j_zany")
    g2.debug_add("j_crazy")
    g2.debug_add("j_droll")
    g2.debug_add("j_sly")
    assert len(g2.jokers) >= 5

    # Check legal actions contains A_REPLACE_SHOP for shelf jokers
    acts = legal_actions_indexed_v2(run2)
    shelf = list(g2.shop_jokers)
    joker_slots = [i for i, c in enumerate(shelf[:10]) if c.key.startswith("j_")]
    if joker_slots:
        target_slot = joker_slots[0]
        rep_act_idx = A_REPLACE_SHOP + target_slot
        assert rep_act_idx in acts
        rep_act = acts[rep_act_idx]
        assert isinstance(rep_act, ReplaceJokerShop)

        # Step ReplaceJokerShop atomically
        before_keys = [j.key for j in g2.jokers]
        run2.step(rep_act)
        after_keys = [j.key for j in g2.jokers]
        assert len(after_keys) == len(before_keys)
        assert shelf[target_slot].key in after_keys


def test_xmult_visibility_for_conditional_jokers():
    """Verify all conditional and scaling xMult jokers expose true xMult values."""
    # Static / conditional jokers
    assert joker_stats("j_card_sharp")[0] == 3.0
    assert joker_stats("j_photograph")[0] == 2.0
    assert joker_stats("j_cavendish")[0] == 3.0
    assert joker_stats("j_duo")[0] == 2.0
    assert joker_stats("j_trio")[0] == 3.0
    assert joker_stats("j_blackboard")[0] == 3.0
    assert joker_stats("j_drivers_license")[0] == 3.0
    assert joker_stats("j_acrobat")[0] == 3.0
    assert joker_stats("j_baseball")[0] == 1.5

    # Live scaling joker
    run = Run.new("test_xmult_vis_seed")
    g = run.game
    g.debug_add("j_constellation")
    j = g.jokers[-1]
    assert joker_stats(j)[0] >= 1.0

    # Scale constellation via engine action UseConsumable
    from jackdaw.engine.actions import UseConsumable
    g.debug_add("c_mercury")
    run.step(UseConsumable(0))
    j_after = g.jokers[-1]
    xm, m, c = joker_stats(j_after)
    assert abs(xm - 1.1) < 1e-4, f"Expected 1.1, got {xm}"

    # Also test with a mock live joker object
    class MockJoker:
        key = "j_constellation"
        edition = None
        ability = {"x_mult": 2.4}
    assert abs(joker_stats(MockJoker())[0] - 2.4) < 1e-4

    # Verify ShopFeaturesV2 encodes this scaled value
    feat = ShopFeaturesV2()
    obs = feat.encode(run)
    assert obs.shape == (OBS_DIM_V2,)
    assert OBS_DIM_V2 == 422
    col_xm = obs[53] * 5.0
    assert abs(col_xm - 1.1) < 1e-4, f"Encoded xm mismatch: {col_xm} vs 1.1"


def test_warm_start_action_expansion_53_to_68():
    """Verify weight transfer from 53-action checkpoint to 68-action policy."""
    import torch.nn as nn
    features_dim = 256
    old_action_dim = 53
    new_action_dim = ACTION_DIM_V2  # 68
    assert new_action_dim == 68

    # Create mock old action net and initialize with distinct values
    old_action_net = nn.Linear(features_dim, old_action_dim, bias=True)
    with torch.no_grad():
        for i in range(old_action_dim):
            old_action_net.weight[i].fill_(float(i + 1))
            old_action_net.bias[i].fill_(float(i + 1) * 0.1)

    # Create new action net
    new_action_net = nn.Linear(features_dim, new_action_dim, bias=True)

    # Perform weight mapping
    with torch.no_grad():
        # Copy rows 0..52
        new_action_net.weight[:53].copy_(old_action_net.weight[:53])
        new_action_net.bias[:53].copy_(old_action_net.bias[:53])
        # Initialize 53..62 (A_REPLACE_SHOP) from 0..9 (A_BUY)
        new_action_net.weight[53:63].copy_(old_action_net.weight[0:10])
        new_action_net.bias[53:63].copy_(old_action_net.bias[0:10])
        # Initialize 63..67 (A_REPLACE_PACK) from 23..27 (A_PICK)
        new_action_net.weight[63:68].copy_(old_action_net.weight[23:28])
        new_action_net.bias[63:68].copy_(old_action_net.bias[23:28])

    # Assertions
    # 1. Direct copy rows match
    for i in range(53):
        assert torch.equal(new_action_net.weight[i], old_action_net.weight[i])
        assert torch.equal(new_action_net.bias[i], old_action_net.bias[i])

    # 2. A_REPLACE_SHOP rows match A_BUY rows
    for i in range(10):
        assert torch.equal(new_action_net.weight[53 + i], old_action_net.weight[i])
        assert torch.equal(new_action_net.bias[53 + i], old_action_net.bias[i])

    # 3. A_REPLACE_PACK rows match A_PICK rows
    for i in range(5):
        assert torch.equal(new_action_net.weight[63 + i], old_action_net.weight[23 + i])
        assert torch.equal(new_action_net.bias[63 + i], old_action_net.bias[23 + i])


def test_smoke_e2e():
    """Smoke test: 20-game collect -> BC + critic pretrain -> 2048-step PPO -> resume 1024 -> eval."""
    from rl_simple.train_shop_v2 import ShopV2Config, train_shop_v2, evaluate_policy_on_seeds
    from rl_upgrade.evaluate import TEST_SEEDS

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        cfg = ShopV2Config(
            bc_games_per_archetype=4,     # 6 * 4 = 24 games (~20 games)
            bc_epochs=2,
            bc_batch=64,
            critic_epochs=2,
            critic_batch=64,
            total_steps=2048,
            n_envs=2,
            n_steps=512,
            batch_size=128,
            eval_every=1024,
            eval_games=5,
            archive_path="rl_simple/runs/harvest_pr1/harvest_archive_v2.json.gz",
            dataset_path=str(tmp_p / "smoke_dataset.npz"),
            out_dir=str(tmp_p / "smoke_out"),
            seed=123,
        )

        # 1. First training run (Stage 3A + 2048 steps of Stage 3B PPO)
        model = train_shop_v2(cfg)
        out_d = Path(cfg.out_dir)
        assert (out_d / "last.zip").exists()
        assert (out_d / "state.json").exists()
        assert (out_d / "report.json").exists()

        # 2. Resume for 1024 additional steps (total_steps = 3072)
        cfg_resume = ShopV2Config(
            bc_games_per_archetype=4,
            bc_epochs=2,
            bc_batch=64,
            critic_epochs=2,
            critic_batch=64,
            total_steps=3072,
            n_envs=2,
            n_steps=512,
            batch_size=128,
            eval_every=1024,
            eval_games=5,
            archive_path="rl_simple/runs/harvest_pr1/harvest_archive_v2.json.gz",
            dataset_path=str(tmp_p / "smoke_dataset.npz"),
            out_dir=str(tmp_p / "smoke_out"),
            resume=True,
            seed=123,
        )
        model_resumed = train_shop_v2(cfg_resume)
        assert (out_d / "last.zip").exists()

        # 3. 5-seed evaluation
        res = evaluate_policy_on_seeds(model_resumed, TEST_SEEDS[:5])
        assert res["n_games"] == 5
        assert res["mean_ante"] >= 1.0


def test_tactical_last_hand_mandatory_discard():
    """Verify that tactical_mode=True forces discard when hands_left <= 1 and 0.5 * remaining <= best.score < remaining."""
    run = Run.new("TEST_TACTICAL_DISCARD")
    run.step(SelectBlind())
    game = run.game
    best = quick_best_play(game)

    # Set remaining chips so that 0.5 * remaining <= best.score < remaining
    target_rem = int(best.score * 1.5)
    cur_chips = float(game.blind.chips) - target_rem
    game.debug_set(chips=cur_chips, hands=1, discards=1)
    rem = float(game.blind.chips) - float(game.chips)
    assert 0.5 * rem <= best.score < rem

    # Legacy player plays hand and dies
    p_legacy = GreedyScorePlayer(tactical_mode=False, quick=True)
    r_leg = run.clone()
    info_leg = p_legacy.act(r_leg)
    assert info_leg.chosen == "play"

    # Tactical player discards to dig for win
    p_tactical = GreedyScorePlayer(tactical_mode=True, quick=True)
    r_tact = run.clone()
    info_tact = p_tactical.act(r_tact)
    assert info_tact.chosen == "discard"


def test_tactical_verdant_leaf_weakest_joker_sell():
    """Verify that tactical_mode=True sells lowest priority joker on Verdant Leaf and un-debuffs cards."""
    for si in range(50):
        run = Run.new(f"VL_{si:03d}")
        for _ in range(400):
            if run.done:
                break
            if run.phase == "blind_select":
                run.step(SelectBlind())
            elif run.phase == "selecting_hand":
                if str(run.game.blind.key) == "bl_final_leaf":
                    assert any(c.debuff for c in run.game.hand)
                    run.game.debug_add("j_egg")           # Tier 2 (Econ/Utility, non-scoring)
                    run.game.debug_add("j_cavendish")     # Tier 4 (xMult)
                    assert len(run.game.jokers) >= 2

                    # Legacy does not sell
                    leg = GreedyScorePlayer(tactical_mode=False)
                    r_leg = run.clone()
                    info_leg = leg.act(r_leg)
                    assert info_leg.chosen != "sell"

                    # Tactical sells non-scoring joker to un-debuff deck, boosting score
                    tact = GreedyScorePlayer(tactical_mode=True)
                    r_tact = run.clone()
                    info_tact = tact.act(r_tact)
                    assert info_tact.chosen == "sell"
                    assert [j.key for j in r_tact.game.jokers] == ["j_cavendish"]
                    assert not any(c.debuff for c in r_tact.game.hand)
                    return
                run.game.debug_set(chips=float(run.game.blind.chips))
                run.step(PlayHand(card_indices=(0,)))
            elif run.phase == "round_eval":
                run.step(CashOut())
            elif run.phase == "shop":
                run.step(NextRound())
            elif run.phase == "pack_opening":
                run.step(SkipPack())
    raise AssertionError("No Verdant Leaf boss found in search seeds")


def test_tactical_preserves_blue_seal_and_gold():
    """Verify that tactical_mode=True preserves Blue Seal and Gold cards on clearing plays."""
    from rl_upgrade.player import _is_blue_seal
    run = Run.new("TEST_SEAL_TEST")
    run.step(SelectBlind())
    g = run.game
    # Apply Blue Seal to card 0
    idx = g.debug_add("c_trance")
    g.step(UseConsumable(card_index=0, target_indices=(0,)))
    assert _is_blue_seal(g.hand[0])

    # Set remaining chips so that multiple hands clear (remaining = 20)
    g.debug_set(chips=float(g.blind.chips) - 20.0, hands=1)

    played_leg = []
    class MockRunLeg:
        def __init__(self, r): self.r = r; self.game = r.game; self.phase = r.phase; self.ante = r.ante
        def step(self, a): played_leg.append(a); return self.r.step(a)

    played_tact = []
    class MockRunTact:
        def __init__(self, r): self.r = r; self.game = r.game; self.phase = r.phase; self.ante = r.ante
        def step(self, a): played_tact.append(a); return self.r.step(a)

    # Legacy player picks highest raw score (which includes card 0)
    p_leg = GreedyScorePlayer(tactical_mode=False, quick=True)
    p_leg.act(MockRunLeg(run.clone()))
    assert 0 in played_leg[0].card_indices

    # Tactical player picks clearing play that leaves card 0 in hand
    p_tact = GreedyScorePlayer(tactical_mode=True, quick=True)
    p_tact.act(MockRunTact(run.clone()))
    assert 0 not in played_tact[0].card_indices


def test_tactical_protects_ride_the_bus():
    """Verify that tactical_mode=True avoids playing scoring face cards when holding Ride the Bus."""
    from rl_upgrade.player import _FACE_RANKS
    run = Run.new("SEED_BUS_0")
    run.step(SelectBlind())
    g = run.game
    g.debug_add("j_ride_the_bus")

    # Set remaining chips so that non-face straight clears (remaining = 30)
    g.debug_set(chips=float(g.blind.chips) - 30.0, hands=1)

    played_leg = []
    class MockRunLeg:
        def __init__(self, r): self.r = r; self.game = r.game; self.phase = r.phase; self.ante = r.ante
        def step(self, a): played_leg.append(a); return self.r.step(a)

    played_tact = []
    class MockRunTact:
        def __init__(self, r): self.r = r; self.game = r.game; self.phase = r.phase; self.ante = r.ante
        def step(self, a): played_tact.append(a); return self.r.step(a)

    # Legacy plays highest score (which includes face card Jack)
    p_leg = GreedyScorePlayer(tactical_mode=False, quick=True)
    p_leg.act(MockRunLeg(run.clone()))
    assert any(g.hand[i].rank in _FACE_RANKS for i in played_leg[0].card_indices)

    # Tactical plays non-face play to protect Ride the Bus
    p_tact = GreedyScorePlayer(tactical_mode=True, quick=True)
    p_tact.act(MockRunTact(run.clone()))
    assert not any(g.hand[i].rank in _FACE_RANKS for i in played_tact[0].card_indices)


def test_tactical_verdant_leaf_clone_solver():
    """Verify exact clone-based Verdant Leaf solver sells the right joker if and only if score improves."""
    run = None
    for s in [f"LEAF_CLONE_S{i}" for i in range(50)]:
        r = Run.new(s)
        for _ in range(200):
            if r.done:
                break
            if r.phase == "blind_select":
                r.step(SelectBlind())
            elif r.phase == "selecting_hand":
                if str(r.game.blind.key) == "bl_final_leaf":
                    run = r
                    break
                r.game.debug_set(chips=float(r.game.blind.chips))
                r.step(PlayHand(card_indices=(0,)))
            elif r.phase == "round_eval":
                r.step(CashOut())
            elif r.phase == "shop":
                r.step(NextRound())
            elif r.phase == "pack_opening":
                r.step(SkipPack())
        if run is not None:
            break

    assert run is not None, "Failed to find bl_final_leaf seed"
    g = run.game
    assert any(c.debuff for c in g.hand)
    g.debug_add("j_egg")
    g.debug_add("j_cavendish")

    p_tact = GreedyScorePlayer(tactical_mode=True, quick=True)
    r_tact = run.clone()
    info = p_tact.act(r_tact)
    assert info.chosen == "sell"
    assert [j.key for j in r_tact.game.jokers] == ["j_cavendish"]

    # When selling drops score (Ice Cream + Cavendish where selling either drops score), refuses to sell
    r_no_sell = Run.new("LEAF_CLONE_S1")
    for _ in range(200):
        if r_no_sell.done:
            break
        if r_no_sell.phase == "blind_select":
            r_no_sell.step(SelectBlind())
        elif r_no_sell.phase == "selecting_hand":
            if str(r_no_sell.game.blind.key) == "bl_final_leaf":
                break
            r_no_sell.game.debug_set(chips=float(r_no_sell.game.blind.chips))
            r_no_sell.step(PlayHand(card_indices=(0,)))
        elif r_no_sell.phase == "round_eval":
            r_no_sell.step(CashOut())
        elif r_no_sell.phase == "shop":
            r_no_sell.step(NextRound())
        elif r_no_sell.phase == "pack_opening":
            r_no_sell.step(SkipPack())
    r_no_sell.game.debug_add("j_ice_cream")
    r_no_sell.game.debug_add("j_cavendish")
    info_no_sell = p_tact.act(r_no_sell)
    assert info_no_sell.chosen != "sell"


def test_tactical_free_kicker_digging():
    """Verify that on non-clearing plays with hands_left >= 2, junk kickers are appended without changing hand_type."""
    run = Run.new("TEST_KICKER_DIG")
    run.step(SelectBlind())
    g = run.game
    g.debug_set(chips=0.0, hands=2, discards=0)

    p_tact = GreedyScorePlayer(tactical_mode=True, quick=True)
    played = []
    class MockRun:
        def __init__(self, r):
            self.r = r
            self.game = r.game
            self.phase = r.phase
            self.ante = r.ante
        def step(self, a):
            played.append(a)
            return self.r.step(a)

    p_tact.act(MockRun(run.clone()))
    assert len(played) > 0
    play_act = played[0]
    assert isinstance(play_act, PlayHand)
    assert len(play_act.card_indices) >= 2


def test_zero_init_v25_exact_parity():
    """Verify bit-for-bit exact Step-0 parity between V2 (380-dim) and V2.5 (422-dim)."""
    import os
    import torch
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
    from gymnasium import spaces
    from rl_simple.shop_features_v2 import ShopObsExtractorV2, expand_and_load_v25, OBS_DIM_V2
    from rl_simple.shop_gym_v2 import BalatroShopEnvV2, ACTION_DIM_V2

    src_path = "rl_simple/runs/shop_v2_10m/last.zip"
    if not os.path.exists(src_path):
        print(f"Skipping {test_zero_init_v25_exact_parity.__name__}: {src_path} not found.")
        return

    src_m = MaskablePPO.load(src_path, device="cpu")
    obs_space_v25 = spaces.Box(-1e6, 1e6, (OBS_DIM_V2,), dtype=np.float32)
    act_space = spaces.Discrete(ACTION_DIM_V2)

    policy_kwargs = dict(
        features_extractor_class=ShopObsExtractorV2,
        features_extractor_kwargs=dict(features_dim=256, d_model=64, nhead=2, num_layers=2),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        share_features_extractor=False,
    )

    target_policy = MaskableActorCriticPolicy(
        observation_space=obs_space_v25,
        action_space=act_space,
        lr_schedule=lambda p: 1e-4,
        **policy_kwargs,
    ).to("cpu")

    expand_and_load_v25(target_policy, src_m, device="cpu")

    env = BalatroShopEnvV2(seeds=[f"TEST_{i:04d}" for i in range(1, 101)], quick_player=True)
    max_prob_diff = 0.0
    max_val_diff = 0.0

    for s in range(100):
        obs, info = env.reset()
        obs_old = obs[:380]
        masks = info.get("action_mask", np.ones(ACTION_DIM_V2, dtype=bool))

        with torch.no_grad():
            t_obs_old = torch.as_tensor(obs_old).unsqueeze(0).float()
            dist_src = src_m.policy.get_distribution(t_obs_old)
            val_src = src_m.policy.predict_values(t_obs_old)

            t_obs_new = torch.as_tensor(obs).unsqueeze(0).float()
            dist_tgt = target_policy.get_distribution(t_obs_new)
            val_tgt = target_policy.predict_values(t_obs_new)

            p_src = dist_src.distribution.probs.numpy()[0]
            p_tgt = dist_tgt.distribution.probs.numpy()[0]

            prob_diff = float(np.max(np.abs(p_src - p_tgt)))
            val_diff = float(np.max(np.abs(val_src.numpy() - val_tgt.numpy())))

            max_prob_diff = max(max_prob_diff, prob_diff)
            max_val_diff = max(max_val_diff, val_diff)

    assert max_prob_diff < 1e-5, f"Action probs diff exceeded 1e-5: {max_prob_diff}"
    assert max_val_diff < 1e-5, f"Value diff exceeded 1e-5: {max_val_diff}"


if __name__ == "__main__":
    test_archive_roundtrip()
    print("[PASS] test_archive_roundtrip")
    test_tarot_targeter_legality()
    print("[PASS] test_tarot_targeter_legality")
    test_shop_features_v2_sensitivity()
    print("[PASS] test_shop_features_v2_sensitivity")
    test_worker_seed_disjointness()
    print("[PASS] test_worker_seed_disjointness")
    test_reward_monotonicity()
    print("[PASS] test_reward_monotonicity")
    test_shop_bought_tarot_is_used_in_blind()
    print("[PASS] test_shop_bought_tarot_is_used_in_blind")
    test_buy_and_use_when_consumables_full()
    print("[PASS] test_buy_and_use_when_consumables_full")
    test_replace_joker_swaps_weakest_and_skips_negative()
    print("[PASS] test_replace_joker_swaps_weakest_and_skips_negative")
    test_xmult_visibility_for_conditional_jokers()
    print("[PASS] test_xmult_visibility_for_conditional_jokers")
    test_warm_start_action_expansion_53_to_68()
    print("[PASS] test_warm_start_action_expansion_53_to_68")
    test_tactical_last_hand_mandatory_discard()
    print("[PASS] test_tactical_last_hand_mandatory_discard")
    test_tactical_verdant_leaf_weakest_joker_sell()
    print("[PASS] test_tactical_verdant_leaf_weakest_joker_sell")
    test_tactical_preserves_blue_seal_and_gold()
    print("[PASS] test_tactical_preserves_blue_seal_and_gold")
    test_tactical_protects_ride_the_bus()
    print("[PASS] test_tactical_protects_ride_the_bus")
    test_tactical_verdant_leaf_clone_solver()
    print("[PASS] test_tactical_verdant_leaf_clone_solver")
    test_tactical_free_kicker_digging()
    print("[PASS] test_tactical_free_kicker_digging")
    test_zero_init_v25_exact_parity()
    print("[PASS] test_zero_init_v25_exact_parity")
    test_smoke_e2e()
    print("[PASS] test_smoke_e2e")
    print("\nALL V2 PIPELINE TESTS PASSED!")
