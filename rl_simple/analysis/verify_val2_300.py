"""Pre-flight 300-seed validation gate on VAL2_SEEDS with V2.5 policy."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Ensure paths
_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.extend([str(_ROOT), str(_ROOT / "rl_upgrade")])

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from rl_simple.shop_features_v2 import OBS_DIM_V2, ShopObsExtractorV2, expand_and_load_v25
from rl_simple.shop_gym_v2 import ACTION_DIM_V2
from rl_simple.train_shop_v2 import VAL2_SEEDS, evaluate_policy_on_seeds


def main() -> None:
    src_path = "rl_simple/runs/shop_v2_10m/last.zip"
    print(f"Loading source model from {src_path}...")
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
    print("V2.5 target policy initialized with zero-init weight transfer.")

    # Wrap policy in a mock model object that responds to .predict
    class MockModel:
        def __init__(self, pol):
            self.policy = pol
        def predict(self, observation, state=None, episode_start=None, deterministic=True, action_masks=None):
            return self.policy.predict(observation, state=state, episode_start=episode_start, deterministic=deterministic, action_masks=action_masks)

    mock_model = MockModel(target_policy)

    print(f"\nEvaluating on {len(VAL2_SEEDS)} VAL2_SEEDS with Tactical Greedy player...")
    t0 = time.perf_counter()
    metrics = evaluate_policy_on_seeds(mock_model, VAL2_SEEDS, quick_player=True, tactical_mode=True)
    t_el = time.perf_counter() - t0

    m_ante = metrics["mean_ante"]
    se_ante = metrics["se_ante"]
    wins = metrics["wins"]
    a5, a6, a7, a8 = metrics["a5"], metrics["a6"], metrics["a7"], metrics["a8"]
    rep_rate = metrics["replace_rate"] * 100.0
    reroll_a4 = metrics["rerolls_per_shop_a4"]
    std_pack_pct = metrics["std_pack_open_pct"] * 100.0
    blue_seals = metrics["blue_seals_taken"]
    avg_exit = metrics["avg_exit_dollars"]

    print("\n" + "=" * 60)
    print("PRE-FLIGHT GATE VERIFICATION: shop_v2_10m/last.zip on 300 VAL2_SEEDS")
    print("=" * 60)
    print(f"Mean Ante:            {m_ante:.3f} ± {se_ante:.3f}")
    print(f"Ante Reach:           A5={a5} ({a5/3:.1f}%), A6={a6} ({a6/3:.1f}%), A7={a7} ({a7/3:.1f}%), A8={a8} ({a8/3:.1f}%)")
    print(f"VAL2 Wins:            {wins} / 300 ({wins/300*100:.2f}%)")
    print(f"Replace Rate:         {rep_rate:.2f}%")
    print(f"Rerolls/Shop (A4+):   {reroll_a4:.2f}")
    print(f"Std Pack Open %:      {std_pack_pct:.1f}%")
    print(f"Blue Seals Taken:     {blue_seals}")
    print(f"Avg Exit Dollars:     ${avg_exit:.2f}")
    print(f"Evaluation Time:      {t_el:.1f}s ({len(VAL2_SEEDS)/t_el:.2f} games/s)")
    print("=" * 60)

    # Sanity checks
    assert m_ante > 4.5, f"Mean ante too low: {m_ante}"
    assert a8 >= 10, f"Ante 8 reach too low: {a8}"
    print("\nGate Verification Passed! Ready for 10M continuation launch.")


if __name__ == "__main__":
    main()
