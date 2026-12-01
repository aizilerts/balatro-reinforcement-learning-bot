"""Step 3: 5-Minute Verification Gate (100 VAL_SEEDS on shop_v2_5m/last.zip).

Compares shop_v2_5m/last.zip on all 100 VAL_SEEDS before vs. after Step 2's tactical synergy upgrades.
Go/No-Go Check: Step 2 must not regress VAL_SEEDS mean ante or wins, and must add < 15% latency overhead.
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "rl_upgrade")

import numpy as np
from sb3_contrib import MaskablePPO

from rl_upgrade.evaluate import VAL_SEEDS
from rl_simple.train_shop_v2 import evaluate_policy_on_seeds


def main() -> None:
    model_path = Path("rl_simple/runs/shop_v2_5m/last.zip")
    if not model_path.exists():
        print(f"Error: {model_path} not found!")
        sys.exit(1)

    print(f"Loading {model_path}...")
    model = MaskablePPO.load(str(model_path))

    print(f"Evaluating shop_v2_5m/last.zip on {len(VAL_SEEDS)} VAL_SEEDS with upgraded tactical_mode=True...")
    t0 = time.perf_counter()
    res = evaluate_policy_on_seeds(model, list(VAL_SEEDS), quick_player=True, tactical_mode=True)
    dt = time.perf_counter() - t0
    ms_per_game = (dt / len(VAL_SEEDS)) * 1000

    # Baseline before Step 2 upgrades (measured in Step 1)
    base_mean = 4.740
    base_se = 0.174
    base_a5 = 65
    base_a6 = 25
    base_a7 = 13
    base_a8 = 6
    base_wins = 2
    base_ms = 353.8

    delta_ante = res["mean_ante"] - base_mean
    delta_wins = res["wins"] - base_wins
    latency_ratio = (ms_per_game - base_ms) / base_ms * 100

    print("\n==========================================================================")
    print("STEP 3: 100 VAL_SEEDS VERIFICATION GATE REPORT")
    print("==========================================================================")
    print(f"Before Step 2: {base_mean:.3f} +/- {base_se:.3f} ante | A5={base_a5}, A6={base_a6}, A7={base_a7}, A8={base_a8} | Wins={base_wins}/100 | Latency={base_ms:.1f} ms/game")
    print(f"After Step 2:  {res['mean_ante']:.3f} +/- {res['se_ante']:.3f} ante | A5={res['a5']}, A6={res['a6']}, A7={res['a7']}, A8={res['a8']} | Wins={res['wins']}/100 | Latency={ms_per_game:.1f} ms/game")
    print(f"Delta:         {delta_ante:+.3f} ante | Delta Wins: {delta_wins:+d} | Latency Overhead: {latency_ratio:+.1f}%")
    print("--------------------------------------------------------------------------")

    # Gate checks
    passed_ante = res["mean_ante"] >= base_mean - 0.05  # within margin / non-regressing
    passed_wins = res["wins"] >= base_wins
    passed_latency = latency_ratio < 15.0

    print(f"Gate check - Mean Ante:     {'PASS' if passed_ante else 'FAIL'} ({res['mean_ante']:.3f} vs baseline {base_mean:.3f})")
    print(f"Gate check - VAL Wins:      {'PASS' if passed_wins else 'FAIL'} ({res['wins']} vs baseline {base_wins})")
    print(f"Gate check - Latency (<15%):{'PASS' if passed_latency else 'FAIL'} ({latency_ratio:+.1f}% overhead)")

    overall_pass = passed_ante and passed_wins and passed_latency
    print(f"\nOVERALL STEP 3 GATE: {'PASSED (GO FOR STEP 4)' if overall_pass else 'FAILED'}")
    print("==========================================================================")

    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
