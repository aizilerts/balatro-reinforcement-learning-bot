"""Step 1 Diagnostics:
1. Evaluate shop_v2_5m/last.zip on 100 VAL_SEEDS with fixed tactical_mode=True.
2. Autopsy of all Ante-8 runs on 300 TEST_SEEDS to see the 10 losses vs 7 wins.
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "rl_upgrade")

import time

import numpy as np
from sb3_contrib import MaskablePPO

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut, NextRound
from rl_upgrade.evaluate import TEST_SEEDS, VAL_SEEDS
from rl_upgrade.joker_value import joker_stats
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.sim import Run
from rl_simple.shop_gym_v2 import (
    A_CONTINUE,
    A_REROLL,
    A_SKIP,
    POLICY_PHASES,
    ShopFeaturesV2,
    action_mask_v2,
    legal_actions_indexed_v2,
)
from rl_simple.train_shop_v2 import evaluate_policy_on_seeds


def run_val_eval(model: MaskablePPO) -> dict:
    print(f"Evaluating shop_v2_5m/last.zip on {len(VAL_SEEDS)} VAL_SEEDS with tactical_mode=True...")
    t0 = time.perf_counter()
    res = evaluate_policy_on_seeds(model, list(VAL_SEEDS), quick_player=True, tactical_mode=True)
    dt = time.perf_counter() - t0
    print(f"VAL Eval done in {dt:.1f}s ({dt/len(VAL_SEEDS)*1000:.1f} ms/game):")
    print(f"  Mean Ante: {res['mean_ante']:.3f} +/- {res['se_ante']:.3f}")
    print(f"  Reach: A5={res['a5']}, A6={res['a6']}, A7={res['a7']}, A8={res['a8']}")
    print(f"  Wins: {res['wins']} / {res['n_games']}")
    print(f"  Replace rate: {res['replace_rate']*100:.2f}%")
    return res


def run_ante8_autopsy(model: MaskablePPO) -> None:
    feat = ShopFeaturesV2()
    player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True, tactical_mode=True)

    print(f"\nRunning 300 TEST_SEEDS rollout to collect Ante-8 death details...")
    t0 = time.perf_counter()

    ante8_runs = []

    for seed_idx, seed in enumerate(TEST_SEEDS):
        run = Run.new(seed)
        decisions = 0

        bankroll_at_ante8_boss = None
        ante8_boss_key = None
        ante8_boss_target = None
        ante8_boss_chips = None
        ante8_jokers = None
        ante8_hand_levels = None

        while not run.done and decisions < 400 and run.steps < 4000:
            phase = run.phase

            # Record Ante 8 Boss Blind info when entered
            if run.ante == 8 and run.game.blind.boss:
                ante8_boss_key = run.game.blind.key
                ante8_boss_target = float(run.game.blind.chips)
                ante8_boss_chips = float(run.game.chips)
                if bankroll_at_ante8_boss is None:
                    bankroll_at_ante8_boss = float(run.dollars)

            if phase in POLICY_PHASES:
                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or acts.get(A_SKIP)
                if act is None:
                    for a in run.legal():
                        act = a
                        break
                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1
            elif phase == "selecting_hand":
                try:
                    player.act(run)
                except IllegalActionError:
                    pass
            elif phase == "round_eval":
                try:
                    run.step(CashOut())
                except IllegalActionError:
                    pass
            else:
                break

        # Check if reached Ante 8
        if run.ante >= 8:
            won = bool(run.won)
            # Final snapshot
            jokers_info = []
            for j in run.game.jokers:
                xm, raw_mult, chips = joker_stats(j)
                jokers_info.append(f"{j.key}(x{xm:.1f},+m{raw_mult},+c{chips})")

            # Top leveled hand
            top_hand = max(run.game.hand_levels.items(), key=lambda kv: kv[1].level)
            top_hand_str = f"{top_hand[0]} lvl {top_hand[1].level}"

            final_boss_chips = float(run.game.chips) if run.ante == 8 else ante8_boss_chips
            final_boss_target = float(run.game.blind.chips) if run.ante == 8 else ante8_boss_target

            ante8_runs.append({
                "seed": seed,
                "won": won,
                "final_ante": int(run.ante),
                "boss_key": ante8_boss_key or (run.game.blind.key if run.game.blind.boss else "unknown"),
                "chips_scored": final_boss_chips,
                "target_chips": final_boss_target,
                "bankroll": bankroll_at_ante8_boss if bankroll_at_ante8_boss is not None else float(run.dollars),
                "jokers": jokers_info,
                "top_hand": top_hand_str,
            })

    dt = time.perf_counter() - t0
    print(f"300 TEST_SEEDS rollout completed in {dt:.1f}s.")
    print(f"Total Ante-8 runs reached: {len(ante8_runs)}")

    losing_runs = [r for r in ante8_runs if not r["won"]]
    winning_runs = [r for r in ante8_runs if r["won"]]

    print(f"\nWinning Ante-8 runs ({len(winning_runs)}):")
    for r in winning_runs:
        print(f"  [WIN] {r['seed']} vs {r['boss_key']}: scored {r['chips_scored']:,.0f} / {r['target_chips']:,.0f} | Bankroll: ${r['bankroll']:.1f} | Top Hand: {r['top_hand']} | Jokers: {', '.join(r['jokers'])}")

    print(f"\nLosing Ante-8 runs ({len(losing_runs)}):")
    for r in losing_runs:
        pct = (r['chips_scored'] / max(1.0, r['target_chips'])) * 100 if r['target_chips'] else 0.0
        print(f"  [LOSS] {r['seed']} vs {r['boss_key']}: scored {r['chips_scored']:,.0f} / {r['target_chips']:,.0f} ({pct:.1f}%) | Bankroll: ${r['bankroll']:.1f} | Top Hand: {r['top_hand']} | Jokers: {', '.join(r['jokers'])}")


if __name__ == "__main__":
    model_path = Path("rl_simple/runs/shop_v2_5m/last.zip")
    if not model_path.exists():
        print(f"Error: {model_path} does not exist!")
        sys.exit(1)

    print(f"Loading {model_path}...")
    model = MaskablePPO.load(str(model_path))

    run_val_eval(model)
    run_ante8_autopsy(model)
