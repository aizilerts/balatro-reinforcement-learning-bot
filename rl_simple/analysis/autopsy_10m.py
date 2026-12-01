"""Autopsy and Statistical Analysis for shop_v2_10m vs shop_v2_5m on 300 TEST_SEEDS."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

def std_norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "rl_upgrade") not in sys.path:
    sys.path.insert(0, str(_ROOT / "rl_upgrade"))

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut
from rl_upgrade.evaluate import TEST_SEEDS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.shopper import HeuristicShopper
from rl_upgrade.sim import Run
from rl_simple.shop_features_v2 import ShopFeaturesV2, ShopObsExtractorV2
from rl_simple.shop_gym_v2 import (
    A_CONTINUE,
    POLICY_PHASES,
    action_mask_v2,
    legal_actions_indexed_v2,
)
from sb3_contrib import MaskablePPO


def run_autopsy() -> None:
    seeds = list(TEST_SEEDS)[:300]
    custom_objects = {
        "features_extractor_class": ShopObsExtractorV2,
        "features_extractor_kwargs": dict(features_dim=256),
    }

    p_tactical = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True, tactical_mode=True)
    m_10m = MaskablePPO.load("rl_simple/runs/shop_v2_10m/last.zip", custom_objects=custom_objects)
    m_5m = MaskablePPO.load("rl_simple/runs/shop_v2_5m/last.zip", custom_objects=custom_objects)
    features = ShopFeaturesV2()

    print(f"Rolling out shop_v2_10m/last.zip on {len(seeds)} TEST_SEEDS...")
    runs_10m: list[Run] = []
    t0 = time.perf_counter()

    for i, s in enumerate(seeds):
        r = Run.new(s)
        decs = 0
        while not r.done and decs < 400 and r.steps < 4000:
            if r.phase in POLICY_PHASES:
                acts = legal_actions_indexed_v2(r)
                if not acts:
                    break
                obs = features.encode(r)
                mask = action_mask_v2(r)
                act_idx, _ = m_10m.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                try:
                    r.step(act)
                except IllegalActionError:
                    pass
                decs += 1
            elif r.phase == "selecting_hand":
                try:
                    p_tactical.act(r)
                except IllegalActionError:
                    pass
            elif r.phase == "round_eval":
                try:
                    r.step(CashOut())
                except IllegalActionError:
                    pass
            else:
                break
        runs_10m.append(r)

    elapsed_10m = time.perf_counter() - t0
    print(f"10M Rollout complete in {elapsed_10m:.1f}s ({elapsed_10m/len(seeds)*1000:.1f} ms/game).")

    print(f"Rolling out shop_v2_5m/last.zip on {len(seeds)} TEST_SEEDS...")
    runs_5m: list[Run] = []
    t0 = time.perf_counter()

    for i, s in enumerate(seeds):
        r = Run.new(s)
        decs = 0
        while not r.done and decs < 400 and r.steps < 4000:
            if r.phase in POLICY_PHASES:
                acts = legal_actions_indexed_v2(r)
                if not acts:
                    break
                obs = features.encode(r)
                mask = action_mask_v2(r)
                act_idx, _ = m_5m.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                try:
                    r.step(act)
                except IllegalActionError:
                    pass
                decs += 1
            elif r.phase == "selecting_hand":
                try:
                    p_tactical.act(r)
                except IllegalActionError:
                    pass
            elif r.phase == "round_eval":
                try:
                    r.step(CashOut())
                except IllegalActionError:
                    pass
            else:
                break
        runs_5m.append(r)

    elapsed_5m = time.perf_counter() - t0
    print(f"5M Rollout complete in {elapsed_5m:.1f}s ({elapsed_5m/len(seeds)*1000:.1f} ms/game).")

    antes_10m = np.array([int(r.ante) for r in runs_10m])
    wins_10m = np.array([bool(r.won) for r in runs_10m])

    antes_5m = np.array([int(r.ante) for r in runs_5m])
    wins_5m = np.array([bool(r.won) for r in runs_5m])

    diffs_ante = antes_10m - antes_5m
    mean_diff = float(np.mean(diffs_ante))
    se_diff = float(np.std(diffs_ante) / np.sqrt(len(seeds)))
    z_stat = mean_diff / se_diff if se_diff > 0 else 0.0
    p_val = 2.0 * (1.0 - std_norm_cdf(abs(z_stat)))

    print("\n=======================================================")
    print("PAIRED STATISTICAL COMPARISON: 10M vs 5M (300 TEST_SEEDS)")
    print("=======================================================")
    print(f"5M  Mean Ante: {np.mean(antes_5m):.3f} ± {np.std(antes_5m)/np.sqrt(len(seeds)):.3f} | Wins: {np.sum(wins_5m)}/300")
    print(f"10M Mean Ante: {np.mean(antes_10m):.3f} ± {np.std(antes_10m)/np.sqrt(len(seeds)):.3f} | Wins: {np.sum(wins_10m)}/300")
    print(f"Paired Mean Delta: {mean_diff:+.3f} ± {se_diff:.3f}")
    print(f"Paired z-test: z = {z_stat:.3f}, p = {p_val:.2e}")
    print(f"Net Wins Delta: {np.sum(wins_10m) - np.sum(wins_5m):+d} (5M: {np.sum(wins_5m)} -> 10M: {np.sum(wins_10m)})")

    # Detailed Winning Run Autopsy
    print("\n=======================================================")
    print(f"10M WINNING RUNS AUTOPSY ({np.sum(wins_10m)} WINS)")
    print("=======================================================")
    winning_runs = []
    for s, r in zip(seeds, runs_10m):
        if r.won:
            jokers = [getattr(j, "key", str(j)) for j in r.game.jokers]
            winning_runs.append({
                "seed": s,
                "ante": int(r.ante),
                "round": int(r.round),
                "dollars": float(r.dollars),
                "jokers": jokers,
            })
            print(f"WIN {s}: ${r.dollars:.0f} bankroll | {len(jokers)} jokers: {jokers}")

    # Detailed Ante-8 Loss Autopsy
    print("\n=======================================================")
    print(f"10M ANTE-8 LOSSES AUTOPSY")
    print("=======================================================")
    ante8_losses = []
    for s, r in zip(seeds, runs_10m):
        if int(r.ante) == 8 and not r.won:
            blind_key = str(getattr(getattr(r.game, "blind", None), "key", "unknown"))
            target = float(getattr(r.game.blind, "chips", 0) or 0)
            chips = float(getattr(r.game, "chips", 0) or 0)
            pct = (chips / target * 100) if target > 0 else 0.0
            jokers = [getattr(j, "key", str(j)) for j in r.game.jokers]
            ante8_losses.append({
                "seed": s,
                "blind": blind_key,
                "chips": chips,
                "target": target,
                "pct": pct,
                "dollars": float(r.dollars),
                "jokers": jokers,
            })
            print(f"LOSS {s}: {blind_key} | {chips:,.0f} / {target:,.0f} ({pct:.1f}%) | ${r.dollars:.0f} | {jokers}")

    out_file = Path("rl_simple/runs/shop_v2_10m/autopsy_report.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "paired_stats": {
                "mean_ante_5m": float(np.mean(antes_5m)),
                "mean_ante_10m": float(np.mean(antes_10m)),
                "delta_ante": mean_diff,
                "se_delta": se_diff,
                "z_stat": z_stat,
                "p_value": float(p_val),
                "wins_5m": int(np.sum(wins_5m)),
                "wins_10m": int(np.sum(wins_10m)),
                "delta_wins": int(np.sum(wins_10m) - np.sum(wins_5m)),
            },
            "winning_runs": winning_runs,
            "ante8_losses": ante8_losses,
        }, f, indent=2)
    print(f"\nSaved autopsy report to {out_file}")


if __name__ == "__main__":
    run_autopsy()
