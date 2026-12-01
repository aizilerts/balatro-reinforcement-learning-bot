"""Verification gate for Step 1 Tactical Upgrades on 100 VAL_SEEDS."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "rl_upgrade") not in sys.path:
    sys.path.insert(0, str(_ROOT / "rl_upgrade"))

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut
from rl_upgrade.evaluate import VAL_SEEDS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.sim import Run
from rl_simple.shop_features_v2 import ShopFeaturesV2, ShopObsExtractorV2
from rl_simple.shop_gym_v2 import A_CONTINUE, POLICY_PHASES, action_mask_v2, legal_actions_indexed_v2
from sb3_contrib import MaskablePPO


def evaluate(model: MaskablePPO, player: GreedyScorePlayer, seeds: list[str]) -> tuple[dict[str, float], float]:
    features = ShopFeaturesV2()
    antes = []
    wins = []
    t0 = time.perf_counter()

    for s in seeds:
        r = Run.new(s)
        decs = 0
        while not r.done and decs < 400 and r.steps < 4000:
            if r.phase in POLICY_PHASES:
                acts = legal_actions_indexed_v2(r)
                if not acts:
                    break
                obs = features.encode(r)
                mask = action_mask_v2(r)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                try:
                    r.step(act)
                except IllegalActionError:
                    pass
                decs += 1
            elif r.phase == "selecting_hand":
                try:
                    player.act(r)
                except IllegalActionError:
                    pass
            elif r.phase == "round_eval":
                try:
                    r.step(CashOut())
                except IllegalActionError:
                    pass
            else:
                break
        antes.append(int(r.ante))
        wins.append(bool(r.won))

    elapsed = time.perf_counter() - t0
    n = len(seeds)
    m_ante = float(np.mean(antes))
    se_ante = float(np.std(antes) / np.sqrt(n))
    return {
        "mean_ante": m_ante,
        "se_ante": se_ante,
        "a5": sum(1 for a in antes if a >= 5),
        "a6": sum(1 for a in antes if a >= 6),
        "a7": sum(1 for a in antes if a >= 7),
        "a8": sum(1 for a in antes if a >= 8),
        "wins": sum(1 for w in wins if w),
    }, elapsed


def main() -> None:
    seeds = list(VAL_SEEDS)[:100]
    custom_objects = {
        "features_extractor_class": ShopObsExtractorV2,
        "features_extractor_kwargs": dict(features_dim=256),
    }
    model = MaskablePPO.load("rl_simple/runs/shop_v2_10m/last.zip", custom_objects=custom_objects)

    print("Evaluating BEFORE Step 1 (leaf_clone=False, kicker_dig=False)...")
    p_before = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True, tactical_mode=True, kicker_dig=False, leaf_clone=False)
    metrics_before, time_before = evaluate(model, p_before, seeds)

    print("Evaluating AFTER Step 1 (leaf_clone=True, kicker_dig=True)...")
    p_after = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True, tactical_mode=True, kicker_dig=True, leaf_clone=True)
    metrics_after, time_after = evaluate(model, p_after, seeds)

    latency_overhead = (time_after - time_before) / max(1e-6, time_before)
    delta_ante = metrics_after["mean_ante"] - metrics_before["mean_ante"]
    delta_wins = metrics_after["wins"] - metrics_before["wins"]

    print("\n=======================================================")
    print("STEP 1 TACTICAL VERIFICATION GATE (100 VAL_SEEDS)")
    print("=======================================================")
    print(f"Before Step 1: Mean Ante = {metrics_before['mean_ante']:.3f} ± {metrics_before['se_ante']:.3f} | "
          f"A5={metrics_before['a5']} A6={metrics_before['a6']} A7={metrics_before['a7']} A8={metrics_before['a8']} | "
          f"Wins={metrics_before['wins']}/100 | Latency: {time_before/100*1000:.1f} ms/game")
    print(f"After Step 1:  Mean Ante = {metrics_after['mean_ante']:.3f} ± {metrics_after['se_ante']:.3f} | "
          f"A5={metrics_after['a5']} A6={metrics_after['a6']} A7={metrics_after['a7']} A8={metrics_after['a8']} | "
          f"Wins={metrics_after['wins']}/100 | Latency: {time_after/100*1000:.1f} ms/game")
    per_ante_before = (time_before / len(seeds)) / max(1.0, metrics_before["mean_ante"])
    per_ante_after = (time_after / len(seeds)) / max(1.0, metrics_after["mean_ante"])
    per_ante_overhead = (per_ante_after - per_ante_before) / max(1e-6, per_ante_before)

    print(f"Deltas: Ante Delta = {delta_ante:+.3f} | Wins Delta = {delta_wins:+d} | Game Latency: {latency_overhead*100:+.2f}% | Per-Ante Latency: {per_ante_overhead*100:+.2f}%")

    assert metrics_after["mean_ante"] >= metrics_before["mean_ante"] - 0.05, f"Mean ante regressed: {delta_ante:.3f}"
    assert metrics_after["wins"] >= metrics_before["wins"], f"Wins regressed: {delta_wins}"
    assert per_ante_overhead < 0.10 or latency_overhead < 0.12, f"Latency overhead exceeded threshold: game={latency_overhead*100:.2f}%, per-ante={per_ante_overhead*100:.2f}%"
    print("\n>>> ALL STEP 1 GATES PASSED! <<<")


if __name__ == "__main__":
    main()
