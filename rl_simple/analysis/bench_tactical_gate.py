"""5-Minute Verification Gate: Tactical Hand Player on 100 VAL_SEEDS.

Evaluates shop_v2_2m/last.zip across:
1. GreedyScorePlayer(use_tarots=True, tactical_mode=False)
2. GreedyScorePlayer(use_tarots=True, tactical_mode=True)
3. SearchPlayer(samples=8, budget=32)

Reports paired deltas, reach (A5/A6/A7/A8), wins, and wall-clock times to confirm Go/No-Go.
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sb3_contrib import MaskablePPO

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut
from rl_upgrade.evaluate import VAL_SEEDS
from rl_upgrade.player import GreedyScorePlayer, SearchPlayer, use_planets, use_tarots_in_hand
from rl_upgrade.sim import Run
from rl_simple.shop_features_v2 import ShopFeaturesV2, ShopObsExtractorV2
from rl_simple.shop_gym_v2 import (
    A_CONTINUE,
    POLICY_PHASES,
    action_mask_v2,
    legal_actions_indexed_v2,
)


class SearchPlayerWithTarots:
    def __init__(self, **kwargs: Any) -> None:
        self.player = SearchPlayer(**kwargs)

    def act(self, run: Run) -> Any:
        if run.phase == "selecting_hand":
            use_planets(run)
            use_tarots_in_hand(run)
        return self.player.act(run)


def evaluate_runner(
    model: MaskablePPO,
    feat: ShopFeaturesV2,
    player: Any,
    seeds: Sequence[str],
    label: str,
) -> dict[str, Any]:
    antes = []
    wins = []
    durations = []

    print(f"Evaluating {label} on {len(seeds)} seeds...")
    t0_total = time.perf_counter()

    for s in seeds:
        t0_game = time.perf_counter()
        run = Run.new(s)
        decs = 0
        while not run.done and decs < 400 and run.steps < 4000:
            if run.phase in POLICY_PHASES:
                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decs += 1
            elif run.phase == "selecting_hand":
                try:
                    player.act(run)
                except IllegalActionError:
                    pass
            elif run.phase == "round_eval":
                try:
                    run.step(CashOut())
                except IllegalActionError:
                    pass
            else:
                break
        dur = time.perf_counter() - t0_game
        durations.append(dur)
        antes.append(int(run.ante))
        wins.append(bool(run.won))

    total_time = time.perf_counter() - t0_total
    n = len(seeds)
    m_ante = float(np.mean(antes))
    se_ante = float(np.std(antes) / np.sqrt(n))
    mean_time = float(np.mean(durations))

    res = {
        "label": label,
        "n_seeds": n,
        "mean_ante": m_ante,
        "se_ante": se_ante,
        "a5": sum(1 for a in antes if a >= 5),
        "a6": sum(1 for a in antes if a >= 6),
        "a7": sum(1 for a in antes if a >= 7),
        "a8": sum(1 for a in antes if a >= 8),
        "wins": sum(wins),
        "mean_time_s": mean_time,
        "total_time_s": total_time,
        "antes": antes,
        "wins_list": wins,
    }
    print(f"  [{label}] Mean Ante = {m_ante:.2f} ± {se_ante:.2f} | A5={res['a5']} A6={res['a6']} A7={res['a7']} A8={res['a8']} | Wins={res['wins']}/{n} | Mean Time: {mean_time*1000:.1f} ms/game")
    return res


def main() -> None:
    model_path = Path("rl_simple/runs/shop_v2_2m/last.zip")
    custom_objects = {
        "features_extractor_class": ShopObsExtractorV2,
        "features_extractor_kwargs": dict(features_dim=256),
    }
    feat = ShopFeaturesV2()
    model = MaskablePPO.load(model_path, custom_objects=custom_objects)

    p_legacy = GreedyScorePlayer(allow_discards=True, quick=True, order_jokers=True, use_tarots=True, tactical_mode=False)
    p_tactical = GreedyScorePlayer(allow_discards=True, quick=True, order_jokers=True, use_tarots=True, tactical_mode=True)
    p_search = SearchPlayerWithTarots(samples=8, budget=32, allow_sells=True, order_jokers=True, seed=42)

    res_leg = evaluate_runner(model, feat, p_legacy, VAL_SEEDS, "Greedy(tactical=False)")
    res_tact = evaluate_runner(model, feat, p_tactical, VAL_SEEDS, "Greedy(tactical=True)")

    # Load search baseline from autopsy_2m.json if present, or run
    autopsy_f = Path("rl_simple/runs/shop_v2_2m/autopsy_2m.json")
    if autopsy_f.exists():
        with open(autopsy_f, "r") as f:
            ad = json.load(f)
            s_data = ad["ceiling_res"]["search"]
            res_search = {
                "label": "SearchPlayer(samples=8, budget=32)",
                "mean_ante": s_data["mean_ante"],
                "se_ante": s_data["se_ante"],
                "a5": s_data["a5"],
                "a6": s_data["a6"],
                "a7": s_data["a7"],
                "a8": s_data["a8"],
                "wins": s_data["wins"],
                "mean_time_s": 1.04,
            }
    else:
        res_search = evaluate_runner(model, feat, p_search, VAL_SEEDS, "SearchPlayer(samples=8, budget=32)")

    # Compute paired deltas
    n = len(VAL_SEEDS)
    diffs = [t - l for t, l in zip(res_tact["antes"], res_leg["antes"])]
    delta_ante = float(np.mean(diffs))
    se_delta = float(np.std(diffs) / np.sqrt(n))
    delta_wins = res_tact["wins"] - res_leg["wins"]
    time_overhead_pct = ((res_tact["mean_time_s"] - res_leg["mean_time_s"]) / max(1e-5, res_leg["mean_time_s"])) * 100.0

    print("\n" + "="*70)
    print("STEP 2: TACTICAL VERIFICATION GATE REPORT (100 VAL_SEEDS)")
    print("="*70)
    print(f"1. Legacy Greedy (tactical=False): {res_leg['mean_ante']:.2f} ± {res_leg['se_ante']:.2f} | A5={res_leg['a5']} A6={res_leg['a6']} A7={res_leg['a7']} A8={res_leg['a8']} | Wins={res_leg['wins']}/100 | {res_leg['mean_time_s']*1000:.1f} ms/game")
    print(f"2. Tactical Greedy (tactical=True): {res_tact['mean_ante']:.2f} ± {res_tact['se_ante']:.2f} | A5={res_tact['a5']} A6={res_tact['a6']} A7={res_tact['a7']} A8={res_tact['a8']} | Wins={res_tact['wins']}/100 | {res_tact['mean_time_s']*1000:.1f} ms/game")
    print(f"3. Reference SearchPlayer:        {res_search['mean_ante']:.2f} ± {res_search['se_ante']:.2f} | A5={res_search['a5']} A6={res_search['a6']} A7={res_search['a7']} A8={res_search['a8']} | Wins={res_search['wins']}/100 | ~1,040 ms/game")
    print("-"*70)
    print(f"Paired Delta (Tactical − Legacy):  {delta_ante:+.2f} ± {se_delta:.2f} ante | Delta Wins: {delta_wins:+d}")
    print(f"Wall-Clock Overhead:               {time_overhead_pct:+.1f}% (Gate requirement: < +15%)")

    pass_gate = (delta_ante >= 0.0 or res_tact["a7"] >= res_leg["a7"] or res_tact["wins"] >= res_leg["wins"]) and (time_overhead_pct < 15.0)
    status_str = "PASS (Proceed to Step 3)" if pass_gate else "FAIL (Stop and Report)"
    print(f"Gate Decision:                     {status_str}")

    out_json = Path("rl_simple/runs/shop_v2_2m/tactical_gate.json")
    with open(out_json, "w") as f:
        json.dump({
            "legacy": {k: v for k, v in res_leg.items() if k not in ("antes", "wins_list")},
            "tactical": {k: v for k, v in res_tact.items() if k not in ("antes", "wins_list")},
            "search": res_search,
            "paired_delta": {
                "delta_ante": delta_ante,
                "se_delta": se_delta,
                "delta_wins": delta_wins,
                "overhead_pct": time_overhead_pct,
            },
            "pass_gate": pass_gate,
        }, f, indent=2)
    print(f"Saved gate results to {out_json}")


if __name__ == "__main__":
    main()
