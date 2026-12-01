"""Autopsy and Statistical Analysis for shop_v2_20m vs shop_v2_10m on 300 TEST_SEEDS."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


def std_norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wilson_score_interval(wins: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = wins / total
    z = 1.95996  # for 95%
    denom = 1.0 + (z**2) / total
    center = (p + (z**2) / (2 * total)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z**2) / (4 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def run_autopsy(report_path: str = "rl_simple/runs/shop_v2_20m/test_report_300.json") -> dict[str, Any]:
    rep_p = Path(report_path)
    if not rep_p.exists():
        print(f"Report not found at {rep_p}")
        sys.exit(1)

    with open(rep_p, "r", encoding="utf-8") as f:
        report = json.load(f)

    n = report["n_seeds"]
    models = report.get("models", {})
    base_leg = report.get("baseline_legacy", {})
    base_tact = report.get("baseline_tactical", {})

    print("\n" + "=" * 80)
    print(f"300 UNTOUCHED TEST_SEEDS BENCHMARK SUMMARY (N={n})")
    print("=" * 80)

    # Print summary table
    headers = ["Policy", "Mean Ante ± SE", "A5", "A6", "A7", "A8", "Wins", "Win Rate (95% CI)"]
    row_fmt = "{:<32} {:<18} {:<6} {:<6} {:<6} {:<6} {:<8} {:<24}"
    print(row_fmt.format(*headers))
    print("-" * 110)

    # Legacy Heuristic
    ci_leg = wilson_score_interval(base_leg['wins'], n)
    print(row_fmt.format(
        "Heuristic + Legacy Greedy",
        f"{base_leg['mean_ante']:.3f} ± {base_leg['se_ante']:.3f}",
        f"{base_leg['a5']}", f"{base_leg['a6']}", f"{base_leg['a7']}", f"{base_leg['a8']}",
        f"{base_leg['wins']}/{n}",
        f"{base_leg['wins']/n*100:.1f}% [{ci_leg[0]*100:.1f}%, {ci_leg[1]*100:.1f}%]"
    ))

    # Tactical Heuristic
    ci_tact = wilson_score_interval(base_tact['wins'], n)
    print(row_fmt.format(
        "Heuristic + Tactical Greedy",
        f"{base_tact['mean_ante']:.3f} ± {base_tact['se_ante']:.3f}",
        f"{base_tact['a5']}", f"{base_tact['a6']}", f"{base_tact['a7']}", f"{base_tact['a8']}",
        f"{base_tact['wins']}/{n}",
        f"{base_tact['wins']/n*100:.1f}% [{ci_tact[0]*100:.1f}%, {ci_tact[1]*100:.1f}%]"
    ))

    # Candidates
    for tag in ["shop_v2_10m_last", "best", "last"]:
        if tag in models:
            m = models[tag]
            ci = wilson_score_interval(m['wins'], n)
            display_name = f"Shop V2 ({tag}) + Tactical"
            print(row_fmt.format(
                display_name,
                f"{m['mean_ante']:.3f} ± {m['se_ante']:.3f}",
                f"{m['a5']}", f"{m['a6']}", f"{m['a7']}", f"{m['a8']}",
                f"{m['wins']}/{n}",
                f"{m['wins']/n*100:.1f}% [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]"
            ))

    # SearchPlayer bonus if present
    for k, m in models.items():
        if "search" in k:
            ci = wilson_score_interval(m['wins'], n)
            print(row_fmt.format(
                f"Top Policy + SearchPlayer",
                f"{m['mean_ante']:.3f} ± {m['se_ante']:.3f}",
                f"{m['a5']}", f"{m['a6']}", f"{m['a7']}", f"{m['a8']}",
                f"{m['wins']}/{n}",
                f"{m['wins']/n*100:.1f}% [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]"
            ))

    # Paired Statistics
    print("\n" + "=" * 80)
    print("PAIRED STATISTICAL COMPARISONS ON 300 TEST_SEEDS")
    print("=" * 80)

    def paired_compare(tag1: str, name1: str, tag2: str, name2: str) -> None:
        if tag1 not in models or tag2 not in models:
            return
        m1, m2 = models[tag1], models[tag2]
        antes1 = np.array(m1.get("antes", []))
        antes2 = np.array(m2.get("antes", []))
        if len(antes1) != len(antes2) or len(antes1) == 0:
            return
        diff = antes1 - antes2
        mean_diff = float(np.mean(diff))
        se_diff = float(np.std(diff) / math.sqrt(len(diff)))
        z = mean_diff / se_diff if se_diff > 0 else 0.0
        p = 2.0 * (1.0 - std_norm_cdf(abs(z)))

        w1, w2 = m1['wins'], m2['wins']
        print(f"--- {name1} vs {name2} ---")
        print(f"  Paired Mean Delta Ante: {mean_diff:+.3f} ± {se_diff:.3f}")
        print(f"  Paired z-statistic: z = {z:.3f}, p-value = {p:.2e}")
        print(f"  Wins Delta: {w1 - w2:+d} ({w2}/{n} -> {w1}/{n})")

    paired_compare("last", "shop_v2_20m (last)", "shop_v2_10m_last", "shop_v2_10m (last)")
    paired_compare("best", "shop_v2_20m (best)", "shop_v2_10m_last", "shop_v2_10m (last)")
    paired_compare("last", "shop_v2_20m (last)", "best", "shop_v2_20m (best)")

    # Autopsy on last policy (and best policy)
    target_tag = "last" if "last" in models else "best"
    target_model = models.get(target_tag, {})
    runs = target_model.get("runs", [])

    if not runs:
        print("\nNo detailed run records found in report. Skipping per-run breakdown.")
        return {}

    wins_list = [r for r in runs if r.get("won")]
    a8_losses = [r for r in runs if r.get("ante") == 8 and not r.get("won")]
    a7_losses = [r for r in runs if r.get("ante") == 7 and not r.get("won")]

    print("\n" + "=" * 80)
    print(f"DETAILED AUTOPSY: {target_tag.upper()} POLICY ({len(wins_list)} Wins, {len(a8_losses)} Ante-8 Losses)")
    print("=" * 80)

    print(f"\n>>> 1. ALL {len(wins_list)} WINNING RUNS:")
    for w in wins_list:
        j_str = ", ".join(w.get("jokers", []))
        print(f"  WIN  [{w['seed']}] Ante {w['ante']} | ${w['dollars']:.0f} | Hand: {w.get('top_hand', 'N/A')} | Jokers: [{j_str}]")

    print(f"\n>>> 2. ALL {len(a8_losses)} ANTE-8 LOSSES (Boss Blind Breakdown):")
    boss_counts: dict[str, int] = {}
    for loss in a8_losses:
        b_key = loss.get("blind_key", "unknown")
        boss_counts[b_key] = boss_counts.get(b_key, 0) + 1
        target = max(1.0, loss.get("target", 1.0))
        chips = loss.get("chips", 0.0)
        pct = (chips / target) * 100.0
        j_str = ", ".join(loss.get("jokers", []))
        print(f"  LOSS [{loss['seed']}] Boss: {b_key:<18} | Scored: {chips:,.0f} / {target:,.0f} ({pct:.1f}%) | ${loss['dollars']:.0f} | Hand: {loss.get('top_hand', 'N/A')} | Jokers: [{j_str}]")

    print("\n  Ante-8 Loss Boss Distribution:")
    for b_key, count in sorted(boss_counts.items(), key=lambda x: -x[1]):
        print(f"    - {b_key}: {count} loss(es)")

    print(f"\n>>> 3. SAMPLE OF ANTE-7 LOSSES ({len(a7_losses)} total, showing first 10):")
    for loss in a7_losses[:10]:
        b_key = loss.get("blind_key", "unknown")
        target = max(1.0, loss.get("target", 1.0))
        chips = loss.get("chips", 0.0)
        pct = (chips / target) * 100.0
        j_str = ", ".join(loss.get("jokers", []))
        print(f"  LOSS [{loss['seed']}] Blind: {b_key:<18} | Scored: {chips:,.0f} / {target:,.0f} ({pct:.1f}%) | ${loss['dollars']:.0f} | Hand: {loss.get('top_hand', 'N/A')} | Jokers: [{j_str}]")

    autopsy_summary = {
        "n_seeds": n,
        "policy": target_tag,
        "n_wins": len(wins_list),
        "n_a8_losses": len(a8_losses),
        "n_a7_losses": len(a7_losses),
        "a8_loss_boss_distribution": boss_counts,
        "winning_runs": wins_list,
        "ante8_losses": a8_losses,
        "ante7_losses_sample": a7_losses[:10],
    }

    out_file = rep_p.parent / "autopsy_summary.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(autopsy_summary, f, indent=2)
    print(f"\nSaved autopsy summary to {out_file}\n")
    return autopsy_summary


if __name__ == "__main__":
    rep_arg = sys.argv[1] if len(sys.argv) > 1 else "rl_simple/runs/shop_v2_20m/test_report_300.json"
    run_autopsy(rep_arg)
