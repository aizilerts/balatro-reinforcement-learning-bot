import json

with open("rl_simple/runs/shop_v2_20m/test_report_300.json", "r", encoding="utf-8") as f:
    d = json.load(f)

for tag in ["best", "last"]:
    m = d["models"][tag]
    wins = [r for r in m["runs"] if r["won"]]
    losses = [r for r in m["runs"] if r["ante"] == 8 and not r["won"]]
    print(f"\n=== MODEL: {tag.upper()} (Wins: {len(wins)}, A8 Losses: {len(losses)}, Total A8: {len(wins)+len(losses)}) ===")
    boss_counts = {}
    for r in losses:
        bk = r.get("blind_key", "unknown")
        boss_counts[bk] = boss_counts.get(bk, 0) + 1
        pct = (r["chips"] / max(1.0, r["target"])) * 100.0
        print(f"  LOSS [{r['seed']}] Boss: {bk:<18} | Scored: {r['chips']:>10,.0f} / {r['target']:>10,.0f} ({pct:5.1f}%) | ${r['dollars']:>3.0f} | {r.get('top_hand', 'N/A'):<22} | Jokers: {r.get('jokers')}")
    print("  Loss Boss Breakdown:", boss_counts)
