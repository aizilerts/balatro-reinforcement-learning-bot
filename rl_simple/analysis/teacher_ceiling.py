"""Ceiling of card play on the 300 TEST seeds: the search teacher as the player.

The learned policy is scored on TEST[0:300].  The teacher that labelled its BC
set has only ever been measured on TEST[0:100], so "how much card-play skill is
left to learn" was never a like-for-like number.  This plays the same 300 seeds
with the teacher as the card player and the same scripted shopper, which is the
strongest card play this repo has; anything the policy does not reach is the
headroom that more card training could in principle buy.

    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe rl_simple/runs/teacher_ceiling.py \
        --n 300 --samples 8 --budget 32
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "rl_upgrade"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rl_upgrade.evaluate import TEST_SEEDS  # noqa: E402
from rl_upgrade.player import SearchPlayer  # noqa: E402
from rl_upgrade.runner import ScriptedAgent  # noqa: E402
from rl_upgrade.shopper import HeuristicShopper  # noqa: E402
from rl_upgrade.sim import Run  # noqa: E402


def play(seed: str, samples: int, budget: int) -> dict:
    run = Run.new(seed)
    player = SearchPlayer(value=None, fallback_when_no_value=False,
                          samples=samples, budget=budget, seed=0)
    agent = ScriptedAgent(player, HeuristicShopper())
    while not run.done and run.steps < 8000:
        agent.act(run)
    return {
        "seed": seed,
        "ante": int(run.ante),
        "won": bool(run.won),
        "blind": run.death_blind or "",
        "jokers": [str(j.key) for j in (getattr(run.game, "jokers", ()) or ())],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--budget", type=int, default=32)
    ap.add_argument("--out", default="rl_simple/runs/teacher_test300.json")
    args = ap.parse_args()

    seeds = list(TEST_SEEDS[: args.n])
    rows = []
    for i, seed in enumerate(seeds):
        row = play(seed, args.samples, args.budget)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if (i + 1) % 25 == 0:
            print(f"# {i + 1}/{len(seeds)} mean={st.mean(r['ante'] for r in rows):.4f}",
                  flush=True)

    antes = [r["ante"] for r in rows]
    summary = {
        "arm": "search-novalue",
        "samples": args.samples,
        "budget": args.budget,
        "shopper": "HeuristicShopper",
        "games": len(antes),
        "mean_ante": st.mean(antes),
        "median_ante": st.median(antes),
        "a5": sum(1 for a in antes if a >= 5) / len(antes),
        "a6": sum(1 for a in antes if a >= 6) / len(antes),
        "a7": sum(1 for a in antes if a >= 7) / len(antes),
        "wins": sum(1 for r in rows if r["won"]),
        "antes": antes,
    }
    print("\nSUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "antes"}))
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
