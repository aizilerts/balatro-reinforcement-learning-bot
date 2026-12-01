"""How much does the *scripted* shopper move the score, holding card play fixed?

The learned card policy varies by about +0.22 ante over greedy, and the strongest
card player available adds only +0.07 on top of it.  If the shop knobs below
move the mean by more than that, then the decisions nobody is learning are where
the score lives, and no amount of card-play training can substitute for them.

Greedy cards, fixed TEST seeds, one knob changed at a time:

    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe rl_simple/runs/shop_probe.py --n 150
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
from rl_upgrade.player import GreedyScorePlayer  # noqa: E402
from rl_upgrade.runner import ScriptedAgent, play_run  # noqa: E402
from rl_upgrade.shopper import HeuristicShopper  # noqa: E402

VARIANTS: dict[str, dict] = {
    "default": {},
    "reserve5": dict(reserve=5),            # keep the $5 interest bracket
    "reroll8": dict(reroll_at=8),           # reroll shop more often
    "cheap_jokers": dict(joker_gain_threshold=3.0),  # buy weaker jokers too
    "no_planets": dict(buy_planets=False),
    "no_skip": dict(skip_tags=False),       # never skip a blind for a tag
    "no_packs": dict(open_packs=False),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", default="rl_simple/runs/shop_probe.json")
    args = ap.parse_args()
    seeds = list(TEST_SEEDS[: args.n])

    rows: dict[str, list[int]] = {}
    for name, knobs in VARIANTS.items():
        antes = []
        for seed in seeds:
            run = play_run(ScriptedAgent(GreedyScorePlayer(),
                                         HeuristicShopper(**knobs)), seed)
            antes.append(int(run.ante_reached))
        rows[name] = antes
        print(f"{name:14s} n={len(antes)} mean={st.mean(antes):.4f} "
              f"a5={sum(1 for a in antes if a>=5)/len(antes):.1%} "
              f"a6={sum(1 for a in antes if a>=6)/len(antes):.1%}", flush=True)

    base = rows["default"]
    print("\npaired vs default (same seeds):")
    out = {}
    for name, antes in rows.items():
        d = [x - y for x, y in zip(antes, base)]
        out[name] = {
            "games": len(antes),
            "mean_ante": st.mean(antes),
            "delta_mean": st.mean(d),
            "delta_se": st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else float("nan"),
            "better": sum(1 for x in d if x > 0),
            "worse": sum(1 for x in d if x < 0),
        }
        print(f"  {name:14s} {st.mean(d):+.4f} +- {out[name]['delta_se']:.4f} "
              f"({out[name]['better']}W/{out[name]['worse']}L)")
    Path(args.out).write_text(json.dumps({"seeds": len(seeds), "rows": out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
