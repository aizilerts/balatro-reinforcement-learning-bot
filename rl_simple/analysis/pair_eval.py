"""Score the learned card policy paired with a *learned* shopper.

The card trainer holds the shopper fixed (``HeuristicShopper``), and the shop
trainer holds card play fixed (the greedy) because the shop env replays every
round between shop decisions: a learned card player costs ~10 s per round versus
0.2 s for a whole greedy run, which would turn a 5 h shop run into weeks.  So the
two halves are trained separately and have to be *joined* here.

Both arms below run the same card policy on the same seeds and differ only in
who shops, so the paired difference is the shopper's contribution on top of the
best card player we have.

    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe rl_simple/runs/pair_eval.py \
        --card rl_simple/runs/hand_s0_search_obs2/best.zip \
        --shop rl_simple/runs/shop_long600k/best.zip --n 40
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
from rl_upgrade.shopper import HeuristicShopper  # noqa: E402

from rl_simple.hand_gym import BalatroHandEnv  # noqa: E402


def play(card_model, shopper, seed: str) -> dict:
    env = BalatroHandEnv(seeds=[seed], shopper=shopper)
    obs, _info = env.reset()
    done = False
    while not done:
        mask = env.action_masks()
        action, _ = card_model.predict(obs, action_masks=mask, deterministic=True)
        obs, _r, term, trunc, info = env.step(int(action))
        done = term or trunc
    run = env.run
    return {
        "seed": seed,
        "ante": int(run.ante),
        "won": bool(run.won),
        "blind": run.death_blind or "",
        "jokers": [str(j.key) for j in (getattr(run.game, "jokers", ()) or ())],
    }


def summary(rows: list[dict]) -> dict:
    antes = [r["ante"] for r in rows]
    return {
        "games": len(antes),
        "mean_ante": st.mean(antes),
        "median_ante": st.median(antes),
        "a5": sum(1 for a in antes if a >= 5) / len(antes),
        "a6": sum(1 for a in antes if a >= 6) / len(antes),
        "a7": sum(1 for a in antes if a >= 7) / len(antes),
        "wins": sum(1 for r in rows if r["won"]),
        "antes": antes,
        "joker_top": {},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="rl_simple/runs/hand_s0_search_obs2/best.zip")
    ap.add_argument("--shop", default="rl_simple/runs/shop_long600k/best.zip")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default="rl_simple/runs/pair_eval.json")
    args = ap.parse_args()

    from sb3_contrib import MaskablePPO

    from rl_simple.train_shop_sb3 import Sb3ShopPolicy, load_shop_model

    card = MaskablePPO.load(str(ROOT / args.card), device="cpu")
    shop_model = load_shop_model(ROOT / args.shop)
    seeds = list(TEST_SEEDS[args.offset: args.offset + args.n])

    arms = {
        "scripted_shopper": lambda: HeuristicShopper(),
        "learned_shopper": lambda: Sb3ShopPolicy(shop_model),
    }
    rows: dict[str, list[dict]] = {}
    for name, factory in arms.items():
        rows[name] = []
        for i, seed in enumerate(seeds):
            row = play(card, factory(), seed)
            rows[name].append(row)
            if (i + 1) % 10 == 0:
                cur = st.mean(r["ante"] for r in rows[name])
                print(f"  {name}: {i + 1}/{len(seeds)} mean={cur:.3f}", flush=True)

    out = {}
    for name, rs in rows.items():
        out[name] = summary(rs)
        del out[name]["joker_top"]
        print(f"{name:18s} mean={out[name]['mean_ante']:.4f} a5={out[name]['a5']:.1%} "
              f"a6={out[name]['a6']:.1%} wins={out[name]['wins']}", flush=True)

    a = rows["learned_shopper"]
    b = rows["scripted_shopper"]
    d = [x["ante"] - y["ante"] for x, y in zip(a, b)]
    paired = {
        "games": len(d),
        "delta_mean": st.mean(d),
        "delta_se": (st.stdev(d) / len(d) ** 0.5) if len(d) > 1 else float("nan"),
        "better": sum(1 for x in d if x > 0),
        "worse": sum(1 for x in d if x < 0),
        "same": sum(1 for x in d if x == 0),
    }
    out["paired_learned_vs_scripted"] = paired
    out["rows"] = rows
    print("\nlearned - scripted (same seeds): "
          f"{paired['delta_mean']:+.3f} +- {paired['delta_se']:.3f} "
          f"({paired['better']}W/{paired['worse']}L/{paired['same']}T)", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
