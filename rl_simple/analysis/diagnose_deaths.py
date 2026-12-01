"""Where do runs actually die? One line per game, plus a summary.

Plays the same TEST seeds with three card arms (the trained policy, the greedy
player, the search teacher) against the same scripted shopper, and records the
death state: ante, blind, chips vs target, hands/discards left, money, jokers.
The point is to separate "the card choice at this hand was wrong" from "the
build cannot reach the ante-8 target no matter which cards are played".

    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe rl_simple/runs/diagnose_deaths.py \
        --run rl_simple/runs/hand1m_search_s0 --n 30 --teacher 15
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "rl_upgrade"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rl_upgrade.player import GreedyScorePlayer, SearchPlayer  # noqa: E402
from rl_upgrade.runner import ScriptedAgent  # noqa: E402
from rl_upgrade.shopper import HeuristicShopper  # noqa: E402
from rl_upgrade.sim import Run  # noqa: E402


def death_row(seed: str, run: Run) -> dict:
    game = run.game
    try:
        target = float(getattr(game.blind, "chips", 0) or 0.0)
    except Exception:
        target = 0.0
    try:
        chips = float(getattr(game, "chips", 0) or 0.0)
    except Exception:
        chips = 0.0
    levels = getattr(game, "hand_levels", {}) or {}
    top = sorted(
        ((float(getattr(v, "level", 0) or 0), str(k)) for k, v in levels.items()),
        reverse=True,
    )[:3]
    return {
        "seed": seed,
        "ante": int(run.ante),
        "won": bool(run.won),
        "blind": run.death_blind or "",
        "boss": bool(getattr(game.blind, "boss", False)),
        "target": round(target, 1),
        "chips": round(chips, 1),
        "frac": round(chips / target, 3) if target > 0 else 0.0,
        "hands_left": int(getattr(game, "hands_left", 0) or 0),
        "disc_left": int(getattr(game, "discards_left", 0) or 0),
        "dollars": int(run.dollars),
        "n_jokers": len(getattr(game, "jokers", ()) or ()),
        "jokers": [str(j.key) for j in (getattr(game, "jokers", ()) or ())],
        "levels": [f"{n}:{lv:g}" for lv, n in top],
        "round": int(getattr(run, "round", 0) or 0),
    }


def play_scripted(seed: str, player, shopper) -> Run:
    run = Run.new(seed)
    agent = ScriptedAgent(player, shopper)
    while not run.done and run.steps < 8000:
        agent.act(run)
    return run


def play_policy(seed: str, model) -> Run:
    from rl_simple.hand_gym import BalatroHandEnv

    env = BalatroHandEnv(seeds=[seed], shopper=HeuristicShopper())
    env.reset()
    done = False
    while not done:
        obs, mask = env._obs(), env.action_masks()
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        _o, _r, term, trunc, _info = env.step(int(action))
        done = term or trunc
    return env.run


def summarize(name: str, rows: list[dict], log) -> None:
    ante = Counter(r["ante"] for r in rows)
    bosses = sum(1 for r in rows if r["boss"])
    best = [max(r["levels"] and [int(x.split(":")[1]) for x in r["levels"]] or [0]) for r in rows]
    print(f"\n== {name}: n={len(rows)} wins={sum(r['won'] for r in rows)}")
    print("   death ante:", dict(sorted(ante.items())))
    print(f"   died on boss blind: {bosses}/{len(rows)} = {bosses/len(rows):.0%}")
    print(f"   chips/target at death: median {st.median(r['frac'] for r in rows):.2f} "
          f"mean {st.mean(r['frac'] for r in rows):.2f}  "
          f"<0.5: {sum(1 for r in rows if r['frac'] < 0.5)}  "
          f">=0.9: {sum(1 for r in rows if r['frac'] >= 0.9)}")
    print(f"   hands left at death: median {st.median(r['hands_left'] for r in rows)}  "
          f"discards left: median {st.median(r['disc_left'] for r in rows)}")
    print(f"   jokers at death: median {st.median(r['n_jokers'] for r in rows)} "
          f"mean {st.mean(r['n_jokers'] for r in rows):.2f}  "
          f"full(5): {sum(1 for r in rows if r['n_jokers'] >= 5)}")
    print(f"   dollars at death: median {st.median(r['dollars'] for r in rows)}")
    print(f"   top hand level: median {st.median(best)}  max {max(best)}")
    common = Counter(j for r in rows for j in r["jokers"]).most_common(12)
    print("   jokers seen at death:", ", ".join(f"{k}x{v}" for k, v in common))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="rl_simple/runs/hand1m_search_s0")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--teacher", type=int, default=15)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from sb3_contrib import MaskablePPO

    model = MaskablePPO.load(str(ROOT / args.run / "best.zip"), device="cpu")
    seeds = [f"TEST_{i:04d}" for i in range(args.offset, args.offset + args.n)]
    out = Path(args.out) if args.out else ROOT / args.run / "diagnose_deaths.json"
    rows: dict[str, list[dict]] = {}

    print(f"policy: {len(seeds)} seeds", flush=True)
    rows["policy"] = []
    for i, s in enumerate(seeds):
        r = death_row(s, play_policy(s, model))
        rows["policy"].append(r)
        print("P " + json.dumps(r), flush=True)

    print(f"greedy: {len(seeds)} seeds", flush=True)
    rows["greedy"] = []
    for s in seeds:
        r = death_row(s, play_scripted(s, GreedyScorePlayer(), HeuristicShopper()))
        rows["greedy"].append(r)
        print("G " + json.dumps(r), flush=True)

    if args.teacher > 0:
        tseeds = seeds[: args.teacher]
        print(f"search teacher: {len(tseeds)} seeds", flush=True)
        rows["search"] = []
        for s in tseeds:
            sp = SearchPlayer(value=None, fallback_when_no_value=False,
                              samples=8, budget=32, seed=0)
            r = death_row(s, play_scripted(s, sp, HeuristicShopper()))
            rows["search"].append(r)
            print("S " + json.dumps(r), flush=True)

    for name, rs in rows.items():
        summarize(name, rs, None)
    out.write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
