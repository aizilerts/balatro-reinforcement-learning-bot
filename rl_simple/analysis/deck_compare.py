"""Red Deck (4 hands / 4 discards) vs Blue Deck (5 hands / 3 discards).

Same seeds, same policy, only the deck back changes, so the paired difference is
the deck's contribution.  Blue trades a discard for a hand; whether that helps is
an empirical question for *our* agents, which die mostly at ante 4 on chip
deficits -- an extra scoring opportunity may be worth more than an extra redraw.

    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe -m rl_simple.runs.deck_compare \
        --player scripted --n 300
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
from rl_upgrade.sim import Run  # noqa: E402

DECKS = {"red": "b_red", "blue": "b_blue"}


def play_scripted(seed: str, back: str) -> int:
    agent = ScriptedAgent(GreedyScorePlayer(), HeuristicShopper())
    return int(play_run(agent, seed, run=Run.new(seed, back=back)).ante_reached)


def play_card(model, seed: str, back: str) -> int:
    from rl_simple.hand_gym import BalatroHandEnv

    env = BalatroHandEnv(seeds=[seed], shopper=HeuristicShopper(), back=back)
    obs, _ = env.reset()
    done = False
    while not done:
        mask = env.action_masks()
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        obs, _r, term, trunc, _fi = env.step(int(action))
        done = term or trunc
    return int(env.run.ante)


def play_joint(model, seed: str, back: str) -> int:
    from rl_simple.joint_gym import BalatroJointEnv

    env = BalatroJointEnv(seeds=[seed], back=back)
    obs, _ = env.reset()
    done = False
    while not done:
        mask = env.action_masks()
        if not mask.any():
            break
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        obs, _r, term, trunc, _fi = env.step(int(action))
        done = term or trunc
    return int(env.run.ante)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default="scripted", choices=("scripted", "card", "joint"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--decks", default="red,blue")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="rl_simple/runs/deck_compare.json")
    args = ap.parse_args()

    model = None
    if args.player == "card":
        from sb3_contrib import MaskablePPO

        from rl_simple.train_hand_sb3 import HandObsExtractor  # noqa: F401

        model = MaskablePPO.load(
            str(ROOT / (args.ckpt or "rl_simple/runs/hand_s0_search_obs2/best.zip")),
            device="cpu")
        player = play_card
    elif args.player == "joint":
        from sb3_contrib import MaskablePPO

        from rl_simple.train_joint_sb3 import JointObsExtractor  # noqa: F401

        model = MaskablePPO.load(
            str(ROOT / (args.ckpt or "rl_simple/runs/joint_s0/best.zip")), device="cpu")
        player = play_joint
    else:
        player = play_scripted

    seeds = list(TEST_SEEDS[: args.n])
    rows: dict[str, list[int]] = {}
    for name in args.decks.split(","):
        back = DECKS[name]
        antes = []
        for i, seed in enumerate(seeds):
            antes.append(player(model, seed, back) if model is not None
                          else player(seed, back))
            if (i + 1) % 50 == 0:
                print(f"  {name}: {i + 1}/{len(seeds)} mean={st.mean(antes):.3f}", flush=True)
        rows[name] = antes
        print(f"{name:5s} mean={st.mean(antes):.3f} a5={sum(a >= 5 for a in antes) / len(antes):.0%} "
              f"a6={sum(a >= 6 for a in antes) / len(antes):.0%} "
              f"wins={sum(a >= 8 for a in antes)}", flush=True)

    out = {"player": args.player, "n": args.n, "rows": rows}
    if "red" in rows and "blue" in rows:
        d = [b - r for b, r in zip(rows["blue"], rows["red"])]
        se = st.stdev(d) / len(d) ** 0.5
        out["blue_minus_red"] = {
            "delta_mean": st.mean(d), "delta_se": se,
            "better": sum(1 for x in d if x > 0), "worse": sum(1 for x in d if x < 0),
            "same": sum(1 for x in d if x == 0),
        }
        print(f"\nblue - red (same seeds): {st.mean(d):+.3f} +- {se:.3f} "
              f"({sum(1 for x in d if x > 0)}W/{sum(1 for x in d if x < 0)}L/"
              f"{sum(1 for x in d if x == 0)}T)", flush=True)

    Path(args.out).write_text(json.dumps(out))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
