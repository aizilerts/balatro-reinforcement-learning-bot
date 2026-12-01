"""Which half carries a joint checkpoint?  Swap one side at a time.

The joint run scored 3.667 against 3.853 for scripted-both, but that number
alone cannot say whether the card half or the shop half lost the ground.  This
drives the same environments with one side replaced by the scripted baseline,
so each arm differs in exactly one decision source:

    policy / policy      what the joint agent actually plays
    policy / scripted    joint hands, heuristic shop   -> shop half's cost
    greedy / policy      greedy hands, joint shop      -> card half's cost

    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe -m rl_simple.runs.joint_probe \
        --ckpt rl_simple/runs/joint_s0/best.zip --n 150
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
from rl_upgrade.runner import ScriptedAgent  # noqa: E402
from rl_upgrade.shopper import HeuristicShopper  # noqa: E402

from rl_simple.joint_gym import BalatroJointEnv  # noqa: E402


def takeover(env: BalatroJointEnv, agent: ScriptedAgent) -> None:
    """Let a scripted agent make one decision the policy would have made."""
    run = env.run
    before = run.steps
    try:
        agent.act(run)
    except Exception:
        env._force(run)
    if run.steps == before:
        env._force(run)
    env.decisions += 1
    env._advance()
    env._prepare(run)
    env._refresh()


def play(model, seed: str, hand_mode: str, shop_mode: str,
         scripted: ScriptedAgent) -> int:
    env = BalatroJointEnv(seeds=[seed], seed=0)
    obs, _info = env.reset()
    done = False
    guard = 0
    while not done and guard < 900:
        guard += 1
        if hand_mode == "greedy" and env.is_hand_phase:
            takeover(env, scripted)
        elif shop_mode == "scripted" and not env.is_hand_phase:
            takeover(env, scripted)
        else:
            mask = env.action_masks()
            if not mask.any():
                break
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _r, term, trunc, _i = env.step(int(action))
            done = term or trunc
            continue
        done = bool(env.run.done)
        obs = env._obs()
    return int(env.run.ante)


def summarise(name: str, antes: list[int]) -> dict:
    row = {
        "arm": name,
        "games": len(antes),
        "mean_ante": round(st.mean(antes), 4),
        "median_ante": st.median(antes),
        "a5": round(sum(1 for a in antes if a >= 5) / len(antes), 4),
        "a6": round(sum(1 for a in antes if a >= 6) / len(antes), 4),
        "antes": antes,
    }
    print(f"{name:22s} mean={row['mean_ante']:.3f} a5={row['a5']:.1%} "
          f"a6={row['a6']:.1%}", flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="rl_simple/runs/joint_s0/best.zip")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--arms", default="policy,scripted,greedy")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from sb3_contrib import MaskablePPO

    from rl_simple.train_joint_sb3 import JointObsExtractor  # noqa: F401

    model = MaskablePPO.load(str(ROOT / args.ckpt), device="cpu")
    scripted = ScriptedAgent(GreedyScorePlayer(), HeuristicShopper())
    seeds = list(TEST_SEEDS[args.offset: args.offset + args.n])

    arms = {
        "policy": ("policy", "policy"),
        "scripted": ("policy", "scripted"),
        "greedy": ("greedy", "policy"),
    }
    out = {"ckpt": args.ckpt, "n": args.n, "arms": {}}
    for key in args.arms.split(","):
        hand_mode, shop_mode = arms[key]
        antes = []
        for i, seed in enumerate(seeds):
            antes.append(play(model, seed, hand_mode, shop_mode, scripted))
            if (i + 1) % 50 == 0:
                print(f"  {key}: {i + 1}/{len(seeds)} "
                      f"mean={st.mean(antes):.3f}", flush=True)
        out["arms"][key] = summarise(f"{args.tag}{key}", antes)

    path = args.out or f"rl_simple/runs/joint_probe_{args.tag or 'default'}.json"
    Path(path).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
