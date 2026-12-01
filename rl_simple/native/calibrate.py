"""Calibrate jackdaw's native env against the numbers our own harness produces.

Two things have to be true before a 20M-step run on the native env means
anything:

1. the native env, given the same deck, plays to the same *level* as our Run
   harness (scripted: 3.853 red / 4.060 blue on 300 seeds), and
2. our card policy still plays its part when fed states from that env.

So this runs the env-native ``GreedyAgent`` (the scripted player written for the
engine's factored action space) on fixed seeds, red and blue, and optionally
overrides its *hand* decisions with our card policy while leaving shop/blind/
housekeeping to the greedy agent -- the same division of labour as the 4.07 run.

    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe -m rl_simple.native.calibrate \
        --policy greedy --seeds 200
    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe -m rl_simple.native.calibrate \
        --policy card --seeds 200 --card rl_simple/runs/hand_s0_search_obs2/best.zip
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "rl_upgrade", ROOT / "simple_engine_dir"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DECKS = {"red": "b_red", "blue": "b_blue"}


def make_env(back: str, prefix: str):
    from jackdaw.env import BalatroEnvironment, DirectAdapter

    return BalatroEnvironment(
        adapter_factory=DirectAdapter,
        back_keys=[back],
        stakes=[1],
        seed_prefix=prefix,
        max_steps=10_000,
    )


class CardPolicyHands:
    """Delegates every phase to GreedyAgent except hand choices."""

    def __init__(self, greedy, card_model, back: str) -> None:
        self.greedy = greedy
        self.model = card_model
        self.back = back
        self.overrides = 0
        self.delegated = 0

    def act(self, obs, action_mask, info):
        from jackdaw.env import ActionType

        env_game = info.get("game")
        if env_game is not None:
            from rl_upgrade.runner import phase_of
            from rl_upgrade.sim import Run

            run = Run(env_game, seed=str(getattr(env_game, "seed", "")),
                      back=self.back, stake=1, track_deck=False)
            if phase_of(run.game) == "selecting_hand":
                # Let the greedy do free housekeeping first (planets, ordering).
                head = self.greedy.act(obs, action_mask, info)
                if head.action_type in (ActionType.UseConsumable, ActionType.SwapJokersLeft,
                                        ActionType.SwapJokersRight):
                    self.delegated += 1
                    return head
                act = self.hand_choice(run)
                if act is not None:
                    self.overrides += 1
                    return act
        self.delegated += 1
        return self.greedy.act(obs, action_mask, info)

    def hand_choice(self, run):
        from jackdaw.env import FactoredAction, ActionType

        from rl_simple.hand_candidates import action_mask as hand_mask, encode, hand_actions

        acts = hand_actions(run)
        if not acts:
            return None
        vec = encode(run, acts)
        mask = hand_mask(acts)
        action, _ = self.model.predict(vec, action_masks=mask, deterministic=True)
        chosen = acts[int(action)]
        kind = chosen.kind
        cards = tuple(sorted(int(i) for i in chosen.action.card_indices))
        at = ActionType.PlayHand if kind == "play" else ActionType.Discard
        return FactoredAction(action_type=at, card_target=cards)


def run_seeds(deck: str, seeds: int, policy: str, card_path: str, prefix: str) -> dict:
    from jackdaw.env import ActionType  # noqa: F401
    from simple_engine import GreedyAgent

    model = None
    if policy == "card":
        from sb3_contrib import MaskablePPO

        from rl_simple.train_hand_sb3 import HandObsExtractor  # noqa: F401

        model = MaskablePPO.load(str(ROOT / card_path), device="cpu")

    env = make_env(DECKS[deck], prefix)
    antes, wins = [], 0
    t0 = time.perf_counter()
    overrides = delegated = 0
    for i in range(seeds):
        spy = (CardPolicyHands(GreedyAgent(verbose=False), model, DECKS[deck])
               if model is not None else GreedyAgent(verbose=False))
        obs, mask, info = env.reset()
        done = False
        steps = 0
        while not done and steps < 20_000:
            action = spy.act(obs, mask, info)
            obs, term, trunc, mask, info = env.step(action)
            done = bool(term or trunc)
            steps += 1
        antes.append(int(env.episode_ante))
        wins += int(bool(env.episode_won))
        if isinstance(spy, CardPolicyHands):
            overrides += spy.overrides
            delegated += spy.delegated
        if (i + 1) % 25 == 0:
            print(f"  {deck}/{policy}: {i + 1}/{seeds} mean={st.mean(antes):.3f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    dt = time.perf_counter() - t0
    res = {
        "deck": deck, "policy": policy, "seeds": seeds,
        "mean_ante": round(st.mean(antes), 4),
        "median_ante": st.median(antes),
        "a5": round(sum(a >= 5 for a in antes) / seeds, 4),
        "a6": round(sum(a >= 6 for a in antes) / seeds, 4),
        "a7": round(sum(a >= 7 for a in antes) / seeds, 4),
        "wins": wins,
        "hand_overrides": overrides,
        "delegated": delegated,
        "seconds": round(dt, 1),
        "antes": antes,
    }
    print(f"{deck:5s} {policy:7s} mean={res['mean_ante']:.3f} a5={res['a5']:.0%} "
          f"a6={res['a6']:.0%} wins={wins}  [{dt:.0f}s]", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="greedy", choices=("greedy", "card"))
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--decks", default="red,blue")
    ap.add_argument("--card", default="rl_simple/runs/hand_s0_search_obs2/best.zip")
    ap.add_argument("--prefix", default="CAL")
    ap.add_argument("--out", default="rl_simple/runs/native_calibration.json")
    args = ap.parse_args()

    out = {"policy": args.policy, "seeds": args.seeds, "arms": {}}
    for deck in args.decks.split(","):
        out["arms"][deck] = run_seeds(deck, args.seeds, args.policy, args.card,
                                      f"{args.prefix}_{deck.upper()}")
    if "red" in out["arms"] and "blue" in out["arms"]:
        r, b = out["arms"]["red"]["antes"], out["arms"]["blue"]["antes"]
        d = [y - x for x, y in zip(r, b)]
        out["blue_minus_red"] = round(st.mean(d), 4)
        print(f"blue - red (same seeds): {st.mean(d):+.3f} +- "
              f"{st.stdev(d) / len(d) ** 0.5:.3f}")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
