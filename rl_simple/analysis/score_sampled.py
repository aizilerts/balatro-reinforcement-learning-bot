"""Is PPO's regression a deterministic-mode artifact?

``score300.json`` scored every checkpoint with ``deterministic=True`` (the
argmax), and all three 1M policies came in below their own BC start.  PPO
optimises the *sampled* policy, though: its greedy mode can get worse while the
stochastic policy's expected return improves, and a deterministic eval would
only ever see the first effect.

This replays s0's ``last.zip`` and the BC policy it started from on the same 300
TEST seeds, once with the argmax and three times with sampled actions, so the
sampled-vs-sampled comparison holds the action rule constant.  Teacher per pass
is included because sampling adds variance the deterministic table does not have.

Writes ``rl_simple/runs/score_sampled.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rl_upgrade")]

from rl_upgrade.evaluate import TEST_SEEDS  # noqa: E402
from rl_upgrade.player import GreedyScorePlayer  # noqa: E402
from rl_upgrade.runner import ScriptedAgent, play_run  # noqa: E402
from rl_upgrade.shopper import HeuristicShopper  # noqa: E402
from rl_simple.train_shop_sb3 import Sb3ShopPolicy, load_shop_model  # noqa: E402

GAMES = 300
PASSES = 3
STAGE = "main1m_s0"


def play(factory, seeds: list[str], label: str) -> list[dict]:
    rows = []
    for i, seed in enumerate(seeds, 1):
        res = play_run(factory(), seed, name=label)
        rows.append({
            "seed": seed,
            "ante": int(res.ante_reached),
            "won": bool(res.won),
            "death_ante": res.death_ante,
            "death_blind": res.death_blind,
        })
        if i % 100 == 0:
            print(f"  {label}: {i}/{len(seeds)}", flush=True)
    return rows


def summarise(rows: list[dict]) -> dict:
    antes = np.array([r["ante"] for r in rows])
    return {
        "mean_ante": float(antes.mean()),
        "sd": float(antes.std(ddof=1)),
        "a5": float((antes >= 5).mean()),
        "a6": float((antes >= 6).mean()),
        "wins": int(sum(r["won"] for r in rows)),
    }


def paired(a: list[dict], b: list[dict]) -> dict:
    d = np.array([x["ante"] for x in a]) - np.array([y["ante"] for y in b])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), size=(20000, len(d)))
    means = d[idx].mean(axis=1)
    return {
        "delta": float(d.mean()),
        "ci": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "better": int((d > 0).sum()),
        "worse": int((d < 0).sum()),
        "equal": int((d == 0).sum()),
    }


def main() -> int:
    seeds = list(TEST_SEEDS[:GAMES])
    t0 = time.perf_counter()
    print(f"{len(seeds)} TEST seeds, {PASSES} sampled passes", flush=True)

    teacher = play(lambda: ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()),
                   seeds, "teacher")
    print("teacher", summarise(teacher), flush=True)

    last_model = load_shop_model(str(Path("rl_simple/runs") / STAGE / "last.zip"))
    bc_model = load_shop_model(str(Path("rl_simple/runs") / STAGE / "bc.zip"))

    arms = {"teacher": teacher}

    def agent(model, deterministic: bool):
        return lambda: ScriptedAgent(
            GreedyScorePlayer(), Sb3ShopPolicy(model, deterministic=deterministic)
        )

    arms["last/det"] = play(agent(last_model, True), seeds, "last-det")
    arms["bc/det"] = play(agent(bc_model, True), seeds, "bc-det")
    for label, model in (("last", last_model), ("bc", bc_model)):
        for p in range(PASSES):
            key = f"{label}/sample{p + 1}"
            arms[key] = play(agent(model, False), seeds, key)
            print(f"{key:12s} {summarise(arms[key])['mean_ante']:.3f}", flush=True)

    print("\nper-arm:", flush=True)
    for key, rows in arms.items():
        s = summarise(rows)
        print(f"  {key:14s} mean {s['mean_ante']:.3f} (sd {s['sd']:.2f}) "
              f"a5 {s['a5']:.0%} a6 {s['a6']:.0%} wins {s['wins']}", flush=True)

    comps = {}
    for key, rows in arms.items():
        if key != "teacher":
            comps[f"{key}_vs_teacher"] = paired(rows, teacher)
    for key in list(arms):
        if key.startswith("last/sample"):
            comps[f"{key}_vs_last/det"] = paired(arms[key], arms["last/det"])
        if key.startswith("bc/sample"):
            comps[f"{key}_vs_bc/det"] = paired(arms[key], arms["bc/det"])

    print("\npaired:", flush=True)
    for key, c in comps.items():
        print(f"  {key:28s} {c['delta']:+.3f} "
              f"({c['ci'][0]:+.3f}..{c['ci'][1]:+.3f})  "
              f"{c['better']}/{c['worse']}/{c['equal']}", flush=True)

    out = {
        "stage": STAGE,
        "games": len(seeds),
        "seed_set": "TEST_SEEDS[:300]",
        "passes": PASSES,
        "arms": {k: summarise(v) for k, v in arms.items()},
        "comparisons": comps,
        "rows": arms,
    }
    Path("rl_simple/runs/score_sampled.json").write_text(json.dumps(out, indent=2))
    print(f"\ndone in {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
