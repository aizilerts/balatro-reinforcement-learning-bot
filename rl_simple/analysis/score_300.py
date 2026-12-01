"""Score every 1M checkpoint, and its BC start, against the teacher on 300 seeds.

Three questions, one pass over the same 300 TEST seeds per arm:

1. did 1M steps help?  -> paired ``last.zip`` vs that stage's own ``bc.zip``;
2. is the shop policy at the scripted teacher's level?  -> paired vs teacher;
3. is the greedy card player the wall?  -> at the blind that kills each run,
   record the score/target ratio and whether it was a plain small/big blind
   (no boss modifier) rather than a boss.

A near miss (ratio ~0.9) means a slightly better build could have cleared it, so
the shopper is the lever.  Dying at half the target means no purchase the shop
could have made would have saved that blind with this card player: the wall is
score generation, i.e. the fixed greedy player, not the shopping.

Writes ``rl_simple/runs/score300.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rl_upgrade")]

from rl_upgrade.evaluate import TEST_SEEDS, wilson_interval  # noqa: E402
from rl_upgrade.player import GreedyScorePlayer  # noqa: E402
from rl_upgrade.runner import ScriptedAgent, play_run  # noqa: E402
from rl_upgrade.shopper import HeuristicShopper  # noqa: E402
from rl_simple.train_shop_sb3 import load_shop_model, shop_agent_factory  # noqa: E402

GAMES = 300
STAGES = ("main1m_s0", "main1m_T2", "main1m_s1")
BASE_BLINDS = {"bl_small", "bl_big"}


def observer(sink: list) -> object:
    """Remember the score/target ratio at the last hand decision before death."""

    def obs(run) -> None:
        if getattr(run, "phase", None) != "selecting_hand":
            return
        try:
            target = float(run.game.blind.chips)
            score = float(run.game.chips)
        except Exception:
            return
        if target > 0:
            sink[0] = score / target
            sink[1] = int(run.ante)

    return obs


def run_arm(label: str, factory, seeds: list[str]) -> dict:
    rows = []
    for i, seed in enumerate(seeds, 1):
        sink = [float("nan"), 0]
        res = play_run(factory(), seed, observer=observer(sink), name=label)
        rows.append({
            "seed": seed,
            "ante": int(res.ante_reached),
            "won": bool(res.won),
            "death_ante": res.death_ante,
            "death_blind": res.death_blind,
            "deficit": sink[0],
            "deficit_ante": sink[1],
            "steps": int(res.steps),
        })
        if i % 50 == 0:
            print(f"  {label}: {i}/{len(seeds)}", flush=True)
    return summarise_arm(label, rows)


def summarise_arm(label: str, rows: list[dict]) -> dict:
    antes = np.array([r["ante"] for r in rows])
    lost = [r for r in rows if not r["won"] and np.isfinite(r["deficit"])]
    ratios = np.array([r["deficit"] for r in lost]) if lost else np.array([])
    deaths = [r for r in rows if not r["won"] and r["death_blind"]]
    base = sum(1 for r in deaths if r["death_blind"] in BASE_BLINDS)
    wins = int(sum(r["won"] for r in rows))
    lo, hi = wilson_interval(wins, len(rows))
    out = {
        "arm": label,
        "games": len(rows),
        "wins": wins,
        "win_ci": [lo, hi],
        "mean_ante": float(antes.mean()),
        "sd_ante": float(antes.std(ddof=1)),
        "a5": float((antes >= 5).mean()),
        "a6": float((antes >= 6).mean()),
        "a7": float((antes >= 7).mean()),
        "base_blind_deaths": base,
        "boss_deaths": len(deaths) - base,
        "base_blind_share": base / len(deaths) if deaths else 0.0,
        "deficit_median": float(np.median(ratios)) if ratios.size else float("nan"),
        "deficit_p25": float(np.percentile(ratios, 25)) if ratios.size else float("nan"),
        "deficit_p75": float(np.percentile(ratios, 75)) if ratios.size else float("nan"),
        "near_miss_25pct": float((ratios >= 0.75).mean()) if ratios.size else float("nan"),
        "below_half": float((ratios < 0.5).mean()) if ratios.size else float("nan"),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "rows": rows,
    }
    return out


def paired(a: list[dict], b: list[dict], n_boot: int = 20000, seed: int = 0) -> dict:
    x = np.array([r["ante"] for r in a])
    y = np.array([r["ante"] for r in b])
    diff = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "delta": float(diff.mean()),
        "ci": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "equal": int((diff == 0).sum()),
    }


def main() -> int:
    seeds = list(TEST_SEEDS[:GAMES])
    t0 = time.perf_counter()
    print(f"{len(seeds)} shared TEST seeds", flush=True)

    arms: dict[str, dict] = {}

    def add(label: str, factory) -> None:
        started = time.perf_counter()
        arms[label] = run_arm(label, factory, seeds)
        a = arms[label]
        print(f"{label:16s} mean ante {a['mean_ante']:.3f} (sd {a['sd_ante']:.2f}) "
              f"a5 {a['a5']:.0%} a6 {a['a6']:.0%} "
              f"base-blind deaths {a['base_blind_share']:.0%} "
              f"deficit median {a['deficit_median']:.2f} "
              f"[{time.perf_counter() - started:.0f}s]", flush=True)

    add("teacher", lambda: ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()))
    for stage in STAGES:
        for checkpoint in ("bc", "last"):
            model = load_shop_model(str(Path("rl_simple/runs") / stage / f"{checkpoint}.zip"))
            add(f"{stage}/{checkpoint}", shop_agent_factory(model))

    comparisons = {
        f"{stage}/last_vs_{stage}/bc": paired(arms[f"{stage}/last"]["rows"],
                                             arms[f"{stage}/bc"]["rows"])
        for stage in STAGES
    }
    comparisons.update({
        f"{stage}/last_vs_teacher": paired(arms[f"{stage}/last"]["rows"],
                                           arms["teacher"]["rows"])
        for stage in STAGES
    })
    comparisons.update({
        f"{stage}/bc_vs_teacher": paired(arms[f"{stage}/bc"]["rows"],
                                         arms["teacher"]["rows"])
        for stage in STAGES
    })

    print("\npaired comparisons (mean ante delta, 95% CI, better/worse/equal):", flush=True)
    for key, c in comparisons.items():
        print(f"  {key:26s} {c['delta']:+.3f} "
              f"({c['ci'][0]:+.3f}..{c['ci'][1]:+.3f})  "
              f"{c['better']}/{c['worse']}/{c['equal']}", flush=True)

    out = {
        "games": len(seeds),
        "seed_set": "TEST_SEEDS[:300]",
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in arms.items()},
        "rows": {k: v["rows"] for k, v in arms.items()},
        "comparisons": comparisons,
    }
    Path("rl_simple/runs/score300.json").write_text(json.dumps(out, indent=2))
    print(f"\ndone in {time.perf_counter() - t0:.0f}s -> rl_simple/runs/score300.json",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
