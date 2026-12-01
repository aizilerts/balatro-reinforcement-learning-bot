"""Score the three 1M stages on the untouched TEST seeds.

The gates and each run's final evaluation both use ``VAL_SEEDS[0:100]``, so
``best_final`` is the maximum of twenty evaluations on the seeds that chose it.
``last_final``, ``bc_final`` and ``scripted_final`` are unselected and fair, but
they live on the same 100 seeds.  This script puts every checkpoint and the
scripted teacher on ``TEST_SEEDS``, which no part of training has seen.

Writes ``rl_simple/runs/test_eval100.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# ``rl_upgrade`` is a directory holding the package of the same name, so the
# repo root alone is not enough to import it: put both on the path.
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rl_upgrade")]

from rl_upgrade.evaluate import TEST_SEEDS, evaluate  # noqa: E402
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.runner import ScriptedAgent
from rl_upgrade.shopper import HeuristicShopper
from rl_simple.train_shop_sb3 import evaluate_shop_policy, load_shop_model

GAMES = 100
STAGES = ("main1m_s0", "main1m_T2", "main1m_s1")
CHECKPOINTS = ("best", "last", "bc")


def main() -> int:
    seeds = list(TEST_SEEDS[:GAMES])
    t0 = time.perf_counter()
    results: dict[str, dict] = {}

    teacher = evaluate(
        lambda: ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()),
        seeds, name="teacher", max_games=len(seeds),
    )
    results["teacher"] = teacher.as_dict()
    print("teacher        ", teacher.summary(), flush=True)

    for stage in STAGES:
        for checkpoint in CHECKPOINTS:
            path = Path("rl_simple/runs") / stage / f"{checkpoint}.zip"
            model = load_shop_model(str(path))
            report = evaluate_shop_policy(model, seeds, name=f"{stage}-{checkpoint}")
            results[f"{stage}/{checkpoint}"] = report.as_dict()
            print(f"{stage:11s}{checkpoint:5s}", report.summary(), flush=True)

    out = Path("rl_simple/runs/test_eval100.json")
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"done in {time.perf_counter() - t0:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
