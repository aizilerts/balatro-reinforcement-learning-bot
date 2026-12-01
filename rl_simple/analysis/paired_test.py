"""Paired comparison of the 1M checkpoints against the scripted shopper.

Mean ante over 100 seeds has an SE near 0.11, which is the size of every gap in
``test_eval100.json``.  Both arms can be replayed on the *same* TEST seeds, so
the per-seed difference is what matters: with the seed's luck held fixed the
paired difference resolves much smaller effects than the unpaired means do.

Writes ``rl_simple/runs/paired_test100.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rl_upgrade")]

from rl_upgrade.evaluate import TEST_SEEDS, evaluate  # noqa: E402
from rl_upgrade.player import GreedyScorePlayer  # noqa: E402
from rl_upgrade.runner import ScriptedAgent  # noqa: E402
from rl_upgrade.shopper import HeuristicShopper  # noqa: E402
from rl_simple.train_shop_sb3 import evaluate_shop_policy, load_shop_model  # noqa: E402

GAMES = 100
STAGES = ("main1m_s0", "main1m_T2", "main1m_s1")
CHECKPOINTS = ("best", "last")


def antes(report) -> list[int]:
    return [int(r.ante_reached) for r in report.results]


def paired_ci(diff: np.ndarray, n_boot: int = 20000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    seeds = list(TEST_SEEDS[:GAMES])
    t0 = time.perf_counter()

    teacher = antes(evaluate(
        lambda: ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()),
        seeds, name="teacher", max_games=len(seeds),
    ))
    print(f"teacher mean ante {np.mean(teacher):.3f}", flush=True)

    out: dict[str, dict] = {"teacher": teacher, "pairs": {}}
    for stage in STAGES:
        for checkpoint in CHECKPOINTS:
            model = load_shop_model(str(Path("rl_simple/runs") / stage / f"{checkpoint}.zip"))
            got = antes(evaluate_shop_policy(model, seeds, name=f"{stage}-{checkpoint}"))
            diff = np.asarray(got) - np.asarray(teacher)
            lo, hi = paired_ci(diff)
            key = f"{stage}/{checkpoint}"
            out[key] = got
            out["pairs"][key] = {
                "mean_ante": float(np.mean(got)),
                "paired_delta_vs_teacher": float(diff.mean()),
                "ci_lo": lo,
                "ci_hi": hi,
                "seeds_better": int((diff > 0).sum()),
                "seeds_worse": int((diff < 0).sum()),
                "seeds_equal": int((diff == 0).sum()),
            }
            print(f"{key:18s} mean {np.mean(got):.3f}  paired {diff.mean():+.3f} "
                  f"(95% CI {lo:+.3f}..{hi:+.3f})  better/worse/equal "
                  f"{(diff > 0).sum()}/{(diff < 0).sum()}/{(diff == 0).sum()}", flush=True)

    Path("rl_simple/runs/paired_test100.json").write_text(json.dumps(out, indent=2))
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
