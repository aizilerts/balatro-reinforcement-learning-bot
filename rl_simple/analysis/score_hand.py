"""Score a card-policy checkpoint the way the fixed gate reports.

Used for runs started before the gate/report split existed: their own
``report.json`` scores ``last.zip`` on TEST with the gate's VAL slice mixed in
beside it.  This scores the checkpoint the gate actually selected and pairs it
against the greedy on exactly the same seeds.

Only the TEST pool is accepted, and the seeds are checked against the gate
slice, so the number this prints is never one the selection saw.

    python rl_simple/runs/score_hand.py --run rl_simple/runs/hand_s0 --games 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rl_upgrade")]

from sb3_contrib import MaskablePPO  # noqa: E402

from rl_simple.train_hand_sb3 import (  # noqa: E402
    HandConfig,
    _check_seed_split,
    _final_seeds,
    _gate_seeds,
    _paired,
    evaluate_greedy,
    evaluate_model,
    log,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="run directory holding *.zip")
    ap.add_argument("--checkpoint", default="best.zip")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--eval-games", type=int, default=40)
    ap.add_argument("--eval-seed-offset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    ckpt = run_dir / args.checkpoint
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} does not exist")

    cfg = HandConfig(
        final_games=args.games, eval_games=args.eval_games,
        eval_seed_offset=args.eval_seed_offset, seed=args.seed,
    )
    final_seeds = _final_seeds(cfg)          # TEST only, never VAL or TRAIN
    gate_seeds = _gate_seeds(cfg)
    _check_seed_split(gate_seeds, final_seeds)
    log(f"scoring {ckpt.name} on {len(final_seeds)} TEST seeds "
        f"{final_seeds[0]}..{final_seeds[-1]} (gate is VAL[{args.eval_seed_offset}:"
        f"{args.eval_seed_offset + args.eval_games}], disjoint)")

    model = MaskablePPO.load(str(ckpt), device="cpu")
    t0 = time.perf_counter()
    policy = evaluate_model(model, final_seeds, cfg)
    policy_s = time.perf_counter() - t0
    greedy = evaluate_greedy(final_seeds)
    paired = _paired(policy["antes"], greedy["antes"])

    log(f"{ckpt.name}: mean ante {policy['mean_ante']:.3f} a5 {policy['a5']:.0%} "
        f"a6 {policy['a6']:.0%} ({policy_s / max(1, len(final_seeds)):.1f}s/run)")
    log(f"greedy: mean ante {greedy['mean_ante']:.3f} a5 {greedy['a5']:.0%} "
        f"a6 {greedy['a6']:.0%}")
    log(f"paired vs greedy: {paired['delta_mean']:+.3f} +- {paired['delta_se']:.3f} "
        f"({paired['better']}W/{paired['worse']}L/{paired['same']}T)")

    out = Path(args.out) if args.out else run_dir / f"score_{ckpt.stem}_{len(final_seeds)}.json"
    out.write_text(json.dumps({
        "checkpoint": str(ckpt),
        "games": len(final_seeds),
        "final_seeds": final_seeds,
        "policy": policy,
        "greedy": greedy,
        "paired_policy_vs_greedy": paired,
    }, indent=2))
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
