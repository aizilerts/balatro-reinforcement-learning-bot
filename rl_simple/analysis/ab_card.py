"""Is the card player the ceiling?  Greedy vs lookahead search, same shopper.

The shop is held fixed at the scripted teacher (:class:`HeuristicShopper`) --
the best shopper measured on this harness (3.853 mean ante over 300 TEST seeds,
ahead of every learned arm: s1 3.727, T2 3.700, s0 3.643) and the same one the
card run uses -- so the only thing that differs between arms is who picks the
cards.  Seeds default to the card gate slice, so the A/B sits on the exact
seeds the card policy is selected on; ``--seed-set test`` runs the same thing on
the pool the card policy reports on.

Arms:

* ``greedy``         -- :class:`GreedyScorePlayer`: highest-scoring hand, discard
  only when the best play covers under half of what is left.
* ``search-novalue`` -- :class:`SearchPlayer` on clear probability alone, no
  fortune teller: samples draws and plays the round out.
* ``search``         -- the same with the trained value ensemble
  (``rl_upgrade/runs/value_rank.pt``), i.e. search that prices the post-round
  state.  Skipped when the checkpoint is missing.

Pass ``--policy-report <report.json>`` to fold a card-policy run into the same
paired table; the report's seeds must be the ones this A/B plays.

    python rl_simple/runs/ab_card.py --games 40
    python rl_simple/runs/ab_card.py --seed-set test --games 100
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rl_upgrade")]

from rl_upgrade.evaluate import (  # noqa: E402
    TEST_SEEDS,
    VAL_SEEDS,
    evaluate,
    greedy_agent_factory,
    search_agent_factory,
)

VALUE_CKPT = ROOT / "rl_upgrade" / "runs" / "value_rank.pt"
SAMPLES = 8
BUDGET = 32


def _shopper_note() -> str:
    return "HeuristicShopper (scripted teacher)"


def build_arms(argv_arms: list[str]) -> dict[str, object]:
    """Arm name -> zero-argument agent factory."""
    arms: dict[str, object] = {"greedy": greedy_agent_factory()}
    if "search-novalue" in argv_arms:
        arms["search-novalue"] = search_agent_factory(
            value=None, fallback_when_no_value=False, samples=SAMPLES, budget=BUDGET,
        )
    if "search" in argv_arms:
        if not VALUE_CKPT.exists():
            print(f"[ab] {VALUE_CKPT} missing; dropping the value-guided arm")
        else:
            from rl_upgrade.value import ValueEnsemble

            value = ValueEnsemble.load(str(VALUE_CKPT))  # read-only, shared

            def make() -> object:
                return search_agent_factory(
                    value=value, samples=SAMPLES, budget=BUDGET,
                )()

            arms["search"] = make
    return arms


def paired(policy: list[int], baseline: list[int]) -> dict:
    diffs = [a - b for a, b in zip(policy, baseline)]
    n = len(diffs)
    mean = sum(diffs) / n if n else 0.0
    if n > 1:
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = float("nan")
    return {
        "games": n,
        "delta_mean": mean,
        "delta_se": se,
        "better": sum(1 for d in diffs if d > 0),
        "worse": sum(1 for d in diffs if d < 0),
        "same": sum(1 for d in diffs if d == 0),
    }


def summarise(name: str, antes: list[int], seconds: float) -> dict:
    n = len(antes)
    return {
        "arm": name,
        "games": n,
        "mean_ante": sum(antes) / n if n else 0.0,
        "a5": sum(1 for a in antes if a >= 5) / n if n else 0.0,
        "a6": sum(1 for a in antes if a >= 6) / n if n else 0.0,
        "seconds": seconds,
        "antes": antes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed-set", choices=("val", "test"), default="val")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--arms", default="greedy,search-novalue,search")
    ap.add_argument("--policy-report", default=None,
                    help="optional card-policy report.json to pair in the same table")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    pool = VAL_SEEDS if args.seed_set == "val" else TEST_SEEDS
    seeds = list(pool)[args.offset:args.offset + args.games]
    if len(seeds) < args.games:
        raise SystemExit(
            f"--games {args.games} from offset {args.offset} runs past the "
            f"{args.seed_set} seed set ({len(pool)} seeds)"
        )

    wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
    arms = build_arms(wanted)
    rows: dict[str, dict] = {}
    out = Path(args.out) if args.out else (
        ROOT / "rl_simple" / "runs" /
        f"ab_card_{args.seed_set}_{args.offset}_{args.games}.json"
    )

    def dump() -> None:
        """Write after every arm, so a slow arm cannot hide a finished one."""
        out.write_text(json.dumps({
            "seed_set": args.seed_set,
            "offset": args.offset,
            "seeds": seeds,
            "shopper": _shopper_note(),
            "samples": SAMPLES,
            "budget": BUDGET,
            "arms_requested": wanted,
            "rows": rows,
        }, indent=2))

    print(f"[ab] {len(seeds)} {args.seed_set.upper()} seeds "
          f"{seeds[0]}..{seeds[-1]}, shopper {_shopper_note()}", flush=True)

    for name in wanted:
        if name not in arms:
            continue
        t0 = time.perf_counter()
        report = evaluate(arms[name], seeds, name=name, max_games=len(seeds))
        antes = [int(r.ante_reached) for r in report.results]
        seconds = time.perf_counter() - t0
        rows[name] = summarise(name, antes, seconds)
        print(f"[ab] {name:15s} mean ante {rows[name]['mean_ante']:.3f} "
              f"a5 {rows[name]['a5']:.0%} a6 {rows[name]['a6']:.0%} "
              f"({seconds / max(1, len(seeds)):.1f}s/run)", flush=True)
        dump()

    if "greedy" in rows:
        base = rows["greedy"]["antes"]
        for name, row in rows.items():
            if name == "greedy":
                continue
            row["vs_greedy"] = paired(row["antes"], base)
            d = row["vs_greedy"]
            print(f"[ab] {name:15s} vs greedy: {d['delta_mean']:+.3f} "
                  f"+- {d['delta_se']:.3f} ({d['better']}W/{d['worse']}L/"
                  f"{d['same']}T)", flush=True)

    report_row = None
    if args.policy_report:
        blob = json.loads(Path(args.policy_report).read_text())
        got = [str(s) for s in blob.get("final_seeds", [])]
        if got and got != [str(s) for s in seeds]:
            raise SystemExit(
                "the card report was scored on different seeds "
                f"({got[0]}..{got[-1]}) than this A/B ({seeds[0]}..{seeds[-1]}); "
                "pass the matching --seed-set/--offset/--games"
            )
        antes = [int(a) for a in blob["final_policy"]["antes"]]
        report_row = summarise("card-policy", antes, 0.0)
        report_row["source"] = blob.get("final_policy_source", args.policy_report)
        rows["card-policy"] = report_row
        print(f"[ab] card-policy ({report_row['source']}) mean ante "
              f"{report_row['mean_ante']:.3f} a5 {report_row['a5']:.0%}", flush=True)
        if "greedy" in rows:
            report_row["vs_greedy"] = paired(antes, rows["greedy"]["antes"])
            d = report_row["vs_greedy"]
            print(f"[ab] card-policy     vs greedy: {d['delta_mean']:+.3f} "
                  f"+- {d['delta_se']:.3f} ({d['better']}W/{d['worse']}L/"
                  f"{d['same']}T)", flush=True)

    dump()
    print(f"[ab] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
