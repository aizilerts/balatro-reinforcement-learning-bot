"""Command line entry point.

    python -m rl_upgrade.cli check
    python -m rl_upgrade.cli bench
    python -m rl_upgrade.cli eval --agent greedy --set val --games 20
    python -m rl_upgrade.cli train-value --games 40 --epochs 20 --out runs/value.pt
    python -m rl_upgrade.cli train-shopper --steps 256 --out runs/shopper.pt
    python -m rl_upgrade.cli loop --iterations 2 --bootstrap 20 --games 20 --val 10

The SB3 shop-policy path lives in `rl_simple/` (see its README).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_check(args: argparse.Namespace) -> int:
    from .checks import run_simulator_checks

    res = run_simulator_checks(verbose=True)
    return 0 if res["ok"] else 1


def cmd_bench(args: argparse.Namespace) -> int:
    from .checks import benchmark

    out = benchmark(verbose=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import (
        SEED_SETS, evaluate, greedy_agent_factory, random_agent_factory,
        repo_ppo_factory, search_agent_factory,
    )

    seeds = SEED_SETS[args.set]
    if args.agent == "random":
        factory = random_agent_factory(args.seed)
    elif args.agent == "greedy":
        factory = greedy_agent_factory()
    elif args.agent == "search":
        from .value import ValueEnsemble

        value = ValueEnsemble.load(args.value) if args.value else None
        factory = search_agent_factory(
            value, samples=args.samples, budget=args.budget,
            follow_scripted_choice=not args.no_follow_scripted,
        )
    elif args.agent == "ppo":
        factory = repo_ppo_factory(args.checkpoint)
        if factory is None:
            print("repo PPO checkpoint not available")
            return 2
    else:
        raise SystemExit(f"unknown agent {args.agent}")
    report = evaluate(factory, seeds, name=args.agent, max_games=args.games, progress=True)
    print(report.summary())
    print("  ante reach:", " ".join(f"a{a}:{report.ante_reach.get(a, 0):.0%}" for a in range(1, 9)))
    print("  deaths by ante:", report.death_antes)
    print("  deaths by blind:", dict(list(report.death_blinds.items())[:10]))
    if args.json:
        Path(args.json).write_text(json.dumps(report.as_dict(), indent=2, default=str))
    return 0


def cmd_train_value(args: argparse.Namespace) -> int:
    import random

    from .evaluate import TRAIN_SEEDS, greedy_agent_factory
    from .features import StateEncoder
    from .loop import CheckpointArchive, play_many, play_restarts
    from .value import SampleBatch, train_value

    enc = StateEncoder()
    archive = CheckpointArchive()
    results, batch = play_many(
        greedy_agent_factory(), TRAIN_SEEDS[: args.games], enc, 0,
        progress=True, name="train", archive=archive, label_ante=args.label_ante,
        label_mode=args.label_mode,
    )
    batches = [batch] if batch is not None else []
    print(f"[train-value] {len(results)} games, "
          f"{sum(1 for r in results if r.ante_reached >= args.label_ante)} "
          f"reached ante {args.label_ante}+")
    if args.restarts > 0 and archive.items:
        rs, rb = play_restarts(
            greedy_agent_factory(), archive, args.restarts, enc, random.Random(args.seed),
            label_ante=args.label_ante, label_mode=args.label_mode,
        )
        batches.append(rb)
        print(f"[train-value] {len(rs)} checkpoint restarts, "
              f"{sum(1 for r in rs if r.ante_reached >= args.label_ante)} "
              f"reached ante {args.label_ante}+")
        results.extend(rs)
    batch = SampleBatch.concat([b for b in batches if b is not None and len(b)])
    if batch is None or len(batch) == 0:
        print("no samples")
        return 2
    print(f"[train-value] {len(batch)} samples, "
          f"positive rate {float(batch.label.mean()):.3f}")
    value, rep = train_value(
        batch, n_models=args.models, epochs=args.epochs, seed=args.seed, verbose=True,
        label_mode=args.label_mode, label_ante=args.label_ante,
        rank_coef=args.rank_coef,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    value.save(args.out)
    print(json.dumps(rep.as_dict(), indent=2))
    return 0


def cmd_train_shopper(args: argparse.Namespace) -> int:
    import torch

    from .player import GreedyScorePlayer
    from .ppo import PPOConfig, train_shop_ppo
    from .shopper import ShopEnv

    env = ShopEnv(GreedyScorePlayer(), value=None, seed=args.seed)
    cfg = PPOConfig(rollout_steps=args.rollout, total_steps=args.steps, seed=args.seed)
    policy, hist = train_shop_ppo(env, cfg, verbose=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "obs_dim": policy.obs_dim,
                "n_actions": policy.n_actions, "history": hist}, args.out)
    print(f"saved {args.out}")
    return 0


def cmd_train_shopper_long(args: argparse.Namespace) -> int:
    from .loop import LongShopperConfig, train_persistent_shopper

    cfg = LongShopperConfig(
        total_steps=args.steps, rollout_steps=args.rollout,
        eval_every=args.eval_every, eval_games=args.eval_games,
        bc_games=args.bc_games, value_path=args.value,
        search_player=args.search_player, out_dir=args.out, seed=args.seed,
        ante_gain=args.ante_gain, eval_patience=args.patience,
        lr_final_frac=args.lr_final_frac,
    )
    report = train_persistent_shopper(cfg)
    print(json.dumps({k: v for k, v in report.items() if k != "history"},
                     indent=2, default=str))
    return 0


def cmd_loop(args: argparse.Namespace) -> int:
    from .loop import LoopConfig, run_loop

    cfg = LoopConfig(
        bootstrap_games=args.bootstrap,
        iterations=args.iterations,
        games_per_iter=args.games,
        val_games=args.val,
        value_epochs=args.epochs,
        value_models=args.models,
        shopper_steps=args.shopper_steps,
        shopper_lookahead_games=args.lookahead_games,
        shopper_rollout=args.shopper_rollout,
        gate_games=args.gate_games,
        gate_tolerance=args.gate_tolerance,
        gate_ante_guard=args.gate_ante_guard,
        label_ante=args.label_ante,
        label_mode=args.label_mode,
        rank_coef=args.rank_coef,
        search_samples=args.samples,
        search_budget=args.budget,
        out_dir=args.out,
        seed=args.seed,
    )
    run_loop(cfg, verbose=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rl_upgrade", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("check", help="verify the simulator (Part 1)")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("bench", help="measure engine speed")
    s.add_argument("--json", default="")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("eval", help="evaluate an agent on fixed seeds")
    s.add_argument("--agent", default="greedy", choices=["random", "greedy", "search", "ppo"])
    s.add_argument("--set", default="val", choices=["train", "val", "test"])
    s.add_argument("--games", type=int, default=20)
    s.add_argument("--samples", type=int, default=8)
    s.add_argument("--budget", type=int, default=32)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--checkpoint", default="checkpoints/best_policy.pt")
    s.add_argument("--value", default="")
    s.add_argument("--no-follow-scripted", action="store_true",
                   help="do not keep the scripted play/discard category: let the "
                        "fortune teller compare plays and discards directly")
    s.add_argument("--json", default="")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("train-value", help="collect games and train the fortune teller")
    s.add_argument("--games", type=int, default=40)
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--models", type=int, default=3)
    s.add_argument("--restarts", type=int, default=0)
    s.add_argument("--label-ante", type=int, default=6)
    s.add_argument("--label-mode", default="ante",
                   choices=["win", "ante", "relative"])
    s.add_argument("--rank-coef", type=float, default=0.5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="rl_upgrade/runs/value.pt")
    s.set_defaults(fn=cmd_train_value)

    s = sub.add_parser("train-shopper", help="PPO on the shop MDP")
    s.add_argument("--steps", type=int, default=512)
    s.add_argument("--rollout", type=int, default=128)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="rl_upgrade/runs/shopper.pt")
    s.set_defaults(fn=cmd_train_shopper)

    s = sub.add_parser("train-shopper-long",
                       help="persistent PPO with periodic ratcheted validation")
    s.add_argument("--steps", type=int, default=100_000)
    s.add_argument("--rollout", type=int, default=512)
    s.add_argument("--eval-every", type=int, default=20_000)
    s.add_argument("--eval-games", type=int, default=30)
    s.add_argument("--bc-games", type=int, default=20)
    s.add_argument("--ante-gain", type=float, default=0.2)
    s.add_argument("--patience", type=int, default=2)
    s.add_argument("--lr-final-frac", type=float, default=0.1)
    s.add_argument("--value", default="")
    s.add_argument("--search-player", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="runs/shopper_long")
    s.set_defaults(fn=cmd_train_shopper_long)

    s = sub.add_parser("loop", help="bootstrap -> value -> search -> retrain")
    s.add_argument("--iterations", type=int, default=2)
    s.add_argument("--bootstrap", type=int, default=20)
    s.add_argument("--games", type=int, default=20)
    s.add_argument("--val", type=int, default=10)
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--models", type=int, default=3)
    s.add_argument("--shopper-steps", type=int, default=0)
    s.add_argument("--shopper-rollout", type=int, default=128)
    s.add_argument("--gate-games", type=int, default=10)
    s.add_argument("--gate-tolerance", type=float, default=0.05)
    s.add_argument("--gate-ante-guard", type=float, default=0.4)
    s.add_argument("--label-ante", type=int, default=6)
    s.add_argument("--label-mode", default="ante",
                   choices=["win", "ante", "relative"])
    s.add_argument("--rank-coef", type=float, default=0.5)
    s.add_argument("--lookahead-games", type=int, default=0)
    s.add_argument("--samples", type=int, default=6)
    s.add_argument("--budget", type=int, default=24)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="rl_upgrade/runs")
    s.set_defaults(fn=cmd_loop)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
