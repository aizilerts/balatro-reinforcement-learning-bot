"""Command line entry point for the SB3 shop-policy path.

Run from the repository root:

    python -m rl_simple.cli collect --games 60
    python -m rl_simple.cli train --bc-games 60 --steps 16000
    python -m rl_simple.cli eval --model rl_simple/runs/shop_sb3/best.zip --games 100

``train`` is the whole thing: record the greedy shopper, fit the policy to it
with cross-entropy, then fine-tune with ``MaskablePPO`` and keep the best
checkpoint on fixed validation seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_collect(args: argparse.Namespace) -> int:
    from rl_simple.shop_bc import collect_greedy_shops

    from rl_upgrade.evaluate import TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS

    pool = {"train": TRAIN_SEEDS, "val": VAL_SEEDS, "test": TEST_SEEDS}[args.set]
    dataset = collect_greedy_shops(pool[: args.games], progress=True)
    dataset.save(args.out)
    print(json.dumps(dataset.summary(), indent=2))
    print(f"saved {args.out}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from rl_simple.train_shop_sb3 import Sb3ShopConfig, train_shop_sb3

    cfg = Sb3ShopConfig(
        bc_games=args.bc_games,
        bc_epochs=args.bc_epochs,
        bc_lr=args.bc_lr,
        bc_label_smoothing=args.bc_label_smoothing,
        bc_val_games=args.bc_val_games,
        bc_patience=args.bc_patience,
        policy_temp=args.policy_temp,
        total_steps=args.steps,
        n_envs=args.envs,
        n_steps=args.rollout,
        batch_size=args.batch_size,
        lr=args.lr,
        ent_coef=args.ent_coef,
        target_kl=args.target_kl,
        critic_warmup_rollouts=args.critic_warmup_rollouts,
        critic_warmup_max_rollouts=args.critic_warmup_max_rollouts,
        critic_warmup_ev=args.critic_warmup_ev,
        kl_beta=args.kl_beta,
        kl_frac=args.kl_frac,
        blind_reward=args.blind_reward,
        boss_bonus=args.boss_bonus,
        hands_left_reward=args.hands_left_reward,
        interest_reward=args.interest_reward,
        score_progress=args.score_progress,
        win_bonus=args.win_bonus,
        eval_every=args.eval_every,
        eval_seed_offset=args.eval_seed_offset,
        eval_games=args.eval_games,
        final_games=args.final_games,
        patience=args.patience,
        seed=args.seed,
        resume=args.resume,
        out_dir=args.out,
    )
    report = train_shop_sb3(cfg)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("history")},
                     indent=2, default=str))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from rl_simple.train_shop_sb3 import evaluate_shop_policy, load_shop_model

    from rl_upgrade.evaluate import SEED_SETS

    model = load_shop_model(args.model)
    seeds = SEED_SETS[args.set]
    report = evaluate_shop_policy(model, seeds[: args.games] if args.games else seeds,
                                 name="shop-sb3")
    print(report.summary())
    print("  ante reach:",
          " ".join(f"a{a}:{report.ante_reach.get(a, 0):.0%}" for a in range(1, 9)))
    if args.json:
        Path(args.json).write_text(json.dumps(report.as_dict(), indent=2, default=str))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rl_simple", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("collect", help="record the greedy shopper's decisions")
    s.add_argument("--games", type=int, default=60)
    s.add_argument("--set", default="train", choices=["train", "val", "test"])
    s.add_argument("--out", default="rl_simple/runs/greedy_shop.npz")
    s.set_defaults(fn=cmd_collect)

    s = sub.add_parser("train", help="BC on greedy shops, then MaskablePPO")
    s.add_argument("--bc-games", type=int, default=60)
    s.add_argument("--bc-epochs", type=int, default=25)
    s.add_argument("--bc-lr", type=float, default=3e-3)
    s.add_argument("--bc-label-smoothing", type=float, default=0.05,
                   help="keep BC logits from saturating; 0 = plain cross-entropy")
    s.add_argument("--bc-val-games", type=int, default=25,
                   help="held-out TRAIN runs used for BC early stopping")
    s.add_argument("--bc-patience", type=int, default=4,
                   help="stop BC after this many epochs without val improvement; 0 = never")
    s.add_argument("--policy-temp", type=float, default=1.0,
                   help="divide the action head by T after BC (2.0 = flatter start)")
    s.add_argument("--steps", type=int, default=20_000)
    s.add_argument("--envs", type=int, default=2)
    s.add_argument("--rollout", type=int, default=512)
    s.add_argument("--batch-size", type=int, default=128)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--ent-coef", type=float, default=0.01)
    s.add_argument("--target-kl", type=float, default=0.02)
    s.add_argument("--critic-warmup-rollouts", type=int, default=5,
                   help="actor frozen for at least this many rollouts")
    s.add_argument("--critic-warmup-max-rollouts", type=int, default=10,
                   help="unfreeze the actor here even if the value head is poor")
    s.add_argument("--critic-warmup-ev", type=float, default=0.5,
                   help="unfreeze early once explained variance clears this")
    s.add_argument("--kl-beta", type=float, default=0.02,
                   help="BC-KL weight at step 0; annealed to exactly 0")
    s.add_argument("--kl-frac", type=float, default=0.15,
                   help="fraction of the run over which beta anneals to 0")
    s.add_argument("--blind-reward", type=float, default=0.15,
                   help="per blind cleared, x ante/8")
    s.add_argument("--boss-bonus", type=float, default=0.10,
                   help="extra when that blind is a boss, x ante/8")
    s.add_argument("--hands-left-reward", type=float, default=0.0025,
                   help="per hand left after the clearing hand")
    s.add_argument("--interest-reward", type=float, default=0.006,
                   help="flat x min($,25)/25 at each clear; not ante-scaled")
    s.add_argument("--score-progress", type=float, default=0.002,
                   help="x min(chips/target, 1) on the clearing hand")
    s.add_argument("--win-bonus", type=float, default=1.25)
    s.add_argument("--eval-every", type=int, default=10_000)
    s.add_argument("--eval-seed-offset", type=int, default=20,
                   help="first VAL seed used for the gate")
    s.add_argument("--eval-games", type=int, default=20)
    s.add_argument("--final-games", type=int, default=20,
                   help="TEST games used for the reported score; the gate's VAL "
                        "slice and the BC TRAIN runs are never used")
    s.add_argument("--patience", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--resume", action="store_true",
                   help="continue from <out>/last.zip (or bc.zip) after a crash; "
                        "skips the BC refit and restores the ratchet state")
    s.add_argument("--out", default="rl_simple/runs/shop_sb3")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("eval", help="evaluate a saved shop policy")
    s.add_argument("--model", default="rl_simple/runs/shop_sb3/best.zip")
    s.add_argument("--set", default="val", choices=["train", "val", "test"])
    s.add_argument("--games", type=int, default=0, help="0 = the whole seed set")
    s.add_argument("--json", default="")
    s.set_defaults(fn=cmd_eval)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
