"""Seed sweep for ``train-shopper-long``: keep the best on the gate seeds.

Each run trains one shopper with the validated recipe, then every ``best.pt``
is scored on the 30 gate seeds (VAL[20:50]) against the incumbent.  The winner
is copied to ``<out>/winner.pt`` and finally scored on VAL[50:100], which is
never used for any selection.

    python -m rl_upgrade.sweep_shopper --seeds 1,2,3,4,5,6,7,8
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from .evaluate import VAL_SEEDS
from .loop import (
    LongShopperConfig, _a56_mean, _eval_shopper, ratchet_decision,
    train_persistent_shopper,
)
from .player import GreedyScorePlayer
from .ppo import ShopPolicyAgent, ShopPolicyNet
from .shopper import HeuristicShopper


def _load(path: str | Path) -> ShopPolicyAgent:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    net = ShopPolicyNet(obs_dim=ck["obs_dim"], n_actions=ck["n_actions"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return ShopPolicyAgent(net, greedy=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--rollout", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=20_000)
    ap.add_argument("--eval-games", type=int, default=30)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--incumbent", default="runs/shopper_long2/best.pt")
    ap.add_argument("--out", default="runs/sweep")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    gate = list(VAL_SEEDS[20:50])
    untouched = list(VAL_SEEDS[50:100])

    best: tuple[float, float, str, str] | None = None
    if Path(args.incumbent).exists():
        rep = _eval_shopper(_load(args.incumbent), gate, GreedyScorePlayer, "incumbent")
        best = (_a56_mean(rep.results), rep.mean_ante, "incumbent", args.incumbent)
        print(f"[sweep] incumbent gate a5/6 {best[0]:.2f} mean ante {best[1]:.2f}", flush=True)

    for seed in seeds:
        cfg = LongShopperConfig(
            total_steps=args.steps, rollout_steps=args.rollout,
            eval_every=args.eval_every, eval_games=args.eval_games,
            eval_patience=args.patience, seed=seed,
            out_dir=str(out / f"seed{seed}"),
        )
        try:
            train_persistent_shopper(cfg, verbose=True)
        except Exception as exc:  # one bad run must not kill the sweep
            print(f"[sweep] seed {seed} failed: {exc!r}", flush=True)
            continue
        bp = out / f"seed{seed}" / "best.pt"
        if not bp.exists():
            print(f"[sweep] seed {seed}: no best checkpoint", flush=True)
            continue
        rep = _eval_shopper(_load(bp), gate, GreedyScorePlayer, f"seed{seed}")
        a56 = _a56_mean(rep.results)
        print(f"[sweep] seed {seed} gate a5/6 {a56:.2f} mean ante {rep.mean_ante:.2f}", flush=True)
        if best is None or a56 > best[0] + 1e-9 or (
            abs(a56 - best[0]) < 1e-9 and rep.mean_ante > best[1] + 1e-9
        ):
            best = (a56, rep.mean_ante, f"seed{seed}", str(bp))

    if best is None:
        print("[sweep] no checkpoint available", flush=True)
        return 1
    shutil.copyfile(best[3], out / "winner.pt")
    print(f"[sweep] winner {best[2]} gate a5/6 {best[0]:.2f} mean ante {best[1]:.2f}", flush=True)

    scripted = _eval_shopper(HeuristicShopper(), untouched, GreedyScorePlayer, "scripted-untouched")
    winner = _eval_shopper(_load(out / "winner.pt"), untouched, GreedyScorePlayer, "winner-untouched")
    dec = ratchet_decision(scripted.results, winner.results, ante_gain=0.2)
    result = {
        "winner": best[2],
        "gate_a56": best[0],
        "gate_mean_ante": best[1],
        "untouched_scripted": scripted.as_dict(),
        "untouched_winner": winner.as_dict(),
        "decision": dec.as_dict(),
    }
    (out / "report.json").write_text(json.dumps(result, indent=2, default=str))
    print(
        f"[sweep] untouched: scripted a5 {scripted.ante_reach.get(5, 0):.0%} "
        f"a6 {scripted.ante_reach.get(6, 0):.0%} | winner a5 "
        f"{winner.ante_reach.get(5, 0):.0%} a6 {winner.ante_reach.get(6, 0):.0%}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
