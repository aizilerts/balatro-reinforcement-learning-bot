"""20M-step MaskablePPO on jackdaw's native Rust env, flat 500-action space.

The wrapped env steps in Rust (~29k steps/s measured), exposes
``action_masks()`` and a Dict observation, which is what MaskablePPO needs.  This
script trains on it with a blind-progress reward, evaluates every N steps on a
fixed seed set, and writes a resumable history so a long run survives restarts.

    PYTHONPATH=rl_upgrade .venv/Scripts/python.exe -m rl_simple.native.train_flat \
        --steps 20000000 --envs 16 --eval-every 2000000 --eval-seeds 200

Reward is deliberately simple (the user's brief): +1 per blind beaten, +5 for a
won run, -1 for a lost one, and no per-step shaping beyond a tiny step cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "rl_upgrade"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def make_env(back: str, prefix: str, seed: int | None = None, reward: str = "progress"):
    from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter
    from jackdaw.env.rewards import ShapedReward, blind_progress_reward

    fn = blind_progress_reward if reward == "progress" else ShapedReward()
    return BalatroGymnasiumEnv(
        adapter_factory=DirectAdapter,
        back_keys=[back],
        stakes=[1],
        seed_prefix=prefix,
        max_steps=10_000,
        reward_fn=fn,
    )


def evaluate(model, seeds: int, back: str, prefix: str) -> dict:
    """Greedy play on fixed env seeds; returns ante stats."""
    env = make_env(back, prefix)
    antes, wins = [], 0
    for i in range(seeds):
        obs, info = env.reset(seed=i)
        done = False
        steps = 0
        while not done and steps < 20_000:
            mask = env.action_masks()
            if not mask.any():
                break
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _r, term, trunc, info = env.step(int(action))
            done = bool(term or trunc)
            steps += 1
        antes.append(int(info.get("balatro/ante_reached", 1)))
        wins += int(bool(info.get("balatro/won", False)))
    return {
        "seeds": seeds,
        "mean_ante": round(float(np.mean(antes)), 4),
        "median_ante": float(np.median(antes)),
        "a5": round(float(np.mean([a >= 5 for a in antes])), 4),
        "a6": round(float(np.mean([a >= 6 for a in antes])), 4),
        "a7": round(float(np.mean([a >= 7 for a in antes])), 4),
        "wins": wins,
        "antes": antes,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.97)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=2_000_000)
    ap.add_argument("--eval-seeds", type=int, default=200)
    ap.add_argument("--deck", default="b_blue")
    ap.add_argument("--reward", default="progress", choices=("progress", "shaped"))
    ap.add_argument("--out", default="rl_simple/runs/native_ppo20m")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    import torch

    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    # The policy is a small MLP on tiny batches; multi-threaded BLAS spends more
    # time synchronising than computing (measured: <1k steps/s with 6 threads).
    torch.set_num_threads(1)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    history_path = out / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []

    venv = DummyVecEnv([
        (lambda i=i: make_env(args.deck, f"PPO_{args.deck}", reward=args.reward))
        for i in range(args.envs)
    ])

    model_path = out / "model.zip"
    if args.resume and model_path.exists():
        print(f"resuming {model_path}", flush=True)
        model = MaskablePPO.load(str(model_path), env=venv, device="cpu")
    else:
        model = MaskablePPO(
            "MultiInputPolicy", venv,
            n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.epochs,
            learning_rate=args.lr, gamma=args.gamma, gae_lambda=args.lam,
            ent_coef=args.ent, clip_range=0.2, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=[256, 256]),
            verbose=1, device="cpu",
        )

    step = int(model.num_timesteps)
    chunk = args.eval_every
    t0 = time.perf_counter()
    print(f"start at {step} steps, target {args.steps}, {args.envs} envs", flush=True)
    while step < args.steps:
        target = min(step + chunk, args.steps)
        model.learn(total_timesteps=target, reset_num_timesteps=False, progress_bar=False)
        step = int(model.num_timesteps)
        ev = evaluate(model, args.eval_seeds, args.deck, f"EVAL_{args.deck}")
        row = {"step": step, "elapsed_s": round(time.perf_counter() - t0, 1), **{
            k: ev[k] for k in ("mean_ante", "a5", "a6", "a7", "wins")}}
        history.append(row)
        history_path.write_text(json.dumps(history, indent=1))
        model.save(str(model_path))
        print(json.dumps(row), flush=True)

    (out / "final.json").write_text(json.dumps(history[-1], indent=1))
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
