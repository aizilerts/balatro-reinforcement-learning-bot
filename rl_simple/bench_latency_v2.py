"""CPU latency benchmark for ShopFeaturesV2.encode() and ShopObsExtractorV2.forward().

Runs with torch.set_num_threads(1) and torch.set_num_interop_threads(1).
"""

from __future__ import annotations

import statistics
import time
from typing import Sequence

import numpy as np
import torch
from gymnasium import spaces

from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.sim import Run

from rl_simple.shop_features_v2 import OBS_DIM_V2, ShopFeaturesV2, ShopObsExtractorV2
from rl_simple.shop_gym_v2 import BalatroShopEnvV2


def summarize(times_ms: Sequence[float], name: str) -> dict[str, float]:
    sorted_t = sorted(times_ms)
    n = len(sorted_t)
    p95_idx = int(n * 0.95)
    res = {
        "mean_ms": statistics.mean(sorted_t),
        "median_ms": statistics.median(sorted_t),
        "p95_ms": sorted_t[p95_idx],
        "min_ms": sorted_t[0],
        "max_ms": sorted_t[-1],
    }
    print(f"\n=== {name} (N={n}) ===")
    print(f"  Mean:   {res['mean_ms']:.4f} ms")
    print(f"  Median: {res['median_ms']:.4f} ms")
    print(f"  P95:    {res['p95_ms']:.4f} ms")
    print(f"  Min:    {res['min_ms']:.4f} ms")
    print(f"  Max:    {res['max_ms']:.4f} ms")
    return res


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    print(f"PyTorch threads: intra={torch.get_num_threads()}, interop={torch.get_num_interop_threads()}")

    # Setup realistic shop state
    run = Run.new("seed123")
    run.step(run.legal()[0])  # SelectBlind
    p = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)
    while run.phase == "selecting_hand":
        p.act(run)
    run.step(run.legal()[0])  # CashOut -> shop
    run.game.debug_set(money=50)
    run.game.debug_add("j_joker")
    run.game.debug_add("c_fool")

    features = ShopFeaturesV2()
    extractor = ShopObsExtractorV2(
        observation_space=spaces.Box(low=-1e6, high=1e6, shape=(OBS_DIM_V2,), dtype=np.float32)
    )
    extractor.eval()

    # Warmup
    for _ in range(50):
        obs = features.encode(run)
        t_obs = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            _ = extractor(t_obs)

    # 1. Benchmark ShopFeaturesV2.encode()
    n_iters = 1000
    times_encode: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        _ = features.encode(run)
        t1 = time.perf_counter()
        times_encode.append((t1 - t0) * 1000.0)

    summarize(times_encode, "ShopFeaturesV2.encode()")

    # 2. Benchmark ShopObsExtractorV2.forward() (batch=1)
    obs = features.encode(run)
    t_batch1 = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    times_b1: list[float] = []
    with torch.no_grad():
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = extractor(t_batch1)
            t1 = time.perf_counter()
            times_b1.append((t1 - t0) * 1000.0)

    summarize(times_b1, "ShopObsExtractorV2.forward(batch=1)")

    # 3. Benchmark ShopObsExtractorV2.forward() (batch=32)
    t_batch32 = torch.as_tensor(np.tile(obs, (32, 1)), dtype=torch.float32)
    times_b32: list[float] = []
    with torch.no_grad():
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = extractor(t_batch32)
            t1 = time.perf_counter()
            times_b32.append((t1 - t0) * 1000.0)

    summarize(times_b32, "ShopObsExtractorV2.forward(batch=32)")


if __name__ == "__main__":
    main()
