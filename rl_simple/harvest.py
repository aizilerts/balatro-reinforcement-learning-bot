"""Harvest shop checkpoints and run Out-Of-Distribution (OOD) evaluation.

1. Harvests Ante 2-7 shop checkpoints across TRAIN_SEEDS using GreedyScorePlayer
   and the 6 archetype shoppers.
2. Restores deduplicated Ante 6+ checkpoint states across 3 card arms:
   - Frozen RL card policy (card_policy_hand_s0_search_obs2_best.zip)
   - GreedyScorePlayer (upgraded joker ordering)
   - SearchPlayer (value=None, samples=8, budget=32)
3. Outputs per-archetype JSON and Markdown tables with harvest yield,
   blinds cleared from Ante 6+, and generalization gap (frozen - search).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

# Rule 2: Thread locking
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "rl_upgrade"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut, NextRound, PlayHand, SelectBlind, SkipPack
from sb3_contrib import MaskablePPO

from rl_upgrade.evaluate import TRAIN_SEEDS
from rl_upgrade.player import GreedyScorePlayer, SearchPlayer
from rl_upgrade.runner import ScriptedAgent
from rl_upgrade.sim import Run

from rl_simple.archetype_shoppers import ARCHETYPES, get_shopper
from rl_simple.archive import CheckpointArchive, CheckpointRecord
from rl_simple.hand_candidates import action_mask, encode, hand_actions
from rl_simple.hand_gym import BalatroHandEnv


DEFAULT_CKPT = "artifacts/models/card_policy_hand_s0_search_obs2_best.zip"
FALLBACK_CKPT = "../112326_sofar/artifacts/models/card_policy_hand_s0_search_obs2_best.zip"


def find_checkpoint(user_path: str | None = None) -> Path:
    candidates = []
    if user_path:
        candidates.append(Path(user_path))
    candidates.extend([
        ROOT / DEFAULT_CKPT,
        Path(FALLBACK_CKPT),
        ROOT / "artifacts" / "card_policy_hand_s0_search_obs2_best.zip",
        Path("D:/Github/balatro2_test/112326_sofar/artifacts/models/card_policy_hand_s0_search_obs2_best.zip"),
    ])
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(f"Card policy checkpoint not found in candidates: {candidates}")


def force_step(run: Run) -> None:
    phase = run.phase
    fallback = {
        "round_eval": CashOut,
        "shop": NextRound,
        "blind_select": SelectBlind,
        "pack_opening": SkipPack,
        "selecting_hand": lambda: PlayHand(card_indices=(0,)),
    }
    try:
        if phase in fallback:
            run.step(fallback[phase]())
    except IllegalActionError:
        pass


# ---------------------------------------------------------------------------
# Harvesting
# ---------------------------------------------------------------------------

def harvest_game(
    seed: str,
    archetype: str,
    archive: CheckpointArchive,
    max_steps: int = 1500,
) -> tuple[int, bool, int]:
    """Play one game with GreedyScorePlayer + ArchetypeShopper, harvesting shop checkpoints."""
    run = Run.new(seed)
    player = GreedyScorePlayer(quick=True, order_jokers=True)
    shopper = get_shopper(archetype)
    agent = ScriptedAgent(player, shopper)

    checkpoints_captured = 0
    stalls = 0
    visited_shops: set[tuple[int, int]] = set()
    while not run.done and run.steps < max_steps:
        # Capture checkpoint on initial entry into shop at Ante 2-7
        if run.phase == "shop" and 2 <= run.ante <= 7:
            shop_key = (int(run.ante), int(run.round))
            if shop_key not in visited_shops:
                visited_shops.add(shop_key)
                state_id = f"{archetype}_{seed}_a{run.ante}_r{run.round}_{run.steps}"
                if archive.get(state_id) is None:
                    record = CheckpointRecord(
                        state_id=state_id,
                        root_seed=seed,
                        ante=int(run.ante),
                        round=int(run.round),
                        archetype=archetype,
                        snapshot=run.snapshot(),
                        dollars=int(run.dollars),
                        jokers=[str(j.key) for j in run.game.jokers],
                        bosses_cleared=int(getattr(run, "_bosses_cleared", 0)),
                        cleared_rounds=int(run.cleared_rounds),
                    )
                    archive.add(record)
                    checkpoints_captured += 1

        before = run.steps
        try:
            agent.act(run)
        except IllegalActionError:
            force_step(run)

        if run.steps == before:
            stalls += 1
            force_step(run)
            if stalls > 6:
                break
        else:
            stalls = 0

    return int(run.ante), bool(run.won), checkpoints_captured


def run_harvest(
    archetypes: Sequence[str],
    quota_ante6: int = 40,
    max_games_per_arch: int = 800,
    seed_pool: Sequence[str] | None = None,
    archive: CheckpointArchive | None = None,
) -> CheckpointArchive:
    from rl_upgrade.evaluate import make_seeds
    if archive is None:
        archive = CheckpointArchive()
    if seed_pool is not None:
        seeds = list(seed_pool)
    elif max_games_per_arch > len(TRAIN_SEEDS):
        seeds = make_seeds("TRAIN", max_games_per_arch)
    else:
        seeds = list(TRAIN_SEEDS)

    print(f"\n{'='*70}\nStarting Harvest: quota={quota_ante6} Ante 6+ runs/arch (cap {max_games_per_arch} games)\n{'='*70}", flush=True)
    t0 = time.perf_counter()

    for arch in archetypes:
        t_arch = time.perf_counter()
        unique_a6_seeds: set[str] = set()
        games_played = 0

        for seed in seeds:
            if len(unique_a6_seeds) >= quota_ante6 or games_played >= max_games_per_arch:
                break
            final_ante, won, new_ckpts = harvest_game(seed, arch, archive)
            games_played += 1
            if final_ante >= 6:
                unique_a6_seeds.add(seed)

            if games_played % 20 == 0 or len(unique_a6_seeds) >= quota_ante6:
                print(f"[{arch:14s}] games={games_played:3d} unique_a6={len(unique_a6_seeds):2d}/{quota_ante6} "
                      f"total_ckpts={len(archive)} ({time.perf_counter()-t_arch:.1f}s)", flush=True)

        print(f"Finished [{arch}]: {games_played} games, {len(unique_a6_seeds)} unique Ante 6+ runs in {time.perf_counter()-t_arch:.1f}s\n", flush=True)

    print(f"Harvest complete in {time.perf_counter()-t0:.1f}s. Archive total: {len(archive)} records.")
    return archive


# ---------------------------------------------------------------------------
# Evaluation of Deduplicated Ante 6+ States
# ---------------------------------------------------------------------------

def play_rl_policy_from_state(
    run: Run,
    shopper: Any,
    policy: MaskablePPO,
    max_steps: int = 1200,
) -> int:
    """Evaluate frozen RL card policy from this state until run.done."""
    start_cleared = int(run.cleared_rounds)
    stalls = 0

    while not run.done and run.steps < max_steps:
        if run.phase == "selecting_hand":
            BalatroHandEnv._prepare(run)
            actions = hand_actions(run) if not run.done else []
            if not actions:
                force_step(run)
                continue
            obs = encode(run, actions)
            mask = action_mask(actions)
            action_slot, _ = policy.predict(obs, action_masks=mask, deterministic=True)
            chosen_slot = int(action_slot)
            if 0 <= chosen_slot < len(actions):
                before = run.steps
                try:
                    run.step(actions[chosen_slot].action)
                except IllegalActionError:
                    force_step(run)
                if run.steps == before:
                    force_step(run)
            else:
                force_step(run)
        else:
            # Shop / Blind / Pack / CashOut handled by archetype shopper
            before = run.steps
            try:
                if run.phase == "round_eval":
                    run.step(CashOut())
                elif run.phase == "shop":
                    shopper.shop_action(run)
                elif run.phase == "blind_select":
                    shopper.select_blind(run)
                elif run.phase == "pack_opening":
                    shopper.pack_action(run)
                else:
                    force_step(run)
            except IllegalActionError:
                force_step(run)

            if run.steps == before:
                stalls += 1
                force_step(run)
                if stalls > 6:
                    break
            else:
                stalls = 0

    return int(run.cleared_rounds) - start_cleared


def play_scripted_from_state(
    run: Run,
    player: Any,
    shopper: Any,
    max_steps: int = 1200,
) -> int:
    """Evaluate a scripted card player (Greedy or Search) from this state until run.done."""
    start_cleared = int(run.cleared_rounds)
    agent = ScriptedAgent(player, shopper)
    stalls = 0

    while not run.done and run.steps < max_steps:
        before = run.steps
        try:
            agent.act(run)
        except IllegalActionError:
            force_step(run)

        if run.steps == before:
            stalls += 1
            force_step(run)
            if stalls > 6:
                break
        else:
            stalls = 0

    return int(run.cleared_rounds) - start_cleared


def evaluate_ood(
    archive: CheckpointArchive,
    policy_path: Path,
    eval_archetypes: Sequence[str] | None = None,
    max_eval_per_arch: int = 40,
) -> dict[str, Any]:
    """Run matched OOD evaluation across Frozen RL, Greedy, and Search from Ante 6+."""
    print(f"\n{'='*70}\nLoading Frozen RL Card Policy: {policy_path.name}\n{'='*70}", flush=True)
    policy = MaskablePPO.load(str(policy_path), device="cpu")

    dedup = archive.deduplicated_ante6_runs()
    archetypes = list(eval_archetypes or dedup.keys())
    results: dict[str, Any] = {}

    greedy_player = GreedyScorePlayer(quick=True, order_jokers=True)
    search_player = SearchPlayer(value=None, samples=8, budget=32, order_jokers=True)

    print(f"{'Archetype':16s} | {'A6 Runs':7s} | {'Frozen':7s} | {'Greedy':7s} | {'Search':7s} | {'Frozen - Search':15s}", flush=True)
    print("-" * 75, flush=True)

    for arch in archetypes:
        records = dedup.get(arch, [])
        if max_eval_per_arch and len(records) > max_eval_per_arch:
            records = records[:max_eval_per_arch]

        n_eval = len(records)
        if n_eval == 0:
            results[arch] = {
                "unique_a6_runs": 0,
                "frozen": 0.0,
                "greedy": 0.0,
                "search": 0.0,
                "generalization_gap": 0.0,
            }
            print(f"{arch:16s} | {0:7d} | {0.0:7.2f} | {0.0:7.2f} | {0.0:7.2f} | {0.0:+15.2f}", flush=True)
            continue

        frozen_clears: list[int] = []
        greedy_clears: list[int] = []
        search_clears: list[int] = []

        for rec in records:
            shopper = get_shopper(arch)

            # 1. Frozen RL Card Policy
            run_frozen = archive.restore(rec)
            c_frozen = play_rl_policy_from_state(run_frozen, shopper, policy)
            frozen_clears.append(c_frozen)

            # 2. GreedyScorePlayer (upgraded joker ordering)
            run_greedy = archive.restore(rec)
            c_greedy = play_scripted_from_state(run_greedy, greedy_player, shopper)
            greedy_clears.append(c_greedy)

            # 3. SearchPlayer
            run_search = archive.restore(rec)
            c_search = play_scripted_from_state(run_search, search_player, shopper)
            search_clears.append(c_search)

        m_frozen = float(np.mean(frozen_clears))
        m_greedy = float(np.mean(greedy_clears))
        m_search = float(np.mean(search_clears))
        gap = m_frozen - m_search

        results[arch] = {
            "unique_a6_runs": n_eval,
            "frozen": round(m_frozen, 3),
            "greedy": round(m_greedy, 3),
            "search": round(m_search, 3),
            "generalization_gap": round(gap, 3),
            "frozen_raw": frozen_clears,
            "greedy_raw": greedy_clears,
            "search_raw": search_clears,
        }
        print(f"{arch:16s} | {n_eval:7d} | {m_frozen:7.2f} | {m_greedy:7.2f} | {m_search:7.2f} | {gap:+15.2f}", flush=True)

    return results


def make_markdown_table(ood_results: dict[str, Any]) -> str:
    lines = [
        "| Archetype | Unique A6 Runs | Frozen Policy | Greedy Score | Search Player | Frozen - Search |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arch, r in ood_results.items():
        gap = r["generalization_gap"]
        lines.append(
            f"| `{arch}` | {r['unique_a6_runs']} | {r['frozen']:.2f} | {r['greedy']:.2f} | {r['search']:.2f} | {gap:+.2f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Main
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PR 1 Checkpoint Harvest and OOD Evaluation")
    parser.add_argument("--smoke", action="store_true", help="Quick 20-game smoke run")
    parser.add_argument("--quota", type=int, default=40, help="Target unique Ante 6+ runs per archetype")
    parser.add_argument("--max-games", type=int, default=800, help="Cap games per archetype")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to card policy checkpoint")
    parser.add_argument("--out-dir", type=str, default="rl_simple/runs/harvest_pr1", help="Output directory")
    args = parser.parse_args(argv)

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ckpt_path = find_checkpoint(args.ckpt)
    print(f"Using Card Policy Checkpoint: {ckpt_path}")

    all_archetypes = list(ARCHETYPES.keys())

    if args.smoke:
        print("\n=== RUNNING QUICK SMOKE HARVEST (20 games) ===")
        # 20 games total: 3-4 games per archetype, quota=2
        quota = 2
        max_games = 4
        smoke_seeds = list(TRAIN_SEEDS[:20])
        archive = run_harvest(all_archetypes, quota_ante6=quota, max_games_per_arch=max_games, seed_pool=smoke_seeds)
        archive.save(out_path / "smoke_archive.json.gz")
        print("\n=== RUNNING SMOKE OOD EVALUATION ===")
        ood = evaluate_ood(archive, ckpt_path, max_eval_per_arch=5)
        md_table = make_markdown_table(ood)
        print("\nSmoke OOD Table:\n" + md_table)
        return 0

    # Full PR 1 harvest
    quota = args.quota
    max_games = args.max_games
    archive = run_harvest(all_archetypes, quota_ante6=quota, max_games_per_arch=max_games)
    archive_file = out_path / "harvest_archive.json.gz"
    archive.save(archive_file)
    print(f"\nSaved full checkpoint archive to: {archive_file}")

    print("\n=== RUNNING FULL OOD EVALUATION ===")
    ood = evaluate_ood(archive, ckpt_path, max_eval_per_arch=quota)
    md_table = make_markdown_table(ood)

    report = {
        "checkpoint": str(ckpt_path),
        "quota": quota,
        "max_games_per_arch": max_games,
        "archive_summary": archive.summary(),
        "ood_results": ood,
        "markdown_table": md_table,
    }
    report_file = out_path / "ood_report.json"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report to: {report_file}")
    print("\nFinal OOD Table:\n" + md_table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
