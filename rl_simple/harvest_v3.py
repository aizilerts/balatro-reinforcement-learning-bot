"""Harvest script to create harvest_archive_v3.json.gz with dense Ante 4-8 coverage and >=2 xMult."""
import time
import gzip
import json
from collections import Counter
from pathlib import Path

from rl_upgrade.evaluate import TRAIN_SEEDS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.sim import Run
from rl_upgrade.joker_value import joker_stats
from rl_simple.archetype_shoppers import EconXmultShopper, ScalingShopper
from rl_simple.archive import CheckpointArchive, CheckpointRecord
from rl_simple.shop_gym_v2 import XMULT_JOKER_KEYS

def count_xmult(game) -> int:
    cnt = 0
    for j in getattr(game, "jokers", []):
        xm, _, _ = joker_stats(j)
        k = str(getattr(j, "key", "") or "")
        if xm > 1.15 or k in XMULT_JOKER_KEYS or k in ("j_blueprint", "j_brainstorm"):
            cnt += 1
    return cnt

def main():
    in_archive_path = Path("rl_simple/runs/harvest_pr1/harvest_archive_v2.json.gz")
    out_archive_path = Path("rl_simple/runs/harvest_pr1/harvest_archive_v3.json.gz")

    print(f"Loading existing archive from {in_archive_path}...")
    archive = CheckpointArchive.load(in_archive_path)
    print(f"Loaded {len(archive)} existing records.")
    
    pre_counts = Counter(r.ante for r in archive.records.values())
    print("Pre-harvest Ante distribution:", sorted(pre_counts.items()))

    shopper = EconXmultShopper()
    player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)

    captured_new = 0
    t0 = time.perf_counter()

    # 1. Fresh rollouts from TRAIN_SEEDS with upgraded EconXmultShopper
    n_fresh = 300
    print(f"Running {n_fresh} fresh rollouts with EconXmultShopper...")
    for idx in range(n_fresh):
        seed = TRAIN_SEEDS[idx % len(TRAIN_SEEDS)]
        run = Run.new(seed)
        shopper.select_blind(run)
        decisions = 0
        visited_shops = set()

        while not run.done and decisions < 400 and run.steps < 4000:
            phase = run.phase
            if phase == "blind_select":
                shopper.select_blind(run)
                decisions += 1
            elif phase == "shop":
                shop_key = (int(run.ante), int(run.round))
                ante = int(run.ante)
                n_xm = count_xmult(run.game)
                
                # Capture Ante 4+ checkpoints, especially with xMult jokers
                if shop_key not in visited_shops and 4 <= ante <= 8:
                    visited_shops.add(shop_key)
                    # We capture if ante >= 5 OR holding xmult jokers
                    if ante >= 5 or n_xm >= 1:
                        state_id = f"econ_xmult_{seed}_a{ante}_r{run.round}_{run.steps}_{time.time_ns()%1000000}"
                        rec = CheckpointRecord(
                            state_id=state_id,
                            root_seed=seed,
                            ante=ante,
                            round=int(run.round),
                            archetype="econ_xmult",
                            snapshot=run.snapshot(),
                            dollars=int(run.dollars),
                            jokers=[str(j.key) for j in run.game.jokers],
                            bosses_cleared=int(getattr(run.game, "bosses_cleared", max(0, ante - 1))),
                            cleared_rounds=int(run.cleared_rounds),
                        )
                        archive.add(rec)
                        captured_new += 1

                shopper.shop_action(run)
                decisions += 1
            elif phase == "pack_opening":
                shopper.pack_action(run)
                decisions += 1
            elif phase == "round_eval":
                run.step(run.legal()[0])
            elif phase == "selecting_hand":
                player.act(run)
            else:
                legals = run.legal()
                if not legals:
                    break
                run.step(legals[0])

    print(f"Captured {captured_new} from fresh rollouts. Elapsed: {time.perf_counter() - t0:.1f}s")

    # 2. Targeted branch rollouts from existing Ante 4 & 5 records
    ante4_5_records = [r for r in list(archive.records.values()) if r.ante in (4, 5)]
    print(f"Branching from {min(150, len(ante4_5_records))} Ante 4-5 records...")
    branches_run = 0
    for r in ante4_5_records[:150]:
        try:
            run = archive.restore(r.state_id)
        except Exception:
            continue
        branches_run += 1
        visited_shops = set()
        decisions = 0

        while not run.done and decisions < 350 and run.steps < 3500:
            phase = run.phase
            if phase == "blind_select":
                shopper.select_blind(run)
                decisions += 1
            elif phase == "shop":
                shop_key = (int(run.ante), int(run.round))
                ante = int(run.ante)
                n_xm = count_xmult(run.game)
                if shop_key not in visited_shops and 5 <= ante <= 8:
                    visited_shops.add(shop_key)
                    state_id = f"branch_econ_{r.root_seed}_a{ante}_r{run.round}_{run.steps}_{time.time_ns()%1000000}"
                    rec = CheckpointRecord(
                        state_id=state_id,
                        root_seed=r.root_seed,
                        ante=ante,
                        round=int(run.round),
                        archetype="econ_xmult_branch",
                        snapshot=run.snapshot(),
                        dollars=int(run.dollars),
                        jokers=[str(j.key) for j in run.game.jokers],
                        bosses_cleared=int(getattr(run.game, "bosses_cleared", max(0, ante - 1))),
                        cleared_rounds=int(run.cleared_rounds),
                    )
                    archive.add(rec)
                    captured_new += 1

                shopper.shop_action(run)
                decisions += 1
            elif phase == "pack_opening":
                shopper.pack_action(run)
                decisions += 1
            elif phase == "round_eval":
                run.step(run.legal()[0])
            elif phase == "selecting_hand":
                player.act(run)
            else:
                legals = run.legal()
                if not legals:
                    break
                run.step(legals[0])

    print(f"Total new records captured: {captured_new}")
    post_counts = Counter(r.ante for r in archive.records.values())
    print("Post-harvest Ante distribution:", sorted(post_counts.items()))

    # Count how many records have >= 2 xMult jokers in Ante 4-8
    dense_xmult = 0
    for r in archive.records.values():
        if r.ante >= 4:
            j_keys = r.jokers or []
            # Count xmult jokers
            n_xm = sum(1 for k in j_keys if k in XMULT_JOKER_KEYS or k in ("j_blueprint", "j_brainstorm"))
            if n_xm >= 2:
                dense_xmult += 1
    print(f"Records in Ante 4-8 with >= 2 xMult/copy jokers: {dense_xmult}")

    print(f"Saving archive to {out_archive_path}...")
    archive.save(out_archive_path)
    print("Done!")

if __name__ == "__main__":
    main()
