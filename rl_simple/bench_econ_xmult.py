"""Benchmark upgraded EconXmultShopper on VAL_SEEDS."""
import time
import numpy as np

from rl_upgrade.evaluate import VAL_SEEDS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.sim import Run
from rl_simple.archetype_shoppers import EconXmultShopper
from rl_upgrade.joker_value import joker_stats
from rl_simple.shop_gym_v2 import XMULT_JOKER_KEYS

def run_eval(n_seeds: int = 100):
    shopper = EconXmultShopper()
    player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)

    seeds = VAL_SEEDS[:n_seeds]
    antes = []
    wins = []
    bosses = []
    xmult_at_death = []
    replaces_count = 0
    t0 = time.perf_counter()

    for idx, seed in enumerate(seeds):
        run = Run.new(seed)
        shopper.select_blind(run)
        decisions = 0
        ep_replaces = 0

        while not run.done and decisions < 400 and run.steps < 4000:
            phase = run.phase
            if phase == "blind_select":
                shopper.select_blind(run)
                decisions += 1
            elif phase == "shop":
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

        antes.append(int(run.ante))
        wins.append(bool(run.won))
        bosses.append(int(getattr(run.game, "bosses_cleared", max(0, run.ante - 1))))

        # Check held xMult jokers at end of run
        n_xm = 0
        for j in getattr(run.game, "jokers", []):
            xm, _, _ = joker_stats(j)
            k = str(getattr(j, "key", "") or "")
            if xm > 1.15 or k in XMULT_JOKER_KEYS or k in ("j_blueprint", "j_brainstorm"):
                n_xm += 1
        xmult_at_death.append(n_xm)

    elapsed = time.perf_counter() - t0
    m_ante = np.mean(antes)
    se_ante = np.std(antes) / np.sqrt(len(antes))
    w_cnt = sum(wins)
    print(f"EconXmultShopper on {len(seeds)} VAL_SEEDS in {elapsed:.1f}s:")
    print(f"  Mean Ante: {m_ante:.2f} +/- {se_ante:.2f}")
    print(f"  Wins: {w_cnt}/{len(seeds)} ({w_cnt/len(seeds)*100:.1f}%)")
    print(f"  Mean Bosses Cleared: {np.mean(bosses):.2f}")
    print(f"  Mean xMult at death: {np.mean(xmult_at_death):.2f}")
    hist = {a: antes.count(a) for a in range(1, 9)}
    print(f"  Ante reach: {hist}")
    for a in range(5, 9):
        reach = sum(1 for x in antes if x >= a)
        print(f"    Ante {a}+: {reach}/{len(seeds)} ({reach/len(seeds)*100:.1f}%)")

if __name__ == "__main__":
    run_eval(100)
