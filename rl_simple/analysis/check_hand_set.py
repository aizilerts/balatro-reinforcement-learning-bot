"""Does the card action set reproduce the greedy, on the same seeds?

Plays VAL seeds twice: once through the reference runner with the greedy
player, once through BalatroHandEnv with the greedy choosing among the slots.
The slot policy must match the reference run -- if it does not, the proposal
set is missing decisions and every later card-policy number is measuring the
candidate generator instead of the learner.
"""
import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "rl_upgrade")]

from rl_upgrade.evaluate import VAL_SEEDS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.runner import ScriptedAgent, play_run
from rl_upgrade.shopper import HeuristicShopper
from rl_simple.hand_gym import BalatroHandEnv, greedy_slot

N = int(sys.argv[1]) if len(sys.argv) > 1 else 24
seeds = list(VAL_SEEDS[:N])

t0 = time.perf_counter()
ref = [int(play_run(ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()), s).ante_reached)
       for s in seeds]
t_ref = time.perf_counter() - t0

env = BalatroHandEnv(seeds=seeds, seed=0)
t0 = time.perf_counter()
slots = []
for i in range(N):
    env.reset()
    done = False
    while not done:
        _o, _r, term, trunc, _i = env.step(greedy_slot(env.run, env.legal_actions()))
        done = term or trunc
    slots.append(int(env.run.ante))
t_slot = time.perf_counter() - t0

same = sum(a == b for a, b in zip(ref, slots))
print(f"reference greedy   mean ante {np.mean(ref):.2f}  a5 {np.mean([a>=5 for a in ref]):.0%}  ({t_ref:.0f}s)")
print(f"greedy in slots    mean ante {np.mean(slots):.2f}  a5 {np.mean([a>=5 for a in slots]):.0%}  ({t_slot:.0f}s)")
print(f"same ante on {same}/{N} seeds; per-seed ref {ref}")
print(f"                       per-seed env {slots}")
