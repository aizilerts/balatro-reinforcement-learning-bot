# rl_upgrade

A search + value-function + shop-policy stack for the Balatro engine in this
repository (`jackdaw`). It follows the plan: simulator checks, an evaluation
harness on fixed seeds, a lookahead player, a fortune-teller value network, a
shopper, and the bootstrap → value → search → retrain loop.

Everything runs on the Rust engine directly (`jackdaw.core.game.Game`) rather
than through the flat Gym environment: a clone costs ~1.5 µs and a step ~6 µs,
which is what makes hundreds of imagined draws per decision affordable.

```
rl_upgrade/
  rl_upgrade/
    sim.py         Run (phases, deck tracking, snapshots), shared-shuffle
                   sampler, round rollouts, hand scoring
    features.py    state encoder: engine globals + deck histogram + boss +
                   joker counters (276 global dims, 5 x 15 joker rows)
    value.py       fortune teller: joker-set transformer ensemble, BCE on
                   win/loss + ante/clear auxiliary heads, calibration
    player.py      lookahead player, epsilon safety rule, joker ordering
    shopper.py     shop/blind/pack MDP, test drive, try-before-you-buy
    ppo.py         self-contained masked PPO (no SB3 dependency)
    evaluate.py    fixed seed sets, Wilson intervals, death analysis
    loop.py        bootstrap -> value -> search -> retrain, restarts, replay
    checks.py      the Part-1 simulator checks
    cli.py         check | bench | eval | train-value | train-shopper | loop | train-shopper-long
  tests/           plain-assert suites (no pytest needed)
```

## Running

From `rl_upgrade/`, with the repository virtualenv:

```bash
../.venv/Scripts/python.exe -m rl_upgrade.cli check          # Part 1 checks
../.venv/Scripts/python.exe -m rl_upgrade.cli bench          # speed numbers
../.venv/Scripts/python.exe -m rl_upgrade.cli eval --agent greedy --set val --games 20
../.venv/Scripts/python.exe -m rl_upgrade.cli train-value --games 60 --epochs 25 --out runs/value.pt
../.venv/Scripts/python.exe -m rl_upgrade.cli train-shopper --steps 512 --out runs/shopper.pt
../.venv/Scripts/python.exe -m rl_upgrade.cli train-shopper-long --steps 100000 --eval-every 20000
../.venv/Scripts/python.exe -m rl_upgrade.cli loop --iterations 1 --bootstrap 40 --games 20 --val 10
../.venv/Scripts/python.exe tests/runtests.py                # 34 fast tests
../.venv/Scripts/python.exe tests/runtests.py --slow         # + loop smoke test
```

## What each part does

**Simulator (Part 1).** `checks.py` verifies snapshot/restore including the RNG,
determinism, pure `preview_play`, sampling that does not disturb the real deck,
the observation's joker counters / deck / boss, and that every phase of a Red
Deck White Stake run is reachable (including a Buffoon pack). `sim.Run` keeps an
incremental deck histogram because `Game.deck` costs ~740 µs to read; the checks
compare it against the real deck after every action.

**Harness (Part 2).** `TRAIN_0000-0399`, `VAL_0000-0099`, `TEST_0000-0199` are
disjoint and fixed. Reports carry a Wilson 95% interval, ante reach, and deaths
by ante and blind. `repeatability_check` runs the same seeds twice.

**Player (Part 3).** `SearchPlayer` enumerates plays, discards and (on the
active Verdant Leaf blind, engine key `bl_final_leaf`) one joker sale, prunes to
a shortlist, then scores each candidate over shared shuffles: apply the action,
draw from the same shuffled deck for every candidate, finish the round with a
cheap policy, and take `0` if the round was lost, else `V(post-round state)`.
The choice applies the epsilon safety rule (candidates within `eps` of the best
clear chance, then highest value), with `eps` shrinking by ante. Joker order is
optimised by hill-climbing over swaps before the decision.

Two fallbacks matter in practice:

* A play that clears the blind is taken immediately (no search) unless a growth
  joker is held — Green Joker's stored mult is worth more than this round's score.
* With **no** fortune teller the sampler's clear probability is noisy at equal
  compute, and a one-in-eight discard line looks like a plan. The bootstrap
  player therefore uses the scripted clear-now / discard-when-far-behind rule.
  The lookahead turns on as soon as a value network exists, which is where its
  extra machinery pays for itself.

**Fortune teller (Part 5).** Jokers are a set, so they go through a small
transformer with a learned positional embedding (order matters) and an id
embedding (which joker it is, not just its numbers). The trunk also sees the
engine's 235 global features, a 52-card deck histogram, the boss id and the
joker counters. Heads: win/loss (BCE), expected ante reached, and endgame
probability. 3 nets are averaged and penalised by their disagreement.

Calibration is measured on a held-out split of *games* (not samples, so a run's
states cannot leak across the split): Brier, ECE and a fitted temperature.

A subtlety: at the start of the loop every game is a loss, so the win head is
constant and search would be blind. The ensemble therefore adds a
potential-based shaping term from the ante head (`+0.25 * E[ante]/9`). A
potential is a function of the state alone, so it changes the ranking between
sibling states without changing the optimal policy the win head is trained
toward, and it disappears as wins become common.

**Shopper (Part 6).** `HeuristicShopper` values jokers by what they do
(`joker_value.py`) rather than by name, buys planets, opens packs and skips
tags. `ShopEnv` is a flat masked MDP over shop/blind/pack decisions with
potential-based shaping (`phi` before/after), so the only terminal reward is
win/loss. `test_drive` plays the next round N times with a purchase and returns
clear rate / hands left / score fraction as extra features;
`lookahead_scores` grades the top few actions with the fortune teller; and
`lookahead_dataset` turns those into behaviour-cloning labels for the PPO
policy. `ppo.py` is a small masked PPO because SB3 is not installed in this
venv; `test_train_shopper_cli_end_to_end` runs the shipped `train-shopper`
command (64 steps) and loads the checkpoint it writes.

**SB3 shop policy.** Moved to `rl_simple/` at the repository root: the
Gymnasium env over `ShopEnv` (greedy plays the cards, the policy owns the shop),
the greedy behaviour-cloning warm start and the `MaskablePPO` trainer live
there, with their own README, CLI and tests.

**Loop (Part 7).** Bootstrap games with the scripted player and shopper → train
V → play with the search player using both full runs and checkpoint restarts
(mid-run snapshots saved from ante ≥ 5) → mix with a replay deque of older
generations → weight seeds the agent recently lost on → retrain V → optionally
retrain the shopper with lookahead labels → evaluate on validation seeds only.
The test seeds are never touched by the loop.

## Measured results

Everything below was measured here; nothing was tuned on `TEST_*`, and the
loop only ever evaluates on `VAL_*`.

| agent | seeds | wins | mean ante | time/run |
|---|---|---|---|---|
| random | 10 train | 0/10 | 1.00 | 0.01 s |
| greedy, scripted player + heuristic shopper | 40 train | 0/40 | 3.62 | 0.32 s |
| repo hierarchical PPO (checkpoint) | 2 train | 0/2 | 1.00 | 0.1 s |
| greedy | 8 train | 0/8 | 4.12 | 0.41 s |
| search + V (samples 4, budget 16) | 8 train | 0/8 | 3.88 | 6.2 s |
| greedy | 10 val | 0/10 | 3.40 | 0.23 s |
| search + V, loop iteration 1 | 10 val | 0/10 | 3.50 | 5.7 s |

The greedy 40-seed baseline reached ante 5 in 28% of runs and ante 6 in 7%.
The loop run (`runs/loop1/history.json`, 241 s for one iteration): 40 bootstrap
games, 22 full + restart games, 1748 samples, value Brier/ECE 0 and AUC 0.5
(because every training game was a loss), validation mean ante 3.50 with
deaths spread over big blind (3), The Arm (2), The Needle, small blind and The
Wheel.

**Ceiling probe (400 TRAIN seeds).** Everything above is measured at the
default difficulty: Red Deck, White Stake, and a win means clearing the ante-8
boss (ante 9 is endless mode, not a further objective). The scripted player
with the scripted shopper wins **0/400** and tops out at ante 7. Two hand-built
shop policies do beat the game, once each on 400 seeds:

| shop policy | wins | max ante | mean ante |
|---|---|---|---|
| scripted `HeuristicShopper` | 0/400 | 7 | 3.83 |
| scaling-first (compounding jokers bought early) | **1/400** (`TRAIN_0110`) | 8 | 3.50 |
| planet-max (level one hand type) | **1/400** (`TRAIN_0234`) | 9 | 2.69 |
| scripted, blind-skipping disabled | 0/400 | 8 | 3.83 |

Both wins come from policies that are *worse on average*: they trade early
survival for late compounding, which is the routing problem the value function
is meant to learn. `TRAIN_0110` is also why the win check counts bosses cleared
rather than `round == 24`: it wins with three blinds skipped.

**Honest read.** The search player is at parity with the scripted player, not
better. Early on it was much worse (3.50 vs 4.20 on the first ten training
seeds); three fixes brought it back to parity: anchoring play-vs-discard to the
scripted rule and searching only within that category, using a one-sigma lower
bound on the clear probability instead of the raw sample mean, and never
discarding while the round is on track. What is still missing is a value
network that can rank post-round states: with zero wins in the *bootstrap*
data the win head is constant (the two probe wins are hand-built, not learned),
and the ante potential is a weak tie-break. That is the
loop's chicken-and-egg problem in its hardest form. The honest next step is
more games and a stronger shopper, not more search.

Speed on this machine (Python 3.14, torch CPU):

| operation | time |
|---|---|
| clone | 1.5 µs |
| step | 6.3 µs |
| `preview_play` | 11.6 µs |
| scan all 218 combos | 2.63 ms |
| encode observation | 2.7 µs |
| encode full features | 44 µs |
| `to_dict` snapshot | 0.97 ms |
| one imagined sample (shared shuffle) | 3.35 ms |
| a whole round rollout | ~4.1 ms |
| one search decision (4 candidates x 4 samples) | ~10-20 ms |

## Limitations

* Search is ~15-25x slower than the scripted player and not better yet; the
  speed budget is what forces 4-8 samples, and 4-8 samples is why the clear
  estimates need the lower bound.
* The scripted shopper is the strength bottleneck: with five strong jokers
  handed to it, the greedy player still only reaches ante ~5.5-5.8. So the
  player is rarely the thing that decides a run.
* The scripted bootstrap player has not won (0/400), so the win head is
  trained on single-class data even though the game is winnable: two hand-built
  shop policies win 1/400 each. Its Brier/ECE look perfect for the wrong
  reason; AUC is 0.5.
* Test-drive features are computed and exposed, and lookahead labels drive the
  PPO policy's behaviour cloning, but `shopper_steps > 0` was not run to
  convergence here.
* Mid-round selling is narrow: `player.py` offers exactly one `SellCard`
  candidate, and only on the active Verdant Leaf blind (the joker with the
  lowest usefulness). `test_verdant_leaf_sell_is_legal_and_chosen` walks a run
  to the ante-8 boss and checks that the sale is offered, legal, lifts the
  debuff and is what the search player picks; `test_sell_only_on_the_active_boss`
  checks it is not offered during the ante's small/big blinds. There is still
  no "sell to make room" option when the joker row is full.
* The repo-PPO baseline runs through a small adapter over the direct engine,
  not through its own training env, so treat its numbers as indicative.
* Replaying winning runs in real Balatro to catch simulator bugs was not done
  (the one recorded win, `TRAIN_0110`, has no real-game counterpart to compare
  against, and there is no game install here).
