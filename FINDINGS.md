# Findings — Balatro agent project, everything learned

Written 2026-11-24 as a standalone account of the work in `D:\Github\balatro2_test`.
Nothing here is re-derived: every number is quoted from a run in this snapshot
(see `RESULTS.md` for the file each one came from).

## 0. The target

The game is **Balatro** through the `jackdaw` Rust engine (a Python wheel, bundled
in `artifacts/`). Every measurement is **Red Deck, White Stake** unless stated:
3 blinds per ante (small, big, boss), 8 antes, and a **win means clearing the
ante-8 boss**. Ante 9+ is endless mode, not a further objective, so "ante 8" and
"won" are different statements.

The metric is **mean ante reached**. Per-seed standard deviation is ≈ **1.30**, so
the standard error is **0.09 at n=200** and **0.21 at n=40** — a 40-seed
difference under ~0.2 ante is not a result. Several early conclusions in this
project were optimistic for exactly that reason: a checkpoint that read 3.65 on
a 20-seed gate measured 3.48 on a 40-seed gate.

Seed sets are fixed and disjoint: `TRAIN_*` for fitting, `VAL_*` for gating,
`TEST_*` for reporting. The native path (section 6) had to use fresh
`PPO_b_blue_<n>` seeds instead, because the harness's seed strings cannot be
reproduced through the gymnasium wrapper.

## 1. Hand-built greedy play reached ~3.8–4.0 and stopped there

The project started with scripted agents, and they were strong enough to remain
the baseline for everything that followed. Four generations, each kept in
`code/00_root_scripts/`:

| file | idea |
|---|---|
| `greedy.py` | hand-type probability tables, upper-bound pruning, empirical hand-weighted EV |
| `greedy_update.py` | same philosophy, reorganised into pure score/EV primitives + discard planning (flush/straight/rank draws) |
| `greedy_engine.py` | stops guessing scores: uses `preview_play` and paired Monte Carlo deals from the real deck (15 trials) to price shop purchases |
| `simple_engine.py` | the version everything else imports: exact `preview_play` over all 218 1–5-card combos, deterministic shop heuristic |

`simple_engine.GreedyAgent` is the "scripted" agent in every later table. Its shop
rules are the important part: ignore tarots/spectrals/standard packs entirely,
buy planets by mult gain (Neptune down to Pluto), rank jokers strictly by
xMult → flat mult → chips, and liquidate when at 5/5 capacity.

Measured: **3.853 mean ante over 300 TEST seeds** (ante 5 in 35.7%, ante 6 in
5.0%, 0 wins). The 1000-seed White Stake sweep in `results/csv/` gives **3.80**
with **0 wins**, and the ante histogram tops out at 8 in 2 of 1000 runs.

Two things this baseline established:

* **A run is decided by the build, not the hand.** The card lever saturates
  around ante 4; almost every run dies at the ante-4/5 wall (in 100 seeds: 28
  deaths at ante 4, 26 at ante 5) and the big blind is the single most common
  death blind (41 of 100 in one eval).
* **"Score now" is the wrong purchase signal.** At ante 2 the engine prefers a
  flat joker over a scaling one in **83% of pairs** (median −0.27 log units), and
  the highest immediate-score buys are *decaying* jokers (popcorn +1.40,
  gros_michel +1.17, ice_cream +1.13). Any purchase critic needs a horizon.

## 2. The Rust engine is cheap enough to search

These are the numbers that decided the architecture (`rl_upgrade/README.md`),
measured on this machine, Python 3.14, torch CPU:

| operation | time |
|---|---|
| game clone | 1.5 µs |
| step | 6.3 µs |
| `preview_play` (exact score of a candidate hand) | 11.6 µs |
| scan all 218 combos | 2.63 ms |
| encode observation | 2.7 µs |
| `to_dict` snapshot | 0.97 ms |
| one imagined round sample (shared shuffle) | 3.35 ms |
| whole round rollout | ~4.1 ms |
| one search decision (4 candidates × 4 samples) | 10–20 ms |

Because a clone is 1.5 µs, hundreds of imagined draws per decision are
affordable — that is what made `SearchPlayer` and the value-function loop
possible at all. Reading `Game.deck` costs ~740 µs, so `sim.Run` keeps an
incremental deck histogram instead, and the simulator checks compare it against
the real deck after every action.

## 3. Search + value net bought parity, not strength

`SearchPlayer` (Part 3 of `rl_upgrade`) enumerates plays, discards and one joker
sale, prunes to a shortlist, then scores each candidate over shared shuffles:
apply the action, draw from the same shuffled deck for every candidate, finish
the round with a cheap policy, and take `0` if the round was lost else
`V(post-round state)`. Two rules mattered in practice:

* a play that clears the blind is taken immediately unless a growth joker is
  held (Green Joker's stored mult beats this round's score);
* the bootstrap player must use the scripted clear-now / discard-when-far-behind
  rule, because with **no** value net the sampler's clear probability is noisy
  and a one-in-eight discard line looks like a plan.

The fortune teller is a small joker-set transformer (learned id + positional
embeddings) over 235 engine globals, a 52-card deck histogram, the boss id and
joker counters, with win/loss (BCE), expected-ante and endgame heads, 3 nets
averaged and penalised by disagreement. Because every bootstrap game was a loss,
the win head was constant; the ensemble therefore adds a potential-based shaping
term `+0.25 * E[ante]/9`, which changes sibling ranking without changing the
optimal policy.

The honest read at the time: **3.50 VAL vs 3.40 greedy** — parity, at 15–25× the
compute, with Brier/ECE that looked perfect for the wrong reason (all one class,
AUC 0.5). The loop's chicken-and-egg problem: no wins in the bootstrap data means
no signal for the one thing that matters.

Later, in `rl_simple`, a simpler search with **no** value net (8 samples, budget
32, clear-probability only, same scripted shopper) measured **4.143 over 300 TEST
seeds** (ante 5 in 41.3%, ante 6 in 8.3%) — the strongest card arm in the repo,
and the teacher used for behaviour cloning. On 100 TEST seeds it beats greedy
**3.76 → 4.08 (+0.32 ± 0.13)**. So search *does* pay once it is anchored to the
scripted play/discard rule and does not try to learn state value from a
single-class dataset.

## 4. The card half is nearly exhausted; the shop is the entire loss

The clearest result in the project is the joint-agent ablation
(`rl_simple/runs/joint_probe.py`, 150 TEST seeds). A joint policy that owns both
the 5-card choice and the shop scored **3.58**. Swapping one half back to the
scripted teacher at a time:

| arm | decisions by policy | mean ante |
|---|---|---|
| policy / policy | cards + shop | 3.58 |
| policy / scripted | cards only | **4.02** |
| greedy / policy | shop only | **3.42** |

So the **shop half costs −0.44**, the card half **gains +0.16** over greedy, and
the learned card policy with the scripted shop (4.02) is indistinguishable from
the card policy alone (4.04–4.07). The card half transfers losslessly; the shop
half is where every point is lost.

The scripted shop itself is the ceiling, and probing one knob at a time
(`shop_probe.py`, 150 TEST seeds, greedy cards) says which behaviour matters:

| change | Δ mean ante | ± SE |
|---|---|---|
| never open packs | **−0.43** | 0.12 |
| hold a $5 reserve | **−0.34** | 0.11 |
| never buy planets | **−0.24** | 0.08 |
| never skip a blind for a tag | +0.03 | 0.05 |
| reroll at $8 / buy weaker jokers | 0.00 | 0.00 |

Packs, planet levels and interest discipline are worth more than any card-play
gain measured anywhere in this repo. (The last two knobs had no effect at all —
the thresholds they change were never hit.)

A separate attempt to learn purchase value directly (`build_value.py`) produced
3,750 labels in 2m22s with within-state Spearman **+0.72** and top-1 **53%**
against 33% for the heuristic `joker_power` — useful, but only as a candidate
rank, not as a policy.

## 5. Imitating the shopper is easy; beating it is not

`rl_simple` made the shop a 34-action masked MDP with the greedy player playing
the cards (~42 decisions/run instead of hundreds). Results, in order:

* **Behaviour cloning** of the scripted shopper reached **98.6% teacher-match**
  on 2791 decisions from 60 games (25 epochs, lr 3e-3). With label smoothing
  0.05 over legal actions it matched **99.2%** with **0.352 nats** of entropy —
  i.e. not saturated, so PPO could still sample the actions the teacher rejected.
* **MaskablePPO from that warm start drifted back toward the teacher and past
  it.** 16k steps: gate 3.40 (new best), then 3.10. On the full 100 VAL seeds the
  best checkpoint was **3.66** vs greedy's 3.70 — parity, 0 wins either way.
* **Per-blind reward** (24 payouts per won run, ante-scaled, interest and
  hands-left auxiliaries each worth less than an ante-1 blind) fixed the credit
  assignment but not the outcome. 40k steps, 40-seed gate: best **3.48** at 20k;
  100 VAL seeds: **3.46** (a5 24%, a6 6%), last 3.44. The teacher scores 3.45 on
  the same gate — the best PPO checkpoint is at parity with the teacher it was
  cloned from.
* **Critic warmup + decaying KL anchor to the BC policy** (`handoff.py`) was the
  best-behaved run: warmup froze the actor and trained only the value head (it
  never cleared the 0.5 explained-variance bar; the 10-rollout cap did the work),
  then `beta * KL(pi || pi_BC)` annealed linearly to exactly 0 over the first 15%
  of steps. On 100 VAL seeds: no handoff 3.46, warmup only 3.53, **warmup + KL
  3.59**, scripted baseline 3.66.

The ordering is monotonic and in the intended direction (+0.13 over no-handoff,
SE 0.14), but **no gap clears its own standard error**, and 3.59 still trails the
scripted shopper by ~0.07 mean ante and 4 points of ante-5 reach. A 150-seed
head-to-head of a learned shop against the scripted one lands the same way:
**3.91 vs 4.04, −0.13 ± 0.10**.

Conclusion: 40k PPO steps on 60 BC games is enough to *hold* the greedy shop, not
to improve it. The bottleneck is the teacher and the data horizon, not the
optimiser.

## 6. From-scratch flat-action PPO on the native env failed

`native_gym/` is a second, deliberately simple path: train directly on
`jackdaw.env.BalatroGymnasiumEnv` with `Discrete(500)` + `action_masks()`
(~29k steps/s in Rust) instead of the Python harness. Calibration first
(200 `CAL_*` seeds per arm) showed the native env reproduces the harness:

| player | red | blue |
|---|---|---|
| native `GreedyAgent` | 3.910 (a5 35%, a6 8%) | 4.010 (a5 37%, a6 12%) |
| card policy for hands, greedy elsewhere | 4.055 (a6 10%) | 4.255 (a6 14%) |

Blue is worth **+0.10…+0.20** mean ante across every arm measured (scripted
+0.21, card +0.21, joint +0.17, native greedy +0.10) — a real but small effect.

The 20M-step MaskablePPO run (16 envs, n_steps 256, batch 2048, lr 3e-4,
gamma 0.999, blind-progress reward, blue deck, eval every 2M on 200 fixed seeds)
then did this:

| step | 2.0M | 4.0M | 6.1M | 8.1M | 10.1M | 12.2M | 14.2M | 16.2M | 18.3M | 20.0M |
|---|---|---|---|---|---|---|---|---|---|---|
| mean ante | 1.665 | 1.825 | 1.865 | 1.900 | 1.790 | 1.700 | 1.890 | 1.910 | 1.895 | **1.92** |

0 wins, ante 5 in 2%, ante 6 in 1%. The curve is flat from 4M on: **from-scratch
PPO on the flat action space learns to survive the early antes and stops**. That
is *below* the 3.91 scripted baseline and below an earlier 600k-step factored PPO
(3.80), so the problem is the setup, not the budget.

Diagnosis, in order of confidence:

1. The action space (500 flat actions, ~30 decisions per blind) makes credit
   assignment hopeless at this sample count; the factored/hierarchical splits got
   much further on 40× fewer steps.
2. All 16 training envs shared the seed prefix `PPO_b_blue`, each with its own
   episode counter, so every env replayed **the same seed stream** — 16 copies of
   one seed list, not 16 seed lists.
3. No warm start. The 600k factored run (3.80) and the joint ablation both say
   from-scratch PPO is the slow part.

Next steps that follow from this are in section 8.

## 7. The only two wins came from shop policies that are worse on average

A 400-TRAIN-seed ceiling probe (`probe_ceiling.py`, reproducible via
`code/winning_snapshot/reproduce_wins.py`) with a scripted player found:

| shop policy | wins | max ante | mean ante |
|---|---|---|---|
| scripted `HeuristicShopper` | 0/400 | 7 | 3.83 |
| scaling-first (compounding jokers bought early) | **1/400** (`TRAIN_0110`) | 8 | 3.50 |
| planet-max (level one hand type) | **1/400** (`TRAIN_0234`) | 9 | 2.69 |
| scripted, blind-skipping disabled | 0/400 | 8 | 3.83 |

Both winners are *worse on average*: they trade early survival for late
compounding. `TRAIN_0110` wins with **three blinds skipped** (21 of 24 cleared),
which is why the win check counts bosses cleared rather than `round == 24`.

This is the routing problem the value function was supposed to learn, and it is
also the most important caveat in the whole project: with 2 wins in 400 runs, the
win metric is too sparse to tune on. Every tuned comparison here is on mean ante,
where the signal is ~1.3 per seed.

## 8. What we would do next, in order

1. **Give each training env its own seed prefix** (`PPO_b_blue_{i}`) — cheap, and
   it removes the 16× seed duplication in the native run.
2. **Bootstrap instead of from-scratch.** Initialise the flat policy from the
   card policy, or add a BC/DAgger phase on `GreedyAgent` trajectories through
   the flat action space.
3. **Hierarchical split, the evidence-backed option.** Keep the trained card
   policy for the 5 cards (4.05/4.26 through the native env) and learn only
   shop/pack/consumable decisions: that is the −0.44 half, and the action space
   shrinks from 500 to the shop subset.
4. **Horizon-aware shop reward.** Reward a purchase by ante gained over the next
   N blinds using engine rollouts (as `build_value.py` already does), never by
   immediate score.
5. **More data before more optimiser.** 60 BC games / 2791 decisions is small;
   the teacher-match is 98.6% and the PPO is at parity, which is what a
   data-limited imitation loop looks like.
6. **If the win metric matters**, evaluate on ≥400 seeds and report Wilson
   intervals; at 0–2 wins per 400 the noise dominates any policy difference.

## 9. Engineering notes worth keeping

* **SB3 trap:** with `reset_num_timesteps=False`, `learn(total_timesteps=T)` adds
  `T` to `model.num_timesteps`, so `T` must be the *delta*. Passing an absolute
  target makes every chunk larger (the first 20M run spent 50 minutes inside one
  call with no checkpoint and no eval row).
* **`torch.set_num_threads(1)` is mandatory** for these small minibatches:
  multi-threaded BLAS on 2048-row batches cost ~2.5× throughput.
* Two different envs: `BalatroGymnasiumEnv` (gymnasium, `Discrete(500)`,
  `action_masks()`, returns reward) for training; `BalatroEnvironment`
  (factored `FactoredAction`, no reward) for agents/calibration.
* `GreedyAgent` is stateful — build a fresh one per episode.
* `Game.deck` is expensive (~740 µs); cache or histogram it.
* The repo's own venv is Python 3.14; `jackdaw-0.2.3-cp312-abi3` is the shipped
  wheel (abi3, so it loads on any ≥3.12 CPython).
* Long runs: `native_gym` writes `model.zip` + `history.json` every eval and
  resumes from a checkpoint; the harness runs write per-run `report.json` with
  the full config so a result can be reconstructed without the log.
