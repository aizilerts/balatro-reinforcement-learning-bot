# Results — every measured number in the project

All runs are **Red Deck, White Stake** unless a column says otherwise, and a
**win = clearing the ante-8 boss** (ante 9 is endless mode). "a5"/"a6" mean the
fraction of runs that reached ante 5 / 6.

## How to read this

* `TEST_*` seeds are the reporting set and were never used for selection;
  `VAL_*` were used for gating, `TRAIN_*` for fitting. The native path used
  fresh `PPO_b_blue_<n>` seeds, because the gymnasium wrapper cannot replay the
  harness's seed strings.
* Per-seed ante sd is **≈1.30**, so SE ≈ **0.09 at n=200**, **0.21 at n=40**.
  Differences under ~2 SE are noise; where a paired comparison exists it is
  quoted with its SE or CI.
* Each table names the file(s) in this snapshot that hold the number. The prose
  READMEs shipped with the code (`code/rl_upgrade/README.md`,
  `code/rl_simple/README.md`, `code/native_gym/NOTES.md`) are the primary write-ups;
  this page is the consolidated index.

## 1. Baselines

### 1.1 Harness (`rl_upgrade` + `rl_simple`), 300-seed TEST set

| arm | mean ante | a5 | a6 | wins |
|---|---|---|---|---|
| scripted greedy + scripted shop (`GreedyScorePlayer` + `HeuristicShopper`) | **3.853** | 35.7% | 5.0% | 0 |
| card policy, s0 `last` | 3.643 | 26.0% | 3.7% | 0 |
| card policy, T2 `last` | 3.700 | 30.7% | 6.0% | 0 |
| card policy, s1 `last` | 3.727 | 29.0% | 5.3% | 0 |
| search teacher (8 samples, budget 32, no value net) | **4.143** | 41.3% | 8.3% | 0 |

Source: `results/rl_simple/json/score300.json`, `results/rl_simple/json/teacher_test300.json`.

### 1.2 Smaller harness runs (`rl_upgrade/README.md`)

| agent | seeds | mean ante | wins | time/run |
|---|---|---|---|---|
| random | 10 TRAIN | 1.00 | 0/10 | 0.01 s |
| scripted (greedy + heuristic shop) | 40 TRAIN | 3.62 | 0/40 | 0.32 s |
| repo hierarchical PPO checkpoint (`ppo_agent`), adapter eval | 2 TRAIN | 1.00 | 0/2 | 0.1 s |
| greedy | 8 TRAIN | 4.12 | 0/8 | 0.41 s |
| search + value net (4 samples, budget 16) | 8 TRAIN | 3.88 | 0/8 | 6.2 s |
| greedy | 10 VAL | 3.40 | 0/10 | 0.23 s |
| search + value net, loop iteration 1 | 10 VAL | 3.50 | 0/10 | 5.7 s |

Loop iteration 1 (`rl_upgrade/runs/loop1/history.json`): 40 bootstrap games,
22 full + restart games, 1748 samples, 241 s; value Brier/ECE 0, AUC 0.5 (single
class); VAL deaths at big blind (3), The Arm (2), The Needle, small blind,
The Wheel.

### 1.3 Through the native gymnasium env, 200 calibration seeds per arm

| player | red | blue | blue − red |
|---|---|---|---|
| native `GreedyAgent` | 3.910 (a5 35%, a6 7.5%) | 4.010 (a5 37%, a6 11.5%) | +0.10 |
| card policy for hands, greedy elsewhere | 4.055 (a5 37%, a6 9.5%) | 4.255 (a5 40.5%, a6 13.5%) | +0.20 |

Source: `results/rl_simple/json/native_calibration_greedy.json`,
`.../native_calibration_card.json`. The native env reproduces the harness within
noise, so native and harness numbers are comparable.

### 1.4 Deck effect (red vs blue), paired per seed

| player | red | blue | Δ (blue − red) | ± SE | n |
|---|---|---|---|---|---|
| scripted | — | — | +0.207 | 0.082 | 300 |
| card policy | — | — | +0.213 | 0.102 | 150 |
| joint policy | — | — | +0.173 | 0.110 | 150 |
| native greedy | 3.910 | 4.010 | +0.100 | — | 200 |

Source: `results/rl_simple/json/deck_scripted.json`, `deck_card.json`,
`deck_joint.json`, `native_calibration_greedy.json`. Blue is worth ~+0.1…+0.2
mean ante consistently; it is the cheapest single improvement measured anywhere.

## 2. Card play

### 2.1 Is the card policy at the ceiling? (A/B, same scripted shopper)

| seed set | greedy | search (no value net) | Δ | ± SE |
|---|---|---|---|---|
| 100 TEST | 3.76 (a5 30%, a6 8%) | **4.08** (a5 36%, a6 9%) | +0.32 | 0.13 |
| 40 VAL | 3.50 (a5 25%, a6 5%) | **3.80** (a5 37.5%, a6 5%) | +0.30 | 0.17 |

Source: `ab_card_test100.json`, `ab_card_val40.json`. Search costs ~20× wall
clock (812 s vs 40 s over 100 seeds).

### 2.2 Learned card policies vs the scripted teacher (100 TEST seeds, paired)

| checkpoint | mean ante | Δ vs teacher | 95% CI | better/worse/equal |
|---|---|---|---|---|
| `main1m_s0/best` | 3.66 | −0.10 | −0.35 … +0.16 | 24 / 31 / 45 |
| `main1m_s0/last` | 3.61 | −0.15 | −0.40 … +0.10 | 22 / 30 / 48 |
| `main1m_T2/best` | 3.72 | −0.04 | −0.29 … +0.22 | 20 / 23 / 57 |
| `main1m_T2/last` | 3.74 | −0.02 | −0.31 … +0.26 | 29 / 27 / 44 |
| `main1m_s1/best` | 3.66 | −0.10 | −0.39 … +0.18 | 23 / 27 / 50 |
| `main1m_s1/last` | 3.66 | −0.10 | −0.37 … +0.16 | 23 / 27 / 50 |

Source: `paired_test100.json` (teacher mean on these 100 seeds: 3.76).

### 2.3 BC vs PPO on 300 TEST seeds

| arm | mean ante | a5 | a6 | wins |
|---|---|---|---|---|
| teacher | 3.853 | 35.7% | 5.0% | 0 |
| `main1m_s0/bc` | 3.710 | 30.0% | 4.0% | 0 |
| `main1m_s0/last` | 3.643 | 26.0% | 3.7% | 0 |
| `main1m_T2/bc` | 3.710 | 30.0% | 4.0% | 0 |
| `main1m_T2/last` | 3.700 | 30.7% | 6.0% | 0 |
| `main1m_s1/bc` | 3.810 | 33.7% | 5.7% | 0 |
| `main1m_s1/last` | 3.727 | 29.0% | 5.3% | 0 |

Paired vs teacher: s0 last **−0.21** (−0.36 … −0.06), T2 last −0.15 (−0.32 …
+0.01), s1 last −0.13 (−0.28 … +0.03). Every learned card arm is at or slightly
below the teacher; the BC copy of s1 (3.81) is the closest.

### 2.4 Sampling vs deterministic eval (300 seeds, 3 passes)

| arm | det | sample 1 | sample 2 | sample 3 |
|---|---|---|---|---|
| `main1m_s0/last` | 3.643 | 3.700 | 3.607 | 3.597 |
| `main1m_s0/bc` | 3.710 | 3.360 | 3.347 | 3.357 |

Sampling costs the BC policy ~0.35 ante (CI excludes 0), and is neutral for the
PPO fine-tune. Source: `score_sampled.json`.

## 3. Shop / build (the half that decides runs)

### 3.1 Joint-agent ablation, 150 TEST seeds

| arm | cards | shop | mean ante | a5 | a6 |
|---|---|---|---|---|---|
| joint policy | policy | policy | 3.58 | 24% | 6% |
| cards only | policy | scripted | **4.02** | 35.3% | 8% |
| shop only | greedy | policy | 3.42 | 23.3% | 5.3% |
| joint BC init | policy | policy | 3.467 | 22.7% | 2.7% |

Shop half: **−0.44** (3.58 vs 4.02). Card half: **+0.16** (3.58 vs 3.42).
Source: `joint_probe_best.json`, `joint_probe_bc.json`, `code/rl_simple/analysis/joint_probe.py`.

### 3.2 What the scripted shopper's knobs are worth, 150 TEST seeds, greedy cards

| variant | mean ante | Δ vs default | ± SE | W/L |
|---|---|---|---|---|
| default | 3.767 | — | — | — |
| never open packs | 3.340 | **−0.427** | 0.117 | 22/45 |
| keep a $5 reserve | 3.427 | **−0.340** | 0.111 | 20/40 |
| never buy planets | 3.527 | **−0.240** | 0.083 | 21/42 |
| never skip a blind | 3.800 | +0.033 | 0.049 | 6/6 |
| reroll at $8 | 3.767 | 0.000 | 0.000 | 0/0 |
| buy weaker jokers | 3.767 | 0.000 | 0.000 | 0/0 |

Source: `shop_probe.json`.

### 3.3 Learned shop: BC → PPO on the 40-seed gate

`shop_sb3_perblind40k`, 60 BC games → 2791 decisions, 40k steps, per-blind reward
(blind 0.15·ante/8, boss +0.1, hands-left 0.0025, interest 0.006, score progress
0.002, win 1.25), gate = `VAL_0020..0059`:

| step | BC init | 16k | **20k (best)** | 24k | 28k | 32k | 36k | 40k |
|---|---|---|---|---|---|---|---|---|
| gate mean ante | 3.17 | 3.30 | **3.48** | 3.23 | 3.38 | 3.15 | 3.48 | 3.27 |
| gate a5/6 | 0.20 | 0.23 | **0.40** | 0.17 | 0.25 | 0.23 | 0.25 | 0.20 |

Scripted shopper on the same gate: **3.45** (a5 28%, a6 5%). Full 100 VAL seeds:
best **3.46** (a5 24%, a6 6%, 0 wins), last 3.44 (a5 22%, a6 5%, a7 2%).
Source: `results/rl_simple/json/shop_sb3_perblind40k/report.json`,
`code/rl_simple/README.md`.

### 3.4 Checkpointed handoff (critic warmup + decaying KL)

`shop_sb3_handoff_kl`, same reward and gate; BC 99.2% teacher-match at 0.352 nats
entropy; KL beta 0.02 → 0 over the first 15% of steps after the actor unfreezes.

| step | BC init | 16k | **20k (best)** | 24k | 32k | 40k |
|---|---|---|---|---|---|---|
| gate mean ante | 2.98 | 3.25 | **3.48** | 3.12 | 3.30 | 3.42 |
| gate a5/6 | 0.12 | 0.28 | **0.38** | 0.17 | 0.25 | 0.35 |

100 VAL seeds, paired per seed:

| arm | mean ante | a5 | a6 | Δ vs handoff+KL |
|---|---|---|---|---|
| no handoff (`shop_sb3_perblind40k`) | 3.46 | 24% | 6% | +0.13 (SE 0.14) |
| warmup only (`shop_sb3_handoff`) | 3.53 | 25% | 5% | +0.06 (SE 0.13) |
| **warmup + KL** | **3.59** | 31% | 5% | — |
| scripted baseline | 3.66 | 35% | 8% | −0.07 (SE 0.17) |

Monotonic, right direction, no gap clears its own standard error.

### 3.5 Shop-policy evaluations at 100 seeds

| arm | mean ante | a5 | a6 | wins | file |
|---|---|---|---|---|---|
| `shop_sb3` best (16k, gate-selected) | 3.66 | 35% | 8% | 0 | `eval_baseline100.json` |
| `shop_sb3_handoff_kl` best | 3.59 | 31% | 5% | 0 | `eval_handoff100.json` |
| greedy reference on the same set (README) | 3.70 | 32% | 6% | 0 | `code/rl_simple/README.md` |

The `eval_baseline100.json` file is named for the eval harness, not the arm: its
numbers match the README's paragraph for `shop_sb3`'s best checkpoint exactly.

### 3.6 Learned shopper vs scripted, 150 TEST seeds

| arm | mean ante | a5 | a6 |
|---|---|---|---|
| scripted `HeuristicShopper` | **4.04** | 30.7% | 6.7% |
| learned shopper | 3.91 | 28.7% | 5.3% |
| paired Δ | **−0.13** | — | — |
| SE | 0.103 | — | — |

Source: `pair_eval150.json`. Same story as 3.4: imitation holds, does not gain.

### 3.7 BC fidelity

| run | teacher-match | entropy (nats) | rows |
|---|---|---|---|
| `shop_sb3` (25 epochs, lr 3e-3) | 98.57% | — | 2791 |
| `shop_sb3_handoff_kl` (label smoothing 0.05) | 99.21% | 0.352 | 2791 |

Dataset: 60 greedy games, 2791 shop decisions, mean 7.55 legal actions,
mean 2.83 bosses cleared per game.

### 3.8 Purchase-value probe

`rl_simple/build_value.py`: 3,750 labels in 2m22s; within-state Spearman **+0.72**,
top-1 accuracy **53%** vs **33%** for `joker_power`. Artifacts:
`artifacts/models/build_value.pt`, `build_value.npz`, `results/rl_simple/json/build_rank.json`.

## 4. Winning runs (ceiling probe, 400 TRAIN seeds)

| shop policy | wins | max ante | mean ante |
|---|---|---|---|
| scripted `HeuristicShopper` | 0/400 | 7 | 3.83 |
| scaling-first | **1/400** (`TRAIN_0110`) | 8 | 3.50 |
| planet-max | **1/400** (`TRAIN_0234`) | 9 | 2.69 |
| scripted, no blind skipping | 0/400 | 8 | 3.83 |

`TRAIN_0110` clears 8 bosses with 21/24 blinds (3 skipped). Reproduce with
`python reproduce_wins.py` inside `code/winning_snapshot/` (expects `won=True`,
`bosses=8`, exit 0).

## 5. Factored hierarchical PPO (`ppo_agent`)

600k steps, 1000 White Stake seeds (`results/csv/seed_results_simple_white_1000.csv`):

| mean ante | wins | ante histogram |
|---|---|---|
| **3.80** | 0/1000 | 1:97, 2:82, 3:133, 4:386, 5:232, 6:56, 7:12, 8:2 |

This is the strongest pure-RL result in the repo, and it is at the scripted
baseline (3.85), not above it. Two checkpoint series exist:
`artifacts/models/ppo_factored_run1/` (up to 600k) and `.../run2/` (up to 800k);
they are different runs (different file hashes), 3 MB per step file.

## 6. Native flat-action MaskablePPO (20M steps)

16 envs, n_steps 256, batch 2048, 4 epochs, lr 3e-4, gamma 0.999, lam 0.97,
ent 0.01, net [256,256], blue deck, `blind_progress_reward`, 200 fixed eval seeds
every 2M, ~9816 s total.

| step | 2.0M | 4.0M | 6.1M | 8.1M | 10.1M | 12.2M | 14.2M | 16.2M | 18.3M | 20.0M |
|---|---|---|---|---|---|---|---|---|---|---|
| mean ante | 1.665 | 1.825 | 1.865 | 1.900 | 1.790 | 1.700 | 1.890 | 1.910 | 1.895 | **1.92** |
| a5 | 1% | 2.5% | 3% | 5% | 4% | 3.5% | 3.5% | 1.5% | 1% | 2% |
| a6 | 0 | 0.5% | 0 | 0.5% | 0 | 0 | 0.5% | 0 | 0 | 1% |
| wins | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Source: `results/rl_simple/json/native_ppo20m/history.json`,
`results/rl_simple/logs/native_ppo20m.log`, `artifacts/models/native_ppo20m_model_final.zip`.
Flat from-scratch PPO plateaus ~2 ante below the scripted baseline.

## 7. Negative results worth not repeating

| thing tried | outcome |
|---|---|
| search + weak value net, no scripted anchoring | parity with scripted (3.50 vs 3.40), 15–25× slower |
| value net trained on all-loss bootstrap games | constant win head, AUC 0.5, Brier/ECE 0 |
| gating on 20 seeds | +0.17 optimistic vs the same checkpoint on 40 seeds |
| PPO without handoff | drifts away from BC warm start, ends at/below teacher |
| sampling at eval for a BC policy | −0.35 ante vs deterministic |
| reroll-at-$8 / buy-weaker-jokers knobs | never triggered, 0.000 Δ |
| flat 500-action PPO from scratch, 20M steps | 1.92 mean ante, 0 wins |
| scripted shop that skips tarots/spectrals/standard packs | deliberate simplification, still the strongest shop measured |
| hand-built planet-max / scaling shoppers | 1 win in 400 each, but mean ante 2.69 / 3.50 |

## 8. Where each number lives

| claim | file(s) in this snapshot |
|---|---|
| 300-seed harness table | `results/rl_simple/json/score300.json`, `teacher_test300.json` |
| paired card-policy table | `results/rl_simple/json/paired_test100.json` |
| card A/B (greedy vs search) | `results/rl_simple/json/ab_card_test100.json`, `ab_card_val40.json` |
| joint ablation | `results/rl_simple/json/joint_probe_best.json`, `joint_probe_bc.json` |
| shop knobs | `results/rl_simple/json/shop_probe.json` |
| shop BC/PPO runs | `results/rl_simple/json/shop_sb3*/report.json` |
| shop 100-seed evals | `eval_baseline100.json`, `eval_handoff100.json` |
| learned vs scripted shop | `results/rl_simple/json/pair_eval150.json` |
| deck comparisons | `results/rl_simple/json/deck_*.json` |
| native calibration | `results/rl_simple/json/native_calibration_*.json` |
| native 20M run | `results/rl_simple/json/native_ppo20m/history.json` + log |
| 400-seed ceiling probe | `code/winning_snapshot/probe_ceiling.py`, `code/rl_upgrade/README.md` |
| 1000-seed factored PPO | `results/csv/seed_results_simple_white_1000.csv` |
| step-by-step traces | `results/traces/trace_WST_0055.txt`, `trace_WST_0687.txt` |
| simulator + speed checks | `code/rl_upgrade/rl_upgrade/checks.py`, `code/rl_upgrade/README.md` |
