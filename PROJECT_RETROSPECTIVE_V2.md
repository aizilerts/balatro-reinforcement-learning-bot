# Balatro RL Shop Agent (V2 / V2.5) — Engineering Retrospective

**Repository:** `112326_att` | **Simulator:** `jackdaw 0.2.3` (`b_red`, White Stake `stake=1`) | **Status:** Paused after `shop_v2_20m` (20M cumulative V2/V2.5 steps)

> **Historical Note:** Pre-V2 development records remain preserved untouched in [FINDINGS.md](file:///D:/Github/balatro2_test/112326_att/FINDINGS.md) and [RESULTS.md](file:///D:/Github/balatro2_test/112326_att/RESULTS.md). Every metric, symbol, tensor dimension, hyperparameter, bug root cause, and benchmark result in this document is verified directly against source files, `.npz`/`.json.gz` artifacts, serialized `.zip` checkpoints, and unit test outputs on disk. Unlogged historical parameters (primarily from pre-V2 runs whose artifact directories were pruned) are explicitly marked **not logged**.

---

## 1. Executive Overview & The Arc of the Project

### 1.1 Problem Formulation
The target task is full-run **Red Deck (`b_red`), White Stake (`stake=1`)** Balatro simulation in `jackdaw 0.2.3`, evaluated identically on a fixed, disjoint 300-seed held-out test suite (`TEST_0000`–`TEST_0299` via [evaluate.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/evaluate.py)). An episode win is defined by [is_run_win](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/sim.py) (`bosses_cleared >= 8`, normally completed at `round == 24`). All V2/V2.5 experiments isolate **macro/economy/shop/blind-skip/pack decision-making** inside `BalatroShopEnvV2`, delegating in-blind hand selection and discarding to a deterministic tactical player (`GreedyScorePlayer`) while leaving joint hand+shop RL (originally envisioned as PR 4 in [PLAN_V2.md](file:///D:/Github/balatro2_test/112326_att/PLAN_V2.md)) deferred.

### 1.2 Why Every Pre-V2 Effort Stalled at 0% Wins
Before the V2 architecture, the project established strong deterministic baselines (`HeuristicShopper + GreedyScorePlayer` reaching **3.853** mean ante in `RESULTS.md`, and `3.947 ± 0.080` across the expanded 300 `TEST_SEEDS`, **0/300 wins**) and diagnosed why multiple early RL attempts failed:
1. **Shopper Blindness (`ShopFeatures`):** V1 observations lacked per-card shop/pack/consumable/voucher/boss identity embeddings and omitted conditional/scaling joker internals, so the shopper had virtually no visibility beyond flat stats.
2. **Scale & KL-Anchor Trap:** Early SB3 shop runs (`shop_sb3` at `3.66/3.46/3.59`, `shop_long600k` at 600k steps), factored/native PPO (`ppo_factored` at `3.80`, `native_ppo20m` at `1.92`), and joint training (`joint_s0`, `joint_probe` at `3.58/4.02/3.42`) ran with small vectorization (`2` envs) or tight BC-KL anchors that kept policies tethered near the 0%-win heuristic.
3. **Value Poisoning in Search (`Search+V` vs `Search no-V`):** Learned value heads regressed lookahead hand play from `4.143` (Search without V) to `3.50` (`Search+V` in `FINDINGS.md`).
4. **Hand Play Was Not the Bottleneck:** Paired ceiling probes comparing `SearchPlayer` against `GreedyScorePlayer` under heuristic shopping showed only **+0.11** mean ante (`3.82` vs `3.71`, `0/100` wins for both) in the V2 autopsy ([autopsy_v2_clean.json](file:///D:/Github/balatro2_test/112326_att/rl_simple/runs/shop_v2_1m/autopsy_v2_clean.json)) and **+0.31** mean ante (`4.39` vs `4.08`, `1/100` win each, `0` delta wins) in the 2M autopsy ([autopsy_2m.json](file:///D:/Github/balatro2_test/112326_att/rl_simple/runs/shop_v2_2m/autopsy_2m.json)). Runs were dying to weak late-game scaling, `~1.0x` ×Mult boards, Joker Gridlock at 5/5 slots, and passive `$42+` hoarding in Ante 6+.

### 1.3 Milestone Progression (`0% -> 12.0%` Solo, `16.0%` Union)

| Milestone | Stage Steps | Cumulative V2 Steps | Hand Policy | Untouched 300 `TEST_SEEDS` Mean Ante ± SE | Ante 8 Reached | Wins / 300 | Win Rate (Wilson 95% CI) | Δ Ante vs Legacy Baseline |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Legacy Baseline (`Heuristic + Greedy`) | — | — | Greedy (`tactical=False`) | `3.947 ± 0.080` | 0 | **0 / 300** | 0.0% `[0.0%, 1.3%]` | `0.000` |
| `shop_v2_1m` (`last.zip`) | 1.0M | 1.0M | Greedy (`tactical=False`) | `3.823 ± 0.087` | 1 | **1 / 300** | 0.3% `[0.1%, 1.9%]` | `-0.037` *(paired vs 3.860)* |
| `shop_v2_replace_check` (`last.zip`) | 0.2M | 1.2M* | Greedy (`tactical=False`) | `3.673 ± 0.087` | 2 | **0 / 300** | 0.0% `[0.0%, 1.3%]` | `-0.257` *(paired vs 3.930)* |
| `shop_v2_2m` (`last.zip`, fresh BC/PPO) | 2.0M | 2.0M | Greedy (`tactical=False`) | `4.333 ± 0.093` | 8 | **4 / 300** | 1.3% `[0.5%, 3.4%]` | `+0.387 ± 0.088` |
| Tactical Greedy Baseline (V2 @ 5M/10M) | — | — | Greedy (`tactical=True`) | `4.393` – `4.400` | 1–2 | **1 / 300** | 0.3% | `+0.447` – `+0.453` |
| `shop_v2_5m` (`best.zip` = `last.zip`) | 3.0M | 5.0M | Greedy (`tactical=True`) | `4.933 ± 0.092` | 17 | **7 / 300** | 2.3% `[1.1%, 4.7%]` | `+0.987 ± 0.103` |
| `shop_v2_10m` (`last.zip`) | 5.0M | 10.0M | Greedy (`tactical=True`) | `5.377 ± 0.104` | 37 | **23 / 300** | 7.7% `[5.2%, 11.2%]` | `+1.430 ± 0.118` |
| `shop_v2_10m` (`last.zip` + V2.5 Tactical) | — | 10.0M | Tactical V2.5 | `5.500 ± 0.102` | 32 | **25 / 300** | 8.3% `[5.7%, 12.0%]` | `+1.553 ± 0.112` |
| Tactical Greedy Baseline (V2.5) | — | — | Tactical V2.5 | `4.480 ± 0.073` | 4 | **0 / 300** | 0.0% `[0.0%, 1.3%]` | `+0.533 ± 0.088` |
| `shop_v2_20m` (`best.zip` @ 9.0M) | 9.0M | 19.0M | Tactical V2.5 | **`5.640 ± 0.110`** | **52**† | **36 / 300** | **12.0%** `[8.8%, 16.2%]` | **`+1.693 ± 0.122`** |
| `shop_v2_20m` (`last.zip` @ 10.0M) | 10.0M | 20.0M | Tactical V2.5 | `5.563 ± 0.107` | 47 | **36 / 300** | **12.0%** `[8.8%, 16.2%]` | `+1.617 ± 0.119` |
| `shop_v2_20m` (`best` ∪ `last` union) | — | — | Tactical V2.5 | — | — | **48 / 300** | **16.0%** | `24 both, 12 best-only, 12 last-only` |

*\*`shop_v2_replace_check` was an aborted 200k warm-start diagnostic from `shop_v2_1m`; `shop_v2_2m` restarted fresh from elite BC (`0 -> 2M`) and anchored the unbroken `2M -> 5M -> 10M -> 20M` lineage.*
*†Plus 2 winning runs (`TEST_0111`, `TEST_0293`) where `-1 Ante` vouchers (`Hieroglyph`/`Petroglyph`) ended round 24 with `ante == 7, won == True`, making 54 total Ante-8 boss appearances.*

### 1.4 Six Inflection Points That Unblocked Progress
1. **Rich Transformer + ID Observation & Clean Data (`PLAN_V2` PR 1–3):** Replaced the blind vector with a 380-dim Transformer/ID representation (`ShopFeaturesV2`), added deterministic 38-rule Tarot targeting (`tarot_targeter.py`), and generated diverse trajectories across 7 archetype shoppers.
2. **The `MappingProxyType` Fix ([joker_value.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/joker_value.py)):** Discovered that `jackdaw 0.2.3` exposes `card.ability` as `types.MappingProxyType` rather than `dict`. Every conditional and scaling ×Mult joker (`j_card_sharp`, `j_duo`, `j_trio`, `j_photograph`, `j_blackboard`, `j_cavendish`, `j_baseball`, `j_ramen`, etc. — verified on 142/142 inspected jokers) was silently failing `isinstance(ab, dict)` and appearing as `xMult = 1.0`.
3. **Atomic Joker Replacement & Pack Selling ([shop_gym_v2.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/shop_gym_v2.py)):** Eliminated the fragile two-step `SellJoker -> BuyCard` sequence (whose entropy collapsed at 5/5 slots) by adding single-step `A_REPLACE_SHOP` (`53..62`) and `A_REPLACE_PACK` (`63..67`) plus `SellCard` during `pack_opening`.
4. **Reward-Cliff Smoothing & Fresh Elite BC (`shop_v2_2m`):** Replaced the `1,280:1` ratio (`0.0078125` Ante-1 blind vs `+10.0` `win_bonus`) that crashed critic explained variance to `-0.076` during warm-starting, and re-trained fresh with 1,404 atomic-replace demonstrations.
5. **Pure On-Policy Continuation at Scale (`5M -> 10M`):** Dropping `p_archive` to `0.0` and training purely on-policy across 10,000–40,000 disjoint worker seeds jumped wins from `4/300 -> 7/300 -> 23/300`, generating 4,122 organic Ante-8 wins during `5M -> 10M` rollouts.
6. **V2.5 Zero-Init Expansion & Deterministic Tactical Upgrades (`10M -> 20M`):** Added clone-based Verdant Leaf (`bl_final_leaf`) solving, free kicker-digging on non-clearing weak hands, and 42 zero-initialized observation columns (`OBS_DIM_V2 = 422`) encoding live board headroom, Standard Pack seals/enhancements, and Ante-8 Violet Vessel urgency, reaching **36/300 (12.0%)** solo and **48/300 (16.0%)** across `best` ∪ `last`.

---

## 2. Chronological Timeline of All Files Created & Modified

### 2.1 Git Commit History (Early Exploration, Nov 9–13, 2026)
From `git log --stat`:

| Commit | Date (PST) | Files Modified / Added | Summary |
| :--- | :--- | :--- | :--- |
| `d693d00` | 2026-11-09 10:21 | `balatro_logger.py` (578), `demo_logger.py` (15), `explore_data.py` (182), `explore_game.py` (144), `greedy.py` (42), `test_agents.py` (38), `jackdaw-0.2.3-cp312-abi3-win_amd64.whl` | Initial `jackdaw 0.2.3` exploration, state logging, and test harness |
| `30602ad` | 2026-11-09 10:25 | `test_agents.py` | Refactored agent tests to `GreedyAgent` |
| `e606147` | 2026-11-09 10:50 | `greedy.py` (+80/-16) | Always-play blind loop |
| `1f9dd3f` | 2026-11-09 12:01 | `greedy.py` (+343/-59) | Implemented best-hand selection without joker bonuses |
| `e7ef172` | 2026-11-10 12:56 | `greedy_update.py` (1499) | Expanded greedy scoring and shop logic |
| `77a7ee0` | 2026-11-10 13:36 | `greedy_update.py` (+17/-14) | Flat joker bonus approximations for uncalculated run bonuses |
| `e034926` | 2026-11-10 19:00 | `greedy_engine.py` (684) | New modular `greedy_engine.py` |
| `ca1a4ea` | 2026-11-10 19:05 | `greedy_engine.py` (+51/-23) | Improved representative hand construction |
| `9a47b9a` | 2026-11-10 19:12 | `greedy_engine.py` (+20/-39) | Removed long-term economy jokers from pure greedy |
| `e17f35b` | 2026-11-10 20:12 | `greedy_engine.py` (+139/-115) | Random hand sampling replacing predetermined hands |
| `1543fe3` | 2026-11-10 20:44 | `greedy_engine.py` (+23/-5) | Fixed `SkipPack` breaking the action loop |
| `f5d201a` | 2026-11-10 23:17 | `greedy_engine.py` (+109/-65) | Random hand search with discards |
| `48e564a` | 2026-11-13 11:51 | `simple_engine.py` (659) | Simplified greedy baseline engine before `rl_upgrade/` |

### 2.2 Untracked `rl_upgrade/` and `rl_simple/` Buildout (Nov 18–28, 2026)
Across both untracked packages, the codebase totals **26,430 physical `.py` lines** (plus docs and shell scripts). Ordered chronologically by Windows filesystem `LastWriteTime` (UTC-8):

#### Era 1: `rl_upgrade/` Library & Search / Value Iteration (Nov 18–21, 2026)
| Timestamp (`LastWriteTime`) | File | Lines | Bytes | Status / Role |
| :--- | :--- | :---: | :---: | :--- |
| `11/18 20:48` | [rl_upgrade/\_\_init\_\_.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/__init__.py) | 17 | 889 | Package init |
| `11/18 20:48` | [rl_upgrade/runner.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/runner.py) | 196 | 5,779 | Fixed-player run driver |
| `11/18 21:11` | [rl_upgrade/tests/test_features_value.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/tests/test_features_value.py) | 102 | 3,232 | Feature/value calibration unit tests |
| `11/18 21:13` | [rl_upgrade/tests/test_harness.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/tests/test_harness.py) | 60 | 1,950 | Eval harness tests *(stale `len(TEST_SEEDS)==200` assert)* |
| `11/19 00:03` | [rl_upgrade/sweep_shopper.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/sweep_shopper.py) | 114 | 4,573 | Heuristic hyperparameter sweep *(Frozen V1)* |
| `11/19 11:41` | [rl_upgrade/tests/test_loop.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/tests/test_loop.py) | 217 | 7,951 | Self-play value loop unit tests |
| `11/19 11:43` | [rl_upgrade/tests/test_simulator.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/tests/test_simulator.py) | 166 | 5,762 | Fast-clone & shortlist simulator unit tests |
| `11/19 21:08` | [rl_upgrade/tests/test_shopper.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/tests/test_shopper.py) | 199 | 6,671 | V1 shopper unit tests |
| `11/20 00:18` | [rl_upgrade/features.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/features.py) | 271 | 9,319 | V1 131-float + joker ID encoding *(Frozen V1)* |
| `11/20 00:18` | [rl_upgrade/ppo.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/ppo.py) | 495 | 18,769 | Custom masked/factored PPO *(Frozen V1)* |
| `11/20 00:18` | [rl_upgrade/shopper.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/shopper.py) | 913 | 33,315 | **Active library:** `HeuristicShopper`, `TAG_VALUE`, `_joker_tier` |
| `11/20 00:18` | [rl_upgrade/loop.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/loop.py) | 815 | 32,724 | V1 self-play & archive ratchet loop *(Frozen V1)* |
| `11/20 00:19` | [rl_upgrade/value.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/value.py) | 747 | 28,942 | Transformer `ValueNet` for `SearchPlayer` *(Frozen V1)* |
| `11/20 00:19` | [rl_upgrade/synergy_value.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/synergy_value.py) | 314 | 11,633 | Synergy-aware value model helpers *(Frozen V1)* |
| `11/20 00:19` | [rl_upgrade/checks.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/checks.py) | 315 | 11,212 | Engine correctness & invariant checks |
| `11/20 12:31` | [rl_upgrade/tests/test_player.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/tests/test_player.py) | 228 | 9,027 | Player & Verdant Leaf unit tests |
| `11/20 15:12` | [rl_upgrade/tests/runtests.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/tests/runtests.py) | 77 | 2,607 | `rl_upgrade` test runner |
| `11/20 15:12` | [rl_upgrade/rl_upgrade/cli.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/cli.py) | 275 | 11,405 | V1 CLI entry point *(Frozen V1)* |
| `11/20 15:12` | [rl_upgrade/README.md](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/README.md) | 213 | 11,994 | V1 `rl_upgrade` architecture docs |
| `11/21 21:07` | [rl_upgrade/evaluate.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/evaluate.py) | 334 | 12,187 | **Active:** `TRAIN_SEEDS`, `VAL_SEEDS`, `TEST_SEEDS` (300), paired CI & report formatting |

#### Era 2: `rl_simple/` V1 — SB3 Shop, Hand Policy, Joint Policy & Native PPO (Nov 20–23, 2026)
| Timestamp | File | Lines | Bytes | Status / Role |
| :--- | :--- | :---: | :---: | :--- |
| `11/20 21:30` | [rl_simple/README.md](file:///D:/Github/balatro2_test/112326_att/rl_simple/README.md) | 169 | 8,356 | Pre-V2 SB3 wrapper overview |
| `11/20 22:14` | [rl_simple/shop_bc.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/shop_bc.py) | 510 | 18,690 | V1 greedy shop behavioral cloning *(Deprecated V1)* |
| `11/20 22:14` | [rl_simple/shop_gym.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/shop_gym.py) | 352 | 14,375 | V1 `BalatroShopEnv` *(Deprecated V1)* |
| `11/20 22:19` | [rl_simple/tests/test_shop_gym.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/tests/test_shop_gym.py) | 263 | 10,412 | V1 shop env unit tests |
| `11/20 22:34` | [rl_simple/analysis/bc_valgap.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/bc_valgap.py) | 58 | 3,173 | BC train vs VAL gap probe |
| `11/20 23:43` | [rl_simple/handoff.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/handoff.py) | 294 | 13,129 | V1 critic warmup + BC-KL anchor *(Deprecated V1)* |
| `11/21 21:36` | [rl_simple/train_shop_sb3.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/train_shop_sb3.py) | 752 | 31,897 | V1 `MaskablePPO` shop trainer *(Deprecated V1)* |
| `11/21 21:36` | [rl_simple/cli.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/cli.py) | 176 | 7,797 | V1 SB3 shop CLI *(Deprecated V1)* |
| `11/21 21:36` | [rl_simple/tests/test_eval_seeds.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/tests/test_eval_seeds.py) | 66 | 2,604 | Seed pool disjointness tests |
| `11/22 22:48` | [rl_simple/hand_candidates.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/hand_candidates.py) | 590 | 23,024 | Candidate hand/discard proposal generator *(Deferred PR 4)* |
| `11/22 22:48` | [rl_simple/train_hand_sb3.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/train_hand_sb3.py) | 609 | 25,733 | Hand-policy trainer *(Deferred PR 4)* |
| `11/22 22:48` | [rl_simple/tests/test_hand_gym.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/tests/test_hand_gym.py) | 337 | 12,877 | Hand gym unit tests |
| `11/23 01:39` | [rl_simple/tests/test_joint_gym.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/tests/test_joint_gym.py) | 161 | 5,908 | Joint gym unit tests |
| `11/23 01:40` | [rl_simple/train_joint_sb3.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/train_joint_sb3.py) | 442 | 18,330 | V1 joint trainer *(Deprecated V1)* |
| `11/23 11:39` | [rl_simple/joint_gym.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/joint_gym.py) | 377 | 13,792 | V1 dual-phase shop+hand gym *(Deprecated V1)* |
| `11/23 12:21` | [rl_simple/build_value.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/build_value.py) | 523 | 21,495 | Offline `ValueNet` builder *(Deprecated V1)* |
| `11/23 13:00` | [rl_simple/native/calibrate.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/native/calibrate.py) | 186 | 7,086 | Native PPO calibration script *(Deprecated V1)* |
| `11/23 13:38` | [rl_simple/native/train_flat.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/native/train_flat.py) | 150 | 5,824 | Native flat PPO loop *(Deprecated V1)* |
| `11/23 20:47` | [FINDINGS.md](file:///D:/Github/balatro2_test/112326_att/FINDINGS.md) | 289 | 15,421 | Historical pre-V2 findings *(preserved)* |
| `11/23 20:48` | [RESULTS.md](file:///D:/Github/balatro2_test/112326_att/RESULTS.md) | 305 | 13,985 | Historical pre-V2 benchmarks *(preserved)* |

*Pre-V2 analysis & orchestration scripts (also in `rl_simple/analysis/`):* `ab_card.py` (209L), `check_hand_set.py` (46L), `deck_compare.py` (133L), `diagnose_deaths.py` (160L), `joint_probe.py` (134L), `keep_awake.py` (74L), `pair_eval.py` (130L), `paired_test.py` (83L), `score_300.py` (187L), `score_hand.py` (94L), `score_sampled.py` (145L), `shop_probe.py` (81L), `teacher_ceiling.py` (89L), `test_eval.py` (62L), `plan.sh` (127L), `plan_hand1m.sh` (168L), `plan_hand1m_search.sh` (72L), `run_joint_long.sh` (46L), `run_shop_long.sh` (55L).

#### Era 3: `rl_simple/` V2 & V2.5 Architecture (Nov 23–28, 2026)
| LastWriteTime | File | Lines | Bytes | Role |
| :--- | :--- | :---: | :---: | :--- |
| `11/23 21:09` | [PLAN_V2.md](file:///D:/Github/balatro2_test/112326_att/PLAN_V2.md) | 122 | 7,777 | V2 4-PR architectural roadmap |
| `11/23 21:29` | [rl_simple/hand_gym.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/hand_gym.py) | 409 | 15,200 | Updated w/ PR 1 exact `optimize_joker_order` |
| `11/23 21:38` | [rl_simple/tarot_targeter.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/tarot_targeter.py) | 267 | 8,950 | **Active Core:** deterministic Tarot/Spectral targeter |
| `11/23 21:51` | [rl_simple/harvest.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/harvest.py) | 435 | 15,804 | Early stratified Ante 2–7 checkpoint harvester |
| `11/23 22:33` | [rl_simple/tests/runtests.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/tests/runtests.py) | 80 | 2,495 | **Active Tests:** `rl_simple` test suite runner |
| `11/23 22:36` | [rl_simple/bench_latency_v2.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/bench_latency_v2.py) | 111 | 3,474 | CPU latency profiler for V2/V2.5 obs & extractor |
| `11/23 23:21` | [rl_simple/archive.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/archive.py) | 212 | 7,920 | `CheckpointArchive` snapshot store & fast loader |
| `11/24 10:01` | [rl_simple/topup_archive.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/topup_archive.py) | 413 | 16,364 | Built `v2`/`v3`/`v4` balanced Ante 2–8 snapshot archives |
| `11/24 10:10` | [rl_simple/tests/test_archive_and_tarot.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/tests/test_archive_and_tarot.py) | 191 | 7,465 | Archive roundtrip & Tarot legality unit tests |
| `11/24 14:23` | [rl_simple/analysis/autopsy_v2.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/autopsy_v2.py) | 629 | 24,370 | 1M death autopsy & replay dumper |
| `11/24 15:14` | [rl_upgrade/joker_value.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/joker_value.py) | 228 | 9,252 | **Active Core:** `MappingProxyType`-safe `joker_stats` & `_KNOWN` |
| `11/24 15:41` | [rl_simple/bench_econ_xmult.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/bench_econ_xmult.py) | 80 | 2,830 | Benchmark of `EconXmultShopper` (`7th` archetype) |
| `11/24 15:44` | [rl_simple/harvest_v3.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/harvest_v3.py) | 175 | 7,129 | Targeted Ante 4–6 archive top-up |
| `11/24 22:45` | [rl_simple/archetype_shoppers.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/archetype_shoppers.py) | 903 | 33,216 | **Active Core:** 7 parameterized shoppers + `RandomParamShopper` |
| `11/25 09:36` | [rl_simple/analysis/autopsy_2m.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/autopsy_2m.py) | 647 | 26,135 | 2M Ante-7/8 autopsy + Search vs Greedy ceiling probe |
| `11/25 10:28` | [rl_simple/analysis/bench_tactical_gate.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/bench_tactical_gate.py) | 202 | 8,081 | 100-seed gate verifying Tactical Greedy (`+0.640` ante) |
| `11/25 23:44` | [rl_simple/analysis/step1_diag.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/step1_diag.py) | 173 | 6,511 | 5M VAL-gate `tactical_mode` mismatch & Ante-8 loss diag |
| `11/25 23:48` | [rl_simple/analysis/ante8_autopsy.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/ante8_autopsy.py) | 77 | 3,062 | Compact Ante-8 boss death summarizer |
| `11/26 00:00` | [rl_simple/analysis/step3_gate.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/step3_gate.py) | 85 | 3,445 | 5M -> 10M deterministic VAL verification gate |
| `11/26 14:54` | [rl_simple/analysis/autopsy_10m.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/autopsy_10m.py) | 209 | 8,179 | 10M Ante-8 win/loss autopsy |
| `11/26 15:17` | [rl_simple/shop_gym_v2.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/shop_gym_v2.py) | 710 | 26,103 | **Active Core:** 68-action `BalatroShopEnvV2` + `ReplaceJoker*` |
| `11/26 15:21` | [rl_upgrade/sim.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/sim.py) | 878 | 31,149 | **Active Core:** `Run`, `best_play`, `ShuffleSampler`, `boss_key` |
| `11/26 15:27` | [rl_upgrade/player.py](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/rl_upgrade/player.py) | 1,505 | 60,814 | **Active Core:** `GreedyScorePlayer` (`tactical_mode`), `SearchPlayer` |
| `11/26 15:30` | [rl_simple/analysis/verify_step1_tactical.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/verify_step1_tactical.py) | 124 | 5,471 | Verifies V2.5 Verdant Leaf clone solver & kicker-digging |
| `11/26 15:47` | [rl_simple/shop_features_v2.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/shop_features_v2.py) | 842 | 38,221 | **Active Core:** 422-dim V2.5 obs + Transformer `ShopObsExtractorV2` |
| `11/26 15:48` | [rl_simple/tests/test_v2_pipeline.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/tests/test_v2_pipeline.py) | 849 | 32,580 | **Active Tests:** V2/V2.5 integration, zero-init parity & tactical tests |
| `11/26 15:59` | [rl_simple/analysis/verify_val2_300.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/verify_val2_300.py) | 94 | 3,724 | 300-seed V2.5 Step-0 parity verification gate |
| `11/28 13:56` | [rl_simple/train_shop_v2.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/train_shop_v2.py) | 2,329 | 101,383 | **Active Core:** BC/Critic warmup, `SubprocVecEnv` PPO, gates & evals |
| `11/28 13:56` | [rl_simple/analysis/autopsy_20m.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/autopsy_20m.py) | 195 | 7,863 | 20M Ante-7/8 win & failure mode autopsy |
| `11/28 14:16` | [rl_simple/analysis/check_best.py](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/check_best.py) | 17 | 876 | Quick win overlap checker between 20M `best` & `last` |

---

## 3. In-Depth Code & Architecture Analysis

```
+--------------------------------------------------------------------------------------+
|                        SubprocVecEnv (8 workers, disjoint seed shards)               |
|  Worker i -> TRAIN_00000..39999 (40k pool)  |  p_archive (1.0->0 in 2M; 0.0 in 5-20M) |
+------------------------------------------+-------------------------------------------+
                                           | reset() -> Ante 1 or Archive Snapshot
                                           v
+--------------------------------------------------------------------------------------+
|                         BalatroShopEnvV2 (shop_gym_v2.py)                            |
|  Pauses ONLY at: blind_select, shop, pack_opening  |  68-dim Action Mask             |
|  Auto-advances playing hands via _ClearingPlayer (GreedyScorePlayer + tactical_mode) |
|    * Before blind: optimize_joker_order(best_play)                                   |
|    * bl_final_leaf: 1-ply clone solver checks selling each joker vs debuff clear     |
|    * Tactical play/discard: pace check, last-hand discard, Blue Seal / Gold /        |
|      Ride-the-Bus protection, free kicker-digging, _FARM_KEYS                        |
|  Returns dense blind-clear + win_bonus reward                                        |
+------------------------------------------+-------------------------------------------+
                                           |
                                           v  obs (422 floats: 346 base + 34 IDs + 42 V2.5)
+--------------------------------------------------------------------------------------+
|                  ShopObsExtractorV2 (220,814 params x 2 = 549,345 total)             |
|  [Disjoint pi & vf extractors: share_features_extractor=False]                       |
|                                                                                      |
|   obs[0..345] + obs[380..421] (388 numeric) ------> MLP(388 -> 128 -> 128) --+       |
|   obs[346..368] (23 slots) x item_emb(320,16)                                |       |
|     + card numeric feats --> proj(->64) --> 2-layer TransformerEncoder       |       |
|     (d=64, 2 heads, ff=128) --> MeanPool ------------------------------------+--> concat(298)
|   obs[369..372] (4 vouchers x 6) --------------------------------------------+--> out_proj(256)
|   obs[373..376] (4 cons) + tag(377) + boss(378) + best_hand(379) ------------+       |
+------------------------------------------+-------------------------------------------+
                                           | 256-dim latent
                  +------------------------+------------------------+
                  v                                                 v
     Policy Head MLP [128,128]                         Value Head MLP [128,128]
     -> 68 masked logits (action_net)                  -> scalar V(s) (value_net)
```

### 3.1 Simulator, Fast Cloning, & Hand Play (`sim.py`, `player.py`, `joker_value.py`)
- **Engine Bridge & Win Condition (`sim.py`):** `Run` wraps `jackdaw.core.game.Game` with incremental `deck_counts`, combinatorial `shortlist_combos` + `best_play` scoring, `boss_key()`, and `snapshot()` / `Run.from_snapshot()`. `is_run_win(run)` returns `True` once `_bosses_cleared >= 8`. Pre-V2 microbenchmarks (`rl_upgrade/README.md`) measured `Run.clone()` at `1.5 us`, `step()` at `6.3 us`, `preview_play()` at `11.6 us` vs `jackdaw`'s slower raw `Game.deck` path (`~740 us`).
- **`MappingProxyType` Fix (`joker_value.py`):** In `jackdaw 0.2.3`, `card.ability` is exposed as `types.MappingProxyType`. Updating `joker_stats()` from `isinstance(ab, dict)` to `isinstance(ab, (dict, Mapping))` along with `_KNOWN`, `SCALING`, and `UTILITY` tables unlocked accurate `(x_mult, mult, chips)` extraction for all ×Mult and scaling jokers (verified on **142 unique jokers** in `harvest_archive_v4.json.gz`).
- **Tactical Hand-Play Upgrades (`GreedyScorePlayer(tactical_mode=True)` in `player.py`):** Kept strictly opt-in (`tactical_mode=False` default preserves all legacy baselines and V1 tests). When `tactical_mode=True`:
  1. **Joker Positioning (`optimize_joker_order`):** Permutes leftmost/rightmost order around Blueprint/Brainstorm/×Mult positional interactions when `has_positional_or_xmult(game.jokers)` triggers (also wired into `hand_gym.py`).
  2. **Pace-Aware & Last-Hand Discarding:** Plays immediately if `best.score >= remaining`; otherwise uses remaining discards when `hands_left <= 1` or `best.score < remaining / max(1, hands_left)` (replacing legacy `0.5 * remaining`).
  3. **Card Preservation (`_select_tactical_keep` & `choose_tactical_discard_indices`):** Shields Blue Seals (`c_blue` seal), Gold cards, Steel cards in hand, and non-face cards while holding `j_ride_the_bus` (avoiding accidental face-card triggers).
  4. **Farming Support (`_FARM_KEYS`):** Deliberately feeds scaling/economy triggers when safe (`j_dna`, `j_green_joker`, `j_ride_the_bus`, `j_wee`, `j_runner`, `j_spare_trousers`, `j_square`, etc.).
  5. **V2.5 Clone-Based Verdant Leaf (`bl_final_leaf`) Solver (`_select_leaf_victim`):** Rather than static weakest-victim ranking, clones the live `Run` and evaluates each non-Eternal owned joker sale followed by `best_play`, picking the sacrificial joker that clears or maximizes blind damage once debuffs lift.
  6. **V2.5 Free Kicker-Digging (`_augment_with_kickers`):** When a weak 1–4 card hand (`High Card`, `Pair`, `Two Pair`, `Three of a Kind`) fails to clear on the last desperation play or safe throwaway, pads unused play slots (up to 5 cards) with unwanted low-value cards to cycle deeper through the deck for free without burning a discard.
- **Why `SearchPlayer(samples=8, budget=32)` Regressed Against Trained Shoppers:** Lookahead search evaluates random shuffle rollouts assuming myopic play value, ignores several Shop RL board synergies and farm mechanics, and scored consistently worse than `GreedyScorePlayer(tactical_mode=True)` at every milestone (`4.427` vs `4.933` at 5M; `4.717` vs `5.377` at 10M; `4.620` [8 wins] vs `5.640` [36 wins] at 20M).

### 3.2 Observation Space & Transformer Extractor (`shop_features_v2.py`)
`OBS_DIM_V2 = 422` splits into **346 base numeric floats** (`0..345`), **34 discrete integer IDs** (`346..379`), and **42 V2.5 appended numeric floats** (`380..421`, total numeric = `NUM_NUMERIC_V25 = 388`):

| Slice | Indices | Count | Sub-structure |
| :--- | :--- | :---: | :--- |
| Global Run & Econ | `0..23` | `NUM_GLOBAL = 24` | Ante, round, dollars, interest cap, hands/discards, blind target, joker slots |
| Hand Levels | `24..35` | `NUM_HAND_LEVELS = 12` | Levels of the 12 poker hands (`High Card` .. `Flush Five`) |
| Deck Histogram | `36..52` | `NUM_DECK_HIST = 17` | 13 rank counts + 4 suit counts |
| Owned Jokers | `53..132` | `8 x 10 = 80` | Up to 8 joker slots (`xMult`, `+Mult`, `+Chips`, sell value, edition, Eternal/Perishable/Rental) |
| Shop Items | `133..222` | `10 x 9 = 90` | Up to 10 shop slots (type flags, stats, cost, affordability) |
| Boosters | `223..262` | `5 x 8 = 40` | Up to 5 booster slots (pack family: Arcana, Celestial, Standard, Buffoon, Spectral; cost; choices) |
| Vouchers | `263..274` | `4 x 3 = 12` | Up to 4 voucher slots |
| Consumables | `275..294` | `4 x 5 = 20` | Up to 4 consumable slots |
| Pack Cards | `295..339` | `5 x 9 = 45` | Up to 5 opened pack cards |
| Tag & Boss Context | `340..345` | `NUM_TAG_BOSS = 6` | Skip tag value/properties and upcoming blind flags |
| Discrete Item IDs | `346..368` | `23` | Unified item vocab (`NUM_UNIFIED_ITEM_IDS = 320`): 8 owned (`346..353`) + 10 shop (`354..363`) + 5 pack (`364..368`) |
| Voucher / Cons / Meta IDs | `369..379` | `11` | 4 voucher (`NUM_VOUCHER_IDS = 45`), 4 consumable (`373..376`), skip tag (`377`, `40`), boss (`378`, `40`), best hand (`379`, `16`) |
| **V2.5 Score Headroom** | `380..389` | `NUM_SCORE_HEADROOM = 10` | `log1p(last_best)/14`, `log1p(last_chips_per_hand)/14`, `min(last_best/next_target,4)/4`, `min((last_best*hands_left)/next_target,4)/4`, `min((last_best*hands_left)/100k,4)/4`, `min(last_hands,6)/6`, `blue_seal_cnt/8`, `steel_cnt/12`, `glass_cnt/12`, `gold_cnt/12` |
| **V2.5 Standard Pack** | `390..419` | `NUM_STD_PACK_COLS = 30` | `5 slots x 6`: `[is_blue_seal, is_purple_seal, is_red_or_gold_seal, is_gold_or_steel, is_glass_or_lucky, rank_val/14]` |
| **V2.5 Ante-8 Urgency** | `420..421` | `NUM_ANTE8_URGENCY = 2` | `obs[420] = 1.0 if int(run.ante) == 8 else 0.0`; `obs[421] = 1.0 if boss_k == "bl_final_vessel" else 0.0` *(Violet Vessel 300k flag)* |

- **Neural Network (`ShopObsExtractorV2`):** Embeds discrete item tokens (`Embedding(320, 16)`), concatenates per-slot numeric attributes for all 23 item slots (`owned: 26->64`, `shop: 25->64`, `pack: 25->64`), passes the `[batch, 23, 64]` sequence through a **2-layer TransformerEncoder** (`d_model=64, nhead=2, dim_feedforward=128, dropout=0.0`), mean-pools to `64` dims, concatenates `MLP(388->128->128)` + voucher embeddings (`24`) + consumables (`64`) + tag/boss/best-hand (`18`), and projects `298 -> 256` ReLU. Parameter count is **215,438** (V2 `obs=380`) / **220,814** (V2.5 `obs=422`) per extractor, or **549,345** total `MaskableActorCriticPolicy` parameters with `share_features_extractor=False` and `net_arch={'pi': [128, 128], 'vf': [128, 128]}`.
- **Zero-Init Surgery (`expand_and_load_v25`):** Loads a 380-dim V2 checkpoint into the 422-dim V2.5 policy by copying columns `0..345` of `numeric_mlp.0.weight` identically and zero-initializing columns `346..387` (`obs[380..421]`). Step-0 logit parity is mathematically exact (`test_zero_init_v25_exact_parity` passes in `1.3s`, and `verify_val2_300.py` confirmed exact seed-by-seed match prior to launching 20M).
- **CPU Latency (`bench_latency_v2.py` on `obs_dim=422`, single-threaded PyTorch):** `ShopFeaturesV2.encode()` Mean `0.5224 ms` (Median `0.3480 ms`, P95 `0.7265 ms`); `ShopObsExtractorV2.forward(batch=1)` Mean `0.7134 ms` (Median `0.6376 ms`); `ShopObsExtractorV2.forward(batch=32)` Mean `2.9173 ms` (Median `2.4707 ms`).

### 3.3 Action Space & Tarot Targeting (`shop_gym_v2.py`, `tarot_targeter.py`)
`BalatroShopEnvV2` exposes **`ACTION_DIM_V2 = 68`** discrete masked actions across `blind_select`, `shop`, and `pack_opening`:

| Action Index | Constant | Count | Engine Action / Semantics |
| :--- | :--- | :---: | :--- |
| `0..9` | `A_BUY` | 10 | `BuyCard(shop_index=i)` into open slot |
| `10..17` | `A_SELL_JOKER` | 8 | `SellCard(area='jokers', card_index=i)` *(in `shop` AND `pack_opening`)* |
| `18..22` | `A_OPEN` | 5 | `OpenBooster(card_index=i)` |
| `23..27` | `A_PICK` | 5 | `SelectPackCard(card_index=i)` *(or tarot-targeted pick via `tarot_action_for_pack`)* |
| `28` | `A_REROLL` | 1 | `Reroll()` |
| `29` | `A_CONTINUE` | 1 | `SelectBlind()` *(if `blind_select`)* or `NextRound()` *(if `shop`)* |
| `30` | `A_SKIP` | 1 | `SkipBlind()` *(if `blind_select`)* or `SkipPack()` *(if `pack_opening`)* |
| `31..34` | `A_VOUCHER` | 4 | `RedeemVoucher(voucher_index=i)` |
| `35..38` | `A_USE` | 4 | `UseConsumable(card_index=i)` |
| `39..42` | `A_SELL_CONS` | 4 | `SellCard(area='consumables', card_index=i)` |
| `43..52` | `A_BUY_AND_USE` | 10 | `BuyCard` + immediate `UseConsumable` *(when slots full or immediate planet/tarot)* |
| `53..62` | `A_REPLACE_SHOP` | 10 | **Atomic 1-step:** sells weakest non-Eternal joker (`select_replace_victim`) & buys `shop[i]` |
| `63..67` | `A_REPLACE_PACK` | 5 | **Atomic 1-step:** sells weakest non-Eternal joker & picks joker `pack[i]` |

- **`select_replace_victim` Tiers `0..5`:** Ranks owned jokers (excluding `Eternal` and negative-edition jokers that don't consume a slot) across priority tiers so replaceable flat/stale jokers are sacrificed before scaling counters (`SCALING`), economy engines (`ECON`), Blueprint/Brainstorm, or `xMult > 1.0`.
- **Deterministic Tarot Targeter (`tarot_targeter.py`):** Maps **38 card keys** without bloating the RL action space: 7 `NO_TARGET_TAROTS`, 12 `NO_TARGET_SPECTRALS`, 11 `ONE_TARGET_CARDS` (`c_deja_vu`, `c_justice`, `c_tower`, `c_lovers`, `c_medium`, `c_talisman`, `c_devil`, `c_chariot`, `c_cryptid`, `c_aura`, `c_trance`), 4 `TWO_TARGET_ENHANCE` (both `c_hierophant` and `c_heirophant` typo guard), and 4 `SUIT_CHANGERS`. Targets highest-value/most-played rank or dominant suit safely under engine legality rules.

### 3.4 Data Pipeline, `CheckpointArchive`, & Training Architecture (`archetype_shoppers.py`, `archive.py`, `train_shop_v2.py`)
- **7 Diverse Archetypes (`archetype_shoppers.py`):** `HeuristicShopper`, `ScalingShopper`, `PlanetMaxShopper`, `EconShopper`, `TarotEnhanceShopper`, `RandomParamShopper`, and `EconXmultShopper`. Used both for BC trajectory diversity (`collect_diverse_dataset`) and late-ante `CheckpointArchive` harvesting.
- **Stratified OOD Probe ([ood_report.json](file:///D:/Github/balatro2_test/112326_att/rl_simple/runs/harvest_pr1/ood_report.json)):** Harvested **17,779** Ante 2–7 states across 6 archetypes (`heuristic`: 4,406; `tarot_enhance`: 4,560; `scaling_first`: 4,050; `planet_max`: 2,939; `random_param`: 989; `econ_interest`: 835) to verify frozen policy vs search generalization before scaling shop RL.
- **Snapshot Archives ([rl_simple/runs/harvest_pr1/](file:///D:/Github/balatro2_test/112326_att/rl_simple/runs/harvest_pr1)):** Built from `157` (`harvest_archive.json.gz`) -> `167` (`train`) -> `2,935` (`v2`, heavy A7=1,163 / A8=622) -> `3,329` (`v3`) -> `4,454` (`v4`: `a2=796, a3=672, a4=770, a5=325, a6=92, a7=1,177, a8=622`, `19.27 MB`).
- **Two-Stage V2 Training Loop (`train_shop_v2.py`):**
  - *Stage 3A (Fresh Start):* Top-K episode filtering (`elite_soft_bc`, label smoothing `0.08`, entropy floor target `0.55` via temperature scaling, AdamW lr `3e-4`) followed by `offline_critic_pretrain` on Monte Carlo discounted returns (`gamma=0.998`), or direct weight transfer via `expand_and_load_v25`.
  - *Stage 3B (`SubprocVecEnv` `MaskablePPO`):* 8 asynchronous worker processes running on strictly disjoint `TRAIN` seed shards (`use_40k_seeds=True`), linear LR decay, `ActorWarmupCallback` freezing actor gradients for the first N rollouts (`4` rollouts = `4,096` steps in `5M`–`20M`) so the newly loaded critic calibrates before nudging policy weights, optional `ArchiveAnnealCallback`, `EntCoefCallback`, and `ShopV2GateCallback` saving `best.zip` and `last.zip`.

---

## 4. Complete Run-by-Run Experimental Log

### 4.1 Pre-V2 Archived Baselines & Experiments
*Source directories under `rl_simple/runs/` were removed prior to V2; summary benchmarks come directly from [FINDINGS.md](file:///D:/Github/balatro2_test/112326_att/FINDINGS.md), [RESULTS.md](file:///D:/Github/balatro2_test/112326_att/RESULTS.md), and the shell scripts in `rl_simple/analysis/` (detailed per-step traces not logged on disk).*

| Experiment / Baseline | Configuration Summary | Key Observed Metric | Notes / Failure Mode |
| :--- | :--- | :--- | :--- |
| Scripted Greedy (`HeuristicShopper + GreedyScorePlayer`) | Legacy heuristic rules | **`3.853`** mean ante (`0%` wins) | Baseline ceiling prior to V2 |
| `SearchPlayer` (`Search` w/o V vs `Search+V`) | 1-ply lookahead over deck permutations | **`4.143`** (`Search no-V`) / **`3.50`** (`Search+V`) | Learned V poisoned play selection (`-0.643` ante) |
| BC Hand Policy (`train_hand_sb3.py`) | Imitation on Greedy/Search hands | `98.57%` / `99.21%` match (`0.352 nats`) | High BC fidelity; RL fine-tuning could not beat greedy scaling |
| `shop_sb3` / `shop_long600k` ([run_shop_long.sh](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/run_shop_long.sh)) | 40k–600k steps, V1 `ShopFeatures`, `ent=0.02`, `kl_frac=0.1` | `shop_sb3` **`3.66` / `3.46` / `3.59`** *(per-seed SE/long not logged)* | Blind V1 features + heuristic KL anchor prevented escape |
| `joint_probe` / `joint_s0` ([run_joint_long.sh](file:///D:/Github/balatro2_test/112326_att/rl_simple/analysis/run_joint_long.sh)) | 500k steps joint card+shop (`bc=80`, `ent=0.01`) | `joint_probe` **`3.58` / `4.02` / `3.42`** *(500k `joint_s0` final not logged)* | Sparse credit assignment across ~40 hand + ~15 shop steps/ante |
| `ppo_factored` & `native_ppo20m` | Custom `rl_upgrade/ppo.py` & `native/train_flat.py` | **`3.80`** (`ppo_factored`) / **`1.92`** (`native_ppo20m`) | Flat/from-scratch PPO collapsed without factored ID attention & BC |

### 4.2 V2 & V2.5 Training Runs (`rl_simple/runs/shop_v2*`)
All 8 V2/V2.5 checkpoints were verified via `MaskablePPO.load(..., device="cpu")`, `report.json`, and `state.json`. Every run used **`n_envs=8`**, **`seed=42`**, **`n_epochs=4`**, **`gamma=0.998`**, **`gae_lambda=0.97`**, **`clip_range=0.2`**, **`vf_coef=0.5`**, **`max_grad_norm=0.5`**, and **`normalize_advantage=True`**.

| Run Dir | Date (`updated_at`) | Obs / Act | Init / Lineage | Steps (Stage) | Rollout / Batch | LR Start -> End | Ent Start -> End | `target_kl` / `share_fe` | `p_archive` / `win_bonus` | Tactical Mode | VAL Best (Wins) | Untouched `TEST_SEEDS` (Mean / Wins) | Fresh Train Wins | Elapsed (h) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `shop_v2` | `2026-11-24 00:06` | `380 / 53` | Fresh BC (`53,891` tr, 0 wins) | `100,008` | `1024 / 512` | `1.5e-4 -> 3e-5` | `? -> 0.005` | `0.03 / True` | old linear / *NL* | `False` | `3.30` (0/100) @ 50k | *not run* | 0 *(NL)* | `0.41h` |
| `shop_v2_fixed` | `2026-11-24 07:37` | `380 / 53` | Fresh BC (`54,035` tr, 433 elite) | `50,000` | `512 / 512` | `1.5e-4 -> 3e-5` | `? -> 0.006` | `0.03 / False` | old linear / *NL* | `False` | `3.57` (0/100) @ 0 | *not run* | 0 | `0.12h` |
| `shop_v2_1m` | `2026-11-24 13:59` | `380 / 53` | `shop_v2_fixed/bc.zip` + `66,382` tr | `1,000,000` | `512 / 512` | `1.5e-4 -> 2e-5` | `0.025 -> 0.008` | `0.03 / False` | `->0.0`† / `10.0` | `False` | `3.73` (0/100) @ 0 | `3.823 ± 0.087` (**1/300**) | 4 *(+983 arch)* | `2.68h` |
| `shop_v2_replace_check` | `2026-11-24 16:52` | `380 / 68` | Warm from `1m/last.zip` (`A_BUY->REP`) | `200,000` | `512 / 512` | `1.5e-4 -> 2e-5` | `0.025 -> 0.008` | `0.03 / False` | `->0.0`† / `10.0` | `False` | `3.72` (0/100) @ 0 | `3.673 ± 0.087` (**0/300**) | 2 *(+154 arch)* | `0.76h` |
| `shop_v2_2m` | `2026-11-25 04:50` | `380 / 68` | Fresh Elite BC (`105,036` tr, 1,533 ep) | `2,000,000` | `512 / 512` | `1.5e-4 -> 2e-5` | `0.020 -> 0.005` | `0.03 / False` | `->0.0` / smoothed | `False` | `4.06` (0/100) @ 1.8M | `4.333 ± 0.093` (**4/300**) | 208 *(+320 arch)* | `4.73h` |
| `shop_v2_5m` | `2026-11-25 20:30` | `380 / 68` | Cont. `shop_v2_2m/last.zip` | `3,000,000` *(5M)* | `1024 / 512` | `8e-5 -> 1.5e-5` | `0.015 -> 0.004` | `0.025 / False` | `0.0 / 6.0` | **`True`** *(VAL bug)* | `4.22` (1/100) @ 2.5M‡ | `4.933 ± 0.092` (**7/300**) | **1,078** | `7.49h` |
| `shop_v2_10m` | `2026-11-26 14:42` | `380 / 68` | Cont. `shop_v2_5m/last.zip` | `5,000,000` *(10M)* | `1024 / 512` | `6e-5 -> 1.2e-5` | `0.014 -> 0.005` | `0.025 / False` | `0.0 / 6.0` | `True` *(100 VAL)* | `5.35` (8/100) @ 2.75M | `5.377 ± 0.104` (**23/300**) | **4,122** | `14.09h` |
| **`shop_v2_20m`** | `2026-11-28 13:47` | **`422 / 68`** | Cont. `shop_v2_10m/last.zip` (`expand_v25`) | `10,000,000` *(20M)* | `1024 / 512` | `5e-5 -> 1.0e-5` | `0.012 -> 0.004` | `0.025 / False` | `0.0 / 6.0` | **V2.5** *(300 VAL)* | `5.590` (34/300) @ 9M§ | **`5.640 ± 0.110` (36/300)** | **13,033** | `45.57h` |

*Notes:* **NL** = `win_bonus` not logged in JSON for early runs; `.npz` inspection confirmed `shop_v2` & `shop_v2_fixed` `max_rew=0.4781` (0 wins), `shop_v2_1m` `max_rew=10.85` (`0.5*(ante/8)^2` + `10.0`), and `shop_v2_2m` dataset had `max_rew=5.25` (`0.25 + 0.75*(ante/8)` smoothed + `4.0` collector bonus, `sum=21.25` on wins) before `ShopV2Config.win_bonus=6.0` was fixed for 5M–20M. †In `shop_v2_1m` (`tr_arch` peaked at `153` in 400k–500k and fell to `36` by 1M) and `shop_v2_replace_check` (`tr_arch` dropped `52 -> 17` at 200k), `p_archive` annealed down across training. ‡In `shop_v2_5m`, periodic VAL evaluation omitted `tactical_mode=True` (`4.22` VAL vs `4.933` TEST); `best.zip` was saved at `2.5M` or `3.0M` (`best.zip` and `last.zip` scored identically `4.933 ± 0.092` on TEST). §In `shop_v2_20m`, Step `10.0M` scored higher VAL mean ante (`5.677 ± 0.103`, `a7=100, a8=43`), while `9.0M` kept `best.zip` under `(wins, mean_ante)` sorting (`34/300` vs `30/300` VAL wins). Total V2/V2.5 PPO compute: **`75.85 hours`** producing **`18,447`** fresh training wins.

### 4.3 Selected Final `TEST_SEEDS` (300 Seeds) Ablations & Paired Significance (`shop_v2_20m/test_report_300.json`)
| Evaluator | Mean Ante ± SE | A5 | A6 | A7 | A8 | Wins / 300 | Paired Δ Ante vs Legacy | Paired Δ Ante vs Tactical V2.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HeuristicShopper + Greedy(tactical=False)` | `3.947 ± 0.080` | 117 | 22 | 7 | 0 | `0 / 300` (0.0%) | `0.000` | — |
| `HeuristicShopper + Greedy(tactical=True)` *(V2.5)* | `4.480 ± 0.073` | 161 | 46 | 13 | 4 | `0 / 300` (0.0%) | `+0.533 ± 0.088` | `0.000` |
| `shop_v2_10m/last.zip` *(+ Tactical V2.5)* | `5.500 ± 0.102` | 227 | 146 | 82 | 32 | `25 / 300` (8.3%) | `+1.553 ± 0.112` | — |
| **`shop_v2_20m/best.zip` *(Step 9.0M)*** | **`5.640 ± 0.110`** | **233** | **155** | **92** | **52**† | **`36 / 300` (12.0%)** | **`+1.693 ± 0.122`** | **`+1.160 ± 0.109`** *(z=10.64, p=1.96e-26)* |
| `shop_v2_20m/last.zip` *(Step 10.0M)* | `5.563 ± 0.107` | 231 | 148 | 83 | 47 | **`36 / 300` (12.0%)** | `+1.617 ± 0.119` | `+1.083 ± 0.105` *(z=10.35, p=4.23e-25)* |
| `shop_v2_20m/best.zip + SearchPlayer(8,32)` | `4.620 ± 0.110` | 185 | 93 | 42 | 17 | `8 / 300` (2.7%) | `+0.673 ± 0.115` | — |

Paired gain of `shop_v2_20m/best.zip` directly over `shop_v2_10m/last.zip` evaluated under the **same** V2.5 tactical player (`5.640` vs `5.500`, `36` vs `25` wins): **`+0.140 ± 0.108` ante** (`z = 1.30`, `p = 0.194`), **+11 wins (+44% relative win increase)**. Combining `10m/last (V2.5)` ∪ `20m/best` ∪ `20m/last` yields **57 / 300 unique winning TEST seeds (19.0%)**.

---

## 5. Major Bugs Caught, Dead Ends, & Engineering Lessons Learned

1. **The `MappingProxyType` Silent Blindness (`joker_value.py`):**
   - *Symptom:* After `shop_v2_1m` stalled at `3.823` (`mean_xmult_at_death = 0.34–0.50` in `autopsy_v2_clean.json`), agents passed up `j_card_sharp`, `j_blackboard`, and scaling jokers in shops.
   - *Root Cause:* `jackdaw 0.2.3` stores `card.ability` as `types.MappingProxyType` rather than `dict`. Runtime inspection across **142** unique live jokers in `harvest_archive_v4.json.gz` confirmed that **`isinstance(ab, dict)` evaluated `False` on 100% (142/142) of them**, causing `joker_stats()` to fall back to `1.0` ×Mult for 28 conditional/scaling ×Mult jokers.
   - *Lesson:* Never type-check `isinstance(..., dict)` against compiled/immutable engine bindings; check `collections.abc.Mapping` and add direct runtime assertion tests (`test_xmult_visibility_for_conditional_jokers`).

2. **Shared Extractor Criticism & Warmup Bypass (`shop_v2` -> `shop_v2_fixed`):**
   - *Root Cause:* `share_features_extractor=True` forced `321,220`-param actor/critic interference in `shop_v2`, degrading `val` mean ante from `3.30` down to `3.15` within 100k steps. Switching to disjoint `pi`/`vf` extractors (`536,658` params) and properly calibrated critic pretraining (`ev = 0.975` at Step 0 in `1m`) stopped early policy degradation.

3. **Two-Step Joker Gridlock & Pack Deadlock (`shop_v2_1m` -> `shop_v2_replace_check`):**
   - *Symptom:* By Ante 4, `jokers_filled` hit `5.01` (`autopsy_v2_clean.json`), `mean_bankroll` ballooned to `$42.08` at Ante 6, and `rerolls_per_shop` stayed `0.07–0.15` because replacing a joker at 5/5 required selling first (`A_SELL_JOKER`) while `A_BUY` was masked out — a two-step cliff PPO collapsed away from (`sell=0` in 1M dataset). Buffoon/Judgement pack picks at 5/5 also locked out selling.
   - *Fix:* Atomic single-step `A_REPLACE_SHOP` (`53..62`) & `A_REPLACE_PACK` (`63..67`) plus legalizing `SellCard` in `pack_opening` (`ACTION_DIM_V2: 53 -> 68`).

4. **The `1,280:1` Win-Bonus Reward Cliff & Raw Head Copying (`shop_v2_replace_check`):**
   - *Symptom:* Warm-starting `1m -> replace_check` with `A_BUY` copied to `A_REPLACE_SHOP` caused reckless **10.3% Step-0 joker churn** (`replace_rate = 0.103`), `mean_xmult` plunged `1.35 -> 0.85`, and critic `EV` crashed to **`-0.0760`** at 200k as `p_archive` decayed!
   - *Root Cause:* `shop_v2_1m` combined `0.5 * (ante/8)^2` (`0.0078125` for Ante 1 Small Blind) with `+10.0` `win_bonus` (`10.85` terminal step = **`1,280:1`** ratio!). Once `p_archive` stopped injecting Ante-7/8 snapshots, massive win-return outliers (~`±5.4` advantage / `~29` MSE) drowned Ante 1–5 credit assignment (`±0.03`).
   - *Fix:* Smoothed reward progression (`[0.34375 -> 1.0, win=5.25]` in `2m` collection; `win_bonus=6.0` in 5M–20M) and restarted `shop_v2_2m` cleanly with zero-initialized new rows + **1,404** expert replace demonstrations (`rep_shop=1,075, rep_pack=329`).

5. **The Archive Replay Paradox (`p_archive > 0` vs `p_archive = 0.0`):**
   - Early intuition assumed bootstrapping from late-ante `CheckpointArchive` states (`p_archive` annealing `1.0 -> 0.0`) was necessary to teach Ante 7–8 win credit. In practice, archive sampling created severe off-distribution value non-stationarity whenever `p_archive` decayed and produced only `4` fresh training wins across `1M`. Setting **`p_archive = 0.0` pure on-policy** on 40k disjoint seeds in `5M -> 20M` kept value targets stationary and scaled fresh training wins monotonically: **`208` -> `1,078` -> `4,122` -> `13,033`**.

6. **VAL Gate Mismatch & 100-Seed Noisy Selection (`shop_v2_5m` & `shop_v2_10m`):**
   - In `shop_v2_5m`, the periodic VAL callback evaluated without `tactical_mode=True`, reporting stagnant VAL gates (`3.85–4.22`) while the checkpoint actually achieved **`4.933` (`7/300`)** under Tactical Greedy on TEST.
   - Even after fixing `tactical_mode=True`, `shop_v2_10m`'s 100-seed VAL ratchet saved `best.zip` at `2.75M` (`5.35`, `8/100` VAL -> **`16/300` TEST**), losing **-7 wins** relative to `last.zip` at `5.0M` (**`23/300` TEST**). Upgrading `shop_v2_20m` to **all 300 `VAL_SEEDS`** every 500k steps with `(wins, mean_ante)` selection cured checkpoint variance (`best.zip` and `last.zip` both scored `36/300`).

7. **Dead / Low-Utilization Features (`c_heirophant` vs Standard Pack Columns):**
   - `tarot_targeter.py` explicitly guards `TWO_TARGET_ENHANCE` with both `"c_hierophant"` and `"c_heirophant"`, preventing misspelled-key failures.
   - Conversely, 30 of the 42 V2.5 new columns encoding Standard Pack seals & enhancements (`obs[390..419]`) remained mostly unexploited: `std_pack_open_pct` rose from `1.21%` to **`3.98%`** (with `12` Blue Seals taken) at 2.0M, then decayed back to **`1.28%`** (`4` Blue Seals) by 10.0M because sparse unshaped PPO rarely discovered multi-ante compounding value from delayed Standard Pack Blue Seals.

---

## 6. Emergent Gameplay Analysis

### 6.1 Quantitative Behavior Trajectory Across 20 Million Steps
From `report.json` gate trajectories (`eval` metrics & training `action_stats`):

| Stage / Step | Ante 4+ Rerolls / Shop | Avg Exit Bankroll (`$`) | Replace Rate | Buy Rate | Pack Rate | Tarot Rate | Mean ×Mult @ Death | Fresh Wins / Eval Window |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1m` (`last` @ 1M) | `0.15` *(a6 autopsy)* | `$9.1` (`$42.1` @ A6) | `0.0%` | `19.1%` | `12.5%` | `14.9%` | `0.34–0.50` *(buggy)* | `1` *(100k window)* |
| `2m` (`0k` BC init) | `0.000` | `$6.5` *(at 100k)* | `0.62%` | `16.3%` | `15.1%` | `18.0%` | `0.90` | `0` |
| `2m` (`last` @ 2M) | `0.054` | `$11.1` | `3.50%` | `~18.5%` | `~12.5%` | `~15.0%` | `1.12` | `19` *(100k window)* |
| `5m` (`last` @ 5M) | `0.431` | `$14.5` | `3.63%` | `19.5%` | `11.9%` | `13.1%` | `1.16` | `116` *(250k window)* |
| `10m` (`last` @ 10M) | `0.625` | `$16.8` | `3.05%` | `18.4%` | `11.0%` | `11.4%` | `1.28` | `217` *(250k window)* |
| **`20m` (`best` @ 19M)** | **`0.723`** | **`$22.8`** *(TEST `$37.7` wins)* | **`3.13%`** | `19.4%` | `9.3%` | `9.7%` | **`1.32`** | **`820`** *(500k window)* |
| **`20m` (`last` @ 20M)** | **`0.742`** | **`$19.8`** *(TEST `$20.7` wins)* | **`2.82%`** | `18.7%` | `9.4%` | `9.7%` | `1.29` | **`811`** *(500k window)* |

Over 20M steps, the shopper transformed from passive coin-hoarding (`0.00` rerolls/shop in Ante 4+, `$6.5` avg exit cash, 0% replaces) to disciplined **$20–$25 interest-threshold economy**: holding ~`$20–$23` reserve while actively cycling shops (**0.742 rerolls/shop** at Ante 4+) and cutting Tarot/Pack over-buying (`18% -> 9.7%`, `15% -> 9.4%`) in favor of targeted scaling and multiplicative jokers.

### 6.2 Surprise Discovery: Asymmetric Weight Adoption in V2.5 Zero-Init Columns
Inspecting `numeric_mlp.0.weight` `(128, 388)` and downstream layers between `shop_v2_10m/last.zip` (`obs=380`) and `shop_v2_20m/last.zip` (`obs=422`) reveals **dramatic specialization between the critic (`vf`) and actor (`pi`)** *(Note: previously zero-initialized columns `346..387` correspond to `obs[380..421]`; baseline old columns `0..345` average ~`0.995` L2 norm)*:

- **Critic (`vf_features_extractor.numeric_mlp.0.weight`) Learned Strongly on Headroom & Boss Flags:**
  - Mean L2 norm across new columns `380..421`: **`0.1474`** (max **`0.7311`**, `14.7%` of old-column scale), driving a **`23.5%`** relative weight shift in `mlp_extractor.value_net.0.weight` (`||dW|| = 4.0556`).
  - Block means: **Ante-8 Urgency (2 cols) = `0.4981`**, **Score Headroom (10 cols) = `0.2720`**, **Standard Pack (30 cols) = `0.0825`**.
  - Top learned critic columns: **`obs[421]` (`bl_final_vessel` 300k flag) = `0.7311`**, **`obs[383]` (`last_best*hands/next_target`) = `0.4094`**, `obs[384]` = `0.3603`, `obs[386]` (`blue_seal_cnt`) = `0.3354`, `obs[382]` (`last_best/next_target`) = `0.3262`, `obs[389]` (`gold_cnt`) = `0.3175`, `obs[420]` (`ante==8`) = `0.2651`.
- **Actor (`pi_features_extractor.numeric_mlp.0.weight`) Adopted Selectively, Ignoring Standard Packs:**
  - Mean L2 norm across new columns `380..421`: **`0.0834`** (`max = 0.1628`).
  - Top actor columns: **`obs[382]` (`last_best/next_target`) = `0.1628`**, **`obs[420]` (`ante==8`) = `0.1505`**, `obs[384]` = `0.1351`, `obs[421]` (`bl_final_vessel`) = `0.1317`, `obs[385]` (`last_hands/6`) = `0.1252`.
  - Top updated `action_net.weight` output rows (`10M -> 20M`): **`A_VOUCHER[0]` (`31`, `||dW||=0.3188`)**, **`A_PICK[3]` (`26`, `0.3082`)**, **`A_SELL_JOKER[0]` (`10`, `0.2783`)**, **`A_BUY_AND_USE[1]` (`44`, `0.2635`)**, **`A_BUY[0]` (`0`, `0.2497`)**, **`A_REROLL` (`28`, `0.2097`)**.
- **Takeaway:** While Standard Pack features (`obs[390..419]`) stagnated (`0.076`–`0.082` L2) as `std_pack_open_pct` dropped back to `1.28%`, **Score Headroom + `bl_final_vessel` awareness directly reorganized both value estimation (`obs[421] = 0.731`) and late-ante Voucher/Sell/Buy urgency**.

### 6.3 Joker Meta & Playstyle Divergence (`best` vs `last` at 20M)
- **Top Jokers Across 36 Winning Runs (`20m/last` vs `20m/best` vs `10m`):**
  - Core Engine: `j_green_joker` (**24–25 / 36 wins**, `67–69%`, up from `15/23` at 10M), `j_abstract` (10–14), `j_ramen` (11–14), `j_blackboard` (10), `j_supernova` (8–10), `j_swashbuckler` (8), `j_cavendish` (7–8), `j_stuntman` (7), `j_blue_joker` (8 in `last`), `j_seeing_double` (5–6).
  - Top Hands in `20m/last` 36 Wins: `Full House` (8), `Two Pair` (8), `Three of a Kind` (6), `Pair` (5), `High Card` (5), `Flush` (2) — confirming high adaptability to High Card/Pair (`Green Joker + Supernova + Card Sharp + Stuntman`) as well as Multi-card ×Mult boards (`Blackboard / Ramen / Trio / Seeing Double`).
- **`20m/best` vs `20m/last` Complementarity:** Although both win **36/300**, only **24** winning seeds overlap (`12` `best`-only, `12` `last`-only -> **48/300** union). `best.zip` maintains a deeper bankroll (`$27.0` median / `$37.7` mean vs `$16.0` / `$20.7` in `last`) and achieved **0 Ante-8 Small/Big blind deaths** (`18/18` Ante-8 losses occurred on Finisher Bosses), whereas `last.zip` suffered 5 Ante-8 Small/Big deaths (`bl_big`: 4, `bl_small`: 1) but had **0 Verdant Leaf (`bl_final_leaf`) losses** (vs `3` in `best` and `3` in `10M`).
- **Hieroglyph / Petroglyph Edge Case:** Both `best` (`TEST_0111`, `TEST_0293`) and `last` (`TEST_0208`, `TEST_0229`, `TEST_0293`, `TEST_0299`) record valid wins terminating at **`ante == 7, round == 24`**, caused by `-1 Ante` vouchers leaving `run.ante` at 7 when `_bosses_cleared == 8` triggers victory.

### 6.4 Verbatim Replay Trace of a Winning Ante 1–8 Build
Logged verbatim in `autopsy_v2.json` (`replay_log`), demonstrating early scaling acquisition (`j_green_joker` + `j_constellation`), opportunistic `Bull + Egg` bankroll compounding to `$94`, and 3-slot joker cycling in Ante 3 to shed `j_banner` and stabilize the winning 5-joker core:

| Ante | Key Shop Actions (abbreviated from `replay_log`) | Jokers at Ante Exit | Exit Cash | Top Hand (Lvl) |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `Buy(0)`, `OpenBooster(0)`, `Buy(0)` | `j_green_joker`, `j_constellation` | `$6` | Straight Flush (`2`) |
| **2** | `Buy(0) x4`, `UseConsumable(0)`, `OpenBooster(0)` | `j_green_joker`, `j_constellation`, `j_bull`, `j_egg`, `j_banner` | `$3` | Pair (`2`) |
| **3** | `Sell(jokers[4]) -> Buy(0)` x3, `OpenBooster(0)` | `j_bull`, `j_egg`, `j_hallucination`, `j_green_joker`, `j_constellation` | `$23` | Pair (`2`) |
| **4** | `OpenBooster x3`, `UseConsumable x3` | `j_bull`, `j_egg`, `j_hallucination`, `j_green_joker`, `j_constellation` | **`$64`** | Straight Flush (`3`) |
| **5** | `Buy(1)`, `OpenBooster x4`, `BuyAndUse(0)` | `j_bull`, `j_egg`, `j_hallucination`, `j_green_joker`, `j_constellation` | `$71` | Straight Flush (`3`) |
| **6** | `Buy(0)`, `Use(1)`, `OpenBooster x3`, `SellCons(0)`, `Reroll`, `BuyAndUse x2` | `j_bull`, `j_egg`, `j_hallucination`, `j_green_joker`, `j_constellation` | `$79` | Straight Flush (`5`) |
| **7** | `OpenBooster x4`, `Buy(0)`, `BuyAndUse(0)` | `j_bull`, `j_egg`, `j_hallucination`, `j_green_joker`, `j_constellation` | `$84` | Straight Flush (`5`) |
| **8** | `OpenBooster x3`, `BuyAndUse x2`, `Reroll()` | `j_bull`, `j_egg`, `j_hallucination`, `j_green_joker`, `j_constellation` | **`$94`** | Straight Flush (`6`) |

### 6.5 Remaining Ante-8 Bottlenecks (`autopsy_summary.json`, `test_report_300.json`)
In `shop_v2_20m/last.zip`, the 15 Ante-8 losses expose the exact remaining ceiling:
- **Crimson Heart (`bl_final_heart`, 5/15 losses in `last`, 3 in `best`):** Randomly disables one joker per hand. Runs like `TEST_0266` (`91,170 / 100,000`, **holding `$215`** unspent) and `TEST_0092` (`76,912 / 100,000`) lost because `GreedyScorePlayer` cannot adapt discard tempo to play around a randomly disabled ×Mult joker, nor did the shopper liquidate its Egg/bankroll before entering Finisher Bosses lacking re-rolls/tarots.
- **Violet Vessel (`bl_final_vessel`, 4/15 losses in `last`, 5 in `best`):** Demands **300,000 chips** (`3x` base Finisher). Near-misses like `TEST_0065` (**`270,428 / 300,000`, `90.1%`, holding `$82`**) and `TEST_0131` (`133,574 / 300,000`) show the shopper still occasionally saves cash past the Ante-8 shop or misses a final multiplicative piece.
- **Zero Verdant Leaf Deaths in `last` (`bl_final_leaf`):** Down from `3` losses at 10M to **`0/15`** in `20m/last` (`3/18` remained in `20m/best`), confirming the V2.5 clone solver resolved most winnable Verdant Leaf encounters.

---

## 7. Reproducibility Guide & Clean Handoff for Future Work

### 7.1 Environment & Current Test Suite Status
Verified on Windows against `..\.venv\Scripts\python.exe` (single-node CPU):

1. **`rl_simple` Unit & Integration Suite (61/61 Passing):**
   ```powershell
   $env:PYTHONPATH="rl_upgrade;."; ../.venv/Scripts/python.exe rl_simple/tests/runtests.py
   ```
   *Observed Result (no source edits made):* **`61 passed, 0 failed in 264.6s`** (covers `test_archive_and_tarot`, `test_v2_pipeline` including `test_smoke_e2e` and `test_zero_init_v25_exact_parity`, `test_shop_gym`, `test_eval_seeds`, `test_hand_gym`, and `test_joint_gym`).

2. **`rl_upgrade` Library Suite (50 Passing, 1 Expected Stale Assert, 1 Skipped):**
   ```powershell
   $env:PYTHONPATH="rl_upgrade;."; ../.venv/Scripts/python.exe rl_upgrade/tests/runtests.py
   ```
   *Observed Result:* **`50 passed, 1 failed, 1 skipped in 38.5s`**. The sole failure is `tests.test_harness.test_seed_sets_disjoint_and_fixed` at [test_harness.py#L21](file:///D:/Github/balatro2_test/112326_att/rl_upgrade/tests/test_harness.py#L21), which still asserts `len(TEST_SEEDS) == 200` after `evaluate.py` was expanded to **300** `TEST_SEEDS` (`test_eval_seeds.py` validates the current 300-seed layout).

### 7.2 Standard CLI & Analysis Commands
```powershell
# 1. CPU latency benchmark for 422-dim ShopFeaturesV2 + ShopObsExtractorV2
$env:PYTHONPATH=".;rl_upgrade"; ../.venv/Scripts/python.exe rl_simple/bench_latency_v2.py

# 2. Re-run 300-seed TEST evaluation on final 20M V2.5 checkpoints
$env:PYTHONPATH=".;rl_upgrade"; ../.venv/Scripts/python.exe -m rl_simple.train_shop_v2 `
  --out-dir rl_simple/runs/shop_v2_20m --eval-test

# 3. Ante-7/8 autopsy of 20M results
$env:PYTHONPATH=".;rl_upgrade"; ../.venv/Scripts/python.exe -m rl_simple.analysis.autopsy_20m

# 4. Launch a further pure on-policy continuation from 20M -> 30M+ (10M delta;
#    ShopV2Config defaults use_20k_seeds=True and use_40k_seeds=True)
$env:PYTHONPATH=".;rl_upgrade"; ../.venv/Scripts/python.exe -m rl_simple.train_shop_v2 `
  --warm-start-from rl_simple/runs/shop_v2_20m/last.zip `
  --out-dir rl_simple/runs/shop_v2_30m --total-steps 10000000 --n-envs 8 --n-steps 1024 `
  --batch-size 512 --lr-start 3e-5 --lr-end 5e-6 --ent-start 0.008 --ent-end 0.002 `
  --target-kl 0.025 --actor-warmup-rollouts 0 --p-archive-start 0.0 --p-archive-end 0.0 `
  --win-bonus 6.0 --use-10k-seeds --eval-every 500000 --eval-games 300
```

### 7.3 Artifacts Preserved on Disk
- **Production V2.5 Checkpoints:** [rl_simple/runs/shop_v2_20m/best.zip](file:///D:/Github/balatro2_test/112326_att/rl_simple/runs/shop_v2_20m/best.zip) (Step 9.0M, `36/300`, `5.640`) & [last.zip](file:///D:/Github/balatro2_test/112326_att/rl_simple/runs/shop_v2_20m/last.zip) (Step 10.0M, `36/300`, `5.563`), plus full lineage checkpoints in `shop_v2_1m`, `shop_v2_2m`, `shop_v2_5m`, and `shop_v2_10m`.
- **Full Benchmark & Autopsy Logs:** `report.json`, `test_report_300.json`, and autopsy JSONs across `shop_v2_*` directories, plus [ood_report.json](file:///D:/Github/balatro2_test/112326_att/rl_simple/runs/harvest_pr1/ood_report.json) and snapshot archives (`harvest_archive_v4.json.gz`, 4,454 runs).
- **Pre-V2 Artifacts:** [artifacts/models/card_policy_hand_s0_search_obs2_best.zip](file:///D:/Github/balatro2_test/112326_att/artifacts/models/card_policy_hand_s0_search_obs2_best.zip), [FINDINGS.md](file:///D:/Github/balatro2_test/112326_att/FINDINGS.md), and [RESULTS.md](file:///D:/Github/balatro2_test/112326_att/RESULTS.md).

### 7.4 Recommended Next Steps for Future Contributors
1. **Resurrect PR 4 (Finisher-Aware Hand Policy):** Now that the Shop Policy reaches `50+` Ante-8 appearances per 300 seeds, further scaling runs into boss mechanics (`bl_final_heart`, `bl_final_bell`, Glass timing on `bl_final_vessel`) and Blue Seal / Gold-card hand retention. Warm-start or fine-tune a `hand_gym.py` policy coupled against `shop_v2_20m/best.zip` instead of the weak pre-V2 heuristic shopper.
2. **Curriculum / Warmup for Standard Pack Seals (`obs[390..419]`):** Weight L2 analysis proved `std_pack_open_pct` collapsed back to `1.28%` before PPO learned the multi-ante compounding value of Blue Seals. Either seed an elite Standard-Pack opening prior into BC or run a short Ante 1–4 auxiliary shaping pass (carefully bounded below Ante clear rewards) before resuming pure on-policy PPO.
3. **Eliminate the Ante-8 Bankroll Leak:** Both `TEST_0065` (`$82`, `270k/300k`) and `TEST_0266` (`$215`, `91k/100k`) died on the final blind hoarding interest cash. Encoding "shops remaining before Ante-8 Boss" (e.g., `shops_remaining_in_run`) or tuning `A_REROLL` / Egg liquidation incentives specifically at `ante == 8, round == 23` directly targets those preventable Finisher Boss losses.
4. **Vectorize Simulation Throughput & Clean Stale Test Assert:** Training throughput is CPU-bound at `60–117 SPS` across 8 Python subprocesses (`45.57h` for 10M V2.5 steps). Moving rollout stepping into `jackdaw`'s native batch/Rust vector backend (`jackdaw.env.rust_env` / `vector_env`) would enable 100M+ step experiments; also update `test_harness.py#L21` from `== 200` to `== 300` (matching `TEST_SEEDS`).
