# Balatro White Stake Red Deck — V2 RL Implementation Spec

## 1. Objective
Train an RL agent that consistently wins Balatro (clearing the Ante-8 Boss Blind,
i.e., `bosses_cleared >= 8`) on Red Deck, White Stake using `jackdaw 0.2.3` and
`sb3_contrib 2.9.2` (`MaskablePPO`).

## 2. Hard Constraints (Never Violate)
1. **Environment:** Python 3.14, `.venv/Scripts/python.exe`, `jackdaw 0.2.3`,
   CPU PyTorch, `sb3_contrib 2.9.2`.
2. **Thread locking:** Call `torch.set_num_threads(1)` and
   `torch.set_num_interop_threads(1)` in every training/worker entrypoint.
3. **Deck performance:** Never call `Game.deck` inside per-step loops; use
   `rl_upgrade.sim.Run`'s incremental deck histogram or cache once per shop entry.
4. **Seed hygiene:** Keep `TRAIN_*`, `VAL_*`, and `TEST_*` strictly disjoint.
   Never evaluate or select checkpoints on `TEST_*` during training. Every
   vectorized worker `i` must receive a disjoint seed shard (`seeds[i::n_envs]`)
   and distinct RNG seed (`seed + 1013 * i`).
5. **SB3 resume bug guard:** With `reset_num_timesteps=False`, always pass the
   remaining step delta (`total_steps - model.num_timesteps`) to `model.learn()`.
6. **Non-destructive:** Do not break existing tests in `rl_simple/tests/runtests.py`.
   Build V2 modules alongside V1 (`shop_features_v2.py`, `shop_gym_v2.py`,
   `train_shop_v2.py`).
7. **Win definition:** Always check `run.won` / `bosses_cleared >= 8`, never
   `round == 24` (blinds may be skipped).

## 3. Root Causes Being Fixed
1. `ShopFeatures` in `rl_upgrade/rl_upgrade/shopper.py` omits owned-joker IDs,
   joker scaling counters, `hand_levels`, deck histogram, planet/tarot/spectral/
   voucher/boss/skip-tag IDs, Arcana/Spectral/Standard pack types, and >5 joker slots.
2. `train_shop_sb3.py` used 2 envs / 1024-step rollouts / 40k total steps and
   anchored PPO via KL to a 0%-win-rate `HeuristicShopper`.
3. `GreedyScorePlayer` and `BalatroHandEnv._prepare()` use static
   `order_jokers_heuristic` instead of `optimize_joker_order` (breaking positional
   jokers like Blueprint, Brainstorm, Ceremonial Dagger).

## 4. Phased Deliverables

### PR 1: Tarot Targeter, Archetype Shoppers, CheckpointArchive, and OOD Audit
- **Housekeeping fix:** Use `optimize_joker_order(run.game, max_evals=16)` in
  `GreedyScorePlayer.act()` and `BalatroHandEnv._prepare()` when `len(jokers) >= 2`
  and any owned joker is positional or has `x_mult > 1`.
- **`rl_simple/tarot_targeter.py`:** Deterministic, `run.legal()`-validated card
  targeter for Tarots/Spectrals in `shop` and `pack_opening` (no-target Tarots,
  enhancements, Death, Hanged Man, Strength, suit changers).
- **`rl_simple/archetype_shoppers.py`:** 6 shoppers implementing
  `select_blind`, `shop_action`, `pack_action`:
  1. `heuristic` (`HeuristicShopper`)
  2. `scaling_first` (early scaling/xMult priority + $25 interest floor Ante 2+)
  3. `planet_max` (commit to 1 hand type by Ante 2; Planets + Celestial packs)
  4. `econ_interest` (strict $25 reserve + econ jokers/tags; spend surplus Ante 4+)
  5. `tarot_enhance` (Arcana/Spectral packs + high-value Tarots via `tarot_targeter`)
  6. `random_param` (per-episode randomized thresholds/knobs)
- **`rl_simple/archive.py`:** `CheckpointRecord` + `CheckpointArchive`.
  First inspect `jackdaw 0.2.3` `Game` API: use `to_dict()`/`from_dict()` only
  if round-trip verified; otherwise store `(root_seed, back, action_log)` with
  fast replay restore + in-memory `Run.clone()` LRU cache.
- **`rl_simple/harvest.py`:** Harvest Ante 2–7 shop checkpoints across `TRAIN_SEEDS`
  using `GreedyScorePlayer` (never the frozen RL card policy during harvest).
  Quota target: >= 40 unique Ante 6+ root runs per archetype (cap 800 games/archetype).
  Then evaluate on deduplicated Ante 6+ states (matched seeds):
  1. Frozen RL card policy (`card_policy_hand_s0_search_obs2_best.zip`)
  2. `GreedyScorePlayer` (upgraded joker ordering)
  3. `SearchPlayer(value=None, samples=8, budget=32)`
  Output per-archetype JSON + Markdown table: harvest yield, blinds cleared from
  Ante 6+, and `generalization_gap = frozen - search`.

### PR 2: Full-Observability Shop Environment (`ShopFeaturesV2` + `BalatroShopEnvV2`)
- **`rl_simple/shop_features_v2.py`:**
  - `ShopFeaturesV2`: Global scalars (24, incl. interest progress, deck mod counts,
    free rerolls), `hand_levels` (12), cached deck suit/rank histogram (17),
    8 owned-joker numeric rows (10 cols each, incl. normalized scaling counter +
    Negative edition), 10 shop rows (9 cols), 5 booster rows (8 cols, 5-way pack
    type one-hot), 4 vouchers + 4 consumables, 5 pack card rows (9 cols), skip tag
    & boss context (6), and discrete ID columns for owned jokers (8), shop items
    (10), pack cards (5), vouchers (4), consumables (4), skip tag (1), upcoming
    boss (1), best-leveled hand (1).
  - `ShopObsExtractorV2(BaseFeaturesExtractor)`: shared `nn.Embedding(dim=16)`
    across unified item catalogue (jokers/planets/tarots/spectrals) + small
    embeddings (dim=6) for vouchers/tags/bosses + 2-layer multi-head self-attention
    (2 heads, `d_model=64`) over `[8 owned_jokers + 10 shop_items + 5 pack_cards]`
    tokens concatenated with numeric MLP (`features_dim=256`).
- **`rl_simple/shop_gym_v2.py`:**
  - `ACTION_DIM_V2 = 42` covering BuyCard(0..9), SellJoker(0..7), OpenBooster(0..4),
    PickPackCard(0..4, via `tarot_targeter`), Reroll, Continue, Skip,
    RedeemVoucher(0..3), UseConsumable(0..3, via `tarot_targeter`),
    SellConsumable(0..2). Strictly masked via `run.legal()`.
  - 80/20 reset mix (`p_archive=0.25`, annealable to `0.10`) sampling Ante 2–7
    states from `CheckpointArchive`.
  - Convex reward: `0.50 * (ante/8)**2` per blind clear, `+0.35 * (ante/8)**2`
    per boss clear, `+10.0` on Ante-8 win, and `+0.05 * min(1, chips/target)`
    ONLY on episode loss (zero overkill bonus, no per-blind hands-left penalty).
- **`rl_simple/tests/test_v2_pipeline.py`:** 6 unit/integration tests:
  1. `test_archive_roundtrip`
  2. `test_tarot_targeter_legality`
  3. `test_shop_features_v2_sensitivity`
  4. `test_worker_seed_disjointness`
  5. `test_reward_monotonicity`
  6. `test_smoke_e2e` (20-game harvest -> BC + critic pretrain -> 2,048-step 2-env PPO -> 5-seed eval)

### PR 3: Scaled Elite-BC + Offline Critic Pretrain + SubprocVecEnv PPO
- **`rl_simple/train_shop_v2.py`:**
  - Stage 3A: Collect 2,000+ games across the 6 archetype shoppers; filter to top
    25% runs (all wins + Ante 5+) for soft BC (`label_smoothing=0.10`, target
    entropy >= 0.6 nats, NO permanent KL anchor). Pretrain the critic offline on
    all 2,000+ games (MC returns, `gamma=0.998`) and log held-out `explained_variance`.
  - Stage 3B: `SubprocVecEnv` (`n_envs=8` or `min(16, cpu_count-2)`),
    `n_steps=1024`, `batch_size=512`, `n_epochs=4`, `gamma=0.998`,
    `gae_lambda=0.97`, `lr=1.5e-4 -> 3e-5` cosine, `ent_coef=0.02 -> 0.005`,
    `target_kl=0.03`, `total_steps=1_000_000`.
  - Gate every `100_000` steps on 100 fixed `VAL_SEEDS`, saving `best.zip`,
    `last.zip`, `state.json`, `heartbeat.json`, and full `report.json`.
  - Final eval CLI flag for 400 `TEST_SEEDS` reporting `mean_ante ± SE`,
    `a5/a6/a7/a8`, `wins/400` + 95% Wilson CI, and paired delta vs scripted.

### PR 4: Archive Refresh & Card/Shop Co-Training
- Refresh `CheckpointArchive` using the best Shop V2 policy.
- Upgrade `hand_candidates.py` (8 joker slots, joker scaling counters, card
  enhancements/editions/seals) and fine-tune the card policy on 80/20 Shop V2
  full runs + refreshed Archive states.
- Run 500k steps of Shop V2 PPO paired with the updated card policy and run
  400-seed `TEST_SEEDS` comparison.