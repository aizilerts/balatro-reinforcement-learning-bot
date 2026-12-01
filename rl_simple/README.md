# rl_simple

One approach, end to end: **the greedy bot plays the cards, a learned policy
makes the shop, pack, sell and blind-select decisions.** Then Stable-Baselines3
fine-tunes it, starting from a behaviour-cloned copy of the greedy shopper.

```
rl_simple/
  shop_gym.py        Gymnasium env over the shop half of a run, plus the SB3
                     feature extractor (joker-id embedding)
  shop_bc.py         record (observation, legal mask, action) from the greedy
                     shopper; fit the SB3 policy to it with cross-entropy
  train_shop_sb3.py  BC -> MaskablePPO -> ratcheted VAL checkpoints, reporting
  cli.py             collect | train | eval
  tests/             fast tests (env contract, reward, dataset, BC fit)
  runs/              checkpoints and reports (greedy_shop.npz, bc.zip,
                     best.zip, last.zip, report.json)
```

The Balatro engine wrappers it builds on -- `Run`, `GreedyScorePlayer`,
`ShopEnv`, `ShopFeatures`, `evaluate` -- stay in `rl_upgrade/rl_upgrade` and are
imported from there; nothing is copied. `rl_simple/__init__.py` puts
`rl_upgrade/` on `sys.path` (the package is one level down), so everything runs
from the repository root:

```bash
.venv/Scripts/python.exe -m rl_simple.cli collect --games 60
.venv/Scripts/python.exe -m rl_simple.cli train --bc-games 60 --steps 16000
.venv/Scripts/python.exe -m rl_simple.cli eval --model rl_simple/runs/shop_sb3/best.zip --games 100
.venv/Scripts/python.exe rl_simple/tests/runtests.py
```

## The split

`GreedyScorePlayer` plays every hand (its `preview_play` is exact and ~12 us),
and `ShopEnv` walks the run until the next shopper decision. The learner only
sees those: 34 flat actions, ~42 decisions per run, no card-subset selection and
a horizon of tens of decisions instead of hundreds.

- **Reward:** paid per **blind** cleared -- 24 in a won run, not just the 8
  bosses: `blind_reward x ante/8` per blind, `+ boss_bonus x ante/8` on a boss,
  `+ hands_left_reward x hands left`, `+ score_progress x min(chips/target, 1)`
  (overkill is free), and a **flat, continuous** `interest_reward x min($,25)/25`
  for money held at the clear. A blind clear is the unit: every auxiliary is
  worth less than an *ante-1* blind on its own, and so is their sum, so banking
  can never out-earn clearing. No potential shaping. Flags: `--blind-reward`,
  `--boss-bonus`, `--hands-left-reward`, `--interest-reward`,
  `--score-progress`, `--win-bonus`. The ante scale is linear (`ante/8`); a
  steeper curve would shrink the ante-1 unit the auxiliaries are sized against.
- **Handoff:** critic-only warmup, then a KL penalty to BC annealed to exactly
  0. Flags: `--critic-warmup-rollouts`, `--critic-warmup-max-rollouts`,
  `--critic-warmup-ev`, `--kl-beta`, `--kl-frac`, `--bc-label-smoothing`,
  `--target-kl`.
- **Seeds:** training cycles `TRAIN_*`; gates and final numbers use `VAL_*`;
  the `TEST_*` set is never touched.
- **Ratchet:** every `--eval-every` steps the policy plays fixed VAL seeds and a
  checkpoint is installed only if it does not lose ante-5/6 reach or mean ante
  (paired per seed). Training stops after `--patience` evaluations with no gain.

## The BC -> RL handoff

Running PPO straight out of BC lets the first, noisiest advantages overwrite an
actor that BC got right, so the transition is staged (`rl_simple/handoff.py`):

1. **Critic warmup** -- `CriticWarmupCallback` freezes the feature extractor,
   `policy_net` and `action_net` and trains only the value head, for
   `--critic-warmup-rollouts` (5) to `--critic-warmup-max-rollouts` (10)
   rollouts, unfreezing early once `explained_variance` clears
   `--critic-warmup-ev` (0.5). The cap exists so a run cannot spend its whole
   budget frozen.
2. **Decaying KL anchor** -- `KLAnchoredMaskablePPO` adds
   `beta * KL(pi_theta || pi_BC)` to the PPO **loss** against a frozen copy of
   the BC weights. `beta` starts at `--kl-beta` (0.02) and anneals linearly to
   **exactly 0** over the first `--kl-frac` (15%) of steps, so nothing pins the
   shop to the greedy habits afterwards. `--target-kl 0.02` and `--lr 1e-4` stop
   any single rollout from moving the policy far.
3. **Soft BC** -- `--bc-label-smoothing 0.05` smooths over the *legal* actions
   only. Plain cross-entropy on a deterministic teacher saturates the logits, and
   a shop policy that is ~certain about every action never samples "leave the
   shop with $15" to collect the interest term. `bc.zip`'s entropy is reported
   next to its teacher-match so the saturation is visible.

The KL never touches the reward: returns, advantages and the value target are
the shaped shop reward only.

## Measured here

`rl_simple/runs/shop_sb3/report.json`, 60 greedy runs -> 2791 shop decisions:

| stage | teacher-match | mean ante (20 VAL seeds) |
|---|---|---|
| scripted greedy shopper | -- | 3.35 (gate), 3.65 (final slice) |
| BC, 25 epochs @ 3e-3 | **98.6%** | 3.05 (gate), 3.50 (final slice) |
| + PPO, 8k steps | -- | 3.40 (gate, new best) |
| + PPO, 16k steps | -- | 3.10 (gate) |

On the full 100-seed VAL set the best checkpoint reaches **3.66** mean ante
(a5 35%, a6 8%) against greedy's **3.70** (a5 32%, a6 6%): parity within noise,
0 wins either way. So the warm start does what it is for -- the policy starts at
the greedy shopper instead of at random -- and 16k PPO steps hold that level
without passing it. That is ~4 minutes of CPU, and the reward only pays out
eight times in a run that is won.

### Per-blind reward (`runs/shop_sb3_perblind40k`)

Full 40k steps, 60 BC games, `--patience 10`, gate = `VAL_0020..0059` (40
seeds), 1216 s.

| step | gate mean ante | gate a5/6 | accepted |
|---|---|---|---|
| BC init | 3.17 | 0.20 | -- |
| 16k | 3.30 | 0.23 | yes |
| **20k (best)** | **3.48** | **0.40** | yes |
| 24k | 3.23 | 0.17 | no |
| 28k | 3.38 | 0.25 | no |
| 32k | 3.15 | 0.23 | no |
| 36k | 3.48 | 0.25 | no |
| 40k | 3.27 | 0.20 | no |

The scripted greedy shopper scores **3.45** on the same gate (a5 28%, a6 5%), so
the best PPO checkpoint is at parity with the teacher it was cloned from, not
above it. On the full 100-seed VAL set `best.zip` (20k) gets **3.46** (a5 24%,
a6 6%, 0 wins) and `last.zip` (40k) **3.44** (a5 22%, a6 5%, a7 2%) -- both
below the boss-count baseline's **3.66** (a5 35%, a6 8%).

The first, 20-seed-gated run (`runs/shop_sb3_perblind`) peaked at 3.65 on that
narrow gate and early-stopped at 32k; the wider gate puts the same checkpoint at
3.48, so the 20-seed reading was optimistic by ~0.17.

Both runs gain for ~20k steps and then drift back toward (and past) the teacher,
which reads as the warm start being abandoned -- the motivation for the handoff
below.

### BC -> RL handoff (`runs/shop_sb3_handoff_kl`)

Same per-blind reward, 40k steps, 40-seed gate, 909 s. BC ends at 99.2%
teacher-match with **0.352 nats** of entropy (label smoothing 0.05): the logits
did not saturate, so PPO can still sample the shop actions the teacher rejected.

| step | gate mean ante | gate a5/6 |
|---|---|---|
| BC init | 2.98 | 0.12 |
| 16k | 3.25 | 0.28 |
| **20k (best)** | **3.48** | **0.38** |
| 24k | 3.12 | 0.17 |
| 32k | 3.30 | 0.25 |
| 40k | 3.42 | 0.35 |

The critic warmup unfroze the actor at rollout 10 (step 10240);
`explained_variance` was still **-0.19**, so the rollout cap did the work, not
the 0.5 threshold. On the same 100 VAL seeds, paired per seed:

| checkpoint | mean ante | a5 | a6 | difference from warmup+KL |
|---|---|---|---|---|
| no handoff | 3.46 | 24% | 6% | +0.13 (se 0.14, t 0.90) |
| warmup only (`runs/shop_sb3_handoff`) | 3.53 | 25% | 5% | +0.06 (se 0.13, t 0.46) |
| **warmup + KL** | **3.59** | 31% | 5% | -- |
| boss-count baseline | 3.66 | 35% | 8% | -0.07 (se 0.17, t -0.41) |

The ordering is monotonic and in the intended direction, but on 100 seeds **none
of these gaps clears its own standard error**. Read the handoff as "not worse,
and trending up", not as a win: 3.59 still trails the boss-count baseline by
~0.07 mean ante and 4 points of ante-5 reach.

Note the "warmup only" run is not a clean isolation of the warmup -- it also
carried the label smoothing and the 1e-4 / target_kl 0.02 settings. The first
attempt at that run also had the KL fire inside the freeze (its whole 15% window
fell before the actor unfroze, so `bc_kl_mean` was exactly 0); the anneal now
starts at the unfreeze.
