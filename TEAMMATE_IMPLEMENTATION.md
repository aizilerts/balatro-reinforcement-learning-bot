# Teammate implementation

The teammate snapshot is integrated alongside the original PPO project:

- `rl_upgrade/` contains the Jackdaw simulator helpers, greedy/search player,
  value model, shop environment, and fixed-seed evaluation harness.
- `rl_simple/` contains the behavior-cloning plus Maskable PPO shop policy and
  a separate card-play policy trainer.
- `artifacts/models/` contains the supplied trained card-policy checkpoint.
- `RESULTS.md`, `FINDINGS.md`, `PLAN_V2.md`, and
  `PROJECT_RETROSPECTIVE_V2.md` preserve the teammate's reports.

The two Python packages must stay side-by-side at the repository root: `rl_simple`
imports shared simulator code from `rl_upgrade`. They are separate from
`Policy based maskable ppo`; checkpoints from one implementation should be
loaded with that implementation's own evaluator.

## Requirements

Use the repository virtual environment from the project root. The package
requirements are listed in `rl_simple/requirements.txt`; the Jackdaw engine is
expected to already be installed in `.venv`.

## Run the shop-policy PPO

This policy makes shop, pack, sell, and blind-selection decisions. The scripted
greedy player still chooses card plays and discards.

```powershell
# Train a new run in its own folder (collect greedy demonstrations, BC warm
# start, then Maskable PPO fine-tuning).
.\.venv\Scripts\python.exe -m rl_simple.cli train --bc-games 60 --steps 20000 --out rl_simple/runs/shop_sb3_my_run

# Evaluate its best checkpoint on 300 held-out TEST seeds.
.\.venv\Scripts\python.exe -m rl_simple.cli eval --model rl_simple/runs/shop_sb3_my_run/best.zip --set test --games 300 --json rl_simple/runs/shop_sb3_my_run/test_report.json

# Resume that run after interruption; keep the same --out folder.
.\.venv\Scripts\python.exe -m rl_simple.cli train --resume --out rl_simple/runs/shop_sb3_my_run

# Extend a 20k-step run to a 40k-step total instead of merely resuming it.
.\.venv\Scripts\python.exe -m rl_simple.cli train --resume --steps 40000 --out rl_simple/runs/shop_sb3_my_run
```

Change PPO, BC, reward, or validation parameters with the flags shown by:

```powershell
.\.venv\Scripts\python.exe -m rl_simple.cli train --help
```

Always use a new `--out` folder for a new experiment. Use `--resume` with the
same folder only when continuing that experiment. `--steps` is the target total
for that run; a resume with the same completed target will not add more steps.

## Train the card-play PPO

This separate policy chooses card actions while the heuristic shopper handles
the shop. For example, warm-start it from the search teacher and save a new run:

```powershell
.\.venv\Scripts\python.exe -m rl_simple.train_hand_sb3 --steps 200000 --bc-teacher search --out rl_simple/runs/hand_search_my_run
```

Use `--help` on that module to see its available training and evaluation
options. The supplied checkpoint is
`artifacts/models/card_policy_hand_s0_search_obs2_best.zip`.

## Explore the search/value stack

```powershell
# Compare the scripted greedy baseline on validation seeds.
.\.venv\Scripts\python.exe -m rl_upgrade.cli eval --agent greedy --set val --games 20

# Evaluate lookahead search (optionally provide a trained value model).
.\.venv\Scripts\python.exe -m rl_upgrade.cli eval --agent search --set val --games 20 --samples 8 --budget 32

# Run a small bootstrap/value/search loop into a distinct results folder.
.\.venv\Scripts\python.exe -m rl_upgrade.cli loop --iterations 1 --bootstrap 40 --games 20 --val 10 --out rl_upgrade/runs/my_loop
```

The teammate's copied run artifacts remain in `rl_simple/runs/` for local
inspection. New run folders under `rl_simple/runs/` and `rl_upgrade/runs/` are
git-ignored so checkpoints and large datasets do not get added accidentally.
