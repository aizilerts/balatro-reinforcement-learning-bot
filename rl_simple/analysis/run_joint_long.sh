#!/usr/bin/env bash
# One policy, both halves: 500k steps of joint card+shop training.
#
# Warm start is BC on the best pair we already have (card policy on hands, the
# 600k-train shopper on shops), so PPO begins near the current system and then
# owns both sides: it buys the jokers and planets *and* plays the hands that use
# them, which is the coupling split training could not learn.
#
#   bash rl_simple/runs/run_joint_long.sh
#   tail -f rl_simple/runs/joint_s0.log
#
# Retries use --resume, so a crash costs one gate interval rather than the BC fit.

set -u
cd "$(dirname "$0")/../.." || exit 1

PY=.venv/Scripts/python.exe
OUT=rl_simple/runs/joint_s0
LOG=${LOG:-rl_simple/runs/joint_s0.log}

say() { echo "[joint $(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

SELF_WIN=$(ps -W | awk -v p="$$" '$1 == p {print $4}')
"$PY" -u rl_simple/runs/keep_awake.py "$SELF_WIN" >> rl_simple/runs/keep_awake.log 2>&1 &
AWAKE=$!
trap 'kill -9 "$AWAKE" 2>/dev/null' EXIT INT TERM

ARGS="--steps 500000 --bc-runs 80 --bc-epochs 12 --eval-every 25000 \
      --eval-games 40 --eval-seed-offset 0 --final-games 300 --ent-coef 0.01 \
      --seed 0 --out $OUT"

for attempt in 1 2 3; do
    if [ -f "$OUT/report.json" ]; then
        say "report already present, nothing to do"
        break
    fi
    extra=""
    [ "$attempt" -gt 1 ] && extra="--resume"
    say "attempt $attempt/3 (${extra:-fresh})"
    PYTHONPATH=rl_upgrade "$PY" -u -m rl_simple.train_joint_sb3 $ARGS $extra >> "$LOG" 2>&1
    say "attempt $attempt exited with $?"
    [ -f "$OUT/report.json" ] && break
    sleep 30
done

say "done"
