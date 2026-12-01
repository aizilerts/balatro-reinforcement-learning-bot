#!/usr/bin/env bash
# Long shop-policy run: 600k steps (~5 h), the first time the shopper gets more
# than 40k.  Card play is fixed at the greedy player by the env, so any gain is
# attributable to shop / blind / pack decisions alone.
#
# Why these knobs:
#   --bc-games 200     prior runs cloned 60 runs; more demonstrations keep the
#                      warm start closer to the scripted shopper it must beat.
#   --ent-coef 0.02    twice the default: the point of the run is to leave the
#                      heuristic's behaviour, not to reproduce it.
#   --kl-frac 0.1      releases the BC anchor after ~60k steps instead of ~90k.
#   --eval-games 40    gate SE ~0.2 at 20 games; the effects at stake are ~0.2.
#   --final-games 300  the reported score must be comparable to the scripted
#                      shopper's 3.853 on all 300 TEST seeds.
#   --patience 10      don't stop early on a 3-gate plateau; 10 gates = 250k.
#
#   bash rl_simple/runs/run_shop_long.sh      (then tail -f the log)
#
# --resume is used on retries, so a crash costs the last gate interval rather
# than the BC fit and everything before it.

set -u
cd "$(dirname "$0")/../.." || exit 1

PY=.venv/Scripts/python.exe
OUT=rl_simple/runs/shop_long600k
LOG=${LOG:-rl_simple/runs/shop_long600k.log}

say() { echo "[shoplong $(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# Modern Standby silently lost ~7 h once already; hold it off for the whole run.
SELF_WIN=$(ps -W | awk -v p="$$" '$1 == p {print $4}')
"$PY" -u rl_simple/runs/keep_awake.py "$SELF_WIN" >> rl_simple/runs/keep_awake.log 2>&1 &
AWAKE=$!
trap 'kill -9 "$AWAKE" 2>/dev/null' EXIT INT TERM

ARGS="--steps 600000 --bc-games 200 --eval-every 25000 --eval-games 40 \
      --eval-seed-offset 0 --final-games 300 --patience 10 --ent-coef 0.02 \
      --kl-frac 0.1 --seed 0 --out $OUT"

for attempt in 1 2 3; do
    if [ -f "$OUT/report.json" ]; then
        say "report already present, nothing to do"
        break
    fi
    extra=""
    [ "$attempt" -gt 1 ] && extra="--resume"
    say "attempt $attempt/3 (${extra:-fresh})"
    PYTHONPATH=rl_upgrade "$PY" -u -m rl_simple.cli train $ARGS $extra >> "$LOG" 2>&1
    say "attempt $attempt exited with $?"
    [ -f "$OUT/report.json" ] && break
    sleep 30
done

say "done"
