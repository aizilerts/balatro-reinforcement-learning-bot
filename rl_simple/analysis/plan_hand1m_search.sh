#!/usr/bin/env bash
# 1M-step card run with search BC labels, started after the 200k comparison.
#
# The 200k run (hand_s0_search) is this run's go/no-go: it costs ~2 h and says
# whether search labels beat greedy labels at all, before ~5 h goes into the
# long run.  So this script only waits for that report, then hands the stage to
# plan_hand1m.sh with STAGE/ARGS overridden -- the same watchdog, resume and
# keep-awake harness, not a copy of it.
#
# This file exists instead of adding flags to plan_hand1m.sh because bash reads
# a running script incrementally: editing that file while the 200k plan is
# mid-run can corrupt the parse of what it has not read yet.
#
#   bash rl_simple/runs/plan_hand1m_search.sh
#   PREV= WAIT_CAP=60 bash rl_simple/runs/plan_hand1m_search.sh   # start now
#
# Progress: tail -f rl_simple/runs/plan_hand1m_search.log

set -u
cd "$(dirname "$0")/../.." || exit 1

PY=.venv/Scripts/python.exe
PLAN_LOG=rl_simple/runs/plan_hand1m_search.log
PREV=${PREV-rl_simple/runs/hand_s0_search}
WAIT_CAP=${WAIT_CAP:-21600}
# A previous run whose heartbeat is older than this is dead, not slow: its gate
# is ~12 min and its BC loop logs every ~2 min, so 40 min is generous.
STALE_SEC=${STALE_SEC:-2400}

say() { echo "[hand1m-search $(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$PLAN_LOG"; }

# Hold off idle sleep while waiting too.  The wait can be hours, and Modern
# Standby is what silently lost ~7 h on 2026-11-21; the helper exits when this
# pid is gone.
SELF_WIN=$(ps -W | awk -v p="$$" '$1 == p {print $4}')
"$PY" -u rl_simple/runs/keep_awake.py "$SELF_WIN" >> rl_simple/runs/keep_awake.log 2>&1 &
AWAKE_PID=$!
trap 'kill -9 "$AWAKE_PID" 2>/dev/null' EXIT INT TERM

if [ -n "$PREV" ] && [ -d "$PREV" ]; then
    say "waiting for $PREV/report.json (cap ${WAIT_CAP}s)"
    start=$SECONDS
    while [ ! -f "$PREV/report.json" ] && [ $(( SECONDS - start )) -lt "$WAIT_CAP" ]; do
        hb=$(stat -c %Y "$PREV/heartbeat.json" 2>/dev/null || echo 0)
        if [ "$hb" -gt 0 ]; then
            quiet=$(( $(date +%s) - hb ))
            if [ "$quiet" -gt "$STALE_SEC" ]; then
                say "$PREV: heartbeat stale ${quiet}s with no report -> starting anyway"
                break
            fi
        fi
        sleep 60
    done
fi
if [ -f "$PREV/report.json" ]; then
    say "$PREV: report present"
else
    say "$PREV: no report at the cap -> starting anyway"
fi

# Same stage settings as hand1m_s0, so the two 1M runs differ only in the BC
# teacher: 200 BC games / 12 epochs, a gate every 50k (20 checkpoints of 40
# games on VAL[0:40], greedy reference 3.50), report on all 300 TEST seeds.
ARGS="--steps 1000000 --bc-games 200 --bc-epochs 12 --eval-every 50000 \
      --eval-games 40 --eval-seed-offset 0 --final-games 300 --seed 0 \
      --bc-teacher search"

say "handing off to plan_hand1m.sh (stage hand1m_search_s0)"
kill -9 "$AWAKE_PID" 2>/dev/null
trap - EXIT INT TERM
exec env PREVIOUS= STAGE=hand1m_search_s0 PLAN_LOG="$PLAN_LOG" ARGS="$ARGS" \
    bash rl_simple/runs/plan_hand1m.sh
