#!/usr/bin/env bash
# 1M-step card-play run, same self-healing harness as plan.sh.
#
# The card MDP learns *which* hand to play and when to discard, so a stage is
# ~4x longer than a shop stage and its gate is ~4x as expensive (40 games x
# ~40 decisions each).  A stage is finished when its report.json exists; any
# non-zero exit is retried with --resume from <out>/last.zip, so a crash costs
# at most one eval interval instead of the whole BC fit.
#
# It waits for the 200k run to finish first: one training run at a time, and
# that run's gate numbers are this run's comparison point on the same seeds.
#
#   bash rl_simple/runs/plan_hand1m.sh
#   MAX_ATTEMPTS=3 PREVIOUS= bash rl_simple/runs/plan_hand1m.sh   # no wait
#
# STAGE/ARGS/PLAN_LOG override the stage and its arguments, so a shorter
# comparison run reuses this harness (watchdog, resume, keep_awake) instead of
# copying it:
#
#   PREVIOUS= STAGE=hand_s0_search PLAN_LOG=rl_simple/runs/plan_hand_search.log \
#     ARGS="--steps 200000 --bc-games 60 --bc-epochs 8 --eval-every 25000 \
#           --eval-games 40 --final-games 100 --seed 0 --bc-teacher search" \
#     bash rl_simple/runs/plan_hand1m.sh
#
# Progress: tail -f rl_simple/runs/plan_hand1m.log
# Stop everything: kill the plan.sh pid printed in that log, then the python pid
# from `ps -W | grep 'balatro2_test/.venv/Scripts/python'`.

set -u
cd "$(dirname "$0")/../.." || exit 1

PY=.venv/Scripts/python.exe
MAX_ATTEMPTS=${MAX_ATTEMPTS:-8}
# Liveness is the heartbeat the trainer rewrites every 128 steps -- but a gate
# run is 40 full card games with no heartbeat, ~12 min, so the floor is well
# above that and a stalled step counter is the only real hang signal.
STALE_MIN=${STALE_MIN:-40}
WALL_CAP=${WALL_CAP:-90000}
PLAN_LOG=${PLAN_LOG:-rl_simple/runs/plan_hand1m.log}
PREVIOUS=${PREVIOUS-rl_simple/runs/hand_s0}
STAGE=${STAGE:-hand1m_s0}
# Full argument string for a stage that is not the 1M one; empty keeps COMMON.
ARGS=${ARGS:-}

say() { echo "[hand1m $(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$PLAN_LOG"; }

# Hold off idle sleep for the life of this script (Modern Standby suspended a
# run for ~7 h on 2026-11-21); the helper exits on its own when this pid is gone.
SELF_WIN=$(ps -W | awk -v p="$$" '$1 == p {print $4}')
"$PY" -u rl_simple/runs/keep_awake.py "$SELF_WIN" >> rl_simple/runs/keep_awake.log 2>&1 &
AWAKE_PID=$!
trap 'kill -9 "$AWAKE_PID" 2>/dev/null' EXIT INT TERM

wait_for_previous() {
    local prev=$1 cap=${2:-7200} t0=$SECONDS hb quiet
    [ -n "$prev" ] && [ -d "$prev" ] || return 0
    say "waiting for $prev to write its report (cap ${cap}s)"
    while [ ! -f "$prev/report.json" ] && [ $(( SECONDS - t0 )) -lt "$cap" ]; do
        hb=$(stat -c %Y "$prev/heartbeat.json" 2>/dev/null || echo 0)
        if [ "$hb" -gt 0 ]; then
            quiet=$(( $(date +%s) - hb ))
            if [ "$quiet" -gt 180 ]; then
                say "$prev: heartbeat stale ${quiet}s with no report -> starting anyway"
                return 0
            fi
        fi
        sleep 30
    done
    if [ -f "$prev/report.json" ]; then
        say "$prev: report present -> starting"
    else
        say "$prev: wait cap reached -> starting"
    fi
}

run_stage() {
    local name=$1
    shift
    local out="rl_simple/runs/$name"
    local log="rl_simple/runs/$name.log"
    if [ -f "$out/report.json" ]; then
        say "$name: report.json already present -> skip"
        return 0
    fi
    mkdir -p "$out"
    # The venv's python.exe re-execs the real interpreter as a child, so killing
    # $! alone leaves the trainer running: kill the whole Windows tree (//T).
    kill_run() {
        local wp
        wp=$(ps -W | awk -v p="$py" '$1 == p {print $4}')
        [ -n "$wp" ] && taskkill //F //T //PID "$wp" >/dev/null 2>&1
        kill -9 "$py" 2>/dev/null
    }
    local attempt=1
    while [ "$attempt" -le "$MAX_ATTEMPTS" ]; do
        local resume=""
        local how="fresh"
        # bc.zip alone is not enough: a crash before the first gate leaves no
        # last.zip, and resuming from bc.zip would redo the BC fit anyway.
        if [ -f "$out/last.zip" ]; then
            resume="--resume"
            how="resume"
        fi
        say "$name: attempt $attempt/$MAX_ATTEMPTS ($how)"
        "$PY" -u -m rl_simple.train_hand_sb3 --out "$out" $resume "$@" >> "$log" 2>&1 &
        local py=$!
        local started=$SECONDS
        local t_prev=$(date +%s)
        while kill -0 "$py" 2>/dev/null; do
            sleep 60
            # A clock jump far past the 60 s tick means the host was suspended;
            # the heartbeat is stale for reasons that are not a hang.
            local t_now=$(date +%s)
            local gap=$(( t_now - t_prev ))
            t_prev=$t_now
            if [ "$gap" -gt 180 ]; then
                say "$name: host suspended ${gap}s -> liveness clock reset"
                continue
            fi
            local newest=0 f m
            for f in "$out/heartbeat.json" "$out/state.json" "$log"; do
                m=$(stat -c %Y "$f" 2>/dev/null || echo 0)
                [ "$m" -gt "$newest" ] && newest=$m
            done
            local quiet=$(( $(date +%s) - newest ))
            if [ "$quiet" -gt $(( STALE_MIN * 60 )) ]; then
                say "$name: silent for $(( quiet / 60 ))m -> killing stuck run and resuming"
                kill_run
                break
            fi
            if [ $(( SECONDS - started )) -gt "$WALL_CAP" ]; then
                say "$name: wall cap ${WALL_CAP}s -> killing run and resuming"
                kill_run
                break
            fi
        done
        wait "$py" 2>/dev/null
        local rc=$?
        if [ "$rc" -eq 0 ] && [ -f "$out/report.json" ]; then
            say "$name: DONE"
            return 0
        fi
        say "$name: exited rc=$rc -> retry in 30s with --resume"
        sleep 30
        attempt=$(( attempt + 1 ))
    done
    say "$name: GAVE UP after $MAX_ATTEMPTS attempts"
    return 1
}

wait_for_previous "$PREVIOUS"

# 1M steps, gate every 50k -> 20 checkpoints (fewer than the 200k run's 20k
# cadence, so less max-of-N selection bias), 40 games each on the same VAL
# slice whose greedy reference is 3.50.  The report scores the gate-selected
# checkpoint on all 300 TEST seeds, paired against the greedy.
COMMON=(--steps 1000000 --bc-games 200 --bc-epochs 12
        --eval-every 50000 --eval-games 40 --eval-seed-offset 0
        --final-games 300)

say "plan start, pid $$"
if [ -n "$ARGS" ]; then
    # shellcheck disable=SC2086  # deliberate splitting of an argument string
    run_stage "$STAGE" $ARGS
else
    run_stage "$STAGE" "${COMMON[@]}" --seed 0
fi
say "plan finished"
