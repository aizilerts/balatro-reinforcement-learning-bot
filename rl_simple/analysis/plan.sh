#!/usr/bin/env bash
# Long-run plan: three sequential 500k runs, each self-healing.
#
# A stage is considered finished when its report.json exists.  Any non-zero
# exit (crash, OOM, killed, machine sleep) is retried from the last per-gate
# checkpoint with --resume, so the most a crash can cost is one eval interval.
#
#   bash rl_simple/runs/plan.sh          # run the whole plan
#   MAX_ATTEMPTS=2 bash rl_simple/runs/plan.sh
#
# Progress: tail -f rl_simple/runs/plan.log
# Stop everything: kill the plan.sh pid printed in plan.log, then the python pid
# from `ps -W | grep 'balatro2_test/.venv/Scripts/python'`.

set -u
cd "$(dirname "$0")/../.." || exit 1

PY=.venv/Scripts/python.exe
MAX_ATTEMPTS=${MAX_ATTEMPTS:-6}
# Liveness comes from <out>/heartbeat.json, which the trainer rewrites every
# 256 steps.  Deep runs make the greedy hand search ~30x slower (218-2379
# preview_play clones per decision), so "no log line for hours" is normal and
# only a stalled *step counter* means a hang.  Fall back to the log and
# state.json for a run started before the heartbeat existed.
STALE_MIN=${STALE_MIN:-40}
WALL_CAP=${WALL_CAP:-36000}
PLAN_LOG=rl_simple/runs/plan.log

say() { echo "[plan $(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$PLAN_LOG"; }

# Hold off idle sleep for the life of this script.  Modern Standby suspended a
# run for ~7 h on 2026-11-21 without losing a step but losing all the wall
# clock; the helper exits on its own when this pid is gone.
SELF_WIN=$(ps -W | awk -v p="$$" '$1 == p {print $4}')
"$PY" -u rl_simple/runs/keep_awake.py "$SELF_WIN" >> rl_simple/runs/keep_awake.log 2>&1 &
AWAKE_PID=$!
trap 'kill -9 "$AWAKE_PID" 2>/dev/null' EXIT INT TERM

HAS_TIMEOUT=0
command -v timeout >/dev/null 2>&1 && HAS_TIMEOUT=1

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
    # The venv's python.exe is a launcher that re-execs the real interpreter as
    # its child, so killing $! alone leaves the trainer running.  Kill the whole
    # Windows tree (//T) via the launcher's WINPID.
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
        if [ -f "$out/bc.zip" ]; then
            resume="--resume"
            how="resume"
        fi
        say "$name: attempt $attempt/$MAX_ATTEMPTS ($how)"
        "$PY" -u -m rl_simple.cli train --out "$out" $resume "$@" >> "$log" 2>&1 &
        local py=$!
        local started=$SECONDS
        local t_prev=$(date +%s)
        while kill -0 "$py" 2>/dev/null; do
            sleep 60
            # A clock jump far past the 60 s tick means the host was suspended.
            # The heartbeat is stale for reasons that are not a hang, so reset
            # the liveness baseline instead of killing a healthy run.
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
                say "$name: silent for $((quiet / 60))m -> killing stuck run and resuming"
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
        attempt=$((attempt + 1))
    done
    say "$name: GAVE UP after $MAX_ATTEMPTS attempts"
    return 1
}

# 1M steps, gate every 50k: 20 checkpoints per stage (fewer checkpoints means
# less max-of-N selection bias on the gate) and ~13% eval overhead.
COMMON=(--bc-games 200 --bc-val-games 25 --bc-epochs 25 --bc-patience 4
        --steps 1000000 --eval-every 50000 --eval-seed-offset 0 --eval-games 100
        --final-games 300 --patience 100)

say "plan start, pid $$ (timeout available: $HAS_TIMEOUT)"
run_stage main1m_s0 "${COMMON[@]}" --seed 0
run_stage main1m_T2 "${COMMON[@]}" --seed 0 --policy-temp 2.0 --kl-beta 0 --ent-coef 0.004
run_stage main1m_s1 "${COMMON[@]}" --seed 1
say "plan finished"
