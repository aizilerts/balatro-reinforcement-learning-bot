"""Hold off Windows idle sleep while a training run is in progress.

A suspended process keeps its checkpoint but stops advancing, so Modern Standby
costs wall-clock without costing steps: on 2026-11-21 the machine slept at 03:11,
04:03 and 05:06 and stage A sat unchanged for ~7 h.  This holds
``ES_SYSTEM_REQUIRED`` for the life of the run, which keeps the *system* awake
without changing any power setting on the machine.

The display is deliberately not requested: the screen may still turn off.

Usage::

    python rl_simple/runs/keep_awake.py [parent_pid]

The request is released when this process exits, and it exits by itself once
``parent_pid`` (the plan supervisor, a Windows pid) is gone, so a finished or
killed plan does not leave the machine pinned awake.
"""

from __future__ import annotations

import ctypes
import sys
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0


def _kernel():
    k = ctypes.windll.kernel32
    k.OpenProcess.restype = ctypes.c_void_p
    k.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    k.WaitForSingleObject.restype = ctypes.c_ulong
    return k


def main(argv: list[str]) -> int:
    k = _kernel()
    if not k.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        print("keep_awake: SetThreadExecutionState refused", flush=True)
        return 1

    parent = int(argv[1]) if len(argv) > 1 else 0
    handle = None
    if parent:
        handle = k.OpenProcess(SYNCHRONIZE, False, parent)
        if not handle:
            print(f"keep_awake: parent {parent} is already gone", flush=True)
            k.SetThreadExecutionState(ES_CONTINUOUS)
            return 0
    print(f"keep_awake: holding ES_SYSTEM_REQUIRED (parent {parent or '-'})", flush=True)

    try:
        while True:
            if handle:
                # Wakes when the supervisor exits, or after a minute to stay cheap.
                if k.WaitForSingleObject(handle, 60_000) == WAIT_OBJECT_0:
                    print("keep_awake: parent exited -> releasing", flush=True)
                    break
            else:
                time.sleep(300)
    except KeyboardInterrupt:
        pass
    finally:
        k.SetThreadExecutionState(ES_CONTINUOUS)  # back to normal idle behaviour
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
