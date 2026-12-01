"""Tiny test runner for `rl_simple` (pytest is not installed in this venv).

    python rl_simple/tests/runtests.py          # from the repository root
    python rl_simple/tests/runtests.py -k bc
"""

from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
upgrade_path = os.path.join(REPO_ROOT, "rl_upgrade")
if upgrade_path not in sys.path:
    sys.path.insert(0, upgrade_path)

MODULES = [
    "rl_simple.tests.test_archive_and_tarot",
    "rl_simple.tests.test_v2_pipeline",
    "rl_simple.tests.test_shop_gym",
    "rl_simple.tests.test_eval_seeds",
    "rl_simple.tests.test_hand_gym",
    "rl_simple.tests.test_joint_gym",
]


def main(argv: list[str]) -> int:
    keyword = ""
    if "-k" in argv:
        keyword = argv[argv.index("-k") + 1]

    passed = failed = 0
    failures: list[tuple[str, str]] = []
    t0 = time.perf_counter()
    for mod_name in MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            print(f"[ERROR] could not import {mod_name}")
            traceback.print_exc()
            failed += 1
            continue
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            if keyword and keyword not in name and keyword not in mod_name:
                continue
            fn = getattr(mod, name)
            if not callable(fn) or getattr(fn, "__module__", "") != mod.__name__:
                continue
            t = time.perf_counter()
            try:
                fn()
                passed += 1
                label = mod_name.split(".", 1)[-1]
                print(f"[PASS] {label}.{name} ({time.perf_counter() - t:.1f}s)")
            except Exception as exc:
                failed += 1
                failures.append((f"{mod_name}.{name}", traceback.format_exc()))
                print(f"[FAIL] {mod_name.split('.', 1)[-1]}.{name}: "
                      f"{type(exc).__name__}: {exc}")

    for name, tb in failures:
        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)
        print(tb)
    total = time.perf_counter() - t0
    print(f"\n{passed} passed, {failed} failed in {total:.1f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
