"""Tiny test runner (pytest is not installed in this venv).

    python tests/runtests.py            # all fast tests
    python tests/runtests.py -k player  # only modules/tests matching "player"
    python tests/runtests.py --slow     # include the loop smoke test
"""

from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MODULES = [
    "tests.test_simulator",
    "tests.test_features_value",
    "tests.test_player",
    "tests.test_shopper",
    "tests.test_harness",
    "tests.test_loop",   # only its __slow__ function is skipped without --slow
]


def main(argv: list[str]) -> int:
    keyword = ""
    slow = "--slow" in argv
    if "-k" in argv:
        keyword = argv[argv.index("-k") + 1]

    passed = failed = skipped = 0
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
                continue  # skip imported helpers that happen to start with test_
            if getattr(fn, "__slow__", False) and not slow:
                skipped += 1
                continue
            t = time.perf_counter()
            try:
                fn()
                passed += 1
                print(f"[PASS] {mod_name.split('.')[-1]}.{name} ({time.perf_counter() - t:.1f}s)")
            except Exception as exc:
                failed += 1
                failures.append((f"{mod_name}.{name}", traceback.format_exc()))
                print(f"[FAIL] {mod_name.split('.')[-1]}.{name}: {type(exc).__name__}: {exc}")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped "
          f"in {time.perf_counter() - t0:.1f}s")
    for name, tb in failures:
        print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)
        print(tb)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
