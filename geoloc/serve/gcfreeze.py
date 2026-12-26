"""Python garbage-collector control for the per-frame path (no numerical effect; answers cannot change).

UAVLOC_GCFREEZE=1: after start-up, one full collection, then gc.freeze(): everything alive at that point (torch, pandas, scikit-learn, the models, the maps' Python
objects) moves to the permanent generation, so a later full (generation 2) collection no longer walks it. A full collection over a heap of a million objects costs
hundreds of ms on the Jetson's CPU and can fall inside any frame. Frozen objects are never collected: only start-up objects, which live for the whole process.
UAVLOC_GCLOG=1: measure only: time spent in each generation's collections, printed at exit (count, total s, longest s).
"""
from __future__ import annotations

import atexit
import gc
import os
import time

_T = {}
_START = {}


def _cb(phase, info):
    g = info["generation"]
    if phase == "start":
        _START[g] = time.perf_counter()
    elif g in _START:
        d = time.perf_counter() - _START.pop(g)
        n, tot, mx = _T.get(g, (0, 0.0, 0.0))
        _T[g] = (n + 1, tot + d, max(mx, d))


def _report():
    print("gc: " + "; ".join(f"gen{g}: {n} collections, {t:.2f} s total, longest {m * 1e3:.0f} ms" for g, (n, t, m) in sorted(_T.items())), flush=True)


def install(log=print) -> None:
    """Called once after start-up (end of Locator.__init__ / after the warm-up frame)."""
    if os.environ.get("UAVLOC_GCLOG") == "1" and _cb not in gc.callbacks:
        gc.callbacks.append(_cb)
        atexit.register(_report)
    if os.environ.get("UAVLOC_GCFREEZE") == "1":
        t = time.perf_counter()
        gc.collect()
        gc.freeze()
        log(f"gc: froze {gc.get_freeze_count()} objects ({time.perf_counter() - t:.2f} s)")
