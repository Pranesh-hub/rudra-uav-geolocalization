"""UAVLOC_NVTX=1: NVTX ranges around the module-level functions of the pipeline. install() runs once, on the first budget.stage."""
from __future__ import annotations

import functools
import importlib
import inspect
import os
import sys

MODULES = ["geoloc.coarse.query", "geoloc.coarse.search", "geoloc.coarse.gpu_search", "geoloc.coarse.cfog_rerank", "geoloc.coarse.cfog", "geoloc.coarse.mind", "geoloc.coarse.window",
           "geoloc.coarse.stats", "geoloc.normalize", "geoloc.verify.verify", "geoloc.verify.precision", "geoloc.verify.render_match", "geoloc.verify.pnp",
           "geoloc.serve.locator", "geoloc.serve.gate", "geoloc.serve.va", "geoloc.pipeline", "geoloc.decode"]
_done = False


def _wrap(fn, name):
    import torch

    @functools.wraps(fn)
    def w(*a, **k):
        torch.cuda.nvtx.range_push(name)
        try:
            return fn(*a, **k)
        finally:
            torch.cuda.nvtx.range_pop()
    w._nvtx = True
    return w


def install() -> None:
    global _done
    if _done or os.environ.get("UAVLOC_NVTX") != "1":
        return
    _done = True
    n = 0
    for mn in MODULES:
        try:
            m = importlib.import_module(mn)
        except Exception:                                    # noqa: BLE001
            continue
        for name, obj in list(vars(m).items()):
            if not inspect.isfunction(obj) or getattr(obj, "_nvtx", False) or obj.__module__ != mn or name.startswith("__"):
                continue
            w = _wrap(obj, mn.split("geoloc.")[-1] + "." + name)
            for om in list(sys.modules.values()):
                if om is not None and getattr(om, "__name__", "").startswith("geoloc") and vars(om).get(name) is obj:
                    setattr(om, name, w)
            n += 1
    try:                                                     # the matcher call itself (a method)
        from geoloc.verify import matchers
        for cn in ("MinimaXoftrMatcher",):
            c = getattr(matchers, cn)
            c._match = _wrap(c._match, "matchers._match")
    except Exception:                                        # noqa: BLE001
        pass
    print(f"[nvtx] {n} functions wrapped", flush=True)
