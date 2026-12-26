"""Start-up checks and the opt-in speed-ups of the serve path that are chosen by environment variables.

check_switches(cfg): refuses a combination that would otherwise fail on every frame of some altitude band. With features.engine trt, canvases that are filled with
`attnmask` (coarse.low_alt.fill / coarse.query.fill) need the packed-token forward (UAVLOC_PACKED=1): without it the TensorRT encoder raises NotImplementedError on each such
frame, the frame is answered no_match, and the run still "works" (seen in the ab_packed ablation: 42 of 100 frames lost). UAVLOC_PREFLIGHT=0 switches the check off.

install_gate_speedups(gate, va): UAVLOC_FASTGATE=1 -> the flat tree evaluator on the gates (geoloc/confidence/fasthgb.py, bit-identical answers). Returns how many models were switched.
"""
from __future__ import annotations

import os


def check_switches(cfg: dict, environ=None) -> None:
    env = os.environ if environ is None else environ
    if env.get("UAVLOC_PREFLIGHT") == "0" or env.get("UAVLOC_PACKED") == "1":
        return
    if str((cfg.get("features") or {}).get("engine", "")).lower() != "trt":
        return
    coarse = cfg.get("coarse") or {}
    fills = {"coarse.query.fill": (coarse.get("query") or {}).get("fill"), "coarse.low_alt.fill": (coarse.get("low_alt") or {}).get("fill")}
    bad = [k for k, v in fills.items() if str(v) == "attnmask"]
    if bad:
        raise ValueError(f"{', '.join(bad)} = attnmask with features.engine trt needs UAVLOC_PACKED=1 (the TensorRT encoder has no other masked forward; every frame that "
                         "uses these canvases would be answered no_match). Set UAVLOC_PACKED=1, use fill pushpull, or UAVLOC_PREFLIGHT=0 to skip this check.")


def install_gate_speedups(gate, va, environ=None) -> int:
    env = os.environ if environ is None else environ
    if env.get("UAVLOC_FASTGATE") != "1":
        return 0
    from geoloc.confidence import fasthgb
    return fasthgb.install_all(gate) + fasthgb.install_all(va)
