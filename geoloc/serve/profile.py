"""The optimisation switches of the shipped serve path, set before any heavy library is imported (code/run and code/preprocess call apply()).

Why: the speed-ups are chosen by environment variables (UAVLOC_*), and the evaluation starts `/data/code/run serve` with fixed docker flags, so nothing sets them. Without
them the container runs the slow reference path, and with the attnmask canvases of the shipped config and features.engine trt it stops at start-up
(geoloc.serve.switches.check_switches: UAVLOC_PACKED=1 is required). apply() sets each variable only when it is not set already (setdefault), so a caller
that passes its own value keeps it; UAVLOC_PROFILE=off applies nothing.

BASE   eleven speed switches (the image has no UAVLOC_* ENV, so they are set here): lossless apart from last-bit float differences of the GPU
       cells, measured on the Jetson Orin NX at locked clocks (500 frames, a 100-frame ablation, 378 dev frames).
ADDON  fast gate (bit-identical gate scores) + stats cache (the same transform object): identical answers on 100 frames and on the 378 dev frames.
       GC freeze gave no gain and stays out. The PnP Jacobians (UAVLOC_PNP_JAC, UAVLOC_PNP_JAC_SOLVE) stay out until their runs show 0 flips.
Both platforms (Jetson Orin NX and the x86 GPU server) take the same values: none of them depends on the GPU type. Prebuilt TensorRT plans (models/engines, built on
the Jetson) are loaded when their key matches; otherwise (the x86 server) the engines are built at start-up (geoloc.serve.engine keys a
plan by ONNX, TensorRT version and GPU, so a plan from another device is never loaded)."""
from __future__ import annotations

import os
import sys

BASE = {
    "UAVLOC_PACKED": "1",                    # required by coarse.*.fill attnmask with the TensorRT encoder
    "UAVLOC_GPUCELLS": "1",
    "UAVLOC_PREAD_THREADS": "4",
    "UAVLOC_NORM_POOL": "1",
    "UAVLOC_RERANK_REGION": "1",
    "UAVLOC_RERANK_REGION_MIN_POOL": "100",
    "UAVLOC_RERANK_REGION_READ": "1",
    "UAVLOC_RERANK_READ_THREADS": "4",
    "UAVLOC_GDAL_THREADS": "4",
    "UAVLOC_FRAME_PF": "1",
    "UAVLOC_KEEPHOT": "1",                   # geoloc/serve/keephot.py
}
ADDON = {"UAVLOC_FASTGATE": "1", "UAVLOC_STATS_CACHE": "1"}
ADDON_ON = True         # with vs without ADDON on 378 dev frames: max position difference 0.0000 m, 0 status flips, 0.27 s per frame faster


def wanted() -> dict:
    return {**BASE, **(ADDON if ADDON_ON else {})}


def apply(environ=None, stream=None) -> dict:
    """setdefault of every switch in wanted(); returns {name: value} of those that were set here. UAVLOC_PROFILE=off: nothing."""
    env = os.environ if environ is None else environ
    if env.get("UAVLOC_PROFILE", "best") == "off":
        return {}
    done = {}
    for k, v in wanted().items():
        if k not in env:
            env[k] = v
            done[k] = v
    out = sys.stderr if stream is None else stream
    out.write("profile: set %d switch(es) %s; already set: %s\n" % (len(done), sorted(done), sorted(k for k in wanted() if k not in done)))
    return done
