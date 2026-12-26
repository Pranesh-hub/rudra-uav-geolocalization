"""Adaptation of the two map-dependent artifacts to the released map, run by `code/preprocess` after the synthetic frames exist.

    frames.py   the synthetic kit: rows, the geographic split into fit / held-out groups, the coarse stage replayed on one frame
    chain.py    the deployed coarse query chain (raw DINOv2 tokens -> W, b -> map PCA -> self-centre -> coral_frame), differentiable in W, b
    wfit.py     step 1: refit W (the coarse query transform) against the serve's fused coarse score on synthetic frames, held-out test
    gatefit.py  step 2: fit the V7 answer gate on the serve-loop signals of synthetic frames run with the NEW W, held-out test
    run.py      the two steps in order, then `preprocess/adapted/` (+ manifest.json, accepted or not) for geoloc.serve.adapted

No real frame and no test image is read anywhere in here (SPEC: the preprocess may train / adapt on the released map and on synthetic data made
from it). This package depends on `geoloc` only, so it runs inside the shipped `code/`.
"""
