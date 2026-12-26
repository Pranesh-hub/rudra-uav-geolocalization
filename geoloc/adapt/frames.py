"""The synthetic kit as the adaptation steps see it: rows, the geographic split, and the coarse stage replayed on one frame.

The kit is `<kit>/images/*.png + metadata.csv` (geoloc.preprocess.synth). Rows are the csv's rows as dicts of strings (what the serve loop gets).
Split (all by the 10 km square of the TRUTH position, so a held-out frame lies on map the fit never saw, and the same map gives the same split):
    W fit            the first `w_frames` rows (file order) that are outside the held-out squares
    W held-out test  the first `w_eval_frames` rows inside the held-out squares
    gate pool        every row the W fit did not use: the gate is fitted on frames W has NOT been trained on (a frame W was fitted on has
                     signals better than a new frame's, a gate fitted on them would be over-confident); its own held-out test = the pool rows
                     inside the held-out squares, its fit = the pool rows outside them
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class AdaptSkipped(Exception):
    """The adaptation cannot be done on this map / kit (too small, too few frames): the shipped W + gate pair stays; the reason is recorded."""


def read_rows(kit) -> list[dict]:
    """metadata.csv of the kit as dicts of strings, in file order."""
    with open(Path(kit) / "metadata.csv", newline="") as f:
        return list(csv.DictReader(f))


def image_path(kit, row: dict) -> Path:
    return Path(kit) / "images" / row["filename"]


def group_of(rows: list[dict], epsg: int, group_m: float) -> list[tuple[int, int]]:
    """The group_m square (UTM of the map) of each row's truth position (lat_gtruth, lon_gtruth)."""
    from geoloc.geometry.crs import latlon_to_utm
    out = []
    for r in rows:
        e, n, _ = latlon_to_utm(float(r["lat_gtruth"]), float(r["lon_gtruth"]), epsg=int(epsg))
        out.append((int(e // group_m), int(n // group_m)))
    return out


@dataclass
class Split:
    w_fit: list[dict]
    w_eval: list[dict]
    gate_fit: list[dict]
    gate_eval: list[dict]
    groups: int
    held_groups: int


def split(rows: list[dict], epsg: int, group_m: float = 10000.0, holdout_every: int = 3, w_frames: int = 600, w_eval_frames: int = 150) -> Split:
    """The partition above. Raises AdaptSkipped when the frames fall in fewer than 3 squares (no honest held-out set)."""
    g = group_of(rows, epsg, group_m)
    uniq = sorted(set(g))
    if len(uniq) < 3:
        raise AdaptSkipped(f"the {len(rows)} synthetic frames fall in {len(uniq)} square(s) of {group_m:g} m: fewer than 3, no geographic held-out set")
    held = set(uniq[::int(holdout_every)])
    is_held = [x in held for x in g]
    fit = [r for r, h in zip(rows, is_held) if not h][:int(w_frames)]
    ev = [r for r, h in zip(rows, is_held) if h][:int(w_eval_frames)]
    used = {r["filename"] for r in fit}
    pool = [(r, h) for r, h in zip(rows, is_held) if r["filename"] not in used]
    return Split(fit, ev, [r for r, h in pool if not h], [r for r, h in pool if h], len(uniq), len(held))


def replay_coarse(loc, kit, row: dict):
    """(meta, cam, cell, r, q, res): one kit row through decode and coarse exactly as Locator._locate does them (no verification)."""
    import cv2

    from geoloc.serve import row as R
    raw = cv2.imread(str(image_path(kit, row)), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(image_path(kit, row))
    r = R.parse_row(row)
    meta = R.meta_series(r, loc.epsg, loc.conventions, loc.cfg["scoring"])
    p_coarse, _p_fine, cam = loc.frames(raw, r)
    pipe = loc.pipe
    cell = pipe.cell_for(meta, cam)
    img = pipe.decode(p_coarse, meta, cam, cell)
    q, res = pipe.coarse(img, meta, cam, r["lat_sc"], r["lon_sc"], cell)
    return meta, cam, cell, r, q, res


def free_gpu() -> None:
    """Give the GPU back between the steps (a Locator holds the encoder, the matcher and its engines)."""
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
