"""Synthetic thermal frames over the released map, made by `code/preprocess` (the data W and the V7 gate are fitted on, stages that follow).

No drone or test image is read. The frames are rendered from the map itself, through a camera given in the config, over the DEM that
`geoloc.preprocess.dem` has just put on the map grid, then turned into pseudo-LWIR by the generator in `models/lwir_gen` and given a
16-bit sensor look (`geoloc/synth/engine.py`, its camera-file / parametric mode: attitudes, sensor levels and everything else are drawn,
nothing is read from real frames). The result is a kit in the organiser's format, the same one the serve loop reads:

    <out>/images/<key>.png   uint16 thermal frame, the camera's size
    <out>/metadata.csv       the organiser's columns; lat_sc, lon_sc = a search prior uniform in 5 km around the truth;
                             lat_gtruth, lon_gtruth = the camera position (what the pipeline answers)
    <out>/info.csv           per frame: split code, day / night, polarity, altitude, and its 1 km map block (bx, by) for geographic splits

Frame i uses the random streams [seed, 4, i]: the same config on the same map gives the same poses and the same rendering, whatever the
number of worker processes. The generator is a GPU network (batch size is fixed in the config): its output can differ in the last bits
between GPUs.

Config (`preprocess.synth`): n, seed, alt_m [lo, hi] (metres above ground, log-uniform), batch, workers, day_p, generator (r7 | none),
generator_weights (under models/), cameras (the engine's camera file: width_px, height_px, sample pick | interpolate, cameras: {name: cam_*}),
sensor_model (basic: geoloc.synth.sensor_stage | realism_final: the final renderer's sensor, geoloc.synth.realism_final, with the d1 style in
models/<style>; the shipped config uses realism_final), style (folder under models/), clouds (realism_final only: geoloc.synth.cloud_layer settings,
{enabled, p, min_alt_m, coverage_bins, shadow_p}; a cloud on a share p of the frames at >= min_alt_m AGL; default off, on in the shipped config).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

DEFAULTS = {"seed": 0, "alt_m": [100.0, 3000.0], "batch": 8, "workers": 4, "day_p": 0.6, "generator": "r7",
            "generator_weights": "lwir_gen/rgb2lwir_r7_fp32.pt", "sensor_model": "basic", "style": "synth_style/d1", "clouds": {}}
KNOWN = set(DEFAULTS) | {"n", "cameras"}
SENSOR_MODELS = ("basic", "realism_final")
_CTX = None                                   # the engine context the forked workers inherit


def settings(scfg: dict) -> dict:
    """The `preprocess.synth` block with defaults; unknown keys and a missing n / cameras are errors (a typo must not silently change the data)."""
    bad = set(scfg) - KNOWN
    if bad:
        raise ValueError(f"preprocess.synth: unknown keys {sorted(bad)}")
    s = {**DEFAULTS, **scfg}
    if int(s.get("n", 0)) < 1:
        raise ValueError("preprocess.synth.n must be >= 1")
    if not s.get("cameras"):
        raise ValueError("preprocess.synth.cameras is required (the camera the frames are rendered through; no real frame is read for it)")
    if s["generator"] not in ("r7", "none"):
        raise ValueError(f"preprocess.synth.generator must be r7 | none, got {s['generator']!r}")
    if s["sensor_model"] not in SENSOR_MODELS:
        raise ValueError(f"preprocess.synth.sensor_model must be {' | '.join(SENSOR_MODELS)}, got {s['sensor_model']!r}")
    from geoloc.synth.cloud_layer import settings as cloud_settings
    s["clouds"] = cloud_settings(s["clouds"])
    if s["clouds"]["enabled"] and s["sensor_model"] != "realism_final":
        raise ValueError("preprocess.synth.clouds needs sensor_model realism_final (the cloud lies under its sensor layers)")
    return s


def engine_config(s: dict, map_dir, dem_path, epsg: int, models_dir):
    """The engine's EngineConfig for this map: the preprocess serve map, the DEM of this run, the camera file, parametric statistics."""
    from geoloc.synth.engine import EngineConfig
    return EngineConfig(map="map", map_dir=Path(map_dir).resolve(), dem_utm=Path(dem_path), dem_tiles=[], epsg=int(epsg), real_set=None,
                        seed=int(s["seed"]), alt_m=tuple(float(v) for v in s["alt_m"]), day_p=float(s["day_p"]), generator=s["generator"],
                        generator_weights=str(Path(models_dir) / s["generator_weights"]), real_stats="parametric", cameras=s["cameras"],
                        sensor_model=s["sensor_model"], style_dir=Path(models_dir) / s["style"] if s["sensor_model"] == "realism_final" else None,
                        clouds=s["clouds"] if s["clouds"]["enabled"] else {})


def _clouds_text(c: dict) -> str:
    return f"p {c['p']:g} at >= {c['min_alt_m']:g} m" if c["enabled"] else "off"


def _stage_a(job):
    from geoloc.synth.engine import stage_a
    return stage_a(_CTX, *job)


def generate_kit(scfg: dict, map_dir, dem_path, epsg: int, models_dir, out, log=print) -> dict:
    """Render `n` frames into the kit folder `out` (images/, metadata.csv, info.csv); returns the summary the manifest records."""
    import multiprocessing as mp

    import cv2
    import pandas as pd

    from geoloc.synth.engine import ALL, Context, run_generator, stage_b
    from geoloc.synth.kit import kit_row
    global _CTX
    s = settings(scfg)
    if not Path(dem_path).is_file():
        raise FileNotFoundError(f"{dem_path}: the synthetic frames are rendered over the DEM; configure preprocess.dem")
    cfg = engine_config(s, map_dir, dem_path, epsg, models_dir)
    if s["generator"] == "r7" and not Path(cfg.generator_weights).is_file():
        raise FileNotFoundError(f"{cfg.generator_weights}: the pseudo-LWIR generator weights are not in models/")
    if cfg.sensor_model == "realism_final":
        from geoloc.synth.realism_final import STYLE_FILES
        missing = [f for f in STYLE_FILES if not (cfg.style_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"{cfg.style_dir}: the realism_final sensor style is not in models/ (missing {missing})")
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = Context(cfg)
    log(f"synth: {len(ctx.blocks)} map blocks of {cfg.block_m:g} m, {s['n']} frames, seed {s['seed']}, altitude {cfg.alt_m[0]:g}-{cfg.alt_m[1]:g} m, "
        f"generator {s['generator']}, sensor {s['sensor_model']}, clouds {_clouds_text(s['clouds'])}, {s['workers']} worker(s), batch {s['batch']}")
    jobs = [(ALL, i) for i in range(int(s["n"]))]
    _CTX = ctx                                                 # the workers inherit it (fork) before the generator touches CUDA
    pool = None
    workers = max(0, int(s["workers"]))
    if workers:
        cv2.setNumThreads(1)
        pool = mp.get_context("fork").Pool(workers, initializer=cv2.setNumThreads, initargs=(1,))
        it = pool.imap(_stage_a, jobs, chunksize=2)
    else:
        it = (_stage_a(j) for j in jobs)
    rows, infos, batch = [], [], []
    logged = 0

    def flush():
        lws = run_generator(ctx, [b["gen_in"] for b in batch], [b["meta"]["style"]["condition"] for b in batch])
        for b, lw in zip(batch, lws):
            smp = stage_b(ctx, b, lw)
            m = smp["meta"]
            row = kit_row(m, "camera")
            cv2.imwrite(str(out / "images" / row["filename"]), smp["thermal"])
            rows.append({k: v for k, v in row.items() if not k.startswith("_")})
            cl = m["sensor"].get("cloud") or {}
            infos.append({"filename": row["filename"], "split": row["_split"], "condition": row["_condition"], "inverted": row["_inverted"],
                          "alt": float(row["alt"]), "bx": m["block"][0], "by": m["block"][1], "tries": m["tries"],
                          "cloud_type": cl.get("type", ""), "cloud_coverage": round(float(cl.get("coverage", 0.0)), 4)})
        batch.clear()

    try:
        for a in it:
            batch.append(a)
            if len(batch) == int(s["batch"]):
                flush()
            if len(rows) // 250 > logged:
                logged = len(rows) // 250
                log(f"synth: {len(rows)}/{s['n']} frames, {time.time() - t0:.0f} s")
        if batch:
            flush()
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        _CTX = None
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    pd.DataFrame(infos).to_csv(out / "info.csv", index=False)
    el = time.time() - t0
    log(f"synth: {len(rows)} frames in {el:.0f} s ({3600 * len(rows) / max(el, 1e-9):.0f} frames/h) -> {out}")
    wsha = hashlib.sha256(Path(cfg.generator_weights).read_bytes()).hexdigest() if s["generator"] == "r7" else None
    style_sha = None
    if cfg.sensor_model == "realism_final":
        h = hashlib.sha256()
        for f in ("donors.npz", "layers.npz"):
            h.update((cfg.style_dir / f).read_bytes())
        style_sha = h.hexdigest()
    alts = np.array([i["alt"] for i in infos])
    return {"n": len(rows), "seed": int(s["seed"]), "alt_m": list(cfg.alt_m), "generator": s["generator"], "generator_weights_sha256": wsha,
            "sensor_model": cfg.sensor_model, "style_sha256": style_sha, "clouds": {**s["clouds"], "n_clouded": sum(bool(i["cloud_type"]) for i in infos)},
            "cameras": sorted(s["cameras"]["cameras"]), "blocks": len(ctx.blocks), "alt_median_m": round(float(np.median(alts)), 1)}
