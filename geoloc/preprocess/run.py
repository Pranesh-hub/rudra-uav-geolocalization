"""`code/preprocess`: the released map -> everything `code/run serve` reads from /data/preprocess (SPEC section 4).

    /data/map/**/*.tif      every GeoTIFF is a scene: 1-band uint16 (the final Cartosat-3 pan map, 11 bit), or 8-bit gray / RGB
    /data/models/           DINOv2 weights (torch hub layout, TORCH_HOME=/data/models/torch)
    /data/code/config.yaml  the frozen pipeline config (features, coarse levels, verify GSD, preprocess)

writes

    /data/preprocess/features/         DINOv2 + PCA feature grid at every cell size the coarse search uses (8, 16, 32 and 64 m), .npy memmaps
    /data/preprocess/features.stats/   the map statistics (mean, sigma, covariance per level) the query transform needs (CORAL)
    /data/preprocess/map/              the gray map the verify stage reads (the verify GSD level of the 0.30 m UTM mosaic, a small COG)
    /data/preprocess/dem/dem_utm.tif   only when the config has `preprocess.dem`: the bundled public DEM (models/dem/*.tif) on the map grid (geoloc.preprocess.dem).
                                       A missing DEM or one of another place is not an error: no dem/ is written and serve uses the take-off height
    (.work/synth_kit                    only with `preprocess.synth` in the config and a DEM: synthetic frames over the map (geoloc.preprocess.synth);
                                       scratch, removed at the end)
    /data/preprocess/adapted/          only with `preprocess.adapt` in the config and the synthetic frames: W refitted and the V7 gate fitted on those frames
                                       (geoloc/adapt), with a manifest that says whether serve may use them; scratch (.work/adapt: the training cache) removed at the end.
                                       Without it serve uses the shipped W + gate pair (geoloc.serve.adapted)
    /data/preprocess/manifest.json     what was built from what (deterministic: no times, no work paths)
    /data/preprocess/preprocess.log    the log (a failure is always explained here, then the exit status is 1)

Steps: 1 inspect the scenes, 2 per-scene valid-pixel percentile stretch to 8 bit, 3 mosaic on one UTM grid (first scene, the one with the most valid area, wins in an overlap) and
build the 0.30 m COG with overviews (scratch folder /data/preprocess/.work, removed at the end), 4 encode the features, 5 map statistics,
6 the small serve map, 7 manifest and self-check.

Automatic and repeatable: no arguments, no network, constant seeds (the PCA sample, torch), deterministic algorithms. Same inputs give the same
arrays (checked by a unit test on a small synthetic map). Environment (all optional): UAVLOC_DATA replaces /data (tests on a
development machine), PREPROCESS_RESUME=1 continues an interrupted run (skips stages whose output and fingerprint match; the default is a
clean start), PREPROCESS_KEEP_WORK=1 keeps the scratch folder, PREPROCESS_ADAPT=0 turns off the synthetic frames and the W + gate adaptation
(steps 6b and 8, on by default: the organisers run code/preprocess with no extra environment, so the default is what they run; the switch
is for development runs that only need the features).

Only steps 1-7 can fail the run. The DEM (3b), the synthetic frames (6b) and the adaptation (8) log a WARNING and the run goes on without
them: serve then uses the take-off height and / or the shipped W + gate pair.
"""

import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

DEFAULTS = {"stretch_percentiles": [2, 98]}
THREADS = 4                       # math threads (BLAS / torch CPU), a constant on purpose: a reduction's rounding depends on the thread count
OUTPUTS = ("features", "features.stats", "map", "dem", "adapted", "manifest.json", ".work")      # a clean start removes every one of them (a stale adapted/ must never be served)
ADAPT_ENV = "PREPROCESS_ADAPT"    # "0" turns off steps 6b (synthetic frames) and 8 (W + gate adaptation); unset or anything else leaves them on


def adapt_enabled() -> bool:
    """True unless PREPROCESS_ADAPT=0. The config's preprocess.synth / preprocess.adapt say HOW to run those steps; this switch says WHETHER."""
    return os.environ.get(ADAPT_ENV) != "0"


class Log:
    """Every line goes to preprocess.log and to stderr, flushed at once (a killed run still has its log)."""

    def __init__(self, path: Path, append: bool = False):
        self.path = path
        self.f = open(path, "a" if append else "w", buffering=1, encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')} +{time.time() - self.t0:7.0f}s] {msg}"
        self.f.write(line + "\n")
        sys.stderr.write(line + "\n")
        sys.stderr.flush()


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def fingerprint(scenes, cfg_text: str) -> str:
    """What a stage's output depends on: the scene files (names, sizes) and the frozen config."""
    h = hashlib.sha256(cfg_text.encode())
    for s in scenes:
        h.update(f"{s.path.name}:{s.path.stat().st_size}".encode())
    return h.hexdigest()[:16]


def environment_report(log, pre: Path) -> None:
    import numpy
    import rasterio
    import torch
    free = shutil.disk_usage(pre).free / 2**30
    log(f"python {sys.version.split()[0]} | numpy {numpy.__version__} | torch {torch.__version__} | rasterio {rasterio.__version__} (GDAL {rasterio.__gdal_version__})")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        log(f"GPU {p.name}, {p.total_memory / 2**30:.0f} GiB; free disk where the output goes: {free:.0f} GiB")
    else:
        log(f"NO GPU: the encoder runs on the CPU (very slow); free disk: {free:.0f} GiB")


def run(paths, log, resume: bool = False) -> dict:
    t_all = time.time()
    pre, work = Path(paths.preprocess), Path(paths.preprocess) / ".work"
    from geoloc.serve import determinism
    determinism.prepare_environment()
    determinism.fix_threads(THREADS, log)
    os.environ.setdefault("TORCH_HOME", os.path.join(paths.models, "torch"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import yaml

    from geoloc.coarse.levels import levels_needed
    from geoloc.coarse import stats as map_stats
    from geoloc.coarse.stats import load_map_stats
    from geoloc.offline.features import Dinov2Encoder, available_levels, load_feature_level, write_feature_grids
    from geoloc.offline.map_store import PreparedMap
    from geoloc.preprocess import mosaic, scenes as S

    from geoloc.provenance import git_version
    code_commit = git_version(short=False)                     # full commit; a built code/ names it in BUILD_INFO.json (no git in the container)
    from geoloc.preprocess import provenance as prov
    model_hashes = prov.model_files(paths.models)                # only what this program reads (models/torch): see geoloc/preprocess/provenance.py
    log(f"code {code_commit}; preprocess models (models/torch): {len(model_hashes)} files, list sha256 {prov.list_sha256(model_hashes)[:16]}")
    cfg_path = Path(paths.code) / "config.yaml"
    cfg_text = cfg_path.read_text()
    cfg = yaml.safe_load(cfg_text)
    pcfg = {**DEFAULTS, **(cfg.get("preprocess") or {})}
    adapt_on = adapt_enabled()
    if not adapt_on and (pcfg.get("synth") or pcfg.get("adapt") is not None):
        log(f"synthetic frames + adaptation: off ({ADAPT_ENV}=0); serve uses the shipped W + gate")
    fcfg = dict(cfg["features"])
    mcfg = dict(cfg["map_prep"])
    mcfg["src_nodata"] = None
    mcfg["record_times"] = fcfg["record_times"] = False      # no clock value in a stored file: same inputs, same bytes (times stay in preprocess.log)
    levels = levels_needed(cfg["coarse"])
    use_dim = cfg["coarse"].get("use_dim")
    patch_px = int(fcfg["model"]["patch_px"])
    vcfg = cfg["verify"]
    serve_gsd = float(vcfg["gsd_m"]) if vcfg.get("gsd_mode", "fixed") in ("fixed", "floor") else None     # floor: never finer than gsd_m
    max_gsd = max([c / patch_px for c in levels] + [serve_gsd or mcfg["gsd_m"]])
    environment_report(log, pre)

    # 1. scenes
    files = S.find_scenes(paths.map)
    if not files:
        raise FileNotFoundError(f"no GeoTIFF (*.tif, *.tiff) under {paths.map}")
    scenes = [S.inspect(f) for f in files]
    for s in scenes:
        log(f"scene {s.path.name}: {s.width} x {s.height} px, {s.count} band(s) {s.dtype}, EPSG:{s.epsg}, {s.res[0]:.3f} m, nodata {s.nodata}, {s.path.stat().st_size / 2**30:.2f} GiB")
    fp = fingerprint(scenes, cfg_text)
    marker = work / "stage_map.json"
    full_dir = work / "map_full"

    # 2+3. stretch, mosaic, 0.30 m COG
    if resume and marker.exists() and json.loads(marker.read_text()).get("fp") == fp and (full_dir / "manifest.json").exists():
        log("map stage: found finished output with the same fingerprint (PREPROCESS_RESUME): skipped")
        done = {d["file"]: d for d in json.loads(marker.read_text())["scenes"]}
        for s in scenes:
            st = done[s.path.name]
            s.lo, s.hi, s.n_valid, s.valid_px = st["stretch_lo"], st["stretch_hi"], st["n_valid_px"], st["valid_px"]
        scenes = S.order_scenes(scenes)
        log("mosaic order (largest valid area first): " + ", ".join(f"{s.path.name} ({s.valid_area_m2 / 1e6:.2f} km2)" for s in scenes))
    else:
        t = time.time()
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        for i, s in enumerate(scenes):
            S.stretch_scene(s, work, i, tuple(pcfg["stretch_percentiles"]), log)
        log(f"stretch done in {time.time() - t:.0f} s")
        scenes = S.order_scenes(scenes)
        log("mosaic order (largest valid area first): " + ", ".join(f"{s.path.name} ({s.valid_area_m2 / 1e6:.2f} km2)" for s in scenes))
        t = time.time()
        mosaic.build_full_map(scenes, full_dir, work, mcfg, max_gsd, site="map", log=log)
        for s in scenes:
            if s.stretched is not None:
                s.stretched.unlink(missing_ok=True)
        marker.write_text(json.dumps({"fp": fp, "scenes": [s.describe() for s in scenes]}))
        log(f"mosaic + COG done in {time.time() - t:.0f} s, {dir_bytes(full_dir) / 2**30:.2f} GiB")
    full = json.loads((full_dir / "manifest.json").read_text())
    log(f"map: EPSG:{full['epsg']}, {full['width']} x {full['height']} px at {full['gsd_m']} m, overviews {[o['factor'] for o in full['overviews']]}")

    # 3b. the DEM of the map area (only when the config asks for one): bundled public DEM -> map CRS, before the long encoder stage so a wrong DEM fails early
    #    A missing DEM, or one of another place, is not an error (the organisers' run must not stop here): no dem/, serve uses the take-off height
    dem_info, skipped = None, {}                                 # skipped: step -> why (manifest "skipped"; dem / synth stay what they were)
    dcfg = pcfg.get("dem")
    if dcfg:
        from geoloc.preprocess.dem import DEM_NAME, build_dem
        shutil.rmtree(pre / "dem", ignore_errors=True)
        try:
            dem_info = build_dem(Path(paths.models) / "dem", int(full["epsg"]), full["bounds_utm"], pre / "dem" / DEM_NAME,
                                 margin_m=float(dcfg.get("margin_m", 2000.0)), res_m=float(dcfg.get("res_m", 30.0)), log=log)
        except Exception as e:                                   # noqa: BLE001 - the DEM is optional for serve
            shutil.rmtree(pre / "dem", ignore_errors=True)
            skipped["dem"] = f"{type(e).__name__}: {e}"
            log(f"dem: WARNING no DEM ({skipped['dem']}); serve uses the take-off height (flat ground)")
    have_dem = (pre / "dem" / DEM_NAME).is_file() if dcfg else False

    # 4. features
    feats = pre / "features"
    t = time.time()
    import torch
    determinism.configure_torch(log)
    enc = Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    desc = enc.describe(fcfg["model"])
    log(f"encoder {desc['name']} on {desc['device']} fp16={desc['fp16']} weights {str(desc['weights_sha256'])[:12]}")
    pm = PreparedMap(full_dir, kind=fcfg.get("map_kind", "rgb"), num_threads=fcfg["read_threads"])
    todo = [c for c in levels if not (resume and c in available_levels(feats))]
    if todo:
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        write_feature_grids(pm, enc, fcfg, feats, desc, cell_sizes=todo, seed=int(cfg.get("seed", 0)), log=log, overwrite=resume)
    log(f"features done in {time.time() - t:.0f} s" + (f", peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if torch.cuda.is_available() else ""))
    del enc

    # 5. map statistics, exactly as the Locator will load them
    t = time.time()
    map_stats._STATS.clear()                                  # the per-process cache must not stand in for the file that serve will read
    for c in levels:
        st = load_map_stats(load_feature_level(feats, c, use_dim=use_dim))
        log(f"map statistics {c:g} m: {st.n_cells} cells, {st.mu.shape[0]} dims -> {st.file}")
    log(f"statistics done in {time.time() - t:.0f} s")

    # 6. the map the verify stage reads
    t = time.time()
    serve_dir = pre / "map"
    shutil.rmtree(serve_dir, ignore_errors=True)
    if serve_gsd is None:
        shutil.copytree(full_dir, serve_dir)
        sm = full
    else:
        sm = mosaic.derive_serve_map(full_dir, serve_dir, serve_gsd, mcfg, log)
    log(f"serve map: {sm['width']} x {sm['height']} px at {sm['gsd_m']:.4f} m, {dir_bytes(serve_dir) / 2**20:.0f} MiB, {time.time() - t:.0f} s")

    # 6b. synthetic thermal frames over the map (only when the config asks for them): the data the adaptation steps fit on. Kept in .work until the end of the run
    #     They are rendered over the DEM; without one, or when they fail, the run goes on without them (and without step 8)
    synth_info = None
    if adapt_on and pcfg.get("synth"):
        if not have_dem:
            skipped["synth"] = "no DEM (the frames are rendered over it)"
            log("synthetic frames + adaptation: WARNING skipped, no DEM (the frames are rendered over it); serve uses the shipped W + gate")
        else:
            from geoloc.preprocess.dem import DEM_NAME
            from geoloc.preprocess.synth import generate_kit
            t = time.time()
            try:
                synth_info = generate_kit(pcfg["synth"], serve_dir, pre / "dem" / DEM_NAME, int(full["epsg"]), paths.models, work / "synth_kit", log)
                log(f"synthetic frames done in {time.time() - t:.0f} s")
            except Exception as e:                               # noqa: BLE001 - the adaptation is optional for serve
                skipped["synth"] = f"{type(e).__name__}: {e}"
                log(f"synthetic frames: WARNING failed after {time.time() - t:.0f} s ({skipped['synth']}); "
                    f"no adaptation, serve uses the shipped W + gate\n{traceback.format_exc()}")

    # 7. manifest + self-check
    check = PreparedMap(serve_dir, kind=vcfg.get("map_kind", "gray"))
    b = check.bounds
    w = check.read(((b[0] + b[2]) / 2 - 300, (b[1] + b[3]) / 2 - 300, (b[0] + b[2]) / 2 + 300, (b[1] + b[3]) / 2 + 300), float(sm["gsd_m"]))
    man = {"format": 1, "scenes": [s.describe() for s in scenes], "overlap_rule": "first scene (largest valid area first, ties by relative path) wins where it has data",
           "stretch_percentiles": pcfg["stretch_percentiles"], "map": {"epsg": full["epsg"], "gsd_m": full["gsd_m"], "width": full["width"], "height": full["height"],
                                                                    "bounds_utm": full["bounds_utm"], "bands_in": full.get("bands_in")},
           "serve_map": {"gsd_m": sm["gsd_m"], "width": sm["width"], "height": sm["height"]},
           **({"dem": dem_info} if dem_info else {}),
           **({"synth": synth_info} if synth_info else {}),
           **({"skipped": skipped} if skipped else {}),                          # optional steps that could not run, and why
           "features": {"levels_m": levels, "pca_dim": fcfg["pca_dim"], "model": desc["name"], "weights_sha256": desc["weights_sha256"],
                        "seed": int(cfg.get("seed", 0)), "map_kind": fcfg.get("map_kind", "rgb")},
           "adapt_enabled": adapt_on,                                            # PREPROCESS_ADAPT: were steps 6b and 8 switched on
           "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),       # the whole file, information only: staleness uses config.sha256 below
           **prov.record(paths.code, paths.models, cfg, code_commit, model_hashes)}
    (pre / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))

    # 8. adaptation: W refit, then the V7 gate fit on the new W (geoloc/adapt). It starts the serve path on the outputs above, so the manifest comes first.
    #    It cannot fail the preprocess: a failed or rejected adaptation leaves the shipped W + gate pair in use (preprocess/adapted/manifest.json says why)
    if adapt_on and pcfg.get("adapt") is not None and synth_info:     # `adapt: {}` = all defaults
        from geoloc.adapt.run import adapt
        t = time.time()
        man["adapt"] = adapt(paths, cfg, work / "synth_kit", int(full["epsg"]), log)
        (pre / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
        log(f"adaptation done in {time.time() - t:.0f} s")
    if os.environ.get("PREPROCESS_KEEP_WORK") != "1":
        shutil.rmtree(work, ignore_errors=True)
    log(f"self-check: serve map window valid {float(w.valid.mean()):.0%}; output {dir_bytes(pre) / 2**30:.2f} GiB "
        f"(features {dir_bytes(feats) / 2**30:.2f}, map {dir_bytes(serve_dir) / 2**30:.2f}); total {time.time() - t_all:.0f} s")
    log("PREPROCESS OK")
    return man


def main(argv=None) -> int:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(THREADS)                             # before numpy / torch are imported (run() pins the loaded libraries as well)
    from geoloc.serve.server import Paths
    paths = Paths()
    pre = Path(paths.preprocess)
    resume = os.environ.get("PREPROCESS_RESUME") == "1"
    if pre.is_symlink() and not pre.exists():
        sys.stderr.write(f"PREPROCESS FAILED before the log could be opened: {pre} is a symlink to {os.readlink(pre)}, which does not exist "
                         "(is the drive it is on mounted?)\n")
        return 1
    try:
        pre.mkdir(parents=True, exist_ok=True)
        if not resume:
            for name in OUTPUTS:                                 # a clean start: only the outputs of this program are removed
                p = pre / name
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        log = Log(pre / "preprocess.log", append=resume)
    except Exception as e:                                       # noqa: BLE001 - nowhere to write a log
        sys.stderr.write(f"PREPROCESS FAILED before the log could be opened: {type(e).__name__}: {e}\n")
        return 1
    try:
        log(f"preprocess start: map {paths.map}, models {paths.models}, output {paths.preprocess}, resume={resume}, adapt={adapt_enabled()}")
        run(paths, log, resume)
        return 0
    except BaseException as e:                                   # noqa: BLE001 - every failure ends in the log
        log(f"PREPROCESS FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
