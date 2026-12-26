"""Locator: the whole per-image path of the shipped pipeline, in process.

    loc = Locator(cfg, store_dir=..., map_dir=..., encoder=..., matcher=..., gate=ServeGate.load(...))
    ans = loc.locate(row, "/data/dataset/images/<file>.png")        # row: the kit's metadata row as a dict of strings
    ans.status, ans.lat, ans.lon, ans.confidence, ans.info

This is `geoloc.pipeline.Pipeline` (decode -> coarse -> verify) driven by one metadata row instead of the benchmark tables, so
the answers are the benchmark's answers. Differences from the benchmark, all deliberate:
  * the two 8-bit frames (1-99 % stretch for coarse, min-max + CLAHE for the fine stage) are computed from the raw 16-bit frame
    of THIS image and written to a scratch folder, then read back through the very same decode as before (bit-for-bit the
    same resampling as the pre-baked PNGs of the benchmark);
  * the camera and lens come from the row, the heading from yaw and the grid convergence at the search centre, and the true
    position is NaN (geoloc.serve.row);
  * the search region and the prior come from `lat_sc, lon_sc` (config coarse.search.region: prior_disc in the shipped config);
  * the gate is the Venn-Abers V7 gate (decide.va_gate, geoloc.serve.va); the saved base gate (geoloc.serve.gate) only if it fails
    to load. The decision is the same rule: answer iff E[points] > 0.
Nothing is kept between images except loaded models, the memory-mapped map store and a scratch folder that is overwritten.
"""

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from geoloc.coarse.levels import levels_needed
from geoloc.coarse.stats import encoder_of, grid_transform
from geoloc.geometry.attitude import with_geometry
from geoloc.geometry.crs import utm_to_latlon
from geoloc.clouds import cloud_mask
from geoloc.io.frame_prep import prepare_frame
from geoloc.normalize import set_frame_invalid
from geoloc.offline.features import load_feature_level
from geoloc.offline.map_store import PreparedMap
from geoloc.pipeline import Pipeline
from geoloc.serve import overrides
from geoloc.serve import va as VA
from geoloc.serve import determinism, memory, row as R
from geoloc.verify import budget


@dataclass
class Answer:
    status: str                      # "match" | "no_match"
    lat: float = float("nan")        # the position found, also kept on no_match when there is one (never scored)
    lon: float = float("nan")
    confidence: float = float("nan")  # P(answer earns points), informational
    reason: str = ""
    info: dict = field(default_factory=dict)


def fallback_frame_line(filename, trace) -> str:
    """`TRT FALLBACK FRAME <file>: encoder canvas outside the profile x2 (sequence length ...); coarse outside the profile x1 (shape ...)`:
    every TensorRT call of this frame that ran on PyTorch, by stage and reason (geoloc.verify.budget.FALLBACK_KINDS)."""
    parts = [f"{f['stage']} {f['kind']} x{f['n']}" + (f" ({f['detail']})" if f["detail"] else "") for f in trace.fallback_list()]
    return f"TRT FALLBACK FRAME {filename}: " + "; ".join(parts)


_RAM = {}


def _to_ram(pm):
    """Serve the map file of this PreparedMap from RAM (one GDAL in-memory copy per file, shared): no disk read, so no NVMe stall, on any later read()."""
    from rasterio.io import MemoryFile
    key = str(pm.path)
    if key not in _RAM:
        _RAM[key] = MemoryFile(Path(pm.path).read_bytes())
    mf = _RAM[key]
    pm._open = lambda level, _mf=mf: _mf.open() if level < 0 else _mf.open(overview_level=level)
    return pm


class Locator:
    def __init__(self, cfg: dict, *, store_dir, map_dir, encoder, matcher, gate, scratch=None, log=print, va=None):
        self.cfg, self.gate, self.log = cfg, gate, log
        self.va = va                                                # Venn-Abers V5 / V7 gate file (geoloc/serve/va.py); None = off
        overrides.check(cfg.get("decide"))                           # decide.gate2 is retired: only {enabled: false} is accepted
        from geoloc.serve import switches
        switches.check_switches(cfg)                                 # a bad env / config combination fails here, not on every frame
        switches.install_gate_speedups(gate, va)                     # UAVLOC_FASTGATE=1 (set by geoloc.serve.profile): flat tree evaluator, bitwise the same answers
        self.va_settings = VA.settings(cfg.get("decide"))
        if (self.va is None) != (self.va_settings is None):
            raise ValueError("decide.va_gate enabled needs the gate file (va=...) and the file needs decide.va_gate enabled")
        self.serve = cfg["serve"]
        self.conventions = self.serve["conventions"]
        vcfg = cfg["verify"]
        use_dim = cfg["coarse"].get("use_dim")
        levels = levels_needed(cfg["coarse"])
        grids = {c: load_feature_level(store_dir, c, use_dim=use_dim) for c in levels}       # memory-mapped
        if (cfg.get("serve") or {}).get("features_ram"):                                        # serve.features_ram: coarser levels (and their whitening) in RAM
            from geoloc.serve.ramgrids import load_into_ram
            load_into_ram(grids, cfg["coarse"], log, float(cfg["serve"].get("ram_min_cell_m", 16)), bool(cfg["serve"].get("ram_whiten", True)))
        have = json.loads((Path(store_dir) / "manifest.json").read_text()).get("preprocess")     # map pre-processing of the features (experimental)
        if have or cfg["features"].get("preprocess"):
            raise ValueError(f"features.preprocess (store: {have}, config: {cfg['features'].get('preprocess')}) is not part of the shipped pipeline")
        self.pipe = Pipeline(cfg, grids, PreparedMap(Path(map_dir), kind=vcfg["map_kind"], num_threads=max(1, int(os.environ.get("UAVLOC_GDAL_THREADS", "1")))), encoder, matcher)
        if (cfg["coarse"].get("cfog") or {}).get("enabled"):      # CFOG rerank reads the gray map: the same small map the verify stage reads
            self.pipe.cfog_map = PreparedMap(Path(map_dir), kind="gray", num_threads=max(1, int(os.environ.get("UAVLOC_GDAL_THREADS", "1"))))
        if (cfg.get("serve") or {}).get("preload_maps"):                                      # serve.preload_maps: the map file in RAM
            _to_ram(self.pipe.map)
            if getattr(self.pipe, "cfog_map", None) is not None:
                _to_ram(self.pipe.cfog_map)
        for g in grids.values():                       # loads the map statistics + the fitted transform now, not at the first image
            grid_transform(g, cfg["coarse"]["query"], log=log, encoder=encoder_of(cfg["coarse"]))
        from geoloc.serve import gcfreeze
        gcfreeze.install(log)                          # UAVLOC_GCLOG / UAVLOC_GCFREEZE (default off): see gcfreeze.py
        self.epsg = int(next(iter(grids.values())).epsg)
        self._tmp = tempfile.TemporaryDirectory(prefix="frames_", dir=scratch)
        _bal = float(os.environ.get("UAVLOC_BALLAST_GB", "0") or 0)          # measurement only: resident ballast that stands for the map data a larger map would hold in RAM
        if _bal > 0:
            self._ballast = np.ones(int(_bal * 2 ** 30), np.uint8)
            log(f"ballast: {_bal:.1f} GiB resident")
        self._evict = []
        if os.environ.get("UAVLOC_EVICT") == "1":                            # measurement only: the map and feature files leave the page cache before every frame (the harness starts cold)
            self._evict = [str(f) for d in (store_dir, map_dir) for f in Path(d).iterdir() if f.suffix in (".npy", ".tif")]
        self.scratch = Path(self._tmp.name)

    # ---- frames -------------------------------------------------------------------------------------------------------
    def camera_row(self, r: dict) -> dict:
        """The row the camera model uses: r with cam_fx / cam_fy times serve.camera_f_scale (absent = 1: r itself)."""
        return R.scale_focal(r, self.serve.get("camera_f_scale", 1.0))

    def frames(self, raw: np.ndarray, r: dict) -> tuple[Path, Path, dict]:
        """Write the coarse frame (percentile stretch) and the fine frame (min-max + CLAHE) of this image; return the paths and
        the camera entry of the prepared frame (with the run's geometry switches). The camera model is camera_row(r)'s."""
        r = self.camera_row(r)
        h, w = raw.shape[:2]
        K, dist, K_new = R.lens_model(r, w, h)
        pct = tuple(self.serve.get("stretch_percentiles", (1, 99)))
        p_coarse, p_fine = self.scratch / "coarse.png", self.scratch / "fine.png"
        cv2.imwrite(str(p_coarse), prepare_frame(raw, K, dist, K_new, pct, "percentile"))
        cv2.imwrite(str(p_fine), prepare_frame(raw, K, dist, K_new, pct, "clahe", self.serve.get("clahe")))
        cam = with_geometry({"CAM": R.camera_cfg(r, w, h)}, self.cfg)["CAM"]
        return p_coarse, p_fine, cam

    def cloud_invalid(self, raw: np.ndarray, r: dict, agl: float) -> tuple[np.ndarray | None, float]:
        """serve.cloud_mask: (mask, fraction). The cloud mask (geoloc.clouds) of the raw frame, undistorted exactly as the prepared
        frames are (frames()), so it lies on them pixel for pixel; (None, 0.0) when the switch is off or nothing is masked."""
        cm = dict(self.serve.get("cloud_mask") or {})
        if not cm.pop("enabled", False):
            return None, 0.0
        mask, info = cloud_mask(raw, agl, cm)
        if not mask.any():
            return None, 0.0
        r = self.camera_row(r)
        h, w = raw.shape[:2]
        K, dist, K_new = R.lens_model(r, w, h)
        und = cv2.undistort(mask.astype(np.float32), K, dist, None, K_new) > 0.5
        return und, float(info["fraction"])

    # ---- one image ----------------------------------------------------------------------------------------------------
    def locate(self, row: dict, image_path, deadline: float | None = None) -> Answer:
        """deadline: a time.monotonic() value (the serve watchdog's soft limit). With it, a further candidate is started only if its expected
        time (running 90th percentile of this image's candidates; serve.per_candidate_s before the first) still ends before it; a HardTimeout
        in the verification ends it with the candidates finished so far. It never changes an answer that finishes before it, and the
        benchmark equivalence runs pass None. Every image leaves a per-stage trace (ans.info["trace"], one line, geoloc.verify.budget)."""
        for _f in getattr(self, "_evict", ()):
            try:
                _fd = os.open(_f, os.O_RDONLY)
                os.posix_fadvise(_fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(_fd)
            except OSError:
                pass
        try:
            try:
                return self._locate_traced(row, image_path, deadline)
            except Exception as e:                                                  # noqa: BLE001 - only a failed GPU allocation is retried
                if not (memory.enabled() and memory.is_gpu_alloc_error(e)):
                    raise
                # Jetson: one large CUDA allocation failed. The images are independent: give the cached blocks back and run this one once more.
                self.log(f"{row.get('filename')} GPU allocation failed ({str(e)[:60]}); freeing cached memory and retrying once")
                memory.release()
                return self._locate_traced(row, image_path, deadline)
        finally:
            if memory.enabled():
                memory.release()                                                    # shared CPU / GPU memory: give cached blocks back after each image

    def _locate_traced(self, row: dict, image_path, deadline: float | None) -> Answer:
        budget.begin()
        set_frame_invalid(None)
        try:
            ans = self._locate(row, image_path, deadline)
        finally:
            set_frame_invalid(None)                                             # the cloud mask belongs to this image only
            tr = budget.finish()
            if tr is not None and tr.fallbacks:
                self.log(fallback_frame_line(row.get("filename"), tr))
        ans.info["trace"] = tr
        return ans

    def _locate(self, row: dict, image_path, deadline: float | None) -> Answer:
        t0 = time.perf_counter()
        limit = None if deadline is None else budget.Budget(deadline, float(self.serve.get("per_candidate_s", 2.5)))
        stats0 = getattr(self.pipe.matcher, "engine_stats", None)
        if (stats0 and stats0()) or hasattr(self.pipe.encoder, "engine_stats"):
            budget.current.flags["fb"] = 0                                    # every STAGES line of a TensorRT run carries the fallback count
        with budget.stage("decode"):
            r = R.parse_row(row)
            raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.dtype != np.uint16 or raw.ndim != 2:
                raise ValueError(f"{image_path}: expected a 16-bit grayscale PNG")
            meta = R.meta_series(r, self.epsg, self.conventions, self.cfg["scoring"])
            p_coarse, p_fine, cam = self.frames(raw, r)
            cloud, cloud_frac = self.cloud_invalid(raw, r, float(meta.agl))
            set_frame_invalid(cloud)                                            # coarse, canvas verify and render match skip these pixels
            pipe = self.pipe
            cell = pipe.cell_for(meta, cam)
            img = pipe.decode(p_coarse, meta, cam, cell)
        fine = None
        pipe.early = None
        if self.serve.get("early_prep"):                        # serve.early_prep: the fine frame is decoded first so the top coarse peak's verify preparation can start during the rerank
            with budget.stage("fine_frame"):
                fine = pipe.decode(p_fine, meta, cam)
            pipe.early = {"image": fine, "meta": meta, "cam": cam, "cell": cell}
        enc_stats = getattr(pipe.encoder, "engine_stats", None)
        efb0 = enc_stats()["fallbacks"] if enc_stats else 0
        try:
            with budget.stage("coarse"):
                q, res = pipe.coarse(img, meta, cam, r["lat_sc"], r["lon_sc"], cell)
        finally:
            efb = (enc_stats()["fallbacks"] - efb0) if enc_stats else 0
            if efb:                                                            # the frame's TRT FALLBACK FRAME line (_locate_traced) gives the reasons
                budget.current.flags["fb"] = budget.current.flags.get("fb", 0) + efb
        t1 = time.perf_counter()
        info = {"cell_m": cell, "t_coarse_s": t1 - t0, "n_peaks": 0 if res is None else len(res.peaks), "epsg": self.epsg,
                **coarse_lists(res, self.cfg["coarse"])}
        if cloud is not None:
            info["cloud_frac"] = cloud_frac
        if res is not None:                                                   # logging only: every coarse sub-stage in the STAGES line (c_*), and what they do not cover (c_other)
            try:
                _tm = {k: float(v) for k, v in res.timings.items() if isinstance(v, (int, float))}
                for _k, _v in _tm.items():
                    if _k != "cfog_s":
                        budget.current.add("c_" + _k[:-2] if _k.endswith("_s") else "c_" + _k, _v)
                budget.current.add("c_other", max(0.0, budget.current.stages.get("coarse", 0.0) - sum(_tm.values())))
            except Exception:                                                  # never touch the answer for a log line
                pass
        if res is not None and "cfog_s" in res.timings:
            info["t_cfog_s"] = float(res.timings["cfog_s"])
            budget.current.add("cfog", info["t_cfog_s"])                  # part of "coarse", shown separately
        if res is None or not res.peaks:
            return Answer("no_match", reason="no coarse candidate", info=info)
        if deadline is not None and time.monotonic() > deadline:
            budget.current.flags["soft"] = 1
            return Answer("no_match", reason="deadline before verification", info=info)
        pipe.early = None
        if fine is None:
            with budget.stage("fine_frame"):
                fine = pipe.decode(p_fine, meta, cam)
        stats = getattr(pipe.matcher, "engine_stats", None)
        fb0 = (stats() or {}).get("fallbacks", 0) if stats else 0
        try:
            with budget.stage("verify"):
                v = pipe.verify(fine, meta, cam, res.peaks, cell, deadline=None, limit=limit)
        finally:
            if stats and stats():                                              # PyTorch fallbacks of the TensorRT parts during THIS image
                budget.current.flags["fb"] = stats()["fallbacks"] - fb0 + efb  # (the encoder's, counted above, included)
        info["t_verify_s"] = time.perf_counter() - t1
        info.update(verify_lists(v))
        if not (np.isfinite(v.e) and np.isfinite(v.n)):
            return Answer("no_match", reason="no verified position", info=info)
        lat, lon = utm_to_latlon(v.e, v.n, self.epsg)
        sig = {"n_peaks": len(res.peaks), **res.signals, **v.signals, "sigma_m": float(meta.sigma_m)}
        with budget.stage("gate"), determinism.one_thread():                   # one-row predictions: one math thread; stages gate_feat /
                                                                               # gate_pred / gate_rule inside (geoloc/serve/gate.py)
            P, E, p_pos, ans = self.gate.decide(pd.DataFrame([sig]), self.cfg["scoring"], self.cfg["decide"])
        info.update({"signals": sig, "P": P[0].tolist(), "E": float(E[0]), "gate_confidence": float(p_pos[0])})
        why = f"E={E[0]:+.2f} > 0" if bool(ans[0]) else f"E={E[0]:+.2f} <= 0"     # the base gate's rule
        if self.va is not None:                                                    # Venn-Abers V5 / V7 (+ the decide overrides)
            with budget.stage("va"), determinism.one_thread():                  # stages va_feat / va_pred inside (geoloc/serve/va.py)
                a2, i2 = VA.apply(bool(ans[0]), sig, self.va, self.cfg.get("decide"), self.log, candidates=info.get("dino_candidates"))
            ans = np.array([a2])
            info.update(i2)
            why = VA.reason(a2, float(E[0]), i2)
        elif overrides.active(self.cfg.get("decide")):                             # the base gate decides (the V7 file did not load): its overrides
            a2, i2 = overrides.apply(bool(ans[0]), sig, self.cfg.get("decide"))
            ans = np.array([a2])
            info.update(i2)
            why = overrides.reason(a2, float(E[0]), i2)
        if bool(ans[0]):
            return Answer("match", float(lat), float(lon), float(p_pos[0]), why, info)
        return Answer("no_match", float(lat), float(lon), float(p_pos[0]), why, info)


# ---- per-frame diagnostics: informational only, computed from results that already exist, never fed back ----------------

def coarse_lists(res, ccfg: dict) -> dict:
    """The coarse candidates of one image, for Answer.info:
      dino_candidates  the DINOv2 list in its own order: [{rank, e, n, score}] (the CFOG pool of K peaks when coarse.cfog is on, else the
                       nms.top_k peaks verify gets); e, n in the map's UTM zone (info["epsg"]). With CFOG each entry also has cfog (the
                       candidate's CFOG score that the rerank fused, None where CFOG gave none) and fused (the rerank's fused score)
      cfog_order       the DINOv2 ranks of the whole pool in the order after the CFOG rerank ([] without CFOG). It is recomputed from the pool
                       with the rerank's own zscore / fuse, and cfog_order_ok says that its first entries are the peaks verify received.
      rerank_descriptor the descriptor the rerank used (cfog | mind | cfog+mind, coarse.rerank.descriptor; shipped: cfog+mind; '' without a rerank): the cfog / fused
                       numbers and the gate's cfog_top1_* signals are that descriptor's."""
    if res is None or not res.peaks:
        return {"dino_candidates": [], "cfog_order": [], "cfog_order_ok": True, "rerank_descriptor": ""}
    pool = getattr(res, "cfog_pool", None)
    if not pool:
        return {"dino_candidates": [{"rank": i + 1, "e": float(p["e"]), "n": float(p["n"]), "score": float(p["score"])}
                                    for i, p in enumerate(res.peaks)], "cfog_order": [], "cfog_order_ok": True, "rerank_descriptor": ""}
    from geoloc.coarse import cfog_rerank as C
    s = C.settings(ccfg)
    fd = s["fuse_div"]
    three = s["descriptor"] == "cfog+mind"
    keys = {"cfog": f"s_cfog_d{fd}", "mind": f"s_mind_d{fd}"} if three else {next(iter(s["alphas"])): f"s_cfog_d{fd}"}
    z = {k: C.zscore([np.nan if p.get(key) is None else p[key] for p in pool]) for k, key in keys.items()}
    fused = C.fuse_all([p["z_dino"] for p in pool], z, s["alphas"])
    order = [int(i) + 1 for i in np.argsort(-fused, kind="stable")]
    ok = order[:len(res.peaks)] == [int(p["rank_dino"]) for p in res.peaks]
    num = lambda v: None if v is None or not np.isfinite(float(v)) else float(v)          # noqa: E731 - JSON has no NaN
    # "cfog" = the 2-way descriptor's score (MIND in mind mode, as before); 3-way: "cfog" = CFOG and "mind" = MIND
    extra = (lambda p: {"cfog": num(p.get(keys["cfog"])), "mind": num(p.get(keys["mind"]))}) if three else \
        (lambda p: {"cfog": num(p.get(f"s_cfog_d{fd}"))})
    return {"dino_candidates": [{"rank": int(p["rank_dino"]), "e": float(p["e"]), "n": float(p["n"]), "score": float(p["score"]),
                                 **extra(p), "fused": num(f)} for p, f in zip(pool, fused)],
            "cfog_order": order, "cfog_order_ok": bool(ok), "rerank_descriptor": str(getattr(res, "rerank_descriptor", s["descriptor"]))}


def verify_lists(v) -> dict:
    """The verification of one image, for Answer.info: verify_checks = every candidate tried, in the order tried ([{rank, e, n, inliers, verified}];
    rank = the candidate's rank in the list verify received, e, n = its coarse centre), verify_best = the index of the chosen check (None),
    candidates_tried, early_exit = the loop stopped at a candidate with >= verify.early_exit_inliers inliers (the stage trace's flag)."""
    tr = budget.current
    return {"verify_checks": [{"rank": int(c.rank), "e": float(c.e), "n": float(c.n), "inliers": int(c.n_inliers), "verified": bool(c.verified)}
                              for c in v.checks],
            "verify_best": None if v.best is None else int(v.best), "candidates_tried": len(v.checks),
            "early_exit": bool(tr is not None and tr.flags.get("early_exit"))}
