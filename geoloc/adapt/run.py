"""The adaptation as `code/preprocess` runs it: W refit, then the V7 gate fit on the new W, then `preprocess/adapted/`.

    adapt(paths, cfg, kit, epsg, log) -> {"accepted": bool, "reason": str, ...}      # the summary the preprocess manifest records

Needs the preprocess outputs of this run (features, map, DEM, manifest.json: the serve start-up reads them) and the synthetic kit
(geoloc.preprocess.synth). Config `preprocess.adapt` (absent = no adaptation):

    adapt:
      w:    {frames: 600, eval_frames: 150, steps: 1200, lam: 1.0, l2: 0.01, tau: 0.01, tf: 0.5, lr: 0.0005, min_eval: 50, seed: 0}
      gate: {frames: 1400, min_rows: 300, min_wrong: 20, max_wrong_frac: 0.01}
      split: {group_m: 10000, holdout_every: 3}

What it writes (geoloc.serve.adapted reads it):

    preprocess/adapted/query_transform/all.npz   the W the gate was fitted with: the refitted W when the held-out test accepted it, else a copy of
                                                 the shipped W (then only the gate is adapted)
    preprocess/adapted/<decide.va_gate.file>     the V7 gate fitted on the signals of the frames run with that W (only when it passed its test)
    preprocess/adapted/manifest.json             accepted = the gate passed (the pair is then complete), the sha256 of both files, the numbers of both
                                                 tests, the split; written LAST, and also when nothing was accepted (then with the reason, no files)

Nothing in here may fail the preprocess: every exception ends in `accepted: false` with the reason and the shipped pair stays in use.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import traceback
from pathlib import Path

from geoloc.adapt import frames as F
from geoloc.adapt import gatefit, wfit

SPLIT_DEFAULTS = {"group_m": 10000.0, "holdout_every": 3}


def _strip_times(x):
    """The manifest holds no wall-clock numbers (same inputs, same bytes where the GPU allows): drop every key that starts with `seconds`."""
    if isinstance(x, dict):
        return {k: _strip_times(v) for k, v in x.items() if not k.startswith("seconds")}
    if isinstance(x, list):
        return [_strip_times(v) for v in x]
    return x


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _start(paths, cfg, art, log):
    from geoloc.serve import server
    return server.startup(paths, log, cfg=cfg, artifacts=art, return_locator=True)


def _write_manifest(root: Path, man: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(_strip_times(man), indent=1, sort_keys=True))


def adapt(paths, cfg: dict, kit, epsg: int, log) -> dict:
    """Run both steps on the kit; returns the summary (accepted, reason). Never raises (except KeyboardInterrupt / SystemExit)."""
    from geoloc.serve import adapted
    from geoloc.serve import va as VA
    acfg = (cfg.get("preprocess") or {}).get("adapt") or {}
    pre = Path(paths.preprocess)
    root = pre / adapted.ADAPTED_DIR
    work = pre / ".work" / "adapt"
    shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    t0 = time.time()
    man: dict = {"accepted": False, "format": 1}
    loc = None
    try:
        bad = set(acfg) - {"w", "gate", "split"}
        if bad:
            raise ValueError(f"preprocess.adapt: unknown keys {sorted(bad)}")
        sc = {**SPLIT_DEFAULTS, **(acfg.get("split") or {})}
        ws, gs = wfit.settings(acfg.get("w")), gatefit.settings(acfg.get("gate"))
        vs = VA.settings(cfg.get("decide"))
        if vs is None:
            raise F.AdaptSkipped("decide.va_gate is not enabled: there is no V7 gate to adapt")
        rows = F.read_rows(kit)
        sp = F.split(rows, epsg, float(sc["group_m"]), int(sc["holdout_every"]), int(ws["frames"]), int(ws["eval_frames"]))
        man["split"] = {"frames": len(rows), "squares": sp.groups, "held_out_squares": sp.held_groups, "group_m": float(sc["group_m"]),
                        "w_fit": len(sp.w_fit), "w_eval": len(sp.w_eval), "gate_fit": len(sp.gate_fit), "gate_eval": len(sp.gate_eval)}
        log(f"adapt: {man['split']}")
        shipped = adapted.shipped_pair(paths, cfg, "adaptation start")
        w0 = Path(shipped.transform_dir) / "all.npz"
        man["base"] = {"w_sha256": _sha(w0), "gate_sha256": _sha(shipped.gate_path)}

        # 1. W
        loc = _start(paths, cfg, shipped, log)
        cinfo = wfit.cache_w(loc, kit, sp, work, ws, log)
        w_cfg = loc.cfg
        del loc                                          # the fit needs the GPU memory the engines hold
        loc = None
        F.free_gpu()
        rec_w = wfit.fit_w(w_cfg, cinfo, work, ws, w0, pre / "features", log)
        man["w"] = rec_w
        use_dir = work / "query_transform" if rec_w["accepted"] else Path(shipped.transform_dir)

        # 2. the V7 gate, on the signals of the frames run with that W
        art = adapted.Resolved(str(use_dir), shipped.gate_path, "shipped", "adaptation: fitting the gate")
        loc = _start(paths, cfg, art, log)
        rec_g = gatefit.fit_and_test(loc, kit, sp, work, gs, shipped.gate_path, vs["file"], log)
        man["gate"] = rec_g
        del loc
        loc = None
        F.free_gpu()

        # 3. the pair
        if rec_g["accepted"]:
            (root / "query_transform").mkdir(parents=True, exist_ok=True)
            shutil.copy2(use_dir / "all.npz", root / adapted.TRANSFORM_REL)
            shutil.copy2(work / vs["file"], root / vs["file"])
            man["files"] = {adapted.TRANSFORM_REL: _sha(root / adapted.TRANSFORM_REL), vs["file"]: _sha(root / vs["file"])}
            man["accepted"] = True
            man["reason"] = ("refitted W + refitted V7 gate" if rec_w["accepted"] else "shipped W (the refit was rejected) + refitted V7 gate")
        else:
            man["reason"] = f"gate: {rec_g.get('reason')}"
    except F.AdaptSkipped as e:
        man["reason"] = f"skipped: {e}"
        log(f"adapt: SKIPPED, the shipped W + gate pair stays: {e}")
    except Exception as e:                                                       # noqa: BLE001 - a failed adaptation costs nothing but the adaptation
        man["reason"] = f"failed: {type(e).__name__}: {str(e)[:300]}"
        log(f"adapt: FAILED, the shipped W + gate pair stays: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    finally:
        del loc
        F.free_gpu()
    if not man["accepted"]:
        shutil.rmtree(root, ignore_errors=True)
    _write_manifest(root, man)
    log(f"adapt: {'ACCEPTED' if man['accepted'] else 'NOT ACCEPTED'} ({man.get('reason')}), {time.time() - t0:.0f} s -> {root}")
    return {"accepted": bool(man["accepted"]), "reason": man.get("reason", ""), "files": man.get("files", {})}
