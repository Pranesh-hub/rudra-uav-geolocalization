"""Step 2 of the adaptation: fit the V7 answer gate (geoloc/confidence/va_gate.py) on synthetic frames of the released map, AFTER W.

The gate's inputs are signals of the whole pipeline (coarse scores, matches, the precision chain's agreement ...), and they move with W. So the
frames are run through the full serve path (decode, coarse, verify, precision chain; geoloc.serve.locator.Locator.locate, no deadline) with the W
of this run, the signals and the coarse candidate list are collected per frame, the label is the official sigma band of the error against the
truth (the camera position the kit was rendered from), and the gate is fitted exactly as the shipped one was
(variant V7, `--no-timing`: no wall-clock feature, so a decision never depends on the hardware's speed).

The frames are the ones W was NOT fitted on (geoloc.adapt.frames.split). A fifth to a third of them lie in other 10 km squares of the map than
the rest and are held out: the fitted gate and the SHIPPED gate both decide on them, on the same signals, and the new gate is accepted only if
  * it earns at least the points the shipped gate earns there, and
  * its wrong answers (> 8 sigma, -20 each) are at most `max_wrong_frac` of the frames it answers.
The acceptance numbers are on synthetic frames: they say the fit is sound, not that the pair is better on real flights (that is measured outside
the preprocess, on real frames).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.adapt import frames as F

DEFAULTS = {"frames": 1400, "min_rows": 300, "min_wrong": 20, "max_wrong_frac": 0.01}


def settings(gcfg: dict | None) -> dict:
    """The `preprocess.adapt.gate` block with defaults; unknown keys are errors."""
    bad = set(gcfg or {}) - set(DEFAULTS)
    if bad:
        raise ValueError(f"preprocess.adapt.gate: unknown keys {sorted(bad)}")
    return {**DEFAULTS, **(gcfg or {})}


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def collect(loc, kit, rows: list[dict], log) -> pd.DataFrame:
    """One row per kit row: the serve path's answer scored against the truth, in a per-frame table (the columns va_gate reads:
    sig_*, sigma_m, dino_candidates, has_position) plus err_sigma and band. A frame whose run raises is kept without a position."""
    from geoloc.eval.score import band_index, geodesic_m, score_errors
    from geoloc.serve import determinism
    scoring = loc.cfg["scoring"]
    out, t0, failed = [], time.time(), 0
    for i, row in enumerate(rows):
        determinism.reseed()
        rec = {"filename": row["filename"], "lat_true": float(row["lat_gtruth"]), "lon_true": float(row["lon_gtruth"])}
        try:
            ans = loc.locate(row, F.image_path(kit, row))
            info = ans.info or {}
            sig = info.get("signals") or {}
            rec.update({f"sig_{k}": _f(v) for k, v in sig.items()})
            rec["sigma_m"] = _f(sig.get("sigma_m"))
            rec["dino_candidates"] = json.dumps(info.get("dino_candidates") or [])
            rec["lat"], rec["lon"] = _f(ans.lat), _f(ans.lon)
            rec["status"] = ans.status
        except Exception as e:                                                  # noqa: BLE001 - one frame must not end the adaptation
            failed += 1
            log(f"adapt/gate: {row['filename']} failed: {type(e).__name__}: {str(e)[:120]}")
            rec.update({"sigma_m": float("nan"), "dino_candidates": "[]", "lat": float("nan"), "lon": float("nan"), "status": "error"})
        out.append(rec)
        if (i + 1) % 100 == 0:
            log(f"adapt/gate: {i + 1}/{len(rows)} frames, {(time.time() - t0) / (i + 1):.1f} s/frame, {failed} failed")
    df = pd.DataFrame(out)
    df["has_position"] = (np.isfinite(df.lat.to_numpy(float)) & np.isfinite(df.lon.to_numpy(float)) & np.isfinite(df.sigma_m.to_numpy(float)))
    err = np.where(df.has_position, geodesic_m(df.lat_true, df.lon_true, df.lat.fillna(0), df.lon.fillna(0)), np.nan)
    df["err_m"] = err
    df["err_sigma"] = score_errors(err, df.sigma_m, scoring, answered=df.has_position.to_numpy(bool))["err_sigma"].to_numpy(float)
    df["band"] = band_index(df.err_sigma.to_numpy(float), scoring)
    return df


def points_of(df: pd.DataFrame, answer: np.ndarray, scoring: dict) -> dict:
    """Official points of answering `answer` (bool per row), counts n (rows), answered, wrong (> 8 sigma). Rows without a position are never answered."""
    from geoloc.eval.score import band_point_values
    pts = band_point_values(scoring)[df.band.to_numpy(int)]
    a = np.asarray(answer, bool) & df.has_position.to_numpy(bool)
    return {"n": int(len(df)), "answered": int(a.sum()), "wrong": int((a & (df.band.to_numpy(int) == 4)).sum()), "points": float(pts[a].sum())}


def fit_gate(df_fit: pd.DataFrame, scoring: dict, which: str = "all"):
    """(VAGate, dropped timing columns) fitted on the rows of df_fit that have a position, V7 features without the timing ones."""
    from geoloc.confidence.va_gate import VAGate, build_X, timing_columns
    X = build_X(df_fit, which)
    dropped = timing_columns(X)
    X = X.drop(columns=dropped)
    ok = df_fit.has_position.to_numpy(bool)
    return VAGate(which).fit(X[ok].reset_index(drop=True), df_fit.band.to_numpy(int)[ok]), dropped


def decide_gate(g, df: pd.DataFrame, which: str = "all") -> np.ndarray:
    """The gate's answer per row (E > 0, a position, at least one candidate checked), as the serve decides."""
    from geoloc.confidence.va_gate import build_X, decide
    return decide(g.score(build_X(df, which)), df)


def accept(new: dict, shipped: dict, max_wrong_frac: float) -> tuple[bool, str]:
    """new / shipped: points_of() on the held-out rows. The rule is in the module doc."""
    if new["points"] < shipped["points"]:
        return False, f"held-out points {new['points']:.0f} < the shipped gate's {shipped['points']:.0f} (n={new['n']})"
    if new["wrong"] > max_wrong_frac * max(new["answered"], 1):
        return False, f"held-out wrong answers {new['wrong']} of {new['answered']} answered exceed {max_wrong_frac:.1%} (n={new['n']})"
    return True, (f"held-out (n={new['n']}): new gate {new['points']:.0f} points, {new['answered']} answered, {new['wrong']} wrong; "
                  f"shipped gate {shipped['points']:.0f} points, {shipped['answered']} answered, {shipped['wrong']} wrong")


def save_gate(path: Path, g, which: str, dropped: list[str], n_rows: int) -> str:
    """The same file format as the shipped gate (geoloc.confidence.va_gate.load reads it); returns its sha256."""
    import joblib
    import sklearn
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": g, "variant": "v7" if which == "all" else "v5", "features": which, "scikit_learn": sklearn.__version__, "dropped": dropped,
                 "train_runs": ["synthetic frames of the released map (code/preprocess)"], "n_rows": int(n_rows)}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_and_test(loc, kit, sp: F.Split, work: Path, gcfg: dict, shipped_gate_path, gate_name: str, log) -> dict:
    """The whole step with a started Locator (the W of this run): collect, fit, held-out test against the shipped gate. Writes work/<gate_name> when
    accepted. Returns the record for the adapted manifest."""
    from geoloc.confidence import va_gate as VG
    g_cfg = settings(gcfg)
    scoring = loc.cfg["scoring"]
    n_pool = len(sp.gate_fit) + len(sp.gate_eval)
    take_fit = sp.gate_fit[:max(0, int(g_cfg["frames"]) - len(sp.gate_eval))]
    rows = take_fit + sp.gate_eval
    t0 = time.time()
    log(f"adapt/gate: {len(take_fit)} fit frames + {len(sp.gate_eval)} held-out frames (pool {n_pool}) through the serve path")
    df = collect(loc, kit, rows, log)
    df.to_csv(work / "gate_frames.csv", index=False)
    fit_df, eval_df = df.iloc[:len(take_fit)].reset_index(drop=True), df.iloc[len(take_fit):].reset_index(drop=True)
    n_pos = int(fit_df.has_position.sum())
    n_wrong = int((fit_df.has_position & (fit_df.band == 4)).sum())
    out = {"fit_rows": int(len(fit_df)), "fit_with_position": n_pos, "fit_wrong": n_wrong, "eval_rows": int(len(eval_df)), "accepted": False,
           "seconds_collect": round(time.time() - t0, 1)}
    if n_pos < int(g_cfg["min_rows"]) or n_wrong < int(g_cfg["min_wrong"]) or n_pos - n_wrong < int(g_cfg["min_wrong"]):
        out["reason"] = (f"too little to fit on: {n_pos} fit frames with a position (need {g_cfg['min_rows']}), {n_wrong} of them wrong "
                         f"(need {g_cfg['min_wrong']} wrong and as many right)")
        return out
    g, dropped = fit_gate(fit_df, scoring)
    log(f"adapt/gate: fitted V7 on {n_pos} frames ({n_wrong} wrong), {len(g.cols)} features, dropped {dropped}")
    new = points_of(eval_df, decide_gate(g, eval_df), scoring)
    old_d = VG.load(shipped_gate_path)
    shipped = points_of(eval_df, decide_gate(old_d["model"], eval_df, old_d["features"]), scoring)
    ok, why = accept(new, shipped, float(g_cfg["max_wrong_frac"]))
    log(f"adapt/gate: held-out, new gate {json.dumps(new)}; shipped gate (same signals) {json.dumps(shipped)}")
    log(f"adapt/gate: gate {'ACCEPTED' if ok else 'REJECTED (the shipped pair is kept)'}: {why}")
    out.update({"accepted": bool(ok), "reason": why, "held_out_new": new, "held_out_shipped": shipped, "n_features": len(g.cols),
                "seconds": round(time.time() - t0, 1)})
    if ok:
        out["sha256"] = save_gate(work / gate_name, g, "all", dropped, n_pos)
    return out
