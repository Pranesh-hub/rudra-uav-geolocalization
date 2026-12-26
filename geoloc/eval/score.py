"""Competition scoring: geodesic error -> score band -> points, and summary metrics.

Two scoring modes (config `scoring.mode`):

    metres (default; UAV-VisLoc, legacy placeholder table)
        bins: [{max_error_m: 100, points: 8}, {max_error_m: 250, points: 4}, ...]
        beyond_points: points when the error is >= the last bin edge
        no_match_points: points for a no_match answer
        Band edges are half-open [lo, hi): 99.9 m is in the first band, exactly 100 m in the
        second.
    sigma (official problem statement v2; Thermal-UAV)
        sigma = sqrt(floor_m^2 + (gsd_mult * GSD)^2) m per image, GSD = max(h, min_altitude_m) / f
        sigma.bands: [{max_sigma: 1, points: 10}, {max_sigma: 2, points: 6}, ...]
        sigma.beyond_points (-20), sigma.no_match_points (0)
        Bands are closed on the upper side: error <= 1 sigma -> +10, exactly 8 sigma -> 0,
        just above -> -20 (sigma.boundary: inclusive).
        Accuracy score = total points / (max_points * N), floored at 0; final score = 60 x that.

One contract for every function below: the "error" argument is in the UNIT of the scoring
(`scoring_unit`: metres, or multiples of the image's sigma). `error_units(err_m, sigma_m,
scoring)` converts; callers that hold both keep them apart (`err_m` for reports in metres,
`err_score` for points). Nothing outside this module reads `scoring["bins"]` or
`scoring["sigma"]` directly.
"""

import numpy as np
import pandas as pd
from pyproj import Geod

GEOD = Geod(ellps="WGS84")


def geodesic_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """WGS84 geodesic distance in metres (NaN where any input is NaN)."""
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(
        *(np.asarray(a, float) for a in (lat1, lon1, lat2, lon2)))
    ok = np.isfinite(lat1) & np.isfinite(lon1) & np.isfinite(lat2) & np.isfinite(lon2)
    out = np.full(lat1.shape, np.nan)
    _, _, d = GEOD.inv(lon1[ok], lat1[ok], lon2[ok], lat2[ok])
    out[ok] = d
    return out


# ---- the scoring table, in the unit of the mode ----------------------------------------------

def scoring_mode(scoring: dict) -> str:
    """'metres' (default) or 'sigma'."""
    mode = scoring.get("mode", "metres")
    if mode not in ("metres", "sigma"):
        raise ValueError(f"scoring.mode must be metres or sigma, got {mode!r}")
    return mode


def is_sigma(scoring: dict) -> bool:
    return scoring_mode(scoring) == "sigma"


def band_edges(scoring: dict) -> list[float]:
    """Upper edge of every answer band but the last ('beyond'), in the scoring's unit."""
    if is_sigma(scoring):
        return [float(b["max_sigma"]) for b in scoring["sigma"]["bands"]]
    return [float(b["max_error_m"]) for b in scoring["bins"]]


def band_point_values(scoring: dict) -> np.ndarray:
    """Points per answer band, then the beyond band (len(edges) + 1 values)."""
    if is_sigma(scoring):
        sg = scoring["sigma"]
        return np.array([b["points"] for b in sg["bands"]] + [sg["beyond_points"]], float)
    return np.array([b["points"] for b in scoring["bins"]] + [scoring["beyond_points"]], float)


def no_match_points(scoring: dict) -> float:
    return float(scoring["sigma"]["no_match_points"] if is_sigma(scoring)
                 else scoring["no_match_points"])


def _inclusive(scoring: dict) -> bool:
    """Band edges closed on the upper side (sigma mode), else half-open [lo, hi)."""
    if not is_sigma(scoring):
        return False
    b = scoring["sigma"].get("boundary", "inclusive")
    if b not in ("inclusive", "exclusive"):
        raise ValueError(f"scoring.sigma.boundary must be inclusive or exclusive, got {b!r}")
    return b == "inclusive"


def band_index(error, scoring: dict) -> np.ndarray:
    """Band of each error: 0 = first band, ..., len(edges) = beyond. NaN -> beyond."""
    err = np.nan_to_num(np.asarray(error, float), nan=np.inf)
    edges = np.array(band_edges(scoring), float)
    # side="left": error == edge stays in that band (better); "right": moves to the next
    return np.searchsorted(edges, err, side="left" if _inclusive(scoring) else "right")


def require_metres(scoring: dict, what: str) -> None:
    """Guard for the UAV-VisLoc tools that report in metres only."""
    if is_sigma(scoring):
        raise ValueError(f"{what} reports in metres (scoring.mode: metres); sigma scoring runs "
                         "through the sigma scorer")


def band_labels(scoring: dict) -> list[str]:
    """Human-readable band names: ['<100', '100-250', '250-500', '>=500'] (metres) or
    ['<=1s', '1-2s', '2-4s', '4-8s', '>8s'] (sigma)."""
    edges = band_edges(scoring)
    if is_sigma(scoring):
        labels, lo = [], 0.0
        for hi in edges:
            labels.append(f"<={hi:g}s" if lo == 0 else f"{lo:g}-{hi:g}s")
            lo = hi
        return labels + [f">{edges[-1]:g}s"]
    labels, lo = [], 0
    for hi in edges:
        labels.append(f"<{hi:g}" if lo == 0 else f"{lo:g}-{hi:g}")
        lo = hi
    return labels + [f">={edges[-1]:g}"]


def points_for_error(error, scoring: dict) -> tuple[np.ndarray, np.ndarray]:
    """(points, band label) for each error (in the scoring's unit), as if every row were
    answered. Metres: half-open bands. Sigma: an error exactly on an edge takes the better band."""
    idx = band_index(error, scoring)
    labels = np.array(band_labels(scoring), dtype=object)
    return band_point_values(scoring)[idx], labels[idx]


# ---- sigma: the per-image tolerance -------------------------------------------------------------

def gsd_m(altitude_m, f_px, scoring: dict) -> np.ndarray:
    """GSD in m/px = max(altitude, sigma.min_altitude_m) / f. Altitude and f may be arrays."""
    h = np.maximum(np.asarray(altitude_m, float), float(scoring["sigma"]["min_altitude_m"]))
    return h / np.asarray(f_px, float)


def sigma_m(altitude_m, f_px, scoring: dict) -> np.ndarray:
    """sigma = sqrt(floor_m^2 + (gsd_mult * GSD)^2) metres (problem statement v2)."""
    sg = scoring["sigma"]
    g = gsd_m(altitude_m, f_px, scoring)
    return np.sqrt(float(sg["floor_m"]) ** 2 + (float(sg["gsd_mult"]) * g) ** 2)


def focal_px(camera_ids, cameras: dict, scoring: dict, which: str | None = None) -> np.ndarray:
    """Focal length in pixels for each image, for the sigma camera `which` (default:
    scoring.sigma.camera): 'dataset' = each image's own camera (cameras yaml, from hfov_deg and
    width_px), 'competition' = sigma.competition_f_px for all, else a camera id of the file."""
    from geoloc.geometry.camera import intrinsics_from_config
    sg = scoring["sigma"]
    which = which or sg.get("camera", "dataset")
    ids = np.asarray(camera_ids, dtype=object)
    if which == "competition":
        return np.full(len(ids), float(sg["competition_f_px"]))
    if which != "dataset" and which not in cameras:
        raise ValueError(f"scoring.sigma.camera {which!r}: not dataset, competition or a camera "
                         f"of the cameras file ({sorted(cameras)})")
    f = {c: float(intrinsics_from_config(cameras[c])[0, 0]) for c in cameras
         if cameras[c].get("hfov_deg") is not None}
    out = np.full(len(ids), np.nan)
    for i, c in enumerate(ids):
        key = c if which == "dataset" else which
        out[i] = f.get(key, np.nan)
    return out


def error_units(err_m, sigma_m_, scoring: dict) -> np.ndarray:
    """The error in the scoring's unit: metres as given, or err_m / sigma_m (NaN stays NaN)."""
    err = np.asarray(err_m, float)
    if not is_sigma(scoring):
        return err
    return err / np.asarray(sigma_m_, float)


def score_errors(err_m, sigma_m_, scoring: dict, answered=None) -> pd.DataFrame:
    """Per image: err_m, err_sigma (NaN in metres mode), band, points. answered (bool, default
    all True): unanswered rows are 'no_match' with the no-match points. One vectorised function
    behind every points number of the project."""
    err_m = np.asarray(err_m, float)
    n = len(err_m)
    sig = np.full(n, np.nan) if sigma_m_ is None else np.asarray(sigma_m_, float)
    units = error_units(err_m, sig, scoring)
    pts, band = points_for_error(units, scoring)
    ans = np.ones(n, bool) if answered is None else np.asarray(answered, bool)
    return pd.DataFrame({
        "err_m": err_m, "err_sigma": err_m / sig if is_sigma(scoring) else np.full(n, np.nan),
        "band": np.where(ans, band, "no_match"),
        "points": np.where(ans, pts, no_match_points(scoring))})


def accuracy_score(points, scoring: dict) -> float:
    """Total points / (max points per image * N), floored at 0 (problem statement v2). N counts
    no-match images too. NaN for an empty set."""
    pts = np.asarray(points, float)
    if not len(pts):
        return float("nan")
    return float(max(pts.sum() / (band_point_values(scoring).max() * len(pts)), 0.0))


def final_score(points, scoring: dict) -> float:
    """60 x the accuracy score (sigma.final_scale, default 60)."""
    scale = float(scoring.get("sigma", {}).get("final_scale", 60))
    return scale * accuracy_score(points, scoring)


def summarize(rows: pd.DataFrame, scoring: dict) -> dict:
    """Metrics for a set of scored rows.

    accuracy_answered and within_* are fractions of the ANSWERED rows; error percentiles
    are over answered rows too. mean_score is per image (answered or not).
    """
    require_metres(scoring, "summarize")
    n = len(rows)
    ans = rows[rows.answered]
    err = ans.error_m.to_numpy()
    first_edge = scoring["bins"][0]["max_error_m"]
    out = {
        "n": n,
        "answered": int(len(ans)),
        "answer_rate": len(ans) / n if n else np.nan,
        "total_score": float(rows.points.sum()),
        "mean_score": float(rows.points.mean()) if n else np.nan,
        "accuracy_answered": float(np.mean(err < first_edge)) if len(ans) else np.nan,
    }
    for edge in (b["max_error_m"] for b in scoring["bins"]):
        out[f"within_{edge:g}m"] = float(np.mean(err < edge)) if len(ans) else np.nan
    for q in (50, 75, 90):
        out[f"error_p{q}_m"] = float(np.percentile(err, q)) if len(ans) else np.nan
    return out


def earns_points(error, scoring: dict) -> np.ndarray:
    """(N,) bool: answering would earn more than no_match (error within the last band edge: below
    it in metres, at most 4 sigma with the v2 table, where the 4-8 sigma band earns 0).
    `error` in the scoring's unit. NaN (no position) never earns points. The single oracle
    definition of the project."""
    pts, _ = points_for_error(error, scoring)
    return pts > no_match_points(scoring)


def recall_at_k(cands: pd.DataFrame, truth: pd.DataFrame, ks, ds) -> pd.DataFrame:
    """Recall@K within d metres: fraction of images with any candidate of rank <= K within d.

    cands: name, rank (1 = best), latitude, longitude, score. Images without candidates count
    as misses. Returns a table indexed by K with one column per d.
    """
    c = cands.merge(truth[["name", "lat", "lon"]], on="name", how="inner")
    c["error_m"] = geodesic_m(c.lat, c.lon, c.latitude, c.longitude)
    n = len(truth)
    table = {}
    for d in ds:
        col = {}
        for k in ks:
            hit = c[(c["rank"] <= k) & (c.error_m < d)].name.nunique()
            col[k] = hit / n if n else np.nan
        table[f"within_{d:g}m"] = col
    out = pd.DataFrame(table)
    out.index.name = "K"
    return out


def top_k_min_error_m(cands: pd.DataFrame, truth: pd.DataFrame, k: int) -> np.ndarray:
    """(len(truth),) smallest geodesic error in metres among each image's candidates of rank
    <= k (NaN for an image without a candidate), in truth row order. truth: name, lat, lon."""
    c = cands[cands["rank"] <= k].merge(truth[["name", "lat", "lon"]], on="name", how="inner")
    c = c.assign(error_m=geodesic_m(c.lat, c.lon, c.latitude, c.longitude))
    best = c.groupby("name").error_m.min()
    return truth["name"].map(best).to_numpy(float)


# ---- policies: points of an answer / no_match decision per image ----------------------------

def policy_points(answer, error, scoring: dict) -> np.ndarray:
    """(N,) points per image when `answer` is the decision; `error` in the scoring's unit, NaN
    (no position) counts as beyond."""
    pts, _ = points_for_error(error, scoring)
    return np.where(np.asarray(answer, bool), pts, no_match_points(scoring))


def band_keys(scoring: dict) -> list[str]:
    """Column suffixes of the scoring bands. Metres: lt<e0>, <e0>_<e1>, ..., gt<eN>, no_match
    (lt100, 100_250, 250_500, gt500, no_match). Sigma: le<e0>s, <e0>s_<e1>s, ..., gt<eN>s,
    no_match (le1s, 1s_2s, 2s_4s, 4s_8s, gt8s, no_match). Band columns are n_<key> and
    pct_<key>."""
    edges = band_edges(scoring)
    if is_sigma(scoring):
        return [f"le{edges[0]:g}s"] + [f"{a:g}s_{b:g}s" for a, b in zip(edges, edges[1:])] \
            + [f"gt{edges[-1]:g}s", "no_match"]
    return [f"lt{edges[0]:g}"] + [f"{a:g}_{b:g}" for a, b in zip(edges, edges[1:])] \
        + [f"gt{edges[-1]:g}", "no_match"]


def band_counts(answer, error, scoring: dict) -> dict:
    """Counts per band among answered images plus no_match, keyed n_<band_keys> (n_lt100, ...,
    n_gt500, n_no_match; or n_le1s, ..., n_gt8s, n_no_match). `error` in the scoring's unit."""
    answer = np.asarray(answer, bool)
    idx = band_index(error, scoring)
    keys = [f"n_{k}" for k in band_keys(scoring)]
    out = {k: int((answer & (idx == j)).sum()) for j, k in enumerate(keys[:-1])}
    out[keys[-1]] = int((~answer).sum())
    return out

