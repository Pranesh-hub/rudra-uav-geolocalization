"""Cloud mask of a raw thermal UAV frame (serve.cloud_mask).

    mask, info = cloud_mask(raw_u16, alt_m)          # mask (H, W) bool, True = cloud; info: fraction, levels
    mask, info = cloud_mask(raw_u16, alt_m, {"core_counts": 500.0})

How serve uses it: with serve.cloud_mask.enabled, geoloc.serve.locator computes the mask of each raw frame before the coarse
search, undistorts it like the frame, and hands it to geoloc.normalize (set_frame_invalid) for that frame only. The masked pixels
are then invalid in the warped top-down frame, so the coarse search, the canvas verify and the render match
(geoloc.verify.render_match) all skip them. The shipped config turns it on from min_alt_m 2000 (AGL).

The idea, in plain words:
- A cloud between the camera and the ground is COLD, so in the thermal frame it is a large region much darker than the ground
  around it. Its cold shadow on the ground looks the same.
- The camera itself darkens the frame towards the edges (vignetting, not always centred). So first a smooth surface is fitted
  along the BRIGHT ground (an upper envelope: pixels below it barely count, so clouds do not pull it down) and subtracted.
- The flattened frame is blurred (clouds are large) and every pixel gets a "deficit": how many raw counts it lies below the
  ground level (a high percentile of the blurred frame).
- Two levels: a cloud needs a core more than `core_counts` below the ground (set by eye on real Pokhran frames: clear ground never
  went much below ~400 counts, thick cloud went 450-1000), away from the vignetted corners; it is then grown out to `edge_counts`
  to take its soft edges. Small regions are dropped, gaps closed, and a small margin added.
- Below `min_alt_m` nothing is masked: the dark blobs in low frames are vegetation, not clouds.

Limits (seen by eye on real Pokhran frames, not a fit): thin wispy clouds stay unmasked (their depth overlaps darker
ground); cloud in a corner with no ground next to it is under-masked (the envelope can sag there); about 23 ms per 320 x 256
frame on one CPU core. The counts assume the organisers' camera (uint16 raw, as in the Pokhran kit).

All settings are in DEFAULTS; the keys of the serve config's serve.cloud_mask block (except `enabled`) override them per call.
"""

import cv2
import numpy as np

DEFAULTS = {
    "min_alt_m": 500.0,      # no cloud mask below this altitude
    "degree": 3,             # degree of the 2-D polynomial ground envelope (vignetting + slow ground trends)
    "below_weight": 0.02,    # weight of pixels below the envelope in its fit (clouds do not pull it down)
    "iters": 12,             # reweighting rounds of the envelope fit
    "blur_frac": 0.03,       # Gaussian sigma of the large-scale blur, as a fraction of the frame width
    "ground_pct": 95.0,      # ground level = this percentile of the blurred, flattened frame
    "core_counts": 450.0,    # a cloud core is this many raw counts below the ground (clear Pokhran frames: at most ~400)
    "edge_counts": 250.0,    # the cloud is grown out to this level (its soft edges)
    "core_radius": 0.85,     # cores only inside this normalised radius (the corners are vignetted)
    "min_core_frac": 0.005,  # a cloud needs at least this fraction of the frame as core
    "min_area_frac": 0.02,   # ... and at least this fraction in total
    "margin_px": 4,          # grow the mask by this many pixels
}


def _poly_terms(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    """Columns x^i y^j with i + j <= degree (x, y in -1..1), plus r^4 and r^6 for the steep fall-off in the corners."""
    r2 = (x * x + y * y) / 2
    cols = [x ** i * y ** j for i in range(degree + 1) for j in range(degree + 1 - i)]
    return np.stack(cols + [r2 ** 2, r2 ** 3], axis=-1)


def ground_envelope(g: np.ndarray, degree: int, below_weight: float, iters: int, step: int = 4) -> np.ndarray:
    """Smooth surface S(x, y) that runs along the BRIGHT ground (an upper envelope), per pixel.

    A low-order 2-D polynomial is fitted to a sub-sampled frame by weighted least squares; after each fit, pixels BELOW the surface
    (clouds, cloud shadows, dark ground) get the small weight `below_weight`, pixels above it weight 1. So the surface follows the
    vignetting of the camera (smooth, not necessarily centred) and the warm ground, and is not pulled down by clouds even when they
    cover most of the frame. Returns an (H, W) float32 image."""
    h, w = g.shape
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    xn, yn = xs / (w - 1) * 2 - 1, ys / (h - 1) * 2 - 1
    A = _poly_terms(xn.ravel(), yn.ravel(), degree)
    v = g[0:h:step, 0:w:step].ravel()
    wt = np.ones_like(v)
    for _ in range(iters):
        sw = np.sqrt(wt)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], v * sw, rcond=None)
        wt = np.where(v >= A @ coef, 1.0, below_weight)
    yy, xx = np.mgrid[0:h, 0:w]
    full = _poly_terms(xx / (w - 1) * 2 - 1, yy / (h - 1) * 2 - 1, degree) @ coef
    return full.astype(np.float32)


def cloud_mask(raw: np.ndarray, alt_m: float, cfg: dict | None = None) -> tuple[np.ndarray, dict]:
    """(mask, info) for one raw frame (any integer or float gray image). mask: True = cloud (or cloud shadow).
    info: fraction (of the frame), ground (level, raw counts), deficit map (raw counts, for previews), core_frac."""
    c = {**DEFAULTS, **(cfg or {})}
    g = raw.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    h, w = g.shape
    empty = np.zeros((h, w), bool)
    if alt_m < c["min_alt_m"]:
        return empty, {"fraction": 0.0, "skipped": "below min_alt_m"}

    flat = g - ground_envelope(g, c["degree"], c["below_weight"], c["iters"])   # bright ground about 0, clouds well below
    big = cv2.GaussianBlur(flat, (0, 0), c["blur_frac"] * w)
    # the ground level = a high percentile of the blurred, flattened frame (clouds covering even most of the frame stay below it)
    ground = float(np.percentile(big, c["ground_pct"]))
    deficit = ground - big                                                      # how far below the ground, in raw counts

    # two levels (hysteresis): a cloud needs a CORE far below the ground, away from the vignetted corners, and big enough;
    # it is then grown out to the weaker level to take its soft edges
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - (w - 1) / 2) / ((w - 1) / 2)) ** 2 + ((yy - (h - 1) / 2) / ((h - 1) / 2)) ** 2) / np.sqrt(2)
    seed = (deficit > c["core_counts"]) & (r < c["core_radius"])
    grow = (deficit > c["edge_counts"]).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grow, connectivity=8)
    seed_area = np.bincount(lab.ravel(), weights=seed.ravel().astype(np.float64), minlength=n)
    keep = np.zeros(n, bool)
    keep[1:] = (seed_area[1:] >= c["min_core_frac"] * h * w) & (stats[1:, cv2.CC_STAT_AREA] >= c["min_area_frac"] * h * w)
    m = keep[lab].astype(np.uint8)
    if m.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    if c["margin_px"] > 0 and m.any():
        d = 2 * c["margin_px"] + 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    mask = m.astype(bool)
    return mask, {"fraction": float(mask.mean()), "ground": ground, "deficit": deficit,
                  "core_frac": float(seed.mean())}
