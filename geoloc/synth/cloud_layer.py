"""Procedural clouds for the synthetic thermal (LWIR) frames: a layer composited into the realism_final scene BEFORE its sensor layers
(veil, shading field, dark hook, noise, level), so the camera's look lies over the clouds as in a real frame.

`preprocess.synth.clouds` turns it on (sensor_model realism_final only). Which frames get a cloud (`draw`): a frame at or above `min_alt_m`
(default 2000 m AGL, where the serve cloud mask runs) is clouded with probability `p`; its coverage bin, coverage, cloud type and shadow are
drawn from the frame's own cloud stream (the engine's [seed, split, index, 2]), so frames without a cloud are bit-identical to a run with the
clouds off, and the poses never change.

Thermal appearance (physics, fixed a priori; no frame is read): cloud tops are much colder than sunlit ground, so in daytime a cloud is
clearly DARK in a white-hot frame, thicker parts colder; at night the difference is small and can have either sign. Thick clouds (cumulus,
stratus) are opaque in LWIR, thin parts let the ground through; cirrus is semi-transparent.

Shape: Perlin gradient noise, fractal (fBm), in two layers:
  mass     low-frequency fBm: where the clouds are (the coverage)
  detail   higher-frequency fBm + ridged turbulence: billows, holes and ragged edges
  density = mass + detail_weight * detail, mildly domain-warped
Opacity: a ramp of the density ABOVE the threshold (thin just above it, opaque only in the cores), times a maximum opacity (cumulus / stratus
0.85-1.0, cirrus 0.35-0.7), then a light Gaussian blur growing with altitude. The threshold keeps exactly `coverage` of the pixels at
>= 0.5 x the maximum opacity (the coverage definition).
Brightness: the coldness is set relative to the ground's UNFADED contrast (the style draw before the haze), not the haze-faded scene contrast
(else a high cloud fades with the ground): day 4-10x colder, night -1..+1.5x; cores colder than thin parts; its own multi-scale texture.
Shadow (day, opaque types, half of them): the ground cooled by 1-2.5x the ground contrast under a shifted, blurred copy of the cloud, where the
cloud does not cover it.
Composite (scene units = counts around the frame level):  scene' = (1 - alpha) * (ground - shadow) + alpha * cloud

`draw` draws the coverage per frame over 2-80 %.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

TYPES = ("cumulus", "stratus", "cirrus")
#            mass base cells, octaves; detail base cells, octaves, weight; ridged share; ramp width (in density std); warp; stretch
SPEC = {"cumulus": {"mass": (3, 4), "detail": (10, 5), "dw": 0.55, "ridge": 0.5, "ramp": 0.9, "warp": 0.25, "stretch": 1.0},
        "stratus": {"mass": (2, 3), "detail": (8, 5), "dw": 0.40, "ridge": 0.2, "ramp": 1.3, "warp": 0.20, "stretch": 1.0},
        "cirrus": {"mass": (2, 4), "detail": (9, 6), "dw": 0.55, "ridge": 0.6, "ramp": 1.1, "warp": 0.35, "stretch": 4.0}}
# preprocess.synth.clouds: enabled, p (share of the frames at >= min_alt_m that get a cloud), min_alt_m, coverage_bins (one bin drawn
# uniformly, then the coverage uniformly inside it), shadow_p (share of the opaque day clouds with a ground shadow)
DEFAULTS = {"enabled": False, "p": 0.5, "min_alt_m": 2000.0,
            "coverage_bins": [[0.02, 0.10], [0.10, 0.20], [0.20, 0.40], [0.40, 0.60], [0.60, 0.80]], "shadow_p": 0.5}


def settings(ccfg: dict | None) -> dict:
    """The `clouds` block with defaults; unknown keys and values out of range are errors."""
    ccfg = dict(ccfg or {})
    bad = set(ccfg) - set(DEFAULTS)
    if bad:
        raise ValueError(f"preprocess.synth.clouds: unknown keys {sorted(bad)} (known: {sorted(DEFAULTS)})")
    c = {**DEFAULTS, **ccfg}
    if not 0.0 <= float(c["p"]) <= 1.0 or not 0.0 <= float(c["shadow_p"]) <= 1.0:
        raise ValueError("preprocess.synth.clouds: p and shadow_p must be in [0, 1]")
    bins = [tuple(float(v) for v in b) for b in c["coverage_bins"]]
    if not bins or any(len(b) != 2 or not 0.0 < b[0] < b[1] < 1.0 for b in bins):
        raise ValueError("preprocess.synth.clouds.coverage_bins: a list of [lo, hi] with 0 < lo < hi < 1")
    return {**c, "enabled": bool(c["enabled"]), "p": float(c["p"]), "min_alt_m": float(c["min_alt_m"]), "coverage_bins": bins,
            "shadow_p": float(c["shadow_p"])}


def draw(rng: np.random.Generator, alt: float, condition: str, c: dict) -> dict | None:
    """This frame's cloud (type, coverage_target, condition, shadow_wanted, bin), or None for a clear frame. `c` = settings(...).
    The draws always happen in the same order (5 numbers), so the rest of the stream is the same whatever the outcome."""
    u, ub, uc, ut, us = rng.uniform(size=5)
    if not c["enabled"] or alt < c["min_alt_m"] or u >= c["p"]:
        return None
    lo, hi = c["coverage_bins"][min(int(ub * len(c["coverage_bins"])), len(c["coverage_bins"]) - 1)]
    ctype = TYPES[min(int(ut * len(TYPES)), len(TYPES) - 1)]
    return {"type": ctype, "coverage_target": float(lo + uc * (hi - lo)), "condition": condition, "bin": f"{lo * 100:g}-{hi * 100:g}%",
            "shadow_wanted": bool(ctype != "cirrus" and us < c["shadow_p"])}


def perlin(rng, h, w, cy, cx):
    """2-D Perlin gradient noise on an (h, w) grid with cy x cx lattice cells (quintic fade), roughly in [-0.7, 0.7]."""
    cy, cx = max(1, int(round(cy))), max(1, int(round(cx)))
    ang = rng.uniform(0, 2 * np.pi, (cy + 1, cx + 1))
    gx, gy = np.cos(ang), np.sin(ang)
    y = np.linspace(0, cy, h, endpoint=False)
    x = np.linspace(0, cx, w, endpoint=False)
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    yf, xf = (y - yi)[:, None], (x - xi)[None, :]
    Y0, X0 = yi[:, None], xi[None, :]

    def dot(dy, dx):
        return gx[Y0 + dy, X0 + dx] * (xf - dx) + gy[Y0 + dy, X0 + dx] * (yf - dy)

    fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)                         # noqa: E731
    u, v = fade(xf), fade(yf)
    n0 = dot(0, 0) * (1 - u) + dot(0, 1) * u
    n1 = dot(1, 0) * (1 - u) + dot(1, 1) * u
    return (n0 * (1 - v) + n1 * v).astype(np.float32)


def fbm(rng, h, w, base, octaves, persist=0.5, ridged=0.0, stretch=1.0, angle=0.0):
    """Fractal Perlin noise, zero mean / unit std. ridged in [0, 1] mixes in 0.5 - |noise| octaves (sharp billow ridges); stretch > 1 elongates
    it along `angle` (cirrus streaks), rendered on a rotated, larger canvas and cropped."""
    d = int(math.ceil(math.hypot(h, w))) + 4
    out = np.zeros((d, d), np.float32)
    amp, tot = 1.0, 0.0
    for k in range(int(octaves)):
        c = base * (2 ** k)
        n = perlin(rng, d, d, c, c / stretch)
        if ridged:
            n = (1 - ridged) * n + ridged * (0.5 - np.abs(n))
        out += amp * n
        tot += amp
        amp *= persist
    M = cv2.getRotationMatrix2D((d / 2, d / 2), angle, 1.0)
    out = cv2.warpAffine(out / tot, M, (d, d), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    y0, x0 = (d - h) // 2, (d - w) // 2
    out = out[y0:y0 + h, x0:x0 + w]
    return (out - out.mean()) / (out.std() + 1e-6)


def warp(field, rng, amount):
    """Domain warping by two smooth Perlin fields (curly, billowy edges)."""
    h, w = field.shape
    dx, dy = (perlin(rng, h, w, 3, 4) * amount * 0.12 * w for _ in range(2))
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(field, xs + dx, ys + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def cloud_alpha(rng, shape, ctype, coverage, alt):
    """Opacity (h, w) in [0, amax] with exactly `coverage` of the pixels at >= 0.5 amax (before the edge blur); density; record."""
    h, w = shape
    s = SPEC[ctype]
    ang = float(rng.uniform(0, 180))
    mass = fbm(rng, h, w, s["mass"][0], s["mass"][1], 0.5, 0.0, s["stretch"], ang)
    detail = fbm(rng, h, w, s["detail"][0], s["detail"][1], 0.55, s["ridge"], s["stretch"], ang)
    dens = warp(mass + s["dw"] * detail, rng, s["warp"])
    dens = (dens - dens.mean()) / (dens.std() + 1e-6)
    t50 = float(np.quantile(dens, 1.0 - coverage))                       # opacity is exactly half its maximum here
    ramp = s["ramp"] * float(rng.uniform(0.8, 1.25))
    a = np.clip((dens - t50) / ramp + 0.5, 0, 1)                          # thin just above the threshold, opaque only in the cores
    a = a * a * (3 - 2 * a)                                               # smoothstep keeps 0.5 at the threshold
    amax = float(rng.uniform(0.35, 0.7)) if ctype == "cirrus" else float(rng.uniform(0.85, 1.0))
    sig = 0.6 + 1.0 * min(max((alt - 1200.0) / 1800.0, 0.0), 1.0)         # light blur, more at higher altitude
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sig) * amax
    rec = {"type": ctype, "coverage_target": float(coverage), "coverage": float((a >= 0.5 * amax).mean()), "alpha_max": amax, "angle_deg": ang,
           "opaque_share": float((a >= 0.9 * amax).mean()), "clear_share": float((a < 0.1 * amax).mean()), "edge_blur_px": sig}
    return a.astype(np.float32), dens, rec


def composite(scene, sd_ground, rng, ctype, coverage, condition, shadow, alt=2000.0):
    """scene: (h, w) float counts around the frame level (the realism stage's haze-faded scene); sd_ground: the ground's UNFADED contrast in
    counts (the style draw before the haze), the scale of the cloud's coldness. Returns (clouded scene, alpha, record)."""
    h, w = scene.shape
    a, dens, rec = cloud_alpha(rng, (h, w), ctype, coverage, alt)
    ground_mean = float(scene.mean())
    if condition == "day":                                               # cold cloud over warm ground: clearly dark
        dT = float(rng.uniform(4.0, 10.0)) * sd_ground
    else:                                                                # night: small contrast, either sign
        dT = float(rng.uniform(-1.0, 1.5)) * sd_ground
    inside = a > 0.5 * a.max()
    core = np.clip((dens - dens[inside].mean() if inside.any() else dens) / 1.5, -1, 1)
    texture = fbm(rng, h, w, 4, 6, 0.55, 0.3) * float(rng.uniform(0.12, 0.25)) * abs(dT) + 0.08 * sd_ground * fbm(rng, h, w, 16, 3)
    cloud = ground_mean - dT * (1.0 + 0.25 * core) + texture              # cores colder (day) than the thin parts
    ground = scene
    sh = None
    if shadow and condition == "day":
        dx, dy = (int(rng.uniform(-0.25, 0.25) * s) for s in (w, h))
        sm = cv2.GaussianBlur(np.roll(np.roll(a / max(float(a.max()), 1e-6), dy, 0), dx, 1), (0, 0), 4.0)
        sh = float(rng.uniform(1.0, 2.5)) * sd_ground
        ground = scene - sh * sm * (1 - a)                               # the cool shadow shows only where the cloud does not cover it
    out = (1 - a) * ground + a * cloud
    rec.update({"condition": condition, "dT_counts": dT, "dT_over_sd_ground": dT / max(sd_ground, 1e-6), "shadow": bool(sh is not None),
                "shadow_counts": sh or 0.0})
    return out.astype(np.float32), a, rec
