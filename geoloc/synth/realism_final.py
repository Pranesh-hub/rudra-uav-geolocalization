"""The final synthetic renderer's sensor stage: the r7 generator's 8-bit thermal view and the map view
at the same pose -> a 16-bit frame with the look of the real payload. `preprocess.synth.sensor_model: realism_final` selects it in place of
geoloc.synth.sensor_stage.

    out   = level + scene + veil + a * warp(Fc) + h * warp(Kc) + noise                      (16-bit counts)
            (with preprocess.synth.clouds: a cloud composited into `scene` first, geoloc.synth.cloud_layer)
    scene = z((1 - beta) z(r7 thermal) + beta z(map view)), beta ~ U(0, 0.6)
            blurred by sqrt(U(0, 1.6)^2 + (U(0.3, 0.8) + 0.6 z)^2) px, z = alt / 3000 m (an altitude-growing PSF)
            scaled to a donor's contrast x lognormal(0.45) x haze exp(-alt / Hs), Hs ~ logU(1, 5) km
    veil  = a smooth random field, amplitude U(0, 0.25 z) of the contrast
    Fc, Kc = the fixed shading field and dark hook of the camera; a, h, level, contrast, noise = one donor's values (with jitter)

The style (donors.npz: per frame L, a, h, sd, noise; layers.npz: Fc, Kc at 256 x 320) was measured on 400 d1 frames (Mumbai, same camera
model as the kit). No Pokhran frame is read. It ships in models/synth_style/d1.

One numpy Generator draws everything, so each frame's draws come from the engine's stream for that frame.
On the 378 Pokhran dev frames, real frame vs render at the same pose: pixel ZNCC 0.007 -> 0.352, DINOv2 0.493 -> 0.532.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

STYLE_FILES = ("donors.npz", "layers.npz")


class RealismFinal:
    def __init__(self, style_dir):
        style_dir = Path(style_dir)
        missing = [f for f in STYLE_FILES if not (style_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"{style_dir}: the realism_final sensor style is missing {missing}")
        d = np.load(style_dir / "donors.npz")
        lay = np.load(style_dir / "layers.npz")
        self.D = {k: np.asarray(d[k], float) for k in ("L", "a", "h", "sd", "noise")}
        self.n = len(self.D["L"])
        self.Fc, self.Kc = lay["Fc"].astype(np.float32), lay["Kc"].astype(np.float32)
        p = lambda k, q: float(np.percentile(self.D[k], q))
        self.sd_clip = (0.5 * p("sd", 5), 2.0 * p("sd", 95))                         # the d1 5th / 95th percentiles widened 2x
        self.noise_clip = (0.5 * p("noise", 5), 2.0 * p("noise", 95))

    @staticmethod
    def _z(x):
        x = x.astype(np.float32)
        return (x - np.median(x)) / (x.std() + 1e-3)

    @staticmethod
    def _warp(layer, gen, shape):
        """A fixed layer, resized to the frame, scaled by U(0.92, 1.08) about the centre and shifted by U(-8, 8) px."""
        h, w = shape
        if layer.shape != (h, w):
            layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)
        s = gen.uniform(0.92, 1.08)
        tx, ty = gen.uniform(-8, 8, 2)
        M = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]], np.float32)
        return cv2.warpAffine(layer, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def apply(self, ir8: np.ndarray, pan8: np.ndarray, alt: float, gen: np.random.Generator, cloud: dict | None = None,
              cloud_rng: np.random.Generator | None = None) -> tuple:
        """ir8, pan8: uint8 (h, w) generator thermal and map view (no-data filled) in the camera's view; alt: metres above ground.
        cloud: a cloud_layer.draw record (None = clear), composited into the scene with cloud_rng before the sensor layers; `gen`'s draws are
        the same with or without it, so the frame differs from the clear one only by the cloud. Returns (uint16 frame, the drawn values)."""
        D = self.D
        d = int(gen.integers(self.n))
        h, w = ir8.shape
        z = min(max(alt / 3000.0, 0.0), 1.0)
        beta = float(gen.uniform(0.0, 0.6))
        mix = (1 - beta) * self._z(ir8) + beta * self._z(pan8)
        sig_blur = float(gen.uniform(0.0, 1.6))
        sig_psf = float(gen.uniform(0.3, 0.8) + 0.6 * z)
        mix = cv2.GaussianBlur(mix, (0, 0), math.sqrt(sig_blur ** 2 + sig_psf ** 2))
        Hs = math.exp(gen.uniform(math.log(1000.0), math.log(5000.0)))
        fade = math.exp(-alt / Hs)
        sd_base = D["sd"][d] * math.exp(gen.normal(0, 0.45))                      # the ground's contrast before the haze
        sd = float(np.clip(sd_base * fade, *self.sd_clip))
        scene = self._z(mix) * sd
        crec = None
        if cloud is not None:                                                    # the cloud lies in the scene, under the sensor layers
            from geoloc.synth.cloud_layer import composite
            scene, _, crec = composite(scene, float(np.clip(sd_base, *self.sd_clip)), cloud_rng, cloud["type"], cloud["coverage_target"],
                                       cloud["condition"], cloud["shadow_wanted"], alt)
            crec["bin"] = cloud.get("bin")
        veil_amp = float(gen.uniform(0.0, 0.25 * z))
        veil = cv2.GaussianBlur(gen.standard_normal((max(2, h // 8), max(2, w // 8))).astype(np.float32), (0, 0), 2.0)
        veil = cv2.resize(veil / (veil.std() + 1e-6), (w, h), interpolation=cv2.INTER_CUBIC) * veil_amp * sd
        noise_k = float(gen.uniform(1.0, 1.0 + 0.6 * z))
        sig_n = float(np.clip(D["noise"][d] * math.exp(gen.normal(0, 0.25)) * noise_k, *self.noise_clip))
        noise = cv2.GaussianBlur(gen.standard_normal((h, w)).astype(np.float32), (0, 0), 0.3)
        noise *= sig_n / (noise.std() + 1e-9)
        a = float(D["a"][d]) * math.exp(gen.normal(0, 0.3))
        hh = float(D["h"][d]) * math.exp(gen.normal(0, 0.4))
        level = float(D["L"][d]) + gen.normal(0, 500.0)
        out = level + scene + veil + a * self._warp(self.Fc, gen, (h, w)) + hh * self._warp(self.Kc, gen, (h, w)) + noise
        info = {"donor": d, "level": float(level), "a": a, "h": hh, "sd": sd, "noise": sig_n, "blur_px": math.hypot(sig_blur, sig_psf),
                "beta": beta, "fade": fade, "veil": veil_amp, "cloud": crec}
        return np.clip(np.rint(out), 0, 65535).astype(np.uint16), info


def fill_pan(pan8: np.ndarray) -> np.ndarray:
    """The map view with its no-data pixels (0) set to the median of the valid ones (128 when none is valid)."""
    v = pan8 > 0
    return np.where(v, pan8, int(np.median(pan8[v])) if v.any() else 128).astype(np.uint8)
