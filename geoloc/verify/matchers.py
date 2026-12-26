"""Point matcher for step 4: query tile <-> map tile correspondences.

    m = make_matcher(vcfg)                          # vcfg: config `verify`; verify.matcher is `xoftr`
    pts_q, pts_m, conf = m.match(q_gray, q_valid, m_gray, m_valid)

Both images are grayscale uint8 in the SAME view: same GSD and north-up on the canvas path (step 1
removed scale and heading), or the map drawn in the photo's own camera (render match), so the matcher only has to find the shift. Points come back in our pixel
convention (continuous, corner origin): the network reports pixel centres at integers, so 0.5 is
added. Matches whose point lies outside its tile's valid area (eroded by `mask_erode_px`, so
nothing sits on the black/fill border) are dropped.

`xoftr` is XoFTR (cross-modal, thermal <-> visible; network vendored in geoloc.verify.xoftr_net) with the
OrthoThermal fine-tuned weights, read from a LOCAL file, never downloaded. The unit tests use a SIFT
stand-in: no network or GPU needed.
"""

import json
from pathlib import Path

import cv2
import numpy as np


class MatcherUnavailable(RuntimeError):
    """The matcher cannot be built here (missing package or local weights); the message says why."""


def _eroded(valid: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return valid
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.erode(valid.astype(np.uint8), k, borderValue=0).astype(bool)


def _inside(pts: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(N,) bool: corner-origin points that fall on a True pixel of `valid`."""
    if not len(pts):
        return np.zeros(0, bool)
    x = np.floor(pts[:, 0]).astype(int)
    y = np.floor(pts[:, 1]).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < valid.shape[1]) & (y < valid.shape[0])
    out = np.zeros(len(pts), bool)
    out[ok] = valid[y[ok], x[ok]]
    return out


class Matcher:
    """Base class: subclasses implement `_match` on OpenCV-convention points."""

    name = "base"

    def __init__(self, vcfg: dict):
        self.mask_erode_px = int(vcfg.get("mask_erode_px", 0))

    def _match(self, q: np.ndarray, m: np.ndarray):
        raise NotImplementedError

    def match(self, q_gray: np.ndarray, q_valid: np.ndarray, m_gray: np.ndarray,
              m_valid: np.ndarray):
        """(pts_q (N, 2), pts_m (N, 2), conf (N,)) float32, corner-origin pixels."""
        pq, pm, conf = self._match(q_gray, m_gray)
        pq, pm = pq + 0.5, pm + 0.5
        keep = _inside(pq, _eroded(q_valid, self.mask_erode_px)) & \
            _inside(pm, _eroded(m_valid, self.mask_erode_px))
        return (pq[keep].astype(np.float32), pm[keep].astype(np.float32),
                conf[keep].astype(np.float32))


def to_full_res(pts: np.ndarray, s: float) -> np.ndarray:
    """OpenCV-convention points found on an image resized by s -> the full-size image."""
    return (np.asarray(pts, float) + 0.5) / s - 0.5


SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}


def read_safetensors(path) -> dict:
    """{name: torch tensor} from a .safetensors file (8-byte little-endian header length, JSON header of dtype /
    shape / byte offsets, then the raw little-endian buffer). Read here so the `safetensors` package is not a
    dependency; only the dtypes above are supported."""
    import torch
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    buf = memoryview(raw)[8 + n:]
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        arr = np.frombuffer(buf[a:b], dtype=np.dtype(SAFETENSORS_DTYPES[t["dtype"]]).newbyteorder("<"))
        out[name] = torch.from_numpy(arr.reshape(t["shape"]).copy())
    return out


class XoftrMatcher(Matcher):
    """XoFTR ("Cross-modal Feature Matching Transformer", github.com/OnderT/XoFTR; network vendored in geoloc/verify/xoftr_net.py,
    Apache-2.0), the point matcher of step 4. Invalid pixels are filled with the tile's mean gray first (the network sees no hard black
    border; matches there are dropped anyway), tiles are cut to multiples of 8, and the network's own thresholds pick the matches.

    Config `verify.xoftr`: weights (local file, .ckpt or .safetensors; never downloaded: a missing file raises MatcherUnavailable),
    min_conf (on the fine confidence; 0 keeps every match the network returns), coarse_thr, fine_thr (the XoFTR defaults 0.3 / 0.1;
    the shipped config sets coarse_thr 0.1).

    Tile limits: whatever the input, no tile reaches the network (or an engine) with a side outside min_side..max_side, the hw range of
    `verify.xoftr_trt.profile` (default trt_xoftr.DEFAULT_PROFILE, 64..1024): both tiles share one scale (geoloc.accel.trt_xoftr.fit_scale);
    a side above max_side is scaled down (as always), a side below min_side is scaled up, and a pair no single scale can fit (aspect ratio above
    max_side / min_side, 16 : 1) is SKIPPED: no matches, so the candidate is not verified. The coarse sequence is then (side / 8)^2 per tile, inside
    the profile's seq range, and the fine engine splits any number of matches into chunks of the profile's M. `tile_stats` counts
    the scaled-down, scaled-up and skipped calls. The limits cannot be set separately: `max_side` / `min_side` keys are refused."""

    name = "xoftr"
    DEFAULTS = {"weights": "weights/xoftr/xoftr_640.safetensors", "min_conf": 0.0, "coarse_thr": 0.3, "fine_thr": 0.1}

    @classmethod
    def weights_file(cls, vcfg: dict) -> Path:
        """The weights file this matcher loads for the verify config (its own block's `weights`, else DEFAULTS)."""
        return Path({**cls.DEFAULTS, **(vcfg.get(cls.name) or {})}["weights"])

    @classmethod
    def tile_limits(cls, vcfg: dict) -> tuple[int, int]:
        """(min_side, max_side) from the profile in the config (verify.xoftr_trt.profile); refuses separately configured limits."""
        from geoloc.accel.trt_xoftr import tile_limits
        c = vcfg.get(cls.name) or {}
        bad = [k for k in ("max_side", "min_side") if k in c]
        if bad:
            raise ValueError(f"verify.{cls.name}.{bad[0]}: the tile limits are the hw range of verify.xoftr_trt.profile, they are not set separately")
        return tile_limits((vcfg.get("xoftr_trt") or {}).get("profile"))

    def __init__(self, vcfg: dict, device: str | None = None):
        super().__init__(vcfg)
        import torch
        from geoloc.verify.xoftr_net import CONFIG, XoFTR
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = {**self.DEFAULTS, **(vcfg.get(self.name) or {})}
        self.min_side, self.max_side = self.tile_limits(vcfg)
        self.min_conf = float(c["min_conf"])
        self.tile_stats = {"calls": 0, "downscaled": 0, "upscaled": 0, "skipped": 0}
        path = Path(c["weights"])
        if not path.exists():
            raise MatcherUnavailable(f"{self.name}: weights file {path} not found (it is not downloaded "
                                     "at run time)")
        net_cfg = {**CONFIG, "match_coarse": {**CONFIG["match_coarse"], "thr": float(c["coarse_thr"])},
                   "fine": {**CONFIG["fine"], "thr": float(c["fine_thr"])}}
        self.model = XoFTR(net_cfg)
        if path.suffix == ".safetensors":
            state = read_safetensors(path)
        else:
            state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.eval().to(self.device)
        self.weights_path = path
        self.engine = str(vcfg.get("engine") or "torch")
        if self.engine in ("trt", "trt_fp32"):           # verify.engine: the static parts in TensorRT (geoloc.accel.trt_xoftr); the serve start-up builds its own
            from geoloc.accel import trt_xoftr
            self.model = trt_xoftr.wrap(self.model, path, **trt_xoftr.engine_spec(vcfg))
        elif self.engine != "torch":
            raise ValueError(f"verify.engine must be torch | trt | trt_fp32, got {self.engine!r}")

    @staticmethod
    def _filled(gray: np.ndarray, valid: np.ndarray) -> np.ndarray:
        out = gray.copy()
        if valid.any() and not valid.all():
            out[~valid] = int(round(float(gray[valid].mean())))
        return out

    def match(self, q_gray, q_valid, m_gray, m_valid):
        return super().match(self._filled(q_gray, q_valid), q_valid, self._filled(m_gray, m_valid), m_valid)

    def _tensor(self, g: np.ndarray, s: float):
        if s != 1:                                                # a tile above max_side is shrunk, one below min_side enlarged
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        h, w = g.shape[0] // 8 * 8, g.shape[1] // 8 * 8          # the network needs multiples of 8
        return self.torch.from_numpy(np.ascontiguousarray(g[:h, :w])).float().div(255.0)[None, None].to(self.device)

    def engine_stats(self):
        """PyTorch fallbacks of the TensorRT parts so far (None without an engine); verify._check_peaks logs them per candidate."""
        f = getattr(self.model, "engine_stats", None)
        return f() if f else None

    def _match(self, q, m):
        from geoloc.accel.trt_xoftr import fit_scale
        s = fit_scale([q.shape, m.shape], self.min_side, self.max_side)
        st = self.tile_stats
        st["calls"] += 1
        if s is None:                                      # no common scale keeps both tiles inside the engine's range: not a candidate we can match
            st["skipped"] += 1
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        st["downscaled"] += s < 1
        st["upscaled"] += s > 1
        data = {"image0": self._tensor(q, s), "image1": self._tensor(m, s)}
        if hasattr(self.model, "_qbackbone"):                                   # TensorRT path: the query tile's backbone outputs are cached under its bytes
            import hashlib
            data["_qkey"] = hashlib.blake2b(np.ascontiguousarray(q).tobytes(), digest_size=16).digest() + repr((q.shape, float(s))).encode()
            data["_mkey"] = hashlib.blake2b(np.ascontiguousarray(m).tobytes(), digest_size=16).digest() + repr((m.shape, float(s))).encode()
        with self.torch.inference_mode():
            self.model(data)
        conf = data["mconf_f"].cpu().numpy()
        keep = conf >= self.min_conf
        return (to_full_res(data["mkpts0_f"].cpu().numpy()[keep], s),
                to_full_res(data["mkpts1_f"].cpu().numpy()[keep], s), conf[keep])


MATCHERS = {XoftrMatcher.name: XoftrMatcher}


def make_matcher(vcfg: dict, device: str | None = None) -> Matcher:
    name = vcfg["matcher"]
    if name not in MATCHERS:
        raise ValueError(f"unknown matcher {name!r}, expected one of {sorted(MATCHERS)}")
    return MATCHERS[name](vcfg, device)
