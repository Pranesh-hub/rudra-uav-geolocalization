"""Photo decode and texture helpers (pipeline.py reads them for every frame) and the legacy UAV-VisLoc file layout
(list_sites, map_files, drone_image_path).
"""

import glob
from pathlib import Path

import cv2
import numpy as np

def list_sites(root: str | Path) -> list[str]:
    """Site folder names ('01', '02', ...) under the dataset root."""
    return sorted(p.name for p in Path(root).iterdir() if p.is_dir() and p.name.isdigit())


def map_files(root: str | Path, site: str) -> list[str]:
    """The site's satellite GeoTIFF(s); site 09 has four tiles."""
    return sorted(glob.glob(str(Path(root) / site / "satellite*.tif")))


JPEG_REDUCTIONS = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
                   4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


def drone_image_path(root: str | Path, site: str, filename: str) -> Path:
    return Path(root) / site / "drone" / filename


def decode_reduction(native_gsd_m: float, out_gsd_m: float) -> int:
    """Largest JPEG decode reduction (1, 2, 4, 8) that keeps the image at least as sharp as
    the output GSD, i.e. native_gsd * r <= out_gsd. The remaining shrink is left to
    normalize_image's INTER_AREA pre-downscale."""
    return max([r for r in JPEG_REDUCTIONS if native_gsd_m * r <= out_gsd_m * (1 + 1e-6)],
               default=1)


def read_drone_image(path: str | Path, reduction: int = 1) -> np.ndarray:
    """RGB uint8 image, decoded at 1/reduction size directly by libjpeg (fast; equivalent to
    an area average). normalize_image accepts the smaller image and rescales K."""
    img = cv2.imread(str(path), JPEG_REDUCTIONS[reduction])
    if img is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(img[:, :, ::-1])


def texture_score(path: str | Path, width: int = 512) -> tuple[float, int]:
    """Mean gradient magnitude of a downscaled grayscale image, plus the full-res width.

    The JPEG is decoded at 1/8 size directly (fast), resized to `width` px so both cameras
    are compared at the same pixel count, and lightly blurred to suppress JPEG noise.
    Water, forest canopy and bare fields score low; towns and roads score high.
    """
    g = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if g is None:
        raise FileNotFoundError(path)
    full_w = g.shape[1] * 8
    g = cv2.resize(g, (width, round(g.shape[0] * width / g.shape[1])), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g.astype(np.float32) / 255.0, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gx, gy))), full_w

