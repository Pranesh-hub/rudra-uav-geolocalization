"""Cloud mask (geoloc.clouds) and how it reaches the normalised frame (geoloc.normalize, serve.cloud_mask)."""

import numpy as np
import pandas as pd
import pytest

from geoloc.clouds import cloud_mask
from geoloc.geometry.crs import utm_to_latlon
from geoloc.normalize import frame_invalid_at, normalize_image, set_frame_invalid

H, W = 256, 320


def _frame(cloud_counts=0.0, seed=0):
    """A raw uint16 thermal frame like the Pokhran ones: warm ground ~21800 with texture and noise, darker corners (vignetting),
    and optionally a cold round cloud (radius 55 px) `cloud_counts` below the ground, left of centre."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    g = 21800 - 500 * (r2 / 2) ** 2 + 60 * np.sin(xx / 9.0) * np.cos(yy / 13.0) + rng.normal(0, 15, (H, W))
    if cloud_counts:
        d2 = (xx - 110) ** 2 + (yy - 128) ** 2
        g -= cloud_counts * np.exp(-((np.sqrt(d2) / 55.0) ** 6))       # flat-topped, soft-edged blob
    return np.clip(g, 0, 65535).astype(np.uint16)


def test_a_cold_cloud_is_masked_and_the_clear_ground_is_not():
    mask, info = cloud_mask(_frame(cloud_counts=900), alt_m=2000)
    yy, xx = np.mgrid[0:H, 0:W]
    inside = (xx - 110) ** 2 + (yy - 128) ** 2 < 45 ** 2
    far = (xx - 250) ** 2 + (yy - 128) ** 2 < 40 ** 2
    assert mask[inside].mean() > 0.95
    assert not mask[far].any()
    assert 0.08 < info["fraction"] < 0.25


def test_a_clear_frame_gets_no_mask():
    mask, info = cloud_mask(_frame(), alt_m=2000)
    assert not mask.any() and info["fraction"] == 0.0


def test_a_shallow_dark_patch_is_not_a_cloud():
    mask, _ = cloud_mask(_frame(cloud_counts=300), alt_m=2000)       # below core_counts (450): darker ground, not cloud
    assert not mask.any()


def test_nothing_is_masked_below_min_alt():
    mask, info = cloud_mask(_frame(cloud_counts=900), alt_m=120)
    assert not mask.any() and info.get("skipped")


def _meta():
    e, n, agl = 400123.4, 3300567.8, 2000.0
    lat, lon = utm_to_latlon(e, n, 32642)
    return pd.Series({"lat": float(lat), "lon": float(lon), "agl": agl, "phi1": 30.0})


CAM = {"width_px": W, "height_px": H, "hfov_deg": 32.0, "calibrated": True}


@pytest.fixture(autouse=True)
def _clear_mask():
    set_frame_invalid(None)
    yield
    set_frame_invalid(None)


def test_without_a_mask_normalisation_is_unchanged_bit_for_bit():
    img = (np.random.default_rng(1).random((H, W)) * 255).astype(np.uint8)
    a = normalize_image(img, _meta(), CAM, 6.0, 32642)
    set_frame_invalid(np.zeros((H, W), bool))                           # an empty mask counts as none
    b = normalize_image(img, _meta(), CAM, 6.0, 32642)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.valid, b.valid)


def test_the_mask_removes_its_pixels_from_the_normalised_valid_area():
    img = (np.random.default_rng(1).random((H, W)) * 255).astype(np.uint8)
    a = normalize_image(img, _meta(), CAM, 6.0, 32642)
    m = np.zeros((H, W), bool)
    m[:, : W // 2] = True                                               # left half of the photo
    set_frame_invalid(m)
    b = normalize_image(img, _meta(), CAM, 6.0, 32642)
    assert (b.valid & ~a.valid).sum() == 0                               # never adds pixels
    frac = b.valid.sum() / a.valid.sum()
    assert 0.4 < frac < 0.6                                              # about half of the footprint is left
    assert (b.image[~b.valid] == 0).all()


def test_the_mask_follows_a_reduced_copy_of_the_frame():
    m = np.zeros((H, W), bool)
    m[:100, :] = True
    set_frame_invalid(m)
    half = frame_invalid_at(H // 2, W // 2)
    assert half.shape == (H // 2, W // 2) and half[:50].all() and not half[50:].any()
    set_frame_invalid(None)
    assert frame_invalid_at(H, W) is None
