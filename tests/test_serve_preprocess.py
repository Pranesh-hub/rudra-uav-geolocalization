"""code/preprocess (geoloc.preprocess): scene stretch, mosaic rules, the small serve map, and a whole run on a tiny synthetic map."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from rasterio import Affine

from geoloc.offline.map_store import PreparedMap
from geoloc.preprocess import mosaic
from geoloc.preprocess import scenes as S

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/serve/r3.yaml").read_text())
MCFG = {**CFG["map_prep"], "src_nodata": None, "window_px": 512, "warp_mem_mb": 128}
X0, Y0 = 500000.0, 3000000.0          # UTM 43N (EPSG:32643)


def write_tif(path, arr, x0, y0, res=0.3, nodata=None, epsg=32643):
    arr = np.asarray(arr)
    arr = arr[None] if arr.ndim == 2 else arr
    with rasterio.open(path, "w", driver="GTiff", dtype=arr.dtype, count=arr.shape[0], height=arr.shape[1], width=arr.shape[2],
                       crs=f"EPSG:{epsg}", transform=Affine(res, 0, x0, 0, -res, y0), nodata=nodata, tiled=True, blockxsize=256, blockysize=256) as d:
        d.write(arr)
    return Path(path)


def texture(h, w, seed=0, lo=300, hi=480):
    import cv2
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3.0)
    a = (a - a.min()) / (a.max() - a.min())
    return (lo + a * (hi - lo)).astype(np.uint16)


def test_histogram_limits_are_exact_percentiles_of_the_valid_pixels():
    hist = np.zeros(65536, np.int64)
    hist[0] = 1000                                   # nodata is not counted
    hist[100:200] = 10                               # 1000 valid pixels, values 100..199
    lo, hi = S.histogram_limits(hist, (2, 98))
    assert (lo, hi) == (101.0, 197.0)                # 2 % of 1000 = 20 pixels -> the 20th value from below is 101 (searchsorted), 98 % -> 197
    with pytest.raises(ValueError):
        S.histogram_limits(np.zeros(65536, np.int64))


def test_stretch_value_maps_valid_pixels_to_1_255_and_keeps_nodata_zero():
    a = np.array([0, 100, 150, 200, 1000], np.uint16)
    v = S.stretch_value(a, 100, 200)
    assert v.tolist() == [0, 1, 128, 255, 255] and v.dtype == np.uint8
    assert S.stretch_value(np.array([0, 0], np.uint16), 1, 2).tolist() == [0, 0]


def test_scenes_are_found_in_sorted_order_and_one_stretch_pair_is_used_per_scene(tmp_path):
    (tmp_path / "sub").mkdir()
    write_tif(tmp_path / "sub" / "b.tif", texture(300, 300, 1, 1000, 2000), X0, Y0, nodata=0)
    write_tif(tmp_path / "a.TIF", texture(300, 300, 2, 100, 200), X0, Y0, nodata=0)
    (tmp_path / "BAND.jpg").write_bytes(b"x")
    files = S.find_scenes(tmp_path)
    assert [f.relative_to(tmp_path).as_posix() for f in files] == ["a.TIF", "sub/b.tif"]
    sc = [S.stretch_scene(S.inspect(f), tmp_path / "w", i, (2, 98), log=lambda m: None) for i, f in enumerate(files)]
    assert 100 <= sc[0].lo < sc[0].hi <= 200 and 1000 <= sc[1].lo < sc[1].hi <= 2000          # each scene has its own limits
    for s in sc:
        with rasterio.open(s.stretched) as d:
            a = d.read(1)
        assert a.dtype == np.uint8 and a.min() >= 1 and a.max() == 255                         # all pixels valid here, spread over 1..255


def test_mosaic_first_scene_wins_in_the_overlap_and_the_other_fills_the_gaps(tmp_path):
    res = 0.3
    a = np.full((400, 400), 50, np.uint8)
    a[:, :100] = 0                                    # nodata strip at the left of scene A
    b = np.full((400, 400), 200, np.uint8)
    write_tif(tmp_path / "a.tif", np.stack([a] * 3), X0, Y0, res, nodata=0)                 # 3 bands, 8 bit
    write_tif(tmp_path / "b.tif", np.stack([b] * 3), X0 + 60 * res, Y0, res, nodata=0)      # shifted 60 px to the east: overlaps A by 340 px
    sc = [S.inspect(tmp_path / "a.tif"), S.inspect(tmp_path / "b.tif")]
    out = mosaic.build_full_map(sc, tmp_path / "full", tmp_path / "w", MCFG, max_gsd_m=1.2, log=lambda m: None)
    assert out["bands_in"] == 3 and out["files"]["rgb"] == "map_rgb.tif" and out["files"]["gray"] == "map_gray.tif"
    pm = PreparedMap(tmp_path / "full", kind="gray")
    w = pm.read((X0 + 5, Y0 - 100, X0 + 115, Y0 - 5), 0.3, resampling="nearest")        # x0+5 .. x0+115 m = px 17..383
    g = w.data[0]
    # A's nodata strip is px 0..99 (x < 30 m); B starts at px 60 (18 m): inside 18..30 m only B has data -> 200; A wins from 30 m on -> 50
    x = lambda m: int(round(m / 0.3)) - int(round(5 / 0.3))                              # noqa: E731
    assert (g[10:80, x(20):x(28)] == 200).all(), "gap of A filled by B"
    assert (g[10:80, x(40):x(100)] == 50).all(), "overlap: A wins"
    assert pm.manifest["epsg"] == 32643 and pm.manifest["gsd_m"] == 0.3


def test_scenes_are_ordered_by_valid_area_then_by_path(tmp_path):
    big = np.full((300, 300), 90, np.uint8)
    small = np.full((300, 300), 120, np.uint8)
    small[:, :200] = 0                                              # a third of the pixels valid
    write_tif(tmp_path / "a_small.tif", small, X0, Y0, nodata=0)
    write_tif(tmp_path / "b_big.tif", big, X0, Y0, nodata=0)
    write_tif(tmp_path / "c_big.tif", big, X0, Y0, nodata=0)
    sc = [S.stretch_scene(S.inspect(tmp_path / n), tmp_path / "w", i, (2, 98), log=lambda m: None) for i, n in enumerate(["a_small.tif", "b_big.tif", "c_big.tif"])]
    assert [s.valid_px for s in sc] == [300 * 100, 300 * 300, 300 * 300]
    assert [s.path.name for s in S.order_scenes(sc)] == ["b_big.tif", "c_big.tif", "a_small.tif"]
    assert [s.path.name for s in S.order_scenes(sc[::-1])] == ["b_big.tif", "c_big.tif", "a_small.tif"]      # the input order does not matter
    assert abs(sc[1].valid_area_m2 - 300 * 300 * 0.09) < 1e-6
    # uint16 scenes: from the histogram, per band
    write_tif(tmp_path / "d.tif", np.stack([texture(200, 200, 5)] * 3), X0, Y0, nodata=0)
    d = S.stretch_scene(S.inspect(tmp_path / "d.tif"), tmp_path / "w", 3, (2, 98), log=lambda m: None)
    assert d.valid_px == 200 * 200


def test_single_band_scenes_give_one_band_and_a_gray_that_is_the_map(tmp_path):
    write_tif(tmp_path / "a.tif", np.full((300, 300), 77, np.uint8), X0, Y0, nodata=0)
    sc = [S.inspect(tmp_path / "a.tif")]
    assert S.out_band_count(sc) == 1
    man = mosaic.build_full_map(sc, tmp_path / "full", tmp_path / "w", MCFG, 1.2, log=lambda m: None)
    assert man["bands_in"] == 1 and man["files"]["rgb"] == man["files"]["gray"] == "map_gray.tif"
    assert not (tmp_path / "full" / "map_rgb.tif").exists()
    with pytest.raises(ValueError, match="2-band"):
        S.out_band_count([S.Scene(Path("x"), 2, "uint8", None, 32643, "", 1, 1, (0, 0, 1, 1), (1, 1))])


def test_serve_map_returns_the_values_the_overview_of_the_big_map_returned(tmp_path):
    img = (texture(900, 900, 3, 0, 255)).astype(np.uint8)
    img[img == 0] = 1
    write_tif(tmp_path / "a.tif", img, X0, Y0, nodata=0)
    sc = [S.inspect(tmp_path / "a.tif")]
    mosaic.build_full_map(sc, tmp_path / "full", tmp_path / "w", MCFG, 1.2, log=lambda m: None)
    mosaic.derive_serve_map(tmp_path / "full", tmp_path / "serve", 1.2, MCFG, log=lambda m: None)
    big, small = PreparedMap(tmp_path / "full", kind="gray"), PreparedMap(tmp_path / "serve", kind="gray")
    assert big.choose_level(1.2) >= 0 and small.choose_level(1.2) == -1
    box = (X0 + 20.3, Y0 - 190.7, X0 + 160.1, Y0 - 31.9)                                # an odd window, off the pixel grid
    a, b = big.read(box, 1.2), small.read(box, 1.2)
    assert np.array_equal(a.data, b.data) and np.array_equal(a.valid, b.valid) and a.transform == b.transform
    assert sum(f.stat().st_size for f in (tmp_path / "serve").glob("*.tif")) < sum(f.stat().st_size for f in (tmp_path / "full").glob("*.tif"))



def test_serve_map_overviews_are_optional_and_coarser_reads_use_them(tmp_path):
    img = (texture(1200, 1200, 4, 0, 255)).astype(np.uint8)
    img[img == 0] = 1
    write_tif(tmp_path / "a.tif", img, X0, Y0, nodata=0)
    mosaic.build_full_map([S.inspect(tmp_path / "a.tif")], tmp_path / "full", tmp_path / "w", MCFG, 1.2, log=lambda m: None)
    mosaic.derive_serve_map(tmp_path / "full", tmp_path / "plain", 1.2, MCFG, log=lambda m: None)
    mosaic.derive_serve_map(tmp_path / "full", tmp_path / "ovr", 1.2, {**MCFG, "serve_overview_factors": [2, 4]}, log=lambda m: None)
    plain, ovr = PreparedMap(tmp_path / "plain", kind="gray"), PreparedMap(tmp_path / "ovr", kind="gray")
    assert [g for _, g in plain.levels] == [pytest.approx(1.2, rel=0.01)]                # the 1.2 m overview of a 360 m test map: 301 px
    assert [g for _, g in ovr.levels] == [pytest.approx(x, rel=0.02) for x in (1.2, 2.4, 4.8)]
    box = (X0 + 24.0, Y0 - 216.0, X0 + 168.0, Y0 - 72.0)
    a, b = plain.read(box, 1.2), ovr.read(box, 1.2)                                       # the 1.2 m level itself is unchanged
    assert np.array_equal(a.data, b.data) and np.array_equal(a.valid, b.valid)
    assert ovr.choose_level(4.9) >= 0 and plain.choose_level(4.9) == -1
    c = ovr.read(box, 4.9)
    assert abs(c.data.shape[-2] - 144 / 4.9) <= 2 and c.valid.all()                    # data is (bands, rows, cols)

# ---- a whole run ---------------------------------------------------------------------------------------------------------------

HUB = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")) / "hub"
needs_model = pytest.mark.skipif(not (HUB / "checkpoints").is_dir() or not (HUB / "facebookresearch_dinov2_main").is_dir(),
                                 reason="the DINOv2 hub code and weights are not in the torch cache")


def layout(tmp_path):
    """/data-like tree for UAVLOC_DATA: code/config.yaml, models/torch -> the local torch cache, map/ with two overlapping 1-band uint16 scenes."""
    d = tmp_path / "data"
    (d / "code").mkdir(parents=True)
    shutil.copyfile(ROOT / "configs/serve/r3.yaml", d / "code" / "config.yaml")
    (d / "models").mkdir()
    (d / "models" / "torch").symlink_to(HUB.parent)
    (d / "map").mkdir()
    n = 3000                                                         # 3000 px x 0.3 m = 900 m; the encoder needs more than a few cells
    write_tif(d / "map" / "scene_1.tif", texture(n, n, 1), X0, Y0, nodata=0)
    write_tif(d / "map" / "scene_2.tif", texture(n, n, 2, 330, 520), X0 + 700, Y0 - 100, nodata=0)
    return d


@needs_model
def test_whole_run_on_two_scenes_writes_what_serve_reads_and_is_repeatable(tmp_path, monkeypatch):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("the encoder run needs a GPU")
    from geoloc.coarse.levels import levels_needed
    from geoloc.coarse.stats import load_map_stats
    from geoloc.offline.features import load_feature_level
    from geoloc.preprocess.run import main
    d = layout(tmp_path)
    monkeypatch.setenv("UAVLOC_DATA", str(d))
    monkeypatch.setenv("PREPROCESS_KEEP_WORK", "0")
    assert main() == 0
    pre = d / "preprocess"
    log = (pre / "preprocess.log").read_text()
    assert "PREPROCESS OK" in log and "scene scene_1.tif" in log and "scene scene_2.tif" in log
    man = json.loads((pre / "manifest.json").read_text())
    assert [s["file"] for s in man["scenes"]] == ["scene_1.tif", "scene_2.tif"] and man["serve_map"]["gsd_m"] == pytest.approx(1.2, rel=1e-3)
    assert not (pre / ".work").exists()
    assert "created" not in json.loads((pre / "map" / "manifest.json").read_text())                    # no clock value in a stored file
    assert all("seconds" not in lv for lv in json.loads((pre / "features" / "manifest.json").read_text())["levels"])
    levels = levels_needed(CFG["coarse"])
    for c in levels:
        g = load_feature_level(pre / "features", c, use_dim=CFG["coarse"].get("use_dim"))
        assert g.features.dtype == np.float16 and g.features.shape[2] == CFG["features"]["pca_dim"] and g.valid.any()
        st = load_map_stats(g)
        assert st.file and Path(st.file).parent == pre / "features.stats" and st.n_cells == int(g.valid.sum())
    assert PreparedMap(pre / "map", kind="gray").choose_level(1.2) == -1
    # repeatable: a second run gives the same arrays
    first = {p.name: p.read_bytes() for p in sorted((pre / "features").glob("*.npy"))}
    stats1 = {p.name: np.load(p)["cov"].tobytes() for p in sorted((pre / "features.stats").glob("*.npz"))}
    assert main() == 0
    assert {p.name: p.read_bytes() for p in sorted((pre / "features").glob("*.npy"))} == first
    assert {p.name: np.load(p)["cov"].tobytes() for p in sorted((pre / "features.stats").glob("*.npz"))} == stats1


def test_a_missing_map_is_a_logged_failure_not_a_crash(tmp_path, monkeypatch):
    from geoloc.preprocess.run import main
    d = tmp_path / "data"
    (d / "code").mkdir(parents=True)
    shutil.copyfile(ROOT / "configs/serve/r3.yaml", d / "code" / "config.yaml")
    (d / "map").mkdir()
    monkeypatch.setenv("UAVLOC_DATA", str(d))
    assert main() == 1
    assert "PREPROCESS FAILED" in (d / "preprocess" / "preprocess.log").read_text()
    assert "no GeoTIFF" in (d / "preprocess" / "preprocess.log").read_text()


# ---- the bundled public DEM -> preprocess/dem/dem_utm.tif ----------------------------------------------------------------------
def _bundle_dem(folder, lon0=71.0, lat0=28.0, size_deg=1.0, n=361, name="glo30.tif"):
    """A lat/lon DEM whose height is 100 + 1000 * (lon - lon0) metres: a ramp east, so a wrong place or a shifted grid shows up."""
    from rasterio.transform import from_origin
    lon = lon0 + (np.arange(n) + 0.5) * size_deg / n
    arr = np.tile((100 + 1000 * (lon - lon0)).astype(np.float32), (n, 1))
    Path(folder).mkdir(parents=True, exist_ok=True)
    with rasterio.open(Path(folder) / name, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(lon0, lat0, size_deg / n, size_deg / n), nodata=np.nan) as d:
        d.write(arr, 1)
    return lon0


def test_dem_is_reprojected_to_the_map_grid_and_sampled_where_the_map_is(tmp_path):
    from pyproj import Transformer
    from geoloc.geometry.dem_height import DemSurface
    from geoloc.preprocess import dem
    _bundle_dem(tmp_path / "dem")
    b = {"left": X0, "bottom": Y0 - 9000, "right": X0 + 9000, "top": Y0}        # lon 71 .. 71.1 at lat ~27 is about UTM 42N, x ~ 3e5 .. -> use that zone below
    tr = Transformer.from_crs(4326, 32642, always_xy=True)
    x, y = tr.transform(71.5, 27.5)
    b = {"left": x - 4000, "bottom": y - 4000, "right": x + 4000, "top": y + 4000}
    info = dem.build_dem(tmp_path / "dem", 32642, b, tmp_path / "pre" / "dem" / dem.DEM_NAME, margin_m=1000, res_m=30, log=lambda m: None)
    assert info["map_area_coverage"] == 1.0 and info["sources"] == ["glo30.tif"] and info["epsg"] == 32642
    s = DemSurface.from_file(tmp_path / "pre" / "dem" / dem.DEM_NAME)
    assert s.transform.a == 30 and s.transform.c % 30 == 0 and s.transform.f % 30 == 0          # snapped: the same map always gives the same grid
    for dx, dy in ((0, 0), (-3000, 2000), (3500, -3500)):
        lon, _ = Transformer.from_crs(32642, 4326, always_xy=True).transform(x + dx, y + dy)
        assert float(s.height(x + dx, y + dy)) == pytest.approx(100 + 1000 * (lon - 71.0), abs=1.5)
    assert np.isfinite(s.height(b["left"], b["top"]))


def test_dem_of_another_place_or_no_dem_is_a_clear_failure(tmp_path):
    from pyproj import Transformer
    from geoloc.preprocess import dem
    _bundle_dem(tmp_path / "dem")                                                # 71..72 E, 27..28 N
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(77.5, 12.0)
    b = {"left": x - 1000, "bottom": y - 1000, "right": x + 1000, "top": y + 1000}
    with pytest.raises(ValueError, match="no height inside the map area"):
        dem.build_dem(tmp_path / "dem", 32643, b, tmp_path / "o.tif", log=lambda m: None)
    with pytest.raises(FileNotFoundError, match="holds no GeoTIFF"):
        dem.build_dem(tmp_path / "nothing", 32643, b, tmp_path / "o.tif", log=lambda m: None)


def test_dem_files_are_merged_and_a_partial_cover_is_reported(tmp_path):
    from pyproj import Transformer
    from geoloc.preprocess import dem
    _bundle_dem(tmp_path / "dem", lon0=71.0, name="a.tif")
    _bundle_dem(tmp_path / "dem", lon0=72.0, name="b.tif")                       # east neighbour
    x, y = Transformer.from_crs(4326, 32642, always_xy=True).transform(72.0, 27.5)       # the seam between the two files
    b = {"left": x - 3000, "bottom": y - 3000, "right": x + 3000, "top": y + 3000}
    msgs = []
    info = dem.build_dem(tmp_path / "dem", 32642, b, tmp_path / "o.tif", margin_m=0, log=msgs.append)
    assert info["sources"] == ["a.tif", "b.tif"] and info["map_area_coverage"] > 0.99
    (tmp_path / "dem" / "b.tif").unlink()                                       # only the west file: half of this map has no height
    msgs.clear()
    info = dem.build_dem(tmp_path / "dem", 32642, b, tmp_path / "o2.tif", margin_m=0, log=msgs.append)
    assert 0.4 < info["map_area_coverage"] < 0.6 and any("WARNING" in m for m in msgs)


def test_provenance_hashes_the_bundled_dem_with_the_torch_files(tmp_path):
    from geoloc.preprocess import provenance as prov
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "w.bin").write_bytes(b"w")
    (tmp_path / "dem").mkdir()
    (tmp_path / "dem" / "glo30.tif").write_bytes(b"d")
    (tmp_path / "gate.joblib").write_bytes(b"g")
    assert sorted(prov.model_files(tmp_path)) == ["dem/glo30.tif", "torch/w.bin"]               # the gate is not an input of the preprocess


def _layout_with_dem_and_synth(tmp_path):
    """layout() plus a bundled DEM under the test map and a small `preprocess.synth` block (4 frames, no generator) in code/config.yaml."""
    d = layout(tmp_path)
    _bundle_dem(d / "models" / "dem", lon0=74.5, lat0=27.5)                          # lon 74.5..75.5, lat 26.5..27.5: under the UTM 43N test map
    cfg = yaml.safe_load((d / "code" / "config.yaml").read_text())
    cam = {"cam_fx": 202.4, "cam_fy": 202.3, "cam_cx": 163.5, "cam_cy": 121.7, "cam_k1": -0.2776, "cam_k2": 0.0649, "cam_k3": 0.0, "cam_p1": 0.00086, "cam_p2": -0.000143}
    cfg["preprocess"] = {**(cfg.get("preprocess") or {}), "dem": {"margin_m": 2000.0, "res_m": 30.0},
                         "synth": {"n": 4, "seed": 1, "alt_m": [100, 150], "generator": "none", "workers": 0, "batch": 2,
                                   "cameras": {"width_px": 320, "height_px": 256, "sample": "pick", "cameras": {"dev": cam}}}}
    (d / "code" / "config.yaml").write_text(yaml.safe_dump(cfg))
    return d


@needs_model
def test_whole_run_with_dem_and_synthetic_frames_records_them_in_the_manifest(tmp_path, monkeypatch):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("the encoder run needs a GPU")
    from geoloc.preprocess.run import main
    d = _layout_with_dem_and_synth(tmp_path)
    monkeypatch.setenv("UAVLOC_DATA", str(d))
    monkeypatch.setenv("PREPROCESS_KEEP_WORK", "1")
    monkeypatch.delenv("PREPROCESS_ADAPT", raising=False)                         # the synthetic frames are on by default
    assert main() == 0
    pre = d / "preprocess"
    man = json.loads((pre / "manifest.json").read_text())
    assert man["dem"]["map_area_coverage"] == 1.0 and man["synth"]["n"] == 4 and man["synth"]["generator"] == "none" and man["synth"]["generator_weights_sha256"] is None
    assert man["adapt_enabled"] is True
    kit = pre / ".work" / "synth_kit"
    assert len(list((kit / "images").glob("*.png"))) == 4 and len((kit / "metadata.csv").read_text().splitlines()) == 5
    assert "synthetic frames done" in (pre / "preprocess.log").read_text()


@needs_model
def test_preprocess_adapt_0_skips_the_synthetic_frames_and_adaptation(tmp_path, monkeypatch):
    """The config has preprocess.synth and preprocess.adapt (as the shipped code/config.yaml), but PREPROCESS_ADAPT=0: the map,
    the DEM and the features are built, no synthetic frame and no adapted/ (serve then uses the shipped W + gate)."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("the encoder run needs a GPU")
    from geoloc.preprocess.run import main
    d = _layout_with_dem_and_synth(tmp_path)
    cfg = yaml.safe_load((d / "code" / "config.yaml").read_text())
    cfg["preprocess"]["adapt"] = {}
    (d / "code" / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("UAVLOC_DATA", str(d))
    monkeypatch.setenv("PREPROCESS_KEEP_WORK", "1")
    monkeypatch.setenv("PREPROCESS_ADAPT", "0")
    assert main() == 0
    pre = d / "preprocess"
    man = json.loads((pre / "manifest.json").read_text())
    assert man["adapt_enabled"] is False and "synth" not in man and "adapt" not in man and man["dem"]["map_area_coverage"] == 1.0
    assert not (pre / ".work" / "synth_kit").exists() and not (pre / "adapted").exists()
    log = (pre / "preprocess.log").read_text()
    assert "synthetic frames + adaptation: off" in log and "synthetic frames done" not in log and "PREPROCESS OK" in log


@needs_model
def test_a_dem_of_another_place_does_not_stop_the_run_and_the_synthetic_frames_are_skipped(tmp_path, monkeypatch):
    """The organisers run code/preprocess once: a bundled DEM that does not cover the map is a WARNING, not a failure. No dem/, no synthetic
    frames (they are rendered over the DEM), no adapted/; the manifest says why under "skipped"."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("the encoder run needs a GPU")
    import shutil
    from geoloc.preprocess.run import main
    d = _layout_with_dem_and_synth(tmp_path)
    shutil.rmtree(d / "models" / "dem")
    _bundle_dem(d / "models" / "dem", lon0=10.0, lat0=50.0)                          # far from the test map
    cfg = yaml.safe_load((d / "code" / "config.yaml").read_text())
    cfg["preprocess"]["adapt"] = {}
    (d / "code" / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("UAVLOC_DATA", str(d))
    monkeypatch.delenv("PREPROCESS_ADAPT", raising=False)
    assert main() == 0
    pre = d / "preprocess"
    man = json.loads((pre / "manifest.json").read_text())
    assert "dem" not in man and "synth" not in man and "adapt" not in man and set(man["skipped"]) == {"dem", "synth"}
    assert not (pre / "dem").exists() and not (pre / "adapted").exists()
    log = (pre / "preprocess.log").read_text()
    assert "dem: WARNING no DEM" in log and "PREPROCESS OK" in log


def test_serve_without_a_preprocess_dem_uses_the_takeoff_height(tmp_path):
    from geoloc.preprocess.dem import DEM_NAME
    from geoloc.serve.server import use_preprocess_dem
    msgs = []
    cfg = {"geometry": {"height": "dem_agl", "dem_scope": "pnp", "dem": "data/x.tif", "attitude_model": "official"}}
    use_preprocess_dem(cfg, str(tmp_path), msgs.append)
    assert cfg["geometry"] == {"height": "takeoff", "attitude_model": "official"} and "WARNING" in msgs[0]
    (tmp_path / "dem").mkdir()
    (tmp_path / "dem" / DEM_NAME).write_bytes(b"x")
    cfg = {"geometry": {"height": "dem_agl", "dem_scope": "pnp"}}
    use_preprocess_dem(cfg, str(tmp_path), msgs.append)
    assert cfg["geometry"] == {"height": "dem_agl", "dem_scope": "pnp", "dem": str(tmp_path / "dem" / DEM_NAME)}
