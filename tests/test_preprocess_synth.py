"""code/preprocess, synthetic frames over the map (geoloc.preprocess.synth): the kit format, the truth, the seeds. The generator is switched off
(`generator: none`: the rendered map view itself is the thermal frame), so these tests need no GPU and no weights."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from rasterio import Affine

from geoloc.preprocess import mosaic, synth
from geoloc.preprocess import scenes as S

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/serve/r3.yaml").read_text())
MCFG = {**CFG["map_prep"], "src_nodata": None, "window_px": 512, "warp_mem_mb": 128, "gsd_m": 1.2}
X0, Y0, EPSG, N_PX = 500000.0, 3000000.0, 32643, 3000          # 3000 px x 1.2 m = 3.6 km square map
CAMERAS = {"width_px": 320, "height_px": 256, "sample": "pick",
           "cameras": {"dev": {"cam_fx": 202.4, "cam_fy": 202.3, "cam_cx": 163.5, "cam_cy": 121.7, "cam_k1": -0.2776, "cam_k2": 0.0649,
                               "cam_k3": 0.0, "cam_p1": 0.00086, "cam_p2": -0.000143}}}
SCFG = {"n": 6, "seed": 3, "alt_m": [100, 300], "generator": "none", "workers": 0, "batch": 4, "cameras": CAMERAS}
COLS = ["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx",
        "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]


def _texture(n, seed):
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(rng.random((n, n)).astype(np.float32), (0, 0), 4.0)
    return (1 + (a - a.min()) / (a.max() - a.min()) * 253).astype(np.uint8)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """(map dir, DEM file): a 3.6 km textured map at 1.2 m (UTM 43N) and a gently sloping DEM under it."""
    d = tmp_path_factory.mktemp("world")
    with rasterio.open(d / "scene.tif", "w", driver="GTiff", dtype="uint8", count=1, height=N_PX, width=N_PX, crs=f"EPSG:{EPSG}",
                       transform=Affine(1.2, 0, X0, 0, -1.2, Y0), nodata=0, tiled=True, blockxsize=256, blockysize=256) as w:
        w.write(_texture(N_PX, 1)[None])
    mosaic.build_full_map([S.inspect(d / "scene.tif")], d / "map", d / "work", MCFG, max_gsd_m=1.2, log=lambda m: None)
    n = 200                                                              # 30 m DEM over the map + 1 km margin
    tf = Affine(30.0, 0, X0 - 1000, 0, -30.0, Y0 + 1000)
    z = (200 + 0.02 * (np.arange(n)[None, :] * 30.0) + 5 * np.sin(np.arange(n)[:, None] / 7.0)).astype(np.float32)
    with rasterio.open(d / "dem.tif", "w", driver="GTiff", dtype="float32", count=1, height=n, width=n, crs=f"EPSG:{EPSG}", transform=tf, nodata=np.nan) as w:
        w.write(z, 1)
    return d / "map", d / "dem.tif"


def _kit(world, tmp_path, **over):
    mp, dem = world
    out = tmp_path / "kit"
    info = synth.generate_kit({**SCFG, **over}, mp, dem, EPSG, tmp_path / "models", out, log=lambda m: None)
    return out, info


def test_kit_has_the_organisers_columns_uint16_frames_and_truth_on_the_map(world, tmp_path):
    out, info = _kit(world, tmp_path)
    md = pd.read_csv(out / "metadata.csv")
    assert list(md.columns) == COLS and len(md) == 6 and info["n"] == 6
    for fn in md.filename:
        im = cv2.imread(str(out / "images" / fn), cv2.IMREAD_UNCHANGED)
        assert im.dtype == np.uint16 and im.shape == (256, 320)
    from geoloc.geometry.crs import latlon_to_utm
    e, n, _ = latlon_to_utm(md.lat_gtruth.to_numpy(float), md.lon_gtruth.to_numpy(float), epsg=EPSG)
    assert ((e > X0) & (e < X0 + N_PX * 1.2) & (n < Y0) & (n > Y0 - N_PX * 1.2)).all()          # the camera is over the map
    pe, pn, _ = latlon_to_utm(md.lat_sc.to_numpy(float), md.lon_sc.to_numpy(float), epsg=EPSG)
    assert (np.hypot(pe - e, pn - n) <= 5000.0 * 1.02).all()                                      # the search prior is within 5 km of the truth
    assert md.alt.between(100, 300).all() and (md.cam_fx == 202.4).all()
    inf = pd.read_csv(out / "info.csv")
    assert list(inf.filename) == list(md.filename) and set(inf.split) == {"all"} and {"bx", "by"} <= set(inf.columns)


def test_same_seed_gives_the_same_kit_with_or_without_worker_processes(world, tmp_path):
    a, _ = _kit(world, tmp_path / "a")
    b, _ = _kit(world, tmp_path / "b", workers=2)
    assert (a / "metadata.csv").read_bytes() == (b / "metadata.csv").read_bytes()
    for fn in pd.read_csv(a / "metadata.csv").filename:
        assert np.array_equal(cv2.imread(str(a / "images" / fn), -1), cv2.imread(str(b / "images" / fn), -1))
    c, _ = _kit(world, tmp_path / "c", seed=4)
    assert (a / "metadata.csv").read_bytes() != (c / "metadata.csv").read_bytes()


def test_settings_refuse_typos_and_missing_pieces():
    with pytest.raises(ValueError, match="unknown keys"):
        synth.settings({**SCFG, "nn": 3})
    with pytest.raises(ValueError, match="cameras is required"):
        synth.settings({"n": 3})
    with pytest.raises(ValueError, match="n must be"):
        synth.settings({**SCFG, "n": 0})
    with pytest.raises(ValueError, match="r7 | none"):
        synth.settings({**SCFG, "generator": "other"})


def test_missing_generator_weights_or_dem_is_a_clear_error(world, tmp_path):
    mp, dem = world
    with pytest.raises(FileNotFoundError, match="generator weights"):
        synth.generate_kit({**SCFG, "generator": "r7"}, mp, dem, EPSG, tmp_path / "models", tmp_path / "k", log=lambda m: None)
    with pytest.raises(FileNotFoundError, match="configure preprocess.dem"):
        synth.generate_kit(SCFG, mp, tmp_path / "nodem.tif", EPSG, tmp_path / "models", tmp_path / "k", log=lambda m: None)


# ---------------------------------------------------------------- the final renderer's sensor (sensor_model realism_final)

STYLE = ROOT / "geoloc/synth/style_d1"


def _models_with_style(tmp_path):
    """A models/ folder holding only the shipped d1 style (synth_style/d1)."""
    import shutil
    m = tmp_path / "models"
    (m / "synth_style").mkdir(parents=True)
    shutil.copytree(STYLE, m / "synth_style/d1")
    return m


def test_realism_final_kit_is_uint16_at_the_d1_levels_and_the_same_with_or_without_workers(world, tmp_path):
    mp, dem = world
    models = _models_with_style(tmp_path)
    cfg = {**SCFG, "sensor_model": "realism_final"}
    a = synth.generate_kit(cfg, mp, dem, EPSG, models, tmp_path / "a", log=lambda m: None)
    synth.generate_kit({**cfg, "workers": 2}, mp, dem, EPSG, models, tmp_path / "b", log=lambda m: None)
    assert a["sensor_model"] == "realism_final" and len(a["style_sha256"]) == 64
    md = pd.read_csv(tmp_path / "a/metadata.csv")
    assert list(md.columns) == COLS and len(md) == 6
    lv = np.load(STYLE / "donors.npz")["L"]
    for fn in md.filename:
        im = cv2.imread(str(tmp_path / "a/images" / fn), cv2.IMREAD_UNCHANGED)
        assert im.dtype == np.uint16 and im.shape == (256, 320)
        assert lv.min() - 3000 < np.median(im) < lv.max() + 3000                     # the counts sit at a d1 donor's level
        assert np.array_equal(im, cv2.imread(str(tmp_path / "b/images" / fn), -1))
    assert not pd.read_csv(tmp_path / "a/info.csv").inverted.any()


def test_realism_final_differs_from_the_basic_sensor_on_the_same_poses(world, tmp_path):
    mp, dem = world
    synth.generate_kit({**SCFG, "sensor_model": "realism_final"}, mp, dem, EPSG, _models_with_style(tmp_path), tmp_path / "f", log=lambda m: None)
    synth.generate_kit(SCFG, mp, dem, EPSG, tmp_path / "models", tmp_path / "b", log=lambda m: None)
    f, b = pd.read_csv(tmp_path / "f/metadata.csv"), pd.read_csv(tmp_path / "b/metadata.csv")
    assert f.equals(b)                                                                # the sensor draws from its own stream: same poses
    fn = f.filename.iloc[0]
    assert not np.array_equal(cv2.imread(str(tmp_path / "f/images" / fn), -1), cv2.imread(str(tmp_path / "b/images" / fn), -1))


def test_realism_final_without_its_style_is_a_clear_error_and_a_bad_model_is_refused(world, tmp_path):
    mp, dem = world
    with pytest.raises(FileNotFoundError, match="sensor style"):
        synth.generate_kit({**SCFG, "sensor_model": "realism_final"}, mp, dem, EPSG, tmp_path / "models", tmp_path / "k", log=lambda m: None)
    with pytest.raises(ValueError, match="basic | realism_final"):
        synth.settings({**SCFG, "sensor_model": "other"})


def test_realism_final_is_deterministic_per_stream_and_fades_with_altitude():
    from geoloc.synth.realism_final import RealismFinal, fill_pan
    R = RealismFinal(STYLE)
    rng = np.random.default_rng(0)
    ir = cv2.GaussianBlur((rng.random((256, 320)) * 255).astype(np.uint8), (0, 0), 3)
    pan = fill_pan(np.where(rng.random((256, 320)) < 0.05, 0, ir).astype(np.uint8))
    assert (pan > 0).all()
    a, ia = R.apply(ir, pan, 500.0, np.random.default_rng([1, 2]))
    b, _ = R.apply(ir, pan, 500.0, np.random.default_rng([1, 2]))
    assert a.dtype == np.uint16 and np.array_equal(a, b) and 0 <= ia["donor"] < R.n
    lo = [R.apply(ir, pan, 150.0, np.random.default_rng([3, i]))[1]["fade"] for i in range(20)]
    hi = [R.apply(ir, pan, 2900.0, np.random.default_rng([3, i]))[1]["fade"] for i in range(20)]
    assert np.mean(hi) < np.mean(lo)                                                  # the haze lowers the contrast higher up


# ---------------------------------------------------------------- clouds under the realism_final sensor (preprocess.synth.clouds)

def _ir_pan(seed=0):
    from geoloc.synth.realism_final import fill_pan
    rng = np.random.default_rng(seed)
    ir = cv2.GaussianBlur((rng.random((256, 320)) * 255).astype(np.uint8), (0, 0), 3)
    return ir, fill_pan(ir)


def test_cloud_layer_hits_the_coverage_and_a_day_cloud_is_cold():
    from geoloc.synth import cloud_layer as CL
    rng = np.random.default_rng(1)
    scene = (cv2.GaussianBlur(rng.standard_normal((256, 320)).astype(np.float32), (0, 0), 3) * 300).astype(np.float32)
    for ctype in CL.TYPES:
        for cov in (0.05, 0.3, 0.7):
            out, a, rec = CL.composite(scene, 300.0, np.random.default_rng([2, int(cov * 100)]), ctype, cov, "day", False, 2500.0)
            assert out.shape == scene.shape and out.dtype == np.float32
            assert 0.0 <= a.min() and a.max() <= rec["alpha_max"] + 1e-6
            assert abs(rec["coverage"] - cov) < 0.05                                  # the edge blur moves the 50 % line only slightly
            if ctype != "cirrus":
                assert out[a > 0.5].mean() < scene.mean() - 3 * 300.0                 # day: the cloud is far colder than the ground
    a1 = CL.composite(scene, 300.0, np.random.default_rng(9), "cumulus", 0.3, "night", True, 2500.0)[0]
    a2 = CL.composite(scene, 300.0, np.random.default_rng(9), "cumulus", 0.3, "night", True, 2500.0)[0]
    assert np.array_equal(a1, a2)


def test_cloud_draw_only_high_frames_and_always_the_same_number_of_draws():
    from geoloc.synth import cloud_layer as CL
    on = CL.settings({"enabled": True, "p": 1.0})
    assert CL.draw(np.random.default_rng(0), 1999.0, "day", on) is None                   # below min_alt_m
    assert CL.draw(np.random.default_rng(0), 2500.0, "day", CL.settings({})) is None       # off by default
    assert CL.draw(np.random.default_rng(0), 2500.0, "day", CL.settings({"enabled": True, "p": 0.0})) is None
    c = CL.draw(np.random.default_rng(0), 2500.0, "night", on)
    assert c["type"] in CL.TYPES and 0.02 <= c["coverage_target"] <= 0.8 and c["condition"] == "night"
    r1, r2 = np.random.default_rng(4), np.random.default_rng(4)
    CL.draw(r1, 100.0, "day", on)
    CL.draw(r2, 2500.0, "day", on)
    assert r1.uniform() == r2.uniform()                                                    # the stream moves on the same either way
    s = [CL.draw(np.random.default_rng([7, i]), 2500.0, "day", CL.settings({"enabled": True})) for i in range(400)]
    assert 0.4 < np.mean([x is not None for x in s]) < 0.6                                # p 0.5
    with pytest.raises(ValueError, match="unknown keys"):
        CL.settings({"enable": True})
    with pytest.raises(ValueError, match="coverage_bins"):
        CL.settings({"coverage_bins": [[0.5, 0.2]]})


def test_realism_final_with_a_cloud_changes_only_the_cloud_and_its_shadow():
    from geoloc.synth import cloud_layer as CL
    from geoloc.synth.realism_final import RealismFinal
    R = RealismFinal(STYLE)
    ir, pan = _ir_pan()
    clear, ic = R.apply(ir, pan, 2500.0, np.random.default_rng([1, 2]))
    same, _ = R.apply(ir, pan, 2500.0, np.random.default_rng([1, 2]), cloud=None)
    assert np.array_equal(clear, same) and ic["cloud"] is None
    cloud = {"type": "cumulus", "coverage_target": 0.3, "condition": "day", "shadow_wanted": False, "bin": "20-40%"}
    cl, info = R.apply(ir, pan, 2500.0, np.random.default_rng([1, 2]), cloud=cloud, cloud_rng=np.random.default_rng(5))
    a = CL.cloud_alpha(np.random.default_rng(5), clear.shape, "cumulus", 0.3, 2500.0)[0]   # the first draws of the cloud stream
    assert info["cloud"]["type"] == "cumulus" and info["donor"] == ic["donor"] and info["level"] == ic["level"]
    free = a < 1e-4
    assert free.mean() > 0.3 and (np.abs(cl.astype(int) - clear.astype(int))[free] <= 1).mean() > 0.99   # clear sky: the same frame
    assert cl[a > 0.9].astype(float).mean() < clear[a > 0.9].astype(float).mean()          # under the cloud: colder (day)


def test_kit_with_clouds_keeps_the_poses_and_records_the_clouds(world, tmp_path):
    mp, dem = world
    models = _models_with_style(tmp_path)
    base = {**SCFG, "sensor_model": "realism_final"}
    off = synth.generate_kit(base, mp, dem, EPSG, models, tmp_path / "off", log=lambda m: None)
    on = synth.generate_kit({**base, "clouds": {"enabled": True, "p": 1.0, "min_alt_m": 0.0}}, mp, dem, EPSG, models, tmp_path / "on",
                            log=lambda m: None)
    none = synth.generate_kit({**base, "clouds": {"enabled": True, "p": 0.0}}, mp, dem, EPSG, models, tmp_path / "none", log=lambda m: None)
    assert off["clouds"]["n_clouded"] == 0 and on["clouds"]["n_clouded"] == 6 and none["clouds"]["n_clouded"] == 0
    assert (tmp_path / "off/metadata.csv").read_bytes() == (tmp_path / "on/metadata.csv").read_bytes()      # same poses, same truth
    inf = pd.read_csv(tmp_path / "on/info.csv")
    assert inf.cloud_type.isin(["cumulus", "stratus", "cirrus"]).all() and inf.cloud_coverage.between(0.0, 0.85).all()
    for fn in pd.read_csv(tmp_path / "off/metadata.csv").filename:
        im_off = cv2.imread(str(tmp_path / "off/images" / fn), -1)
        assert np.array_equal(im_off, cv2.imread(str(tmp_path / "none/images" / fn), -1))   # no cloud drawn: bit-identical to clouds off
        assert not np.array_equal(im_off, cv2.imread(str(tmp_path / "on/images" / fn), -1))
    with pytest.raises(ValueError, match="needs sensor_model realism_final"):
        synth.settings({**SCFG, "clouds": {"enabled": True}})
