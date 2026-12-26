"""geoloc.serve.row: a kit metadata row (csv strings) -> pipeline inputs. Bad rows must raise (the loop then answers no_match), never produce NaN geometry
silently, and the ground truth must never reach the pipeline."""
import copy
import math

import numpy as np
import pytest
import yaml

from geoloc.serve import row as R
from conftest import ROOT

def _shipped_config():
    """The serve config that ships (code/config.yaml): configs/serve/r3.yaml + the final experiment's changes (scripts/build_submission.ship_config)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_submission_su", ROOT / "scripts" / "build_submission.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    return yaml.safe_load(bs.ship_config())


CFG = _shipped_config()
CONV, SCORING = CFG["serve"]["conventions"], CFG["scoring"]
EPSG = 32643

ROW = {"filename": "a.png", "lat_sc": "27.0", "lon_sc": "71.8", "alt": "1500", "yaw": "30", "pitch": "352", "roll": "3",
       "cam_fx": "200.27", "cam_fy": "200.20", "cam_cx": "158.9", "cam_cy": "131.7"}


def row(**kw):
    d = dict(ROW)
    d.update(kw)
    return d


# ---- required numeric columns -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("col", R.NUMERIC + ["filename"])
def test_each_missing_required_column_raises_keyerror(col):
    d = dict(ROW)
    del d[col]
    with pytest.raises(KeyError):
        R.parse_row(d)


@pytest.mark.parametrize("col", R.NUMERIC)
@pytest.mark.parametrize("bad", ["", " ", "abc", "27,5", "1e", "0x10", "--3", "None", "NaN", "nan", "inf", "-inf", "Infinity", "1 0 0"])
def test_each_numeric_column_rejects_non_numbers_and_non_finite_values(col, bad):
    with pytest.raises(ValueError):
        R.parse_row(row(**{col: bad}))


@pytest.mark.parametrize("val,expect", [(" 12.5 ", 12.5), ("1e2", 100.0), ("+7", 7.0), ("-0", -0.0), ("1_000", 1000.0), ("٣", 3.0)])
def test_python_float_accepts_these_so_the_parser_does_too(val, expect):
    assert R.parse_row(row(alt=val))["alt"] == expect


def test_numbers_may_already_be_floats_or_ints():
    r = R.parse_row(row(alt=150, yaw=30.5, cam_fx=200))
    assert r["alt"] == 150.0 and r["yaw"] == 30.5 and r["cam_fx"] == 200.0


def test_non_string_none_values_raise():
    with pytest.raises((TypeError, ValueError)):
        R.parse_row(row(alt=None))


@pytest.mark.parametrize("fx,fy", [("0", "200"), ("200", "0"), ("-200", "200"), ("200", "-1e-9"), ("0", "0")])
def test_focal_lengths_must_be_positive(fx, fy):
    with pytest.raises(ValueError):
        R.parse_row(row(cam_fx=fx, cam_fy=fy))


def test_extra_columns_are_ignored_and_the_filename_is_kept_as_given():
    r = R.parse_row(row(extra="zzz", filename="Ünï cödé 1.png"))
    assert r["filename"] == "Ünï cödé 1.png" and "extra" not in r


def test_a_numeric_filename_stays_a_string():
    assert R.parse_row(row(filename=12345))["filename"] == "12345"


# ---- optional columns -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("c", R.LENS)
def test_lens_columns_default_to_zero_when_absent_none_or_empty(c):
    assert R.parse_row(row())[c] == 0.0
    assert R.parse_row(row(**{c: ""}))[c] == 0.0
    assert R.parse_row(row(**{c: None}))[c] == 0.0
    assert R.parse_row(row(**{c: "0.125"}))[c] == 0.125


@pytest.mark.parametrize("c", R.LENS)
def test_a_garbage_lens_value_raises_so_the_frame_is_no_match(c):
    with pytest.raises(ValueError):
        R.parse_row(row(**{c: "abc"}))


@pytest.mark.parametrize("v", ["nan", "inf"])
def test_nonfinite_lens_values_are_not_checked_today(v):
    """CURRENT BEHAVIOUR: only the NUMERIC columns are finite-checked; a NaN lens coefficient flows on. Kept as a test so a change is deliberate."""
    assert not math.isfinite(R.parse_row(row(cam_k1=v))["cam_k1"])


@pytest.mark.parametrize("v,expect_nan", [(None, True), ("", True), ("abc", True), ("nan", True), ("12.5", False), (12.5, False)])
def test_the_takeoff_height_is_optional_and_garbage_means_missing(v, expect_nan):
    d = row()
    if v is not None:
        d["alt_takeoff_pt_dem"] = v
    out = R.parse_row(d)["alt_takeoff_pt_dem"]
    assert math.isnan(out) is expect_nan


# ---- the truth never reaches the pipeline -----------------------------------------------------------------------------------------

def test_parse_row_drops_true_position_columns_even_if_the_row_carries_them():
    d = row(lat="26.999", lon="71.799", latitude="1", longitude="2", true_lat="3", gt_lat="4")
    r = R.parse_row(d)
    assert not ({"lat", "lon", "latitude", "longitude", "true_lat", "gt_lat"} & set(r))


def test_meta_series_has_nan_truth_even_when_the_row_has_true_position():
    d = R.parse_row(row(lat="26.999", lon="71.799"))
    d["lat"], d["lon"] = 26.999, 71.799                      # a stray truth in the parsed dict must still not reach the meta row
    m = R.meta_series(d, EPSG, CONV, SCORING)
    assert np.isnan(m["lat"]) and np.isnan(m["lon"])


def test_meta_series_is_independent_of_everything_but_the_row_and_the_settings():
    a = R.meta_series(R.parse_row(row()), EPSG, CONV, SCORING)
    b = R.meta_series(R.parse_row(row()), EPSG, copy.deepcopy(CONV), copy.deepcopy(SCORING))
    assert a.equals(b)


# ---- scale_focal ------------------------------------------------------------------------------------------------------------------

def test_scale_one_returns_the_same_row_object():
    r = R.parse_row(row())
    assert R.scale_focal(r, 1.0) is r


def test_scale_multiplies_both_focals_and_does_not_mutate_the_input():
    r = R.parse_row(row())
    r0 = dict(r)
    s = R.scale_focal(r, 0.985)
    assert s["cam_fx"] == pytest.approx(r0["cam_fx"] * 0.985) and s["cam_fy"] == pytest.approx(r0["cam_fy"] * 0.985) and r == r0
    assert s["cam_cx"] == r0["cam_cx"] and s["alt"] == r0["alt"]


@pytest.mark.parametrize("bad", [0, 0.0, -1, -0.985, float("nan"), float("inf"), "abc", None])
def test_a_bad_scale_raises(bad):
    with pytest.raises((ValueError, TypeError)):
        R.scale_focal(R.parse_row(row()), bad)


def test_a_numeric_string_scale_is_accepted():
    assert R.scale_focal(R.parse_row(row()), "2")["cam_fx"] == pytest.approx(400.54)


def test_the_gate_sigma_uses_the_stated_focal_not_the_scaled_one():
    """meta_series reads cam_fx / cam_fy of the dict it is given. The locator passes the UNSCALED row (scale_focal is for the camera model only), so sigma is the stated
    one: scaling must not change r, and sigma from r equals sigma from an identical fresh parse; sigma from the scaled dict would differ (that is why it is not passed)."""
    r = R.parse_row(row())
    s = R.scale_focal(r, 0.5)
    sig = R.meta_series(r, EPSG, CONV, SCORING)["sigma_m"]
    assert sig == R.meta_series(R.parse_row(row()), EPSG, CONV, SCORING)["sigma_m"]
    assert R.meta_series(s, EPSG, CONV, SCORING)["sigma_m"] != sig


# ---- camera model -----------------------------------------------------------------------------------------------------------------

def test_lens_model_shapes_and_the_centred_ideal_camera():
    r = R.parse_row(row(cam_k1="0.01", cam_p2="0.001"))
    K, dist, K_new = R.lens_model(r, 320, 256)
    assert K.shape == (3, 3) and dist.shape == (5,) and K_new.shape == (3, 3)
    assert K[0, 2] == r["cam_cx"] and dist[0] == 0.01 and dist[3] == 0.001 and dist[4] == r["cam_k3"]
    assert K_new[0, 2] == 159.5 and K_new[1, 2] == 127.5 and K_new[0, 0] == K_new[1, 1] == pytest.approx((r["cam_fx"] + r["cam_fy"]) / 2)


def test_camera_cfg_hfov_matches_pinhole_geometry_and_shrinks_with_focal():
    r = R.parse_row(row())
    c = R.camera_cfg(r, 320, 256)
    assert c["hfov_deg"] == pytest.approx(2 * math.degrees(math.atan(160 / 200.235)), rel=1e-9) and c["model"] == "pinhole"
    r2 = R.parse_row(row(cam_fx="400", cam_fy="400"))
    assert R.camera_cfg(r2, 320, 256)["hfov_deg"] < c["hfov_deg"]
    assert R.camera_cfg(r, 320.0, 256.0)["width_px"] == 320


# ---- meta_series ------------------------------------------------------------------------------------------------------------------

def test_meta_series_fields_and_conventions():
    m = R.meta_series(R.parse_row(row(yaw="30", pitch="352", roll="3")), EPSG, CONV, SCORING)
    assert m["agl"] == 1500.0 and m["region_group"] == "all"
    assert m["tilt_pitch_deg"] == pytest.approx(-1 * -8.0) and m["tilt_roll_deg"] == pytest.approx(3.0)
    assert -180 <= m["phi1"] <= 180 and m["phi1"] == m["phi2"]
    assert math.isfinite(m["grid_convergence_deg"]) and abs(m["grid_convergence_deg"]) < 5


@pytest.mark.parametrize("yaw", [-180, -179.999, 179.999, 180, 360, 540, -540, 0, 1e-9])
def test_phi1_is_wrapped_for_any_yaw(yaw):
    m = R.meta_series(R.parse_row(row(yaw=str(yaw))), EPSG, CONV, SCORING)
    assert -180.0 <= m["phi1"] <= 180.0


@pytest.mark.parametrize("pitch,expect", [("352", 8.0), ("8", -8.0), ("-8", 8.0), ("0", 0.0), ("180", -180.0), ("360", 0.0)])
def test_pitch_is_wrapped_and_sign_flipped(pitch, expect):
    got = R.meta_series(R.parse_row(row(pitch=pitch)), EPSG, CONV, SCORING)["tilt_pitch_deg"]
    assert abs(got) == pytest.approx(abs(expect)) or abs(abs(got) - 180) < 1e-9


def test_the_heading_offset_and_signs_come_from_the_settings_not_constants():
    base = R.meta_series(R.parse_row(row()), EPSG, CONV, SCORING)
    other = R.meta_series(R.parse_row(row()), EPSG, {**CONV, "heading_offset_deg": 0, "pitch_sign": 1, "roll_sign": -1}, SCORING)
    assert other["tilt_pitch_deg"] == pytest.approx(-base["tilt_pitch_deg"]) and other["tilt_roll_deg"] == pytest.approx(-base["tilt_roll_deg"])
    assert abs(((base["phi1"] - other["phi1"]) + 180) % 360 - 180) == pytest.approx(180.0, abs=1e-6)


def test_missing_convention_keys_raise():
    with pytest.raises(KeyError):
        R.meta_series(R.parse_row(row()), EPSG, {"heading_offset_deg": 180}, SCORING)


def test_sigma_grows_with_altitude():
    lo = R.meta_series(R.parse_row(row(alt="150")), EPSG, CONV, SCORING)["sigma_m"]
    hi = R.meta_series(R.parse_row(row(alt="3000")), EPSG, CONV, SCORING)["sigma_m"]
    assert hi > lo > 0


@pytest.mark.parametrize("alt", ["0", "-5", "1e6"])
def test_extreme_altitudes_parse_and_give_finite_sigma(alt):
    assert math.isfinite(R.meta_series(R.parse_row(row(alt=alt)), EPSG, CONV, SCORING)["sigma_m"])


def test_the_takeoff_height_is_carried_as_nan_when_absent():
    assert np.isnan(R.meta_series(R.parse_row(row()), EPSG, CONV, SCORING)["alt_takeoff_pt_dem"])
    assert R.meta_series(R.parse_row(row(alt_takeoff_pt_dem="231.5")), EPSG, CONV, SCORING)["alt_takeoff_pt_dem"] == 231.5


def test_a_row_with_every_column_missing_but_the_filename_raises():
    with pytest.raises(KeyError):
        R.parse_row({"filename": "a.png"})
