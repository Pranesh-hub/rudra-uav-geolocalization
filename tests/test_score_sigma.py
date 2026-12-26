"""Scoring v2 (problem statement, sigma bands): geoloc.eval.score in sigma mode; the metres mode
(UAV-VisLoc) must not change."""

import copy

import numpy as np
import pytest

from geoloc.confidence.features import band_points, error_bands
from geoloc.decide.decide import decide, expected_score
from geoloc.eval import score as S
from geoloc.eval.benchmark import load_config

CFG = load_config("configs/default.yaml")
METRES = CFG["scoring"]
SIGMA = {**copy.deepcopy(METRES), "mode": "sigma"}
F_COMP = 196.4                      # the PS example: sigma ~ 17 m at h = 1000 m


def sig(h, f=F_COMP):
    return float(S.sigma_m(h, f, SIGMA))


def test_config_defaults_are_the_official_table():
    s = CFG["scoring"]
    assert s["mode"] == "metres"                             # UAV-VisLoc keeps its metre bands
    sg = s["sigma"]
    assert (sg["floor_m"], sg["gsd_mult"], sg["min_altitude_m"]) == (8, 3, 100)
    assert [(b["max_sigma"], b["points"]) for b in sg["bands"]] == [(1, 10), (2, 6), (4, 3), (8, 0)]
    assert (sg["beyond_points"], sg["no_match_points"], sg["boundary"]) == (-20, 0, "inclusive")
    assert sg["camera"] == "dataset" and sg["competition_f_px"] == 196.4
    assert METRES["truth"] == {"lat": "lat", "lon": "lon"}


def test_sigma_formula_ps_example_and_the_altitude_floor():
    assert float(S.gsd_m(1000, F_COMP, SIGMA)) == pytest.approx(5.09, abs=0.01)
    assert sig(1000) == pytest.approx(17.3, abs=0.1)         # PS: GSD ~ 5.09 m, sigma ~ 17.3 m
    assert sig(1000) == pytest.approx(np.sqrt(8**2 + (3 * 1000 / F_COMP) ** 2))
    assert sig(50) == sig(100) == sig(0)                     # h_eff = max(h, 100)
    assert float(S.gsd_m(50, F_COMP, SIGMA)) == pytest.approx(100 / F_COMP)
    assert sig(100) == pytest.approx(8.1, abs=0.05)          # the problem statement's example
    assert sig(3000) == pytest.approx(46.5, abs=0.1)
    # Thermal-UAV M4T: f = 2005 px, sigma ~ 8.0 m at 300 m
    assert sig(300, 2005.4) == pytest.approx(8.01, abs=0.01)
    s = S.sigma_m(np.array([100.0, 1000.0]), np.array([F_COMP, F_COMP]), SIGMA)
    assert s.shape == (2,) and s[1] > s[0]                   # vectorised


def test_ps_example_points():
    s = sig(1000)
    pts, band = S.points_for_error(S.error_units([17.0, 139.0], [s, s], SIGMA), SIGMA)
    assert pts.tolist() == [10.0, -20.0] and band.tolist() == ["<=1s", ">8s"]


@pytest.mark.parametrize("k, expected", [(1, 10), (2, 6), (4, 3), (8, 0)])
def test_boundaries_are_inclusive_and_the_better_band_wins(k, expected):
    s = sig(300, 2005.4)
    assert S.points_for_error(k * s / s, SIGMA)[0].item() == expected      # exactly k sigma
    just_above = S.points_for_error(np.nextafter(float(k), 10.0), SIGMA)[0].item()
    assert just_above == {1: 6, 2: 3, 4: 0, 8: -20}[k]                       # next band down


def test_bands_cover_the_range_and_nan_is_beyond():
    err = np.array([0.0, 0.99, 1.0, 1.01, 2.0, 3.9, 4.0, 7.99, 8.0, 8.01, 1e9, np.nan])
    pts, _ = S.points_for_error(err, SIGMA)
    assert pts.tolist() == [10, 10, 10, 6, 6, 3, 3, 0, 0, -20, -20, -20]
    assert error_bands(err, SIGMA).tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]
    assert band_points(SIGMA).tolist() == [10, 6, 3, 0, -20]


def test_labels_keys_and_the_oracle():
    assert S.band_labels(SIGMA) == ["<=1s", "1-2s", "2-4s", "4-8s", ">8s"]
    assert S.band_keys(SIGMA) == ["le1s", "1s_2s", "2s_4s", "4s_8s", "gt8s", "no_match"]
    err = np.array([0.5, 3.0, 4.0, 4.5, 9.0, np.nan])
    assert S.earns_points(err, SIGMA).tolist() == [True, True, True, False, False, False]  # <= 4 sigma


def test_score_errors_table_and_no_match():
    s = np.array([10.0, 10.0, 10.0, 10.0])
    t = S.score_errors([10.0, 25.0, 90.0, 5.0], s, SIGMA, answered=[True, True, True, False])
    assert t.points.tolist() == [10, 3, -20, 0]
    assert t.band.tolist() == ["<=1s", "2-4s", ">8s", "no_match"]
    assert t.err_sigma.tolist() == [1.0, 2.5, 9.0, 0.5]


def test_accuracy_score_counts_no_match_and_floors_at_zero():
    assert S.accuracy_score([10, 10, 10, 10], SIGMA) == 1.0
    assert S.accuracy_score([10, 6, 0, 0], SIGMA) == pytest.approx(16 / 40)
    assert S.accuracy_score([10, 0, 0, 0], SIGMA) == pytest.approx(0.25)      # no match counts in N
    assert S.accuracy_score([10, -20, 0], SIGMA) == 0.0                       # negative -> 0
    assert S.accuracy_score([-20, -20], SIGMA) == 0.0
    assert S.final_score([10, 6, 0, 0], SIGMA) == pytest.approx(60 * 0.4)
    assert np.isnan(S.accuracy_score([], SIGMA))


def test_decide_in_sigma_mode_answers_iff_p_is_above_two_thirds():
    d_cfg = {"min_expected_score": 0.0}
    for p, ans in ((0.70, True), (0.67, True), (0.66, False), (0.30, False)):
        P = np.array([[p, 0, 0, 0, 1 - p]])                  # only "<= 1 sigma" or "> 8 sigma"
        assert expected_score(P, SIGMA)[0] == pytest.approx(10 * p - 20 * (1 - p))
        assert bool(decide(P, None, d_cfg, SIGMA).answer.iloc[0]) is ans
    # the 4-8 sigma band costs nothing, so its probability only helps
    P = np.array([[0.4, 0.0, 0.0, 0.4, 0.2]])                # E = 4 + 0 - 4 = 0 -> not > 0
    assert not decide(P, None, d_cfg, SIGMA).answer.iloc[0]
    P = np.array([[0.4, 0.0, 0.0, 0.5, 0.1]])                # E = 4 - 2 = 2 > 0
    assert decide(P, None, d_cfg, SIGMA).answer.iloc[0]
    # the metres table keeps the old threshold: 8 p - 4 (1 - p) > 0 iff p > 1/3
    Pm = np.array([[0.34, 0, 0, 0.66]])
    assert decide(Pm, None, d_cfg, METRES).answer.iloc[0]


# ---- the metres mode (UAV-VisLoc) is unchanged -------------------------------------------------
