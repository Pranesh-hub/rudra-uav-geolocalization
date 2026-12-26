"""Evaluation harness: scoring bands, geodesic distance, recall (synthetic data)."""

import numpy as np
import pandas as pd
import pytest
from pyproj import Geod

from geoloc.eval.score import geodesic_m, points_for_error, recall_at_k

SCORING = {"bins": [{"max_error_m": 100, "points": 8}, {"max_error_m": 250, "points": 4},
                    {"max_error_m": 500, "points": 2}],
           "beyond_points": -4, "no_match_points": 0}


# ---- scoring ------------------------------------------------------------------------------

def test_band_edges_are_half_open():
    err = [0.0, 99.9, 100.0, 249.99, 250.0, 499.9, 500.0, 1e6]
    pts, band = points_for_error(err, SCORING)
    assert pts.tolist() == [8, 8, 4, 4, 2, 2, -4, -4]
    assert band.tolist() == ["<100", "<100", "100-250", "100-250", "250-500", "250-500",
                             ">=500", ">=500"]


def test_geodesic_known_values():
    # one degree of latitude at the equator on WGS84: 110574.39 m (standard value)
    assert geodesic_m(0.0, 0.0, 1.0, 0.0) == pytest.approx(110574.39, abs=0.01)
    # one degree of longitude on the equator: a * pi / 180 = 111319.49 m
    assert geodesic_m(0.0, 0.0, 0.0, 1.0) == pytest.approx(111319.49, abs=0.01)
    d = geodesic_m([30.0, np.nan], [120.0, 120.0], [30.0, 30.0], [120.0, 120.0])
    assert d[0] == 0.0 and np.isnan(d[1])


def test_recall_at_k():
    truth = pd.DataFrame({"name": ["a", "b", "c"], "lat": 30.0, "lon": 120.0})
    lon, lat, _ = Geod(ellps="WGS84").fwd([120.0] * 4, [30.0] * 4, [0, 0, 90, 0], [500, 50, 200, 2000])
    cands = pd.DataFrame({"name": ["a", "a", "b", "b"], "rank": [1, 2, 1, 2],
                          "latitude": lat, "longitude": lon, "score": 1.0})
    r = recall_at_k(cands, truth, [1, 2], [100, 250])
    # a: rank 2 within 100; b: rank 1 within 250 only; c: no candidates
    assert r.loc[1, "within_100m"] == 0 and r.loc[2, "within_100m"] == pytest.approx(1 / 3)
    assert r.loc[1, "within_250m"] == pytest.approx(1 / 3)
    assert r.loc[2, "within_250m"] == pytest.approx(2 / 3)

