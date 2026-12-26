"""The base config of the unit tests: configs/default.yaml plus the three data facts the tests were written against.

They were the config_overrides of the Thermal-UAV dataset profile (configs/datasets/thermal_uav.yaml, on main): feature levels 4 / 8 / 16 m,
its area_frac_edges, and the official sigma scoring with the GPS truth columns. Pinned here so that configs/ holds the Pokhran files only.
"""
from geoloc.eval.benchmark import deep_merge, load_config

OVERRIDES = {
    "coarse": {"levels_m": [4, 8, 16]},
    "benchmark": {"area_frac_edges": [0, 0.3, 0.6, 1.0]},
    "scoring": {"mode": "sigma", "truth": {"lat": "gnss_lat", "lon": "gnss_lon"}},
}


def base_config(path="configs/default.yaml") -> dict:
    """configs/default.yaml (no dataset profile) with OVERRIDES merged."""
    return deep_merge(load_config(path), OVERRIDES)
