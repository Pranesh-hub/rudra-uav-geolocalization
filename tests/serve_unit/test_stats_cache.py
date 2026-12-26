"""UAVLOC_STATS_CACHE: grid_transform returns an equal transform from a cache, never shares it between grids or settings."""
import types
import numpy as np
import pytest
from geoloc.coarse import stats as S


@pytest.fixture(autouse=True)
def _clean():
    S._STATS.clear(); S._TRANSFORMS.clear()     # _STATS is keyed by id(features) for grids without a store dir: a freed array's id can be reused by the next test
    yield
    S._STATS.clear(); S._TRANSFORMS.clear()


def _grid(name, seed, D=16, shape=(12, 14)):
    r = np.random.default_rng(seed)
    g = types.SimpleNamespace(features=r.normal(size=shape + (D,)).astype(np.float32), valid=np.ones(shape, bool), meta={"name": name}, store_dir=None)
    return g


def _q(mode):
    return {"stats": mode, "center": "self", "stats_eps": 1e-3, "coral_shrink": 0.1, "m2_lambda": 0.1, "m2_dims": None}


@pytest.mark.parametrize("mode", ["m1", "m2"])
def test_cache_equal_and_reused(monkeypatch, mode):
    g = _grid("L", 0)
    monkeypatch.delenv("UAVLOC_STATS_CACHE", raising=False)
    a = S.grid_transform(g, _q(mode), log=lambda *_: None)
    monkeypatch.setenv("UAVLOC_STATS_CACHE", "1"); S._TRANSFORMS.clear()
    b = S.grid_transform(g, _q(mode), log=lambda *_: None); c = S.grid_transform(g, _q(mode), log=lambda *_: None)
    assert b is c and a is not b
    if mode == "m2":
        assert np.array_equal(a.W, b.W) and a.lam == b.lam
    assert np.array_equal(a.stats.mu, b.stats.mu) and a.tag == b.tag
    f = np.random.default_rng(1).normal(size=(2, 4, 4, 16)).astype(np.float32); v = np.ones((2, 4, 4), bool)
    assert np.array_equal(S.apply_query_stats(f, v, a), S.apply_query_stats(f, v, b))


def test_not_shared_across_grids_or_settings(monkeypatch):
    monkeypatch.setenv("UAVLOC_STATS_CACHE", "1"); S._TRANSFORMS.clear()
    g1, g2 = _grid("L", 0), _grid("L", 1)
    t1, t2 = S.grid_transform(g1, _q("m2"), log=lambda *_: None), S.grid_transform(g2, _q("m2"), log=lambda *_: None)
    assert t1 is not t2 and not np.array_equal(t1.W, t2.W)
    q2 = {**_q("m2"), "m2_lambda": 0.5}
    assert S.grid_transform(g1, q2, log=lambda *_: None) is not t1


def test_none_mode_and_off(monkeypatch):
    monkeypatch.setenv("UAVLOC_STATS_CACHE", "1")
    assert S.grid_transform(_grid("L", 0), _q("none"), log=lambda *_: None) is None
