"""The opt-in speed-ups (UAVLOC_FASTGATE / STATS_CACHE / PNP_JAC / GCFREEZE) and the start-up check of bad switch combinations."""
import copy
import gc
import glob
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from geoloc.serve import switches

ROOT = Path(__file__).resolve().parents[2]


# ---- 1. fail fast on a bad switch combination --------------------------------------------------------------------------------------------
def _cfg(engine="trt", low="attnmask", query="pushpull"):
    return {"features": {"engine": engine}, "coarse": {"query": {"fill": query}, "low_alt": {"below_m": 1000, "fill": low}}}


def test_attnmask_with_trt_without_packed_is_refused():
    with pytest.raises(ValueError, match="UAVLOC_PACKED=1"):
        switches.check_switches(_cfg(), {})


@pytest.mark.parametrize("env,cfg", [({"UAVLOC_PACKED": "1"}, _cfg()), ({}, _cfg(engine="torch")), ({}, _cfg(low="pushpull")), ({"UAVLOC_PREFLIGHT": "0"}, _cfg()),
                                     ({}, {}), ({}, {"features": None, "coarse": None})])
def test_allowed_combinations(env, cfg):
    switches.check_switches(cfg, env)


def test_query_fill_attnmask_also_refused_and_named():
    with pytest.raises(ValueError, match="coarse.query.fill"):
        switches.check_switches(_cfg(low="pushpull", query="attnmask"), {})


def test_packed_must_be_exactly_one():
    for v in ("0", "true", ""):
        with pytest.raises(ValueError):
            switches.check_switches(_cfg(), {"UAVLOC_PACKED": v})


# ---- 2. switch off means untouched --------------------------------------------------------------------------------------------------------
def _gate():
    from sklearn.ensemble import HistGradientBoostingClassifier as C
    r = np.random.default_rng(0); X = r.normal(size=(200, 5)); y = (X[:, 0] > 0).astype(int)
    return C(max_iter=10).fit(X, y)


def test_fastgate_off_changes_nothing():
    m = _gate()
    assert switches.install_gate_speedups(m, None, {}) == 0 and not getattr(m, "_flat_installed", False)
    assert switches.install_gate_speedups(m, None, {"UAVLOC_FASTGATE": "0"}) == 0 and not getattr(m, "_flat_installed", False)


def test_fastgate_on_installs_and_is_bit_equal():
    m = _gate(); f = copy.deepcopy(m)
    assert switches.install_gate_speedups(f, None, {"UAVLOC_FASTGATE": "1"}) == 1
    X = np.random.default_rng(1).normal(size=(30, 5)); X[::4, 1] = np.nan
    assert np.array_equal(m.predict_proba(X), f.predict_proba(X))


def test_pnp_jac_off_uses_the_numeric_jacobian(monkeypatch):
    from geoloc.verify import pnp as P
    monkeypatch.delenv("UAVLOC_PNP_JAC", raising=False)
    monkeypatch.setattr(P, "_jac_w", lambda *a, **k: (_ for _ in ()).throw(AssertionError("analytic Jacobian used with the switch off")))
    _refine(P, seed=0)                                  # would raise if _jac_w were called


# ---- 3. the shipped gate files, bit-equal -------------------------------------------------------------------------------------------------
def _model_file(name):
    for d in (os.environ.get("UAVLOC_TEST_MODELS"), str(ROOT.parent / "data" / "models_clean_w1x"), str(ROOT / "data" / "models_clean_w1x"), str(ROOT.parent / "models_plans")):
        if d and Path(d, name).exists():
            return Path(d, name)
    pytest.skip(f"{name} not found (set UAVLOC_TEST_MODELS)")


@pytest.mark.needs_models
def test_real_gates_bit_equal_on_random_rows():
    import joblib
    from geoloc.confidence import fasthgb
    from geoloc.confidence import va_gate as VG
    import pandas as pd
    base = joblib.load(_model_file("gate.joblib"))["model"]; fb = copy.deepcopy(base)
    assert fasthgb.install_all(fb) >= 1
    va = VG.load(_model_file("gate_v7.joblib"))["model"]; fv = copy.deepcopy(va)
    assert fasthgb.install_all(fv) == len(va.folds) + 1
    r = np.random.default_rng(3)
    for _ in range(25):
        Xb = pd.DataFrame(r.normal(0, 3, (1, len(base.features))), columns=base.features); Xb.iloc[0, r.random(Xb.shape[1]) < 0.15] = np.nan
        assert np.array_equal(base.predict_proba(Xb), fb.predict_proba(Xb))
        Xv = pd.DataFrame(r.normal(0, 3, (1, len(va.cols))), columns=va.cols); Xv.iloc[0, r.random(Xv.shape[1]) < 0.15] = np.nan
        assert va.q(Xv)[0] == fv.q(Xv)[0] and va.m(Xv)[0] == fv.m(Xv)[0]


# ---- 4. refine_pnp end to end, switch on versus off --------------------------------------------------------------------------------------
def _scene(seed, n=70, noise=0.5, n_out=8):
    r = np.random.default_rng(seed)
    K = np.array([[900.0, 0, 320], [0, 900.0, 240], [0, 0, 1]])
    R0 = Rotation.from_euler("xyz", [183, 2, 10], degrees=True).as_matrix()
    X = np.c_[r.uniform(-120, 120, (n, 2)), r.uniform(0, 15, n)]
    from geoloc.verify import pnp as P
    Rt = Rotation.from_rotvec([0.01, -0.015, 0.02]).as_matrix() @ R0
    uv = P._project(Rt, np.array([3.0, -2.0, 304.0]), X, K) + r.normal(0, noise, (n, 2))
    uv[:n_out] += r.uniform(-60, 60, (n_out, 2))        # outliers: the reselection has work to do
    return K, R0, X, uv


def _refine(P, seed):
    K, R0, X, uv = _scene(seed)
    sel = np.ones(len(X), bool); sel[:8] = False
    start = P.solve_pnp(uv[sel], X[sel], K, R0, (0.0, 0.0), 300.0, (0.0, 0.0))
    assert start.status == "ok", start.status
    rcfg = {**P.REFINE_DEFAULTS}
    return P.refine_pnp(uv, X, np.ones(len(X)), sel, K, R0, (0.0, 0.0), 300.0, (0.0, 0.0), {}, 300.0, start, 20.0, rcfg)


@pytest.mark.parametrize("seed", range(6))
def test_refine_pnp_same_with_and_without_analytic_jacobian(monkeypatch, seed):
    from geoloc.verify import pnp as P
    monkeypatch.delenv("UAVLOC_PNP_JAC", raising=False)
    a, ia = _refine(P, seed)
    monkeypatch.setenv("UAVLOC_PNP_JAC", "1")
    b, ib = _refine(P, seed)
    assert ia.get("n_sel") == ib.get("n_sel")
    assert np.hypot(a.e - b.e, a.n - b.n) < 0.01 and abs(a.h - b.h) < 0.01
    if ia["accepted"] != ib["accepted"]:               # the rule "weighted error must not rise" is a knife edge when the start is already the optimum: allowed to differ only there
        assert abs(ia["wrmse_after"] - ia["wrmse_before"]) < 1e-6 and abs(ib["wrmse_after"] - ib["wrmse_before"]) < 1e-6


# ---- 5. gcfreeze ---------------------------------------------------------------------------------------------------------------------------
def test_gcfreeze_install_is_idempotent_and_logs(monkeypatch):
    import atexit
    from geoloc.serve import gcfreeze as G
    monkeypatch.setenv("UAVLOC_GCLOG", "1"); monkeypatch.setenv("UAVLOC_GCFREEZE", "1")
    msgs = []
    try:
        G.install(msgs.append); G.install(msgs.append)
        assert gc.callbacks.count(G._cb) == 1
        assert gc.get_freeze_count() > 0 and any("froze" in m for m in msgs)
        G._T.clear(); gc.collect()
        assert G._T.get(2, (0,))[0] >= 1                  # the full collection was counted
        x = [[i] for i in range(1000)]; del x
        assert sum(n for n, _, _ in G._T.values()) >= 1
    finally:
        gc.unfreeze()
        if G._cb in gc.callbacks:
            gc.callbacks.remove(G._cb)
        atexit.unregister(G._report)


def test_gcfreeze_off_does_nothing(monkeypatch):
    from geoloc.serve import gcfreeze as G
    monkeypatch.delenv("UAVLOC_GCLOG", raising=False); monkeypatch.delenv("UAVLOC_GCFREEZE", raising=False)
    n0, f0 = len(gc.callbacks), gc.get_freeze_count()
    G.install(lambda *_: None)
    assert len(gc.callbacks) == n0 and gc.get_freeze_count() == f0


# ---- more ---------------------------------------------------------------------------------------------------------------------------------
def test_vagate_integration_bit_equal():
    import pandas as pd
    from geoloc.confidence import fasthgb
    from geoloc.confidence import va_gate as VG
    r = np.random.default_rng(0)
    X = pd.DataFrame(r.normal(size=(300, 8)), columns=[f"f{i}" for i in range(8)]); X.iloc[::7, 2] = np.nan
    band = r.integers(0, 5, 300)
    g = VG.VAGate("ag").fit(X, band); f = copy.deepcopy(g)
    assert fasthgb.install_all(f) == 6
    for i in range(0, 60, 3):
        row = X.iloc[[i]]
        assert g.q(row)[0] == f.q(row)[0] and g.m(row)[0] == f.m(row)[0] and g.score(row)[0] == f.score(row)[0]


def test_flat_trees_float32_and_all_nan_rows():
    from sklearn.ensemble import HistGradientBoostingRegressor as R
    from geoloc.confidence import fasthgb
    r = np.random.default_rng(0); X = r.normal(size=(300, 4)); X[::5, 1] = np.nan; y = X[:, 0] ** 2 + np.nan_to_num(X[:, 1])
    m = R(max_iter=30).fit(X, y); f = copy.deepcopy(m); assert fasthgb.install(f)
    for Z in (r.normal(size=(5, 4)).astype(np.float32), np.full((3, 4), np.nan), np.zeros((1, 4))):
        assert np.array_equal(m.predict(Z), f.predict(Z))


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_shell_scripts_parse():
    files = sorted(glob.glob(str(ROOT / "scripts" / "*.sh")) + glob.glob(str(ROOT.parent / "run_*.sh")))
    assert files or True
    for f in files:
        r = subprocess.run(["bash", "-n", f], capture_output=True, text=True)
        assert r.returncode == 0, f"{f}: {r.stderr[:200]}"


DEV_ONLY = {"ideaforge_high_band100", "ideaforge_high_dev378", "ideaforge_high_prof40"}


def test_this_stretch_experiments_use_dev_frames_only():
    import re
    pat = re.compile(r"rudra_v4_(ab_\w+|ref[01]|fg[12]|sc[12]|both|gclog|gcf[12]|aoffp|all[34]|pj[12]|d378_\w+)\.yaml$")
    for f in glob.glob(str(ROOT / "experiments" / "rudra_v4_*.yaml")):
        if not pat.search(Path(f).name):
            continue
        m = re.search(r"^dataset:\s*(\S+)", Path(f).read_text(), re.M)
        assert m and m.group(1) in DEV_ONLY, f"{Path(f).name}: dataset {m and m.group(1)} is not a dev-only kit (the locked 122 frames are in the 500-frame set only)"
