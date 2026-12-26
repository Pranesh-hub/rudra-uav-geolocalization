"""UAVLOC_PNP_JAC: the analytic Jacobian of the PnP refinement residuals equals finite differences, and refine_pnp reaches the same solution with it."""
import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.spatial.transform import Rotation

from geoloc.verify import pnp as P

CFG = {"sigma_att_deg": 2.0, "sigma_h_frac": 0.05}


def _scene(n=60, seed=0, noise=0.5):
    r = np.random.default_rng(seed)
    K = np.array([[900.0, 0, 320], [0, 900.0, 240], [0, 0, 1]])
    R0 = Rotation.from_euler("xyz", [180 + 3, 2, 10], degrees=True).as_matrix()
    C0 = np.array([0.0, 0.0, 300.0])
    X = np.c_[r.uniform(-120, 120, (n, 2)), r.uniform(0, 15, n)]
    x_true = np.r_[0.01, -0.015, 0.02, 3.0, -2.0, 4.0]
    Rt = Rotation.from_rotvec(x_true[:3]).as_matrix() @ R0
    Ct = np.array([C0[0] + x_true[3], C0[1] + x_true[4], x_true[5] + C0[2] * 0 + 300.0])
    uv = P._project(Rt, Ct, X, K) + r.normal(0, noise, (n, 2))
    return K, R0, C0, X, uv


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_jacobian_matches_finite_differences(seed):
    K, R0, C0, X, uv = _scene(seed=seed)
    r = np.random.default_rng(seed + 10)
    sw = r.uniform(0.3, 1.0, len(X))
    x = np.r_[r.normal(0, 0.03, 3), r.normal(0, 3, 2), 300 + r.normal(0, 5)]
    args = (X, uv, sw, K, R0, C0, 300.0, 300.0, CFG)
    Ja = P._jac_w(x, *args)
    f = lambda v: P._residuals_w(v, *args)
    Jn = np.stack([approx_fprime(x, lambda v, i=i: f(v)[i], 1e-7) for i in range(len(f(x)))])
    assert Ja.shape == Jn.shape
    assert np.abs(Ja - Jn).max() <= 2e-4 * np.abs(Jn).max()


def test_tiny_rotation_branch():
    K, R0, C0, X, uv = _scene()
    sw = np.ones(len(X)); args = (X, uv, sw, K, R0, C0, 300.0, 300.0, CFG)
    x = np.r_[1e-10, 0, 0, 0, 0, 300.0]
    J = P._jac_w(x, *args); assert np.isfinite(J).all()


def test_least_squares_same_solution():
    from scipy.optimize import least_squares
    K, R0, C0, X, uv = _scene(seed=3)
    sw = np.ones(len(X)); args = (X, uv, sw, K, R0, C0, 300.0, 300.0, CFG)
    x0 = np.r_[0, 0, 0, 0, 0, 300.0]
    a = least_squares(P._residuals_w, x0, args=args, method="lm").x
    b = least_squares(P._residuals_w, x0, args=args, method="lm", jac=P._jac_w).x
    assert np.abs(a[3:5] - b[3:5]).max() < 1e-3 and np.abs(a[:3] - b[:3]).max() < 1e-6


# ---- UAVLOC_PNP_JAC_SOLVE: the analytic Jacobian of the main solve (_residuals) ------------------------------------------------------------
CFGS = {**P.DEFAULTS, "sigma_att_deg": 2.0, "sigma_h_frac": 0.05, "sigma_f_frac": 0.03}


@pytest.mark.parametrize("seed,estimate_f", [(0, False), (1, False), (2, True), (3, True)])
def test_main_jacobian_matches_finite_differences(seed, estimate_f):
    K, R0, C0, X, uv = _scene(seed=seed)
    r = np.random.default_rng(seed + 20)
    x = np.r_[r.normal(0, 0.03, 3), r.normal(0, 3, 2), 300 + r.normal(0, 5)]
    if estimate_f:
        x = np.r_[x, r.normal(0, 0.01)]
    args = (X, uv, K, R0, C0, 300.0, 300.0, CFGS)
    Ja = P._jac(x, *args)
    f = lambda v: P._residuals(v, *args)
    Jn = np.stack([approx_fprime(x, lambda v, i=i: f(v)[i], 1e-7) for i in range(len(f(x)))])
    assert Ja.shape == Jn.shape
    assert np.abs(Ja - Jn).max() <= 2e-4 * np.abs(Jn).max()


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("estimate_f", [False, True])
def test_solve_pnp_same_result_with_jacobian(seed, estimate_f, monkeypatch):
    K, R0, C0, X, uv = _scene(seed=seed + 30)
    cfg = {"estimate_f": estimate_f}
    args = (uv, X, K, R0, (C0[0], C0[1]), 300.0, (0.0, 0.0), cfg)
    monkeypatch.delenv("UAVLOC_PNP_JAC_SOLVE", raising=False)
    a = P.solve_pnp(*args)
    monkeypatch.setenv("UAVLOC_PNP_JAC_SOLVE", "1")
    b = P.solve_pnp(*args)
    assert a.status == b.status
    if a.status == "ok":
        assert np.hypot(a.e - b.e, a.n - b.n) < 1e-2 and abs(a.h - b.h) < 1e-2
