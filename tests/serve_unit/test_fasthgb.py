"""fasthgb: bitwise the same predictions as scikit-learn's HistGradientBoosting, on classifiers (binary, multiclass, calibrated) and regressors, with NaNs."""
import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R

from geoloc.confidence import fasthgb


def _data(n=400, f=9, k=2, nan=0.15, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, f)); y = (X[:, 0] + X[:, 1] ** 2 + r.normal(0, .5, n))
    y = np.digitize(y, np.quantile(y, np.linspace(0, 1, k + 1)[1:-1]))
    X[r.random(X.shape) < nan] = np.nan
    return X, y


def _same(a, b, X, fn):
    for i in range(len(X)):
        assert np.array_equal(getattr(a, fn)(X[i:i + 1]), getattr(b, fn)(X[i:i + 1]))
    assert np.array_equal(getattr(a, fn)(X), getattr(b, fn)(X))        # many rows at once too


@pytest.mark.parametrize("k", [2, 3, 5])
def test_classifier(k):
    import copy
    X, y = _data(k=k); m = C(max_iter=60, max_depth=4, random_state=0).fit(X, y); f = copy.deepcopy(m)
    assert fasthgb.install(f)
    _same(m, f, X, "predict_proba")
    Z = np.random.default_rng(1).normal(0, 4, (50, X.shape[1])); Z[::3, ::2] = np.nan
    _same(m, f, Z, "predict_proba")


def test_regressor():
    import copy
    X, y = _data(); m = R(max_iter=80, random_state=0).fit(X, y.astype(float)); f = copy.deepcopy(m)
    assert fasthgb.install(f); _same(m, f, X, "predict")


def test_calibrated_walk():
    import copy
    X, y = _data(k=5, n=600); m = CalibratedClassifierCV(C(max_iter=40, max_depth=3, random_state=0), method="isotonic", cv=3).fit(X, y); f = copy.deepcopy(m)
    assert fasthgb.install_all(f) == 3
    _same(m, f, X, "predict_proba")


def test_install_twice_and_unfitted():
    X, y = _data(); f = C(max_iter=5).fit(X, y)
    assert fasthgb.install(f) and fasthgb.install(f)
    assert fasthgb.install_all(None) == 0 and fasthgb.install_all(object()) == 0
    assert not fasthgb.install(C())                                    # not fitted: left alone


def test_categorical_left_alone():
    r = np.random.default_rng(0); X = np.c_[r.integers(0, 4, 200), r.normal(size=200)]; y = (X[:, 0] > 1).astype(int)
    m = C(max_iter=5, categorical_features=[0]).fit(X, y)
    assert not fasthgb.install(m) and not getattr(m, "_flat_installed", False)
