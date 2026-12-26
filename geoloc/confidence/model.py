"""Step 5 model: calibrated P(error band) per image.

    m = ConfidenceModel(ccfg, scoring).fit(X, y)       # y = error band index (features.py)
    P = m.predict_proba(X)                             # (N, n_bands), rows sum to 1
    m.save(path); m = ConfidenceModel.load(path)

    P_oof = cross_val_proba(X, y, groups, ccfg, scoring)   # honest out-of-group probabilities

Estimators (config `confidence.model`): `gbm` = scikit-learn HistGradientBoostingClassifier
(handles NaN natively); `logreg` = median imputation (+ missing indicators), standardisation,
multinomial logistic regression. Both are wrapped in CalibratedClassifierCV (isotonic or
sigmoid, `calibration`) so that a predicted 0.7 is right ~70 % of the time. Bands with too few
training images to calibrate are handled by lowering the calibration folds or, below 2 per
band, skipping calibration (`calibrated` says which happened). Bands never seen in training
get probability 0.

`tabpfn` (TabPFN-2.5, a pre-trained tabular transformer used in-context: fit() only stores the training rows) is an
EVALUATION-ONLY option: the weights' licence (tabpfn-2.5-license-v1.1) forbids commercial or production use. It is not
a dependency of this repo (install it yourself), warns when built, and refuses to be saved, so no weights end up in
a deployed model_path.
"""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geoloc.confidence.features import band_points

MODELS = ("gbm", "logreg", "tabpfn")
EVAL_ONLY = {"tabpfn": "the TabPFN-2.5 weights licence (tabpfn-2.5-license-v1.1) forbids commercial or production use"}
FORMAT_VERSION = 1


def make_estimator(ccfg: dict, seed: int = 0):
    kind = ccfg["model"]
    if kind == "gbm":
        p = ccfg["gbm"]
        return HistGradientBoostingClassifier(
            max_depth=p["max_depth"], learning_rate=p["learning_rate"], max_iter=p["max_iter"],
            min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
            random_state=seed)
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(), LogisticRegression(C=ccfg["logreg"]["C"],
                                                                  max_iter=5000))
    if kind == "tabpfn":
        return _tabpfn(ccfg.get("tabpfn") or {}, seed)
    raise ValueError(f"unknown confidence model {kind!r}, expected one of {MODELS}")


def _tabpfn(p: dict, seed: int):
    """A fresh TabPFNClassifier (NaN handled natively, no imputation or scaling). p = confidence.tabpfn:
    device auto | cuda | cpu, n_estimators (null = the package default)."""
    warnings.warn(f"confidence.model: tabpfn is evaluation only: {EVAL_ONLY['tabpfn']}", stacklevel=3)
    try:
        from tabpfn import TabPFNClassifier
    except ImportError as e:
        raise ImportError("confidence.model: tabpfn needs the tabpfn package, which is not a dependency of this repo "
                          "(uv pip install tabpfn)") from e
    import torch
    device = p.get("device", "auto")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    kw = {"n_estimators": int(p["n_estimators"])} if p.get("n_estimators") else {}
    return TabPFNClassifier(device=device, random_state=seed, **kw)


class ConfidenceModel:
    def __init__(self, ccfg: dict, scoring: dict, seed: int = 0):
        self.ccfg, self.scoring, self.seed = ccfg, scoring, seed
        self.n_bands = len(band_points(scoring))
        self.features: list[str] = []
        self.classes = np.zeros(0, int)
        self.estimator = None
        self.calibrated = "none"
        self.constant: np.ndarray | None = None   # one-band training set -> fixed answer
        self.train_names: list[str] | None = None  # images it was fit on (in-sample check)

    def fit(self, X: pd.DataFrame, y) -> "ConfidenceModel":
        y = np.asarray(y, int)
        # all-NaN columns carry no information (and break the GBM's binning): leave them out
        self.features = [c for c in X.columns if X[c].notna().any()]
        X = X[self.features]
        self.classes, counts = np.unique(y, return_counts=True)
        if len(self.classes) == 1:
            self.constant = np.eye(self.n_bands)[self.classes[0]]
            return self
        est = make_estimator(self.ccfg, self.seed)
        method, folds = self.ccfg["calibration"], int(self.ccfg["calibration_cv"])
        folds = min(folds, int(counts.min()))
        if method != "none" and folds >= 2:
            est = CalibratedClassifierCV(est, method=method, cv=folds)
            self.calibrated = f"{method}, {folds}-fold"
        self.estimator = est.fit(X.to_numpy(float), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """(N, n_bands) probabilities, columns = error bands of `scoring`."""
        X = X[self.features]
        if self.constant is not None:
            return np.tile(self.constant, (len(X), 1))
        P = np.zeros((len(X), self.n_bands))
        P[:, self.estimator.classes_] = self.estimator.predict_proba(X.to_numpy(float))
        return P / P.sum(axis=1, keepdims=True)

    def save(self, path) -> None:
        if self.ccfg["model"] in EVAL_ONLY:
            raise ValueError(f"confidence.model {self.ccfg['model']!r} is evaluation only and is never saved: "
                             f"{EVAL_ONLY[self.ccfg['model']]}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(pickle.dumps({"version": FORMAT_VERSION, "model": self}))

    @staticmethod
    def load(path) -> "ConfidenceModel":
        d = pickle.loads(Path(path).read_bytes())
        if d.get("version") != FORMAT_VERSION:
            raise ValueError(f"{path}: confidence model format {d.get('version')}, "
                             f"expected {FORMAT_VERSION}")
        return d["model"]

