"""Faster one-row prediction of fitted scikit-learn HistGradientBoosting models, with bitwise the same output.

scikit-learn evaluates the trees of one prediction in a Python loop (one call per tree: 300 trees x 5 classes x 3 folds for the base gate, 300 x 5 folds for
the V7 gate), which costs about 0.1 s per frame on the Jetson. Here the nodes of all trees are stacked once into flat arrays and every tree is walked at
the same time with a few numpy operations. The walk is the one of sklearn's predictor (go left when x <= threshold, a NaN goes where the training put the
missing values) and the leaf values are added in the same order (baseline, then iteration 0, 1, ...; numpy's cumsum adds left to right), so the raw
predictions are equal bit for bit; everything after them (sigmoid / softmax, the isotonic calibration, Venn-Abers) is sklearn's own code, unchanged.

install(est) replaces `_raw_predict` of one fitted model on the instance. Switch: UAVLOC_FASTGATE=1 (default off; set by the serve profile); unit tests check the equality.
Models with categorical features are left alone (not used by the gates)."""
from __future__ import annotations

import numpy as np


class _Flat:
    def __init__(self, est):
        preds = est._predictors                                  # [iteration][tree of the iteration]
        K = len(preds[0])
        self.K = K
        self.baseline = np.asarray(est._baseline_prediction, np.float64).reshape(K, -1)[:, 0]
        feat, thr, mgl, left, right, val, leaf, roots, depth = [], [], [], [], [], [], [], [], 0
        off = 0
        self.n_iter = len(preds)
        for it in preds:
            for tp in it:
                nd = tp.nodes
                roots.append(off)
                feat.append(nd["feature_idx"].astype(np.int64))
                thr.append(nd["num_threshold"].astype(np.float64))
                mgl.append(nd["missing_go_to_left"].astype(bool))
                left.append(nd["left"].astype(np.int64) + off)
                right.append(nd["right"].astype(np.int64) + off)
                val.append(nd["value"].astype(np.float64))
                leaf.append(nd["is_leaf"].astype(bool))
                depth = max(depth, int(nd["depth"].max()))
                off += len(nd)
        self.feat, self.thr, self.mgl = np.concatenate(feat), np.concatenate(thr), np.concatenate(mgl)
        self.left, self.right, self.val, self.leaf = np.concatenate(left), np.concatenate(right), np.concatenate(val), np.concatenate(leaf)
        self.roots = np.asarray(roots, np.int64)                 # iteration-major: tree (i, k) at i * K + k
        self.depth = depth

    def raw(self, X: np.ndarray) -> np.ndarray:
        """(n, K) raw predictions of the rows of X (n, n_features), as est._raw_predict returns them (Fortran order)."""
        X = np.asarray(X, np.float64)
        n = X.shape[0]
        out = np.empty((self.K, n), np.float64)
        for r in range(n):
            x = X[r]
            idx = self.roots.copy()
            for _ in range(self.depth + 1):
                f = self.feat[idx]
                xv = x[f]
                go_left = np.where(np.isnan(xv), self.mgl[idx], xv <= self.thr[idx])
                nxt = np.where(go_left, self.left[idx], self.right[idx])
                idx = np.where(self.leaf[idx], idx, nxt)
            v = self.val[idx].reshape(self.n_iter, self.K)
            for k in range(self.K):
                out[k, r] = np.cumsum(np.concatenate(([self.baseline[k]], v[:, k])))[-1]
        return np.asfortranarray(out.T)


def install(est) -> bool:
    """Switch one fitted HistGradientBoosting model to the flat evaluator; False (left unchanged) when it cannot be."""
    if getattr(est, "_flat_installed", False):
        return True
    if getattr(est, "is_categorical_", None) is not None and np.any(est.is_categorical_):
        return False
    if not hasattr(est, "_predictors"):
        return False
    flat = _Flat(est)
    est._flat = flat
    est._raw_predict = lambda X, n_threads=None: flat.raw(X)
    est._flat_installed = True
    return True


def install_all(obj) -> int:
    """install() on every HistGradientBoosting model reachable in a fitted gate (VAGate: folds, reg; ConfidenceModel: the calibrated estimators)."""
    n = 0
    seen = set()

    def walk(o, depth=0):
        nonlocal n
        if id(o) in seen or depth > 6:
            return
        seen.add(id(o))
        if hasattr(o, "_predictors") and hasattr(o, "_baseline_prediction"):
            n += bool(install(o))
            return
        if isinstance(o, dict):
            for v in o.values():
                walk(v, depth + 1)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v, depth + 1)
        elif hasattr(o, "__dict__"):
            for v in vars(o).values():
                walk(v, depth + 1)

    walk(obj)
    return n
