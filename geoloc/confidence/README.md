# `geoloc/confidence`: how likely is the answer right? (step 5)

Turns the signals of one frame (coarse, verify, precision chain, candidate list) into calibrated probabilities that the answer lands in
each scoring band. A wrong answer (> 8 sigma) costs −20, so this step matters as much as the matcher.

## In rudra_v1: the V7 Venn-Abers gate (`va_gate.py`)

```
q = P(error > 8 sigma)        5 HistGradientBoosting classifiers (5 stratified folds), each calibrated by inductive Venn-Abers
                              on its held-out fold, merged by the mean log-odds
m = E[points | <= 8 sigma]    one HistGradientBoosting regressor on the 10 / 6 / 3 / 0 points of the frames that are not badly wrong
E = (1 - q) m - 20 q          expected points of answering; answer iff E > 0 (and a position exists, >= 1 candidate checked)
```
Why: the rare, expensive class gets its own model, and Venn-Abers calibration does not overfit a small class the way isotonic does.

Features (49, all self-normalised, none is a wall-clock time): main's `coarse_v0` + `verify_v0` groups, the agreement of the precision
chain's positions in sigma units (consensus passes, recentre, refine, PnP vs anchor), statistics of the coarse candidate list (Weibull
meta-recognition, separation, ratio spread, NQC, score-weighted spatial spread) and the a-contrario significance (log NFA) of the inliers.
`build_X` makes the same table from a live frame (serve) and from a bench run's `per_image` table (offline replay), so both agree.

File: `data/models_clean_w1x/gate_v7.joblib` (sha256 b438b60c), fitted with `scripts/gate_va/fit_gate_va.py --variants v7 --no-timing` on
2000 synthetic Pokhran-map frames (`syn_hw1x`); `load` refuses a scikit-learn other than 1.7.

## Files

| file | what it does | in rudra_v1 |
|---|---|---|
| `va_gate.py` | the V7 / V5 Venn-Abers gate: features (`signals`, `agreement`, `score_stats`, `acontrario`), `build_X`, `VAGate`, `decide`, `load` | the answer rule |
| `features.py` | signals → the base gate's feature table; error bands and their points | used by the base gate and `decide/` |
| `model.py` | `ConfidenceModel`: the base gate (gradient boosting or logistic, isotonic calibration) | the base gate `gate.joblib` is still loaded and logged; its answer is used only if V7 fails on a frame |
