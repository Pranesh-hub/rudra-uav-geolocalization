# `geoloc/verify`: candidate verification and precision (step 4)

Checks the coarse candidates with point matches and measures the answer precisely.

## In rudra_v1
- The first **15** fused candidates (`verify.top_k`) in order, until one has ≥ 40 inliers (`early_exit_inliers`) or the time budget
  says the next would not finish before the soft deadline.
- Each candidate in **two views** (`verify.render_match.mode: best`), the better check kept (verified first, then more inliers):
  - canvas view: the photo warped top-down at the tile GSD (1.2 m floor; adaptive above 600 m AGL; upsampling ≤ 0.7x above 2000 m),
    camera above the candidate, matched against the map tile + margin;
  - render view: the map rendered into the photo's own camera from the candidate, matched against the untouched photo.
- Matching: CLAHE, adaptive polarity, **XoFTR** (OrthoThermal fine-tune, coarse threshold 0.1, TensorRT), MAGSAC++ similarity (3 px),
  plausibility limits, ≥ 15 inliers to verify; the answer among verified candidates by inliers with the margin rule.
- Precision chain on the chosen candidate: PnP (weak attitude / height priors) → refine (confidence-weighted, Huber 1.5 px, move ≤ 0.5 sigma)
  → recentre (`keep_better`, shift ≤ 0.2 footprint radius) → consensus (2 jittered re-checks, coordinate-wise median, skipped after 18 s).

## Files

| file | what it does | main entry points |
|---|---|---|
| `verify.py` | the per-candidate check (normalise, map tile, match, fit, plausibility, centre), candidate selection, verify signals | `verify_candidates`, `check_candidate`, `verify_gsd` |
| `render_match.py` | the render view: virtual camera at the candidate, rays onto flat ground, map rendering, match, PnP from real photo pixels | `check_candidate_render_match` |
| `matchers.py` | matcher interface and implementations; `XoftrMatcher` is the only matcher | `make_matcher` |
| `xoftr_net.py` | the XoFTR network, vendored (Apache-2.0, commit e9635d8), inference + the fine-tuning switch (upstream's, unused here) | `XoFTR` |
| `pnp.py` | camera centre from the inliers with weak priors; fixed fall-back rules; the refine step | `apply_pnp`, `refine_pnp` |
| `precision.py` | recentre and consensus after the first solve | `run_chain` |
| `budget.py` | the soft time budget (running p90 of this frame's candidates) and the per-frame stage trace | `Budget`, `HardTimeout` |

The verification signals (`v_*`: inliers, matches, fit residuals, chain positions) are inputs of the V7 gate; the timing signals are logged but not used by it.
