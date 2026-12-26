> **Ported into rudra_v7 (2026-12-05).** The final renderer's sensor stage is `geoloc/synth/realism_final.py`, with the d1 style in
> `geoloc/synth/style_d1/` (shipped as `models/synth_style/d1/`). `code/preprocess` renders its 2000 synthetic frames with it
> (`preprocess.synth.sensor_model: realism_final`, set by `scripts/build_submission.py`); `sensor_model: basic` is the earlier sensor stage.
> The experiment code below (`scripts/renderer_aditi/`, notebooks, `docs/analysis/renderer_aditi/`) stays on branch `renderer_aditi`.

# Final synthetic renderer, W + gate refit on its frames, test on the 122 locked Pokhran frames (2026-12-05)

Code: `scripts/renderer_aditi/` (README there). Notebooks: `notebooks/kaggle/renderer_aditi_final.ipynb`, `renderer_aditi_resume.ipynb`.
Results files: `docs/analysis/renderer_aditi/` (`report.md` / `report.html` is the notebook's own report). Kaggle, 2x T4, PyTorch engines.
Code that ran: `final_submission` @ bb9437f (rudra_v6) + `scripts/renderer_aditi`.

## Labels

| part | label | why |
|---|---|---|
| step 1, renderer comparison | fitted on evaluation frames | measured on the 378 Pokhran dev frames (nothing in steps 2-3 was chosen from them) |
| step 2, W and gate refit | clean | synthetic frames only, rendered over the Pokhran map (allowed); sensor style from d1 frames; the organiser's stated camera |
| step 3, test | fitted on evaluation frames | every arm runs rudra_v6, which contains values fitted on Pokhran frames (focal 0.985 and others) |

The 122 test frames were downloaded only after the arms were frozen (`frozen_arms.json`, sha256 of every W and gate), and nothing was chosen
from their results. The test and dev frames share terrain (nearest dev frame about 200 m away): an in-area check, not a new-region one.

## The renderer

`engine DEM ray cast (geoloc/synth/engine.py, as code/preprocess) -> r7 pseudo-LWIR generator -> realism_final (ds6_cropper realism4)`:

    frame = level + scene + veil + a * shading_field + h * hook + noise          (16-bit counts)
    scene = mix of generator thermal and map view (beta ~ U(0, 0.6)), blurred by an altitude-growing PSF, contrast from d1 x lognormal x
            haze exp(-alt / Hs), Hs ~ logU(1, 5) km

Every random range is realism4's, fixed before any result. The style (shading field, hook, level, contrast, noise) is measured on 400 d1 frames
(`scripts/renderer_aditi/style_d1/`): same camera model as Pokhran (d1 fx 200.3, k1 -0.257; Pokhran fx 202.4, k1 -0.278), 256 x 320.
Its geometry is the engine's (camera over the DEM; a metadata-pose re-render reproduces the engine's views with zncc >= 0.9999).

## How correlation is computed

Real frame and render at the same pose, each stretched to its own 1-99 % range, compared on the pixels with map data.
Pixel correlation = zero-mean normalised cross-correlation (ZNCC), pixel to pixel (1 identical up to brightness / contrast, 0 unrelated, < 0
inverted). Gradient correlation = the same on gradient magnitudes (also coarse: 3 px blur + 4x reduction; and after CLAHE). DINOv2 = mean
patch-token cosine (better polarity). Difficulty gap = Wasserstein-1 distance between the real frames' and the renders' distributions of
similarity to the plain map at the frame's pose, per altitude band, averaged (lower = as hard to match as real frames). 95 % bootstrap intervals.

## Results

### Step 1: renderer vs baseline (378 dev frames)

| real frame vs render | baseline renderer | final renderer |
|---|---|---|
| pixel ZNCC, signed | 0.007 | **0.352** |
| pixel ZNCC, absolute | 0.141 | **0.354** |
| gradient correlation | 0.106 | 0.112 |
| gradient correlation, coarse | 0.108 | 0.182 |
| gradient correlation, CLAHE | 0.082 | 0.091 |
| DINOv2 | 0.493 | **0.532** (+0.039, 95 % +0.033 .. +0.045) |
| difficulty gap, gradient (lower better) | **0.220** | 0.342 |
| similarity to the map (real frames: 0.12) | 0.34 | 0.47 |
| real-vs-render classifier AUC (0.5 best) | 1.0 | 1.0 |
| sharpness / noise / mean gradient (real 0.0053 / 0.0086 / 0.101) | 0.0374 / 0.0223 / 0.327 | 0.0167 / 0.0120 / 0.282 |

The final renderer looks much more like the real frames (pixel correlation 0.007 -> 0.35, the right polarity, 2-4x closer image statistics),
better in every altitude band (DINOv2 0.569 / 0.536 / 0.481 vs 0.520 / 0.505 / 0.444 below 500 m / 500-1200 m / above 1200 m), but its frames are
EASIER to match to the map than real frames (and than the baseline's), and a linear probe still separates them from real frames.

### Step 2: W and gate refit on 2200 synthetic frames (start: W-d1-medha + gate_final_v1, rudra_v6 config): nothing accepted

* **W: not accepted before training** - "the training chain does not reproduce the deployed query cells (min cosine -0.61, need 0.999)".
  `geoloc/adapt/wfit` rebuilds the coarse query cells and checks them against the pipeline's; rudra_v6 changed the coarse query (footprint-centred
  canvas above 1000 m, `coarse.low_alt` attention-mask fill with the packed encoder below 1000 m) and the training chain was not updated.
  **This also blocks the W adaptation in code/preprocess with the rudra_v6 config.**
* **Gate: not accepted** - 243 fit rows (need 300) with 2 wrong answers (need 20). The 243 is a notebook setting (gate frames 1200, of which the
  957 frames in the held-out 10 km squares come first; now 1600). Over all 1200 synthetic frames the pipeline made 24 wrong answers (2 %) and put
  97.6 % within 1 sigma: still too few failures for the gate's minimum.

### Step 3: the 122 locked test frames (rudra_v6, PyTorch engines on a T4)

| arm | points (max 1220) | accuracy | score / 60 | answered | wrong | within 1 sigma | low / mid / high accuracy | median / max s |
|---|---|---|---|---|---|---|---|---|
| A rudra_v6 as shipped (W 932a7744 + gate_final_v1) | **1145** | 0.939 | 56.3 | 120 | 0 | 87.7 % | 0.933 / 0.990 / 0.892 | 5.1 / 19.2 |
| B W-d1-medha + gate_final_v1 | 1138 | 0.933 | 56.0 | 119 | 0 | 87.7 % | 0.933 / 0.965 / 0.900 | 5.1 / 25.1 |

B - A = -7 points (95 % -30 .. +9; one frame -10 at 1057 m, one +3 at 1858 m): the two W are equal on this test. A perfect gate would earn
1148, 3 points above A: on these frames the gate has almost no headroom; the points are lost to position precision (12-13 frames at 6 points
instead of 10), most in the >= 1200 m band.

## Findings and next steps

1. The renderer is a clear improvement in appearance and a reasonable base for the new map's synthetic data; it does not yet produce the failure
   cases a gate needs (difficulty gap up, 2 % wrong).
2. Before a refit can work: (a) `geoloc/adapt/wfit` must reproduce rudra_v6's query chain; (b) the gate fit needs >= 20 wrong rows: injected
   errors (wrong coarse candidates through verify at fit time), pooling with the shipped gate's rows, or harder rendering.
3. On Pokhran the remaining points are high-altitude position precision, not the gate.

## Bugs found and fixed in this work (scripts/renderer_aditi)

* `ol_bench.find_run`: bench writes the experiment name lower-cased in the run id (`bench/core/ids.py`); the lookup now does the same (the cause of
  "no finished bench run" for names with capitals).
* The kits: `rendertest/kitmaker.py` replaces main's `scripts/make_high_altitude_kit.py`, which `final_submission` does not carry.

## Note on the Hugging Face dataset `benzene-ir/pokhran-d1-real-dataset`

Despite its name it holds the 500 Pokhran frames (same file names, latitude 27 deg), with `lat_sc` = the truth. It is not d1 and must not be used
for training; the notebook takes d1 from `MAOW-ir/Ideaforge-original-dataset` (`d1.zip`, Mumbai) and checks the latitude.

## Files in docs/analysis/renderer_aditi

`report.md`, `report.html` (the notebook's report), `test_122_summary.csv`; `step1_compare/` (variants, per band, image statistics, per frame, the
contact sheet real | baseline | final | map); `adapt/` (adaptation record, log, manifest); `test_122/A|B/` (bench row, resolved config, per-frame
table); `kit_summary.json`, `frozen_arms.json`, `arms.json`. Not kept: `gate_frames.csv` (22 MB, the synthetic frames' signals; in the Kaggle
output). The rows are not in `results/runs/`: their `git_commit` is the notebook's local commit (bb9437f + patches), which CI cannot find;
`experiments/planned.txt` lists `rt_test_a` / `rt_test_b` with their run ids.
