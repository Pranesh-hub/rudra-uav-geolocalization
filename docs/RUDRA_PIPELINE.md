# rudra_v1: the full pipeline

> **Status (2026-12-02):** the final configuration is now `rudra_v4` (`experiments/rudra_v4_pokhran500.yaml`, run a7c95e: 4650 points,
> 489 answered, 0 wrong, n=500). This document describes `rudra_v1`; where `rudra_v4` differs: the re-rank is `z_dino + 1.0 z_cfog + 1.0 z_mind`
> with zero-mean NCC for CFOG and MIND (rudra_v1: 0.3 / 2.0), the precision chain and the gate are as here, and the GLO-30 DEM heights are used in
> the PnP solves only (`geometry.height: dem_agl`, `geometry.dem_scope: pnp`). The sections below have not been rewritten for it.

The earlier final configuration of the ideaForge thermal geo-localisation task: `experiments/rudra_v1.yaml` = `configs/serve/r3.yaml` plus its
`changes`. This document follows one frame from the released map to the answer, names the code of every step and gives the values
rudra_v1 runs with. Everything here is on the `final_submission` branch.

## 1. The task and the score

Input per frame: one raw 16-bit thermal frame (320 x 256 on the Pokhran set) and a metadata row: search centre `lat_sc, lon_sc` (the
truth is within 5 km of it), altitude `alt` (above the take-off point, used as AGL), attitude `yaw, pitch, roll`, intrinsics
`cam_fx, cam_fy, cam_cx, cam_cy` and distortion `cam_k1, k2, k3, p1, p2`. Output: lat / lon, or `no_match`. One answer per frame within
30 s on a Jetson Orin NX 16 GB. The map is released 24–48 h early and preprocessed offline.

Score per frame (official sigma rule, `bench/metrics/score.py`): sigma = sqrt(8² + (3·GSD)²) m with GSD = max(alt, 100 m) / f.
Error ≤ 1 sigma **+10**, ≤ 2 sigma **+6**, ≤ 4 sigma **+3**, ≤ 8 sigma **0**, beyond **−20**, no match **0**. accuracy = points / (10 N).
A wrong answer costs two perfect ones, so the pipeline is built as "find the place, measure it precisely, then answer only when the
expected points are positive".

## 2. Offline: the map (`geoloc/preprocess`, `geoloc/offline`)

The container's `code/preprocess` (`configs/serve/preprocess`, no arguments: `/data/map` → `/data/preprocess`; all of it in
`geoloc/preprocess/run.py`). On the laptop the same steps are `scripts/preprocess_map.py` and `scripts/encode_map.py`.

1. **Scenes** (`preprocess/scenes.py`): every GeoTIFF under the map folder is a scene (the organisers' map is Cartosat-3 panchromatic,
   uint16, 11 bit). Each scene gets ONE linear stretch to 8 bit from the 2 / 98 percentiles of its own valid pixels.
2. **Mosaic** (`preprocess/mosaic.py`, same recipe as `offline/map_prep.py`): all scenes onto one UTM grid (zone of the union's centre),
   0.30 m square pixels, Lanczos warp window by window, the first scene wins where scenes overlap, a deflate COG with average overviews
   (factors 2–64). `derive_serve_map` keeps the small gray map the verify step reads (the 1.2 m level).
3. **Feature grids** (`offline/features.py`, O3 / O4): the map is read at cell / 14 m per pixel, cut into 37 x 37-patch tiles with
   stride 18, encoded by DINOv2 ViT-S/14 with registers (`dinov2_vits14_reg`, final-layer patch tokens), projected 384 → 128 by a PCA
   fitted on this map, blended with a Hann window and L2-normalised: one fp16 memmap per cell size, **8, 16, 32 and 64 m**.
4. **Map statistics** (`coarse/stats.py`): mean, sigma and covariance per level, used by the query transform (CORAL).
5. **Manifest** (`preprocess/provenance.py`): fingerprints of the models, the loaded code and the config values the preprocess read;
   `scripts/final_preprocess_check.py` recomputes them, so "stale" means exactly "an input changed".

## 3. Models (`data/models_clean_w1x`, `configs/datasets/ideaforge_high_clean_w1x.yaml`)

| model | role | trained on |
|---|---|---|
| DINOv2 ViT-S/14-reg (torch hub) + `dinov2_blocks.onnx` | coarse features, map and query | pretrained, frozen |
| Tungsten `query_transform/all.npz` (W_clean, sha256 932a7744) | maps thermal query tokens toward the map's RGB-DINOv2 tokens (`nce_place_384`) | contrastive, on the d1 frames (no Pokhran frame) |
| XoFTR, OrthoThermal fine-tune (`xoftr.ckpt`, sha256 2c7492d7) + backbone / coarse / fine ONNX | point matches photo ↔ map | thermal ↔ ortho pairs |
| V7 Venn-Abers gate `gate_v7.joblib` (timing-free, sha256 b438b60c) | the answer decision | 2000 synthetic Pokhran-map frames (`syn_hw1x`) |

TensorRT engines (`serve/engine.py`, `accel/trt_dinov2.py`, `accel/trt_xoftr.py`): a prebuilt engine for this TensorRT version and GPU is used
when present, else one is built at start-up with a timing cache; the encoder engine is compared with PyTorch on a fixed canvas, and any engine is replaced by PyTorch fp16 when its build fails (the encoder also when the cosine is < 0.98). One shared
activation buffer serves all four engines (`accel/trt_shared.py`, ~1.1 GB instead of 3.2 GB on the Jetson). Canvases larger than the
encoder's optimisation profile run on PyTorch for that call (6 of 500 frames in run 3a2206).

## 4. Online: one frame (`geoloc/serve`)

`server.py` speaks the kit's protocol (READY, then one RESULT line per metadata row on stdin). Its rules: stdout discipline, exactly one
line per row (any failure → `no_match`, never a crash), soft and hard watchdogs at 29 s, a STAGES log line per frame on stderr, all
random generators reseeded per frame (`determinism.py`), no state carried between frames except the loaded models and the memory-mapped
map. `locator.py` runs the steps below.

### 4.1 Row and frame (`serve/row.py`, `io/frame_prep.py`)
- Camera from the row: the frame is undistorted to an ideal pinhole K_new with f = (fx + fy) / 2 × `serve.camera_f_scale` **0.985**
  (a label-free refit of the stated focal on Pokhran frames; NOT clean). Heading of the image top = yaw + 180° − grid convergence
  (`serve.conventions`, `geometry/attitude.py`: the camera is mounted rotated −90° about its axis).
- Two 8-bit frames from the raw 16-bit one, using this frame's own statistics only: a 1–99 % stretch for the coarse step, min-max + CLAHE
  (clip 2, 8 x 8 tiles) for the fine step.
- The true position is NaN in the row on purpose, so no code path can read it.

### 4.2 Coarse search (`coarse/levels.py`, `query.py`, `qtransform.py`, `window.py`, `search.py`)
- **Level**: the cell size is chosen per frame among 8 / 16 / 32 / 64 m so the query canvas is about 48 cells across (`level_mode:
  adaptive`, `target_cells: 48`).
- **Query canvas**: the frame is normalised top-down and north-up at cell / 14 m per pixel with the metadata attitude (step 1,
  `normalize.py`), at heading offsets −4, −2, 0, +2, +4°, on one n x n canvas centred on the image-centre ground point; the area outside the
  photo is filled (`pushpull`) and masked. Both polarities (white-hot and inverted) are encoded.
- **Features**: DINOv2 tokens → Tungsten (`nce_place_384`, on the raw 384-d tokens) → the map's PCA → self-centring → CORAL to the map
  level's statistics (`coral_frame`, shrink 0.1) → unit length per cell.
- **Window**: the map grid within the search centre ± (5 km + footprint + 100 m); placements only inside the 5 km disc.
- **Correlation**: masked mean cosine of the query cells against every placement (FFT backend), max over rotations and polarities →
  heat map → NMS (radius 0.5 canvas) → the top peaks. At AGL ≥ 1200 m the NMS radius is 0.1 and the re-rank pool is 200
  (`coarse.high_alt_nms`, chosen on the synthetic Pokhran-map frames ≥ 600 m by `scripts/analysis/nms_choice.py`).
- **Three-way re-rank** (`coarse/cfog_rerank.py`, `cfog.py`, `mind.py`): the pool (50 peaks; 200 at ≥ 1200 m) is re-scored on the gray map
  at 2x finer pixels with two contrast-invariant descriptors, CFOG (oriented gradients folded to 0–180°) and MIND (self-similarity), each over
  ±1 cell shift and ±1 rotation step. Scores become z-scores over the frame's pool and are fused:

  `fused = z_dino + 0.3 · z_cfog + 2.0 · z_mind`

  The alphas (0.3, 2.0) were chosen by `scripts/analysis/rerank3_sweep.py` on 2000 synthetic Pokhran-map frames. The top **40** fused peaks
  (`coarse.nms.top_k`) go on, with the coarse signals (best score, ratio to the second, z, spread, rotation sharpness, ...) for the gate.
  Each map window is read once and shared by both descriptors; all pool windows go through each descriptor and the placement search in
  batched FFTs (`score_pool`, `pool_best_scores`). Two keys exist for experiments, off in rudra_v1: `coarse.rerank.input_scale: unit` (the
  query gray in 0–1 like the map; rudra_v1 gives the descriptors the query in 0–255, so CFOG's eps is 255² times weaker on it) and
  `coarse.rerank.score: zncc` (zero-mean normalised cross-correlation over the overlap instead of the mean cosine, whose baseline near 0.9
  depends on the terrain); `experiments/rudra_v1_rr_zncc.yaml` uses both. A third, `coarse.rerank.render_match: {enabled: true}`
  (`score_pool_render_match`), scores both descriptors in the photo's own view: the map is drawn as the camera would see it from each
  candidate (heading phi1 + the candidate's rotation, the frame's tilt, like the verification's render match) and compared with the photo, turned in-plane for
  the neighbouring rotation steps, instead of the top-down canvas against a top-down window (after PR #56, which did this for MIND).

### 4.3 Verification (`verify/verify.py`, `matchers.py`, `render_match.py`, `xoftr_net.py`)
The first **15** candidates (`verify.top_k`), in fused order, are checked until one is strongly verified (≥ 40 inliers ends the loop) or
the time budget says the next one would not finish before the soft deadline (`verify/budget.py`, running p90 of this frame's candidates).
Each candidate is checked in **two views** (`verify.render_match.mode: best`) and the better check is kept (verified first, then more inliers):
- **Canvas view**: the photo normalised top-down at the tile GSD (1.2 m floor; adaptive above 600 m AGL; upsampling capped at 0.7x above
  2000 m) with the camera above the candidate, matched against the map tile + margin.
- **Render view**: the map rendered into the photo's own camera from the candidate (rays cast onto flat ground), matched against the
  untouched photo, so a high or tilted frame is never resampled.

In both: CLAHE contrast, adaptive polarity (inverted photo tried when needed), XoFTR matches (coarse threshold 0.1, TensorRT engines),
MAGSAC++ similarity (3 px), plausibility limits (scale ±15 %, rotation ≤ 8°, anisotropy / shear ≤ 0.1), ≥ 15 inliers to verify. Among the
verified candidates the answer is chosen by inliers with a margin rule (`verify.rerank: margin`).

### 4.4 Precision chain (`verify/pnp.py`, `verify/precision.py`)
On the chosen candidate only (the gate inputs stay those of the first verification):
1. **PnP** (`fine.position: pnp`): the camera centre from the inliers (photo pixel ↔ map point), with weak priors toward the metadata
   attitude (3°) and height (5 %); falls back to the similarity's nadir point when it fails fixed checks.
2. **Refine** (`fine.pnp.refine`): re-solve weighted by XoFTR confidence, Huber 1.5 px, 2 re-selection rounds; kept only if the move is
   ≤ 0.5 sigma and the weighted error does not rise.
3. **Recentre** (`verify.recentre`, `keep_better`): one more check centred on the current position (shift ≤ 0.2 x footprint radius);
   it replaces the position only with at least as many inliers and no larger error.
4. **Consensus** (`verify.consensus`): 2 more checks with the tile offset by 10 % and scaled 0.95 / 1.05 (skipped once the frame has used
   18 s); the answer is the coordinate-wise median of the verified positions. Their agreement in sigma units feeds the gate.

### 4.5 The answer gate (`confidence/va_gate.py`, `serve/va.py`)
V7 Venn-Abers gate, the only answer rule (`decide.va_gate`; `decide.gate2` is retired and refused unless `{enabled: false}`):

    q = P(error > 8 sigma)          5 gradient-boosted classifiers, each calibrated by inductive Venn-Abers on its held-out fold
    m = E[points | ≤ 8 sigma]       a gradient-boosted regressor on the 10 / 6 / 3 / 0 points
    E = (1 − q) · m − 20 · q        answer iff E > 0, a position exists and at least one candidate was checked

49 features, all self-normalised and none a wall-clock time: the coarse signals, the verify signals, the precision chain's agreement in
sigma units, statistics of the coarse candidate list (Weibull meta-recognition, separation, NQC, spatial spread) and the a-contrario
significance of the inliers. Fitted (`scripts/gate_va/fit_gate_va.py --variants v7 --no-timing`) on 2000 synthetic Pokhran-map frames
served by the pipeline: `scripts/synth_engine.py` renders frames over the Pokhran map and DEM through the real camera with a pseudo-LWIR
generator and a sensor stage (`geoloc/synth`), `scripts/synth_frames_from_map.py` exports them as a kit and runs the bench on it.
No real frame is in the fit.

## 5. Results (500 real Pokhran frames, RTX 4060 laptop, `results/runs/`)

| run | config | points | answered | wrong | within 1 sigma | median / p90 s |
|---|---|---|---|---|---|---|
| **3a2206** | **rudra_v1** | **4495** | **486** | **0** | 79.4 % | 7.91 / 16.08 |
| ce42e1 | three-way re-rank + the earlier two-gate rule | 4516 | 487 | 0 | 80.0 % | 6.84 / 13.68 |
| 37a0eb | MIND-only re-rank (alpha 1.5) + the earlier two-gate rule | 4474 | 482 | 0 | 79.4 % | 5.54 / 9.35 |

rudra_v1 by band (accuracy): < 500 m (n 178) 0.884, 500–1200 m (n 172) 0.938, ≥ 1200 m (n 150) 0.872. Re-rank top-1 95.6 % (coarse
top-1 before it 85.0 %). Replaying the V7 gate on the logged signals of ce42e1 predicted 4529; the served run gave 34 points less
(486 vs 489 answered).

What is fitted on what (the label of these numbers): Tungsten, XoFTR, the V7 gate, the re-rank alphas and the NMS setting use no real
Pokhran frame; `serve.camera_f_scale` 0.985 is a label-free refit on Pokhran frames.

## 6. Run it

```bash
uv sync --inexact && bash scripts/setup_venv.sh --fix-execstack
uv run bench run experiments/rudra_v1.yaml --check          # resolve the config, check every key and file, run nothing
uv run bench run experiments/rudra_v1.yaml --frames all     # serve all 500 frames: one row in results/runs/, outputs in outputs/runs/<run_id>/
uv run bench table                                          # every committed row, best first
uv run bench ui                                             # the results app
```
What `bench run` does: it resolves the config (`configs/serve/r3.yaml` + the experiment's `changes` + the dataset file), starts the serve
path once with `geoloc.serve.server.startup` (engines, gates, warm-up), feeds the frames to `serve_loop` as kit rows without the truth
columns, in `metadata.csv` order, with the 29 s deadlines, then scores every answer with the official rule (`bench/metrics/score.py`) and
writes one 52-column row to `results/runs/<run_id>.csv` and the per-frame table to `outputs/runs/<run_id>/per_image.parquet`.

- **Experiment file** (`experiments/<name>.yaml`): exactly `name`, `owner`, `dataset`, `frames` and `changes` (dotted keys on top of
  `r3.yaml`; a key must exist there and keep its type, `geoloc/eval/overrides.py`). A change of the pipeline is a new experiment file,
  never an edit of `r3.yaml`.
- **Dataset file** (`configs/datasets/`): `ideaforge_high_clean_w1x.yaml` = the 500 real Pokhran frames (kit folder, prepared map,
  models, altitude bands < 500 / 500–1200 / ≥ 1200 m); `syn_hw1x.yaml` = the 2000 synthetic Pokhran-map frames.
- **CI** (`python -m bench.sharing.ci_check`, run on every pull request): every row is valid and every experiment file has a non-smoke row.
- Code: `bench/core/` (define, check, run, list runs), `bench/metrics/` (scoring, per-frame table, the row), `bench/analysis/` and
  `bench/ui/` (the results app), `bench/sharing/` (Hugging Face bundles, CI check).

The container: `configs/serve/image/Dockerfile`, entry points `configs/serve/run` (serve) and `configs/serve/preprocess`.

## Appendix: the result row (52 columns, `bench/metrics/row.py`)

A **truth candidate** is the highest-ranked candidate whose coarse centre is within `truth_candidate_sigma` (8) sigma of the truth. Percentages
are % of all frames of the run, except the `verify_*` columns, which use the frames where verify tried the truth candidate. Scores are fractions
(points / (10 x frames)). An empty cell means not defined for the run (for example a band with no frame).

| column | definition |
|---|---|
| `run_id` | <YYYYMMDD-HHMM>-<owner>-<experiment>-<6 hex> (bench/core/ids.py) |
| `experiment` | the experiment's name |
| `owner` | who ran it: git config user.name |
| `date` | start of the run, local time (YYYY-MM-DDTHH:MM) |
| `git_commit` | short hash of HEAD |
| `uncommitted_changes` | yes when tracked files differed from HEAD |
| `config_hash` | hash of the resolved serve config (configs/serve/r3.yaml + changes; config.yaml of the run) |
| `dataset` | the dataset file's name (configs/datasets/<dataset>.yaml) |
| `frames_set` | dev | holdout | all |
| `frames` | number of frames run |
| `gpu` | GPU name |
| `smoke` | yes for a --smoke run (the first 20 frames of the set) |
| `accuracy_score` | total points / (10 x frames), the official score (floored at 0) |
| `final_score_60` | 60 x accuracy_score |
| `total_points` | sum of the points of all frames |
| `score_if_all_answered` | accuracy if every frame with a position (declined ones too) had been answered |
| `score_perfect_rejection` | accuracy if exactly the frames that earn points (within 4 sigma) had been answered |
| `answered_pct` | % of frames answered (match) |
| `declined` | number of frames answered no_match |
| `points_per_answer` | total points / answered frames |
| `wrong_answers` | answered frames beyond 8 sigma (-20 each) |
| `within_1sigma_pct` | % of frames answered within 1 sigma (+10) |
| `sigma_1_to_2_pct` | % of frames answered within (1, 2] sigma (+6) |
| `sigma_2_to_4_pct` | % of frames answered within (2, 4] sigma (+3) |
| `sigma_4_to_8_pct` | % of frames answered within (4, 8] sigma (0) |
| `score_low` | accuracy on the frames below the first altitude edge (alt < 300 m) |
| `answered_low_pct` | % of those frames answered |
| `score_mid` | accuracy on the frames between the altitude edges (300 m <= alt < 1000 m) |
| `answered_mid_pct` | % of those frames answered |
| `score_high` | accuracy on the frames at or above the last altitude edge (alt >= 1000 m) |
| `answered_high_pct` | % of those frames answered |
| `coarse_truth_rank_median` | median rank of the truth candidate in the DINOv2 list (frames whose list has one) |
| `coarse_top1_pct` | % of frames whose DINOv2 top-1 is the truth candidate |
| `coarse_top10_pct` | % of frames with the truth candidate in the DINOv2 top 10 |
| `coarse_top50_pct` | % of frames with the truth candidate in the DINOv2 top 50 |
| `cfog_top1_pct` | % of frames whose top-1 after the CFOG rerank is the truth candidate |
| `cfog_top10_pct` | % of frames with the truth candidate in the top 10 after the CFOG rerank (the list verify gets) |
| `verify_truth_inliers_median` | median inliers of the truth candidate (frames where verify tried the truth candidate) |
| `verify_best_wrong_inliers_median` | median, over the frames where verify tried the truth candidate and a candidate beyond 8 sigma, of that wrong candidate's most inliers (empty when no frame has one) |
| `verify_max_inliers_median` | median of the most inliers among the tried candidates (frames where verify tried the truth candidate) |
| `verify_max_is_truth_pct` | % of the frames where verify tried the truth candidate whose most-inlier candidate is the truth (within 8 sigma) |
| `verify_max_rank_median` | median rank (in the list verify gets) of the most-inlier candidate (frames where verify tried the truth candidate) |
| `verify_candidates_tried_mean` | mean number of candidates verify tried, over the frames where it tried the truth candidate (not all frames) |
| `early_exit_pct` | % of frames where verify stopped early (a candidate reached verify.early_exit_inliers) |
| `gate_auc` | AUC of the gate confidence for 'earns points' (within 4 sigma), frames with a confidence |
| `declined_would_score` | number of declined frames whose position is within 4 sigma |
| `median_s` | median seconds per frame |
| `p90_s` | 90th percentile of the seconds per frame |
| `max_s` | slowest frame, seconds |
| `over_30s` | number of frames that took more than 30 s |
| `total_s` | sum of the seconds per frame |
| `peak_gpu_mem_mb` | peak GPU memory of the run's process, MiB |
