# rudra_v4: weights and hyperparameters

The values the final configuration runs with. Source: `experiments/rudra_v4_pokhran500.yaml` on top of `configs/serve/r3.yaml`, as
`bench` resolves it (state of `final_submission` at f4e50a7, 2026-12-02). `experiments/rudra_v4.yaml` has the same `changes`; only its
dataset differs (the 378-frame dev kit). The step-by-step pipeline is in [RUDRA_PIPELINE.md](RUDRA_PIPELINE.md), which still describes
`rudra_v1`; where `rudra_v4` differs it is listed in its status note and here.

Result of this configuration on the 500 real Pokhran frames (run a7c95e, laptop, TensorRT): 4650 points, 489 answered, 0 wrong, n=500.

To print the full resolved config (every key, including old defaults that no step reads: `minima_loftr`, `scoring.bins`, `uav_visloc`,
which are left in `r3.yaml` / `default.yaml` so that config hashes stay unchanged):

```bash
PYTHONPATH=. uv run python - <<'PY'
import yaml
from bench.core.experiment import load_experiment, resolve_config
cfg, _ = resolve_config(load_experiment("experiments/rudra_v4_pokhran500.yaml"))
print(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=150))
PY
```

## Re-rank weights

`fused = z_dino + 1.0 · z_cfog + 1.0 · z_mind`, each z a z-score over the frame's candidate pool (`geoloc/coarse/cfog_rerank.py`).

| key | value |
|---|---|
| `z_dino` weight | 1.0 (implicit) |
| `coarse.cfog.alpha` | 1.0 |
| `coarse.rerank.mind.alpha` | 1.0 |
| `coarse.rerank.score` | `zncc` (zero-mean NCC for CFOG and MIND) |
| `coarse.rerank.input_scale` | not set, so `legacy` |
| render match in the re-rank | none (`coarse.rerank.render_match` not set) |
| candidate pool | `coarse.cfog.k` 50; 200 above 1200 m (`coarse.high_alt_nms`: above_m 1200, radius_frac 0.1, k 200) |
| CFOG | 9 orientations, sigma 0.8 px, `gsd_div` [2], `fuse_div` 2, `shift_cells` 1, `rot_neighbours` 1 |
| MIND | radius 1, sigma 1.0 |

## Coarse search

| key | value |
|---|---|
| `coarse.levels_m` | 8, 16, 32, 64; `level_mode` adaptive, `target_cells` 48 |
| search | FFT correlation over the prior disc (5 km); `window.margin_m` 100, `min_map_overlap` 0.5 |
| rotation / scale | ±4° in 2° steps / 1.0 only |
| NMS | `radius_frac` 0.5, `top_k` 40 |
| query transform (Tungsten) | CORAL, `stats: nce_place_384+coral_frame`, `coral_shrink` 0.1, `polarity: both`, `min_valid_frac` 0.5 |
| map features | DINOv2 ViT-S/14-reg, 384 → 128 by a PCA fitted on the map; tiles 37 patches, stride 18, Hann window, fp16 |

## Verify (XoFTR)

| key | value |
|---|---|
| matcher | XoFTR OrthoThermal, TensorRT, `verify.top_k` 15, `xoftr.coarse_thr` 0.1 |
| RANSAC | model `similarity`, `thresh_px` 3.0, confidence 0.999, 10000 iterations |
| limits | `min_matches` 8, `min_inliers` 15, `early_exit_inliers` 40 |
| resolution | `gsd_m` 1.2, `gsd_mode` floor; from 600 m up `adaptive`; above 2000 m `max_upsample` 0.7 (1.5 elsewhere); `target_px` 640 |
| contrast / polarity | CLAHE (clip 2.0, tile 8), `polarity: adaptive` |
| plausibility | rotation ≤ 8°, log-scale ≤ 0.15, perspective ≤ 0.15, shear ≤ 0.1, anisotropy ≤ 0.1 |
| re-rank after verify | `rerank: margin`, factor 2.0 |

## Precision chain and DEM

| key | value |
|---|---|
| `fine.pnp.refine` | Huber 1.5 px, 2 rounds, `reselect_px` 3.0, `max_move_sigma` 0.5, `weights: conf` |
| `verify.recentre` | `rule: keep_better`, `max_shift_frac` 0.2 |
| `verify.consensus` | 3 passes, `offset_frac` 0.1, scales 0.95 / 1.05, `max_elapsed_s` 18.0 |
| `verify.render_match` | `mode: best`, `min_agl_m` 0, `max_offnadir_deg` 75 |
| DEM | `geometry.height: dem_agl`, `geometry.dem_scope: pnp`, raster `data/processed/dem/pokhran_glo30_utm.tif` (Copernicus GLO-30, 30 m, map CRS; `scripts/ops/prepare_dem_pokhran.py`); each frame needs `alt_takeoff_pt_dem` (191 m on all 500) or `geometry.takeoff_height_m` |

## Camera, conventions, timing

| key | value |
|---|---|
| `serve.camera_f_scale` | 0.985 (refit on Pokhran frames, not clean) |
| `geometry.attitude_model` | `official` |
| `serve.conventions` | `heading_offset_deg` 180, `pitch_sign` −1, `roll_sign` +1 |
| `serve.per_candidate_s` | 2.5; 30 s per frame is the limit |
| `seed` | 0 |

## Answer gate (V7, `geoloc/confidence/va_gate.py`, `geoloc/serve/va.py`)

Answer iff `E = (1 − q) · m − 20 · q > 0`: q is the probability of an error beyond 8 sigma (5 gradient-boosting classifiers, one per stratified
fold, each calibrated by inductive Venn-Abers and merged by the mean log-odds); m is the expected points given the answer is not wrong (one
gradient-boosting regressor). 49 self-normalised features.

| key | value |
|---|---|
| gradient boosting | `max_depth` 3, `learning_rate` 0.05, `max_iter` 300, `min_samples_leaf` 20, `l2_regularization` 1.0 |
| `decide.va_gate` | `file: gate_v7.joblib`, `on_load_error: base_gate` (answer iff E > 0 from the base gate) |
| safety keys | `decide.min_candidates_checked: 1`, `decide.require_verified: true` |
| training data | synthetic Pokhran-map frames only (`syn_hw1x`) |

## Model weights (sha256, first 8 characters of the real files in `data/models_clean_w1x`)

| model | file | sha256 |
|---|---|---|
| DINOv2 ViT-S/14-reg | `torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth` | f4331770 |
| DINOv2 for TensorRT | `dinov2_blocks.onnx` | 4d0bf9f9 |
| Tungsten query transform (clean W) | `query_transform/all.npz` | 932a7744 |
| XoFTR OrthoThermal | `xoftr.ckpt` | 2c7492d7 |
| V7 gate | `gate_v7.joblib` | b438b60c |

The `models_manifest.json` in that folder is a stale midterm file and lists another hash (36e58df8) for `all.npz`; the real file is 932a7744.
The TensorRT engines (DINOv2; XoFTR backbone, coarse, fine) are built from these weights at start-up or taken from the engine cache.
