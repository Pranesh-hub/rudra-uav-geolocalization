# `geoloc/coarse`: search window and coarse search (steps 2–3)

Finds the few places within 5 km of the search centre where the frame could have been taken. The frame is warped top-down into a
square **query canvas**, encoded into a grid of 128-number cell vectors like the map's, and slid over the map's feature grid around the
search centre. The best placements are then re-scored by two hand-made, contrast-invariant descriptors on the gray map.

## In rudra_v1

| setting | value | meaning |
|---|---|---|
| `level_mode`, `levels_m`, `target_cells` | adaptive, 8 / 16 / 32 / 64 m, 48 | per frame, the cell size whose canvas is closest to 48 cells across |
| `rotation` | ±4° in 2° steps | heading offsets searched around the metadata heading |
| `query.polarity` | both | white-hot and inverted canvases, max over both |
| `query.fill` | pushpull | fill outside the photo smoothly so DINOv2 sees no hard border (those cells stay masked) |
| `query.stats` | `nce_place_384+coral_frame` | Tungsten on the raw tokens, then CORAL (shrink 0.1) to the map level's statistics |
| `search` | FFT backend, `prior_disc` | placements only inside the 5 km disc |
| `nms` | radius 0.5 canvas, top 40 | distinct candidates passed on |
| `high_alt_nms` | ≥ 1200 m: radius 0.1, pool 200 | at height the footprint is large, so a smaller radius keeps near-by peaks for the re-rank |
| `cfog` + `rerank` | pool 50, `cfog+mind`, alphas 0.3 / 2.0 | `fused = z_dino + 0.3 z_cfog + 2.0 z_mind` |

## Files

| file | what it does | main entry points |
|---|---|---|
| `levels.py` | the nadir footprint and the cell size per frame | `nadir_footprint`, `choose_cell` |
| `query.py` | canvas at each heading offset and polarity, encoder batch, token → cell vectors | `build_query` → `QueryFeatures` |
| `qtransform.py` | the Tungsten affine transform (`nce_place_384`) and CORAL (`coral_frame`), file loading per fold | `FileTransforms`, `coral_matrix` |
| `stats.py` | map statistics per level (mean, sigma, covariance; cached next to the store) and the query-side transforms | `load_map_stats`, `apply_query_stats` |
| `window.py` | the part of the feature grid around the search centre; placement ↔ UTM; allowed placements | `read_window`, `placement_centres`, `allowed_mask` |
| `search.py` | masked cosine correlation (two convolutions, or FFT), max over rotations, NMS, coarse signals; `coarse_locate` = steps 1–3 | `coarse_search`, `high_alt_nms`, `coarse_signals` |
| `cfog.py` | CFOG descriptor: oriented gradients folded to 0–180°, masked correlation of every placement | `cfog`, `cfog_batch`, `cfog_scores` |
| `mind.py` | MIND descriptor (self-similarity over 8 neighbours), scored with `cfog_scores` | `mind`, `mind_batch` |
| `cfog_rerank.py` | the re-rank: both descriptors over the pool at ±1 cell and ±1 rotation step (one map read per window, batched; score `cos` or `zncc`, query scale `legacy` or `unit`; with `render_match` the photo against the map drawn in its own view instead of canvas against top-down window), z-scores, fusion, reorder | `rerank`, `score_pool`, `score_pool_render_match`, `pool_best_scores`, `fuse`, `pool_json` |

## Score

For rotation r at placement (y, x): the mean cosine of query cell and map cell over the cells valid in both,
`sum qv·mv·<q, F> / sum qv·mv`. Numerator and denominator are each one correlation, so the whole window is scored at once. The
heat map is the max over rotations and polarities; NMS takes the best peak, blanks its neighbourhood, repeats.

The coarse signals the gate uses (best score, ratio to the second peak, z of the best against the heat map, top-K spread, rotation
sharpness, re-rank scores of the top candidate) are written by `coarse_signals` and `cfog_rerank`. CFOG and MIND keep the CFOG column
names (`cfog_top1_s`, ...); `rerank_descriptor` says which descriptor produced them.
