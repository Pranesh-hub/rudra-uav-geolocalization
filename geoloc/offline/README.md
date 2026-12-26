# `geoloc/offline`: preparing and encoding the map

Runs before any frame arrives. The container's preprocessing (`geoloc/preprocess/run.py`) calls these modules; on the laptop
`scripts/preprocess_map.py` and `scripts/encode_map.py` do.

| file | step | what it does |
|---|---|---|
| `map_prep.py` | O1 | source GeoTIFF(s) → UTM, square 0.30 m pixels, Lanczos warp window by window (maps larger than RAM are fine), validity mask from the warper's alpha, RGB + gray Cloud-Optimized GeoTIFFs with average overviews, `manifest.json` |
| `map_store.py` | read | `PreparedMap.read(bounds, gsd_m)`: any window at any GSD, read from the nearest overview at or finer than it (never upsampled), `valid` = False outside the map |
| `features.py` | O3 / O4 | the feature grids: the map read at cell / 14 m per pixel, tiles of 37 x 37 patches with stride 18, DINOv2 ViT-S/14-reg final-layer patch tokens, PCA 384 → 128 fitted on this map, Hann-weighted blend, L2-normalised fp16 `.npy` memmaps, one per cell size + a manifest; `Dinov2Encoder` is also the query encoder's PyTorch path |
| `preprocess.py` | option | a local contrast normalisation applied the same way to map tiles and query canvases (`features.preprocess`; off in rudra_v1) |

In rudra_v1: levels 8, 16, 32 and 64 m (`coarse.levels_m`); overviews 2–64 of the full map, 2–16 of the serve map
(`map_prep.serve_overview_factors`). The map statistics the query transform needs are computed in `geoloc/coarse/stats.py`.
