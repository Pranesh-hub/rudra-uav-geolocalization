# `geoloc/preprocess`: the map preprocessing of the shipped solution

`code/preprocess` of the container (`configs/serve/preprocess`, no arguments): the released map → everything the serve process reads.
Runs once, in the 24–48 h before the frames arrive.

```
/data/map/**/*.tif        every GeoTIFF is a scene (the organisers' map: Cartosat-3 pan, uint16, 11 bit; dev maps: 8-bit RGB)
/data/models/             DINOv2 weights (torch hub layout)
/data/code/config.yaml    the frozen pipeline config
        |
        v
/data/preprocess/features/         DINOv2 + PCA feature grids at every coarse level (.npy memmaps)
/data/preprocess/features.stats/   map statistics per level (CORAL of the query transform)
/data/preprocess/map/              the small gray map the verify step reads (1.2 m level, COG)
/data/preprocess/manifest.json     what was built from what (no times, no work paths)
/data/preprocess/preprocess.log    the log; a failure is explained here, then exit status 1
```

| file | what it does | main entry points |
|---|---|---|
| `scenes.py` | finds the scenes; one linear stretch per scene to 8 bit from the 2 / 98 percentiles of its valid pixels (an exact histogram for uint16), nodata stays 0 | `find_scenes`, `inspect`, `stretch_scene` |
| `mosaic.py` | all scenes onto one UTM grid (zone of the union's centre, 0.30 m, aligned to whole pixels), Lanczos warp window by window, the first scene (most valid area) wins where they overlap, deflate COG with average overviews; `derive_serve_map` keeps the verify level | `build_full_map`, `derive_serve_map` |
| `run.py` | the whole job: scenes → mosaic → feature grids (`offline/features.py`) → map statistics (`coarse/stats.py`) → serve map → manifest | `run`, `main` |
| `provenance.py` | the manifest's three fingerprints: the model files read, the geoloc modules actually loaded, the config values read. `scripts/final_preprocess_check.py` recomputes them, so "stale" means exactly "an input changed". | `record`, `stale`, `config_view` |

The same steps on the laptop: `scripts/preprocess_map.py` (O1) and `scripts/encode_map.py` (feature grids). `scripts/preprocess_determinism.py`
checks that two runs give the same bytes.

## The DEM (rudra_v4 uses it in the PnP solves)

rudra_v4 reads ground heights from Copernicus GLO-30 (`geometry.height: dem_agl`, `geometry.dem_scope: pnp`). The container has no network, so the DEM is
**bundled**, and `code/preprocess` puts it on the map:

1. When the map is released: `python scripts/ops/make_dem_bundle.py --tiles-dir <GLO-30 tiles> --map <map folder> --out <models>/dem/glo30.tif`
   crops the tiles to the map area (+ 0.1 degree margin), lat/lon, about 15 MB for the Pokhran map. `scripts/build_models.py --dem <folder>` ships it as `models/dem/`.
2. `code/preprocess` (`geoloc/preprocess/dem.py`, after the mosaic) reprojects every GeoTIFF under `models/dem/` onto the map's UTM grid (30 m pixels, map bounds + 2 km,
   bilinear, where files overlap the first by name wins) and writes `preprocess/dem/dem_utm.tif`. The manifest has a `dem` entry (sources, grid, share of the map area with a height).
3. The shipped `code/config.yaml` has `preprocess.dem` instead of a `geometry.dem` path (`scripts/build_submission.py`, `ship_config`); `code/run serve` points
   `geometry.dem` at `preprocess/dem/dem_utm.tif` on start-up. Without `preprocess.dem` in the config nothing changes (no DEM step, no `dem/` folder).

A missing DEM or a DEM of another place (no height inside the map area) does not fail the preprocess: it logs a WARNING, writes no `dem/`, records the reason
under `manifest.json` "skipped", and skips the synthetic frames and the adaptation (they render over the DEM). Serve then uses the take-off height (flat ground,
`geoloc.serve.server.use_preprocess_dem`). A partial cover is logged as a WARNING and the frames outside it use the metadata altitude. The `models/dem/` files are part of the preprocess fingerprint (`provenance.py`), so a changed DEM makes an old `preprocess/` stale.
Declare "Copernicus DEM GLO-30" with `tools/freeze.py --public-datasets`. For testing, `data/models_clean_w1x/dem/glo30.tif` holds the Pokhran bundle; replace it
with the bundle of the final map.

## Synthetic frames (the data the adaptation steps fit on)

**On by default.** The organisers run `code/preprocess` with no extra environment, so these frames and the adaptation below run in their run.
`PREPROCESS_ADAPT=0` turns both off (development runs that need only the features): the log says so, `manifest.json` has `"adapt_enabled": false`, no
`adapted/` is written and serve uses the shipped W + gate pair. The config blocks (`preprocess.synth`, `preprocess.adapt`) say how. A failure while
rendering the frames is a WARNING (manifest "skipped"), not a failed run; the adaptation never fails the run either.

With `preprocess.synth` in the config, `code/preprocess` renders `n` (2000 in the shipped config) thermal frames from the map itself (`geoloc/preprocess/synth.py`, after the serve map and the DEM exist):
random poses over the map (altitude 100-3000 m, parametric attitudes), ray-cast through the camera given in the config over the DEM, turned into pseudo-LWIR by the
generator in `models/lwir_gen` (its frozen DINOv2 ViT-B/14 is in `models/torch`), then a 16-bit sensor stage. No real frame is read: the camera is a config constant.
The result is a kit in the organiser's format (`images/`, `metadata.csv`, `info.csv` with each frame's 1 km map block for geographic splits) in `.work/synth_kit`, which the
following steps read; it is scratch and removed at the end of the run. The same config on the same map gives the same poses and rendering for any number of workers; the generator
network can differ in the last bits between GPUs. Measured on the Pokhran map (RTX 4060 Laptop, 4 workers, batch 8): 40 frames in 11 s (about 13400 frames/h).

## Adaptation: W and the V7 gate refitted on the map (`preprocess.adapt`, `geoloc/adapt`)

With `preprocess.adapt` in the config (`adapt: {}` = all defaults) and the synthetic frames made, the same run goes on after the synthetic frames, as step 8, and fits the two map-dependent artifacts on them.
It starts the serve path on the outputs of the earlier steps, so it needs the DEM and the synthetic frames (`preprocess.dem`, `preprocess.synth`).

1. **Split.** The frames are split by the 10 km square of their truth position: every third square is held out. W is fitted on 600 frames outside them (and tested on 150 inside), the
   gate on the frames W did NOT use (a frame W was fitted on has better signals than a new frame; a gate fitted on them would be over-confident), again with the held-out squares kept apart.
   A map where the frames fall in fewer than 3 squares skips the adaptation.
2. **W** (`wfit.py`). The shipped W (`models/query_transform/all.npz`) is moved by 1200 Adam steps so the right place scores higher in the serve's fused coarse score
   (DINOv2 score + CFOG + MIND, the rudra_v4 re-rank) and in the placement score; it changes the query side only, so the feature grids on disk stay valid. Accepted only if, on the
   held-out frames, neither "right place first" nor "right place in the fused top 15" is lower than the shipped W's (and there are at least 50 such frames). The training chain is
   checked against the deployed query cells on every cached frame (cosine >= 0.999).
3. **V7 gate** (`gatefit.py`). The frames go through the whole serve path (coarse, XoFTR verify, precision chain) with the W of step 2 (the shipped W when it was rejected), the
   signals and the sigma band of each error are collected, and the V7 gate is fitted as `scripts/gate_va/fit_gate_va.py --no-timing` fits the shipped one. Accepted only if, on the
   held-out frames and the same signals, it earns at least the points of the shipped gate and its wrong answers (> 8 sigma) are at most 1 % of the frames it answers.
4. **Output.** `preprocess/adapted/{query_transform/all.npz, gate_v7.joblib, manifest.json}`. The manifest is written last, also when nothing is accepted (then with the reason and no files).
   `code/run serve` (`geoloc/serve/adapted.py`) uses the two files together when the manifest says `accepted` and both sha256 match, else the shipped pair
   (`models/query_transform`, `models/gate_v7.joblib`); never one of each. An exception in the adaptation does not fail the preprocess.

The held-out tests are on synthetic frames: they show that the fit is sound, not that the pair is better on real flights (that is measured outside the preprocess, on real frames).
Time on the Pokhran map (RTX 4060 Laptop): about 20 min for the caches, 8 min for W, about 80 min for the gate frames (about 3.4 s each); scratch `.work/adapt` (training cache,
about 30 MB per fit frame) is removed at the end. GPU arithmetic is not bit-identical between GPU models, so a re-run gives the same artifacts up to rounding.
