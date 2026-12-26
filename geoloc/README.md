# `geoloc`: the package

`geoloc` finds where a thermal drone frame was taken on a satellite map. Per frame it gets the raw 16-bit frame, a search centre
(`lat_sc, lon_sc`, within 5 km of the truth), the altitude, the attitude (yaw / pitch / roll) and the camera intrinsics. It answers with the
lat / lon of the ground point at the image centre, or `no_match`. The map is prepared offline before any frame arrives; online, each
frame is turned into features like the map's, slid over the map around the search centre, verified with point matches, measured
precisely and answered only when the answer is expected to score.

On this branch the package holds what the final configuration **rudra_v4** (`experiments/rudra_v4_pokhran500.yaml`) runs and what built its
inputs. The whole pipeline with every value is in [docs/RUDRA_PIPELINE.md](../docs/RUDRA_PIPELINE.md).

## Steps and code

| step | what it does | code |
|---|---|---|
| map preprocessing | scenes → 8-bit stretch → one UTM mosaic (0.30 m COG) → the small gray map for verify | `preprocess/`, `offline/map_prep.py`, `offline/map_store.py` |
| map features | DINOv2 + PCA feature grids at 8 / 16 / 32 / 64 m, map statistics | `offline/features.py`, `coarse/stats.py` |
| serve process | the kit protocol, start-up, engines, watchdog, one answer per row | `serve/` |
| 1 frame + normalise | raw frame → two 8-bit frames; camera from the row; top-down, north-up warp | `io/frame_prep.py`, `serve/row.py`, `normalize.py`, `geometry/` |
| 2 window | map features within the search centre ± (5 km + footprint) | `coarse/window.py` |
| 3 coarse | query canvas → DINOv2 + Tungsten → masked correlation → NMS → CFOG + MIND re-rank | `coarse/` |
| 4 verify | XoFTR matches + MAGSAC++ in canvas and render view, PnP, precision chain | `verify/`, `accel/trt_xoftr.py` |
| 5–6 gate and decide | V7 Venn-Abers gate: answer iff expected points > 0 | `confidence/va_gate.py`, `serve/va.py`, `decide/` |
| scoring, configs | official sigma score, config loading and overrides for the benchmark | `eval/` |
| synthetic frames | thermal frames rendered over the map (the V7 gate's training data) | `synth/` |
| GPU speed | DINOv2 and XoFTR as TensorRT engines, one shared buffer | `accel/` |

Top-level files: `pipeline.py` (`Pipeline`: decode → coarse → verify for one frame, used by `serve/locator.py`), `normalize.py`
(`normalize_image`, step 1), `provenance.py` (git commit + "dirty" stamp of every output).

## Data flow of one frame

```
metadata row (strings) + raw 16-bit frame
   | serve/row.py: camera (f x 0.985), heading = yaw + 180 - grid convergence, tilt; truth = NaN
   | io/frame_prep.py: coarse frame (1-99 % stretch), fine frame (min-max + CLAHE)
   v
pipeline.Pipeline
   | coarse/levels.py      cell size (8 / 16 / 32 / 64 m) so the canvas is ~48 cells
   | coarse/query.py       canvas at -4..+4 deg, both polarities -> DINOv2 (accel/trt_dinov2.py) -> Tungsten + CORAL (qtransform.py, stats.py)
   | coarse/window.py      feature window around the search centre
   | coarse/search.py      masked cosine correlation (FFT) -> heat map -> NMS
   | coarse/cfog_rerank.py pool of 50 (200 at >= 1200 m) re-scored: z_dino + 0.3 z_cfog + 2.0 z_mind -> top 40
   | verify/verify.py      top 15: canvas view + verify/render_match.py, XoFTR (accel/trt_xoftr.py), MAGSAC++
   | verify/pnp.py, precision.py   PnP -> refine -> recentre -> consensus
   v
signals + candidate list
   | serve/va.py -> confidence/va_gate.py   q = P(> 8 sigma), m = E[points | <= 8 sigma], E = (1 - q) m - 20 q
   v
RESULT line: lat, lon (E > 0) or no_match       (serve/server.py)
```

## Who imports whom

Package-level edges (any import, including the ones inside functions):
```
geometry      <- imports no other geoloc package
io            <- imports no other geoloc package
normalize     -> geometry
offline       -> geometry, provenance
coarse        -> geometry, io, normalize, offline
verify        -> accel, coarse, geometry, normalize, offline
confidence    -> eval (scoring bands)
decide        -> confidence, io
pipeline      -> coarse, geometry, io, verify
serve         -> pipeline, accel, coarse, confidence, decide, eval, geometry, io, offline, verify
preprocess    -> coarse, geometry, offline, provenance, serve
eval          -> coarse, geometry, io, offline, provenance, verify     (used by bench/, scripts and serve)
```
`geometry` is the foundation; `serve` sits on top of everything.

## Glossary

| term | meaning |
|---|---|
| AGL | height above ground; the metadata `alt` (above the take-off point) is used as AGL |
| GSD | metres of ground per pixel; nadir GSD = AGL / f |
| sigma | the scoring unit: sqrt(8² + (3 · max(AGL, 100) / f)²) m |
| cell | one square of a feature grid; one 14 x 14-pixel DINOv2 patch at cell / 14 m per pixel |
| canvas | the query: the frame warped top-down on an n x n-cell square centred on its image-centre ground point |
| heading, phi1 | compass direction of the image top (0 = north, clockwise) = yaw + 180° − grid convergence |
| Tungsten | the learned query transform (formerly "W"; files keep `query_transform/all.npz`, `latest_W_clean`) |
| CFOG, MIND | contrast-invariant hand-made descriptors used to re-rank the coarse candidates |
| canvas view / render view | verify by warping the photo top-down, or by rendering the map into the photo's camera |
| precision chain | PnP → refine → recentre → consensus on the chosen candidate |
| V7 | the Venn-Abers answer gate with 49 timing-free features |

## Folder READMEs

[accel](accel/README.md) · [coarse](coarse/README.md) · [confidence](confidence/README.md) · [decide](decide/README.md) ·
[eval](eval/README.md) · [geometry](geometry/README.md) · [io](io/README.md) · [offline](offline/README.md) ·
[preprocess](preprocess/README.md) · [serve](serve/README.md) · [synth](synth/README.md) · [verify](verify/README.md)
