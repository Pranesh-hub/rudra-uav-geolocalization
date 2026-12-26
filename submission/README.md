# Team 7882: thermal UAV image localisation

Everything we hand over is in `frozen/`, made by the kit's `tools/freeze.py`:

| File | What it holds |
|---|---|
| `solution.tar` | `code/` (entry points `code/run` and `code/preprocess`, the Python package, `code/config.yaml`) and `models/` (weights, ONNX files, the public DEM) |
| `image.tar` | the Jetson image (linux/arm64), built `FROM` `uav-geoloc-base:jp6-arm64` |
| `image_x86.tar` | the GPU-server image (linux/amd64), built `FROM` `uav-geoloc-base:x86-twin` |
| `freeze.json` | the checksums, the storage, the team and the declared public datasets |

Both platforms run the same `code/` and `models/`, with the same models, thresholds and decision logic. There is no `x86/` package.
The images hold only the environment (PyTorch 2.8.0, OpenCV, rasterio, pyproj, SciPy, scikit-learn) and have no ENTRYPOINT.

## Method in short

1. **Normalise.** The thermal frame is warped to a top-down, north-up view at the map's scale, from the attitude, the altitude and the
   camera intrinsics in the metadata.
2. **Coarse search.** DINOv2 features of the frame are correlated with precomputed DINOv2 feature grids of the map, over the search
   window around the search centre, at several rotations. The best places are re-ranked with two structure descriptors (CFOG, MIND).
3. **Verify.** At each of the top candidates, an XoFTR matcher matches the frame with the map. A robust fit, a render match and a PnP
   refinement give the position of the UAV.
4. **Decide.** A calibrated (Venn-Abers) gate turns the match signals into the probability of each score band and answers `match` only
   when the expected points are positive; otherwise `no_match`.

Each image is answered on its own: nothing is kept between images except data loaded from `models/` and `preprocess/`.

## `code/preprocess` (run once on the GPU server)

It takes no arguments, needs no network, and writes its log to `/data/preprocess/preprocess.log`.

1. **Map.** Every GeoTIFF under `/data/map` is stretched to 8 bit and put on one UTM mosaic, with a reduced map for the verify step.
2. **Feature grids.** DINOv2 feature grids of the map at the cell sizes the coarse search uses, and their statistics.
3. **DEM.** The public Copernicus DEM GLO-30 in `models/dem/` is reprojected onto the map grid. If it does not cover the map, the step is
   skipped with a WARNING and serve uses the take-off altitude (flat ground).
4. **Adaptation to the map.** Synthetic thermal frames are rendered over the map and the DEM, and two small parts of the method (the
   query transform of the coarse search, and the gate) are refitted on them. Serve uses the refitted pair only when it passes held-out
   tests on frames from separate areas of the map; otherwise it uses the pair shipped in `models/`. A failure in this step is logged and
   never fails the run.

`preprocess/manifest.json` records what was built, and under `skipped`, any optional step that could not run and why.
The output holds only platform-independent files (GeoTIFF, `.npy`, `.npz`, `.joblib`, JSON) and no TensorRT engine.

**Expected run time on the GPU server: about 2.5 h. Expected size of the output: about 17 GB.** Measured with the harness
(`evaluate.py --run-preprocess`, the x86 image) on the Pokhran map of the example dataset (7 scenes, 73 GB of uint16 GeoTIFF; a
55 × 52 km mosaic at 0.3 m), on an NVIDIA RTX PRO 4500 Blackwell (sm_120), 8 vCPU, 30 GiB RAM (n=1 run), with 2000 synthetic frames,
the number this `code/` renders: 8451 s in total and 16.90 GB of output.

| Step | Time |
|---|---|
| map: 8-bit stretch, warp to UTM, mosaic, overviews | 4331 s (measured) |
| DEM | 1 s (measured) |
| feature grids (8, 16, 32, 64 m cells) | 1818 s (measured) |
| statistics and reduced map | 72 s (measured) |
| synthetic frames (2000) | 191 s (measured) |
| adaptation (W and gate; includes building the TensorRT engines) | 2024 s (measured) |

The map and feature steps grow with the area of the map's bounding box, and the output size grows the same way (14.4 GiB of the
output are the feature grids). The synthetic frames and the adaptation take the same time for any map size. The temporary 0.3 m mosaic
(18.7 GiB here) is deleted at the end.

## `code/run serve`

At start-up it loads `models/` and `/data/preprocess`. The Jetson image finds the pre-built TensorRT 10.3.0 plans (DINOv2 and three XoFTR parts) in
`models/engines/` (built on a Jetson Orin NX with the Jetson image); a part without a matching plan, and the x86 image, builds its engine from the ONNX files
in `models/` under `/tmp`, for the GPU and TensorRT version of the platform. Each engine is compared with PyTorch on fixed inputs; a
failed build or comparison falls back to PyTorch fp16 for that model. Then it prints `READY`. Start-up on the Jetson Orin NX at 15 W
took 540 s of the 600 s limit with all four engines built (n=1 start-up) and 35 to 41 s with the pre-built plans (kit container runs). Logs go to stderr; stdout carries only `READY` and the `RESULT` lines.

## Public data

Copernicus DEM GLO-30 (in `models/dem/`), declared with `--public-datasets` at the freeze.

## Run it

With the kit, on an x86_64 machine with an NVIDIA GPU (the preprocess and the GPU-server image), then on the Jetson with the same
`pre/` folder:

```bash
python3 harness/evaluate.py --submission <team folder> --run-preprocess --preprocess pre/ --map <map> --dataset <dataset>
python3 harness/evaluate.py --submission <team folder> --preprocess pre/ --map <map> --dataset <dataset>
```
