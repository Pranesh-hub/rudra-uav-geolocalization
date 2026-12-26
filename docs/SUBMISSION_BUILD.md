# Build, test and freeze the submission (team notes, rudra_v7)

Not handed over: the organisers get `frozen/` and `submission/README.md` (written for them). These are the steps that make `frozen/`.

The submission has three parts. The harness mounts them in the container:

| Part | Where it comes from | Mounted at |
|---|---|---|
| `code/` | built from this branch by `scripts/build_submission.py build` | `/data/code` (read-only) |
| `models/` | the private HF model repo `benzene-ir/uavloc-models-rudra-v5` (202 files, 760 MB) | `/data/models` (read-only) |
| image | `submission/image/` (this folder's `image/`), built `FROM` the organisers' base image | the container itself |

`code/preprocess` writes `preprocess/` (mounted at `/data/preprocess`) from the map; the organisers run it on the GPU server. `code/run serve` answers the frames.
The image holds only the environment. It has no ENTRYPOINT: the harness always starts `/data/code/run`.

## 1. Get the code and build `code/`

```bash
git clone -b final_submission <repo url> && cd <repo>
uv sync --inexact
PYTHONPATH=. .venv/bin/python scripts/build_submission.py build --out submission
```

This writes `submission/code/` (the serve modules, `code/config.yaml` = `configs/serve/r3.yaml` + the changes of
`experiments/rudra_v7.yaml`, `code/run`, `code/preprocess`, `geoloc/serve/profile.py`) and scans it with the deny-list.

## 2. Get the models

```bash
hf auth login            # an account with read access to the benzene-ir org
hf download benzene-ir/uavloc-models-rudra-v5 --local-dir submission/models
```

`submission/models/models_manifest.json` lists the sha256 and size of every file. Check the download against it:

```bash
cd submission/models && python3 -c "import hashlib,json; m=json.load(open('models_manifest.json')); bad=[p for p,v in m.items() if hashlib.sha256(open(p,'rb').read()).hexdigest()!=v['sha256']]; print(len(m),'files,',len(bad),'bad',bad)"
```

The maintainers make this folder with `scripts/assemble_models.py` (sources and sha256 prefixes are in that file).

## 3. Build the two images

The end-term kit (`team_kit_endterm/`, not in git) asks for two images, built from the same `image/` folder:

| Image | Platform | Built `FROM` | Used for |
|---|---|---|---|
| `uavloc:jp6` | linux/arm64 | `uav-geoloc-base:jp6-arm64` | `serve` on the Jetson Orin NX (15 W) |
| `uavloc:x86` | linux/amd64 | `uav-geoloc-base:x86-twin` (CUDA 12.8, cuDNN 9.10, TensorRT 10.9) | `serve` on the GPU server and the organisers' `code/preprocess` run |

Load both published bases first (`docker load -i uav-geoloc-base_jp6-arm64.tar.gz`, `docker load -i uav-geoloc-base_x86-twin.tar.gz`,
checksums in `team_kit_endterm/base/published.json` and `published_x86.json`). Then, from the repository root:

```bash
bash team_kit_endterm/base/build.sh starter-x86   --context submission/image --tag uavloc:x86
bash team_kit_endterm/base/build.sh starter-arm64 --context submission/image --tag uavloc:jp6
```

On an x86 PC the arm64 build needs emulation (`team_kit_endterm/base/BUILD_WITHOUT_JETSON.md`, section 2); on the Jetson itself it does not.
`build.sh` has no execute bit, so run it with `bash`. It stops if an `ARG` default in the Dockerfile differs from `base/versions.env`.

## 4. Check the GPU code in each image

```bash
docker run --rm --gpus all --entrypoint python3 uavloc:x86 /opt/starter/gpu_check.py --scan       # x86: also checks for sm_120 (Blackwell) code
docker run --rm --runtime nvidia --entrypoint python3 uavloc:jp6 /opt/starter/gpu_check.py        # Jetson: sm_87
```

Only a run on a Blackwell GPU proves the x86 image completely. On a PC whose NVIDIA driver is older than the image's CUDA 12.8 (for
example driver 550), the check fails with CUDA error 804, because the image's compat libcuda is loaded first. Put the host driver first:

```bash
docker run --rm --gpus all -e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvidia/current:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
  --entrypoint python3 uavloc:x86 /opt/starter/gpu_check.py --scan
```

The GPU server (driver 570 or later) does not need this.

## 5. Run preprocess and serve with the kit harness

The organisers run `code/preprocess` once on the map, on the GPU server, with the x86 image and no extra environment; both images then
serve from that output. Test it the same way: preprocess with the x86 image, then serve on each platform with the same `preprocess/`.
`--map` is a map folder and `--dataset` a folder with `images/` and `metadata.csv` (for example `data/high_altitude_kit`, the 500 real Pokhran frames).

```bash
python3 team_kit_endterm/harness/evaluate.py --image uavloc:x86 --code submission/code --models submission/models \
  --preprocess submission/preprocess --run-preprocess --map <map folder> --dataset <dataset folder>
python3 team_kit_endterm/harness/evaluate.py --image uavloc:jp6 --code submission/code --models submission/models \
  --preprocess submission/preprocess --map <map folder> --dataset <dataset folder>      # on the Jetson
```

The run folder (`runs/<timestamp>/`) holds `results.csv`, `timing.csv`, `runtime_profile.csv`, `score.json` (when the dataset has ground
truth) and `serve.stderr.log`. The TensorRT engines are built at serve start-up under `/tmp`, for the GPU and TensorRT version of that
platform, so the first READY takes a few minutes (limit 10 min on both platforms).

### What `code/preprocess` does

1. The map: scenes stretched to 8 bit, one UTM mosaic, the serve map, the DINOv2 feature grids and their statistics.
2. The DEM of the map area from `models/dem/*.tif` (Copernicus GLO-30). A missing DEM, or one of another place, is a WARNING: no
   `preprocess/dem/`, and serve uses the take-off height (flat ground). On map-release day, put the GLO-30 tiles of the released area in
   `models/dem/`.
3. 2000 synthetic thermal frames over the map and DEM, rendered with the final renderer's sensor stage (`geoloc/synth/realism_final.py`,
   d1 style in `models/synth_style/d1/`, docs/RENDERER_ADITI.md), then the query transform W and the V7 gate refitted on them (`preprocess/adapted/`).
   **On by default**, because the organisers' run uses the default. Serve uses the adapted pair only when its held-out tests passed
   (`preprocess/adapted/manifest.json`); otherwise it uses the shipped pair from `models/`. A failure in this step is a WARNING, never a
   failed run. `PREPROCESS_ADAPT=0` turns it off (development runs that need only the features).

`preprocess/manifest.json` records `adapt_enabled` and, under `skipped`, any optional step that could not run and why.
The log is `preprocess/preprocess.log`.

**Expected run time and output size on the GPU server:** 8451 s and 16.90 GB on the Pokhran map (n=1 run, 2026-12-05, code 5991f36,
AWS g7.2xlarge Spot: RTX PRO 4500 Blackwell, 8 vCPU, harness `--run-preprocess`). The adaptation was not accepted (12 wrong gate
frames, 20 needed). Serve from that output on the same machine: READY in 128 s, 4716 points / 494 answered / 0 wrong (n=500). Logs and
the full `preprocess/` are in `outputs/aws_x86/2026-12-05/` on the build laptop (not in git).

## 6. Freeze

The freeze packs only `code/` and `models/` (plus the two images). Delete `submission/preprocess/` first (it is not frozen; the
organisers make it) and any cache. Then, with both images loaded on this machine:

```bash
python3 team_kit_endterm/tools/freeze.py submission/ --image uavloc:jp6 --image-x86 uavloc:x86 --team 7882 \
  --public-datasets "Copernicus DEM GLO-30"
python3 team_kit_endterm/tools/freeze.py submission/ --check
```

This writes `submission/frozen/` (`solution.tar`, `image.tar`, `image_x86.tar`, `freeze.json`). Keep the images that were frozen (a
rebuilt image gets a new digest), back up `frozen/`, and never change it after the hand-over. Before a second freeze, move the old
`frozen/` aside (for example to `frozen_6dec/`). We give no `x86/` package (both platforms run the same `code/` and `models/`), so no `PLATFORM_DIFFERENCES.md` is needed.

## 7. Test the frozen submission

On an x86 machine with an NVIDIA GPU, then on the Jetson with the same `pre/` folder (keep the base of that platform loaded):

```bash
python3 team_kit_endterm/harness/evaluate.py --submission submission/ --run-preprocess --preprocess pre/ --map <map folder> --dataset <dataset folder>
python3 team_kit_endterm/harness/evaluate.py --submission submission/ --preprocess pre/ --map <map folder> --dataset <dataset folder>   # Jetson
```

Reference (n=500, the 500 real Pokhran frames, Jetson Orin NX 15 W): rudra_v6's code and config in this image (run final2_500) scored
4718 points, 491 answered, 0 wrong, median 7.71 s, p90 11.91 s, start-up 540 s; in shuffled order 4661, 491, 1 wrong. Both runs used the
Jetson's gate (839c17ef). The shipped `models/` hold the timing-free gate b438b60c instead, and this exact package has not yet been run end
to end.
