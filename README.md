# RUDRA: thermal UAV geo-localisation

Finds the position of a UAV without GNSS from one thermal image and a satellite map, on a Jetson Orin NX. Built by the IIT Kanpur team
for the ideaForge problem statement at Inter IIT Tech Meet 15.0.

**This is team work.** It is a snapshot of the team's private repository, published by Pranesh S, who worked on the Jetson deployment
(pre-built TensorRT plans, memory-safe serving of large maps). Authors in the original history: Soumya Jhunjhunwala (most of the code), Shrey,
Anant Aggarwal, Vendetta675, Aryaman Das, Aashutosh Kushwaha and Pranesh S.

**Not included:** ideaForge's images, maps and anything derived from them (`geoloc/synth/style_d1/`), the model weights and the pre-built
TensorRT plans. The code is here to be read: the full pipeline does not run from this repository alone.

**Results:** one row per full run on the 500 real Pokhran frames in [`results/runs`](results/runs), up to 4710 of 5000 points with no wrong
answer (`rudra_v6`, laptop GPU). Label of all rows: fitted on evaluation frames.

`geoloc/verify/xoftr_net.py` is adapted from [XoFTR](https://github.com/OnderT/XoFTR) (Apache-2.0).

---

# geoloc — UAV visual geo-localisation (final submission branch)

Inter IIT Tech Meet 15.0, ideaForge problem statement. Given a **thermal (IR)** UAV image with a location prior within 5 km plus altitude,
attitude and camera metadata, find its position on the satellite map, or answer "no match". The final system runs on a Jetson Orin NX.

This branch (`final_submission`) holds only what the final configuration **`rudra_v4`** needs: the code that serves it, the code that built
its inputs (map preprocessing, the synthetic frames and the V7 gate fit, the re-rank sweep), the benchmark and its result rows. Everything
else that was on `main` (studies, other experiments and docs, legacy datasets, the midterm kit, notebooks) was removed here; it stays in
`main` and in git history.

The whole pipeline, step by step with every value, is in [docs/RUDRA_PIPELINE.md](docs/RUDRA_PIPELINE.md). The coarse query transform, formerly written "W", is called Tungsten in docs; file
names and model ids keep the old spelling (`query_transform/all.npz`, `latest_W_clean`).

## The final configuration: rudra_v4

Declared final on 2026-12-02. It is run as [experiments/rudra_v4_pokhran500.yaml](experiments/rudra_v4_pokhran500.yaml) (the 500 real Pokhran
frames); [experiments/rudra_v4.yaml](experiments/rudra_v4.yaml) has the same changes on the 378-frame dev kit, which is not on every machine.
Both = `configs/serve/r3.yaml` with their `changes`:

- coarse: DINOv2 + Tungsten feature grid at 8 / 16 / 32 / 64 m, NMS top 40, then the three-way re-rank
  `z_dino + 1.0 z_cfog + 1.0 z_mind` with zero-mean NCC for both scores (`geoloc/coarse/cfog_rerank.py`, `mind.py`); no render match in the re-rank;
- verify: XoFTR (OrthoThermal fine-tune) on the top 15, TensorRT, render match, precision chain (PnP refine, recentre, consensus), and the
  GLO-30 DEM heights in the PnP solves only (`geometry.height: dem_agl`, `geometry.dem_scope: pnp`). The DEM needs the frame's
  `alt_takeoff_pt_dem` (or `geometry.takeoff_height_m`) and the raster `data/processed/dem/pokhran_glo30_utm.tif`
  (`scripts/ops/prepare_dem_pokhran.py`, Copernicus GLO-30 tiles of the map area);
- answer gate: the Venn-Abers V7 gate alone (`geoloc/confidence/va_gate.py`, `geoloc/serve/va.py`), fitted on synthetic Pokhran-map frames only.

Result on the 500 real Pokhran frames (run a7c95e, laptop, TensorRT, `results/runs/`): **4650 points, 489 answered, 0 wrong**, within 1 sigma
429 of 500, median 2.97 s per frame, p95 5.9 s. Label: fitted on evaluation frames. The setup was picked on the 378 dev frames, which are part
of the 500, `serve.camera_f_scale` 0.985 was refit on Pokhran frames, and there is no held-out set.

Every weight and hyperparameter is listed in [docs/RUDRA_V4_PARAMETERS.md](docs/RUDRA_V4_PARAMETERS.md).

How it was chosen (all n=500): `rudra_v2` (a983ef) 4522 / 488 / 0 wrong; `rudra_v2_dem` (d8c723, rudra_v2 + the DEM) 4636 / 488 / 0; `rudra_v4`
4650 / 489 / 0. The DEM gives +114 points (33 frames up, 4 down, none changes between answered and no match); `rudra_v4` over `rudra_v2_dem`
is +14 points from 2 frames, within noise, in a simpler config. Earlier final configurations: `rudra_v2` (experiments/rudra_v2.yaml) and
`rudra_v1` (experiments/rudra_v1.yaml, run 3a2206: 4495 / 486 / 0, median 7.91 s).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --inexact                            # .venv: Python 3.10, the team image's stack (torch 2.8 cu126, scikit-learn 1.7.2, TensorRT 10.3)
bash scripts/setup_venv.sh --fix-execstack   # Debian 13 / glibc >= 2.41 only: lets TensorRT 10.3 load (once per fresh install)
uv run pytest                                # tests
```

Data, models and the prepared map live under `data/` (git-ignored) and the dataset file
[configs/datasets/ideaforge_high_clean_w1x.yaml](configs/datasets/ideaforge_high_clean_w1x.yaml) names them.

## Run and score

```bash
uv run bench run experiments/rudra_v4_pokhran500.yaml --frames all --smoke   # 20 frames
uv run bench run experiments/rudra_v4_pokhran500.yaml --frames all           # all 500 frames: one row in results/runs/, outputs in outputs/runs/<run_id>/
uv run bench table                                                # every committed row, best first
uv run bench ui                                                   # the results app
```

How the benchmark works, the experiment / dataset files and every column of the row: [docs/RUDRA_PIPELINE.md](docs/RUDRA_PIPELINE.md) (section 6 and the appendix).

## Layout

| folder | what |
|---|---|
| `geoloc/serve/` | the serve process (start-up, engines, warm-up, the per-frame loop, gates) |
| `geoloc/coarse/`, `verify/`, `confidence/`, `decide/`, `geometry/`, `io/`, `normalize.py`, `accel/` | the pipeline steps; `refine/` and `train/` are imported but off in rudra_v4 |
| `geoloc/preprocess/`, `geoloc/offline/` | map preprocessing: reproject, pyramid, encode the feature grids |
| `geoloc/synth/` | synthetic thermal frames rendered over the map (training data of the V7 gate) |
| `geoloc/eval/` | scoring, config overrides, priors |
| `bench/` | the benchmark CLI, metrics, analysis and app |
| `scripts/` | map preprocessing and encoding, model export, synthetic frames + gate fit (`synth_frames_from_map.py`, `synth_engine.py`, `gate_va/`), the re-rank / alpha / NMS sweeps (`analysis/`), serve timing tools |
| `configs/` | `serve/r3.yaml` (base serve config), `serve/{image,run,preprocess}` (the container), `datasets/ideaforge_high_clean_w1x.yaml` (500 real Pokhran frames), `datasets/syn_hw1x.yaml` (synthetic Pokhran-map frames), `synth/engine.yaml` (Pokhran map), `bench.yaml`, `default.yaml` (base defaults the scripts and tests read) |
| `experiments/` | the rudra experiment files (`rudra_v1` … `rudra_v4`, `rudra_v1_safe`, `rudra_v2_dem`, the `rr_zncc` ones), `planned.txt` |
| `docs/` | `RUDRA_PIPELINE.md`: the full pipeline |

Per-folder details: [geoloc/README.md](geoloc/README.md) and a README in every `geoloc/` subfolder.
