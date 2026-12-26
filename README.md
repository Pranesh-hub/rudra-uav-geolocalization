# RUDRA: thermal UAV geo-localisation without GNSS

**R**etrieve, **U**nderstand, **D**istil, **R**efine, **A**lign.

RUDRA finds where a drone is from a single thermal image and a satellite map, with no GNSS. It runs offline on a Jetson Orin NX at 15 W and
answers each image within 30 s. If it is not sure enough, it answers "no match" instead of guessing.

Built by the IIT Kanpur team for the ideaForge problem statement at Inter IIT Tech Meet 15.0.

## The problem

| | |
|---|---|
| Input | one raw 16-bit thermal image (320 x 256), a rough position (up to 5 km off), altitude, yaw / pitch / roll, camera calibration |
| Map | satellite imagery at 0.3 m per pixel, released shortly before the evaluation |
| Output | latitude and longitude of the drone, or "no match" |
| Limits | 30 s per image, no network, every image on its own (no video, no memory of earlier images) |

What makes it hard: a thermal image and a satellite photo of the same place look very different, the images come from 100 m to 3 km above the
ground, and a wrong answer costs twice as much as a perfect one earns (-20 against +10 points).

## How it works

```
thermal image -> top-down view -> coarse search -> re-ranking -> matching -> pose -> answer or "no match"
                                  (DINOv2)         (CFOG+MIND)   (XoFTR)     (PnP)   (Venn-Abers gate)
```

1. **Normalise.** The image is undistorted and warped into a top-down, north-up view at the scale of the map. Above 2 km, clouds are masked.
2. **Coarse search.** DINOv2 features of the image are compared with stored features of the map at every position within 5 km, using an FFT.
   The map is stored at four cell sizes (8, 16, 32, 64 m), and the altitude decides which one is used. A small learned transform ("Tungsten")
   brings thermal features closer to satellite features.
3. **Re-rank.** Two descriptors of structure, CFOG and MIND, compare edges and shapes. They do not care whether something is bright or dark.
4. **Verify.** XoFTR matches points between the image and the map at up to 15 candidates, and MAGSAC++ removes wrong matches. The search stops
   at the first candidate with at least 40 good matches.
5. **Refine.** PnP with terrain heights (Copernicus GLO-30) gives the position of the drone. Three more steps check and improve it.
6. **Decide.** A calibrated gate estimates the risk of a large error and answers only when the expected score is positive.

There are few real thermal images to train on, so `geoloc/synth` renders synthetic ones over the satellite map, with the real lens model, terrain,
sensor noise and clouds. The answer gate is trained only on these. When a new map arrives, the same tool adapts the system to it.

## Results

Jetson Orin NX 16 GB at 15 W, 500 real images from the Pokhran area, 100 m to 2 km above the ground:

| Altitude | Images | Answered | Wrong | Median error | Score |
|---|---|---|---|---|---|
| 100 - 600 m | 193 | 193 | 0 | 5.6 m | 93.4 % |
| 600 - 1000 m | 116 | 116 | 0 | 5.3 m | 99.0 % |
| 1000 - 1500 m | 104 | 102 | 0 | 8.9 m | 95.0 % |
| 1500 - 2000 m | 55 | 52 | 0 | 12.2 m | 88.9 % |
| 2000 m and above | 32 | 30 | 0 | 20.5 m | 86.6 % |
| **All** | **500** | **493** | **0** | **6.8 m** | **94.1 %** |

Label: *fitted on evaluation frames*. Some settings were chosen on images of this set, so expect lower scores in a new area.
Runs of earlier versions on other hardware are in [`results/runs`](results/runs), one row per run, with the same label.

## Speed on the Jetson

| | First version on the Orin NX | Final |
|---|---|---|
| Mean time per image | 16.1 s | **8.1 s** |
| Slowest image | 100.7 s | **28.7 s** |
| Images over 30 s | 20 of 500 | **0** |

What helped most:

- DINOv2 and XoFTR run as FP16 TensorRT engines that share one work buffer: 1.1 GB instead of 3.2 GB
- the area around all candidates is read from the map once, instead of 200 separate reads
- only the image cells with real pixels go through DINOv2, and very large views are cropped
- the matcher runs only in the polarity (hot = bright or dark) that the coarse search has already found
- deadlines stop new work early enough that no image runs past the limit
- on a 100 x 100 km map only the coarsest level stays in memory, which leaves 4.1 GB free

## Repository

| Folder | What is in it |
|---|---|
| `geoloc/coarse`, `verify`, `geometry`, `confidence`, `decide` | the steps above |
| `geoloc/accel`, `geoloc/serve` | TensorRT engines, the serving process, deadlines |
| `geoloc/preprocess`, `geoloc/offline` | satellite scenes to map and feature grids |
| `geoloc/synth` | synthetic thermal images |
| `bench` | benchmark: scoring, tables, results app |
| `configs`, `experiments` | settings; the final one is [`experiments/rudra_v7.yaml`](experiments/rudra_v7.yaml) |
| `submission` | container images for the Jetson and for a GPU server |
| `scripts`, `tests` | tools and tests |

More detail: [docs/RUDRA_PIPELINE.md](docs/RUDRA_PIPELINE.md) follows one image through every step (written for version 1, the differences are
noted at its top), and every folder in `geoloc/` has its own README.

## Setup

Needs Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --inexact        # Python 3.10, PyTorch 2.8, TensorRT 10.3
uv run pytest            # tests
uv run bench run experiments/rudra_v7.yaml --frames all --smoke     # 20 images
uv run bench ui          # results app
```

**Not included:** ideaForge's images and maps, files made from them, the model weights and the built TensorRT engines. Without them the
full pipeline and some of the tests do not run.

## Third-party code

`geoloc/verify/xoftr_net.py` is adapted from [XoFTR](https://github.com/OnderT/XoFTR) (Apache-2.0).
