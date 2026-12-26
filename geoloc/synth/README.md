# `geoloc/synth`: synthetic thermal frames over the map

Renders thermal-looking frames over the Pokhran map through the real camera, with exact ground truth. These frames are the only
training data of the V7 gate (`syn_hw1x`, 2000 frames) and the data the re-rank alphas and the high-altitude NMS were chosen on. No real
Pokhran frame is used for fitting.

Flow (`scripts/synth_engine.py`, config `configs/synth/engine.yaml`): draw a pose over the map with a geographic split → ray-cast the PAN
map through the real camera over the DEM → pseudo-LWIR generator → sensor stage → tar shards. `scripts/synth_frames_from_map.py` turns the
shards into a kit (metadata CSV + frames) that `bench run` serves like the real set (`configs/datasets/syn_hw1x.yaml`).

| file | what it does |
|---|---|
| `engine.py` | the engine: poses, rendering, generator, sensor stage, the search-area crop, dense correspondences, shard writing |
| `render.py` | ray-cast rendering of a frame from a map over a DEM with the official attitude and the real lens distortion; exact frame → ground points |
| `lwir_gen/` | the RGB / PAN → pseudo-LWIR generator (U-Net with a frozen DINOv2 at the bottleneck), inference only; day / night condition |
| `sensor_stage.py` | 8-bit pseudo-LWIR → a 16-bit frame like the payload's: polarity, blur, vignette, low-frequency non-uniformity, column / row stripes, noise, real count levels (every parameter drawn and recorded) |
| `thermal_map.py` | a second appearance source: a pre-generated thermal raster sampled through the same camera instead of running the generator per frame |
| `heldout.py` | the fixed real held-out frames the engine keeps away from (never trained on, never near a training sample) |
