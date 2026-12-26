# `geoloc/io`: frames in, answers out

| file | what it does | in rudra_v1 |
|---|---|---|
| `frame_prep.py` | one raw 16-bit thermal frame → the 8-bit undistorted frames the pipeline reads: a 1–99 % percentile stretch (coarse) and min-max + CLAHE (fine). Every statistic comes from that one frame. Pure numpy + OpenCV, so the serve path needs no pandas or rasterio here. | every frame (`serve/locator.py`) |
| `uav_visloc.py` | UAV-VisLoc file layout (`list_sites`, `map_files`, `drone_image_path`) and photo helpers; `pipeline.py` uses its image decode (`read_drone_image`, `decode_reduction`) and `texture_score` (a photo texture signal for the gate) | decode + texture only |

The kit's metadata row is parsed by `geoloc/serve/row.py`, not here.
