# `geoloc/accel`: TensorRT engines

Makes the two networks of the serve path fast on the GPU without changing what they compute. In rudra_v1 both run on TensorRT
(`features.engine: trt`, `verify.engine: trt`); `geoloc/serve/engine.py` decides at start-up whether an engine is used.

| file | what it does | main entry points |
|---|---|---|
| `trt_dinov2.py` | DINOv2 for the query side. Patch embedding, the shape-dependent position-embedding interpolation and the CLS / register tokens stay in PyTorch; the 12 transformer blocks + final norm run in one TensorRT engine with dynamic batch and sequence length, so one engine serves every canvas size. fp16 inside, float32 in and out. A canvas larger than the engine's profile runs on PyTorch for that call (6 of 500 frames in run 3a2206). | `Dinov2TrtEncoder`, `make_online_encoder`, `export_onnx`, `build_engine` |
| `trt_xoftr.py` | XoFTR split at the two data-dependent places: three engines (backbone, coarse transformer, fine window attention) for the heavy static parts, the data-dependent matching in PyTorch exactly as in `verify/xoftr_net.py`. | `XoftrTrt`, `export_all_onnx`, `build_engine` |
| `trt_shared.py` | one activation buffer for all four engines (they never run at the same time): ~1.1 GB instead of 3.2 GB, which is what lets them fit next to everything else on the Jetson's shared memory. `UAVLOC_TRT_SHARE=0` gives one buffer per engine. | `make_context` |

Building: `scripts/export_dinov2.py` and `scripts/export_xoftr_trt.py` export the ONNX files (and check them against PyTorch);
`scripts/build_models.py` assembles the models folder. Engines are built on the target device, with a timing cache so that two builds
make the same choices.
