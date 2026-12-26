# Pre-built TensorRT plans for the Jetson Orin NX (TensorRT 10.3.0)

The plans are in `submission/engines_jetson/` (tracked in git; this note is kept out of that folder so it holds only the plans).

Shipped as `models/engines/` by `scripts/assemble_models.py` (the code looks for `models/engines/<part>_<key>.plan`, `geoloc/serve/engine.py`).
Used on the Jetson only. The x86 GPU-server image builds its own engines at start-up.

| plan | part |
|---|---|
| `dinov2_c05895fd52cd.plan` | DINOv2 ViT-S/14-reg query encoder (fp16) |
| `xoftr_backbone_a246f5ba7f77.plan` | XoFTR backbone (fp16, hw 64/416/1024) |
| `xoftr_coarse_8a22446a01bf.plan` | XoFTR coarse (fp16, seq 64/1024/16384) |
| `xoftr_fine_6808e83f43cf.plan` | XoFTR fine (fp16, m 1/512/2048) |

The 12-character key in each name is a hash of the ONNX content, the TensorRT version, the GPU name, the precision, the workspace setting and the profile.
A plan is used only when the running code computes the same key (TensorRT 10.3.0, GPU `Orin`, `models/*.onnx` with the sha256 prefixes pinned in
`scripts/assemble_models.py`, `verify.xoftr_trt.profile` of `experiments/rudra_v7.yaml`). Any other value gives another key: the plan is then ignored and the
engine is built at start-up as before (with TensorRT 10.3.0 on a Jetson that build can fail with "Device memory is insufficient to use tactic" and the part then runs in PyTorch).

Built on an Orin NX 16 GB (L4T R36.5.0) with TensorRT 10.3.0 inside `uavloc:arm64` (the image of `submission/image/`); the end-term unit has L4T R36.4.4,
which is not part of the key. Checked: the key computed by this branch's code for each plan equals its file name; a container run of the kit with these plans
loaded 4 of 4 plans, 0 builds, 0 fallbacks, READY after 35 s, and its 100 development-frame answers equal those of an earlier run (98 of 98 positions, 0.000 m).
`SHA256SUMS` lists the plan checksums (also pinned in `scripts/assemble_models.py`).
