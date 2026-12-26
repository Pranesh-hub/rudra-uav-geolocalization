# Running the best pipeline on the GPU server (x86) and on the Jetson

Status 2026-12-04. Source of the rules: the team kit README (Google Drive copy) and interface/SPEC.md draft v2.

**Update 2026-12-05 (final_submission, rudra_v7):** items 1-3 below are done for rudra_v6: the cu128 image was built from the end-term kit
(`team_kit_endterm`) and run with the harness on an AWS RTX PRO 4500 Blackwell (sm_120): preprocess 8451 s / 16.90 GB, READY 128-143 s with all
four TensorRT engines built at start-up, 4716 points / 494 answered / 0 wrong (n=500) (docs/SUBMISSION_BUILD.md). ADDON_ON is True and the gate is
b438b60c in rudra_v7; the PnP Jacobians stay off. The switches are set by code/run and code/preprocess through profile.apply(); the image sets none.

## What the code does by itself
- configs/serve/run calls geoloc.serve.profile.apply() before any heavy import: the ten final2 switches (UAVLOC_PACKED ... UAVLOC_FRAME_PF) are set unless already set
  (UAVLOC_PROFILE=off applies nothing). ADDON (fast gate, stats cache) is off until profile.ADDON_ON = True (after d378_all3 matches d378_ref).
- TensorRT engines are built at start-up under /tmp on whatever GPU it is (geoloc/serve/engine.py keys a plan by ONNX hash, TensorRT version and GPU name; a plan from
  another device is never loaded; a failed build falls back to PyTorch fp16, counted and logged). The Jetson plans in models/engines are NOT valid on x86 and are ignored there.
- check_switches stops the start-up with a clear message if attnmask canvases and the TensorRT encoder are combined without UAVLOC_PACKED=1.

## Not yet done / not tested on x86
1. The x86 image was never built with this code. The kit README now says the x86 twin has CUDA 12.8 (driver >= 570); our submission/image/Dockerfile pins the cu126 wheels of
   the older kit. Get the new base/versions.env and starter/Dockerfile, copy the x86 wheel pins, rebuild with base/build.sh starter-x86.
2. Start-up on x86: the XoFTR and DINOv2 engine builds must finish inside the 10-minute start-up limit; not measured on x86.
3. The accuracy and the switches were validated on the Jetson only; on x86 the answers should equal the Jetson answers up to TensorRT build differences (compare on the dev378 kit).
4. Pending decisions before the freeze: ADDON_ON, the PnP Jacobians (pj*, pjs*, all4, all5), the new gate b438b60c (ng1, ng2, ng378), the focal-scale question.
