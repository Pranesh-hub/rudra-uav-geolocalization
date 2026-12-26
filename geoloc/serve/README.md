# `geoloc/serve`: the competition serve process

`code/run serve` of the container (`configs/serve/run`): one long-lived process that loads everything once, then answers one metadata row
at a time on stdin / stdout. The benchmark (`bench run`) starts exactly this process and feeds it the frames as the kit does, so a bench
number is the number the kit would see.

## One run
1. **Start-up** (`server.startup`): process settings for determinism, the config, the map store (memory-mapped), the query encoder and
   XoFTR (`engine.py`: a prebuilt TensorRT engine, else build with a time limit and a timing cache, check against PyTorch, else PyTorch
   fp16), the base gate `gate.joblib`, the V7 gate `gate_v7.joblib` (`va.py`), one warm-up frame (`warmup.py`); then `READY`.
2. **Per row** (`server.serve_loop` → `Locator.locate`): parse the row, prepare the frames, coarse → verify → precision chain → gate,
   one `RESULT` line. Memory is released after every frame (`memory.py`).

## Rules the server enforces (each has a test in `tests/test_serve_server.py`)
- **stdout discipline**: the protocol writes through a private handle; fd 1 and `sys.stdout` go to stderr before anything is imported.
- **one line per row, always**: any failure (bad row, exception, deadline) gives `no_match`; the process never exits on a bad frame.
- **watchdog**: soft at 29 s (a further verify candidate starts only if its expected time still fits), hard at 29 s (SIGALRM: verify answers
  from the candidates finished so far, elsewhere `no_match`). The kit's limit is 30 s.
- **no cross-frame state**: random generators are reseeded per frame; no timing or other frame's data changes an answer.

## Files

| file | what it does |
|---|---|
| `server.py` | the protocol, start-up, the per-row loop, the watchdog, the STAGES log line per frame |
| `locator.py` | `Locator.locate(row, image_path) -> Answer`: the pipeline for one row (`geoloc.pipeline.Pipeline` driven by the row instead of the benchmark tables) |
| `row.py` | the kit's metadata row → meta Series, camera dict and lens model. Focal × `serve.camera_f_scale` (0.985 in rudra_v1), heading = yaw + 180° − grid convergence, tilt from pitch / roll; `lat` / `lon` set to NaN so no code can read the truth |
| `engine.py` | encoder and matcher engines at start-up, with the fall-backs above |
| `va.py` | the V7 gate during a run (`decide.va_gate`): `E_va = (1 − q) m − 20 q > 0` |
| `gate.py` | the base gate (`ServeGate`: scikit-learn pickle + JSON sidecar, version-checked) and its E > 0 rule; in rudra_v1 logged and the fall-back if V7 fails |
| `overrides.py` | `decide.min_candidates_checked` and `decide.require_verified` after whichever gate decided; refuses `decide.gate2` unless `{enabled: false}` |
| `determinism.py` | environment and torch settings for bit-identical answers, per-frame reseed |
| `memory.py` | frees cached GPU memory after each frame and retries a frame once after a GPU allocation failure (Jetson shared memory) |
| `warmup.py` | one synthetic frame through the whole path before `READY` |
