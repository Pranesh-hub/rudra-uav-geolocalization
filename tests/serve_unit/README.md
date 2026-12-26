# Serve unit tests (`tests/serve_unit/`)

Tests for the code that runs inside the evaluation container: the protocol loop, the hard timer, the result line, the row parser, the time budget, the shared TensorRT
buffer, determinism, memory housekeeping, and guards on what is frozen and shipped. They need **no models, no map and no GPU** (except the `gpu` tier), so they run in
about a minute on the Jetson or the laptop and can be run after every change.

```
bash scripts/run_unit_tests.sh            # fast tier: everything that needs no GPU, no models, takes seconds
bash scripts/run_unit_tests.sh all        # + slow fuzz tests and the subprocess tests (about 1 minute)
bash scripts/run_unit_tests.sh gpu        # real CUDA memory and streams (run when the GPU is idle)
bash scripts/run_unit_tests.sh release    # the shipped package equals the working tree; models folder layout (plans + sidecars)
bash scripts/run_unit_tests.sh full       # all of the above
bash scripts/run_unit_tests.sh serve      # the older serve tests in tests/ as well (test_serve_*.py, engine key, fallback report, manifest)
```

Extra arguments go to pytest: `bash scripts/run_unit_tests.sh fast -k hard_timeout -x`. pytest is looked up in the venv and then in `~/pytest_lib`
(`python -m pip install --target ~/pytest_lib pytest` installs it outside the run environment).

## What is covered, file by file

| file | what it protects |
|---|---|
| `test_result_format.py` | `fmt_result`: every malformed answer (NaN, inf, None, wrong types, out-of-range, bad status, hostile filenames) gives a well-formed `RESULT` line, never an exception, never a match the harness cannot use |
| `test_serve_loop.py` | one `RESULT` per row in order, whatever the row or the answer function does: CRLF, BOM, blank lines, quoted fields, wrong field counts, 20 exception types, process exits, failing log, broken pipe, flushes, deadlines with a fake clock, real SIGALRM stops (busy loop, sleep, swallowing `except`), timer always disarmed, seeded fuzz |
| `test_sync_guard.py` | the device synchronize after an aborted frame: only after errors/hard timeouts, after the RESULT line, never raises, never delays the answer, off switch, `_device_sync` itself |
| `test_trt_shared.py` | the one shared activation buffer: growth re-points every context, failure paths, `UAVLOC_TRT_SHARE=0`, old TensorRT fallback, lanes (`par_run` ordering, concurrency cap, exception rules, `no_par`), and **static guards**: contexts only from `trt_shared`, every engine call chained by stream waits |
| `test_budget_trace.py` | soft budget (inclusive deadline, p90 of this image only), trace rendering, fallback bookkeeping, `stage()` under exceptions and hard timeouts, gc hook, `memory()` never raising |
| `test_row_parsing.py` | metadata row to pipeline inputs: each required column missing/garbage/NaN/inf, focal checks, optional columns, the truth never reaching the pipeline, scale, camera model, conventions, wrapping |
| `test_determinism_memory_keephot.py` | reseed repeats every generator and is independent of the previous image; thread pinning; `release()` never raises and swallows only a `HardTimeout`; keep-hot regions, resident-only touching, thread stops on error |
| `test_entrypoint_process.py` | the real `serve` entry point in a subprocess with a fake answer: stdout is exactly `READY` + `RESULT` lines while the answer prints and writes to fd 1; hang cut at the hard limit; failed start-up; wrong arguments |
| `test_frozen_config_and_image.py` | time limits and their margins; the pinned serve config (`PINNED`); the exact `UAVLOC_*` environment of the image (`PINNED_ENV`); no debug switches in the image; no network imports; no truth columns read; plans have sidecars (`needs_models`); shipped code equals working code (`release`) |
| `test_gpu_tier.py` | real CUDA: device-wide synchronize covers a side stream, shared buffer is aligned real memory and survives cache release, lanes, no memory growth over aborted frames |

## Findings are `xfail(strict=True)`

A test that documents a real defect is marked `xfail(strict=True)` with a `FINDING` reason. It does not fail the run. When the defect is fixed the test starts to pass,
`strict` turns that into a failure, and you delete the `xfail` mark. List them with `pytest tests/serve_unit -rx -q`.

## When a pin fails

`PINNED`, `PINNED_ENV` and the limits in `test_frozen_config_and_image.py` fail on purpose when the frozen configuration, the image environment or the time limits change.
Either the change was a mistake, or update the table in that file in the same commit and say why.

## Adding a test

Put it next to the module it protects. Use the `loop` fixture (see `conftest.py`) for anything that goes through `serve_loop`; mark slow tests `@pytest.mark.slow`,
GPU tests `@pytest.mark.gpu`, subprocess tests `@pytest.mark.subproc`. Never leave a timer, a signal handler or an environment variable behind: `conftest.py` restores the
signal state and clears the `UAVLOC_*` timing switches around every test.
