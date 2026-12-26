#!/usr/bin/env bash
# Run the serve unit tests (tests/serve_unit). Tiers: fast (default) | all | gpu | release | full | serve.  Extra arguments go to pytest.
#   bash scripts/run_unit_tests.sh                 fast: no GPU, no models, no subprocess, no fuzz
#   bash scripts/run_unit_tests.sh all             + slow fuzz and subprocess tests
#   bash scripts/run_unit_tests.sh gpu             the GPU tier (needs CUDA, run when the GPU is idle)
#   bash scripts/run_unit_tests.sh release         shipped package == working tree, models folder layout (UAVLOC_TEST_MODELS=<dir> to point at another models folder)
#   bash scripts/run_unit_tests.sh full            everything
#   bash scripts/run_unit_tests.sh serve           also the older serve tests under tests/
set -u
cd "$(dirname "$0")/.."
tier="${1:-fast}"; [ $# -gt 0 ] && shift
PY="${PYTHON:-}"
if [ -z "$PY" ]; then for c in ../.venv/bin/python .venv/bin/python python3; do command -v "$c" >/dev/null 2>&1 && { PY="$c"; break; }; done; fi
if ! "$PY" -c "import pytest" >/dev/null 2>&1; then export PYTHONPATH="${PYTHONPATH:-}:$HOME/pytest_lib"; fi
"$PY" -c "import pytest" >/dev/null 2>&1 || { echo "pytest not found: $PY -m pip install --target ~/pytest_lib pytest"; exit 2; }
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
common=(-p no:cacheprovider -W ignore -q -rxs)
case "$tier" in
  fast)    export CUDA_VISIBLE_DEVICES=""; exec "$PY" -m pytest tests/serve_unit "${common[@]}" -m "not gpu and not slow and not subproc and not release and not needs_models" "$@" ;;
  all)     export CUDA_VISIBLE_DEVICES=""; exec "$PY" -m pytest tests/serve_unit "${common[@]}" -m "not gpu and not release and not needs_models" "$@" ;;
  gpu)     exec "$PY" -m pytest tests/serve_unit/test_gpu_tier.py "${common[@]}" -m gpu "$@" ;;
  release) export CUDA_VISIBLE_DEVICES=""; exec "$PY" -m pytest tests/serve_unit "${common[@]}" -m "release or needs_models" "$@" ;;
  full)    exec "$PY" -m pytest tests/serve_unit "${common[@]}" "$@" ;;
  serve)   export CUDA_VISIBLE_DEVICES=""; exec "$PY" -m pytest tests/serve_unit tests/test_serve_*.py tests/test_engine_key.py tests/test_trt_fallback_report.py tests/test_submission_manifest.py "${common[@]}" -m "not gpu" "$@" ;;
  *) echo "unknown tier '$tier' (fast | all | gpu | release | full | serve)"; exit 2 ;;
esac
