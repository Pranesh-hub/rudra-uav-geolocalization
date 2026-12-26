"""Guards on what is frozen and shipped: time limits, the serve config values, the image environment, the models folder layout, the offline rule.
A failing test here is not a bug report, it is a prompt: either the change was unintended, or update the PINNED table below (and say why in the commit).
The `release` tests compare the shipped package with the working tree and need `scripts/build_submission.py build` to have been run after the last edit."""
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from geoloc.serve import server as S
from conftest import ROOT

def _shipped_config():
    """The serve config that ships (code/config.yaml): configs/serve/r3.yaml + the final experiment's changes (scripts/build_submission.ship_config)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_submission_su", ROOT / "scripts" / "build_submission.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    return yaml.safe_load(bs.ship_config())


CFG = _shipped_config()                                  # rudra_v7 on final_submission (the branch of origin pinned configs/serve/r4_final2.yaml)
DOCKERFILE = ROOT / "configs/serve/image/Dockerfile"

STARTUP_LIMIT_S = 600.0                                 # the harness's default start-up limit (READY must arrive within it)
SPEC_LIMIT_S = 30.0                                     # the harness's per-image limit

# ---- PINNED: the frozen configuration (dotted path in the shipped config -> value) -----------------------------------------------------
PINNED = {
    "serve.per_candidate_s": 2.5, "serve.trt_build_timeout_s": 240, "serve.xoftr_build_timeout_s": 300, "serve.camera_f_scale": 0.985,
    "verify.early_exit_inliers": 40, "verify.stop_if_verified_margin_s": 6.0, "verify.top_k": 15,
    "verify.consensus.max_elapsed_s": 18.0, "verify.consensus.passes": 3, "verify.engine": "trt", "features.engine": "trt",
    "coarse.nms.top_k": 40, "coarse.query.max_cells": 95,
    "coarse.high_alt.centre": "footprint", "coarse.high_alt.above_m": 1000, "coarse.high_alt.max_batch": 4,
    "coarse.low_alt.below_m": 1000, "coarse.low_alt.fill": "attnmask", "coarse.low_alt.polarity": "normal",
    "decide.va_gate.enabled": True, "decide.va_gate.file": "gate_v7.joblib", "decide.va_gate.on_load_error": "base_gate", "decide.gate2.enabled": False,
    "geometry.dem_scope": "pnp",                       # geometry.dem itself is dropped at ship time: code/preprocess builds the DEM (preprocess.dem)
}
PINNED_ENV = {                                          # UAVLOC_* switches of the shipped path (geoloc/serve/profile.py; the image sets none): exactly these
    "UAVLOC_PACKED": "1", "UAVLOC_RERANK_REGION": "1", "UAVLOC_RERANK_REGION_MIN_POOL": "100", "UAVLOC_GDAL_THREADS": "4", "UAVLOC_FRAME_PF": "1",
    "UAVLOC_GPUCELLS": "1", "UAVLOC_PREAD_THREADS": "4", "UAVLOC_RERANK_REGION_READ": "1", "UAVLOC_RERANK_READ_THREADS": "4", "UAVLOC_NORM_POOL": "1",
    "UAVLOC_KEEPHOT": "1", "UAVLOC_FASTGATE": "1", "UAVLOC_STATS_CACHE": "1",
}


def dig(d, path):
    for k in path.split("."):
        d = d[k]
    return d


# ---- time limits ------------------------------------------------------------------------------------------------------------------

def test_shipped_deadlines():
    assert (S.SOFT_S, S.HARD_S, S.SPEC_LIMIT_S) == (29.0, 27.5, 30.0)


def test_deadline_ordering_and_margin_to_the_spec_limit():
    assert 0 < S.HARD_S < S.SOFT_S < S.SPEC_LIMIT_S == SPEC_LIMIT_S
    assert S.SPEC_LIMIT_S - S.HARD_S >= 2.0, "less than 2 s between the hard stop and the 30 s limit for the write, the sync guard and the pipe"


def test_engine_build_limits_fit_inside_the_startup_limit():
    s = CFG["serve"]
    assert s["trt_build_timeout_s"] < s["xoftr_build_timeout_s"] < STARTUP_LIMIT_S
    assert s["trt_build_timeout_s"] + s["xoftr_build_timeout_s"] <= STARTUP_LIMIT_S - 60, "encoder + XoFTR build limits leave under 60 s of the start-up limit"


def test_the_consensus_cap_and_stop_margin_leave_room_before_the_soft_limit():
    v = CFG["verify"]
    assert v["consensus"]["max_elapsed_s"] < S.SOFT_S and v["stop_if_verified_margin_s"] < S.SOFT_S


# ---- the pinned serve configuration -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path,value", sorted(PINNED.items()))
def test_pinned_config_value(path, value):
    assert dig(CFG, path) == value, f"{path} changed: update PINNED in this file if it is intended"


def test_no_other_setting_in_the_serve_and_verify_sections_was_added_or_dropped_silently():
    keys = {"serve": set(CFG["serve"]), "verify": set(CFG["verify"])}
    pinned_keys = {p.split(".")[0] + "." + p.split(".")[1] for p in PINNED if p.split(".")[0] in keys}
    assert all(k.split(".")[1] in keys[k.split(".")[0]] for k in pinned_keys)


@pytest.mark.release
def test_the_shipped_config_is_the_frozen_config():
    shipped = yaml.safe_load(open(ROOT / "submission/code/config.yaml"))
    assert shipped == CFG, "submission/code/config.yaml differs from the shipped config: rebuild with scripts/build_submission.py"


# ---- the image environment --------------------------------------------------------------------------------------------------------

def _uavloc_env():
    txt = DOCKERFILE.read_text().replace("\\\n", " ")
    env = {}
    for m in re.finditer(r"^ENV\s+(.*)$", txt, re.M):
        for k, v in re.findall(r"(\S+?)=(\S+)", m.group(1)):
            env[k] = v
    return env


def test_the_image_sets_no_uavloc_variable():
    """Our image holds only the environment: the switches are set by code/run and code/preprocess (geoloc/serve/profile.py)."""
    got = {k: v for k, v in _uavloc_env().items() if k.startswith("UAVLOC_")}
    assert not got, f"the image sets {got}: put switches in geoloc/serve/profile.py instead"


def test_the_profile_sets_exactly_the_pinned_switches():
    from geoloc.serve import profile as P
    assert P.wanted() == PINNED_ENV, f"profile differs: extra {set(P.wanted()) - set(PINNED_ENV)}, missing {set(PINNED_ENV) - set(P.wanted())}"


KNOWN_SWITCHES = {"UAVLOC_SOFT_S", "UAVLOC_HARD_S", "UAVLOC_SYNC_GUARD", "UAVLOC_TRT_SHARE", "UAVLOC_LANES", "UAVLOC_RELEASE_MEM", "UAVLOC_DATA", "UAVLOC_NVTX",
                  "UAVLOC_BALLAST_GB", "UAVLOC_EVICT", "UAVLOC_TIMING_CACHE_OUT", "UAVLOC_TRT_STRICT",
                  # 2026-12-04: off by default (FASTGATE and STATS_CACHE are in PINNED_ENV: profile.py sets them)
                  # (PROFILE=off turns the profile off; GCFREEZE / GCLOG: no gain; PNP_JAC / PNP_JAC_SOLVE: moved positions by metres, rejected; PREFLIGHT=0 skips the start-up check)
                  "UAVLOC_PROFILE", "UAVLOC_GCFREEZE", "UAVLOC_GCLOG", "UAVLOC_PNP_JAC", "UAVLOC_PNP_JAC_SOLVE", "UAVLOC_PREFLIGHT"}     # off by default or set by profile.py; never set in the image


@pytest.mark.parametrize("var", sorted(KNOWN_SWITCHES))
def test_measurement_and_debug_switches_are_not_set_in_the_image(var):
    assert var not in _uavloc_env()


def test_the_image_is_offline_and_unbuffered():
    env = _uavloc_env()
    assert env.get("HF_HUB_OFFLINE") == "1" and env.get("TRANSFORMERS_OFFLINE") == "1" and env.get("PYTHONUNBUFFERED") == "1"


def test_every_uavloc_variable_the_code_reads_is_either_pinned_or_a_known_switch():
    known_switches = KNOWN_SWITCHES
    used = set()
    for p in (ROOT / "geoloc/serve").rglob("*.py"):
        used |= set(re.findall(r"UAVLOC_[A-Z0-9_]+", p.read_text()))
    unknown = used - set(PINNED_ENV) - known_switches
    assert not unknown, f"new serve-path switches {sorted(unknown)}: decide whether the image sets them, then add them to PINNED_ENV or known_switches"


@pytest.mark.release
def test_the_shipped_dockerfile_is_the_working_one():
    assert (ROOT / "submission/image/Dockerfile").read_text() == DOCKERFILE.read_text()


# ---- the shipped code equals the working tree -------------------------------------------------------------------------------------

@pytest.mark.release
@pytest.mark.parametrize("rel", ["geoloc/serve/server.py", "geoloc/accel/trt_shared.py", "geoloc/accel/trt_xoftr.py", "geoloc/accel/trt_dinov2.py",
                                 "geoloc/verify/budget.py", "geoloc/serve/locator.py", "geoloc/serve/row.py", "geoloc/serve/memory.py"])
def test_the_shipped_serve_code_is_the_working_code(rel):
    a, b = ROOT / "submission/code" / rel, ROOT / rel
    assert a.exists(), f"{rel} missing from submission/code"
    assert a.read_bytes() == b.read_bytes(), f"submission/code/{rel} is stale: run scripts/build_submission.py build"


# ---- the models folder (plans need their sidecar) ---------------------------------------------------------------------------------

def _models_dir():
    for c in (os.environ.get("UAVLOC_TEST_MODELS"), ROOT.parent / "models_plans", ROOT / "submission/models"):
        if c and (Path(c) / "engines").is_dir():
            return Path(c)
    return None


needs_models = pytest.mark.needs_models
MD = _models_dir()


@needs_models
@pytest.mark.skipif(MD is None, reason="no models folder with engines/ (set UAVLOC_TEST_MODELS)")
def test_every_plan_has_a_sidecar_and_every_sidecar_a_plan():
    """A plan without its .json is silently ignored and the part runs on PyTorch (the 'READY in 52 s' fault of the first plans test)."""
    plans = {p.stem for p in (MD / "engines").glob("*.plan")}
    sides = {p.stem for p in (MD / "engines").glob("*.json")}
    assert plans, "engines/ holds no plan"
    assert plans == sides, f"plans without sidecar: {sorted(plans - sides)}; sidecars without plan: {sorted(sides - plans)}"


@needs_models
@pytest.mark.skipif(MD is None, reason="no models folder with engines/")
def test_sidecars_are_valid_and_match_the_images_tensorrt_version():
    ver = re.search(r"^TENSORRT_VERSION=(\S+)", (ROOT / "team_kit_endterm/base/versions.env").read_text(), re.M)
    for js in (MD / "engines").glob("*.json"):
        meta = json.loads(js.read_text())
        assert {"profile", "fp16", "tensorrt", "onnx"} <= set(meta), f"{js.name}: keys {sorted(meta)}"
        assert meta["fp16"] is True and isinstance(meta["profile"], dict) and meta["profile"]
        if ver:
            assert meta["tensorrt"].split(".")[:3] == ver.group(1).split(".")[:3], f"{js.name}: built with TensorRT {meta['tensorrt']}, image has {ver.group(1)}"


@needs_models
@pytest.mark.skipif(MD is None, reason="no models folder with engines/")
def test_each_engine_family_the_server_loads_has_a_plan():
    names = [p.name for p in (MD / "engines").glob("*.plan")]
    for fam in ("dinov2_", "xoftr_backbone_", "xoftr_coarse_", "xoftr_fine_"):
        assert any(n.startswith(fam) for n in names), f"no {fam}*.plan: that part would be BUILT at start-up (about 2-3 minutes each on the 15 W Orin)"


@needs_models
@pytest.mark.skipif(MD is None, reason="no models folder")
def test_the_models_the_server_needs_are_present():
    for f in ("gate.joblib", "gate_v7.joblib", "dinov2_blocks.onnx", "xoftr.ckpt", "xoftr_backbone.onnx", "xoftr_coarse.onnx", "xoftr_fine.onnx", "dem/glo30.tif",
              "lwir_gen/rgb2lwir_r7_fp32.pt", "synth_style/d1/donors.npz", "synth_style/d1/layers.npz"):   # the last three: code/preprocess
        assert (MD / f).exists(), f"{f} missing from the models folder"
    assert (MD / "query_transform").is_dir()


# ---- offline, and what the serve path may import ----------------------------------------------------------------------------------

def test_the_serve_path_imports_no_network_client():
    bad = re.compile(r"^\s*(import|from)\s+(requests|urllib\.request|http\.client|httpx|aiohttp|huggingface_hub|socket)\b", re.M)
    hits = [str(p.relative_to(ROOT)) for d in ("geoloc/serve", "geoloc/accel") for p in (ROOT / d).rglob("*.py") if bad.search(p.read_text())]
    assert hits == [], f"network imports in {hits}: the container runs with --network none"


@pytest.mark.subproc
def test_importing_the_server_does_not_pull_in_forbidden_or_heavy_modules():
    code = "import sys; import geoloc.serve.server; print(sorted(m for m in ('kornia','lightglue','matplotlib','streamlit','pytest','torch') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120)
    assert out.returncode == 0, out.stderr[-400:]
    got = eval(out.stdout.strip().splitlines()[-1])
    assert not set(got) & {"kornia", "lightglue", "matplotlib", "streamlit", "pytest"}, got


def test_the_serve_path_never_reads_a_truth_column():
    """Defence in depth: the loader parses the row; no serve module may name the ground-truth columns of the dev data."""
    for p in (ROOT / "geoloc/serve").rglob("*.py"):
        t = p.read_text()
        for m in re.finditer(r"""row\[["'](lat|lon|latitude|longitude|true_lat|true_lon)["']\]""", t):
            pytest.fail(f"{p.name} reads row[{m.group(1)!r}]: the truth must not reach the pipeline")
