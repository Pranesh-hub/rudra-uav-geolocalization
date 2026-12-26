"""geoloc.serve.profile: the shipped serve path sets its optimisation switches itself (the evaluation passes no UAVLOC_* variables)."""
import io
import re
from pathlib import Path

import pytest

from geoloc.serve import profile as P
from geoloc.serve import switches as SW

ROOT = Path(__file__).resolve().parents[2]
ATTN = {"features": {"engine": "trt"}, "coarse": {"query": {"fill": "attnmask"}, "low_alt": {"fill": "attnmask"}}}


def test_apply_sets_every_base_switch_on_an_empty_environment():
    env = {}
    done = P.apply(env, io.StringIO())
    assert set(done) == set(P.wanted()) and env == P.wanted()
    assert env["UAVLOC_PACKED"] == "1"


def test_apply_never_overrides_a_value_that_is_already_set():
    env = {"UAVLOC_GPUCELLS": "0", "UAVLOC_PREAD_THREADS": "1"}
    done = P.apply(env, io.StringIO())
    assert env["UAVLOC_GPUCELLS"] == "0" and env["UAVLOC_PREAD_THREADS"] == "1"
    assert "UAVLOC_GPUCELLS" not in done and "UAVLOC_PREAD_THREADS" not in done and "UAVLOC_PACKED" in done


def test_profile_off_applies_nothing():
    env = {"UAVLOC_PROFILE": "off"}
    assert P.apply(env, io.StringIO()) == {} and list(env) == ["UAVLOC_PROFILE"]


def test_addon_only_when_switched_on(monkeypatch):
    monkeypatch.setattr(P, "ADDON_ON", False)
    assert not set(P.ADDON) & set(P.wanted())
    monkeypatch.setattr(P, "ADDON_ON", True)
    assert set(P.ADDON) <= set(P.wanted())
    env = {}
    P.apply(env, io.StringIO())
    assert env["UAVLOC_FASTGATE"] == "1" and env["UAVLOC_STATS_CACHE"] == "1"


def test_gc_freeze_and_pnp_jacobians_stay_out():
    names = set(P.BASE) | set(P.ADDON)
    assert not names & {"UAVLOC_GCFREEZE", "UAVLOC_PNP_JAC", "UAVLOC_PNP_JAC_SOLVE", "UAVLOC_PREFLIGHT", "UAVLOC_PROFILE"}


def test_the_attnmask_config_starts_with_the_profile_and_stops_without_it():
    env = {}
    with pytest.raises(ValueError):
        SW.check_switches(ATTN, env)
    P.apply(env, io.StringIO())
    SW.check_switches(ATTN, env)


def test_every_switch_name_is_read_somewhere_in_the_code():
    """Guard against a renamed or misspelled variable (a switch that nothing reads would silently do nothing)."""
    src = "\n".join(p.read_text(errors="ignore") for p in (ROOT / "geoloc").rglob("*.py") if p.name != "profile.py")
    missing = [k for k in {**P.BASE, **P.ADDON} if not re.search(re.escape(k) + r"\b", src)]
    assert not missing, missing


def test_values_are_strings():
    assert all(isinstance(v, str) for v in {**P.BASE, **P.ADDON}.values())


def test_entry_script_applies_the_profile_before_the_server_import():
    run = ROOT / "configs" / "serve" / "run"
    if not run.exists():
        pytest.skip("configs/serve/run is not in this copy")
    s = run.read_text()
    assert "profile" in s and s.index("profile") < s.index("from geoloc.serve.server import")


def test_build_script_ships_every_geoloc_module_the_entry_script_imports():
    """The built submission follows imports from build_submission.ENTRIES only; configs/serve/run is copied as it is, so a geoloc module that it imports must be an entry
    (profile.py was missing from the first rebuild: the container would have stopped at the import)."""
    run, build = ROOT / "configs" / "serve" / "run", ROOT / "scripts" / "build_submission.py"
    if not (run.exists() and build.exists()):
        pytest.skip("the entry script or the build script is not in this copy")
    entries = re.search(r"ENTRIES = \[(.*?)\]", build.read_text(), re.S).group(1)
    text = run.read_text()
    pairs = set(re.findall(r"^from (geoloc[\w.]*) import (\w+)", text, re.M)) | {(m, "") for m in re.findall(r"^import (geoloc[\w.]*)", text, re.M)}
    for mod, name in pairs:
        assert f'"{mod}"' in entries or (name and f'"{mod}.{name}"' in entries), f"{mod}.{name} is imported by configs/serve/run but is not in build_submission.ENTRIES"
