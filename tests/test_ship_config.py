"""code/config.yaml of the submission = the final experiment's resolved config, with the DEM made by code/preprocess instead of a file path."""

import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_submission_s", ROOT / "scripts" / "build_submission.py")
BS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BS)


def _flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(_flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v})
    return out


def test_shipped_config_is_the_bench_config_of_the_final_experiment_except_the_dem_keys():
    from bench.core.experiment import load_experiment, resolve_config
    shipped = _flat(yaml.safe_load(BS.ship_config()))
    bench = _flat(resolve_config(load_experiment(ROOT / BS.FINAL_EXPERIMENT))[0])
    diff = {k for k in set(shipped) | set(bench) if shipped.get(k) != bench.get(k)}
    unused = lambda k: any(k == u or k.startswith(u + ".") for u in BS.UNUSED_KEYS)          # noqa: E731
    assert {k for k in diff if not k.startswith("preprocess.synth.") and not unused(k)} == {"geometry.dem", "preprocess.dem.margin_m", "preprocess.dem.res_m"}
    assert not any(unused(k) for k in shipped)                                   # the keys no shipped module reads are left out
    ship = yaml.safe_load(BS.ship_config())["preprocess"]                       # code/preprocess also renders the synthetic frames and adapts W + the gate
    assert ship["synth"]["n"] == 2000 and ship["synth"]["generator"] == "r7" and ship["adapt"] == {}
    assert ship["synth"]["sensor_model"] == "realism_final" and ship["synth"]["style"] == "synth_style/d1"   # rudra_v7: the final renderer
    assert shipped["geometry.height"] == "dem_agl" and shipped["geometry.dem_scope"] == "pnp"          # the final config's DEM use is in the shipped file


def test_no_shipped_module_reads_the_unused_keys():
    """Each UNUSED_KEYS leaf name appears nowhere as a quoted string in the modules build_submission ships (so leaving it out changes nothing)."""
    import re
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import import_closure as IC
    seen, _ = IC.closure(BS.ENTRIES)
    text = "\n".join(IC.module_file(m).read_text() for m in seen)
    for key in BS.UNUSED_KEYS:
        leaf = key.rsplit(".", 1)[1]
        assert not re.search(rf"[\"']{leaf}[\"']", text), key


def test_an_experiment_without_dem_ships_without_a_preprocess_dem(tmp_path):
    exp = tmp_path / "e.yaml"
    exp.write_text("name: e\nowner: x\ndataset: d\nframes: all\nchanges: {verify.top_k: 15}\n")
    cfg = yaml.safe_load(BS.ship_config(exp))
    assert not {"dem", "synth", "adapt"} & set(cfg.get("preprocess") or {}) and cfg["verify"]["top_k"] == 15


def test_entry_points_set_the_final_runs_speed_switches():
    """code/run and code/preprocess set the speed switches (geoloc/serve/profile.py: rudra_v6's eleven + rudra_v7's FASTGATE and STATS_CACHE)
    before anything heavy is imported."""
    import os
    import subprocess
    import sys
    want = {"UAVLOC_GPUCELLS": "1", "UAVLOC_PREAD_THREADS": "4", "UAVLOC_RERANK_REGION_READ": "1", "UAVLOC_RERANK_READ_THREADS": "4", "UAVLOC_NORM_POOL": "1",
            "UAVLOC_PACKED": "1", "UAVLOC_RERANK_REGION": "1", "UAVLOC_RERANK_REGION_MIN_POOL": "100", "UAVLOC_GDAL_THREADS": "4", "UAVLOC_FRAME_PF": "1",
            "UAVLOC_KEEPHOT": "1",                                            # the 11 switches of the Jetson image run (rudra_v6)
            "UAVLOC_FASTGATE": "1", "UAVLOC_STATS_CACHE": "1"}                # rudra_v7 (4-Dec optimisation, profile.ADDON)
    for name in ("run", "preprocess"):
        src = (ROOT / "configs/serve" / name).read_text()
        main_import = "from geoloc.serve.server" if name == "run" else "from geoloc.preprocess"
        head = src[:src.index(main_import)]                            # everything before the heavy import (includes profile.apply())
        env = {k: v for k, v in os.environ.items() if k not in want and k != "UAVLOC_PROFILE"}
        env["PYTHONPATH"] = str(ROOT)                                  # in code/ the package sits next to the entry file; here it is the repo root
        code = f"__file__ = {str(ROOT / 'configs/serve' / name)!r}\n" + head + "\nimport json\nprint(json.dumps({k: os.environ.get(k) for k in %r}))" % sorted(want)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
        assert r.returncode == 0, r.stderr
        assert __import__("json").loads(r.stdout) == want, name


def test_va_gate_sidecar_rule(tmp_path):
    """A V7 gate ships only with its fit sidecar: same sha256, the image's scikit-learn, the timing feature dropped, its training sets named."""
    import hashlib
    import json
    g = tmp_path / "gate_v7.joblib"
    g.write_bytes(b"model bytes")
    good = {"variant": "v7", "sha256": hashlib.sha256(b"model bytes").hexdigest(), "scikit_learn": BS.IMAGE_SKLEARN,
            "dropped": ["v_time_chosen_s"], "train_runs": ["syn_hw1x"]}
    assert BS.gate_problems(g) and "no JSON sidecar" in BS.gate_problems(g)[0]
    (tmp_path / "gate_v7.json").write_text(json.dumps(good))
    assert BS.gate_problems(g) == []
    for bad in ({"dropped": []}, {"sha256": "0" * 64}, {"scikit_learn": "1.5.0"}, {"train_runs": []}):
        (tmp_path / "gate_v7.json").write_text(json.dumps({**good, **bad}))
        assert len(BS.gate_problems(g)) == 1, bad


def test_allowlist_applies_to_that_file_and_text_only(tmp_path):
    """An allowlist entry silences one exact match in the one file with that sha256; another file with the same text still fails."""
    import hashlib
    deny = BS.load_denylist(local=None)
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("contact someone@example.org here")
    b.write_text("contact someone@example.org there")
    assert BS.scan_file(a, deny) and BS.scan_file(b, deny)
    allow = {(hashlib.sha256(a.read_bytes()).hexdigest(), "someone@example.org")}
    assert BS.scan_file(a, deny, allow=allow) == []
    assert BS.scan_file(b, deny, allow=allow)
