"""serve uses the W + V7 gate pair fitted on the map (preprocess/adapted/) only when it is complete and accepted; else the shipped pair."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from geoloc.serve import adapted

CFG = {"decide": {"va_gate": {"enabled": True, "file": "gate_v7.joblib", "on_load_error": "base_gate"}}}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _tree(tmp_path, accepted=True, with_gate=True, wrong_sha=False, write_manifest=True):
    paths = SimpleNamespace(models=str(tmp_path / "models"), preprocess=str(tmp_path / "preprocess"))
    root = tmp_path / "preprocess" / "adapted"
    (root / "query_transform").mkdir(parents=True)
    (root / "query_transform" / "all.npz").write_bytes(b"W")
    if with_gate:
        (root / "gate_v7.joblib").write_bytes(b"G")
    if write_manifest:
        files = {"query_transform/all.npz": _sha(b"W" if not wrong_sha else b"other"), "gate_v7.joblib": _sha(b"G")}
        (root / "manifest.json").write_text(json.dumps({"accepted": accepted, "reason": "held-out top-1 fell", "files": files}))
    return paths, root


def test_no_adapted_folder_means_the_shipped_pair(tmp_path):
    paths = SimpleNamespace(models=str(tmp_path / "models"), preprocess=str(tmp_path / "preprocess"))
    r = adapted.resolve(paths, CFG)
    assert r.source == "shipped" and r.transform_dir == str(tmp_path / "models" / "query_transform")
    assert r.gate_path == str(tmp_path / "models" / "gate_v7.joblib")


def test_an_accepted_complete_pair_is_used_together(tmp_path):
    paths, root = _tree(tmp_path)
    r = adapted.resolve(paths, CFG)
    assert r.source == "adapted" and r.transform_dir == str(root / "query_transform") and r.gate_path == str(root / "gate_v7.joblib")


@pytest.mark.parametrize("kw,reason", [({"accepted": False}, "not accepted"), ({"with_gate": False}, "is missing"), ({"wrong_sha": True}, "sha256"),
                                       ({"write_manifest": False}, "no manifest.json")])
def test_anything_short_of_a_complete_accepted_pair_falls_back_to_both_shipped_files(tmp_path, kw, reason):
    paths, _ = _tree(tmp_path, **kw)
    r = adapted.resolve(paths, CFG)
    assert r.source == "shipped" and reason in r.why
    assert r.transform_dir == str(tmp_path / "models" / "query_transform") and r.gate_path == str(tmp_path / "models" / "gate_v7.joblib")   # never one of each


def test_a_changed_file_after_the_manifest_was_written_is_refused(tmp_path):
    paths, root = _tree(tmp_path)
    (root / "gate_v7.joblib").write_bytes(b"tampered")
    assert adapted.resolve(paths, CFG).source == "shipped"


def test_without_a_va_gate_only_the_transform_is_needed(tmp_path):
    paths, root = _tree(tmp_path, with_gate=False)
    (root / "manifest.json").write_text(json.dumps({"accepted": True, "files": {"query_transform/all.npz": _sha(b"W")}}))
    r = adapted.resolve(paths, {"decide": {}})
    assert r.source == "adapted" and r.gate_path is None
