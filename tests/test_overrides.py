"""Inline config overrides (`-c key=value`): parsing, validation against the config, naming."""

import pytest

from base_config import base_config
from geoloc.eval.overrides import ENUMS, OverrideError, apply_overrides, parse_spec


@pytest.fixture(scope="module")
def cfg():
    return base_config()


@pytest.mark.parametrize("spec,expected", [
    ("coarse.search.backend=fft", ("coarse.search.backend", "fft")),
    ("verify.top_k=3", ("verify.top_k", 3)),
    ("coarse.query.m2_lambda=0.25", ("coarse.query.m2_lambda", 0.25)),
    ("coarse.query.stats_eps=1e-3", ("coarse.query.stats_eps", 0.001)),        # YAML 1.1 would say text
    ("coarse.cropTTA.enabled=true", ("coarse.cropTTA.enabled", True)),
    ("coarse.cropTTA.enabled=False", ("coarse.cropTTA.enabled", False)),
    ("coarse.levels_m=[8, 16]", ("coarse.levels_m", [8, 16])),
    ("coarse.query.m2_dims=null", ("coarse.query.m2_dims", None)),
    ("coarse.query.m2_dims=", ("coarse.query.m2_dims", None)),
    ("coarse.rotation={max_deg: 2, step_deg: 2}", ("coarse.rotation", {"max_deg": 2, "step_deg": 2})),
    (" verify.contrast = clahe ", ("verify.contrast", "clahe")),
])
def test_parse_spec_types(spec, expected):
    assert parse_spec(spec) == expected


@pytest.mark.parametrize("bad", ["coarse.search.backend", "=fft", "coarse..backend=fft", "coarse.a b=1",
                                 "1coarse=2", "coarse.levels_m=[8,"])
def test_parse_spec_rejects(bad):
    with pytest.raises(OverrideError):
        parse_spec(bad)


def test_apply_sets_nested_keys_without_touching_the_input(cfg):
    out, applied = apply_overrides(cfg, ["coarse.search.backend=fft", "features.engine=trt", "verify.top_k=3"])
    assert out["coarse"]["search"]["backend"] == "fft" and out["features"]["engine"] == "trt"
    assert out["verify"]["top_k"] == 3
    assert cfg["coarse"]["search"]["backend"] == "conv" and cfg["verify"]["top_k"] != 3     # input intact
    assert applied == [("coarse.search.backend", "fft"), ("features.engine", "trt"), ("verify.top_k", 3)]
    out["coarse"]["levels_m"].append(99)                                                     # deep copy
    assert 99 not in cfg["coarse"]["levels_m"]


def test_a_section_value_is_applied_key_by_key_and_validated(cfg):
    out, applied = apply_overrides(cfg, ["coarse.rotation={max_deg: 2, step_deg: 2}"])
    assert out["coarse"]["rotation"] == {"max_deg": 2, "step_deg": 2}
    assert [k for k, _ in applied] == ["coarse.rotation.max_deg", "coarse.rotation.step_deg"]
    with pytest.raises(OverrideError, match="unknown config key 'coarse.rotation.step'"):
        apply_overrides(cfg, ["coarse.rotation={step: 2}"])


def test_unknown_key_is_an_error_with_the_closest_keys(cfg):
    with pytest.raises(OverrideError) as e:
        apply_overrides(cfg, ["coarse.search.backen=fft"])
    msg = str(e.value)
    assert "unknown config key 'coarse.search.backen'" in msg and "coarse.search.backend" in msg
    with pytest.raises(OverrideError, match="closest valid keys: .*features.engine"):
        apply_overrides(cfg, ["feature.engine=trt"])
    with pytest.raises(OverrideError, match="unknown config key 'nonsense'"):
        apply_overrides(cfg, ["nonsense=1"])
    with pytest.raises(OverrideError, match="is a value, not a section"):
        apply_overrides(cfg, ["coarse.cell_m.x=1"])


def test_enum_like_keys_are_checked(cfg):
    with pytest.raises(OverrideError, match=r"'fast' is not valid; use one of conv \| fft"):
        apply_overrides(cfg, ["coarse.search.backend=fast"])
    with pytest.raises(OverrideError, match=r"torch \| trt"):
        apply_overrides(cfg, ["features.engine=onnx"])
    with pytest.raises(OverrideError, match="verify.matcher"):
        apply_overrides(cfg, ["verify.matcher=nope"])
    with pytest.raises(OverrideError, match="coarse.query.stats"):
        apply_overrides(cfg, ["coarse.query.stats=m3"])
    out, _ = apply_overrides(cfg, ["coarse.cropTTA.layouts=[corners, centre]"])      # each item checked
    assert out["coarse"]["cropTTA"]["layouts"] == ["corners", "centre"]
    with pytest.raises(OverrideError, match="'diagonal'"):
        apply_overrides(cfg, ["coarse.cropTTA.layouts=[corners, diagonal]"])
    assert "coarse.search.backend" in ENUMS and "features.engine" in ENUMS


def test_types_must_match_the_current_value(cfg):
    with pytest.raises(OverrideError, match="expected int .* got str 'abc'"):
        apply_overrides(cfg, ["verify.top_k=abc"])
    with pytest.raises(OverrideError, match="expected bool .* got int 1"):
        apply_overrides(cfg, ["coarse.search.fp16=1"])
    with pytest.raises(OverrideError, match="expected dict"):
        apply_overrides(cfg, ["coarse.search=3"])
    apply_overrides(cfg, ["coarse.query.m2_dims=64", "verify.rerank_factor=3"])        # int for a float is fine
    apply_overrides(cfg, ["coarse.query.m2_dims=null"])                                # null always allowed


def test_optional_key_that_the_default_config_lacks(cfg):
    assert "frame_method" not in cfg["verify"]
    out, applied = apply_overrides(cfg, ["verify.frame_method=clahe"])
    assert out["verify"]["frame_method"] == "clahe" and applied == [("verify.frame_method", "clahe")]
    with pytest.raises(OverrideError, match="closest valid keys: verify.frame_method"):
        apply_overrides(cfg, ["verify.frame_metho=clahe"])

