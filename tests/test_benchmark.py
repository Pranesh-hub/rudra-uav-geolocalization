"""Standard benchmark helpers (geoloc/eval/benchmark.py): no models, no data files."""

import pandas as pd
import yaml

from geoloc.eval.benchmark import config_hash, deep_merge, load_config, select_set

CFG = {"eval": {"exclude_flags": ["uncalibrated_camera"]},
       "benchmark": {"sets": {"quick": {"split": "dev", "every": 3},
                              "one_site": {"split": "dev", "every": 1, "sites": ["02"]},
                              "tiny": {"split": "dev", "every": 1, "limit": 3}}}}


def meta():
    rows = []
    for site, split in (("01", "dev"), ("02", "dev"), ("03", "test")):
        for k in range(7):
            rows.append({"site": site, "split": split, "filename": f"{site}_{k:04d}.JPG",
                         "flags": "uncalibrated_camera" if (site, k) == ("02", 3) else ""})
    return pd.DataFrame(rows).sample(frac=1, random_state=0)       # unordered on purpose


def test_deep_merge_and_load_config(tmp_path):
    base = {"a": {"b": 1, "c": [1, 2]}, "d": 1}
    out = deep_merge(base, {"a": {"c": [3]}, "e": 2})
    assert out == {"a": {"b": 1, "c": [3]}, "d": 1, "e": 2}
    assert base["a"]["c"] == [1, 2]                                  # input untouched
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "o1.yaml").write_text(yaml.safe_dump({"a": {"b": 5}}))
    (tmp_path / "o2.yaml").write_text(yaml.safe_dump({"a": {"b": 6}, "d": 9}))
    cfg = load_config(tmp_path / "base.yaml", [tmp_path / "o1.yaml", tmp_path / "o2.yaml"])
    assert cfg["a"]["b"] == 6 and cfg["d"] == 9 and cfg["a"]["c"] == [1, 2]


def test_config_hash_is_order_independent():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_select_set_every_nth_per_site_in_filename_order():
    rows = select_set(meta(), CFG, "quick")
    assert rows.filename.tolist() == ["01_0000.JPG", "01_0003.JPG", "01_0006.JPG",
                                      "02_0000.JPG", "02_0004.JPG"]   # 02_0003 excluded first
    assert set(select_set(meta(), CFG, "one_site").site) == {"02"}
    tiny = select_set(meta(), CFG, "tiny")       # first, middle, last of the 13 kept rows
    assert tiny.filename.tolist() == ["01_0000.JPG", "01_0006.JPG", "02_0006.JPG"]

