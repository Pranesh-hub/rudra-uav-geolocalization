"""Config helpers of the evaluation code (the bench CLI's run id and the base configs of the tests build on them).

    cfg = load_config("configs/default.yaml", ["configs/experiments/x.yaml"])   # deep-merged
    rows = select_set(meta, cfg, "quick")          # the fixed image set of a benchmark
    config_hash(obj)                               # short stable hash of a config fragment

Nothing here imports the pipeline, so evaluation code cannot leak into it.
"""

import copy
import hashlib
import json

import numpy as np
import pandas as pd
import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """A copy of base with override applied recursively (dicts merged, everything else replaced)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) \
            else copy.deepcopy(v)
    return out


LABEL_KEYS = ("change", "baseline_exp")   # labels of the readable table / the comparison
RUN_KEYS = ("stages", "modules")          # how the experiment is run (scripts/benchmark.py --from reuses them)
META_KEYS = LABEL_KEYS + RUN_KEYS         # labels in an experiment YAML (benchmarks/experiments.py), not config


def load_config(path, overrides=(), dataset=None) -> dict:
    """The base config, then the dataset profile's config_overrides (geoloc.eval.datasets),
    then each override YAML merged on top, in order. dataset None: the one an override names
    (`dataset:`, e.g. an experiment), else no profile (UAV-VisLoc); tools that pick the default
    dataset resolve it first (geoloc.eval.datasets.resolve_dataset). An override's `dataset:`
    selects the profile and is not merged as a config key; the labels `change:` and `baseline_exp:`
    (META_KEYS) are not either, so they never reach a config hash."""
    from geoloc.eval.datasets import apply_dataset, experiment_dataset

    cfg = apply_dataset(yaml.safe_load(open(path, encoding="utf-8")),
                        dataset if dataset is not None else experiment_dataset(overrides))
    for p in overrides:
        o = yaml.safe_load(open(p, encoding="utf-8")) or {}
        cfg = deep_merge(cfg, {k: v for k, v in o.items()
                               if k not in META_KEYS and not (k == "dataset" and isinstance(v, str))})
    return cfg


def config_hash(obj) -> str:
    """Short stable hash of any JSON-able config fragment (cache keys, results rows)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def select_set(meta: pd.DataFrame, cfg: dict, set_name: str, set_def: dict | None = None,
               extra_flags=()) -> pd.DataFrame:
    """Rows of a benchmark set (config benchmark.sets, or set_def, e.g. a dataset profile's set):
    split minus eval.exclude_flags and extra_flags, every N-th frame per site in filename order,
    then (optional `limit`) that many spread evenly. Same rule as scripts/run_coarse.py, so
    `full` = dev_every3. Flags are read as meta["flags"] (meta.flags is pandas' DataFrame.flags)."""
    s = set_def if set_def is not None else cfg["benchmark"]["sets"][set_name]
    rows = meta[meta["split"] == s["split"]]
    for f in [*cfg["eval"]["exclude_flags"], *extra_flags]:
        rows = rows[~rows["flags"].str.split("|").apply(lambda fl, f=f: f in fl)]
    if s.get("sites"):
        rows = rows[rows.site.isin(s["sites"])]
    rows = pd.concat([g.sort_values("filename").iloc[::int(s["every"])]
                      for _, g in rows.groupby("site", sort=True)])
    if s.get("limit") and s["limit"] < len(rows):
        rows = rows.iloc[np.unique(np.linspace(0, len(rows) - 1, s["limit"]).round().astype(int))]
    return rows.reset_index(drop=True)

