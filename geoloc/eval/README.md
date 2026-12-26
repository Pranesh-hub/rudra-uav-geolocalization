# `geoloc/eval`: scoring, configs and benchmark helpers

Nothing in the per-frame pipeline depends on this folder except `serve/row.py` (it reads `sigma_m`), so evaluation code cannot leak
into an answer. The benchmark CLI (`bench/`) and the scripts use it.

| file | what it does | main entry points |
|---|---|---|
| `score.py` | the official sigma scoring: sigma = sqrt(8² + (3 · max(AGL, 100) / f)²) m; bands ≤ 1 / 2 / 4 / 8 sigma → 10 / 6 / 3 / 0, beyond −20, no match 0; geodesic error; summary metrics. The legacy metres table (`scoring.mode: metres`) is still accepted. `bench/metrics/score.py` calls it. | `sigma_m`, `points_for_error`, `score_errors` |
| `benchmark.py` | config loading (`configs/default.yaml` → dataset profile → experiment → overrides, deep-merged), config hash, set selection | `load_config`, `deep_merge`, `config_hash` |
| `datasets.py` | dataset profiles: which metadata table, images, cameras and map a run uses (`configs/datasets/ideaforge_high_clean_w1x.yaml` for rudra_v1, `syn_hw1x.yaml` for the synthetic frames) | `resolve_dataset`, `apply_dataset`, `load_meta` |
| `overrides.py` | the `changes:` of an experiment file and `-c key=value` overrides: every key must exist and keep its type, so a typo cannot silently run the default | `apply_changes`, `apply_overrides` |
| `renamed_columns.py` | renames old column names of run tables written before a rename, so an analysis of an old run sees the current names | `upgrade` |

The profile names `uav_visloc`, `thermal_uav` and `ideaforge` are still known to `datasets.py`, but their files are only on `main`;
on this branch only the two Pokhran profiles above exist.
