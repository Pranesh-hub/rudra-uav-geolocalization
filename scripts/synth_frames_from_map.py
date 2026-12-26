#!/usr/bin/env python
"""A map in, serve-loop frame tables out: synthetic frames rendered over the map -> the rudra pipeline on them (the data the V7 gate is fitted on).

    PYTHONPATH=. python scripts/synth_frames_from_map.py --map high --tag hw1x --like configs/datasets/ideaforge_high_clean_w1x.yaml \
        --base-experiment experiments/rudra_v1.yaml --n 2000 [--alt-min 100 --alt-max 600] [--stage all|generate|kit|run]
Stages (each skips when its output exists; --stage runs one):
  generate  scripts/synth_engine.py generate --map MAP --split train --n N (our engine: geoloc/synth, configs/synth/engine.yaml; R7 pseudo-LWIR
            generator + sensor stage; log-uniform AGL in [--alt-min, --alt-max]); shards in <root>/<tag>/shards. GPU (generator).
  kit       scripts/synth_engine.py export-kit --truth camera (labels = the camera position, the organiser / pipeline convention) ->
            <root>/<tag>/kit + configs/datasets/syn_<tag>.yaml (preprocess / models of --like).
  run       the --base-experiment's resolved config on every kit frame through the bench serve loop (runner.serve_frames, shipped deadlines)
            -> <root>/<tag>/per_image.parquet. No bench row, no upload. GPU, ~5 s / frame. scripts/gate_va/fit_gate_va.py fits the gate on it.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def sh(cmd: list, log: Path) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    with open(log, "a") as f:
        r = subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(REPO)})
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(map(str, cmd))}; see {log}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="a map of configs/synth/engine.yaml (e.g. high, d1)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--like", required=True, help="the real dataset yaml whose preprocess / models the kit uses")
    ap.add_argument("--base-experiment", required=True, type=Path, help="the pipeline settings (e.g. experiments/rudra_v1.yaml)")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--alt-min", type=float)
    ap.add_argument("--alt-max", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--root", type=Path, default=Path("/media/soumya/Windows-SSD/geoloc/gate2_from_map"))
    ap.add_argument("--stage", choices=("all", "generate", "kit", "run"), default="all")
    ap.add_argument("--split", choices=("train", "all"), default="train",
                    help="engine split to render from: train (default) or all = the whole map (no forced-test blocks / masking)")
    ap.add_argument("--real-stats", choices=("real", "parametric"), help="attitudes + sensor levels (synth_engine generate --real-stats)")
    ap.add_argument("--bands", type=float, nargs="+", metavar="EDGE",
                    help="AGL band edges, e.g. 100 600 1200 2000 2500: --n split equally over the bands (log-uniform inside each); "
                         "overrides --alt-min / --alt-max")
    ap.add_argument("--perturb-heading-deg", type=float, nargs=2, metavar=("LO", "HI"), help="export-kit: reported yaw +-U(LO, HI) deg")
    ap.add_argument("--perturb-alt-frac", type=float, nargs=2, metavar=("LO", "HI"), help="export-kit: reported alt x (1 +- U(LO, HI))")
    a = ap.parse_args(argv)
    py = sys.executable
    base = a.root / a.tag
    base.mkdir(parents=True, exist_ok=True)
    log = base / "stages.log"
    shards, kit, pi_path, name = base / "shards", base / "kit", base / "per_image.parquet", f"syn_{a.tag}"
    todo = ("generate", "kit", "run") if a.stage == "all" else (a.stage,)
    timing_path = base / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}

    def timed(stage, t0):
        timing[stage] = round(time.monotonic() - t0, 1)
        timing_path.write_text(json.dumps(timing, indent=1))
        print(f"{stage}: {timing[stage]:.1f} s wall", flush=True)

    if "generate" in todo and not list(shards.glob("*.tar")):
        t0 = time.monotonic()
        common = ["--map", a.map, "--split", a.split, "--out", shards, "--seed", a.seed, "--workers", a.workers]
        common += ["--real-stats", a.real_stats] if a.real_stats else []
        if a.bands:
            edges, k = a.bands, len(a.bands) - 1
            per = [a.n // k + (1 if i < a.n % k else 0) for i in range(k)]
            for i in range(k):                                         # disjoint sample indices = disjoint rng streams and shard names
                sh([py, "scripts/synth_engine.py", "generate", "--n", per[i], "--start", sum(per[:i]),
                    "--alt-min", edges[i], "--alt-max", edges[i + 1], *common], log)
        else:
            sh([py, "scripts/synth_engine.py", "generate", "--n", a.n, *common]
               + (["--alt-min", a.alt_min, "--alt-max", a.alt_max] if a.alt_min is not None else []), log)
        timed("generate", t0)
    if "kit" in todo and not (kit / "metadata.csv").exists():
        t0 = time.monotonic()
        cmd = [py, "scripts/synth_engine.py", "export-kit", "--shards", shards, "--out", kit, "--name", name, "--like", a.like, "--truth", "camera"]
        cmd += ["--perturb-heading-deg", *a.perturb_heading_deg] if a.perturb_heading_deg else []
        cmd += ["--perturb-alt-frac", *a.perturb_alt_frac] if a.perturb_alt_frac else []
        cmd += ["--perturb-seed", a.seed] if (a.perturb_heading_deg or a.perturb_alt_frac) else []
        sh(cmd, log)
        timed("kit", t0)
    if "run" in todo and not pi_path.exists():
        t0 = time.monotonic()
        from bench.core import experiment as X
        from bench.core import runner
        from bench.metrics import frames as F
        exp = X.load_experiment(a.base_experiment)
        exp = {**exp, "dataset": name}
        ds = X.load_dataset(name)
        cfg, _ = X.resolve_config(exp)
        header, rows = X.select_frames(ds, "all")
        lf = open(base / "run.log", "a")
        records, results = runner.serve_frames(cfg, ds, header, rows, lambda m: (lf.write(m + "\n"), lf.flush()))
        F.frame_table(rows, records, results, float(ds["truth_candidate_sigma"])).to_parquet(pi_path, index=False)
        timed("run", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
