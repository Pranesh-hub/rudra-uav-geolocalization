#!/usr/bin/env python
"""Assemble the shipped models/ folder (what code/run and code/preprocess read from /data/models) from existing model folders, as real files.

    PYTHONPATH=. .venv/bin/python scripts/assemble_models.py [--out submission/models]

scripts/build_models.py made the mid-term folder (old gate, old XoFTR). The final configuration (rudra_v5) runs with the files below; each
comes from a named source folder, symlinks are followed (the development folders link into an external disk), and every file is checked
against the sha256 recorded here, so a changed source fails loudly instead of shipping something else.

    dinov2_blocks.onnx, xoftr.ckpt, xoftr_{backbone,coarse,fine}.onnx, query_transform/all.npz, gate.joblib, gate.json
                              from the Jetson set of run f0c293 (data/models_jetson_f0c293)
    gate_v7.joblib + .json    the timing-free V7 (49 features, fitted on 2000 synthetic Pokhran-map frames, sha256 b438b60c), NOT the Jetson's
                              839c17ef (it has the wall-clock feature v_time_chosen_s and was fitted partly on d1 frames)
    torch/hub/...             DINOv2 code + the ViT-S/14 reg4 and ViT-B/14 weights      from data/models_clean_w1x (TORCH_HOME=/data/models/torch)
    lwir_gen/rgb2lwir_r7_fp32.pt   the pseudo-LWIR generator (code/preprocess, preprocess.synth)
    synth_style/d1/{donors,layers}.npz  the final renderer's sensor style, measured on d1 frames (preprocess.synth.sensor_model realism_final;
                              committed in geoloc/synth/style_d1, from branch renderer_aditi)
    dem/glo30.tif             the public GLO-30 DEM over the map area (code/preprocess, preprocess.dem)
    models_manifest.json      sha256 and size of every file

engines/{dinov2,xoftr_backbone,xoftr_coarse,xoftr_fine}_<key>.plan  the Jetson's pre-built TensorRT 10.3.0 plans, from submission/engines_jetson
                              (notes: docs/JETSON_PLANS.md; sha256 pinned below; the x86 image builds its own engines at start-up)

Not shipped: gate2.joblib (gate2 is off in rudra_v5), SOURCE.txt (our
development paths). The result is scanned with the deny-list (build_submission check); a hit makes this script fail.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_submission as BS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JETSON = ROOT / "data/models_jetson_f0c293"
LAPTOP = ROOT / "data/models_clean_w1x"

# shipped path -> (source file, sha256 prefix it must have); the prefixes are the ones the runs and docs name
FILES = {
    "dinov2_blocks.onnx": (JETSON / "dinov2_blocks.onnx", "4d0bf9f9b302"),
    "xoftr.ckpt": (JETSON / "xoftr.ckpt", "2c7492d78930"),
    "xoftr_backbone.onnx": (JETSON / "xoftr_backbone.onnx", "c0df4439b174"),
    "xoftr_coarse.onnx": (JETSON / "xoftr_coarse.onnx", "cbfaae1f70d4"),
    "xoftr_fine.onnx": (JETSON / "xoftr_fine.onnx", "03f8df7db6e2"),
    "query_transform/all.npz": (JETSON / "query_transform/all.npz", "932a77445711"),
    "gate.joblib": (JETSON / "gate.joblib", "fb22b9b6011d"),
    "gate.json": (JETSON / "gate.json", "9d5010aec0c0"),
    "gate_v7.joblib": (LAPTOP / "gate_v7.joblib", "b438b60c64e2"),
    "gate_v7.json": ((LAPTOP / "gate_v7.joblib").resolve().with_suffix(".json"), None),   # its fit sidecar (scripts/gate_va/fit_gate_va.py), checked by the scan
    "lwir_gen/rgb2lwir_r7_fp32.pt": (LAPTOP / "lwir_gen/rgb2lwir_r7_fp32.pt", None),
    "dem/glo30.tif": (LAPTOP / "dem/glo30.tif", None),
    "synth_style/d1/donors.npz": (ROOT / "geoloc/synth/style_d1/donors.npz", "291d6df3709b"),
    "synth_style/d1/layers.npz": (ROOT / "geoloc/synth/style_d1/layers.npz", "5715f2f9ca10"),
}
TREES = {"torch": LAPTOP / "torch"}          # copied whole (no byte-code, no notebooks / git data)
ENGINES = ROOT / "submission/engines_jetson"                         # the Jetson plans (tracked in git), shipped as models/engines/
PLANS = {                                                                  # plan file -> sha256 prefix it must have
    "dinov2_c05895fd52cd.plan": "667a134fb692",
    "xoftr_backbone_a246f5ba7f77.plan": "90c9232f3446",
    "xoftr_coarse_8a22446a01bf.plan": "53f77877a61d",
    "xoftr_fine_6808e83f43cf.plan": "92efdae52fc0",
}
SKIP = {"__pycache__", ".git", ".github", "notebooks", ".ipynb_checkpoints"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_tree(src: Path, dst: Path) -> None:
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if f.is_file() and not (set(rel.parts) & SKIP) and f.suffix != ".pyc":
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dst / rel)                      # follows symlinks: real files only


def assemble(out: Path) -> list[str]:
    """Write `out` (replaced if it exists); returns the problems (missing source, sha256 mismatch, deny-list hits)."""
    problems = []
    for rel, (src, want) in FILES.items():
        if not src.is_file():
            problems.append(f"missing source {src} (for {rel})")
        elif want and not sha256(src).startswith(want):
            problems.append(f"{src}: sha256 {sha256(src)[:12]} != expected {want} (for {rel})")
    for name, want in PLANS.items():
        f = ENGINES / name
        if not f.is_file():
            problems.append(f"missing pre-built plan {f}")
        elif not sha256(f).startswith(want):
            problems.append(f"{f}: sha256 {sha256(f)[:12]} != expected {want}")
        if not (ENGINES / name).with_suffix(".json").is_file():
            problems.append(f"missing {(ENGINES / name).with_suffix('.json')}")
    for rel, src in TREES.items():
        if not src.is_dir():
            problems.append(f"missing source folder {src} (for {rel}/)")
    if problems:
        return problems
    if out.exists():
        shutil.rmtree(out)
    for rel, (src, _) in FILES.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / rel)
    for rel, src in TREES.items():
        copy_tree(src, out / rel)
    (out / "engines").mkdir(parents=True, exist_ok=True)
    for name in PLANS:
        for ext in (".plan", ".json"):
            shutil.copyfile(ENGINES / Path(name).with_suffix(ext).name, out / "engines" / Path(name).with_suffix(ext).name)
    files = {str(f.relative_to(out)): {"sha256": sha256(f), "bytes": f.stat().st_size} for f in sorted(out.rglob("*")) if f.is_file()}
    (out / "models_manifest.json").write_text(json.dumps(files, indent=1))
    return [f"deny-list: {h}" for h in BS.check([str(out)])]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "submission/models"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    problems = assemble(out)
    for p in problems:
        print("PROBLEM", p, file=sys.stderr)
    if not problems:
        man = json.loads((out / "models_manifest.json").read_text())
        print(f"wrote {out}: {len(man)} files, {sum(v['bytes'] for v in man.values()) / 1e6:.1f} MB; deny-list scan: 0 hits")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
