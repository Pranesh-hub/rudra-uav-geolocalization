"""Adapted artifacts: the query transform W and the V7 gate that `code/preprocess` fitted on the released map, kept in `preprocess/adapted/`.

`models/` is read-only while serve runs, and only `/data/preprocess` is written by the preprocess, so the adapted files live there:

    preprocess/adapted/manifest.json          {"accepted": true, "files": {"<relative path>": "<sha256>", ...}}   written last, by the fit steps
    preprocess/adapted/query_transform/all.npz   W refitted on synthetic frames of the map
    preprocess/adapted/<decide.va_gate.file>     the V7 gate fitted AFTER that W (its inputs move with W)

The two are a pair: V7 is fitted on signals computed with one particular W, so serve uses BOTH adapted files or BOTH shipped ones
(`models/query_transform`, `models/<decide.va_gate.file>`), never one of each. The adapted pair is used only when the manifest says
`accepted` (the fit steps' own acceptance tests passed) and every listed file exists with the recorded sha256. Anything else
(no adapted folder, a failed fit, a missing or changed file) falls back to the shipped pair, and the reason is logged: a failed adaptation
costs nothing but the adaptation.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

ADAPTED_DIR = "adapted"
MANIFEST = "manifest.json"
TRANSFORM_REL = os.path.join("query_transform", "all.npz")


@dataclass(frozen=True)
class Resolved:
    transform_dir: str            # folder with all.npz (coarse.query.transform_dir)
    gate_path: str | None         # the V7 gate file, None when the config has no va_gate
    source: str                   # "adapted" | "shipped"
    why: str                      # one line for the log


def _sha256(path: str) -> str:
    from geoloc.preprocess.provenance import sha256_file
    return sha256_file(path)


def check_adapted(root: str, needed: list[str]) -> str | None:
    """None when the adapted folder at `root` is usable for these relative file names, else the reason it is not."""
    mpath = os.path.join(root, MANIFEST)
    if not os.path.isfile(mpath):
        return f"no {MANIFEST}"
    try:
        man = json.load(open(mpath))                                      # noqa: SIM115 - read once
    except (OSError, ValueError) as e:
        return f"{MANIFEST} unreadable ({type(e).__name__})"
    if man.get("accepted") is not True:
        return f"fit not accepted ({man.get('reason', 'no reason recorded')})"
    files = man.get("files") or {}
    for rel in needed:
        if rel not in files:
            return f"{rel} is not listed in {MANIFEST}"
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            return f"{rel} is missing"
        if _sha256(p) != files[rel]:
            return f"{rel} does not match its recorded sha256"
    return None


def shipped_pair(paths, cfg: dict, why: str = "") -> Resolved:
    """The pair shipped in models/ (what serve used before there was an adaptation step)."""
    from geoloc.serve import va as VA
    vs = VA.settings(cfg.get("decide"))
    return Resolved(os.path.join(paths.models, "query_transform"), os.path.join(paths.models, vs["file"]) if vs else None, "shipped", why)


def resolve(paths, cfg: dict) -> Resolved:
    """The transform folder and V7 gate file serve loads: the adapted pair when it is complete and accepted, else the shipped pair."""
    from geoloc.serve import va as VA
    vs = VA.settings(cfg.get("decide"))
    shipped = shipped_pair(paths, cfg)
    root = os.path.join(paths.preprocess, ADAPTED_DIR)
    if not os.path.isdir(root):
        return Resolved(shipped.transform_dir, shipped.gate_path, "shipped", "no adapted artifacts in preprocess/")
    bad = check_adapted(root, [TRANSFORM_REL] + ([vs["file"]] if vs else []))
    if bad:
        return Resolved(shipped.transform_dir, shipped.gate_path, "shipped", f"adapted artifacts not used: {bad}")
    return Resolved(os.path.join(root, "query_transform"), os.path.join(root, vs["file"]) if vs else None, "adapted",
                    "adapted W" + (f" + {vs['file']}" if vs else "") + " (fitted by code/preprocess on this map)")
