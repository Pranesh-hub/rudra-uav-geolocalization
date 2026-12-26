"""Contact sheet of the cloud mask (geoloc.clouds) on chosen frames, for a visual check.

    PYTHONPATH=. .venv/bin/python scripts/cloud_preview.py --frames 33ac00cb 0e82cd6f --out outputs/clouds/sheet.jpg
    ... --set cloudy | clear          # the two lists below
    ... --set cloudy --cfg edge_counts=150.0 core_counts=400.0

Per frame, three panels: the frame (stretched 1-99 %), the frame with the mask in red, and the deficit map (how far below the
ground each place is in raw counts, after the vignetting is removed; black = 0, yellow = 800 or more). The label gives the frame id, the
altitude and the masked fraction. Read only: it changes nothing in the pipeline.
"""

import argparse
import csv
import glob
import os

import cv2
import numpy as np

from geoloc.clouds import cloud_mask

DATASET = "data/high_altitude_kit"
SETS = {
    # frames of the 500 real Pokhran frames with visible cloud (all near 2000 m), plus 784dfe86 (declined, little cloud)
    "cloudy": ["33ac00cb", "5005c724", "eec5f25a", "5ef2c31b", "b72a8101", "2408072d", "0e82cd6f", "f17881",
               "8656a9", "25a5785d", "fa0ec9", "e24a3ff4", "784dfe86"],
    # frames without cloud that could fool a cloud detector: bushes in low frames, vignetting and haze in high ones
    "clear": ["5eb8defe", "fd2dc777", "e1bcc376", "9f7b4ab6", "64017cb3", "a79836d4", "1c618a", "0afb75", "449b87",
              "9efcff", "03312949", "bcc2849e", "c89d3ae8", "7d3fcd36"],
}


def stretch(g: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(g, [1, 99])
    return np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def panel_row(path: str, alt: float, cfg: dict, scale: int) -> np.ndarray:
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    mask, info = cloud_mask(raw, alt, cfg)
    s = stretch(raw if raw.ndim == 2 else raw.mean(axis=2))
    a = cv2.cvtColor(s, cv2.COLOR_GRAY2BGR)
    b = a.copy()
    b[mask] = (0.5 * b[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(b, cnts, -1, (0, 0, 255), 1)
    d = info.get("deficit")
    c = (cv2.applyColorMap(np.clip(d / 800 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO) if d is not None
         else np.zeros_like(a))
    row = np.hstack([a, b, c])
    row = cv2.resize(row, (row.shape[1] * scale, row.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    lab = f"{os.path.basename(path)[:8]}  {alt:.0f} m  cloud {100 * info['fraction']:.0f}%"
    cv2.rectangle(row, (0, 0), (row.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(row, lab, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return row


def parse_cfg(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = float(v) if "." in v or "e" in v else int(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="*", default=[])
    ap.add_argument("--set", choices=sorted(SETS))
    ap.add_argument("--cfg", nargs="*", help="key=value overrides of geoloc.clouds.DEFAULTS")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = list(a.frames) + (SETS[a.set] if a.set else [])
    with open(os.path.join(DATASET, "metadata.csv")) as f:
        alts = {r["filename"]: float(r["alt"]) for r in csv.DictReader(f)}
    cfg = parse_cfg(a.cfg)
    rows = []
    for i in ids:
        hits = sorted(glob.glob(os.path.join(DATASET, "images", f"{i}*")))
        if not hits:
            print("not found:", i)
            continue
        rows.append(panel_row(hits[0], alts[os.path.basename(hits[0])], cfg, a.scale))
    while len(rows) % a.cols:
        rows.append(np.zeros_like(rows[0]))
    sheet = np.vstack([np.hstack(rows[j:j + a.cols]) for j in range(0, len(rows), a.cols)])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(ids)} frames -> {a.out} {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
