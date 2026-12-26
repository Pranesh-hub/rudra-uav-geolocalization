"""The public DEM bundle for a map: Copernicus GLO-30 tiles cropped to the map's area -> `models/dem/glo30.tif` (lat/lon, native 1 arcsec).

    python scripts/ops/make_dem_bundle.py --tiles-dir <folder with Copernicus_DSM_COG_10_*_DEM.tif> --map <folder with the map GeoTIFFs>
        --out <models>/dem/glo30.tif [--margin-deg 0.1]

Run once when the map is released (the preprocess cannot download anything). It only crops: the reprojection onto the map's UTM grid is done by
`code/preprocess` (geoloc/preprocess/dem.py), which reads every GeoTIFF under models/dem/. The map files give the area (bounds only, no pixels).
The margin keeps the DEM under frames whose search disc (5 km) reaches over the map edge. Declare "Copernicus DEM GLO-30" in `tools/freeze.py --public-datasets`.
Tiles: https://copernicus-dem-30m.s3.amazonaws.com/<name>/<name>.tif, name Copernicus_DSM_COG_10_N27_00_E071_00_DEM (the script prints which it needs).
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds


def tile_name(lat: int, lon: int) -> str:
    return f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM"


def map_bounds_lonlat(map_dir) -> tuple[float, float, float, float]:
    """(west, south, east, north) of the union of every GeoTIFF under map_dir, in degrees."""
    files = sorted(p for p in Path(map_dir).rglob("*") if p.suffix.lower() in (".tif", ".tiff"))
    if not files:
        sys.exit(f"no GeoTIFF under {map_dir}")
    bs = []
    for f in files:
        with rasterio.open(f) as r:
            bs.append(transform_bounds(r.crs, "EPSG:4326", *r.bounds, densify_pts=21))
    return min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles-dir", required=True)
    ap.add_argument("--map", required=True, help="folder with the map GeoTIFFs (only their bounds are read)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin-deg", type=float, default=0.1)
    a = ap.parse_args(argv)
    w, s, e, n = map_bounds_lonlat(a.map)
    w, s, e, n = w - a.margin_deg, s - a.margin_deg, e + a.margin_deg, n + a.margin_deg
    names = [tile_name(la, lo) for la in range(math.floor(s), math.ceil(n)) for lo in range(math.floor(w), math.ceil(e))]
    print(f"map area {w:.3f}..{e:.3f} E, {s:.3f}..{n:.3f} N; tiles needed ({len(names)}): {', '.join(names)}")
    missing = [x for x in names if not (Path(a.tiles_dir) / f"{x}.tif").exists()]
    if missing:
        sys.exit(f"missing in {a.tiles_dir}: {', '.join(missing)}")
    srcs = [rasterio.open(Path(a.tiles_dir) / f"{x}.tif") for x in names]
    try:
        arr, tf = merge(srcs, bounds=(w, s, e, n), nodata=np.nan, dtype="float32", method="first")
    finally:
        for r in srcs:
            r.close()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=1, dtype="float32", crs="EPSG:4326", transform=tf,
                       nodata=np.nan, compress="deflate", predictor=3) as d:
        d.write(arr[0], 1)
        d.update_tags(source="Copernicus DEM GLO-30 (DSM, EGM2008), " + ", ".join(names), note="cropped to the map area + margin, no resampling")
    print(f"{out}: {arr.shape[2]} x {arr.shape[1]} px, heights {np.nanmin(arr):.1f}..{np.nanmax(arr):.1f} m, {out.stat().st_size / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
