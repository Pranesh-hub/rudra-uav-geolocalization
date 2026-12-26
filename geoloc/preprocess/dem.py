"""The DEM the PnP solves read (`geometry.height: dem_agl`), made by `code/preprocess` from the public DEM we bundle.

We bundle a DEM raster (Copernicus GLO-30, public, declared at freeze) cropped to the released map's area, as ordinary GeoTIFF(s) under
`models/<dem dir>/`, in any CRS (the GLO-30 tiles are lat/lon, EPSG:4326). The map's UTM zone is chosen by the preprocess from the scenes, so
the bundle cannot be made in the map CRS beforehand; this module reprojects it onto the map once, here:

    models/dem/*.tif  --(bilinear)-->  preprocess/dem/dem_utm.tif   map CRS, square 30 m pixels, map bounds + margin, float32, NaN = no data

Where two source files overlap, the first one (sorted by name) that has data wins. Nothing here uses the network or any frame. Heights stay in
the DEM's own datum (GLO-30: EGM2008, a surface model with roofs and tree tops); `geoloc.geometry.dem_height` samples this file.

Config (`preprocess.dem`, absent = no DEM is built):  margin_m: 2000   res_m: 30   (the source folder is always models/dem)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

DEM_NAME = "dem_utm.tif"          # preprocess/dem/dem_utm.tif


def source_files(src_dir) -> list[Path]:
    """The bundled DEM rasters, sorted by name (a fixed order decides who wins in an overlap)."""
    d = Path(src_dir)
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in (".tif", ".tiff")) if d.is_dir() else []


def target_grid(bounds_utm: dict, margin_m: float, res_m: float):
    """(Affine, width, height): the map bounds + margin, snapped outwards to whole multiples of res_m (the same map always gives the same grid)."""
    from rasterio import Affine
    left = math.floor((bounds_utm["left"] - margin_m) / res_m) * res_m
    bottom = math.floor((bounds_utm["bottom"] - margin_m) / res_m) * res_m
    right = math.ceil((bounds_utm["right"] + margin_m) / res_m) * res_m
    top = math.ceil((bounds_utm["top"] + margin_m) / res_m) * res_m
    return Affine(res_m, 0, left, 0, -res_m, top), round((right - left) / res_m), round((top - bottom) / res_m)


def build_dem(src_dir, epsg: int, bounds_utm: dict, out, margin_m: float = 2000.0, res_m: float = 30.0, log=print) -> dict:
    """Reproject the bundled DEM rasters onto the map grid and write `out`. Returns what the manifest records.
    Raises when there is no source file or when none of the map area has a height (a DEM of another place)."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    files = source_files(src_dir)
    if not files:
        raise FileNotFoundError(f"preprocess.dem is configured but {src_dir} holds no GeoTIFF: bundle the public DEM of the map area there (models/dem/*.tif)")
    tf, w, h = target_grid(bounds_utm, margin_m, res_m)
    dst = np.full((h, w), np.nan, np.float32)
    for f in files:
        with rasterio.open(f) as src:
            tmp = np.full((h, w), np.nan, np.float32)
            reproject(rasterio.band(src, 1), tmp, src_nodata=src.nodata, dst_transform=tf, dst_crs=f"EPSG:{epsg}", dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
        take = np.isnan(dst) & ~np.isnan(tmp)
        dst[take] = tmp[take]
        log(f"dem: {f.name}: {int(take.sum())} pixels filled")
    c0, c1 = int((bounds_utm["left"] - tf.c) / res_m), math.ceil((bounds_utm["right"] - tf.c) / res_m)
    r0, r1 = int((tf.f - bounds_utm["top"]) / res_m), math.ceil((tf.f - bounds_utm["bottom"]) / res_m)
    inside = dst[max(r0, 0):r1, max(c0, 0):c1]
    cover = float(np.isfinite(inside).mean())
    if cover == 0.0:
        raise ValueError(f"the bundled DEM ({', '.join(f.name for f in files)}) has no height inside the map area: wrong DEM bundled for this map")
    if cover < 0.999:
        log(f"dem: WARNING only {cover:.1%} of the map area has a height; a frame over the rest uses the metadata altitude (flat ground)")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32", crs=f"EPSG:{epsg}", transform=tf, nodata=np.nan,
                       compress="deflate") as d:
        d.write(dst, 1)
    log(f"dem: {w} x {h} px at {res_m:g} m, heights {np.nanmin(dst):.1f}..{np.nanmax(dst):.1f} m, {cover:.1%} of the map area covered -> {out}")
    return {"file": f"dem/{out.name}", "epsg": int(epsg), "res_m": float(res_m), "margin_m": float(margin_m), "width": w, "height": h,
            "sources": [f.name for f in files], "map_area_coverage": round(cover, 4)}
