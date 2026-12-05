"""Convert real LST GeoTIFFs (deg C) into the dashboard's raster files and update meta.json.

    .venv/bin/python pipeline/ingest_geotiffs.py path/to/lst_2026-07-20.tif path/to/lst_2026-07-28.tif ...

Each input: single-band float LST in deg C, NaN or nodata outside the city / under clouds,
file name containing the date as YYYY-MM-DD. Any CRS; it is warped to EPSG:4326.
Writes data/rasters/lst_<date>.png (IPCC temp_seq on the fixed meta.lst_domain_c range,
transparent where no data) and lst_<date>.npy (raw values for hover/point queries).
Needs: pip install rasterio
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
STOPS = ["#fefecb", "#fae892", "#f1c25f", "#e99a52", "#dd744f", "#b84f47", "#7f3b34", "#482a1b", "#191900"]


def lut():
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in STOPS], float)
    xs, t = np.linspace(0, 1, len(STOPS)), np.linspace(0, 1, 256)
    return np.stack([np.interp(t, xs, rgb[:, k]) for k in range(3)], 1).astype(np.uint8)


def main(paths):
    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling

    meta = json.loads((OUT / "meta.json").read_text())
    lo, hi = meta["lst_domain_c"]
    table = lut()
    (OUT / "rasters").mkdir(parents=True, exist_ok=True)
    for p in map(Path, paths):
        m = re.search(r"\d{4}-\d{2}-\d{2}", p.name)
        if not m:
            sys.exit(f"no YYYY-MM-DD date in file name: {p.name}")
        date = m.group(0)
        with rasterio.open(p) as src:
            tr, w, h = calculate_default_transform(src.crs, "EPSG:4326", src.width, src.height, *src.bounds)
            arr = np.full((h, w), np.nan, np.float32)
            src_arr = src.read(1).astype(np.float32)
            if src.nodata is not None:
                src_arr[src_arr == src.nodata] = np.nan
            reproject(src_arr, arr, src_transform=src.transform, src_crs=src.crs, dst_transform=tr,
                      dst_crs="EPSG:4326", resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        x0, y0 = tr.c, tr.f
        x1, y1 = x0 + tr.a * w, y0 + tr.e * h
        valid = np.isfinite(arr)
        t = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0, 1)
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., :3] = table[(t * 255).astype(int)]
        rgba[..., 3] = np.where(valid, 255, 0)
        Image.fromarray(rgba, "RGBA").save(OUT / "rasters" / f"lst_{date}.png", optimize=True)
        np.save(OUT / "rasters" / f"lst_{date}.npy", arr)
        meta["raster_bounds"] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        meta["raster_shape"] = [h, w]
        meta["raster_crs"] = "EPSG:4326"  # rows evenly spaced in latitude (build_dashboard_data.py writes EPSG:3857)
        print(f"{date}: {w}x{h}px, valid {valid.mean():.0%}, median {np.nanmedian(arr):.1f} C")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print("meta.json raster_bounds updated (all dates must share one extent). POST /api/reload or restart the API.")


if __name__ == "__main__":
    main(sys.argv[1:])
