"""Step 1 - download Landsat 8/9 Collection 2 Level-2 windows for Tashkent.

Source: Microsoft Planetary Computer STAC (anonymous). Only the study-area window
of each band is read from the cloud-optimised GeoTIFFs (about 2.5 MB per band
instead of ~90 MB for a full scene). Digital numbers are stored untouched; all
scaling happens later so the technical check can be reproduced from raw DN.

Usage (from the ml/ directory):
    python -m uhi.s01_landsat                 # all scenes in config/scenes.yaml
    python -m uhi.s01_landsat --item LC08_L2SP_154031_20260829_02_T1
    python -m uhi.s01_landsat --discover 2013 2026   # list every summer scene + clear share
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np
import rasterio
import requests
import yaml
from rasterio.windows import Window

from . import config as C
from .grid import GRID

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".TIF,.tif",
    GDAL_HTTP_MAX_RETRY="5",
    GDAL_HTTP_RETRY_DELAY="2",
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
)

_token: tuple[str, float] | None = None


def sas_token() -> str:
    """Anonymous short-lived read token for the collection; refreshed 5 min before expiry."""
    global _token
    if _token is None or _token[1] - time.time() < 300:
        r = requests.get(f"{C.SAS_TOKEN_URL}/{C.COLLECTION}", timeout=60)
        r.raise_for_status()
        body = r.json()
        expiry = datetime.fromisoformat(body["msft:expiry"].replace("Z", "+00:00")).timestamp()
        _token = (body["token"], expiry)
    return _token[0]


def get_item(item_id: str) -> dict:
    r = requests.get(f"{C.STAC_API}/collections/{C.COLLECTION}/items/{item_id}", timeout=60)
    r.raise_for_status()
    return r.json()


def read_window(href: str, attempts: int = 3) -> np.ndarray:
    """Read one asset window, retrying with a fresh token (tokens are short-lived and
    an expired one makes the blob store answer with a non-TIFF error body)."""
    global _token
    for attempt in range(attempts):
        try:
            return _read_window(href)
        except rasterio.errors.RasterioIOError:
            if attempt == attempts - 1:
                raise
            _token = None
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _read_window(href: str) -> np.ndarray:
    """Read the study-area window of one asset on the shared grid, without resampling."""
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(f"{href}?{sas_token()}") as src:
            if src.crs.to_string() != C.CRS:
                raise ValueError(f"unexpected CRS {src.crs} (expected {C.CRS})")
            t = src.transform
            col = (GRID.left - t.c) / t.a
            row = (GRID.top - t.f) / t.e
            if abs(t.a - C.PIXEL) > 1e-6 or abs(col - round(col)) > 1e-6 or abs(row - round(row)) > 1e-6:
                raise ValueError(f"scene lattice is not aligned with the analysis grid: col={col} row={row}")
            win = Window(int(round(col)), int(round(row)), GRID.width, GRID.height)
            return src.read(1, window=win, boundless=True, fill_value=0)


def scene_dir(item_id: str):
    return C.RAW / "landsat" / item_id


def download_item(item_id: str, force: bool = False) -> dict:
    d = scene_dir(item_id)
    d.mkdir(parents=True, exist_ok=True)
    meta_path = d / "item.json"
    if meta_path.exists() and not force:
        return json.loads(meta_path.read_text())
    item = get_item(item_id)
    missing = []
    for asset in C.ASSETS:
        out = d / f"{asset}.tif"
        if out.exists() and not force:
            continue
        try:
            arr = read_window(item["assets"][asset]["href"])
        except (rasterio.errors.RasterioIOError, KeyError) as exc:
            # A few blobs in the public mirror are corrupt (an HTML page instead of a TIFF).
            # Auxiliary quality bands may be absent; the bands the analysis depends on may not.
            if asset in C.REQUIRED_ASSETS:
                raise
            print(f"  WARNING {item_id}: optional asset {asset} unreadable ({type(exc).__name__}) - skipped")
            missing.append(asset)
            continue
        tmp = out.with_suffix(".tmp")
        with rasterio.open(tmp, "w", **GRID.profile(str(arr.dtype), nodata=None)) as dst:
            dst.write(arr, 1)
            dst.set_band_description(1, C.ASSETS[asset])
        tmp.replace(out)
    p = item["properties"]
    meta = dict(
        item_id=item_id,
        usgs_product_id=p.get("landsat:scene_id") and item_id,  # replaced below if the full id is exposed
        platform=p.get("platform"),
        datetime=p.get("datetime"),
        wrs_path=p.get("landsat:wrs_path"),
        wrs_row=p.get("landsat:wrs_row"),
        scene_cloud_cover=p.get("eo:cloud_cover"),
        sun_elevation=p.get("view:sun_elevation"),
        sun_azimuth=p.get("view:sun_azimuth"),
        collection_category=p.get("landsat:collection_category"),
        processing_level=p.get("landsat:correction"),
        landsat_scene_id=p.get("landsat:scene_id"),
        missing_assets=missing,
        source="Microsoft Planetary Computer, collection landsat-c2-l2",
        accessed_utc=datetime.utcnow().isoformat(timespec="seconds") + "Z",
    )
    # The full USGS product id (with processing date) is the file stem of any asset href.
    href = item["assets"]["lwir11"]["href"]
    meta["usgs_product_id"] = href.rsplit("/", 1)[-1].replace("_ST_B10.TIF", "")
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def load_scene_list() -> list[dict]:
    return yaml.safe_load((C.ML_DIR / "config" / "scenes.yaml").read_text())["scenes"]


def discover(year_from: int, year_to: int, months=(6, 7, 8)) -> list[dict]:
    """List every scene of path/row 154/031 in the given summers (metadata only)."""
    out = []
    for year in range(year_from, year_to + 1):
        body = {
            "collections": [C.COLLECTION],
            "bbox": list(C.BBOX_LONLAT),
            "datetime": f"{year}-{months[0]:02d}-01T00:00:00Z/{year}-{months[-1]:02d}-31T23:59:59Z",
            "query": {
                "landsat:wrs_path": {"eq": f"{C.WRS_PATH:03d}"},
                "landsat:wrs_row": {"eq": f"{C.WRS_ROW:03d}"},
                "platform": {"in": ["landsat-8", "landsat-9"]},
            },
            "limit": 100,
        }
        r = requests.post(f"{C.STAC_API}/search", json=body, timeout=120)
        r.raise_for_status()
        for f in r.json()["features"]:
            p = f["properties"]
            out.append(dict(id=f["id"], datetime=p["datetime"], platform=p["platform"],
                            scene_cloud_cover=p.get("eo:cloud_cover")))
    return sorted(out, key=lambda s: s["datetime"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item", action="append", help="download one STAC item id (repeatable)")
    ap.add_argument("--discover", nargs=2, type=int, metavar=("YEAR_FROM", "YEAR_TO"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.discover:
        scenes = discover(*args.discover)
        for s in scenes:
            print(f"{s['id']}  {s['datetime'][:10]}  {s['platform']}  cloud={s['scene_cloud_cover']}")
        print(f"{len(scenes)} scenes")
        return

    ids = args.item or [s["id"] for s in load_scene_list()]
    print(f"grid {GRID.width} x {GRID.height} px @ {GRID.res:.0f} m, bounds {GRID.bounds}")
    for i, item_id in enumerate(ids, 1):
        t0 = time.time()
        meta = download_item(item_id, force=args.force)
        print(f"[{i}/{len(ids)}] {meta['usgs_product_id']}  {meta['datetime'][:19]}  "
              f"cloud={meta['scene_cloud_cover']}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
