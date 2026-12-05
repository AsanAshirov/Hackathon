"""FastAPI backend for the Tashkent urban-heat (LST) dashboard.

Serves the files described in DATA_CONTRACT.md from DATA_DIR (built from ml/outputs by
pipeline/build_dashboard_data.py), answers point and polygon queries on the 30 m rasters,
and exposes the ML pipeline's tree-canopy scenarios (model_adapter.py). If frontend/dist
exists it is served at "/", so the whole demo runs as one local process.

Run:  .venv/bin/uvicorn backend.app.main:app --reload --port 8010
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .model_adapter import load_adapter

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
DIST_DIR = ROOT / "frontend" / "dist"

app = FastAPI(title="Tashkent LST dashboard API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def cache_headers(request, call_next):
    """index.html must never be cached (it points at hashed bundles that change on every build);
    hashed /assets/* files can be cached forever."""
    resp = await call_next(request)
    path = request.url.path
    if path.startswith("/assets/"):
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    elif not path.startswith("/api/") and not path.startswith("/data/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp

JSON_FILES = {
    "meta": "meta.json", "districts": "districts.geojson", "grid": "grid.geojson",
    "hotspots": "hotspots.geojson", "drivers": "drivers.json", "whatif": "whatif.json",
    "validation": "validation.json", "reference_zones": "reference_zones.geojson",
}


@lru_cache(maxsize=None)
def load_json(name: str):
    path = DATA_DIR / JSON_FILES[name]
    if not path.exists():
        raise HTTPException(404, f"{path.name} not found in {DATA_DIR}")
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def grid_index() -> dict[str, dict]:
    return {f["properties"]["id"]: f["properties"] for f in load_json("grid")["features"]}


@lru_cache(maxsize=None)
def raster_values(date: str):
    p = DATA_DIR / "rasters" / f"lst_{date}.npy"
    return np.load(p, mmap_mode="r") if p.exists() else None


@lru_cache(maxsize=1)
def adapter():
    return load_adapter(load_json("drivers"), load_json("whatif"), grid_index())


class RasterGrid:
    """Pixel <-> lon/lat for the LST rasters. They are north-up images whose rows are evenly spaced
    in Web-Mercator y (meta.raster_crs = EPSG:3857, the grid MapLibre draws without distortion)
    or in latitude (EPSG:4326, rasters written by pipeline/ingest_geotiffs.py)."""

    def __init__(self, meta: dict, shape: tuple[int, int]):
        (self.x0, y0), (self.x1, y1) = meta["raster_bounds"][0], meta["raster_bounds"][2]  # top-left, bottom-right
        self.h, self.w = shape
        self.merc = meta.get("raster_crs", "EPSG:4326") == "EPSG:3857"
        self.t0, self.t1 = self._fwd(y0), self._fwd(y1)

    def _fwd(self, lat):
        return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) if self.merc else lat

    def row(self, lat: float) -> int:
        return int((self.t0 - self._fwd(lat)) / (self.t0 - self.t1) * self.h)

    def col(self, lon: float) -> int:
        return int((lon - self.x0) / (self.x1 - self.x0) * self.w)

    def lons(self, c0: int, c1: int):
        return self.x0 + (np.arange(c0, c1) + 0.5) * (self.x1 - self.x0) / self.w

    def lats(self, r0: int, r1: int):
        t = self.t0 - (np.arange(r0, r1) + 0.5) * (self.t0 - self.t1) / self.h
        return np.degrees(2 * np.arctan(np.exp(t)) - np.pi / 2) if self.merc else t


# ------------------------------------------------------------------ data endpoints
@app.get("/api/health")
def health():
    meta = load_json("meta")
    return {"ok": True, "data_dir": str(DATA_DIR), "synthetic": meta.get("synthetic", False), "model": adapter().info()}


for _name in JSON_FILES:
    def _make(name):
        def endpoint():
            return JSONResponse(load_json(name))
        endpoint.__name__ = f"get_{name}"
        return endpoint
    app.get(f"/api/{_name}")(_make(_name))


@app.get("/api/raster/{date}.png")
def raster_png(date: str):
    p = DATA_DIR / "rasters" / f"lst_{date}.png"
    if not p.exists():
        raise HTTPException(404, f"no raster for {date}")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


@lru_cache(maxsize=1)
def grid_tree():
    from shapely import STRtree
    from shapely.geometry import shape
    feats = load_json("grid")["features"]
    return STRtree([shape(f["geometry"]) for f in feats]), [f["properties"] for f in feats]


@app.get("/api/point")
def point(lon: float = Query(...), lat: float = Query(...), date: str | None = None):
    """Grid-cell record (point-in-polygon) plus the raw LST pixel value at a coordinate."""
    from shapely.geometry import Point
    meta = load_json("meta")
    tree, props = grid_tree()
    hits = tree.query(Point(lon, lat), predicate="intersects")
    if not len(hits):
        return {"inside": False}
    out = {"inside": True, "cell": props[int(hits[0])]}
    date = date or meta["core_dates"][0]
    arr = raster_values(date)
    if arr is not None:
        g = RasterGrid(meta, arr.shape)
        pr, pc = g.row(lat), g.col(lon)
        if 0 <= pr < arr.shape[0] and 0 <= pc < arr.shape[1] and np.isfinite(arr[pr, pc]):
            out["pixel_lst_c"] = round(float(arr[pr, pc]), 2)
            out["date"] = date
    return out


class AreaRequest(BaseModel):
    ring: list[list[float]] = Field(..., description="Polygon exterior ring [[lon, lat], ...]")


@app.post("/api/area")
def area(req: AreaRequest):
    """30 m pixel LST statistics for every date inside a user-drawn polygon (median, P10, P90, histogram)."""
    import shapely
    from shapely.geometry import Polygon
    if len(req.ring) < 3:
        raise HTTPException(400, "polygon needs at least 3 points")
    poly = Polygon(req.ring).buffer(0)
    meta = load_json("meta")
    lo, hi = meta["lst_domain_c"]
    out = {"area_km2": None, "dates": {}}
    mask = None
    for s in meta["scenes"]:
        arr = raster_values(s["date"])
        if arr is None:
            continue
        if mask is None:
            g = RasterGrid(meta, arr.shape)
            bx0, by0, bx1, by1 = poly.bounds
            c0, c1 = max(0, g.col(bx0)), min(g.w, g.col(bx1) + 1)
            r0, r1 = max(0, g.row(by1)), min(g.h, g.row(by0) + 1)
            if c0 >= c1 or r0 >= r1:
                return out
            gx, gy = np.meshgrid(g.lons(c0, c1), g.lats(r0, r1))
            mask = shapely.contains_xy(poly, gx, gy)
            window = (slice(r0, r1), slice(c0, c1))
            out["area_km2"] = round(float(mask.sum()) * meta["pixel_m"] ** 2 / 1e6, 2)
        v = np.asarray(arr[window])[mask]
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        hist, _ = np.histogram(v, bins=int(hi - lo), range=(lo, hi))
        out["dates"][s["date"]] = {"n": int(len(v)), "mean": round(float(v.mean()), 2), "median": round(float(np.median(v)), 2),
                                   "p10": round(float(np.percentile(v, 10)), 2), "p90": round(float(np.percentile(v, 90)), 2),
                                   "hist": hist.tolist()}
    return out


@app.get("/api/districts/{name}")
def district(name: str):
    for f in load_json("districts")["features"]:
        if f["properties"]["name"].lower() == name.lower():
            return f
    raise HTTPException(404, "district not found")


# ------------------------------------------------------------------ model endpoints
class PredictRequest(BaseModel):
    district: str | None = Field(None, description="Apply the change to every cell of this district")
    cell_ids: list[str] | None = Field(None, description="Or to these grid cells")
    canopy_pp: float = Field(0.0, ge=0, description="Added tree canopy, percentage points of the area (0-20)")


@app.post("/api/predict")
def predict(req: PredictRequest):
    """Model-implied change of the mean surface temperature if tree canopy were `canopy_pp` points higher."""
    a = adapter()
    if req.canopy_pp > a.max_pp:
        raise HTTPException(422, f"canopy_pp above the modelled range (0-{a.max_pp:g})")
    if req.district:
        name = next((n for n in a.whatif["districts"] if n.lower() == req.district.lower()), None)
        if name is None:
            raise HTTPException(404, "district not found")
        return a.predict_district(name, [i for i, p in grid_index().items() if p["district"] == name], req.canopy_pp)
    out = a.predict_cells(req.cell_ids or [], req.canopy_pp)
    if out is None:
        raise HTTPException(400, "give a district or cell_ids of grid.geojson")
    return out


@app.post("/api/reload")
def reload_data():
    """Call after pipeline/build_dashboard_data.py has rewritten DATA_DIR."""
    for fn in (load_json, grid_index, grid_tree, raster_values, adapter):
        fn.cache_clear()
    return health()


# ------------------------------------------------------------------ static
# Offline base map (pipeline/fetch_basemap.py): styles, fonts, icons and the vector tiles of the Tashkent area.
# A tile outside the saved area is answered empty (204), which MapLibre draws as blank instead of logging an error.
BASEMAP_DIR = (DATA_DIR / "basemap").resolve()
from fastapi import Response  # noqa: E402


@app.get("/basemap/{path:path}", include_in_schema=False)
def basemap(path: str):
    f = (BASEMAP_DIR / path).resolve()
    if BASEMAP_DIR in f.parents and f.is_file():
        media = {".pbf": "application/x-protobuf", ".png": "image/png", ".json": "application/json"}.get(f.suffix)
        return FileResponse(f, media_type=media, headers={"Cache-Control": "public, max-age=86400"})
    if path.startswith(("tiles/", "ne2/")):
        return Response(status_code=204)
    raise HTTPException(404, "not in the offline base map; run pipeline/fetch_basemap.py")


app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")
# MODIS and street-level layers and the building / street vector tiles, read straight from the ML outputs
ML_WEB_DIR = Path(os.environ.get("ML_WEB_DIR", ROOT / "ml" / "outputs" / "web"))
if ML_WEB_DIR.exists():
    app.mount("/ml-web", StaticFiles(directory=ML_WEB_DIR), name="ml-web")
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="frontend")
