"""Fine-scale building blocks for the street-level step.

Two lattices nested in the 30 m Landsat grid, so that block means are exact:

    SGRID   10 m   street-level predictors and the downscaled map (3 x 3 per Landsat pixel)
    DGRID   2.5 m  tree crowns, building footprints and shadows (12 x 12 per Landsat pixel)

Contents: Sentinel-2 summer composite, canopy and building rasters, sun position, shadow casting.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio import features
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds
from rasterio.windows import transform as window_transform

from . import config as C
from .grid import GRID, Grid
from .s01_landsat import GDAL_ENV

S_FACTOR, D_FACTOR = 3, 12
SGRID = Grid(GRID.left, GRID.bottom, GRID.right, GRID.top, C.PIXEL / S_FACTOR)
DGRID = Grid(GRID.left, GRID.bottom, GRID.right, GRID.top, C.PIXEL / D_FACTOR)
D_PER_S = D_FACTOR // S_FACTOR  # 4 x 4 cells of 2.5 m in one 10 m cell
FINE_DIR = C.INTERIM / "fine"

LAT, LON = 41.30, 69.28  # city centre, for the sun position
UTC_OFFSET_H = 5

# --- Sentinel-2 ---------------------------------------------------------------------------------------------
S2_COLLECTION = "sentinel-2-l2a"
S2_TILE = "42TWL"  # the one MGRS tile that contains the whole study window
S2_BANDS = ("B02", "B03", "B04", "B08", "B8A", "B11", "B12")
S2_YEAR = 2026
S2_SCENES = 8
S2_CLEAR_SCL = (2, 4, 5, 6, 7)  # dark area, vegetation, not vegetated, water, unclassified
S2_OFFSET, S2_SCALE = -1000.0, 1e-4  # processing baseline >= 04.00: reflectance = (DN - 1000) / 10000
# narrow-to-broadband albedo weights for Sentinel-2 MSI (Bonafoni & Sekertekin 2020, IEEE GRSL 17(9))
S2_ALBEDO = {"B02": 0.2266, "B03": 0.1236, "B04": 0.1573, "B08": 0.3417, "B11": 0.1170, "B12": 0.0338}
S2_RAW = C.RAW / "sentinel2"

_tokens: dict[str, tuple[str, float]] = {}


def _token(collection: str) -> str:
    import time
    tok = _tokens.get(collection)
    if tok is None or tok[1] - time.time() < 300:
        body = requests.get(f"{C.SAS_TOKEN_URL}/{collection}", timeout=60).json()
        tok = (body["token"], datetime.fromisoformat(body["msft:expiry"].replace("Z", "+00:00")).timestamp())
        _tokens[collection] = tok
    return tok[0]


def _s2_bounds() -> tuple[float, float, float, float]:
    """Study window snapped outwards to the 20 m Sentinel-2 lattice, with a one-pixel margin."""
    left, bottom, right, top = GRID.bounds
    return (math.floor(left / 20) * 20 - 20, math.floor(bottom / 20) * 20 - 20,
            math.ceil(right / 20) * 20 + 20, math.ceil(top / 20) * 20 + 20)


def _s2_read(href: str) -> tuple[np.ndarray, rasterio.Affine]:
    for attempt in range(4):
        try:
            with rasterio.Env(**GDAL_ENV):
                with rasterio.open(f"{href}?{_token(S2_COLLECTION)}") as src:
                    if src.crs.to_string() != C.CRS:
                        raise ValueError(f"unexpected CRS {src.crs}")
                    win = from_bounds(*_s2_bounds(), src.transform).round_offsets().round_lengths()
                    return src.read(1, window=win), window_transform(win, src.transform)
        except rasterio.errors.RasterioIOError:
            if attempt == 3:
                raise
            _tokens.pop(S2_COLLECTION, None)
    raise RuntimeError("unreachable")


def s2_search(year: int = S2_YEAR) -> list[dict]:
    body = {"collections": [S2_COLLECTION], "bbox": list(C.BBOX_LONLAT), "limit": 200,
            "datetime": f"{year}-06-01T00:00:00Z/{year}-08-31T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": 20}, "s2:mgrs_tile": {"eq": S2_TILE}}}
    r = requests.post(f"{C.STAC_API}/search", json=body, timeout=120)
    r.raise_for_status()
    return sorted(r.json()["features"], key=lambda f: f["properties"]["eo:cloud_cover"])


def s2_composite(force: bool = False) -> dict[str, np.ndarray]:
    """Median surface reflectance of the clearest summer scenes, on SGRID (float32, NaN = no data)."""
    S2_RAW.mkdir(parents=True, exist_ok=True)
    out = S2_RAW / f"composite_{S2_YEAR}.npz"
    if out.exists() and not force:
        z = np.load(out)
        print(f"Sentinel-2 composite: cached, scenes {list(z['scenes'])}")
        return {b: z[b].astype("float32") * S2_SCALE for b in S2_BANDS}
    # 1. rank candidate scenes by the clear share of the study window (20 m scene classification)
    cands = []
    for item in s2_search()[:24]:
        scl, _ = _s2_read(item["assets"]["SCL"]["href"])
        clear = np.isin(scl, S2_CLEAR_SCL)
        cands.append((float(clear.mean()), float((scl > 0).mean()), item, clear))
        if sum(c[0] >= 0.99 for c in cands) >= S2_SCENES:
            break
    cands = sorted([c for c in cands if c[1] > 0.999], key=lambda c: -c[0])[:S2_SCENES]
    items = [c[2] for c in cands]
    masks20 = [c[3] for c in cands]
    for share, _, item, _ in cands:
        print(f"  {item['id']}  clear share {share:.3f}")
    # 2. per band: masked median over the scenes, then onto SGRID (the Sentinel-2 lattice is shifted by 5 m)
    res = {}
    for band in S2_BANDS:
        with ThreadPoolExecutor(4) as pool:
            reads = list(pool.map(lambda it: _s2_read(it["assets"][band]["href"]), items))
        tr = reads[0][1]
        k = int(round(20 / tr.a))  # 2 for the 10 m bands, 1 for the 20 m bands
        stack = np.stack([np.where((dn > 0) & np.kron(m, np.ones((k, k), bool))[: dn.shape[0], : dn.shape[1]],
                                   dn.astype("float32"), np.nan) for (dn, _), m in zip(reads, masks20)])
        with np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            med = np.nanmedian(stack, axis=0)
        del stack, reads
        dst = np.full(SGRID.shape, np.nan, "float32")
        reproject(med, dst, src_transform=tr, src_crs=C.CRS, src_nodata=np.nan, dst_transform=SGRID.transform,
                  dst_crs=C.CRS, dst_nodata=np.nan, resampling=Resampling.bilinear)
        res[band] = np.clip(dst + S2_OFFSET, 0, 10000)
        print(f"  {band}: median reflectance {np.nanmedian(res[band]) * S2_SCALE:.3f}", flush=True)
    np.savez_compressed(out, scenes=np.array([i["id"] for i in items]),
                        **{b: np.nan_to_num(res[b], nan=0).astype("uint16") for b in S2_BANDS})
    return {b: res[b] * S2_SCALE for b in S2_BANDS}


def s2_indices(b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def nd(x, y):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(x + y > 0, (x - y) / (x + y), np.nan).astype("float32")

    valid = b["B04"] + b["B08"] > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        bsi = ((b["B11"] + b["B04"]) - (b["B08"] + b["B02"])) / ((b["B11"] + b["B04"]) + (b["B08"] + b["B02"]))
    albedo = sum(w * b[k] for k, w in S2_ALBEDO.items())
    return dict(ndvi=nd(b["B08"], b["B04"]), ndmi=nd(b["B8A"], b["B11"]), ndbi=nd(b["B11"], b["B08"]),
                mndwi=nd(b["B03"], b["B11"]), bsi=np.where(valid, bsi, np.nan).astype("float32"),
                albedo=np.where(valid, albedo, np.nan).astype("float32"))


# --- 2.5 m rasters ----------------------------------------------------------------------------------------------
def canopy_height_dgrid() -> np.ndarray:
    """Tree height (m, uint8) on DGRID from the 1 m Meta / WRI canopy-height model.

    A 2.5 m cell is canopy if at least half of its 1 m pixels are 3 m or taller; its height is the mean
    height of those pixels. Cells that are not canopy are 0.
    """
    out = np.zeros(DGRID.shape, "uint8")
    for path in sorted((C.RAW / "chm").glob("*.tif")):
        with rasterio.open(path) as src:
            b = transform_bounds(C.CRS, src.crs, *DGRID.bounds, densify_pts=21)
            inter = (max(b[0], src.bounds.left), max(b[1], src.bounds.bottom), min(b[2], src.bounds.right), min(b[3], src.bounds.top))
            if inter[0] >= inter[2] or inter[1] >= inter[3]:
                continue
            win = from_bounds(*inter, src.transform).round_offsets().round_lengths()
            h = src.read(1, window=win)
            tr, crs = src.window_transform(win), src.crs
            wb = rasterio.windows.bounds(win, src.transform)
        ub = transform_bounds(crs, C.CRS, *wb, densify_pts=21)
        dwin = from_bounds(*ub, DGRID.transform).round_offsets().round_lengths()
        r0, c0 = max(int(dwin.row_off), 0), max(int(dwin.col_off), 0)
        r1, c1 = min(int(dwin.row_off + dwin.height), DGRID.height), min(int(dwin.col_off + dwin.width), DGRID.width)
        dtr = DGRID.transform * rasterio.Affine.translation(c0, r0)
        tall = h >= 3
        parts = []
        for source in (tall.astype("uint8") * 100, np.where(tall, h, 0).astype("uint8")):
            dst = np.zeros((r1 - r0, c1 - c0), "float32")
            reproject(source, dst, src_transform=tr, src_crs=crs, dst_transform=dtr, dst_crs=C.CRS,
                      resampling=Resampling.average, num_threads=8)
            parts.append(dst)
        share, hsum = parts
        with np.errstate(invalid="ignore", divide="ignore"):
            height = np.where(share >= 50, np.clip(np.rint(hsum / (share / 100)), 3, 255), 0).astype("uint8")
        np.maximum(out[r0:r1, c0:c1], height, out=out[r0:r1, c0:c1])
        print(f"    {path.name}: {h.shape[1]} x {h.shape[0]} px", flush=True)
    return out


def rasterize_dgrid(shapes, dtype: str = "uint8") -> np.ndarray:
    """Burn (geometry, value) pairs onto DGRID; later shapes overwrite earlier ones."""
    shapes = [(g, int(v)) for g, v in shapes if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros(DGRID.shape, dtype)
    return features.rasterize(shapes, out_shape=DGRID.shape, transform=DGRID.transform, fill=0, dtype=dtype)


def to_sgrid(a: np.ndarray, func=np.mean) -> np.ndarray:
    """Aggregate a DGRID array to SGRID (4 x 4 blocks)."""
    h, w = SGRID.shape
    return func(a.reshape(h, D_PER_S, w, D_PER_S), axis=(1, 3), dtype="float32")


def default_height(building: pd.Series) -> pd.Series:
    """Fallback height by OSM building type where neither OSM tags nor GHSL give one."""
    table = {"apartments": 15, "residential": 12, "dormitory": 12, "hotel": 18, "office": 15, "commercial": 9,
             "retail": 6, "industrial": 8, "warehouse": 8, "school": 9, "university": 12, "hospital": 12,
             "house": 4, "detached": 4, "garage": 3, "garages": 3, "shed": 3, "roof": 4, "kiosk": 3, "hut": 3}
    return building.map(table).fillna(5.0)


# --- sun and shadows ------------------------------------------------------------------------------------------------
def sun_position(when_utc: datetime, lat: float = LAT, lon: float = LON) -> tuple[float, float]:
    """Solar elevation and azimuth (degrees; azimuth clockwise from north). NOAA low-accuracy equations."""
    doy = when_utc.timetuple().tm_yday
    hour = when_utc.hour + when_utc.minute / 60 + when_utc.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                       - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    ha = math.radians((hour * 60 + eqtime + 4 * lon) / 4 - 180)  # hour angle from true solar time
    la = math.radians(lat)
    elevation = math.asin(math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha))
    azimuth = math.atan2(math.sin(ha), math.cos(ha) * math.sin(la) - math.tan(decl) * math.cos(la)) + math.pi
    return math.degrees(elevation), math.degrees(azimuth) % 360


def local_time(month: int, day: int, hour: float, year: int = S2_YEAR) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc) + timedelta(hours=hour - UTC_OFFSET_H)


def cast_shadows(height: np.ndarray, elevation_deg: float, azimuth_deg: float, cell: float, max_height: float = 150.0,
                 receiver_m: float = 0.0) -> np.ndarray:
    """Shadow mask for a surface model.

    height   obstacle height above ground in metres (0 = open ground), any real dtype
    returns  bool array: True where a ray from the cell (at receiver_m above ground) towards the sun
             is blocked by an obstacle in another cell

    Shift-and-compare ray marching: step k looks k cells towards the sun and asks whether the obstacle
    there is taller than the ray, which has risen by k * step length * tan(elevation).
    """
    if elevation_deg <= 0:
        return np.ones(height.shape, bool)
    az = math.radians(azimuth_deg)
    ux, uy = math.sin(az), math.cos(az)  # unit vector towards the sun: east, north
    scale = max(abs(ux), abs(uy))
    sx, sy = ux / scale, uy / scale  # cells per step along columns (east) and rows (north)
    rise = cell / scale * math.tan(math.radians(elevation_deg))  # metres per step
    # heights in decimetres as int16: a third of the memory of float32 on the 2.5 m city grid
    h = np.rint(np.minimum(height, max_height).astype("float32") * 10).astype("int16")
    steps = int(math.ceil(float(h.max()) / 10 / rise))
    shade = np.zeros(h.shape, bool)
    rows, cols = h.shape
    for k in range(1, steps + 1):
        dc, dr = int(round(k * sx)), -int(round(k * sy))  # look at [r + dr, c + dc]
        r0, r1 = max(0, -dr), min(rows, rows - dr)
        c0, c1 = max(0, -dc), min(cols, cols - dc)
        if r0 >= r1 or c0 >= c1:
            break
        ray = int(round((k * rise + receiver_m) * 10))
        shade[r0:r1, c0:c1] |= h[r0 + dr:r1 + dr, c0 + dc:c1 + dc] > ray
    return shade
