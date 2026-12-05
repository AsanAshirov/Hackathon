"""Step 3 - bring every ancillary dataset onto the shared 30 m grid.

Each output is a float32 GeoTIFF in data/interim/layers/ aligned pixel-for-pixel
with the Landsat windows:

    OSM (vector -> 5 m rasterisation -> block mean)
        bldg_frac, bldg_large_frac, road_frac, water_frac, park_frac, industrial_frac,
        dist_water_m, dist_park_m, dist_major_road_m
    ESA WorldCover 2021 v200 (10 m -> class shares)
        wc_tree, wc_shrub, wc_grass, wc_crop, wc_built, wc_bare, wc_water, wc_mode
    GHSL R2023A (100 m, Mollweide)      ghsl_height_m, ghsl_built_frac
    WorldPop R2025A 2026 (3 arc-sec)    pop_worldpop_per_cell (people per 30 m cell, comparison only)
    official district totals            pop_per_cell: 2025 district population spread over residential
                                        built volume (OSM footprints x GHSL height, industrial land removed)
    Meta / WRI canopy height v2 (1 m)   canopy_frac (share of cell with height >= 3 m), canopy_height_m
    Copernicus DEM GLO-30               elevation_m
    districts                           district_id (1..12, 0 = outside the city)
"""
from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

from . import config as C
from .grid import GRID, Grid, block_reduce

LAYERS = C.INTERIM / "layers"
OSM = C.INTERIM / "osm"
SUPER = 6  # 30 m / 6 = 5 m rasterisation lattice
CANOPY_MIN_HEIGHT_M = 3

# assumed carriageway half-widths (m) by OSM highway class - used only to turn lines into paved area
ROAD_HALF_WIDTH = {
    "motorway": 12, "trunk": 12, "primary": 10, "secondary": 8, "tertiary": 6,
    "motorway_link": 5, "trunk_link": 5, "primary_link": 5, "secondary_link": 4, "tertiary_link": 4,
    "unclassified": 4, "residential": 3.5, "living_street": 3, "service": 2.5,
}
MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary"}
WATERWAY_HALF_WIDTH = {"river": 15, "canal": 5, "stream": 2, "drain": 1.5, "riverbank": 0}


def save(name: str, arr: np.ndarray, nodata=np.nan) -> None:
    LAYERS.mkdir(parents=True, exist_ok=True)
    arr = arr.astype("float32")
    with rasterio.open(LAYERS / f"{name}.tif", "w", **GRID.profile("float32", nodata)) as dst:
        dst.write(arr, 1)
        dst.set_band_description(1, name)
    finite = arr[np.isfinite(arr)]
    print(f"  {name:20s} min {finite.min():10.3f}  mean {finite.mean():10.3f}  max {finite.max():10.3f}  "
          f"valid {finite.size / arr.size:6.1%}")


def load(name: str) -> np.ndarray:
    with rasterio.open(LAYERS / f"{name}.tif") as src:
        return src.read(1)


def _fine_grid() -> Grid:
    return Grid(GRID.left, GRID.bottom, GRID.right, GRID.top, GRID.res / SUPER)


def cover_fraction(geoms) -> np.ndarray:
    """Share of each 30 m cell covered by the geometries (5 m rasterisation, block mean)."""
    fine = _fine_grid()
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(GRID.shape, "float32")
    mask = features.rasterize(((g, 1) for g in geoms), out_shape=fine.shape, transform=fine.transform,
                              fill=0, dtype="uint8", all_touched=False)
    return block_reduce(mask.astype("float32"), SUPER, np.mean)


def distance_m(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance (m) from every cell to the nearest True cell."""
    if not mask.any():
        return np.full(mask.shape, np.nan, "float32")
    return (ndimage.distance_transform_edt(~mask) * GRID.res).astype("float32")


def polys(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]


def osm_layers() -> None:
    print("OSM layers")
    b = polys(gpd.read_parquet(OSM / "buildings.parquet")).to_crs(C.CRS)
    save("bldg_frac", cover_fraction(b.geometry))
    # large single roofs (halls, warehouses, markets): where metal roofing can bias LST low
    save("bldg_large_frac", cover_fraction(b.geometry[b.area >= 2000]))

    r = gpd.read_parquet(OSM / "roads.parquet").to_crs(C.CRS)
    r = r[r.geometry.geom_type.isin(["LineString", "MultiLineString"])]
    half = r["highway"].map(ROAD_HALF_WIDTH).fillna(3.0)
    save("road_frac", cover_fraction(r.geometry.buffer(half, cap_style="flat")))
    major = r[r["highway"].isin(MAJOR_ROADS)]
    save("dist_major_road_m", distance_m(cover_fraction(major.geometry.buffer(8)) > 0))

    w = gpd.read_parquet(OSM / "water.parquet").to_crs(C.CRS)
    wl = w[w.geometry.geom_type.isin(["LineString", "MultiLineString"])]
    wl_half = wl["waterway"].map(WATERWAY_HALF_WIDTH).fillna(2.0).clip(lower=1.0)
    water_geoms = list(polys(w).geometry) + list(wl.geometry.buffer(wl_half))
    wf = cover_fraction(water_geoms)
    save("water_frac", wf)
    save("dist_water_m", distance_m(wf > 0))

    g = polys(gpd.read_parquet(OSM / "green.parquet")).to_crs(C.CRS)
    save("park_frac", cover_fraction(g.geometry))
    big = g[g.area >= 10_000]  # green spaces of at least 1 ha (the 3-30-300 rule's "300")
    save("dist_park_m", distance_m(cover_fraction(big.geometry) > 0.5))

    i = polys(gpd.read_parquet(OSM / "industrial.parquet")).to_crs(C.CRS)
    save("industrial_frac", cover_fraction(i.geometry))
    special_land_use()


def special_land_use() -> None:
    """Airfield and construction land: used only to label hotspots and to pick an action,
    never as model features (both are subsets of industrial_frac)."""
    i = polys(gpd.read_parquet(OSM / "industrial.parquet")).to_crs(C.CRS)
    save("airfield_frac", cover_fraction(i.geometry[i["aeroway"].notna()]))
    save("construction_frac", cover_fraction(i.geometry[i["landuse"].isin(["construction", "brownfield"])]))


def districts_layer() -> None:
    print("districts")
    d = gpd.read_file(C.OUT / "vectors" / "districts.geojson").to_crs(C.CRS)
    ras = features.rasterize(((geom, int(i)) for geom, i in zip(d.geometry, d.district_id)),
                             out_shape=GRID.shape, transform=GRID.transform, fill=0, dtype="uint8")
    save("district_id", ras, nodata=None)


def _warp(path, resampling: Resampling, band: int = 1) -> np.ndarray:
    dst = np.full(GRID.shape, np.nan, "float32")
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, band), dst, dst_transform=GRID.transform, dst_crs=C.CRS,
                  dst_nodata=np.nan, resampling=resampling)
    return dst


def worldcover_layers() -> None:
    print("ESA WorldCover 2021 v200")
    raw = C.RAW / "worldcover" / "worldcover_2021_v200_window.tif"
    if not raw.exists():
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5"):
            with rasterio.open(C.WORLDCOVER_URL) as src:
                w, s, e, n = C.BBOX_LONLAT
                win = from_bounds(w - 0.02, s - 0.02, e + 0.02, n + 0.02, src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win)
                prof = src.profile | dict(height=arr.shape[0], width=arr.shape[1], transform=src.window_transform(win),
                                          compress="deflate", driver="GTiff")
                prof.pop("blockxsize", None), prof.pop("blockysize", None), prof.pop("tiled", None)
        raw.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(raw, "w", **prof) as dst:
            dst.write(arr, 1)
    fine = Grid(GRID.left, GRID.bottom, GRID.right, GRID.top, GRID.res / 3)  # 10 m
    cls = np.zeros(fine.shape, "uint8")
    with rasterio.open(raw) as src:
        reproject(rasterio.band(src, 1), cls, dst_transform=fine.transform, dst_crs=C.CRS,
                  resampling=Resampling.nearest)
    names = {10: "wc_tree", 20: "wc_shrub", 30: "wc_grass", 40: "wc_crop", 50: "wc_built", 60: "wc_bare", 80: "wc_water"}
    stack = []
    for code, name in names.items():
        frac = block_reduce((cls == code).astype("float32"), 3, np.mean)
        stack.append(frac)
        save(name, frac)
    codes = np.array(list(names))
    save("wc_mode", codes[np.argmax(np.stack(stack), axis=0)].astype("float32"))


def ghsl_layers() -> None:
    print("GHSL R2023A")
    h = next((C.RAW / "ghsl").glob("GHS_BUILT_H*/*.tif"))
    s = next((C.RAW / "ghsl").glob("GHS_BUILT_S*/*.tif"))
    height = _warp(h, Resampling.bilinear)
    save("ghsl_height_m", np.clip(height, 0, None))
    built = _warp(s, Resampling.bilinear) / 10_000.0  # m2 of built surface per 100 m cell -> share
    save("ghsl_built_frac", np.clip(built, 0, 1))


def worldpop_layer() -> None:
    print("WorldPop R2025A 2026")
    path = next((C.RAW / "worldpop").glob("uzb_pop_2026*.tif"))
    w, s, e, n = C.BBOX_LONLAT
    with rasterio.open(path) as src:
        win = from_bounds(w - 0.05, s - 0.05, e + 0.05, n + 0.05, src.transform).round_offsets().round_lengths()
        pop = src.read(1, window=win).astype("float64")
        tr = src.window_transform(win)
        pop[pop == src.nodata] = 0.0
        pop[pop < 0] = 0.0
        # people per pixel -> people per m2 (pixel area shrinks with latitude)
        rows = np.arange(pop.shape[0])
        lat_top = tr.f + rows * tr.e
        lat_bot = lat_top + tr.e
        R = 6_371_008.8
        area = (R ** 2) * math.radians(abs(tr.a)) * np.abs(np.sin(np.radians(lat_top)) - np.sin(np.radians(lat_bot)))
        density = pop / area[:, None]
        dst = np.zeros(GRID.shape, "float32")
        reproject(density.astype("float32"), dst, src_transform=tr, src_crs=src.crs, dst_transform=GRID.transform,
                  dst_crs=C.CRS, resampling=Resampling.bilinear)
    save("pop_worldpop_per_cell", dst * GRID.res ** 2)


def population_layer() -> None:
    """Dasymetric population: official district totals distributed by residential built volume.

    WorldPop's district totals disagree with official statistics by a factor of 0.3 to 3.7
    (see outputs/tables/population_check.csv), which would send a people-weighted priority
    to the wrong districts. Within a district the weight of a cell is
        GHSL gross building height (m3 of building per m2 of ground)
        x share of the OSM footprint that is not a large single roof (>= 2000 m2)
        x (1 - share of industrial / commercial / transport land use).
    """
    import pandas as pd
    print("population (official district totals, dasymetric)")
    d = gpd.read_file(C.OUT / "vectors" / "districts.geojson")
    did = load("district_id").astype(int)
    bldg, large, ind, height = load("bldg_frac"), load("bldg_large_frac"), load("industrial_frac"), load("ghsl_height_m")
    with np.errstate(invalid="ignore", divide="ignore"):
        res_share = np.where(bldg > 0.01, np.clip((bldg - large) / bldg, 0, 1), 1.0)
    weight = np.nan_to_num(height) * res_share * (1 - np.clip(ind, 0, 1))
    wp = load("pop_worldpop_per_cell")
    pop = np.zeros(GRID.shape, "float64")
    rows = []
    for i, name in zip(d.district_id, d.name):
        sel = did == i
        total = C.DISTRICT_POPULATION_2025[name]
        pop[sel] = total * weight[sel] / weight[sel].sum()
        rows.append(dict(district=name, official_2025=total, worldpop_2026=float(np.nansum(wp[sel])),
                         worldpop_to_official=float(np.nansum(wp[sel]) / total),
                         within_district_r_30m=float(np.corrcoef(pop[sel], np.nan_to_num(wp[sel]))[0, 1])))
    tbl = pd.DataFrame(rows)
    (C.OUT / "tables").mkdir(parents=True, exist_ok=True)
    tbl.to_csv(C.OUT / "tables" / "population_check.csv", index=False)
    print(tbl.round(2).to_string(index=False))
    save("pop_per_cell", pop)


DEM_URL = ("https://elevationeuwest.blob.core.windows.net/copernicus-dem/COP30_hh/"
           "Copernicus_DSM_COG_10_N41_00_E069_00_DEM.tif")


def dem_layer() -> None:
    print("Copernicus DEM GLO-30")
    import requests
    raw = C.RAW / "dem" / "cop_dem_glo30_window.tif"
    if not raw.exists():
        token = requests.get(f"{C.SAS_TOKEN_URL}/cop-dem-glo-30", timeout=60).json()["token"]
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5"):
            with rasterio.open(f"{DEM_URL}?{token}") as src:
                w, s_, e, n = C.BBOX_LONLAT
                win = from_bounds(w - 0.02, s_ - 0.02, e + 0.02, n + 0.02, src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win)
                prof = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=arr.dtype,
                            crs=src.crs, transform=src.window_transform(win), compress="deflate")
        raw.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(raw, "w", **prof) as dst:
            dst.write(arr, 1)
    save("elevation_m", _warp(raw, Resampling.bilinear))


def canopy_layers() -> None:
    print("Meta / WRI canopy height v2 (1 m)")
    frac_sum = np.zeros(GRID.shape, "float64")
    h_sum = np.zeros(GRID.shape, "float64")
    n = np.zeros(GRID.shape, "float64")
    for path in sorted((C.RAW / "chm").glob("*.tif")):
        with rasterio.open(path) as src:
            b = transform_bounds(C.CRS, src.crs, *GRID.bounds, densify_pts=21)
            inter = (max(b[0], src.bounds.left), max(b[1], src.bounds.bottom),
                     min(b[2], src.bounds.right), min(b[3], src.bounds.top))
            if inter[0] >= inter[2] or inter[1] >= inter[3]:
                continue
            win = from_bounds(*inter, src.transform).round_offsets().round_lengths()
            h = src.read(1, window=win)
            tr = src.window_transform(win)
            crs = src.crs
        for source, acc in (((h >= CANOPY_MIN_HEIGHT_M).astype("float32"), frac_sum), (h.astype("float32"), h_sum)):
            dst = np.full(GRID.shape, np.nan, "float32")
            reproject(source, dst, src_transform=tr, src_crs=crs, dst_transform=GRID.transform, dst_crs=C.CRS,
                      dst_nodata=np.nan, resampling=Resampling.average)
            ok = np.isfinite(dst)
            acc[ok] += dst[ok]
            if acc is frac_sum:
                n[ok] += 1
        print(f"    {path.name}: window {h.shape[1]} x {h.shape[0]} px")
    with np.errstate(invalid="ignore", divide="ignore"):
        save("canopy_frac", np.where(n > 0, frac_sum / n, np.nan))
        save("canopy_height_m", np.where(n > 0, h_sum / n, np.nan))


def main() -> None:
    districts_layer()
    osm_layers()
    worldcover_layers()
    ghsl_layers()
    worldpop_layer()
    population_layer()
    dem_layer()
    canopy_layers()
    d = load("district_id")
    pop = load("pop_per_cell")
    print(f"population inside the 12 districts: {np.nansum(pop[d > 0]):,.0f}")


if __name__ == "__main__":
    main()
