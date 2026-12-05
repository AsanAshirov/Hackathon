"""Read-only helpers for a backend: everything the ML outputs know about a point or a district.

    from uhi.query import point_profile, district_profile, layers
    point_profile(69.2812, 41.2579)          # lon, lat (WGS 84)
    district_profile("Sergeli")

    python -m uhi.query 69.2812 41.2579      # same, as JSON on stdout

Only files in outputs/ are read (no raw data needed), so this works on a fresh clone.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from shapely.geometry import Point

from . import config as C

RASTERS, TABLES, VECTORS = C.OUT / "rasters", C.OUT / "tables", C.OUT / "vectors"
_TO_UTM = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True)

POINT_LAYERS = {  # raster name -> key in the answer
    "lst_c_core2026_mean": "lst_summer_2026_c",
    "mean_anomaly_c": "anomaly_vs_city_median_c",
    "anomaly_sd_c": "anomaly_between_date_sd_c",
    "hot_frequency": "hot_frequency",
    "persistent_hotspot": "persistent_hotspot_class",
    "n_clear_obs": "clear_observations",
    "priority_score": "priority_score",
    "model_prediction_c": "model_fitted_anomaly_c",
    "model_residual_c": "model_residual_c",
    "ndvi_mean": "ndvi",
    "bsi_mean": "bare_soil_index",
    "albedo_mean": "albedo",
    "canopy_frac": "tree_canopy_share",
    "bldg_frac": "building_share",
    "road_frac": "road_share",
    "pop_per_cell": "residents_per_30m_cell",
    "scenario_canopy_plus10_delta_c": "what_if_plus10pp_canopy_delta_c",
    "anomaly_trend_c_per_decade": "anomaly_trend_c_per_decade",
    "anomaly_change_c": "anomaly_change_since_2013_2017_c",
    "hot_change_class": "hot_change_class",
    "street_heat_c": "street_level_anomaly_10m_modelled_c",
    "street_shade": "street_level_shade_share",
    "street_canopy": "street_level_tree_canopy_share",
    "afternoon_anomaly_c": "afternoon_anomaly_modis_1km_c",
    "evening_anomaly_c": "evening_anomaly_modis_1km_c",
    "night_anomaly_c": "night_anomaly_modis_1km_c",
    "day_night_class": "day_night_class",
}
DAY_NIGHT_CLASS = {0: "neither", 1: "hot by day and warm at night", 2: "hot by day, cools at night", 3: "warm at night only"}
HOT_CLASS = {0: "not a persistent hotspot", 1: "persistent hot", 2: "persistent very hot"}
CHANGE_CLASS = {0: "no class", 1: "emerging hotspot", 2: "persistent in both periods", 3: "faded hotspot"}


@lru_cache(maxsize=None)
def _raster(name: str):
    path = RASTERS / f"{name}.tif"
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        a = src.read(1)
        if src.scales[0] != 1:  # scaled integers (the 10 m street-level rasters) -> real values
            a = np.where(a == src.nodata, np.nan, a.astype("float32") * src.scales[0]).astype("float32")
            return a, src.transform, None
        return a, src.transform, src.nodata


@lru_cache(maxsize=None)
def _vector(name: str) -> gpd.GeoDataFrame:
    return gpd.read_file(VECTORS / f"{name}.geojson").to_crs(C.CRS)


def layers() -> list[dict]:
    """The web manifest: one entry per map layer with file, unit and legend."""
    return json.loads((C.OUT / "web" / "manifest.json").read_text())["layers"]


def _sample(name: str, x: float, y: float):
    r = _raster(name)
    if r is None:
        return None
    arr, tr, nodata = r
    col, row = ~tr * (x, y)
    row, col = int(np.floor(row)), int(np.floor(col))
    if not (0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]):
        return None
    v = arr[row, col]
    if (nodata is not None and not np.isnan(nodata) and v == nodata) or (np.issubdtype(arr.dtype, np.floating) and np.isnan(v)):
        return None
    return round(float(v), 3)


def point_profile(lon: float, lat: float) -> dict:
    """Layer values, district, hotspot, priority cell, factor contributions and dates for one point."""
    x, y = _TO_UTM.transform(lon, lat)
    pt = Point(x, y)
    out: dict = dict(lon=lon, lat=lat, inside_city=False)
    d = _vector("districts_stats")
    hit = d[d.contains(pt)]
    if hit.empty:
        return out
    out["inside_city"] = True
    out["district"] = hit.iloc[0]["name"]
    out["values"] = {key: _sample(name, x, y) for name, key in POINT_LAYERS.items() if _raster(name) is not None}
    v = out["values"]
    if v.get("persistent_hotspot_class") is not None:
        v["persistent_hotspot_class"] = HOT_CLASS[int(v["persistent_hotspot_class"])]
    if "hot_change_class" in v:
        v["hot_change_class"] = CHANGE_CLASS[int(v["hot_change_class"] or 0)]
    if "day_night_class" in v:
        v["day_night_class"] = DAY_NIGHT_CLASS[int(v["day_night_class"] or 0)]

    groups = json.loads((C.OUT / "models" / "features.json").read_text())["groups"]
    contrib = {}
    for g in sorted(set(groups.values())):
        val = _sample(f"shap_{g.split(' ')[0].replace('-', '')}_c", x, y)
        if val is not None:
            contrib[g] = val
    out["factor_contributions_c"] = dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))
    out["factor_note"] = "TreeSHAP contributions of a predictive model to the LST anomaly; associations, not causes"

    scenes = pd.read_csv(TABLES / "scenes.csv").sort_values("date")
    out["lst_by_date_c"] = {r.date: _sample(f"lst_c_{r.date.replace('-', '')}", x, y) for r in scenes.itertuples()}
    out["anomaly_by_date_c"] = {r.date: _sample(f"anomaly_c_{r.date.replace('-', '')}", x, y) for r in scenes.itertuples()}

    h = _vector("hotspots")
    inside = h[h.contains(pt)]
    if len(inside):
        r = inside.iloc[0]
        out["hotspot"] = {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in
                          ("hotspot_id", "rank_hazard", "surface_type", "area_ha", "mean_anomaly_c", "mean_hot_frequency", "population")}
    else:
        dist = h.distance(pt)
        out["nearest_hotspot"] = dict(hotspot_id=int(h.loc[dist.idxmin(), "hotspot_id"]), distance_m=round(float(dist.min())))

    p = _vector("priority_grid")
    cell = p[p.contains(pt)]
    if len(cell):
        r = cell.iloc[0]
        out["priority_cell"] = dict(
            rank=int(r["priority_rank"]), of=int(len(p)), score=float(r["priority_score"]), priority_class=r["priority_class"],
            robust=bool(r["robust_priority"]), heat=float(r["H"]), exposure=float(r["E"]), green_gap=float(r["G"]),
            residents=round(float(r["population"])), action=r["action"])
    out["caveat"] = "Surface temperature at about 11:04 local time from Landsat (100 m thermal pixels); not air temperature."
    return out


def district_profile(name: str) -> dict:
    """Composite statistics, per-date statistics, priority and scenario numbers for one district."""
    d = _vector("districts_stats")
    row = d[d["name"].str.lower() == name.lower()]
    if row.empty:
        raise KeyError(f"unknown district {name!r}; available: {sorted(d['name'])}")
    name = row.iloc[0]["name"]
    stats_ = pd.read_csv(TABLES / "district_stats.csv")
    by_date = stats_[(stats_.district == name) & (stats_.scope != "composite")]
    scen = pd.read_csv(TABLES / "scenario_canopy.csv")
    out = dict(
        district=name,
        composite={k: (v.item() if hasattr(v, "item") else v) for k, v in row.iloc[0].drop("geometry").items()},
        by_date=by_date.drop(columns=["district"]).round(3).to_dict("records"),
        what_if_canopy=scen[scen.scope == name].round(3).to_dict("records"),
        top_hotspots=pd.read_csv(TABLES / "hotspots_ranked.csv").query("district == @name").head(10).round(3).to_dict("records"),
        top_priority_cells=pd.read_csv(TABLES / "priority_ranked.csv").query("district == @name").head(10).round(3).to_dict("records"),
    )
    trend = TABLES / "district_trends.csv"
    if trend.exists():
        t = pd.read_csv(trend)
        out["trend_since_2013"] = t[t.district == name].round(3).to_dict("records")[0]
        by_year = pd.read_csv(TABLES / "district_anomaly_by_year.csv")
        out["anomaly_by_year"] = by_year[by_year.district == name].drop(columns="district").round(3).to_dict("records")
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(point_profile(float(sys.argv[1]), float(sys.argv[2])), indent=1, default=str, ensure_ascii=False))
    elif len(sys.argv) == 2:
        print(json.dumps(district_profile(sys.argv[1]), indent=1, default=str, ensure_ascii=False)[:3000])
    else:
        print(__doc__)
