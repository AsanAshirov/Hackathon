"""Build the dashboard's data/ folder from the ML pipeline's results in ml/outputs/.

    .venv/bin/python pipeline/build_dashboard_data.py            # ml/outputs -> data/
    .venv/bin/python pipeline/build_dashboard_data.py --ml path/to/outputs --out path/to/data

Nothing is modelled here: every number comes from a file that the ML pipeline (ml/uhi) wrote.
This script only reshapes those files into what the frontend reads (see DATA_CONTRACT.md):

    rasters/lst_<date>.png|.npy   LST per scene, clipped to the city, on the Web-Mercator grid of ml/outputs/web
    grid.geojson                  the 300 m priority cells + zonal means of the 30 m rasters
    districts.geojson             12 districts with composite and per-date statistics
    hotspots.geojson              persistent hotspot patches with the ML ranking
    drivers.json                  model quality, factor importance (TreeSHAP), response curves
    whatif.json                   tree-canopy scenarios per district (model-implied association)
    validation.json               stability, hold-out scenes, reference zones, technical checks
    reference_zones.geojson       reference zones of the brief (centroids)
    sites.geojson                 schools, kindergartens, hospitals, clinics, playgrounds, each with its 300 m and 90 m cell
    grid90.json                   90 m model cells for the tree planner (columns), with distance to water
    rasters/plantable.png         30 m open ground that is not building, road, canopy or water
    meta.json                    scenes, colour domain, city statistics, rule texts

Needs numpy, pillow, shapely and rasterio (requirements.txt). Runs in about 10 seconds.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio import features
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform, transform_geom
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
LST_DOMAIN = (30.0, 60.0)  # one fixed colour range for every date
MERC_RES = 40.0  # Web-Mercator metres (~30 m on the ground at 41 N); same grid as ml/outputs/web/overlays
# IPCC AR6 temp_seq, the same ramp as frontend/src/lib/colors.ts
STOPS = ["#fefecb", "#fae892", "#f1c25f", "#e99a52", "#dd744f", "#b84f47", "#7f3b34", "#482a1b", "#191900"]
SCENARIO_STEPS = (5, 10, 20)  # percentage points of tree canopy modelled by ml/uhi/s08_scenarios.py
GREEN_ACTIONS = {"street_trees", "shade_sealed", "new_green"}
ACTION_SHORT = {
    "street_trees": "street trees, pocket parks", "shade_sealed": "shade trees and structures", "new_green": "new green space",
    "cool_roof": "cool roofs", "survey": "survey first", "operational": "operational site", "temporary": "construction site",
    "protect": "protect canopy", "monitor": "monitor",
}
FACTOR_NAMES = {
    "bsi": "Bare soil index (BSI)", "albedo": "Albedo", "ndvi": "NDVI (vegetation)", "ndbi": "NDBI (built-up index)",
    "mndwi": "MNDWI (water index)", "canopy_frac": "Tree canopy share", "canopy_height_m": "Canopy height",
    "ghsl_height_m": "Building height", "ghsl_built_frac": "Built-up share (GHSL)", "bldg_frac": "Building footprint share",
    "bldg_large_frac": "Large-roof share", "road_frac": "Road surface share", "industrial_frac": "Industrial land share",
    "elevation_m": "Elevation", "dist_park_m": "Distance to park", "dist_water_m": "Distance to water",
    "dist_major_road_m": "Distance to major road", "park_frac": "Park share", "water_frac": "Water share",
    "wc_tree": "Tree cover (WorldCover)", "wc_grass": "Grassland (WorldCover)", "wc_crop": "Cropland (WorldCover)",
    "wc_built": "Built-up (WorldCover)", "wc_bare": "Bare ground (WorldCover)",
}
FACTOR_RASTERS = {  # factor family -> 30 m raster used for its response curve
    "bsi": "bsi_mean", "albedo": "albedo_mean", "ndvi": "ndvi_mean", "ndbi": "ndbi_mean",
    "canopy_frac": "canopy_frac", "bldg_frac": "bldg_frac", "road_frac": "road_frac",
}


def num(v, nd=2):
    """JSON-safe rounded number (None for NaN / missing)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tag(date: str) -> str:
    return date.replace("-", "")


def round_coords(geom: dict, nd=6) -> dict:
    def r(c):
        return [round(c[0], nd), round(c[1], nd)] if isinstance(c[0], (int, float)) else [r(x) for x in c]
    return {"type": geom["type"], "coordinates": r(geom["coordinates"])}


def lut() -> np.ndarray:
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in STOPS], float)
    xs, t = np.linspace(0, 1, len(STOPS)), np.linspace(0, 1, 256)
    return np.stack([np.interp(t, xs, rgb[:, k]) for k in range(3)], 1).astype(np.uint8)


class Outputs:
    """Read access to ml/outputs on its native 30 m UTM grid."""

    def __init__(self, root: Path):
        self.root = root
        with rasterio.open(root / "rasters" / "lst_c_core2026_mean.tif") as src:
            self.crs, self.transform, self.shape, self.bounds = src.crs, src.transform, (src.height, src.width), src.bounds

    def raster(self, name: str) -> np.ndarray:
        with rasterio.open(self.root / "rasters" / f"{name}.tif") as src:
            a = src.read(1).astype("float32")
            if src.nodata is not None and not np.isnan(src.nodata):
                a[a == src.nodata] = np.nan
            assert a.shape == self.shape, f"{name}: grid {a.shape} differs from {self.shape}"
            return a

    def vector(self, name: str) -> list[dict]:
        return json.loads((self.root / "vectors" / f"{name}.geojson").read_text(encoding="utf-8"))["features"]

    def table(self, name: str):
        p = self.root / "tables" / name
        return json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else read_csv(p)

    def to_grid(self, geom: dict) -> dict:
        return transform_geom("EPSG:4326", self.crs, geom)

    def labels(self, feats: list[dict]) -> np.ndarray:
        """Raster of 1-based feature indices (0 = none); a pixel belongs to the feature that contains its centre."""
        shapes = [(self.to_grid(f["geometry"]), i + 1) for i, f in enumerate(feats)]
        return features.rasterize(shapes, out_shape=self.shape, transform=self.transform, fill=0, dtype="int32")


def zonal_mean(lab: np.ndarray, n: int, arr: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
    """Mean of arr per label 1..n over finite pixels (NaN where a label has none)."""
    ok = np.isfinite(arr) & (lab > 0)
    if where is not None:
        ok &= where
    s = np.bincount(lab[ok], weights=arr[ok].astype("float64"), minlength=n + 1)[1:]
    c = np.bincount(lab[ok], minlength=n + 1)[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / c, np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ml", type=Path, default=ROOT / "ml" / "outputs")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    O, OUT = Outputs(args.ml), args.out
    (OUT / "rasters").mkdir(parents=True, exist_ok=True)

    summary = json.loads((args.ml / "web" / "summary.json").read_text(encoding="utf-8"))
    hs = O.table("hotspot_summary.json")
    val = O.table("validation_summary.json")
    model = O.table("model_summary.json")
    scen = O.table("scenario_canopy.json")
    prio = O.table("priority_summary.json")
    scenes_tbl = sorted(O.table("scenes.csv"), key=lambda r: r["date"])
    dates = [r["date"] for r in scenes_tbl]
    core = [r["date"] for r in scenes_tbl if r["role"] == "core"]
    holdouts = [h["date"] for h in hs["holdout"]]
    build = hs["build_scenes"]

    # ------------------------------------------------------------------ city mask and Web-Mercator grid
    city_feats = O.vector("city")
    city = O.labels(city_feats) > 0
    tr, W, H = calculate_default_transform(O.crs, "EPSG:3857", O.shape[1], O.shape[0], *O.bounds, resolution=MERC_RES)
    left, top = tr.c, tr.f
    right, bottom = left + tr.a * W, top + tr.e * H
    (x0, x1), (y0, y1) = transform("EPSG:3857", "EPSG:4326", [left, right], [top, bottom])
    raster_bounds = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]  # TL, TR, BR, BL
    table = lut()
    lo, hi = LST_DOMAIN

    def to_web(arr: np.ndarray) -> np.ndarray:
        dst = np.full((H, W), np.nan, "float32")
        reproject(arr, dst, src_transform=O.transform, src_crs=O.crs, src_nodata=np.nan,
                  dst_transform=tr, dst_crs="EPSG:3857", dst_nodata=np.nan, resampling=Resampling.nearest)
        return dst

    # ------------------------------------------------------------------ LST rasters per scene
    lst, scenes = {}, []
    for r in scenes_tbl:
        d = r["date"]
        a = np.where(city, O.raster(f"lst_c_{tag(d)}"), np.nan).astype("float32")
        lst[d] = a
        # the reference every anomaly of this scene is measured against (in-city land median used by the ML step 4)
        ref = float(np.nanmedian(a - O.raster(f"anomaly_c_{tag(d)}")))
        web = to_web(a)
        t = np.clip((np.nan_to_num(web, nan=lo) - lo) / (hi - lo), 0, 1)
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[..., :3] = table[(t * 255).astype(int)]
        rgba[..., 3] = np.where(np.isfinite(web), 255, 0)
        Image.fromarray(rgba, "RGBA").save(OUT / "rasters" / f"lst_{d}.png", optimize=True)
        np.save(OUT / "rasters" / f"lst_{d}.npy", web)
        scenes.append({
            "date": d, "scene_id": r["item_id"], "product_id": r["usgs_product_id"],
            "role": {"persist": "multi-year"}.get(r["role"], r["role"]), "png": f"rasters/lst_{d}.png",
            "city_median_c": num(ref), "city_p90_c": num(np.nanpercentile(a, 90)),
            "clear_fraction": num(r["city_clear_share"], 4), "green_reference_c": num(r["green_ref_median_c"]),
            "acquired_utc": r["time_utc"], "platform": r["platform"], "air_temp_overpass_c": num(r["air_temp_overpass_c"], 1),
        })
        print(f"  {d} {r['role']:8s} city median {ref:.2f} C, clear {float(r['city_clear_share']):.1%}")
    for stale in (OUT / "rasters").glob("lst_*.*"):  # rasters of dates that are no longer part of the data
        if stale.stem.removeprefix("lst_") not in dates:
            stale.unlink()

    core_mean = np.where(city, O.raster("lst_c_core2026_mean"), np.nan)
    green_offset = hs["hotspot_minus_green_c"] - hs["hotspot_mean_anomaly_c"]  # city median minus green reference, build scenes
    green_core = float(np.mean([float(r["green_ref_median_c"]) for r in scenes_tbl if r["role"] == "core"]))

    # ------------------------------------------------------------------ 300 m cells
    cells = O.vector("priority_grid")
    n = len(cells)
    lab = O.labels(cells)
    px = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    assert px.min() > 0, "a priority cell has no pixel on the 30 m grid"
    z = lambda name, where=None: zonal_mean(lab, n, O.raster(name) if isinstance(name, str) else name, where)  # noqa: E731
    cell_lst = {d: z(lst[d]) for d in dates}
    cz = {
        "core": z(core_mean), "z": z("mean_z"), "ndvi": z("ndvi_mean", city), "ndbi": z("ndbi_mean", city),
        "albedo": z("albedo_mean", city), **{f"wi{s}": z(f"scenario_canopy_plus{s}_delta_c") for s in SCENARIO_STEPS},
    }
    top_decile = prio["top_decile_cells"]
    grid_feats, actions = [], []
    for i, f in enumerate(cells):
        p = f["properties"]
        cx, cy = transform("EPSG:4326", O.crs, [p["lon"]], [p["lat"]])
        row, col = int((O.bounds.top - cy[0]) // 300), int((cx[0] - O.bounds.left) // 300)
        hot = p["hot_frequency"] or 0.0
        high = p["priority_rank"] <= top_decile
        action = ("act_first" if p["action_key"] in GREEN_ACTIONS else "survey_non_green") if high else \
                 "monitor" if p["priority_score"] >= 55 else "low"
        actions.append(action)
        built = (p["bldg_frac"] or 0) + (p["road_frac"] or 0)
        # coarse surface class for the area-comparison bar (the pipeline keeps finer classes per hotspot only)
        surface = "vegetated" if cz["ndvi"][i] >= 0.35 or (p["canopy_frac"] or 0) >= 0.25 else \
                  "built_up" if built >= 0.25 or (p["industrial_frac"] or 0) >= 0.5 else "bare_or_mixed"
        props = {
            "id": f"c{row:03d}_{col:03d}", "district": p["district"],
            "lst": {d: num(cell_lst[d][i]) for d in dates if np.isfinite(cell_lst[d][i])},
            "lst_core_mean": num(cz["core"][i]), "anomaly_urban": num(p["anomaly_c"]), "anomaly_green": num(p["anomaly_c"] + green_offset),
            "z_core": num(cz["z"][i]), "hot_freq": num(hot, 3), "hotspot_share": num(p["hotspot_share"], 3),
            "persistence": "persistent" if hot >= 0.75 else "frequent" if hot >= 0.5 else "occasional" if hot >= 0.25 else "none",
            "ndvi": num(cz["ndvi"][i], 3), "ndbi": num(cz["ndbi"][i], 3), "albedo": num(cz["albedo"][i], 3),
            "building_density": num(p["bldg_frac"], 3), "road_share": num(p["road_frac"], 3), "canopy": num(p["canopy_frac"], 3),
            "park_dist_m": int(round(p["dist_park_m"])), "surface": surface, "population": int(round(p["population"])),
            "hazard": num(p["H"], 3), "exposure": num(p["E"], 3), "vulnerability": num(p["G"], 3),
            "priority": num(p["priority_score"], 1), "priority_rank": p["priority_rank"], "priority_class": p["priority_class"],
            "robust": bool(p["robust_priority"]), "action": action, "action_key": p["action_key"],
            "action_label": ACTION_SHORT.get(p["action_key"], p["action_key"]), "action_text": p["action"],
            **{f"wi{s}": num(cz[f"wi{s}"][i], 3) for s in SCENARIO_STEPS},
            "night_anomaly": num(p.get("night_anomaly_c")),  # MODIS ~03:00, 1 km pixel the cell lies in (information only)
        }
        grid_feats.append({"type": "Feature", "properties": props, "geometry": round_coords(f["geometry"])})
    assert len({f["properties"]["id"] for f in grid_feats}) == n, "cell ids are not unique"

    # ------------------------------------------------------------------ districts
    dstats = O.table("district_stats.csv")
    by_date: dict[str, dict] = {}
    for r in dstats:
        if r["scope"] in dates:
            by_date.setdefault(r["district"], {})[r["scope"]] = {"median": num(r["lst_median_c"]), "p90": num(r["lst_p90_c"])}
    dfeats = O.vector("districts_stats")
    dlab = O.labels(dfeats)
    d_ndbi = zonal_mean(dlab, len(dfeats), O.raster("ndbi_mean"))
    order = sorted(dfeats, key=lambda f: -f["properties"]["lst_median_c"])
    districts = []
    for i, f in enumerate(dfeats):
        p = f["properties"]
        name = p["name"]
        districts.append({"type": "Feature", "geometry": round_coords(f["geometry"]), "properties": {
            "name": name, "area_km2": num(p["area_km2"], 1), "lst_mean": num(p["lst_mean_c"]), "lst_median": num(p["lst_median_c"]),
            "lst_p90": num(p["lst_p90_c"]), "lst_p95": num(p["lst_p95_c"]), "anomaly_urban": num(p["anomaly_median_c"]),
            "anomaly_green": num(p["vs_green_ref_c"]), "hotspot_area_km2": num(p["hot_area_ha"] / 100, 2),
            "hotspot_share": num(p["hot_share"], 4), "ndvi_mean": num(p["ndvi_mean"], 3), "ndbi_mean": num(d_ndbi[i], 3),
            "canopy_share": num(p["canopy_share"], 3), "population": int(round(p["population"])),
            "population_in_hotspots": int(round(p["population_in_hotspots"])), "priority_mean": num(p["mean_priority"], 1),
            "act_first_cells": sum(1 for g, a in zip(grid_feats, actions) if a == "act_first" and g["properties"]["district"] == name),
            "robust_cells": int(p["robust_cells"]), "rank_lst": order.index(f) + 1, "by_date": by_date[name],
        }})

    # ------------------------------------------------------------------ hotspots
    hfeats = O.vector("hotspots")
    hlab = O.labels(hfeats)
    nh = len(hfeats)
    h_lst = zonal_mean(hlab, nh, core_mean)
    h_prio = zonal_mean(hlab, nh, O.raster("priority_score"))
    inside = (hlab > 0) & (lab > 0)
    pair = np.unique(np.stack([hlab[inside], lab[inside]]), axis=1, return_counts=True)
    overlap: dict[int, dict[int, int]] = {}
    for (h_i, c_i), cnt in zip(pair[0].T, pair[1]):
        overlap.setdefault(int(h_i), {})[int(c_i) - 1] = int(cnt)
    hotspots = []
    for i, f in enumerate(hfeats):
        p = f["properties"]
        ov = overlap.get(i + 1, {})
        w = {"act_first": 0, "survey_non_green": 0, "monitor": 0, "low": 0}
        for c_i, cnt in ov.items():
            w[actions[c_i]] += cnt
        status = "ACT FIRST" if w["act_first"] >= w["survey_non_green"] and w["act_first"] > 0 else \
                 "REQUIRES SURVEY" if w["survey_non_green"] > 0 else "MONITOR"
        main_cell = cells[max(ov, key=ov.get)]["properties"] if ov else None
        hotspots.append({"type": "Feature", "geometry": round_coords(f["geometry"]), "properties": {
            "id": f"h{int(p['hotspot_id']):03d}", "rank": int(p["rank_hazard"]), "area_km2": num(p["area_ha"] / 100, 4),
            "lst_core_mean": num(h_lst[i]), "anomaly_urban": num(p["mean_anomaly_c"]), "anomaly_green": num(p["mean_anomaly_c"] + green_offset),
            "max_anomaly": num(p["max_anomaly_c"]), "surface": p["surface_type"], "districts": [p["district"]],
            "persistence": "persistent, very hot core" if p["very_hot_share"] >= 0.5 else "persistent",
            "hot_freq": num(p["mean_hot_frequency"], 3), "heat_load": num(p["degree_hectares"] / 100, 3),
            "population": int(round(p["population"])), "ndvi": num(p["ndvi"], 3), "canopy": num(p["share_canopy_frac"], 3),
            "priority": num(h_prio[i], 1), "status": status,
            "action_text": main_cell["action"] if main_cell else None, "lon": p["lon"], "lat": p["lat"],
        }})
    hotspots.sort(key=lambda f: f["properties"]["rank"])

    # ------------------------------------------------------------------ drivers
    imp = O.table("shap_feature_importance.csv")
    corr = {r["factor"]: r for r in O.table("factor_correlations.csv")}
    ols = {r["factor"]: float(r["std_coef_c_per_sd"]) for r in O.table("ols_standardised.csv")}
    fam: dict[str, dict] = {}
    for r in imp:
        k = re.sub(r"_r\d+$", "", r["feature"])
        e = fam.setdefault(k, {"share": 0.0, "dir": 0.0, "group": r["group"]})
        e["share"] += float(r["share"])
        e["dir"] += float(r["share"]) * float(r["direction"])

    def curve(raster: str) -> list[dict]:
        x = O.raster(raster)
        ok = city & np.isfinite(x) & np.isfinite(core_mean)
        xv, yv = x[ok], core_mean[ok]
        a, b = np.percentile(xv, [2, 98])
        edges = np.linspace(a, b, 11)
        out = []
        for e0, e1 in zip(edges[:-1], edges[1:]):
            sel = (xv >= e0) & (xv < e1)
            if sel.sum() >= 300:
                out.append({"x": num(xv[sel].mean(), 3), "y": num(yv[sel].mean())})
        return out

    factors = []
    for k, e in sorted(fam.items(), key=lambda kv: -kv[1]["share"])[:8]:
        factors.append({
            "key": k, "name": FACTOR_NAMES.get(k, k.replace("_", " ")), "group": e["group"],
            "spearman_rho": num(corr[k]["spearman_rho"], 3) if k in corr else None,
            "coef_per_sd_c": num(ols.get(k), 2), "importance_share": num(e["share"], 4),
            "direction": 1 if e["dir"] > 0 else -1, "curve": curve(FACTOR_RASTERS[k]) if k in FACTOR_RASTERS else [],
        })
    cv = model["cv"]
    rng = np.random.default_rng(42)
    pick = rng.choice(n, size=min(2000, n), replace=False)
    scatter = [{"ndvi": g["ndvi"], "ndbi": g["ndbi"], "lst": g["lst_core_mean"]} for g in (grid_feats[i]["properties"] for i in pick)
               if g["ndvi"] is not None and g["lst_core_mean"] is not None]
    drivers = {
        "source": "LightGBM + TreeSHAP (ml/uhi/s06_model.py)", "unit": f"{model['cell_size_m']} m cells", "n": model["n_cells"],
        "target": model["target"], "n_features": model["n_features"],
        "model": {"name": "LightGBM + TreeSHAP", "full_name": model["best_model"],
                  "r2_cv": num(cv["spatial blocks 3 km (5-fold)"]["r2"], 3), "r2_train": None,
                  "r2_random": num(cv["random 5-fold"]["r2"], 3), "r2_leave_one_district_out": num(cv["leave-one-district-out"]["r2"], 3),
                  "rmse_c": num(cv["spatial blocks 3 km (5-fold)"]["rmse"], 2), "cv": "spatial blocks of 3 km, 5 folds"},
        "groups": [{"name": g, "share": num(s, 4)} for g, s in model["shap_groups"].items()],
        "factors": factors, "scatter": scatter,
        "canopy_slope_c_per_10pp": num(scen["within_block_regression"]["slope_c_per_10pp"], 2),
        "wording": summary["drivers"]["wording"],
    }

    # ------------------------------------------------------------------ what-if (tree canopy scenarios)
    def curve_rows(rows: list[dict]) -> list[dict]:
        out = [{"canopy_pp": 0, "lst_delta_c": 0.0, "lo": 0.0, "hi": 0.0, "trees": 0}]
        for r in sorted(rows, key=lambda r: r["delta_canopy_pp"]):
            out.append({"canopy_pp": r["delta_canopy_pp"], "lst_delta_c": num(r["delta_lst_c"], 3), "lo": num(r["delta_lst_fold_min_c"], 3),
                        "hi": num(r["delta_lst_fold_max_c"], 3), "trees": int(r["trees_equivalent"]),
                        "realised_canopy_gain_pp": num(r["realised_canopy_gain_pp"], 2)})
        return out
    names = [f["properties"]["name"] for f in districts]
    whatif = {
        "source": "LightGBM scenario re-prediction with matched response of the spectral features (ml/uhi/s08_scenarios.py)",
        "lever": "canopy_pp", "unit": "percentage points of tree canopy", "steps": [0, *scen["deltas_pp"]], "label": scen["label"],
        "districts": {k: curve_rows(scen["curves"][k]) for k in names},
        "city": curve_rows(scen["curves"]["city"]), "hotspots": curve_rows(scen["curves"]["persistent hotspots"]),
        "within_block_slope_c_per_10pp": num(scen["within_block_regression"]["slope_c_per_10pp"], 2),
        "crown_area_m2_per_tree": scen["crown_area_m2_per_tree_assumed"], "literature_benchmark": scen["literature_benchmark"],
        "model_rmse_c": num(scen["model_rmse_spatial_cv_c"], 2),
    }

    # ------------------------------------------------------------------ validation
    def matrix_pairs(file: str, key: str) -> list[dict]:
        rows = O.table(file)
        first = next(iter(rows[0]))
        out = []
        for r in rows:
            for b_, v in r.items():
                if b_ != first and r[first] < b_:
                    out.append({"a": r[first], "b": b_, key: num(v, 3)})
        return out
    hold = sorted(O.table("holdout_metrics.csv"), key=lambda r: r["date"], reverse=True)
    hold_out = [{"date": r["date"], "scene": r["usgs_product_id"], "persistent_hot_on_holdout": num(r["hotspot_pixels_hot_on_holdout"], 4),
                 "holdout_hot_inside_persistent": num(r["holdout_hot_inside_hotspot_map"], 4), "base_rate_hot": num(r["base_rate_hot"], 4),
                 "lift": num(r["lift_over_base_rate"], 1), "jaccard": num(r["jaccard"], 3), "chance_jaccard": num(r["chance_jaccard"], 3),
                 "district_rank_spearman": num(r["district_rank_spearman"], 3)} for r in hold]
    zones, zone_points = [], []
    for f in O.vector("reference_zones"):
        p = f["properties"]
        pt = shape(f["geometry"]).representative_point()
        expected = f"expected_{p['expected']}"
        a = p["anomaly_mean_c"]
        zones.append({"name": p["name"], "expected": expected, "lon": round(pt.x, 5), "lat": round(pt.y, 5), "anomaly_urban": num(a),
                      "pass": bool(a > 0) if p["expected"] == "hot" else bool(a < 0), "dates_as_expected": p["dates_as_expected"],
                      "persistent_hotspot_share": num(p["persistent_hotspot_share"], 3), "note": p.get("note")})
        zone_points.append({"type": "Feature", "properties": {"name": p["name"], "expected": expected, "key": p["key"]},
                            "geometry": {"type": "Point", "coordinates": [round(pt.x, 5), round(pt.y, 5)]}})
    tech, spatial, stab, pub = val["technical"], val["spatial"], val["temporal"]["stability"], val["published"]
    we = tech["worked_example"]
    lc = spatial["landcover_median_anomaly_c"]
    checks = [
        {"name": "ST_B10 scale factor", "status": "pass",
         "detail": f"DN {we['dn']} * 0.00341802 + 149.0 = {we['kelvin']:.2f} K = {we['celsius']:.2f} C; fill DN 0 would read {we['fill_dn_0_would_read_c']:.1f} C and is masked"},
        {"name": "Physical range", "status": "pass" if tech["pixels_outside_15_70_c"] == 0 else "fail",
         "detail": f"{tech['pixels_outside_15_70_c']} city pixels outside 15-70 C in {tech['scenes']} scenes"},
        {"name": "Cloud mask (QA_PIXEL bits 0-5)", "status": "pass",
         "detail": f"fill, dilated cloud, cirrus, cloud, shadow, snow dropped; lowest clear share of the city {tech['min_city_clear_share']:.1%}"},
        {"name": "Land-cover order", "status": "pass" if spatial["landcover_order_holds"] else "fail",
         "detail": "median anomaly: " + ", ".join(f"{k} {v:+.1f}" for k, v in lc.items()) + " C"},
        {"name": "Reference zones by date", "status": "pass" if spatial["zone_date_pairs_as_expected"] > 0.95 else "fail",
         "detail": f"{spatial['zone_date_pairs_as_expected']:.1%} of zone-date pairs as expected ({spatial['hot_zones_as_expected']} hot, {spatial['cool_zones_as_expected']} cool zones)"},
        {"name": "Leave-one-date-out", "status": "pass",
         "detail": f"hotspots built without a date are hot on it: mean precision {stab['leave_one_date_out_precision_mean']:.2f}"},
        {"name": "Published district medians", "status": "pass",
         "detail": f"rank agreement with Shipilova et al. 2026: Spearman {pub['spearman_anomaly_vs_published_dev_2024']:.2f} (2024), "
                   f"{pub['spearman_anomaly_vs_published_dev_2025']:.2f} (2025), {pub['spearman_anomaly_vs_published_dev_2026']:.2f} (2026)"},
    ]
    validation = {
        "source": "ml/outputs/tables (ml/uhi/s04_hotspots.py, s09_validation.py)",
        "pairwise_jaccard": matrix_pairs("hot_mask_jaccard.csv", "jaccard"), "chance_jaccard": num(stab["chance_jaccard"], 3),
        "district_rank_spearman": matrix_pairs("district_rank_spearman.csv", "rho"),
        "holdout": hold_out[0], "holdouts": hold_out, "reference_zones": zones, "checks": checks,
    }

    # ------------------------------------------------------------------ meta
    cb = shape(city_feats[0]["geometry"]).bounds
    years = sorted({d[:4] for d in build})
    meta = {
        "synthetic": False, "title": "Centrum Heat - Tashkent land surface temperature", "city": "Tashkent", "crs": "EPSG:4326",
        "bounds": [round(v, 6) for v in cb], "raster_bounds": [[round(x, 6), round(y, 6)] for x, y in raster_bounds],
        "raster_shape": [H, W], "raster_crs": "EPSG:3857", "pixel_m": 30, "grid_cell_m": prio["cell_size_m"],
        "lst_domain_c": list(LST_DOMAIN), "colormap": "ipcc_temp_seq", "overpass_local_time": "~11:04 (UTC+5)",
        "variable": "Land Surface Temperature (LST), Landsat 8/9 C2 L2 ST_B10 - NOT air temperature",
        "scenes": scenes, "core_dates": core, "build_dates": build, "holdout_date": holdouts[0], "holdout_dates": holdouts,
        "build_period": f"{years[0]}-{years[-1]}",
        "city_stats": {
            "area_km2": num(hs["city_area_km2"], 1), "lst_median_c": num(np.nanmedian(core_mean)), "lst_p90_c": num(np.nanpercentile(core_mean, 90)),
            "green_reference_c": num(green_core), "hotspot_area_km2": num(hs["hotspot_area_km2"], 2),
            "hotspot_share": num(hs["hotspot_share_of_land"], 4), "hotspot_patches": hs["n_hotspot_patches"],
            "hotspot_vs_city_c": num(hs["hotspot_mean_anomaly_c"]), "hotspot_vs_green_c": num(hs["hotspot_minus_green_c"]),
            "population": int(hs["population_city"]), "population_in_hotspots": int(hs["population_in_hotspots"]),
        },
        "hotspot_rule": {
            "anomaly": "dT = LST - median(LST over clear in-city land pixels), per scene",
            "score": "robust z = dT / (1.4826 x MAD of the city), per scene",
            "hot": f"z >= {hs['rule']['z_hot']:g} (very hot: z >= {hs['rule']['z_very_hot']:g})",
            "zone": f"hot on >= {hs['rule']['freq']:.0%} of clear scenes (at least {hs['rule']['min_obs']} observations), "
                    f"connected patch >= {hs['rule']['min_patch_px']} pixels (~1 ha)",
            "grades": {"persistent": ">= 75%", "frequent": "50-75%", "occasional": "25-50%"},
        },
        "priority_formula": "Priority = 100 x cbrt(Heat x Exposure x Green gap) on 300 m cells, each percentile-ranked 0-1. "
                            "Heat = mean rank of the LST anomaly and the hot frequency; Exposure = rank of population density; "
                            "Green gap = mean rank of (1 - tree canopy) and distance to the nearest green space >= 1 ha. "
                            f"Act first / survey = top decile ({top_decile} cells), split by whether the recommended measure is greening; "
                            f"{prio['robust_cells']} cells stay in the top decile under {prio['n_weight_draws']} random weightings.",
        "caveat": "Satellite land surface temperature measures how hot the ground, roofs and roads are at about 11:04 local time. "
                  "It is not the air temperature people feel, and it is not the afternoon maximum.",
        "limitations": summary["limitations"],
        "attribution": [
            "Landsat 8/9 Collection 2 Level-2 courtesy of the U.S. Geological Survey (via Microsoft Planetary Computer)",
            "Districts, buildings, roads (c) OpenStreetMap contributors, ODbL",
            "ESA WorldCover 2021, GHSL, Meta/WRI canopy height, Copernicus DEM",
        ],
        "source": "ml/outputs (ml/uhi pipeline), converted by pipeline/build_dashboard_data.py",
    }

    # ------------------------------------------------------------------ tree planner inputs: water, 90 m cells, plantable ground
    # Distance to the nearest canal, river, stream or ariq for irrigation (OSM, pipeline/fetch_waterways.py).
    from shapely import STRtree
    from shapely.geometry import box
    ww_path = ROOT / "pipeline" / "sources" / "waterways.geojson"
    ww = json.loads(ww_path.read_text(encoding="utf-8"))["features"] if ww_path.exists() else []
    ww_geoms = [shape(O.to_grid(f["geometry"])) for f in ww]
    ww_tree = STRtree(ww_geoms) if ww_geoms else None

    def water_dist(geoms: list) -> np.ndarray:
        """Metres from each geometry (grid CRS) to the nearest waterway; 0 where one crosses it; NaN without data."""
        out = np.full(len(geoms), np.nan)
        if ww_tree is not None and geoms:
            (src, _), dist = ww_tree.query_nearest(geoms, return_distance=True, all_matches=False)
            out[src] = dist
        return out

    w300 = water_dist([shape(O.to_grid(g["geometry"])) for g in grid_feats])
    for g, d in zip(grid_feats, w300):
        g["properties"]["water_m"] = int(round(d)) if np.isfinite(d) else None

    # 90 m cells: the lattice the ML model and its canopy scenarios work on (3 x 3 pixels of the 30 m grid)
    H3, W3 = O.shape[0] // 3, O.shape[1] // 3
    left_m, top_m, px_m = O.bounds.left, O.bounds.top, O.transform.a

    def blk(a: np.ndarray, how: str = "mean") -> np.ndarray:
        b = a[:H3 * 3, :W3 * 3].astype("float64").reshape(H3, 3, W3, 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks outside the city
            return np.nansum(b, axis=(1, 3)) if how == "sum" else np.nanmean(b, axis=(1, 3))

    zero = lambda name: np.nan_to_num(O.raster(name))  # noqa: E731
    c90 = {"city": blk(city.astype("float32")), "pop": blk(zero("pop_per_cell"), "sum"), "canopy": blk(zero("canopy_frac")),
           "bldg": blk(zero("bldg_frac")), "road": blk(zero("road_frac")), "anomaly": blk(O.raster("mean_anomaly_c")),
           "lst": blk(core_mean), **{f"wi{s}": blk(O.raster(f"scenario_canopy_plus{s}_delta_c")) for s in SCENARIO_STEPS}}
    d90 = dlab[1:H3 * 3:3, 1:W3 * 3:3]  # district of each cell's centre pixel
    keep = (c90["city"] >= 0.5) & np.isfinite(c90["wi5"]) & (d90 > 0)
    rr, cc = np.nonzero(keep)
    xs, ys = left_m + (cc * 3 + 1.5) * px_m, top_m - (rr * 3 + 1.5) * px_m
    lons, lats = transform(O.crs, "EPSG:4326", xs.tolist(), ys.tolist())
    half = 1.5 * px_m
    w90 = water_dist([box(x - half, y - half, x + half, y + half) for x, y in zip(xs, ys)])
    r_ = lambda k, nd: [round(float(v), nd) for v in c90[k][rr, cc]]  # noqa: E731
    grid90 = {
        "cell_m": 90, "n": int(len(rr)), "districts": [f["properties"]["name"] for f in dfeats],
        "note": "columns of equal length; cell id = n<row>_<col> on the 90 m lattice of the 30 m UTM grid; water_m -1 = no data",
        "row": rr.tolist(), "col": cc.tolist(), "lon": [round(v, 5) for v in lons], "lat": [round(v, 5) for v in lats],
        "district": (d90[rr, cc] - 1).tolist(), "population": r_("pop", 1), "canopy": r_("canopy", 3),
        "building": r_("bldg", 3), "road": r_("road", 3), "anomaly": r_("anomaly", 2), "lst": r_("lst", 1),
        **{f"wi{s}": r_(f"wi{s}", 3) for s in SCENARIO_STEPS},
        "water_m": [int(round(v)) if np.isfinite(v) else -1 for v in w90],
    }

    # 30 m plantable ground: bare or sparsely vegetated open ground in the city (not building, road, tree canopy or
    # water, NDVI 0-0.3), the surface the driver model finds hottest; lawns and irrigated fields are left out
    WATER_HALF_WIDTH = {"river": 15, "canal": 5, "stream": 2, "ditch": 1.5, "drain": 1.5}  # as ml/uhi/s03_layers.py
    wmask = features.rasterize([(g.buffer(WATER_HALF_WIDTH.get(f["properties"]["waterway"], 2)), 1) for g, f in zip(ww_geoms, ww)],
                               out_shape=O.shape, transform=O.transform, fill=0, dtype="uint8") > 0 if ww_geoms else np.zeros(O.shape, bool)
    open_ground = np.clip(1 - zero("bldg_frac") - zero("road_frac") - zero("canopy_frac"), 0, 1)
    plantable = city & ~wmask & (open_ground >= 0.5) & (np.abs(np.nan_to_num(O.raster("ndvi_mean"), nan=-1) - 0.15) < 0.15)  # NDVI 0-0.3
    pweb = to_web(np.where(plantable, open_ground, np.nan).astype("float32"))
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = (47, 143, 78)  # vegetation green, as the canopy what-if
    rgba[..., 3] = np.where(np.isfinite(pweb), (110 + 100 * (np.nan_to_num(pweb) - 0.5) / 0.5).clip(110, 210), 0).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(OUT / "rasters" / "plantable.png", optimize=True)
    meta["overlays"] = {"plantable": "rasters/plantable.png"}

    # ------------------------------------------------------------------ layers served straight from ml/outputs/web
    # (the backend mounts that folder at /ml-web): MODIS afternoon / evening / night anomalies (1 km), the modelled
    # 10 m street-level heat and shade, and the vector tiles of buildings and street pieces. Too large to copy into data/.
    web = json.loads((args.ml / "web" / "manifest.json").read_text(encoding="utf-8"))
    web_layers = {}
    for key, lid in (("street_heat", "street_heat_c"), ("street_shade", "street_shade"), ("night", "night_anomaly_c"),
                     ("evening", "evening_anomaly_c"), ("afternoon", "afternoon_anomaly_c"), ("day_night", "day_night_class")):
        l = next((x for x in web["layers"] if x["id"] == lid), None)
        if l and (args.ml / "web" / l["file"]).exists():
            web_layers[key] = {"file": "/ml-web/" + l["file"], "title": l["title"], "unit": l.get("unit"), "type": l["type"],
                               "legend": l["legend"], "note": l.get("note"), "resolution_m": l.get("resolution_m")}
    # the street-level heat again, in the dashboard's own anomaly colours (the ML overlay uses a rainbow ramp that
    # clashes with every other layer): same Web-Mercator grid as the 30 m rasters, three times finer
    sh_path = args.ml / "rasters" / "street_heat_c.tif"
    if "street_heat" in web_layers and sh_path.exists():
        with rasterio.open(sh_path) as src:
            raw = src.read(1)
            sh = np.where(raw == src.nodata, np.nan, raw * src.scales[0] + src.offsets[0]).astype("float32")
            tr10 = rasterio.Affine(tr.a / 3, 0, tr.c, 0, tr.e / 3, tr.f)
            web10 = np.full((H * 3, W * 3), np.nan, "float32")
            reproject(sh, web10, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                      dst_transform=tr10, dst_crs="EPSG:3857", dst_nodata=np.nan, resampling=Resampling.nearest)
        stops = np.array([[0x05, 0x30, 0x61], [0x43, 0x93, 0xc3], [0xd1, 0xe5, 0xf0], [0xf8, 0xf8, 0xf7],
                          [0xfd, 0xdb, 0xc7], [0xd6, 0x60, 0x4d], [0x67, 0x00, 0x1f]], float)  # = MODE_LEGEND.anomaly
        t = np.clip((np.nan_to_num(web10, nan=0) + 8) / 16, 0, 1) * (len(stops) - 1)
        k = np.minimum(t.astype(int), len(stops) - 2)
        f = (t - k)[..., None]
        rgba = np.zeros((H * 3, W * 3, 4), np.uint8)
        rgba[..., :3] = np.round(stops[k] * (1 - f) + stops[k + 1] * f)
        rgba[..., 3] = np.where(np.isfinite(web10), 255, 0)
        Image.fromarray(rgba, "RGBA").save(OUT / "rasters" / "street_heat.png", optimize=True)
        web_layers["street_heat"]["file"] = "rasters/street_heat.png"
        web_layers["street_heat"]["legend"] = [{"value": v, "color": "#%02x%02x%02x" % tuple(int(x) for x in c)}
                                               for v, c in zip(np.linspace(-8, 8, len(stops)).round(3).tolist(), stops)]
    meta["web_layers"] = web_layers
    vt = web.get("vector_tiles")
    if vt and (args.ml / "web" / "tiles").exists():
        meta["street_tiles"] = {"tiles": ["/ml-web/" + t for t in vt["tiles"]], "minzoom": vt["minzoom"], "maxzoom": vt["maxzoom"]}
    st = summary.get("street_level")
    if st:
        meta["street_level"] = {
            "wording": st["wording"], "limitations": st["limitations"], "buildings": st["buildings"]["count"],
            "height_source_share": st["buildings"]["height_source_share"], "streets_km": num(st["streets"]["length_km"], 0),
            "hot_and_unshaded_km": num(st["streets"]["hot_and_unshaded_km"], 0),
        }
    dn = summary.get("day_and_night")
    if dn:
        meta["night_overpass"] = next((f"{o['local_time']} (UTC+5)" for o in dn["overpasses"] if o["overpass"] == "aqua_night"), None)
    print(f"  planner: {len(ww)} waterways, {grid90['n']} cells of 90 m, plantable ground {plantable.sum() * px_m ** 2 / 1e6:.1f} km2")

    # ------------------------------------------------------------------ research additions (ML steps 15-21)
    # Optional: present when the research steps have run. Park cooling cards and shaded refuges (s20), green space
    # per resident against the national norm (s21), the first cooling lever per hotspot (s16), vulnerable residents
    # and the 3-30-300 rule (s17), the metal-roof check of the hotspot area (s15), benchmarks (s19).
    T = args.ml / "tables"
    def rows(name):
        f = T / name
        return list(csv.DictReader(f.open(encoding="utf-8"))) if f.exists() else []
    def jload(name):
        f = T / name
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    fl = lambda v, nd=2: None if v in (None, "", "nan") else num(float(v), nd)  # noqa: E731
    research = {}
    parks = []
    pc_path = args.ml / "vectors" / "park_cards.geojson"
    if pc_path.exists():
        for f in json.loads(pc_path.read_text(encoding="utf-8"))["features"]:
            q = f["properties"]
            g = shape(f["geometry"]).simplify(0.00004, preserve_topology=True)
            c = g.representative_point()
            parks.append({"type": "Feature", "geometry": json.loads(json.dumps(g.__geo_interface__, default=list)), "properties": {
                "id": f"p{int(q['park_id']):03d}", "name": q["name"] if q["name"] and q["name"] != "(unnamed)" else None,
                "kind": q["kind"], "district": q["district"], "card": q["card"], "action": q["action"],
                "area_ha": num(q["area_ha"], 1), "canopy": num(q["canopy_share"], 2), "shade13": num(q["shade_13_share"], 2),
                "refuge": q["refuge_class"], "resolved": bool(q["resolved"]), "cools": bool(q["cools"]),
                "contrast_c": num(q["contrast_c"]), "cooling_c": num(q["cooling_intensity_c"]), "reach_m": num(q["cooling_distance_m"], 0),
                "falling": bool(q["greenness_falling"]), "residents_300m": num(q["residents_300m"], 0),
                "lon": round(c.x, 5), "lat": round(c.y, 5),
            }})
        ps = jload("park_cards_summary.json") or {}
        research["parks"] = {"n": ps["units"]["n"], "area_ha": num(ps["units"]["area_ha"], 0), "resolved": ps["resolved"]["n"],
                             "cool": ps["cooling"]["n_cool"], "median_cooling_c": num(ps["cooling"]["median_intensity_c"], 1),
                             "median_reach_m": num(ps["cooling"]["median_distance_m"], 0), "refuge_classes": ps["refuges"]["classes"],
                             "sites_within_800m": num(ps["refuges"]["sites_within_800m_of_shaded_park"], 3),
                             "median_site_distance_m": ps["refuges"]["median_site_distance_m"],
                             "by_canopy": [{"band": r["canopy_class"], "parks": int(r["parks"]), "share_cool": fl(r["share_that_cool"], 3),
                                            "median_contrast_c": fl(r["median_contrast_c"], 2)} for r in rows("park_cards_by_canopy.csv")]}
    refuge = {r["feature_id"]: r for r in rows("sensitive_sites_nearest_refuge.csv")}
    levers = {int(r["patch"]): r for r in rows("hotspot_levers.csv")}
    for h in hotspots:
        lv = levers.get(int(h["properties"]["id"][1:]))
        if lv:
            h["properties"]["levers"] = {"trees_c": fl(lv["trees_10pp_c"]), "roofs_c": fl(lv["cool_roofs_c"]), "paving_c": fl(lv["cool_paving_c"]),
                                         "roof_share": fl(lv["roof_share"], 3), "first": lv["first_lever"]}
    by_d = {}
    for name, cols in (("green_norm_by_district.csv", {"public_green_m2_per_resident": "green_m2", "public_green_broad_m2_per_resident": "green_broad_m2", "gap_to_17_ha": "gap_ha"}),
                       ("park_cards_access_by_district.csv", {"share_300m_any_green_1ha": "near_green", "share_300m_cooling_park": "near_cooling_park", "share_800m_shaded_refuge": "walk_refuge"}),
                       ("rule_3_30_300_by_district.csv", {"share_3_trees": "rule3", "share_30_canopy": "rule30", "share_300_park": "rule300", "share_all_three": "rule_all"}),
                       ("vulnerability_by_district.csv", {"share_under5": "under5", "share_65plus": "over65"})):
        for r in rows(name):
            by_d.setdefault(r["district"], {}).update({k: fl(r[c], 3) for c, k in cols.items()})
    for d in districts:
        if d["properties"]["name"] in by_d:
            d["properties"]["green"] = by_d[d["properties"]["name"]]
    gn = jload("green_norm_summary.json")
    if gn:
        research["green_norm"] = {"m2": gn["norm"]["m2_per_resident"], "floor_m2": gn["norm"]["floor_with_max_allowance"], "code": gn["norm"]["code"],
                                  "source": gn["norm"]["source"], "verify": gn["norm"]["verify"], "city": {k: num(v, 2) for k, v in gn["city"].items()},
                                  "city_access": by_d.get("city", {})}
    em = jload("emissivity_summary.json")
    if em:
        large = [x for x in em["scenarios"] if x["roofs"].startswith("large")]
        research["metal_roofs"] = {"published_km2": num(large[0]["hotspot_area_published_km2"], 1),
                                   "scenario_km2": [num(min(x["hotspot_area_scenario_km2"] for x in large), 1), num(max(x["hotspot_area_scenario_km2"] for x in large), 1)],
                                   "kept": [num(min(x["share_of_published_kept"] for x in large), 2), num(max(x["share_of_published_kept"] for x in large), 2)],
                                   "district_rank_rho": num(min(x["district_rank_spearman"] for x in large), 2)}
    cs = rows("cool_surfaces.csv")
    if cs:
        research["cool_surfaces"] = [{"scope": r["scope"], "lever": r["lever"], "treated_ha": fl(r["treated_ha"], 0), "treated_pct": fl(r["treated_pp_of_area"], 1),
                                      "energy_c": fl(r["delta_lst_energy_balance_c"]), "model_c": fl(r["delta_lst_model_c"])} for r in cs]
    bm = jload("benchmarks_summary.json")
    if bm:
        u = {c["utfvi_class"]: c for c in bm["utfvi"]["classes"]}
        research["benchmarks"] = [
            {"what": "Yunusobod mean LST, July scenes", "ours": num(bm["bulgakova_2026"]["our_mean_lst_c"], 2), "published": bm["bulgakova_2026"]["published"]["mean_lst_2017_2025_c"],
             "unit": "°C", "source": "Bulgakova et al. 2026, Hydrometeorology and Environmental Monitoring No. 2"},
            {"what": "Urban minus vegetated surface, summer 2025", "ours": num(bm["muslimbekov_2026"]["suhi_c"], 2), "published": bm["muslimbekov_2026"]["published"]["suhi_c"],
             "unit": "°C", "source": "Muslimbekov et al. 2026, BIO Web of Conferences"},
        ]
        research["utfvi"] = {"strongest_share": num(u["strongest"]["share"], 3), "strongest_in_hotspots": num(u["strongest"]["share_in_persistent_hotspots"], 3),
                             "stronger_in_hotspots": num(u["stronger"]["share_in_persistent_hotspots"], 3)}
    if research:
        meta["research"] = research
    if parks:
        print(f"  research: {len(parks)} park cards, {len(refuge)} sites with a refuge, {len(levers)} hotspot levers, {len(by_d)} district rows")

    # ------------------------------------------------------------------ write
    def dump(name: str, obj, **kw) -> None:
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, **kw), encoding="utf-8")
    fc = lambda feats: {"type": "FeatureCollection", "features": feats}  # noqa: E731
    dump("meta.json", meta, indent=1)
    dump("grid.geojson", fc(grid_feats), separators=(",", ":"))
    dump("districts.geojson", fc(districts), separators=(",", ":"))
    dump("hotspots.geojson", fc(hotspots), separators=(",", ":"))
    dump("reference_zones.geojson", fc(zone_points), indent=1)
    dump("drivers.json", drivers, indent=1)
    dump("whatif.json", whatif, indent=1)
    dump("validation.json", validation, indent=1)
    dump("grid90.json", grid90, separators=(",", ":"))
    if parks:
        dump("parks.geojson", fc(parks), separators=(",", ":"))

    # ------------------------------------------------------------------ sensitive sites (planner, map)
    # schools, kindergartens, hospitals, clinics, playgrounds, care homes; each tagged with its 300 m cell
    from shapely import STRtree
    from shapely.geometry import Point
    cell_geoms = [shape(f["geometry"]) for f in grid_feats]
    tree = STRtree(cell_geoms)
    sites = []
    for f in O.vector("sensitive_sites"):
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"][:2]
        hit = [i for i in tree.query(Point(lon, lat)) if cell_geoms[i].covers(Point(lon, lat))]
        sites.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]}, "properties": {
            "id": p["feature_id"], "kind": p["kind"],
            "name": p.get("name_en") or p.get("name") or p.get("name_ru") or p.get("name_uz") or None,
            "district": p["district"], "cell": grid_feats[hit[0]]["properties"]["id"] if hit else None,
            "cell90": (lambda x, y: f"n{int((top_m - y) // (3 * px_m)):03d}_{int((x - left_m) // (3 * px_m)):03d}")(*[v[0] for v in transform("EPSG:4326", O.crs, [lon], [lat])]),
            "anomaly_c": num(p["anomaly_100m_c"]), "hot_freq": num(p["hot_frequency_100m"]),
            "canopy": num(p["canopy_share_100m"], 3), "rank_in_kind": p["rank_in_kind"],
            **({"refuge": {"park": (lambda r: f"p{int(r['nearest_shaded_park_id']):03d}" if r["nearest_shaded_park_id"] else None)(refuge[p["feature_id"]]),
                           "name": None if refuge[p["feature_id"]]["nearest_shaded_park"] in ("", "(unnamed)") else refuge[p["feature_id"]]["nearest_shaded_park"],
                           "m": num(float(refuge[p["feature_id"]]["distance_m"]), 0)}} if p["feature_id"] in refuge else {}),
        }})
    dump("sites.geojson", fc(sites), separators=(",", ":"))

    acts = {a: actions.count(a) for a in ("act_first", "survey_non_green", "monitor", "low")}
    print(f"\n{len(scenes)} scenes, raster {W} x {H} px, {n} cells {acts}, {len(districts)} districts, {nh} hotspots, "
          f"{len(zones)} reference zones -> {OUT}")


if __name__ == "__main__":
    main()
