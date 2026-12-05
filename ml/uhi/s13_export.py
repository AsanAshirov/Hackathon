"""Step 13 - hand-over package for the web map.

    outputs/web/overlays/*.png     RGBA images warped to Web Mercator (EPSG:3857); every image shares
                                   the same geographic bounds, so one Leaflet/MapLibre imageOverlay
                                   definition fits all of them (the 10 m street-level images have three
                                   times as many pixels over the same bounds)
    outputs/web/manifest.json      layers, legends, units, bounds, vector and table index
    outputs/web/summary.json       headline numbers for cards and the pitch
    outputs/vectors/districts_stats.geojson   district polygons with their composite statistics

GeoTIFFs in outputs/rasters stay in EPSG:32642 at the native 30 m grid for GIS users.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from matplotlib import colormaps
from matplotlib.colors import to_hex
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

from . import config as C
from .grid import GRID
from .s01_landsat import load_scene_list
from .s03_layers import load as load_layer
from .s04_hotspots import RASTERS, TABLES, VECTORS, write_raster
from .scene import load_scene

WEB = C.OUT / "web"
OVERLAYS = WEB / "overlays"
MERC_RES = 40.0  # Web-Mercator metres; ~30 m on the ground at 41 deg N


def merc_grid():
    tr, w, h = calculate_default_transform(C.CRS, "EPSG:3857", GRID.width, GRID.height, *GRID.bounds, resolution=MERC_RES)
    return tr, w, h


TR, W, H = merc_grid()


def warp(arr: np.ndarray, categorical: bool = False) -> np.ndarray:
    dst = np.full((H, W), np.nan, "float32")
    reproject(arr.astype("float32"), dst, src_transform=GRID.transform, src_crs=C.CRS, src_nodata=np.nan,
              dst_transform=TR, dst_crs="EPSG:3857", dst_nodata=np.nan,
              resampling=Resampling.nearest if categorical else Resampling.bilinear)
    return dst


def bounds_lonlat() -> list[list[float]]:
    left, top = TR.c, TR.f
    right, bottom = left + TR.a * W, top + TR.e * H
    w, s, e, n = transform_bounds("EPSG:3857", "EPSG:4326", left, bottom, right, top)
    return [[round(s, 6), round(w, 6)], [round(n, 6), round(e, 6)]]  # Leaflet order: [[south, west], [north, east]]


def continuous_png(name: str, arr: np.ndarray, cmap: str, vmin: float, vmax: float) -> list[dict]:
    a = warp(arr)
    norm = np.clip((a - vmin) / (vmax - vmin), 0, 1)
    rgba = (colormaps[cmap](np.nan_to_num(norm)) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isfinite(a), 255, 0)
    Image.fromarray(rgba, "RGBA").save(OVERLAYS / f"{name}.png", optimize=True)
    stops = np.linspace(vmin, vmax, 7)
    return [dict(value=float(round(v, 3)), color=to_hex(colormaps[cmap]((v - vmin) / (vmax - vmin)))) for v in stops]


def fine_png(name: str, arr: np.ndarray, cmap: str, vmin: float, vmax: float) -> list[dict]:
    """A 10 m layer: same bounds as every other overlay, three times the pixels."""
    from .fine import S_FACTOR, SGRID
    a = np.full((H * S_FACTOR, W * S_FACTOR), np.nan, "float32")
    reproject(arr.astype("float32"), a, src_transform=SGRID.transform, src_crs=C.CRS, src_nodata=np.nan,
              dst_transform=TR * TR.scale(1 / S_FACTOR), dst_crs="EPSG:3857", dst_nodata=np.nan, resampling=Resampling.nearest)
    norm = np.clip((a - vmin) / (vmax - vmin), 0, 1)
    rgba = (colormaps[cmap](np.nan_to_num(norm)) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isfinite(a), 255, 0)
    Image.fromarray(rgba, "RGBA").save(OVERLAYS / f"{name}.png", optimize=True)
    stops = np.linspace(vmin, vmax, 7)
    return [dict(value=float(round(v, 3)), color=to_hex(colormaps[cmap]((v - vmin) / (vmax - vmin)))) for v in stops]


def categorical_png(name: str, arr: np.ndarray, classes: dict[int, tuple[str, str]]) -> list[dict]:
    a = warp(arr, categorical=True)
    rgba = np.zeros((H, W, 4), "uint8")
    for value, (_, color) in classes.items():
        rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
        rgba[a == value] = [*rgb, 255]
    Image.fromarray(rgba, "RGBA").save(OVERLAYS / f"{name}.png", optimize=True)
    return [dict(value=int(v), label=label, color=color) for v, (label, color) in classes.items()]


def read(name: str) -> np.ndarray:
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        a = src.read(1).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            a[a == src.nodata] = np.nan
        return a


def main() -> None:
    OVERLAYS.mkdir(parents=True, exist_ok=True)
    city = load_layer("district_id") > 0
    roles = load_scene_list()
    scenes = {s["id"]: load_scene(s["id"]) for s in roles}
    role = {s["id"]: s["role"] for s in roles}
    build = [i for i in scenes if role[i] != "holdout"]
    layers = []

    def add(layer_id, title, group, unit, legend, kind="continuous", **extra):
        layers.append(dict(id=layer_id, title=title, group=group, unit=unit, type=kind, file=f"overlays/{layer_id}.png",
                           geotiff=extra.pop("geotiff", f"../rasters/{layer_id}.tif"), legend=legend, **extra))

    # factor rasters that only existed in memory so far
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        for k in ("ndvi", "ndbi", "bsi", "albedo"):
            write_raster(f"{k}_mean", np.nanmean(np.stack([getattr(scenes[i], k) for i in build]), 0),
                         desc=f"Mean {k.upper()} over the build scenes")
    for k in ("canopy_frac", "bldg_frac", "road_frac", "pop_per_cell"):
        write_raster(k, load_layer(k), desc=k)

    for i, sc in sorted(scenes.items(), key=lambda kv: kv[1].date):
        lg = continuous_png(f"lst_c_{sc.tag}", sc.lst, "inferno", 28, 60)
        add(f"lst_c_{sc.tag}", f"Land surface temperature, {sc.date}", "LST by date", "deg C", lg, date=sc.date,
            role=role[i], product_id=sc.meta["usgs_product_id"], acquired_utc=sc.meta["datetime"][:19],
            note="Late-morning (about 11:04 local time) surface temperature, not air temperature")
        lg = continuous_png(f"anomaly_c_{sc.tag}", read(f"anomaly_c_{sc.tag}"), "RdBu_r", -10, 10)
        add(f"anomaly_c_{sc.tag}", f"LST anomaly vs city median, {sc.date}", "Anomaly by date", "deg C", lg, date=sc.date,
            role=role[i])

    cm = lambda name: np.where(city, read(name), np.nan)  # noqa: E731
    add("lst_c_core2026_mean", "Mean LST, summer 2026 (4 scenes)", "Composite", "deg C",
        continuous_png("lst_c_core2026_mean", read("lst_c_core2026_mean"), "inferno", 28, 60))
    add("mean_anomaly_c", "Mean LST anomaly vs city median (9 scenes, 2021-2026)", "Composite", "deg C",
        continuous_png("mean_anomaly_c", cm("mean_anomaly_c"), "RdBu_r", -10, 10))
    add("hot_frequency", "Hot frequency: share of clear dates with z >= 1", "Hotspots", "share 0-1",
        continuous_png("hot_frequency", cm("hot_frequency"), "YlOrRd", 0, 1))
    add("persistent_hotspot", "Persistent hotspots (hot on >= 75 % of dates, >= 1 ha)", "Hotspots", "class",
        categorical_png("persistent_hotspot", np.where(read("persistent_hotspot") > 0, read("persistent_hotspot"), np.nan),
                        {1: ("Persistent hot (z >= 1)", "#f46d43"), 2: ("Persistent very hot (z >= 2)", "#a50026")}),
        kind="categorical")
    add("anomaly_sd_c", "Between-date variability of the anomaly (uncertainty)", "Quality", "deg C",
        continuous_png("anomaly_sd_c", cm("anomaly_sd_c"), "viridis", 0, 3))
    add("n_clear_obs", "Number of clear observations", "Quality", "count",
        continuous_png("n_clear_obs", np.where(city, read("n_clear_obs"), np.nan), "viridis", 0, len(build)))
    add("priority_score", "People-weighted cooling priority (300 m cells)", "Priority", "score 0-100",
        continuous_png("priority_score", read("priority_score"), "magma_r", 0, 100))
    add("model_prediction_c", "Model-fitted LST anomaly (LightGBM)", "Drivers", "deg C",
        continuous_png("model_prediction_c", read("model_prediction_c"), "RdBu_r", -10, 10))
    add("model_residual_c", "Model residual: observed minus out-of-block prediction", "Drivers", "deg C",
        continuous_png("model_residual_c", read("model_residual_c"), "PuOr_r", -4, 4))
    groups = json.loads((C.OUT / "models" / "features.json").read_text())["groups"]
    gnames = sorted(set(groups.values()))
    palette = ["#d95f02", "#7570b3", "#a6761d", "#1b9e77", "#666666", "#1f78b4"]
    add("dominant_warming_factor", "Dominant warming factor group (TreeSHAP)", "Drivers", "class",
        categorical_png("dominant_warming_factor", np.where(read("dominant_warming_factor") > 0, read("dominant_warming_factor"), np.nan),
                        {i + 1: (g, palette[i % len(palette)]) for i, g in enumerate(gnames)}), kind="categorical")
    for g in gnames:
        key = f"shap_{g.split(' ')[0].replace('-', '')}_c"
        add(key, f"SHAP contribution: {g}", "Drivers", "deg C", continuous_png(key, read(key), "RdBu_r", -4, 4))
    for d in (5, 10, 20):
        key = f"scenario_canopy_plus{d}_delta_c"
        add(key, f"What-if: +{d} pp tree canopy (model-implied change)", "Scenario", "deg C",
            continuous_png(key, read(key), "BuGn_r", -4, 0),
            note="Association learned across the city; late-morning surface temperature; not a forecast")
    lever_file = TABLES / "levers_summary.json"
    if lever_file.exists():  # step 8b
        lev = json.loads(lever_file.read_text(encoding="utf-8"))
        add("lever_package_delta_c", "What-if: trees + light roofs + less asphalt (association-based change)", "Scenario", "deg C",
            continuous_png("lever_package_delta_c", read("lever_package_delta_c"), "BuGn_r", -5, 0),
            note="; ".join(f"{k}: {v}" for k, v in lev["definitions"].items()) + ". " + lev["label"])
        best = read("lever_best")
        add("lever_best", "Which lever cools the cell most", "Scenario", "class",
            categorical_png("lever_best", np.where(best > 0, best, np.nan),
                            {1: ("Trees", "#1b9e77"), 2: ("Light roofs", "#7570b3"), 3: ("Less asphalt", "#d95f02")}), kind="categorical",
            note="Largest association-based effect of the three levers at the scenario's intensity")
    trend_file = TABLES / "trend_summary.json"
    if trend_file.exists():  # step 10 is optional (large download)
        tr = json.loads(trend_file.read_text())
        span = f"{tr['years'][0]}-{tr['years'][-1]}"
        e, l = tr["early_period"], tr["late_period"]
        add("anomaly_trend_c_per_decade", f"Trend of the LST anomaly, {span} (Theil-Sen)", "Change", "deg C per decade",
            continuous_png("anomaly_trend_c_per_decade", read("anomaly_trend_c_per_decade"), "RdBu_r", -4, 4),
            note="Relative to the city median of each scene: movement within the city's ranking, not absolute warming")
        sig = read("anomaly_trend_significant")
        add("anomaly_trend_significant_c_per_decade", f"Trend of the LST anomaly, significant pixels only (FDR {tr['pixel_trend']['fdr']})",
            "Change", "deg C per decade",
            continuous_png("anomaly_trend_significant_c_per_decade",
                           np.where(sig == 1, read("anomaly_trend_c_per_decade"), np.nan), "RdBu_r", -4, 4),
            geotiff="../rasters/anomaly_trend_c_per_decade.tif")
        add("anomaly_change_c", f"Anomaly change: {l[0]}-{l[1]} minus {e[0]}-{e[1]}", "Change", "deg C",
            continuous_png("anomaly_change_c", read("anomaly_change_c"), "RdBu_r", -6, 6))
        add("ndvi_change", f"NDVI change: {l[0]}-{l[1]} minus {e[0]}-{e[1]}", "Change", "index",
            continuous_png("ndvi_change", read("ndvi_change"), "BrBG", -0.3, 0.3))
        for per_ in (e, l):
            key = f"hot_frequency_{per_[0]}_{per_[1]}"
            add(key, f"Hot frequency {per_[0]}-{per_[1]}", "Change", "share 0-1", continuous_png(key, read(key), "YlOrRd", 0, 1))
        cls = read("hot_change_class")
        add("hot_change_class", "Emerging, persistent and faded hotspots", "Change", "class",
            categorical_png("hot_change_class", np.where(cls > 0, cls, np.nan),
                            {1: (f"Emerging (hot since {l[0]}, not in {e[0]}-{e[1]})", "#d7191c"),
                             2: ("Persistent in both periods", "#7b3294"),
                             3: (f"Faded (hot in {e[0]}-{e[1]}, not since {l[0]})", "#2b83ba")}), kind="categorical")
    modis_file = TABLES / "modis_summary.json"
    if modis_file.exists():  # step 11: MODIS, 1 km
        mo = json.loads(modis_file.read_text())
        note = "MODIS 1 km pixels: describes neighbourhoods, not blocks"
        at = {o["overpass"]: o["local_time"] for o in mo["overpasses"]}  # clock time of the mean overpass
        for key, title in (("afternoon_anomaly_c", f"Afternoon (about {at['aqua_day']}) LST anomaly, MODIS Aqua"),
                           ("evening_anomaly_c", f"Evening (about {at['terra_night']}) LST anomaly, MODIS Terra"),
                           ("night_anomaly_c", f"Night (about {at['aqua_night']}) LST anomaly, MODIS Aqua")):
            lim = 6 if key.startswith("afternoon") else 3
            add(key, f"{title}, summers {mo['composite_period'][-9:]}", "Day and night", "deg C",
                continuous_png(key, read(key), "RdBu_r", -lim, lim), note=note)
        dn = read("day_night_class")
        add("day_night_class", f"Hot by day (Landsat, 11:04) and warm at night (MODIS, about {at['aqua_night']})", "Day and night", "class",
            categorical_png("day_night_class", np.where(dn > 0, dn, np.nan),
                            {1: ("Hot by day and warm at night", "#a50026"), 2: ("Hot by day, cools at night", "#fdae61"),
                             3: ("Warm at night only", "#5e4fa2")}), kind="categorical", note=note)
    street_file = TABLES / "street_summary.json"
    if street_file.exists():  # step 12: 10 m street level
        from .fine import S_FACTOR
        from .s12_streets import read_fine
        fine_size = dict(image_size=[W * S_FACTOR, H * S_FACTOR], resolution_m=10)
        open_ground = read_fine("street_open") >= 0.5
        add("street_heat_c", "Street level: modelled 10 m LST anomaly of the space between buildings", "Street level", "deg C",
            fine_png("street_heat_c", np.where(open_ground, read_fine("street_heat_c"), np.nan), "turbo", -8, 8),
            note="Modelled from 10 m predictors and tied to the Landsat measurement at 90 m; buildings are cut out", **fine_size)
        add("street_shade", "Street level: share of open ground in shade (15 July, 10:00 / 13:00 / 16:00)", "Street level", "share 0-1",
            fine_png("street_shade", np.where(open_ground, read_fine("street_shade"), np.nan), "YlGnBu", 0, 1),
            note="Geometric shade of trees (1 m canopy heights) and buildings (approximate heights)", **fine_size)
    action_file = TABLES / "actions_summary.json"
    green_file = TABLES / "green_spaces_summary.json"  # step 12c
    if action_file.exists():  # step 12b
        add("walk_to_metro_sun_share", "Share of the walk to the nearest metro station that is in the sun (16:00, 15 July)", "Street level",
            "share 0-1", continuous_png("walk_to_metro_sun_share", read("walk_to_metro_sun_share"), "YlOrRd", 0, 1),
            note="Shortest walk along the street network, streets within about 1.2 km of a station; geometric shade")
    add("ndvi_mean", "NDVI (mean of build scenes)", "Factors", "index", continuous_png("ndvi_mean", read("ndvi_mean"), "YlGn", 0, 0.7))
    add("ndbi_mean", "NDBI (mean of build scenes)", "Factors", "index", continuous_png("ndbi_mean", read("ndbi_mean"), "PuOr", -0.3, 0.3))
    add("bsi_mean", "Bare soil index (mean of build scenes)", "Factors", "index", continuous_png("bsi_mean", read("bsi_mean"), "YlOrBr", -0.2, 0.3))
    add("albedo_mean", "Shortwave albedo (mean of build scenes)", "Factors", "fraction", continuous_png("albedo_mean", read("albedo_mean"), "gray", 0.08, 0.35))
    add("canopy_frac", "Tree canopy share (Meta/WRI canopy height >= 3 m)", "Factors", "share 0-1",
        continuous_png("canopy_frac", load_layer("canopy_frac"), "Greens", 0, 0.8))
    add("bldg_frac", "Building footprint share (OSM)", "Factors", "share 0-1",
        continuous_png("bldg_frac", load_layer("bldg_frac"), "Greys", 0, 0.7))
    add("road_frac", "Road surface share (OSM, assumed widths)", "Factors", "share 0-1",
        continuous_png("road_frac", load_layer("road_frac"), "Greys", 0, 0.6))
    add("pop_per_cell", "Residents per 30 m cell (official 2025 totals, dasymetric)", "Factors", "people",
        continuous_png("pop_per_cell", np.where(city, load_layer("pop_per_cell"), np.nan), "cividis", 0, 15))

    # districts with statistics
    dst = gpd.read_file(VECTORS / "districts.geojson")
    stats_ = pd.read_csv(TABLES / "district_stats.csv")
    comp = stats_[stats_.scope == "composite"].drop(columns=["scope", "role"])
    prio = pd.read_csv(TABLES / "priority_by_district.csv")
    scen = pd.read_csv(TABLES / "scenario_canopy.csv")
    s10 = scen[(scen.delta_canopy_pp == 10) & (scen.variant == "matched response")][["scope", "delta_lst_c", "trees_equivalent"]]
    s10.columns = ["district", "scenario_plus10pp_delta_lst_c", "scenario_plus10pp_trees"]
    merged = dst.merge(comp, left_on="name", right_on="district").drop(columns="district")
    merged = merged.merge(prio[["district", "mean_priority", "very_high_cells", "robust_cells"]], left_on="name", right_on="district").drop(columns="district")
    merged = merged.merge(s10, left_on="name", right_on="district").drop(columns="district")
    merged["rank_hot_share"] = merged["hot_share"].rank(ascending=False).astype(int)
    merged["rank_anomaly_median"] = merged["anomaly_median_c"].rank(ascending=False).astype(int)
    merged["hot_share_pct"] = merged["hot_share"] * 100
    num = merged.select_dtypes("number").columns
    merged[num] = merged[num].round(3)
    merged.to_file(VECTORS / "districts_stats.geojson", driver="GeoJSON")

    hs = json.loads((TABLES / "hotspot_summary.json").read_text())
    model = json.loads((TABLES / "model_summary.json").read_text())
    val = json.loads((TABLES / "validation_summary.json").read_text())
    pr = json.loads((TABLES / "priority_summary.json").read_text())
    sc = json.loads((TABLES / "scenario_canopy.json").read_text())
    scene_tbl = pd.read_csv(TABLES / "scenes.csv")
    hot_d = merged.sort_values("hot_share", ascending=False).iloc[0]
    cool_d = merged.sort_values("anomaly_median_c").iloc[0]
    best_cv = model["cv"]
    summary = dict(
        city=dict(districts=12, area_km2=round(hs["city_area_km2"], 1), population_2025=int(sum(C.DISTRICT_POPULATION_2025.values()))),
        data=dict(scenes_total=len(scene_tbl), build_scenes=hs["build_scenes"], holdout_scenes=hs["holdout_scenes"],
                  overpass_local_time="about 11:04 (06:04 UTC)", sensor="Landsat 8/9 Collection 2 Level-2, path 154 row 031"),
        hotspots=dict(rule="hot = robust z >= 1 within the scene; hotspot = hot on >= 75 % of clear dates, patch >= 1 ha",
                      patches=hs["n_hotspot_patches"], area_km2=round(hs["hotspot_area_km2"], 2),
                      share_of_city_land_pct=round(hs["hotspot_share_of_land"] * 100, 2),
                      mean_anomaly_vs_city_c=round(hs["hotspot_mean_anomaly_c"], 2),
                      mean_anomaly_vs_green_reference_c=round(hs["hotspot_minus_green_c"], 2),
                      residents_in_hotspots=int(hs["population_in_hotspots"]),
                      area_by_surface_type_ha=hs["hotspot_area_by_surface_type_ha"]),
        districts=dict(highest_hotspot_share=dict(name=hot_d["name"], hot_share_pct=float(hot_d["hot_share_pct"])),
                       coolest_median=dict(name=cool_d["name"], anomaly_median_c=float(cool_d["anomaly_median_c"]))),
        stability=dict(holdout=[dict(date=h["date"], hotspot_pixels_hot_pct=round(h["hotspot_pixels_hot_on_holdout"] * 100, 1),
                                     lift=round(h["lift_over_base_rate"], 1), jaccard=round(h["jaccard"], 3),
                                     chance_jaccard=round(h["chance_jaccard"], 3)) for h in hs["holdout"]],
                       pairwise_jaccard_mean=round(hs["stability"]["pairwise_jaccard_mean"], 3),
                       district_rank_spearman_mean=round(hs["stability"]["district_rank_spearman_mean"], 3)),
        drivers=dict(model=model["best_model"], n_cells=model["n_cells"], n_features=model["n_features"],
                     r2_random=round(best_cv["random 5-fold"]["r2"], 3),
                     r2_spatial_blocks=round(best_cv["spatial blocks 3 km (5-fold)"]["r2"], 3),
                     r2_leave_one_district_out=round(best_cv["leave-one-district-out"]["r2"], 3),
                     rmse_spatial_blocks_c=round(best_cv["spatial blocks 3 km (5-fold)"]["rmse"], 2),
                     shap_group_share=model["shap_groups"],
                     wording="associations from a predictive model, not causal effects"),
        validation=dict(reference_zones_hot=val["spatial"]["hot_zones_as_expected"],
                        reference_zones_cool=val["spatial"]["cool_zones_as_expected"],
                        landcover_median_anomaly_c=val["spatial"]["landcover_median_anomaly_c"],
                        leafy_vs_sparse_residential_c=val["spatial"]["residential_contrast"][-1]["contrast_c"],
                        published_rank_spearman_2026=round(val["published"]["spearman_anomaly_vs_published_dev_2026"], 2)),
        priority=dict(cells=pr["n_cells"], cell_size_m=pr["cell_size_m"], robust_top_decile_cells=pr["robust_cells"],
                      residents_in_top_decile=int(pr["population_in_top_decile"]), actions_in_top_decile=pr["actions_in_top_decile"]),
        scenario=dict(label=sc["label"], city=sc["curves"]["city"],
                      within_block_slope_c_per_10pp=round(sc["within_block_regression"]["slope_c_per_10pp"], 2)),
        trends=None if not trend_file.exists() else dict(
            scenes=tr["scenes"], years=[tr["years"][0], tr["years"][-1]],
            area_km2=tr["change"]["area_km2"],
            significant_warming_share_pct=round(tr["pixel_trend"]["share_significant_warming"] * 100, 1),
            significant_cooling_share_pct=round(tr["pixel_trend"]["share_significant_cooling"] * 100, 1),
            park=dict(name=tr["park"]["zone"], phases=tr["park"]["phases"],
                      difference_in_differences_c=tr["park"].get("difference_in_differences_c")),
            caveat=tr["caveat"]),
        day_and_night=None if not modis_file.exists() else dict(
            landsat_vs_modis_same_day=mo["cross_sensor"]["pairs_within_45_min_and_40_deg"],
            overpasses=mo["overpasses"], overpass_time_note=mo["overpass_time_note"],
            pattern_spearman_vs_landsat=mo["pattern_spearman_vs_landsat"],
            hotspot_area_warm_at_night_share=mo["hotspot_area_warm_at_night_share"],
            hotspot_area_warm_at_night_by_type_share=mo["hotspot_area_warm_at_night_by_type_share"],
            priority_top_decile_warm_at_night_share=mo["priority_top_decile_warm_at_night_share"], caveat=mo["caveat"]),
        street_level=None if not street_file.exists() else (lambda s: dict(
            resolution_m=s["resolution_m"], wording=s["downscaling"]["wording"],
            method=s["downscaling"]["method"], scale_step_validation=s["downscaling"]["scale_step_validation"],
            slopes=s["downscaling"]["slopes"],
            agreement_with_landsat_at_90m_rmse_c=s["downscaling"]["consistency_rmse_c"][-1],
            shade=s["shade"], buildings=s["buildings"],
            streets={k: v for k, v in s["streets"].items() if k != "canopy_response"},
            canopy_response=s["streets"]["canopy_response"], limitations=s["limitations"]))(json.loads(street_file.read_text(encoding="utf-8"))),
        levers=None if not lever_file.exists() else dict(
            label=lev["label"], definitions=lev["definitions"], per_m2=lev["per_m2"], city=lev["city"], hotspots=lev["hotspots"],
            light_roofs_city_energy_balance_c=lev["light_roofs_city_energy_balance_c"], best_lever=lev["best_lever"],
            canopy_by_distance_to_water=lev["canopy_by_distance_to_water"], canopy_slope_vs_scene_heat=lev["canopy_slope_vs_scene_heat"],
            limitations=lev["limitations"]),
        actions=None if not action_file.exists() else (lambda a: dict(
            shade_date=a["shade_date"], open_places=a["open_places"], parking=a["parking"],
            planting={k: v for k, v in a["planting"].items() if k != "by_district"},
            walks=a["walks"], limitations=a["limitations"]))(json.loads(action_file.read_text(encoding="utf-8"))),
        published_tashkent=None if not (TABLES / "published_tashkent.json").exists() else (lambda p: dict(
            muslimbekov_2026=dict(source=p["muslimbekov_2026"]["source"], published=p["muslimbekov_2026"]["published"],
                                  ours_median_composite={k: p["muslimbekov_2026"]["ours"][0][k] for k in p["muslimbekov_2026"]["published"]}),
            hydromet_2026=dict(source=p["hydromet_2026"]["source"], published=p["hydromet_2026"]["published"],
                               ours_by_period=p["hydromet_2026"]["ours_by_period"], weather=p["hydromet_2026"]["weather"]),
            nurjanah_2026=dict(source=p["nurjanah_2026"]["source"], published=p["nurjanah_2026"]["published"],
                               ours_definition=p["nurjanah_2026"]["ours_definition"],
                               ours_rate_pct_per_year=p["nurjanah_2026"]["ours_rate_pct_per_year"],
                               reading=p["nurjanah_2026"]["reading"]),
            **({} if "fayzullaev_2024" not in p else dict(
                fayzullaev_2024={k: p["fayzullaev_2024"][k] for k in ("source", "published", "ndvi_threshold", "scenes", "change_first_to_last",
                                                                        "district_rank_agreement", "reading")},
                mukhamedjanov_2024={k: p["mukhamedjanov_2024"][k] for k in (
                    "source", "sites", "air_c_per_10pp_canopy", "no_effect_at_canopy_pct", "cool_rule_canopy_pct",
                    "landsat_surface_c_per_10pp_canopy", "reading")},
                context=p["context"]))))(json.loads((TABLES / "published_tashkent.json").read_text(encoding="utf-8"))),
        green_spaces=None if not green_file.exists() else (lambda g: {k: v for k, v in g.items() if k != "by_class"} | dict(by_class=g["by_class"]))(
            json.loads(green_file.read_text(encoding="utf-8"))),
        limitations=[
            "Land surface temperature at about 11:04 local time; not air temperature and not the daily peak.",
            "The thermal band is acquired at 100 m and resampled to 30 m by USGS; objects smaller than ~1 ha are blended.",
            "Published accuracy of the Landsat C2 L2 surface temperature is about 2-4 K RMSE; no validation exists for Central Asia. Conclusions rest on within-scene contrasts.",
            "Emissivity comes from ASTER GED (2000-2008): metal roofs and recently changed surfaces can be reported too cold or too warm.",
            "Driver contributions are associations from a predictive model; residuals remain spatially autocorrelated.",
            "Population is modelled (official district totals spread over residential built volume), not a census grid.",
        ],
    )
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    manifest = dict(
        title="Tashkent Urban Heat - ML outputs", crs_overlays="EPSG:3857", bounds_leaflet=bounds_lonlat(),
        image_size=[W, H], layers=layers,
        vectors=[
            dict(id="districts_stats", file="../vectors/districts_stats.geojson", title="Districts with statistics"),
            dict(id="hotspots", file="../vectors/hotspots.geojson", title="Persistent hotspot patches, ranked by hazard"),
            dict(id="priority_grid", file="../vectors/priority_grid.geojson", title="People-weighted cooling priority, 300 m"),
            dict(id="sensitive_sites", file="../vectors/sensitive_sites.geojson", title="Schools, kindergartens, hospitals: heat within 100 m"),
            dict(id="reference_zones", file="../vectors/reference_zones.geojson", title="Reference zones of the brief (validation)"),
            dict(id="city", file="../vectors/city.geojson", title="City boundary"),
        ] + ([dict(id="hotspot_change", file="../vectors/hotspot_change.geojson",
                   title="Emerging and faded hotspots since 2013-2017")] if trend_file.exists() else [])
        + ([dict(id="streets_priority", file="../vectors/streets_priority.geojson",
                 title="500 street pieces to shade first (hot, sunny, people living along them)")] if street_file.exists() else [])
        + ([dict(id="open_places_shade", file="../vectors/open_places_shade.geojson",
                 title="Bus stops, school and kindergarten grounds, playgrounds: shade at 10:00, 13:00 and 16:00, ranked by need"),
            dict(id="parking_lots", file="../vectors/parking_lots.geojson",
                 title="Open-air car parks: area, tree canopy, heat, trees that would fit"),
            dict(id="walk_graph", file="../vectors/walk_graph.parquet", format="GeoParquet, EPSG:32642",
                 title="Walking graph with shade by hour; used by `python -m uhi.route` for the coolest route between two points")]
           if action_file.exists() else [])
        + ([dict(id="green_spaces", file="../vectors/green_spaces.geojson",
                 title="Parks and gardens: tree canopy against the field-measured canopy rule, trees needed, residents within 300 m")]
           if green_file.exists() else []),
        tables=sorted(p.name for p in TABLES.glob("*")),
    )
    if street_file.exists():
        manifest["vector_tiles"] = json.loads((WEB / "tiles" / "metadata.json").read_text())
    (WEB / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    (WEB / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    size = sum(p.stat().st_size for p in OVERLAYS.glob("*.png")) / 1e6
    print(f"{len(layers)} overlays ({size:.1f} MB), image {W} x {H}, bounds {bounds_lonlat()}")
    print(json.dumps({k: summary[k] for k in ("hotspots", "districts", "stability", "drivers", "validation")}, indent=1, default=float)[:2600])


if __name__ == "__main__":
    main()
