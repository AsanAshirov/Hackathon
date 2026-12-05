"""Checks on the delivered outputs (skipped when the pipeline has not been run)."""
import json

import numpy as np
import pandas as pd
import pytest
import rasterio

from uhi import config as C

OUT = C.OUT
TABLES, RASTERS, VECTORS, WEB = OUT / "tables", OUT / "rasters", OUT / "vectors", OUT / "web"
pytestmark = pytest.mark.skipif(not (TABLES / "hotspot_summary.json").exists(), reason="outputs not built")


def read(name):
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        return src.read(1), src


def test_lst_rasters_are_in_celsius_on_the_analysis_grid():
    scenes = pd.read_csv(TABLES / "scenes.csv")
    assert len(scenes) >= 3
    for date in scenes["date"]:
        a, src = read(f"lst_c_{date.replace('-', '')}")
        assert src.crs.to_string() == C.CRS and src.res == (30.0, 30.0)
        v = a[np.isfinite(a)]
        assert v.size > 0.9 * a.size
        assert v.min() > 5 and v.max() < 75  # deg C in summer; a Kelvin or raw-DN raster fails here
        assert not np.isclose(v, C.ST_OFFSET - 273.15).any()  # no unmasked fill


def test_scene_roles_and_holdout_discipline():
    scenes = pd.read_csv(TABLES / "scenes.csv")
    summary = json.loads((TABLES / "hotspot_summary.json").read_text())
    hold = set(scenes[scenes.role == "holdout"]["date"])
    assert hold and hold == set(summary["holdout_scenes"])
    assert not hold & set(summary["build_scenes"])
    assert (scenes["city_clear_share"] >= 0.95).all()


def test_twelve_districts_with_statistics():
    d = pd.read_csv(TABLES / "district_stats.csv")
    comp = d[d.scope == "composite"]
    assert comp["district"].nunique() == 12 and "Yangihayot" in set(comp["district"])
    for col in ("lst_mean_c", "lst_median_c", "hot_area_ha", "hot_share"):
        assert comp[col].notna().all()
    assert comp["hot_share"].between(0, 1).all()


def test_hotspot_patches_respect_the_minimum_size():
    h = pd.read_csv(TABLES / "hotspots_ranked.csv")
    assert (h["area_ha"] >= C.MIN_PATCH_PX * 0.09 - 1e-6).all()
    mask, _ = read("persistent_hotspot")
    assert (mask > 0).sum() * 0.09 == pytest.approx(h["area_ha"].sum(), rel=1e-3)


def test_population_matches_official_district_totals():
    pop, _ = read("pop_per_cell")
    layer = C.INTERIM / "layers" / "district_id.tif"
    if not layer.exists():
        pytest.skip("intermediate layers not built")
    with rasterio.open(layer) as src:
        district = src.read(1)
    names = {v: k for k, v in enumerate(C.DISTRICT_RELATIONS.values(), 1)}
    assert np.nansum(pop[district > 0]) == pytest.approx(sum(C.DISTRICT_POPULATION_2025.values()), rel=1e-3)
    check = pd.read_csv(TABLES / "population_check.csv").set_index("district")["official_2025"]
    assert check.sum() == sum(C.DISTRICT_POPULATION_2025.values()) and len(names) == 12


def test_reference_zones_behave_as_the_brief_expects():
    z = pd.read_csv(TABLES / "reference_zones.csv")
    assert len(z) == 14
    assert (z[z.expected == "hot"]["anomaly_mean_c"] > 0).all()
    assert (z[z.expected == "cool"]["anomaly_mean_c"] < 0).all()


def test_spatial_validation_is_reported_next_to_random():
    cv = pd.read_csv(TABLES / "model_cv.csv")
    schemes = set(cv["scheme"])
    assert {"random 5-fold", "spatial blocks 3 km (5-fold)", "leave-one-district-out"} <= schemes
    best = json.loads((TABLES / "model_summary.json").read_text())["best_model"]
    b = cv[cv.model == best].set_index("scheme")["r2"]
    assert b["random 5-fold"] >= b["spatial blocks 3 km (5-fold)"] >= b["leave-one-district-out"]


def test_model_uses_no_coordinates_and_nothing_thermal():
    feats = json.loads((OUT / "models" / "features.json").read_text())["features"]
    banned = ("lst", "lon", "lat", "row", "col", "x_", "y_", "dT", "temp", "emis", "district")
    assert not [f for f in feats if any(f.lower().startswith(b.lower()) for b in banned)]


def test_priority_grid_has_scores_and_actions():
    p = pd.read_csv(TABLES / "priority_ranked.csv")
    assert p["priority_score"].between(0, 100).all()
    assert p["action"].notna().all()
    assert (p["priority_score"].diff().dropna() <= 1e-9).all()  # ranked
    assert (p[["H", "E", "G"]].min().min() >= 0) and (p[["H", "E", "G"]].max().max() <= 1)


def test_web_manifest_points_to_existing_files():
    man = json.loads((WEB / "manifest.json").read_text())
    (s, w), (n, e) = man["bounds_leaflet"]
    assert 41.0 < s < n < 41.6 and 69.0 < w < e < 69.6
    for layer in man["layers"]:
        assert (WEB / layer["file"]).exists(), layer["file"]
        assert (WEB / layer["geotiff"]).resolve().exists(), layer["geotiff"]
    for v in man["vectors"]:
        assert (WEB / v["file"]).resolve().exists(), v["file"]


# ---- step 11: MODIS ---------------------------------------------------------------------------------------
modis = pytest.mark.skipif(not (TABLES / "modis_summary.json").exists(), reason="MODIS step not run")


@modis
def test_modis_layers_are_on_the_analysis_grid_and_centred_on_the_city():
    for name in ("afternoon_anomaly_c", "evening_anomaly_c", "night_anomaly_c"):
        a, src = read(name)
        assert src.crs.to_string() == C.CRS and src.res == (30.0, 30.0)
        v = a[np.isfinite(a)]
        assert v.size > 400_000 and abs(np.median(v)) < 0.5 and np.abs(v).max() < 15  # an anomaly, not a temperature
    cls, _ = read("day_night_class")
    assert set(np.unique(cls)) <= {0, 1, 2, 3}


@modis
def test_modis_cross_sensor_table_and_pattern_matrix():
    cross = pd.read_csv(TABLES / "modis_vs_landsat.csv")
    assert len(cross) >= 50 and cross["pearson_r"].between(-1, 1).all() and (cross["pixels"] >= 200).all()
    assert cross["modis_view_angle_deg"].abs().max() <= 65
    pat = pd.read_csv(TABLES / "modis_pattern_correlation.csv", index_col=0)
    assert list(pat.index) == list(pat.columns) == ["landsat_1104", "terra_day", "aqua_day", "terra_night", "aqua_night"]
    assert np.allclose(np.diag(pat), 1) and np.allclose(pat, pat.T)
    d = pd.read_csv(TABLES / "district_day_night.csv")
    assert d["district"].nunique() == 12 and sorted(d["rank_aqua_night"]) == list(range(1, 13))


@modis
def test_night_columns_do_not_change_the_priority_ranking():
    p = pd.read_csv(TABLES / "priority_ranked.csv")
    h = pd.read_csv(TABLES / "hotspots_ranked.csv")
    for t in (p, h):
        assert {"night_anomaly_c", "warm_at_night"} <= set(t.columns)
        assert t["night_anomaly_c"].notna().mean() > 0.95
    thr = json.loads((TABLES / "modis_summary.json").read_text())["night_warm_threshold_c"]
    ok = p["night_anomaly_c"].notna() & ((p["night_anomaly_c"] - thr).abs() > 0.006)  # the column is rounded to 0.01
    assert (p.loc[ok, "warm_at_night"] == (p.loc[ok, "night_anomaly_c"] >= thr)).all()
    assert (p["priority_score"].diff().dropna() <= 1e-9).all()  # still ranked by the daytime score


# ---- step 12: street level ----------------------------------------------------------------------------------
streets = pytest.mark.skipif(not (TABLES / "street_summary.json").exists(), reason="street-level step not run")


def read_scaled(name):
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        a = src.read(1)
        return np.where(a == src.nodata, np.nan, a.astype("float32") * src.scales[0]), src


@streets
def test_street_level_map_averages_back_to_the_landsat_measurement():
    from uhi.grid import block_reduce
    fine, src = read_scaled("street_heat_c")
    assert src.res == (10.0, 10.0) and src.crs.to_string() == C.CRS
    assert fine.shape == tuple(3 * n for n in read("mean_anomaly_c")[0].shape)
    landsat = block_reduce(read("mean_anomaly_c")[0], 3, np.mean)  # 90 m, NaN where any pixel is missing
    h, w = landsat.shape
    back = block_reduce(fine[:h * 9, :w * 9], 9, np.mean)  # NaN where the 90 m cell is not wholly inside the city
    ok = np.isfinite(back) & np.isfinite(landsat)
    assert ok.sum() > 40_000
    assert np.sqrt(np.mean((back[ok] - landsat[ok]) ** 2)) < 0.1  # deg C
    assert np.nanstd(fine) > np.nanstd(np.where(ok, landsat, np.nan))  # and it does add detail below 90 m


@streets
def test_street_level_shares_are_shares_and_shade_includes_tree_canopy():
    shade, canopy, open_ = (read_scaled(n)[0] for n in ("street_shade", "street_canopy", "street_open"))
    for a in (shade, canopy, open_):
        v = a[np.isfinite(a)]
        assert v.min() >= 0 and v.max() <= 1
    m = np.isfinite(shade) & (open_ == 1) & (canopy == 1)
    assert m.sum() > 1000 and shade[m].min() >= 0.99  # ground under a closed crown is in shade at every hour
    s = json.loads((TABLES / "street_summary.json").read_text(encoding="utf-8"))
    hours = s["shade"]["open_ground_in_shade_share"]
    assert hours["13:00"] < hours["10:00"] and hours["13:00"] < hours["16:00"]  # shortest shadows around solar noon


@streets
def test_sharpening_beats_interpolation_in_districts_it_has_not_seen():
    v = pd.read_csv(TABLES / "street_downscaling_validation.csv")
    assert set(v["step"]) == {"270 m -> 90 m", "810 m -> 270 m"}
    used = v[v["method"].str.contains("(used)", regex=False)].set_index("step")
    assert (used["tested_on"] == "districts left out of the fit").all()
    assert (used["worst_district"] > 0).all()  # better than interpolation in every district, at both scale steps
    at90 = v[v["step"] == "270 m -> 90 m"].set_index("method")
    ours = used.loc["270 m -> 90 m"]
    assert ours["detail_variance_recovered"] > 0.2
    assert ours["detail_variance_recovered"] > at90.loc["linear on NDVI only (TsHARP)", "detail_variance_recovered"]
    assert ours["detail_sd_predicted_c"] < ours["detail_sd_true_c"]  # contrasts are understated, not exaggerated
    assert at90.index.str.startswith("rejected").sum() == 1  # the approach that failed the test stays in the table


@streets
def test_sharpening_slopes_have_stable_physical_signs():
    s = pd.read_csv(TABLES / "street_sharpening_slopes.csv").set_index("predictor")
    cooler = ["ndvi", "canopy", "water", "shadow_overpass"]  # more of these than the surroundings -> cooler than the surroundings
    assert (s.loc[cooler, "slope_max_leave_one_district_out"] < 0).all()
    assert (s["slope_min_leave_one_district_out"] <= s["slope_max_leave_one_district_out"]).all()
    assert (s["deviation_sd_at_10m"] > s["deviation_sd_at_90m"]).all()  # the 10 m step is an extrapolation, and says so


@streets
def test_streets_are_ranked_and_priority_needs_heat_sun_and_people():
    named = pd.read_csv(TABLES / "streets_ranked.csv")
    assert list(named["rank"]) == list(range(1, len(named) + 1)) and (named["length_km"] >= 0.4).all()
    assert (named["shade_priority"].diff().dropna() <= 1e-9).all() and named["shade_priority"].between(0, 100).all()
    assert named[["shade_share", "canopy_share", "hot_length_share"]].stack().between(0, 1).all()
    by_d = pd.read_csv(TABLES / "street_stats_by_district.csv")
    assert by_d["district"].nunique() == 12
    assert (by_d["hot_and_unshaded_length_share"] <= by_d["unshaded_length_share"] + 1e-9).all()
    top = json.loads((VECTORS / "streets_priority.geojson").read_text(encoding="utf-8"))["features"]
    assert len(top) == 500 and all(f["properties"]["shade_priority"] > 0 for f in top)


@streets
def test_vector_tiles_hold_every_building_and_street_at_the_top_zoom():
    from uhi.tiles import BUFFER, EXTENT, LINE, POLYGON, decode_tile, tile_of
    meta = json.loads((WEB / "tiles" / "metadata.json").read_text())
    s = json.loads((TABLES / "street_summary.json").read_text(encoding="utf-8"))
    assert {l["id"] for l in meta["vector_layers"]} == {"buildings", "streets"}
    z = meta["maxzoom"]
    x, y = tile_of(69.2790, 41.3110, z)  # Amir Temur Square
    tile = decode_tile((WEB / "tiles" / str(z) / str(x) / f"{y}.pbf").read_bytes())
    b, st = tile["buildings"], tile["streets"]
    assert len(b) > 50 and len(st) > 50
    assert all(f["type"] == POLYGON and 2 <= f["properties"]["height_m"] <= 250 for f in b)
    assert all(f["type"] == LINE and f["properties"]["heat_class"] in ("cool", "mild", "warm", "hot", "very hot") for f in st)
    xy = np.array([p for f in b + st for ring in f["rings"] for p in ring])
    assert xy.min() >= -BUFFER and xy.max() <= EXTENT + BUFFER
    feats = s["tiles"]["features"]
    assert feats["buildings"][str(z)] == s["buildings"]["count"] and feats["streets"][str(z)] == s["streets"]["pieces"]
    assert feats["buildings"][str(meta["minzoom"])] < feats["buildings"][str(z)]  # generalised at low zoom
    man = json.loads((WEB / "manifest.json").read_text())
    assert man["vector_tiles"]["tiles"] == ["tiles/{z}/{x}/{y}.pbf"]
    fine = [l for l in man["layers"] if l.get("resolution_m") == 10]
    assert {l["id"] for l in fine} == {"street_heat_c", "street_shade"}
    assert all(l["image_size"] == [3 * n for n in man["image_size"]] for l in fine)
