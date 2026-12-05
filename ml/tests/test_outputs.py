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
