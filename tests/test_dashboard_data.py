"""The dashboard must show what the ML pipeline computed: data/ and the API against ml/outputs/.

    .venv/bin/python -m pytest tests -q          (after pipeline/build_dashboard_data.py)
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

ROOT = Path(__file__).resolve().parents[1]
DATA, ML = ROOT / "data", ROOT / "ml" / "outputs"
api = TestClient(app)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(name: str) -> list[dict]:
    with (ML / "tables" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def grid():
    return [f["properties"] for f in load(DATA / "grid.geojson")["features"]]


def test_scenes_are_the_pipeline_scenes():
    meta = load(DATA / "meta.json")
    assert meta["synthetic"] is False
    scenes = {r["date"]: r for r in table("scenes.csv")}
    assert [s["date"] for s in meta["scenes"]] == sorted(scenes)
    for s in meta["scenes"]:
        assert (DATA / s["png"]).exists() and (DATA / "rasters" / f"lst_{s['date']}.npy").exists()
        assert abs(s["city_median_c"] - float(scenes[s["date"]]["lst_median_c"])) < 0.05
    assert set(meta["holdout_dates"]) == {r["date"] for r in table("holdout_metrics.csv")}


def test_no_nan_in_json():
    for name in ("meta.json", "grid.geojson", "districts.geojson", "hotspots.geojson", "drivers.json", "whatif.json", "validation.json"):
        json.loads((DATA / name).read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(f"{c} in {name}"))


def test_cells_carry_the_priority_index(grid):
    cells = [f["properties"] for f in load(ML / "vectors" / "priority_grid.geojson")["features"]]
    assert len(grid) == len(cells) and len({c["id"] for c in grid}) == len(grid)
    for g, c in zip(grid, cells):
        assert g["priority_rank"] == c["priority_rank"] and abs(g["priority"] - c["priority_score"]) <= 0.05
        assert g["district"] == c["district"] and g["action_key"] == c["action_key"]
    summary = load(ML / "tables" / "priority_summary.json")
    assert sum(g["action"] in ("act_first", "survey_non_green") for g in grid) == summary["top_decile_cells"]
    assert sum(g["robust"] for g in grid) == summary["robust_cells"]


def test_cell_temperatures_are_physical(grid):
    meta = load(DATA / "meta.json")
    for d in meta["core_dates"]:
        v = np.array([g["lst"][d] for g in grid if d in g["lst"]])
        assert len(v) > 0.99 * len(grid) and 20 < v.min() and v.max() < 65
        # the median of 300 m cell means sits close to the city median of 30 m pixels
        assert abs(np.median(v) - next(s for s in meta["scenes"] if s["date"] == d)["city_median_c"]) < 1.0


def test_districts_match_the_pipeline():
    ours = {f["properties"]["name"]: f["properties"] for f in load(DATA / "districts.geojson")["features"]}
    theirs = {f["properties"]["name"]: f["properties"] for f in load(ML / "vectors" / "districts_stats.geojson")["features"]}
    assert ours.keys() == theirs.keys() and len(ours) == 12
    for name, p in ours.items():
        t = theirs[name]
        assert abs(p["lst_median"] - t["lst_median_c"]) < 0.01 and abs(p["hotspot_share"] - t["hot_share"]) < 1e-3
        assert abs(p["hotspot_area_km2"] - t["hot_area_ha"] / 100) < 0.01
    assert sorted(p["rank_lst"] for p in ours.values()) == list(range(1, 13))


def test_hotspots_keep_the_hazard_ranking():
    ours = [f["properties"] for f in load(DATA / "hotspots.geojson")["features"]]
    theirs = table("hotspots_ranked.csv")
    assert [h["rank"] for h in ours] == list(range(1, len(theirs) + 1))
    assert [int(h["id"][1:]) for h in ours] == [int(r["hotspot_id"]) for r in theirs]
    hs = load(ML / "tables" / "hotspot_summary.json")
    assert abs(sum(h["area_km2"] for h in ours) - hs["hotspot_area_km2"]) < 0.05
    assert all(h["lst_core_mean"] is not None and h["status"] in ("ACT FIRST", "REQUIRES SURVEY", "MONITOR") for h in ours)


def test_api_health_reports_real_data():
    h = api.get("/api/health").json()
    assert h["ok"] and h["synthetic"] is False and h["model"]["kind"] == "lightgbm-scenarios"


def test_area_statistics_match_district_statistics():
    """30 m pixels inside a district polygon (Web-Mercator raster, /api/area) against district_stats.csv."""
    stats = {(r["district"], r["scope"]): r for r in table("district_stats.csv")}
    date = load(DATA / "meta.json")["core_dates"][0]
    for f in load(DATA / "districts.geojson")["features"]:
        g, name = f["geometry"], f["properties"]["name"]
        if g["type"] != "Polygon":
            continue  # /api/area takes one ring
        a = api.post("/api/area", json={"ring": g["coordinates"][0]}).json()
        assert abs(a["dates"][date]["median"] - float(stats[(name, date)]["lst_median_c"])) < 0.15, name
        assert abs(a["area_km2"] / f["properties"]["area_km2"] - 1) < 0.03, name


def test_point_query_reads_the_right_pixel():
    """A point inside the airport apron must be far hotter than one inside the Botanical Garden on every date."""
    zones = {z["name"]: z for z in load(DATA / "validation.json")["reference_zones"]}
    hot = next(z for n, z in zones.items() if "Airport" in n)
    cool = next(z for n, z in zones.items() if "Botanical" in n)
    for s in load(DATA / "meta.json")["scenes"]:
        t = [api.get("/api/point", params={"lon": z["lon"], "lat": z["lat"], "date": s["date"]}).json() for z in (hot, cool)]
        assert t[0]["pixel_lst_c"] - t[1]["pixel_lst_c"] > 5, s["date"]


def test_what_if_returns_the_scenario_numbers(grid):
    curves = load(ML / "tables" / "scenario_canopy.json")["curves"]
    for name in ("Sergeli", "Mirzo Ulug'bek", "Shayxontohur"):
        for row in curves[name]:
            p = api.post("/api/predict", json={"district": name, "canopy_pp": row["delta_canopy_pp"]}).json()
            assert math.isclose(p["lst_delta_c"], row["delta_lst_c"], abs_tol=0.006)
            assert p["interval_c"][0] <= p["lst_delta_c"] <= p["interval_c"][1] or math.isclose(p["interval_c"][1], p["lst_delta_c"], abs_tol=0.02)
            ids = [g["id"] for g in grid if g["district"] == name]
            c = api.post("/api/predict", json={"cell_ids": ids, "canopy_pp": row["delta_canopy_pp"]}).json()
            assert abs(c["lst_delta_c"] - row["delta_lst_c"]) < 0.1  # 300 m cell means of the same scenario raster
    assert api.post("/api/predict", json={"district": "Sergeli", "canopy_pp": 0}).json()["lst_delta_c"] == 0
    assert api.post("/api/predict", json={"district": "Sergeli", "canopy_pp": 25}).status_code == 422
    assert api.post("/api/predict", json={"district": "Atlantis", "canopy_pp": 5}).status_code == 404
    assert api.post("/api/predict", json={"cell_ids": ["nope"], "canopy_pp": 5}).status_code == 400


def test_sensitive_sites_sit_in_grid_cells(grid):
    sites = [f["properties"] for f in load(DATA / "sites.geojson")["features"]]
    ml = load(ML / "vectors" / "sensitive_sites.geojson")["features"]
    assert len(sites) == len(ml)
    ids = {c["id"] for c in grid}
    tagged = [s for s in sites if s["cell"]]
    assert len(tagged) >= 0.99 * len(sites)
    assert all(s["cell"] in ids for s in tagged)
    by_id = {f["properties"]["feature_id"]: f["properties"] for f in ml}
    for s in sites[:50]:
        assert s["anomaly_c"] == pytest.approx(by_id[s["id"]]["anomaly_100m_c"], abs=0.01)


def test_grid90_matches_the_model_cells(grid):
    g = load(DATA / "grid90.json")
    n = g["n"]
    assert n > 40_000 and all(len(g[k]) == n for k in ("row", "col", "lon", "lat", "district", "population", "wi5", "wi10", "wi20", "water_m"))
    # residents: the 90 m cells hold (almost) everyone the 300 m cells hold
    assert sum(g["population"]) == pytest.approx(sum(c["population"] for c in grid), rel=0.03)
    # canopy scenarios: the 90 m values are the model's own, so their mean agrees with the 300 m cell means
    m90 = sum(g["wi10"]) / n
    m300 = sum(c["wi10"] for c in grid if c["wi10"] is not None) / sum(1 for c in grid if c["wi10"] is not None)
    assert m90 == pytest.approx(m300, abs=0.15)
    assert all(-1 <= w < 20_000 for w in g["water_m"])


def test_planner_overlays_exist(grid):
    meta = load(DATA / "meta.json")
    assert (DATA / meta["overlays"]["plantable"]).exists()
    assert all("water_m" in c for c in grid)
    sites = [f["properties"] for f in load(DATA / "sites.geojson")["features"]]
    assert sum(1 for s in sites if s["cell90"]) == len(sites)


@pytest.mark.skipif(not (ML / "vectors" / "park_cards.geojson").exists(), reason="ML research step 20 has not run")
def test_research_additions_reach_the_dashboard():
    parks = [f["properties"] for f in load(DATA / "parks.geojson")["features"]]
    ml = [f["properties"] for f in load(ML / "vectors" / "park_cards.geojson")["features"]]
    assert len(parks) == len(ml)
    assert sum(p["cools"] for p in parks) == sum(bool(p["cools"]) for p in ml)
    assert all(not p["cools"] or p["resolved"] for p in parks)  # a park too narrow to measure is never said to cool
    ids = {p["id"] for p in parks}
    sites = [f["properties"] for f in load(DATA / "sites.geojson")["features"]]
    with_refuge = [s for s in sites if "refuge" in s]
    assert len(with_refuge) == len(table("sensitive_sites_nearest_refuge.csv"))
    assert all(s["refuge"]["park"] in ids for s in with_refuge if s["refuge"]["park"])
    by_id = {p["id"]: p for p in parks}
    assert all(by_id[s["refuge"]["park"]]["refuge"] == "shaded refuge" for s in with_refuge if s["refuge"]["park"])
    hs = [f["properties"] for f in load(DATA / "hotspots.geojson")["features"]]
    assert all("levers" in h for h in hs)
    meta = load(DATA / "meta.json")["research"]
    city = next(r for r in table("green_norm_by_district.csv") if r["district"] == "Olmazor")
    olm = next(f["properties"] for f in load(DATA / "districts.geojson")["features"] if f["properties"]["name"] == "Olmazor")
    assert olm["green"]["green_m2"] == pytest.approx(float(city["public_green_m2_per_resident"]), abs=0.01)
    assert meta["metal_roofs"]["scenario_km2"][0] > meta["metal_roofs"]["published_km2"]
