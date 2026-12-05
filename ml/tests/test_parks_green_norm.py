"""Unit tests for steps 20-21 (park cooling, green space per resident) and checks on their outputs."""
import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box
import geopandas as gpd

from uhi import config as C
from uhi.s20_parks import MEASURE_NOTES, first_peak, label, shape_metrics
from uhi.s21_green_norm import NORM_FLOOR, disk, weighted_median

T = C.OUT / "tables"


def test_first_peak_finds_the_turning_point():
    x = (np.arange(1, 11) - 0.5) * 30
    y = -((x - 180) / 100) ** 2 + 2  # warms away from the park, peaks at 180 m, then cools again
    L, t, how = first_peak(x, y, np.ones_like(x), 300)
    assert how == "turning point"
    assert L == pytest.approx(180, abs=2) and t == pytest.approx(2, abs=0.01)


def test_first_peak_reports_a_profile_still_rising():
    x = (np.arange(1, 11) - 0.5) * 30
    L, _, how = first_peak(x, 0.01 * x, np.ones_like(x), 300)
    assert how == "still rising at 300 m" and L == pytest.approx(300)


def test_shape_metrics_circle_and_strip():
    g = gpd.GeoDataFrame(geometry=[Point(0, 0).buffer(200, 256), box(0, 0, 60, 1000)], crs=C.CRS)
    m = shape_metrics(g)
    assert m.loc[0, "lsi"] == pytest.approx(1.0, abs=0.01)  # a circle is the most compact shape
    assert m.loc[0, "width_m"] == pytest.approx(400, abs=3)
    assert m.loc[1, "width_m"] == pytest.approx(60, abs=2)  # a 60 m strip: narrower than the thermal pixel
    assert m.loc[1, "lsi"] > 1.5


def test_unresolved_parks_are_never_called_non_cooling():
    row = pd.Series(dict(resolved=False, cools=False, canopy_share=0.0, ndvi_mean=0.1))
    card, action = label(row)
    assert card.startswith("unresolved") and "cannot measure" in action


def test_disk_area_and_weighted_median():
    assert disk(26.67).sum() == pytest.approx(np.pi * 26.67 ** 2, rel=0.01)
    assert weighted_median(np.array([1.0, 2.0, 100.0]), np.array([1.0, 5.0, 1.0])) == 2.0
    assert NORM_FLOOR == pytest.approx(10.2)


def test_measure_notes_say_surface_and_time():
    for g in ("LST by date", "Anomaly by date", "Composite", "Hotspots"):
        assert "11:04" in MEASURE_NOTES["groups"][g].get("time", "") + MEASURE_NOTES["groups"][g]["measures"]
    assert "not the air temperature" in MEASURE_NOTES["groups"]["LST by date"]["measures"]


# ---- outputs ---------------------------------------------------------------------------------------
@pytest.mark.skipif(not (T / "park_cards.csv").exists(), reason="step 20 not run")
def test_park_cards_consistent():
    t = pd.read_csv(T / "park_cards.csv")
    assert (t.loc[t["cools"], "resolved"]).all()
    assert (t.loc[~t["resolved"], "card"].str.startswith("unresolved")).all()
    assert (t.loc[t["cools"], "contrast_ci_low"] > 0).all()
    assert t.loc[~t["cools"], "cooling_intensity_c"].isna().all()
    assert t["canopy_share"].between(0, 1).all() and t["shade_13_share"].dropna().between(0, 1).all()
    s = json.loads((T / "park_cards_summary.json").read_text())
    a = s["access_city"]
    assert a["share_300m_cooling_park"] <= a["share_300m_any_green_1ha"] + 0.05
    assert 0 < s["refuges"]["sites_within_800m_of_shaded_park"] <= 1


@pytest.mark.skipif(not (T / "green_norm_by_district.csv").exists(), reason="step 21 not run")
def test_green_norm_table():
    t = pd.read_csv(T / "green_norm_by_district.csv")
    assert (t["public_green_ha"] <= t["public_green_broad_ha"] + 1e-6).all()
    assert (t["active_green_ha"] <= t["public_green_ha"] + 1e-6).all()
    city = t[t.district == "city"].iloc[0]
    d = t[t.district != "city"]
    assert d["population"].sum() == pytest.approx(city["population"], rel=1e-6)
    assert d["public_green_ha"].sum() == pytest.approx(city["public_green_ha"], rel=0.01)
    assert city["public_green_m2_per_resident"] == pytest.approx(city["public_green_ha"] * 1e4 / city["population"], rel=1e-3)
