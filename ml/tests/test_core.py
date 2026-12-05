"""Unit tests for the pieces every number depends on. No data needed: `pytest tests/test_core.py`."""
import numpy as np
import pytest
from scipy import stats

from uhi import config as C
from uhi.grid import GRID, block_reduce
from uhi.s04_hotspots import drop_small_patches, getis_ord_gi_star, jaccard, kappa, persistence
from uhi.s05_features import focal_mean
from uhi.s10_trends import benjamini_hochberg, theil_sen_mann_kendall
from uhi.scene import clear_mask, dn_to_celsius, dn_to_reflectance, normalized_difference, robust_center_scale, water_mask


# ---- the organisers' technical check -------------------------------------------------------------
def test_surface_temperature_scale_factor():
    # USGS Collection 2 Level-2: Kelvin = DN * 0.00341802 + 149.0
    assert C.ST_SCALE == 0.00341802 and C.ST_OFFSET == 149.0
    c = dn_to_celsius(np.array([44947], "uint16"))[0]
    assert c + 273.15 == pytest.approx(302.63, abs=0.01)
    assert c == pytest.approx(29.48, abs=0.01)


def test_fill_value_is_not_a_temperature():
    out = dn_to_celsius(np.array([0, 1], "uint16"))
    assert np.isnan(out[0])  # DN 0 would otherwise read -124.15 deg C
    assert out[1] == pytest.approx(149.0 + 0.00341802 - 273.15)


def test_plausible_range_of_the_full_dn_range():
    out = dn_to_celsius(np.array([1, 65535], "uint16"))
    assert -125 < out[0] < -124 and 99 < out[1] < 100


def test_reflectance_scale():
    r = dn_to_reflectance(np.array([0, 7273, 10000, 65535], "uint16"))
    assert np.isnan(r[0])
    assert r[1] == pytest.approx(0.0, abs=1e-4)  # 7273 * 2.75e-5 - 0.2
    assert r[2] == pytest.approx(0.075)
    assert r[3] == 1.0  # clipped


@pytest.mark.parametrize("value, kept, water", [
    (21824, True, False),   # clear land, low cloud confidence
    (21952, True, True),    # clear water - must NOT be dropped by a "== 21824" shortcut
    (22080, True, False),   # clear, medium cloud confidence
    (21762, False, False),  # dilated cloud
    (22280, False, False),  # cloud, high confidence
    (23888, False, False),  # cloud shadow
    (54596, False, False),  # cirrus, high cirrus confidence
    (30048, False, False),  # snow
    (1, False, False),      # fill
])
def test_qa_pixel_bitmask(value, kept, water):
    qa = np.array([value], "uint16")
    assert bool(clear_mask(qa)[0]) is kept
    assert bool(water_mask(qa)[0]) is water


def test_qa_bits_are_the_documented_ones():
    assert C.QA_BAD_BITS == 0b111111  # fill, dilated cloud, cirrus, cloud, cloud shadow, snow
    assert C.QA_WATER_BIT == 1 << 7


# ---- grid ---------------------------------------------------------------------------------------------
def test_grid_is_on_the_landsat_lattice():
    # Landsat pixel edges lie at 15 m + k * 30 m in UTM
    for edge in GRID.bounds:
        assert (edge - 15) % 30 == 0
    assert GRID.width * 30 == GRID.right - GRID.left
    assert GRID.height * 30 == GRID.top - GRID.bottom


def test_block_reduce():
    a = np.arange(36, dtype="float32").reshape(6, 6)
    out = block_reduce(a, 3, np.nanmean)
    assert out.shape == (2, 2)
    assert out[0, 0] == a[:3, :3].mean()
    a[0, 0] = np.nan
    assert block_reduce(a, 3, np.nanmean)[0, 0] == np.nanmean(a[:3, :3])


def test_normalized_difference_handles_zero_sum():
    out = normalized_difference(np.array([0.4, 0.0]), np.array([0.2, 0.0]))
    assert out[0] == pytest.approx(1 / 3)
    assert np.isnan(out[1])


def test_focal_mean_ignores_nan_and_keeps_constants():
    a = np.full((20, 20), 3.0, "float32")
    a[5, 5] = np.nan
    out = focal_mean(a, 5)
    assert np.allclose(out, 3.0)


# ---- hotspot rule ---------------------------------------------------------------------------------------
def test_robust_scale_matches_sigma_for_normal_data_and_resists_outliers():
    rng = np.random.default_rng(0)
    v = rng.normal(40, 3, 200_000)
    med, sig = robust_center_scale(v)
    assert med == pytest.approx(40, abs=0.05) and sig == pytest.approx(3, abs=0.05)
    v[:2000] = 500  # 1 % wild values
    med2, sig2 = robust_center_scale(v)
    assert med2 == pytest.approx(40, abs=0.1) and sig2 == pytest.approx(3, abs=0.1)


def test_small_patches_are_dropped_with_8_connectivity():
    m = np.zeros((30, 30), bool)
    m[2:4, 2:7] = True  # 10 px
    m[10:12, 2:7] = True
    m[12, 7] = True  # diagonal neighbour -> 11 px patch
    out = drop_small_patches(m, 11)
    assert not out[2:4, 2:7].any()
    assert out[10:12, 2:7].all() and out[12, 7]


def test_persistence_frequency_and_minimum_observations():
    T = 8
    hot = np.zeros((T, 12, 12), bool)
    valid = np.ones((T, 12, 12), bool)
    hot[:6, 2:6, 2:6] = True  # 6 of 8 = 0.75 -> persistent, 16 px
    hot[:5, 8:12, 8:12] = True  # 5 of 8 -> not persistent
    valid[4:, 0, 0] = False  # only 4 observations
    freq, nobs, pers = persistence(hot, valid, freq_thr=0.75, min_obs=5, min_px=11)
    assert freq[3, 3] == pytest.approx(0.75) and pers[3, 3]
    assert freq[9, 9] == pytest.approx(0.625) and not pers[9, 9]
    assert np.isnan(freq[0, 0]) and nobs[0, 0] == 4


def test_cloudy_dates_do_not_count_against_a_pixel():
    hot = np.ones((6, 12, 12), bool)
    valid = np.ones((6, 12, 12), bool)
    hot[5], valid[5] = False, False  # the sixth date is cloudy everywhere
    freq, _, pers = persistence(hot, valid, min_obs=5, min_px=1)
    assert np.allclose(freq, 1.0) and pers.all()


def test_jaccard_and_kappa():
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([1, 0, 1, 0], bool)
    w = np.ones(4, bool)
    assert jaccard(a, b, w) == pytest.approx(1 / 3)
    assert jaccard(a, a, w) == 1.0
    assert kappa(a, b, w) == pytest.approx(0.0)
    assert kappa(a, a, w) == pytest.approx(1.0)


def test_gi_star_is_standard_normal_on_noise_and_finds_a_cluster():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 120))
    g = getis_ord_gi_star(x, radius=2)
    inner = g[10:-10, 10:-10]
    assert abs(inner.mean()) < 0.1 and inner.std() == pytest.approx(1.0, abs=0.1)
    x[50:60, 50:60] += 3
    assert getis_ord_gi_star(x, radius=2)[55, 55] > 5


# ---- trend statistics -------------------------------------------------------------------------------------
def test_theil_sen_and_mann_kendall_agree_with_scipy():
    rng = np.random.default_rng(2)
    t = np.arange(2013, 2027, dtype="float32")
    y = (0.1 * (t - 2013)[:, None] * np.array([0.0, 1.0, -2.0]) + rng.normal(0, 0.3, (t.size, 3))).astype("float32")
    slope, p, n = theil_sen_mann_kendall(y, t)
    for k in range(3):
        assert slope[k] == pytest.approx(stats.theilslopes(y[:, k], t)[0], abs=1e-4)
        assert p[k] == pytest.approx(stats.kendalltau(t, y[:, k], method="asymptotic").pvalue, rel=0.15, abs=0.02)
    assert (n == t.size).all()
    assert p[1] < 0.01 and p[2] < 0.001 and slope[2] < 0 < slope[1]


def test_trend_needs_enough_years():
    t = np.arange(10, dtype="float32")
    y = np.arange(10, dtype="float32")[:, None].repeat(2, 1)
    y[:5, 1] = np.nan
    slope, p, n = theil_sen_mann_kendall(y, t, min_n=8)
    assert slope[0] == pytest.approx(1.0) and np.isnan(slope[1]) and np.isnan(p[1]) and n[1] == 5


def test_benjamini_hochberg_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(3)
    p = np.concatenate([rng.uniform(size=900), rng.uniform(0, 1e-4, size=100)])
    p[::50] = np.nan
    ours = benjamini_hochberg(p, 0.05)
    ok = np.isfinite(p)
    assert (ours[ok] == multipletests(p[ok], 0.05, method="fdr_bh")[0]).all()
    assert not ours[~ok].any()


# ---- a second sensor: MODIS quality flags ---------------------------------------------------------------
def test_modis_lst_scale_and_quality_bits():
    from uhi.s11_modis import decode
    z = {
        "LST_Day_1km": np.array([0, 15000, 15000, 15000, 15000], "uint16"),
        # produced + good | produced, other quality, error <= 2 K | error <= 3 K | not produced (cloud)
        "QC_Day": np.array([0, 0, 0b01000001, 0b10000001, 0b00000010], "uint8"),
        "Day_view_time": np.array([255, 105, 105, 105, 105], "uint8"),
        "Day_view_angl": np.array([255, 65, 0, 130, 65], "uint8"),
    }
    d = decode(z, "Day")
    assert np.isnan(d["lst"][0])  # fill
    assert d["lst"][1] == pytest.approx(15000 * 0.02 - 273.15, abs=1e-3)  # 26.85 deg C
    assert np.isfinite(d["lst"][2])  # error <= 2 K is accepted
    assert np.isnan(d["lst"][3]) and np.isnan(d["lst"][4])  # error > 2 K, not produced
    assert np.isnan(d["time"][0]) and d["time"][1] == pytest.approx(10.5)  # local solar time, hours
    assert np.isnan(d["angle"][0]) and list(d["angle"][1:4]) == [0.0, -65.0, 65.0]


# ---- street level: building heights, sun, shadows, sharpening ---------------------------------------------
def test_building_height_from_osm_tags():
    import pandas as pd
    from uhi.s02_osm import LEVEL_HEIGHT_M, building_height, first_number
    assert first_number("12") == 12 and first_number("12 m") == 12 and first_number("4,5") == 4.5
    assert first_number("5;9") == 5 and np.isnan(first_number(None)) and np.isnan(first_number("high"))
    h, src = building_height(pd.Series(["20", None, None, "1", None]), pd.Series([None, "4", None, "3", "200"]))
    assert list(src) == ["osm height", "osm levels", "none", "osm levels", "none"]
    assert h[0] == 20 and h[1] == 4 * LEVEL_HEIGHT_M and np.isnan(h[2])
    assert h[3] == 3 * LEVEL_HEIGHT_M  # a 1 m "height" is implausible: fall back to the levels
    assert np.isnan(h[4])  # 200 levels is not a building in Tashkent


def test_fine_grids_nest_in_the_landsat_grid():
    from uhi.fine import D_PER_S, DGRID, SGRID
    assert SGRID.bounds == GRID.bounds == DGRID.bounds
    assert SGRID.shape == (GRID.height * 3, GRID.width * 3) and SGRID.res == 10.0
    assert DGRID.shape == (GRID.height * 12, GRID.width * 12) and DGRID.res == 2.5
    assert D_PER_S == 4


def test_sun_position_agrees_with_landsat_metadata_and_with_noon_geometry():
    from datetime import datetime, timedelta, timezone

    from uhi.fine import LAT, local_time, sun_position
    # SUN_ELEVATION / SUN_AZIMUTH of two scenes used in the project (scene centre, about 70 km from the city)
    for when, elevation, azimuth in ((datetime(2026, 7, 12, 6, 4, 7, tzinfo=timezone.utc), 63.45, 131.71),
                                     (datetime(2026, 8, 29, 6, 4, 31, tzinfo=timezone.utc), 53.17, 146.04)):
        el, az = sun_position(when)
        assert el == pytest.approx(elevation, abs=1.0) and az == pytest.approx(azimuth, abs=1.0)
    # solstice: the highest sun of the day stands due south at 90 - latitude + 23.44 degrees
    day = [sun_position(datetime(2026, 6, 21, 5, tzinfo=timezone.utc) + timedelta(minutes=m)) for m in range(300)]
    el, az = max(day)
    assert el == pytest.approx(90 - LAT + 23.44, abs=0.2) and az == pytest.approx(180, abs=1.5)
    assert sun_position(local_time(7, 15, 2))[0] < 0  # 02:00 local time: night
    assert sun_position(local_time(7, 15, 10))[1] < 180 < sun_position(local_time(7, 15, 16))[1]  # east, then west


def test_shadows_fall_away_from_the_sun_with_the_right_length():
    from uhi.fine import cast_shadows
    h = np.zeros((60, 60), "float32")
    h[30:32, 30:32] = 10.0  # a 10 m block on a 2.5 m grid
    south = cast_shadows(h, 45.0, 180.0, 2.5)  # sun in the south at 45 deg: a 10 m shadow to the north
    assert south[27:30, 30:32].all() and not south[:26, :].any()
    assert not south[32:, :].any() and not south[:, :30].any() and not south[:, 32:].any()
    low = cast_shadows(h, np.degrees(np.arctan(0.5)), 180.0, 2.5)  # tan = 0.5: twice as long
    assert 7 <= low[:30, 30].sum() <= 8
    east = cast_shadows(h, 45.0, 90.0, 2.5)  # morning sun in the east: shadow to the west
    assert east[30:32, 27:30].all() and not east[:, 32:].any()
    assert cast_shadows(h, -5.0, 0.0, 2.5).all()  # sun below the horizon
    assert not cast_shadows(np.zeros((10, 10)), 30.0, 135.0, 2.5).any()  # nothing to cast a shadow


def test_upsampling_keeps_constants_and_ignores_gaps():
    from uhi.s12_streets import block, block_target, upsample
    a = np.full((6, 6), 2.5, "float32")
    a[0, 0] = np.nan
    up = upsample(a, 3)
    assert up.shape == (18, 18) and np.allclose(up[np.isfinite(up)], 2.5) and np.isfinite(up[5:, 5:]).all()
    fine = np.arange(36, dtype="float32").reshape(6, 6)
    assert np.allclose(block(fine, 3), [[7, 10], [25, 28]])
    fine[:3, :3] = np.nan
    fine[0, 3:5] = np.nan  # 7 of 9 values left in the block: enough at a 60 % minimum share
    t = block_target(fine, 3)
    assert np.isnan(t[0, 0]) and np.isfinite(t[0, 1]) and np.isfinite(t[1]).all()


def test_sharpening_recovers_explainable_detail_and_beats_interpolation():
    from sklearn.linear_model import LinearRegression

    from uhi.s12_streets import scale_step
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1, 90, 90)).astype("float32")  # a predictor known at the fine scale
    trend = np.linspace(0, 3, 90, dtype="float32")[:, None] * np.ones((1, 90), "float32")  # not in the predictor
    y = 2.0 * x[0] + trend
    r = scale_step(x, y, np.ones(y.shape, bool), 3, lambda: LinearRegression(), [0])
    assert r["cells"] == 90 * 90 and r["training_cells"] == 30 * 30
    assert r["detail_variance_recovered"] > 0.95 and r["detail_correlation"] > 0.98
    assert r["rmse_sharpened_c"] < 0.2 * r["rmse_bilinear_c"]
    # a predictor that has nothing to do with the target adds no detail and does no harm
    noise = rng.normal(size=(1, 90, 90)).astype("float32")
    r0 = scale_step(noise, y, np.ones(y.shape, bool), 3, lambda: LinearRegression(), [0])
    assert abs(r0["detail_variance_recovered"]) < 0.05


def test_linear_detail_model_finds_the_slope_in_districts_it_has_not_seen():
    from sklearn.linear_model import LinearRegression

    from uhi.s12_streets import detail_scores, deviation, leave_one_group_out, step_deviations
    rng = np.random.default_rng(6)
    x = rng.normal(size=(2, 90, 90)).astype("float32")
    trend = np.linspace(0, 3, 90, dtype="float32")[:, None] * np.ones((1, 90), "float32")
    y = 2.0 * x[0] - 0.5 * x[1] + trend  # the trend is smooth: interpolation already has it
    groups = (np.arange(90)[None, :] // 30 + 1) * np.ones((90, 1), int)  # three "districts"
    d = deviation(x[0], 3)
    assert d.shape == (90, 90) and abs(d.mean()) < 0.02 and 0.8 < d.std() < 1.0  # block means are interpolated away
    A, t, g = step_deviations(x, y, np.ones(y.shape, bool), groups, 3, [0, 1])
    assert A.shape == (8100, 2) and set(g) == {1, 2, 3}
    pred, coefs = leave_one_group_out(lambda: LinearRegression(fit_intercept=False), A, t, g)
    assert coefs.shape == (3, 2) and np.allclose(coefs, [2.0, -0.5], atol=0.02)
    sc = detail_scores(pred, t)
    assert sc["detail_variance_recovered"] > 0.99 and sc["rmse_sharpened_c"] < 0.1 * sc["rmse_bilinear_c"]
    assert detail_scores(np.zeros_like(t), t)["detail_variance_recovered"] == 0  # interpolation is the zero line


# ---- vector tiles -------------------------------------------------------------------------------------------
def test_vector_tiles_round_trip(tmp_path):
    import geopandas as gpd
    from shapely.geometry import LineString, box

    from uhi.tiles import BUFFER, EXTENT, LINE, POLYGON, decode_tile, signed_area, tile_of, write_tiles
    z = 14
    lon, lat = 69.2650, 41.3200  # well inside one zoom-14 tile
    tx, ty = tile_of(lon, lat, z)
    west = tx / 2 ** z * 360 - 180  # western edge of that tile
    bldg = gpd.GeoDataFrame(dict(height_m=[12, 30], height_source=["osm levels", "default by type"], anomaly_c=[2.5, -1.0]),
                            geometry=[box(lon, lat, lon + 0.0005, lat + 0.0004), box(lon + 0.002, lat, lon + 0.0022, lat + 0.0002)],
                            crs="EPSG:4326")
    streets = gpd.GeoDataFrame(dict(street=["Test ko'chasi"], shade_pct=[5], priority=[77.0], cold=[-3]),
                               geometry=[LineString([(west - 0.001, lat), (west + 0.001, lat + 0.0002)])], crs="EPSG:4326")
    stats = write_tiles(tmp_path, {"buildings": dict(gdf=bldg, kind=POLYGON, keep={13: np.array([True, False])}),
                                   "streets": dict(gdf=streets, kind=LINE)}, zooms=(13, z))
    assert stats["features"]["buildings"] == {13: 1, 14: 2} and stats["tiles"] == len(list(tmp_path.rglob("*.pbf")))

    tile = decode_tile((tmp_path / str(z) / str(tx) / f"{ty}.pbf").read_bytes())
    b = tile["buildings"]
    assert [f["properties"]["height_m"] for f in b] == [12, 30] and b[0]["properties"]["height_source"] == "osm levels"
    assert b[0]["properties"]["anomaly_c"] == pytest.approx(2.5) and b[1]["properties"]["anomaly_c"] == pytest.approx(-1.0)
    ring = np.array(b[0]["rings"][0])
    assert b[0]["type"] == POLYGON and len(ring) == 4 and signed_area(ring) > 0  # exterior ring, clockwise on screen
    assert ring.min() >= -BUFFER and ring.max() <= EXTENT + BUFFER
    back = (tx + ring[:, 0] / EXTENT) / 2 ** z * 360 - 180  # tile units -> longitude
    assert back.min() == pytest.approx(lon, abs=1e-5) and back.max() == pytest.approx(lon + 0.0005, abs=1e-5)

    # the street crosses the tile edge: it is in both tiles, clipped to the tile plus its buffer
    for x in (tx - 1, tx):
        s = decode_tile((tmp_path / str(z) / str(x) / f"{ty}.pbf").read_bytes())["streets"][0]
        assert s["type"] == LINE and s["properties"] == {"street": "Test ko'chasi", "shade_pct": 5, "priority": 77.0, "cold": -3}
        xs = np.array(s["rings"][0])[:, 0]
        assert xs.min() >= -BUFFER and xs.max() <= EXTENT + BUFFER


# ---- walking graph and cool routes ---------------------------------------------------------------
def test_walking_graph_splits_streets_only_where_they_share_a_vertex():
    import geopandas as gpd
    from shapely.geometry import LineString

    from uhi.s12b_actions import build_graph
    seg = gpd.GeoDataFrame(geometry=[
        LineString([(0, 0), (100, 0), (200, 0)]),  # main street with a vertex at the crossing
        LineString([(100, -50), (100, 0), (100, 50)]),  # crosses it at the shared vertex (100, 0)
        LineString([(150, -50), (150, 50)]),  # bridge: crosses the main street without a shared vertex
    ], crs=C.CRS)
    edges, xy, geom = build_graph(seg)
    assert len(edges) == 5 and len(xy) == 7  # 2 + 2 + 1 edges; the crossing is one node, the bridge adds two
    assert edges["length_m"].sum() == pytest.approx(200 + 100 + 100)
    crossing = np.flatnonzero((xy == (100, 0)).all(axis=1))
    assert len(crossing) == 1 and ((edges["u"] == crossing[0]) | (edges["v"] == crossing[0])).sum() == 4
    assert [g.length for g in geom] == pytest.approx(edges["length_m"].tolist())
    assert (edges.loc[edges["piece"] == 2, "length_m"] == 100).all()  # the bridge stays in one piece


def test_cool_route_trades_a_detour_for_shade_and_sums_follow_the_path():
    import pandas as pd
    from scipy.sparse import csgraph

    from uhi.s12b_actions import matrices, tree_sums
    # 0 --100 m, full sun-- 1 ; 0 --80 m shade-- 2 --80 m shade-- 1
    edges = pd.DataFrame(dict(u=[0, 0, 2], v=[1, 2, 1], length_m=[100.0, 80.0, 80.0], sun=[100.0, 0.0, 0.0]))
    for penalty, length, sun in ((0.0, 100.0, 100.0), (1.0, 160.0, 0.0)):  # at penalty 1 the sunny 100 m cost 200 > 160
        m, e = matrices(edges, (edges["length_m"] + penalty * edges["sun"]).to_numpy(), 3)
        dist, pred = csgraph.dijkstra(m, directed=False, indices=[1], min_only=True, return_predecessors=True)[:2]
        acc = tree_sums(dist, pred, e, 3, ["length_m", "sun"])
        assert acc["length_m"][0] == pytest.approx(length) and acc["sun"][0] == pytest.approx(sun)
        assert acc["length_m"][1] == 0 and dist[0] == pytest.approx(length + penalty * sun)


def test_weighted_median():
    from uhi.s12b_actions import wmedian
    assert wmedian(np.array([1.0, 2.0, 10.0]), np.array([1.0, 1.0, 5.0])) == 10.0
    assert wmedian(np.array([1.0, np.nan, 3.0]), np.array([2.0, 9.0, 1.0])) == 1.0
    assert np.isnan(wmedian(np.array([np.nan]), np.array([1.0])))


# ---- three levers ---------------------------------------------------------------------------------
def test_within_block_regression_removes_what_blocks_have_in_common():
    import pandas as pd

    from uhi.s08b_levers import coef, contrast, within
    rng = np.random.default_rng(0)
    block = np.repeat(np.arange(40), 50)
    level = rng.normal(0, 3, 40)[block]  # a block effect that is correlated with the canopy of the block
    canopy = np.clip(0.3 - 0.05 * level + rng.normal(0, 0.1, block.size), 0, 1)
    sealed, bare = rng.uniform(0, 0.5, block.size), rng.uniform(0, 0.3, block.size)
    y = level - 10 * canopy + 2 * sealed + 3 * bare + rng.normal(0, 0.3, block.size)
    df = pd.DataFrame(dict(y=y, block_id=block, canopy=canopy, sealed=sealed, bare=bare, absent=0.0))
    naive = np.polyfit(canopy, y, 1)[0]
    m = within(df, "y", ["canopy", "sealed", "bare", "absent"])  # a class that is absent is dropped, not fitted
    c = coef(m, "canopy")
    assert abs(naive + 10) > 5 and c["value"] == pytest.approx(-10, abs=0.3) and c["lo"] < -10 < c["hi"]
    assert "absent" not in m.params.index
    d = contrast(m, "bare", "sealed")
    assert d["value"] == pytest.approx(1.0, abs=0.3) and d["lo"] < d["value"] < d["hi"]
    assert coef(m, "canopy", 0.1)["value"] == pytest.approx(c["value"] / 10)


# ---- ECOSTRESS helpers ----------------------------------------------------------------------------
def test_ecostress_clock_time_masks_and_units():
    from datetime import datetime

    from uhi.ecostress import block_mean, clear_mask as eco_clear, kelvin_to_celsius, local_time, part_of_day
    assert local_time(datetime(2026, 7, 14, 21, 30)).hour == 2  # 21:30 UTC is 02:30 in Tashkent
    assert [part_of_day(h) for h in (22, 2, 4.99, 5, 9.5, 12, 15, 21.9)] == \
        ["night", "night", "night", "morning", "morning", "midday", "evening", "evening"]
    k = kelvin_to_celsius(np.array([0.0, 300.0, np.nan, 500.0], "float32"))
    assert np.isnan(k[[0, 2, 3]]).all() and k[1] == pytest.approx(26.85, abs=1e-3)
    qc, cloud, err = np.array([0, 1, 2, 0, 0, np.nan]), np.array([0, 0, 0, 1, 0, 0]), np.array([1.0, 1.0, 1.0, 1.0, 9.0, 1.0])
    assert eco_clear(qc, cloud, err).tolist() == [True, True, False, False, False, False]
    a = np.arange(16, dtype="float32").reshape(4, 4)
    a[0, 0] = np.nan
    assert block_mean(a, 2).tolist() == [[pytest.approx((1 + 4 + 5) / 3), 4.5], [10.5, 12.5]]


# ---- published reference tables and the field line ----------------------------------------------
def test_reference_tables_are_internally_consistent():
    import pandas as pd

    from uhi.s10b_published import FIELD_MONTHS, PUBLISHED_D, REFERENCE
    f = pd.read_csv(REFERENCE / "mukhamedjanov_2024_green_spaces.csv")
    assert len(f) == 30 and f["site"].tolist() == list(range(1, 31))
    assert np.allclose(f["canopy_ha"] / f["area_ha"] * 100, f["canopy_pct"], atol=0.06)  # the paper's own two columns agree
    assert np.allclose(f["green_ha"] + f["paved_ha"], f["area_ha"], atol=0.011)
    assert f[list(FIELD_MONTHS.values())].abs().max().max() < 6  # contrasts against the forecast are a few degrees
    d = pd.read_csv(REFERENCE / "fayzullaev_2024_districts.csv")
    assert len(d) == 12 and d["green_m2_2022"].sum() / 1e6 == pytest.approx(PUBLISHED_D["green_km2"][2022], abs=0.1)
    per_resident = d["green_m2_2022"].sum() / d["population_2022"].sum()
    assert per_resident == pytest.approx(PUBLISHED_D["green_m2_per_resident"][2022], abs=0.05)  # 14.5 m2 in the thesis


def test_slope_with_bootstrap_interval_recovers_a_known_line():
    from uhi.s10b_published import slope_ci
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 90, 200)
    y = 2.8 - 0.065 * x + rng.normal(0, 0.4, 200)
    f = slope_ci(np.r_[x, np.nan], np.r_[y, 1.0])  # a missing value is dropped, not propagated
    assert f["n"] == 200 and f["lo"] < -0.065 < f["hi"] and f["hi"] - f["lo"] < 0.01
    assert f["zero_at"] == pytest.approx(2.8 / 0.065, abs=2) and f["r2"] > 0.9
    assert slope_ci(x, y, seed=5)["slope"] == f["slope"]  # the seed moves the interval only


def test_canopy_classes_and_trees_to_a_target():
    from uhi.s12c_green_spaces import BREAK_EVEN, COOL, canopy_class, trees_to
    share = np.array([0.0, 0.199, 0.20, 0.449, BREAK_EVEN, 0.749, COOL, 1.0])
    assert canopy_class(share).tolist() == ["under 20 %"] * 2 + ["20 to 45 %"] * 2 + ["45 to 75 %"] * 2 + ["75 % or more"] * 2
    # one hectare at 25 % canopy: 2,000 m2 short of 45 %, forty crowns of 50 m2; nothing to plant above the target
    assert trees_to(0.45, np.array([0.25, 0.60]), np.array([10_000.0, 10_000.0]), crown_m2=50.0).tolist() == [40, 0]
