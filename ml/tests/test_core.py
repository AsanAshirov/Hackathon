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
