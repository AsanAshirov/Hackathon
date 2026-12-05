"""Unit tests for steps 15-19 (no data needed) and checks on their outputs (skipped if not run)."""
import json

import numpy as np
import pandas as pd
import pytest

from uhi import config as C
from uhi.s15_emissivity import lst_from_radiance
from uhi.s18_drivers import sky_view_factor

K1, K2 = 774.8853, 1321.0789  # Landsat 8 TIRS band 10


def forward(t_c, eps, urad=1.5, drad=2.5, atran=0.85):
    """At-sensor radiance of a surface at t_c with emissivity eps (the model the product inverts)."""
    bb = K1 / (np.exp(K2 / (t_c + 273.15)) - 1)
    ground = eps * bb + (1 - eps) * drad
    return dict(trad=ground * atran + urad, urad=urad, drad=drad, atran=atran, K1=K1, K2=K2)


def test_radiance_inversion_round_trip():
    for t in (20.0, 45.0, 60.0):
        for eps in (0.97, 0.83):
            assert float(lst_from_radiance(forward(t, eps), np.array(eps))) == pytest.approx(t, abs=1e-3)


def test_lower_emissivity_means_hotter_surface():
    r = forward(45.0, 0.97)  # the radiance the satellite sees
    as_product = float(lst_from_radiance(r, np.array(0.97)))
    as_metal = float(lst_from_radiance(r, np.array(0.74)))
    assert as_metal > as_product + 5  # same radiance, less emissive surface -> it must be hotter
    # physics: at 10.9 um and ~320 K, a 0.1 lower emissivity of a whole pixel is worth roughly 6-10 K
    d = float(lst_from_radiance(r, np.array(0.87))) - as_product
    assert 6 < d < 10


def test_sky_view_factor_flat_and_canyon():
    flat = np.zeros((40, 40), "float32")
    assert np.allclose(sky_view_factor(flat, 10.0), 1.0)
    canyon = np.zeros((60, 60), "float32")
    canyon[:, :28] = 30.0  # two 30 m walls, a 40 m wide street between them (columns 28-31 at 10 m)
    canyon[:, 32:] = 30.0
    svf = sky_view_factor(canyon, 10.0)
    assert 0.2 < svf[30, 29] < 0.8  # street floor sees much less sky
    assert svf[30, 29] < svf[30, 45]  # roof top sees more than the street floor


def test_ndmi_is_minus_ndbi_for_landsat():
    from uhi.scene import normalized_difference
    nir, swir1 = np.array([0.3, 0.2]), np.array([0.25, 0.35])
    assert np.allclose(normalized_difference(nir, swir1), -normalized_difference(swir1, nir))


# ---- outputs ---------------------------------------------------------------------------------------
T = C.OUT / "tables"


@pytest.mark.skipif(not (T / "emissivity_summary.json").exists(), reason="step 15 not run")
def test_emissivity_outputs():
    s = json.loads((T / "emissivity_summary.json").read_text())
    assert max(r["p99_abs_diff_c"] for r in s["reproduction_check"]) < 0.3
    for sc in s["scenarios"]:
        assert sc["mean_lst_shift_city_c"] >= 0  # lower emissivity can only raise LST
        assert 0 <= sc["share_of_published_kept"] <= 1


@pytest.mark.skipif(not (T / "cool_surfaces.csv").exists(), reason="step 16 not run")
def test_cool_surfaces_outputs():
    t = pd.read_csv(T / "cool_surfaces.csv")
    eb = t["delta_lst_energy_balance_c"].dropna()
    assert (eb <= 0).all() and (eb > -10).all()
    calm, windy = t["delta_lst_calm_c"].dropna(), t["delta_lst_windy_c"].dropna()
    assert (calm <= windy + 1e-9).all()  # weaker heat loss -> stronger effect of the same albedo gain


@pytest.mark.skipif(not (T / "rule_3_30_300_by_district.csv").exists(), reason="step 17 not run")
def test_rule_3_30_300_shares():
    t = pd.read_csv(T / "rule_3_30_300_by_district.csv")
    for c in ("share_3_trees", "share_30_canopy", "share_300_park", "share_all_three", "share_none"):
        assert t[c].between(0, 1).all()
    assert (t["share_all_three"] <= t[["share_3_trees", "share_30_canopy", "share_300_park"]].min(1) + 1e-9).all()
