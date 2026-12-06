"""Step 10b - our numbers next to published studies of Tashkent.

Step 9 already compares the district ranking with Shipilova et al. (2026). This step repeats, on the scenes of
our own archive (step 10), the headline figure of more papers, so that a reader can see whether an
independent processing chain lands in the same place and why it differs where it does.

  A. Muslimbekov et al. 2026 (BIO Web of Conferences 257, 01020): summer 2025 composite, urban against vegetated
     pixels defined by NDVI and NDBI thresholds.
  B. Hydrometeorology and Environmental Monitoring 2026 (2): mean LST of single clear July scenes, by period.
  C. Nurjanah et al. 2026 (Korean Journal of Remote Sensing 42(5-2)): built-up area 1991-2026 and its
     acceleration after 2017. Their study area is the Tashkent Region, so only the timing can be compared.
  D. Fayzullaev 2024 (MSc thesis, Akdeniz University): green area of the city on three Landsat scenes
     (2013, 2019, 2022) with an NDVI threshold, and green area by district. All three scenes are in our archive.
  E. Mukhamedjanov, Isamukhamedova and Tang 2024 (International Review for Spatial Planning and Sustainable Development C 12(2)): air temperature measured in the
     shade of 30 green spaces in summer 2022 against their tree canopy. The only ground measurements of the set:
     the slope per 10 points of canopy is set next to the slope of the Landsat surface temperature in our parks.
  F. Three single figures: built share and the canopy effect of Sharipov and Khayitmurodov 2024 (BIO Web of
     Conferences 105, 06013) and the air-temperature trend of the Tashkent station of Ruziev et al. 2026
     (Journal of Hydraulic and Environmental Engineering 4(1)).

The tables copied from papers D and E are in `ml/reference/` (see its README).

    python -m uhi.s10b_published

Nothing here feeds the map or the model.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS
from .scene import _read, clear_mask, dn_to_celsius, dn_to_reflectance, normalized_difference

REPORTS = C.OUT / "reports"
INDEX = C.INTERIM / "archive_index.csv"
# A: thresholds of the paper
URBAN = dict(ndbi_above=0.10, ndvi_below=0.30)
RURAL = dict(ndvi_above=0.50, ndbi_below=0.00)
PUBLISHED_A = dict(urban_mean_c=47.71, rural_mean_c=40.23, urban_minus_rural_c=7.48, area_mean_minus_rural_c=5.84)
# B: scenes listed in table 1 of the paper (Landsat 8/9 part) and the period means of its table 3
SCENES_B = {"2003-2016": ["2015-07-14"], "2017-2025": ["2021-07-30", "2022-07-17", "2023-07-12", "2024-07-22", "2025-07-17"]}
PUBLISHED_B = {"1990-2002": dict(lst_c=36.7, ndvi=0.16), "2003-2016": dict(lst_c=41.4, ndvi=0.15), "2017-2025": dict(lst_c=45.8, ndvi=0.13)}
# C: figures of the abstract
PUBLISHED_C = dict(built_up_km2={1991: 229.78, 2026: 271.80}, rate_pct_per_year={"2017-2022": 2.27, "2022-2026": 1.28},
                   before_2017="limited and fluctuating, with two periods of decline")
SPARSE_NDVI = 0.20  # summer NDVI below this: built or bare surface, our stand-in for built-up land
PERIODS_C = [(2013, 2017), (2017, 2022), (2022, 2026)]

REFERENCE = C.ML_DIR / "reference"  # small tables transcribed from the papers
GREEN_NDVI = 0.33  # the thesis calls a Landsat pixel green above this NDVI
SCENES_D = {2013: "2013-06-22", 2019: "2019-06-23", 2022: "2022-06-07"}  # the three scenes of the thesis
PUBLISHED_D = dict(green_km2={2013: 77.38, 2019: 57.21, 2022: 41.57}, green_m2_per_resident={2013: 33.05, 2019: 22.79, 2022: 14.5},
                   norm_m2_per_resident=17.0)
FIELD_MONTHS = {"June": "contrast_june_c", "July": "contrast_july_c", "August": "contrast_august_c"}
FIELD_COOL_CANOPY_PCT = 75.0  # the paper's own rule: a green space stays cool when crowns cover more than 75 % of it
PUBLISHED_F = dict(impervious_share=0.78, green_share=0.0556, two_square_km=dict(green_gain_pp=47.0, lst_drop_c=5.0),
                   station_air_trend_c_per_decade=dict(lo=0.7, hi=1.0, years="2008-2024"))


def md_table(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:,.2f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def light(item_id: str) -> dict[str, np.ndarray]:
    """LST and three indices of one scene, clear pixels only (a light version of scene.load_scene)."""
    qa, st = _read(item_id, "qa_pixel"), _read(item_id, "lwir11")
    clear = clear_mask(qa) & (st != 0)
    green, red, nir, sw1 = (np.where(clear, dn_to_reflectance(_read(item_id, a)), np.nan) for a in ("green", "red", "nir08", "swir16"))
    f32 = lambda a: a.astype("float32")
    return dict(lst=f32(np.where(clear, dn_to_celsius(st), np.nan)), ndvi=f32(normalized_difference(nir, red)),
                ndbi=f32(normalized_difference(sw1, nir)), mndwi=f32(normalized_difference(green, sw1)))


def slope_ci(x, y, n_boot: int = 2000, seed: int = 0) -> dict:
    """Least-squares slope of y on x with a bootstrap 95 % interval (points resampled with replacement)."""
    x, y = np.asarray(x, "float64"), np.asarray(y, "float64")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    b, a = np.polyfit(x, y, 1)
    draw = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    xs, ys = x[draw], y[draw]
    dx = xs - xs.mean(axis=1, keepdims=True)
    den = (dx ** 2).sum(axis=1)
    boot = (dx * (ys - ys.mean(axis=1, keepdims=True))).sum(axis=1)[den > 0] / den[den > 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=int(len(x)), slope=float(b), lo=float(lo), hi=float(hi), intercept=float(a), r2=float(np.corrcoef(x, y)[0, 1] ** 2),
                zero_at=float(-a / b) if b else float("nan"))


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(INDEX)
    idx = idx[idx["status"] == "ok"].assign(year=lambda d: d["date"].str[:4].astype(int))
    city = load_layer("district_id") > 0
    city_km2 = float(city.sum() * 900 / 1e6)
    arch = pd.read_csv(TABLES / "archive_scenes.csv")

    # ---- A. summer 2025 composite, urban against vegetated pixels ----------------------------------------
    ids = idx.loc[idx["year"] == 2025, "id"].tolist()
    stack = [light(i) for i in ids]
    rows_a = []
    for how, func in (("median", np.nanmedian), ("mean", np.nanmean)):
        comp = {k: func(np.stack([s[k] for s in stack]), axis=0) for k in ("lst", "ndvi", "ndbi")}
        ok = city & np.isfinite(comp["lst"]) & np.isfinite(comp["ndvi"]) & np.isfinite(comp["ndbi"])
        urban = ok & (comp["ndbi"] > URBAN["ndbi_above"]) & (comp["ndvi"] < URBAN["ndvi_below"])
        rural = ok & (comp["ndvi"] > RURAL["ndvi_above"]) & (comp["ndbi"] < RURAL["ndbi_below"])
        # the same idea with thresholds that split our composite into comparable halves
        built = ok & (comp["ndvi"] < 0.20)
        green = ok & (comp["ndvi"] > 0.50)
        rows_a.append(dict(
            composite=how, scenes=len(ids), city_mean_c=float(comp["lst"][ok].mean()),
            urban_share=float(urban.sum() / ok.sum()), rural_share=float(rural.sum() / ok.sum()),
            urban_mean_c=float(comp["lst"][urban].mean()) if urban.any() else np.nan,
            rural_mean_c=float(comp["lst"][rural].mean()) if rural.any() else np.nan,
            urban_minus_rural_c=float(comp["lst"][urban].mean() - comp["lst"][rural].mean()) if urban.any() and rural.any() else np.nan,
            area_mean_minus_rural_c=float(comp["lst"][ok].mean() - comp["lst"][rural].mean()) if rural.any() else np.nan,
            ndvi_below_0_20_share=float(built.sum() / ok.sum()), ndvi_below_0_20_mean_c=float(comp["lst"][built].mean()),
            ndvi_above_0_50_mean_c=float(comp["lst"][green].mean()) if green.any() else np.nan,
            ndvi_split_contrast_c=float(comp["lst"][built].mean() - comp["lst"][green].mean()) if green.any() else np.nan,
            ndbi_city_p50=float(np.median(comp["ndbi"][ok])), ndbi_city_p95=float(np.percentile(comp["ndbi"][ok], 95))))
    tbl_a = pd.DataFrame(rows_a)
    scene_medians = arch[arch["year"] == 2025]["lst_median_c"]
    del stack

    # ---- B. single July scenes ---------------------------------------------------------------------------
    rows_b = []
    for period, dates in SCENES_B.items():
        for d in dates:
            hit = idx[idx["date"] == d]
            if hit.empty:
                rows_b.append(dict(period=period, date=d, in_our_archive=False))
                continue
            s = light(hit["id"].iloc[0])
            a = arch[arch["date"] == d].iloc[0]
            rows_b.append(dict(period=period, date=d, in_our_archive=True, lst_city_mean_c=float(np.nanmean(s["lst"][city])),
                               lst_city_median_c=float(np.nanmedian(s["lst"][city])), ndvi_city_mean=float(np.nanmean(s["ndvi"][city])),
                               air_temp_overpass_c=float(a["air_temp_overpass_c"])))
    tbl_b = pd.DataFrame(rows_b)
    ours_b = tbl_b[tbl_b["in_our_archive"]].groupby("period").agg(scenes=("date", "size"), lst_c=("lst_city_mean_c", "mean"),
                                                                 ndvi=("ndvi_city_mean", "mean")).to_dict("index")
    ok_air = arch["air_temp_overpass_c"].notna()
    fit = stats.linregress(arch.loc[ok_air, "air_temp_overpass_c"], arch.loc[ok_air, "lst_median_c"])
    yearly = arch.groupby("year")["lst_median_c"].median()
    resid = arch.loc[ok_air, "lst_median_c"] - (fit.intercept + fit.slope * arch.loc[ok_air, "air_temp_overpass_c"])
    ts_raw = stats.theilslopes(yearly.to_numpy(), yearly.index.to_numpy())
    resid_year = resid.groupby(arch.loc[ok_air, "year"]).median()
    ts_adj = stats.theilslopes(resid_year.to_numpy(), resid_year.index.to_numpy())
    weather = dict(scenes=int(ok_air.sum()), r_lst_vs_air_temperature=float(fit.rvalue), slope_c_per_c=float(fit.slope),
                   scene_median_min_c=float(arch["lst_median_c"].min()), scene_median_max_c=float(arch["lst_median_c"].max()),
                   yearly_median_trend_c_per_decade=dict(value=float(ts_raw[0] * 10), lo=float(ts_raw[2] * 10), hi=float(ts_raw[3] * 10)),
                   trend_after_removing_air_temperature_c_per_decade=dict(value=float(ts_adj[0] * 10), lo=float(ts_adj[2] * 10), hi=float(ts_adj[3] * 10)))

    # ---- C. when did the built surface grow? -------------------------------------------------------------
    rows_c = []
    for year, g in idx.groupby("year"):
        s = [light(i) for i in g["id"]]
        ndvi = np.nanmedian(np.stack([x["ndvi"] for x in s]), axis=0)
        mndwi = np.nanmedian(np.stack([x["mndwi"] for x in s]), axis=0)
        ok = city & np.isfinite(ndvi)
        sparse = ok & (ndvi < SPARSE_NDVI) & ~(mndwi > 0)
        rows_c.append(dict(year=int(year), scenes=len(g), sparse_km2=float(sparse.sum() * 900 / 1e6), sparse_share=float(sparse.sum() / ok.sum()),
                           ndvi_city_mean=float(ndvi[ok].mean())))
        del s
    tbl_c = pd.DataFrame(rows_c)
    by_year = tbl_c.set_index("year")["sparse_km2"]
    around = lambda y: float(by_year[[k for k in (y - 1, y, y + 1) if k in by_year.index]].median())  # robust to one dry summer
    rates, rates_smooth = {}, {}
    for a, b in PERIODS_C:
        rates[f"{a}-{b}"] = float((by_year[b] / by_year[a] - 1) * 100 / (b - a))
        rates_smooth[f"{a}-{b}"] = float((around(b) / around(a) - 1) * 100 / (b - a))
    ts = stats.theilslopes(by_year.to_numpy(), by_year.index.to_numpy())
    mk = stats.kendalltau(by_year.index.to_numpy(), by_year.to_numpy())
    wc_built_km2 = float(np.nansum(load_layer("wc_built")[city]) * 900 / 1e6)

    # ---- D. green area on the three scenes of the thesis, and by district -------------------------------
    crop = np.nan_to_num(load_layer("wc_crop")) > 0.5
    district = load_layer("district_id")
    names = {f["properties"]["district_id"]: f["properties"]["name"]
             for f in json.loads((VECTORS / "districts.geojson").read_text(encoding="utf-8"))["features"]}
    rows_d, green_2022 = [], None
    for year, date in SCENES_D.items():
        item = idx.loc[idx["date"] == date, "id"]
        if item.empty:
            continue
        ndvi = light(item.iloc[0])["ndvi"]
        ok = city & np.isfinite(ndvi)
        green = ok & (ndvi > GREEN_NDVI)
        rows_d.append(dict(year=year, date=date, published_km2=PUBLISHED_D["green_km2"][year], ours_km2=float(green.sum() * 900 / 1e6),
                           ours_without_cropland_km2=float((green & ~crop).sum() * 900 / 1e6),
                           ours_ndvi_above_0_40_km2=float((ok & (ndvi > 0.40)).sum() * 900 / 1e6),
                           clear_share=float(ok.sum() / city.sum()), ndvi_city_mean=float(ndvi[ok].mean())))
        if year == 2022:
            green_2022, clear_2022 = green & ~crop, ok
    tbl_d = pd.DataFrame(rows_d)
    change_d = {c: float(tbl_d[c].iloc[-1] / tbl_d[c].iloc[0] - 1) for c in ("published_km2", "ours_km2", "ours_without_cropland_km2", "ours_ndvi_above_0_40_km2")}
    ref_d = pd.read_csv(REFERENCE / "fayzullaev_2024_districts.csv").set_index("district")
    dstat = pd.read_csv(TABLES / "district_stats.csv")
    dstat = dstat[dstat["scope"] == "composite"].set_index("district")
    rows_dd = []
    for did, name in names.items():
        m = (district == did) & clear_2022
        rows_dd.append(dict(district=name, published_green_share=float(ref_d.loc[name, "green_m2_2022"] / 1e6 / ref_d.loc[name, "area_km2"]),
                            ours_green_share_same_scene=float(green_2022[m].sum() / m.sum()), ours_canopy_share=float(dstat.loc[name, "canopy_share"]),
                            published_green_m2_per_resident=float(ref_d.loc[name, "green_m2_2022"] / ref_d.loc[name, "population_2022"]),
                            population_2022=int(ref_d.loc[name, "population_2022"]), population_2025=float(dstat.loc[name, "population"])))
    tbl_dd = pd.DataFrame(rows_dd).sort_values("published_green_share", ascending=False).reset_index(drop=True)
    rank_d = {k: dict(zip(("rho", "p"), map(float, stats.spearmanr(tbl_dd["published_green_share"], tbl_dd[k]))))
              for k in ("ours_green_share_same_scene", "ours_canopy_share")}

    # ---- E. air temperature measured in 30 green spaces against their canopy ----------------------------
    field = pd.read_csv(REFERENCE / "mukhamedjanov_2024_green_spaces.csv")
    field["contrast_mean_c"] = field[list(FIELD_MONTHS.values())].mean(axis=1)
    per10 = lambda f: dict(n=f["n"], c_per_10pp=f["slope"] * 10, lo=f["lo"] * 10, hi=f["hi"] * 10, r2=f["r2"])
    rows_e = [dict(measure="air at 1.5 m in the shade, measured", sample=f"30 green spaces, {k} 2022", **per10(slope_ci(field["canopy_pct"], field[c])),
                   no_effect_at_canopy_pct=slope_ci(field["canopy_pct"], field[c])["zero_at"]) for k, c in FIELD_MONTHS.items()]
    f_mean = slope_ci(field["canopy_pct"], field["contrast_mean_c"])
    rows_e.append(dict(measure="air at 1.5 m in the shade, measured", sample="30 green spaces, mean of the three visits", **per10(f_mean),
                       no_effect_at_canopy_pct=f_mean["zero_at"]))
    parks = pd.read_csv(TABLES / "park_cooling.csv")
    like = parks[parks["area_ha"] <= 8]  # the field sites are 0.1 to 7.7 ha; our table starts at 5 ha
    s_all, s_like = (slope_ci(q["canopy_share"] * 100, q["inside_c"]) for q in (parks, like))
    rows_e.append(dict(measure="surface at 11:04, Landsat", sample="our green spaces of 5 to 8 ha", **per10(s_like), no_effect_at_canopy_pct=float("nan")))
    rows_e.append(dict(measure="surface at 11:04, Landsat", sample="all our green spaces of 5 ha or more", **per10(s_all), no_effect_at_canopy_pct=float("nan")))
    tbl_e = pd.DataFrame(rows_e)
    cool = field["canopy_pct"] >= FIELD_COOL_CANOPY_PCT
    bare = field["canopy_pct"] < 20
    field_summary = dict(
        sites=int(len(field)), area_ha=dict(min=float(field["area_ha"].min()), max=float(field["area_ha"].max())),
        air_c_per_10pp_canopy=per10(f_mean), no_effect_at_canopy_pct=f_mean["zero_at"],
        sites_with_canopy_75_or_more=int(cool.sum()), their_mean_contrast_c=float(field.loc[cool, "contrast_mean_c"].mean()),
        sites_with_canopy_under_20=int(bare.sum()), their_mean_contrast_c_under_20=float(field.loc[bare, "contrast_mean_c"].mean()),
        landsat_surface_c_per_10pp_canopy=dict(green_spaces_5_to_8_ha=per10(s_like), green_spaces_5_ha_or_more=per10(s_all)))

    # ---- F. three single figures --------------------------------------------------------------------------
    hot = dstat["hot_share"].sort_values(ascending=False)
    context = dict(
        built_share=dict(published_impervious=PUBLISHED_F["impervious_share"], ours_worldcover_built=wc_built_km2 / city_km2),
        canopy_effect_c_per_10pp=dict(published_two_squares=-PUBLISHED_F["two_square_km"]["lst_drop_c"] / PUBLISHED_F["two_square_km"]["green_gain_pp"] * 10,
                                      ours_parks=s_all["slope"] * 10),
        hottest_districts_by_hot_share={k: float(v) for k, v in hot.head(3).items()},
        coolest_districts_by_hot_share={k: float(v) for k, v in hot.tail(3).items()},
        air_trend_c_per_decade=dict(published_station=PUBLISHED_F["station_air_trend_c_per_decade"],
                                    ours_surface_after_removing_air=weather["trend_after_removing_air_temperature_c_per_decade"]))

    a_med = tbl_a.iloc[0]
    summary = dict(
        city_area_km2=city_km2,
        muslimbekov_2026=dict(
            source="Muslimbekov et al. 2026, BIO Web of Conferences 257, 01020: Landsat 8/9 composite, June-August 2025",
            published=PUBLISHED_A, thresholds=dict(urban=URBAN, rural=RURAL),
            ours=tbl_a.to_dict("records"), ours_scene_medians_c=dict(min=float(scene_medians.min()), max=float(scene_medians.max())),
            reading="With the paper's thresholds applied to our median composite."),
        hydromet_2026=dict(
            source="Hydrometeorology and Environmental Monitoring 2026 (2): mean LST of single clear July-August scenes by period",
            published=PUBLISHED_B, ours_by_period=ours_b, scenes=tbl_b.to_dict("records"), weather=weather,
            reading="A period mean built from one scene a year moves with the weather of the chosen days."),
        nurjanah_2026=dict(
            source="Nurjanah et al. 2026, Korean Journal of Remote Sensing 42(5-2): built-up area of the Tashkent Region, 1991-2026",
            published=PUBLISHED_C, ours_definition=f"city land with a summer NDVI below {SPARSE_NDVI} (yearly median composite), water excluded",
            ours_by_year=tbl_c.to_dict("records"), ours_rate_pct_per_year=rates, ours_rate_three_year_median_pct_per_year=rates_smooth,
            ours_trend_km2_per_year=dict(value=float(ts[0]), lo=float(ts[2]), hi=float(ts[3]), kendall_tau=float(mk.statistic), p=float(mk.pvalue)),
            worldcover_2021_built_up_in_city_km2=wc_built_km2,
            reading="Different study areas and different quantities (classified built-up land against land that lost its "
                    "vegetation), so only the timing is comparable."),
        fayzullaev_2024=dict(
            source="Fayzullaev 2024, MSc thesis, Akdeniz University: green area of Tashkent on Landsat scenes of 2013, 2019 and 2022",
            published=PUBLISHED_D, ndvi_threshold=GREEN_NDVI, scenes=tbl_d.to_dict("records"), change_first_to_last=change_d,
            districts=tbl_dd.to_dict("records"), district_rank_agreement=rank_d,
            reading="Same scenes and same threshold. The thesis applies its own atmospheric correction and removes farmland mapped in "
                    "OpenStreetMap; we use the USGS surface-reflectance product and WorldCover cropland. Its areas are about half of "
                    "ours, and the thesis does not allow us to say which difference accounts for that; the decline is the comparable part."),
        mukhamedjanov_2024=dict(
            source="Mukhamedjanov, Isamukhamedova and Tang 2024, International Review for Spatial Planning and Sustainable Development C 12(2): air temperature in 30 green spaces, summer 2022",
            cool_rule_canopy_pct=FIELD_COOL_CANOPY_PCT, **field_summary, slopes=tbl_e.to_dict("records"),
            reading="Air in the shade against the forecast of the day on the ground, surface from orbit: different quantities, "
                    "so only sign and order of magnitude are compared. The sites are not georeferenced: slopes are compared, not places."),
        context=dict(
            sources=["Sharipov and Khayitmurodov 2024, BIO Web of Conferences 105, 06013",
                     "Ruziev, Babajanonov and Zokirov 2026, Journal of Hydraulic and Environmental Engineering 4(1)"], **context))
    tbl_a.to_csv(TABLES / "published_muslimbekov.csv", index=False)
    tbl_b.to_csv(TABLES / "published_hydromet.csv", index=False)
    tbl_c.to_csv(TABLES / "published_built_up_by_year.csv", index=False)
    tbl_d.to_csv(TABLES / "published_green_area.csv", index=False)
    tbl_dd.to_csv(TABLES / "published_green_by_district.csv", index=False)
    tbl_e.to_csv(TABLES / "published_field_canopy.csv", index=False)
    (TABLES / "published_tashkent.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    pa = pd.DataFrame([dict(measure=k, published=v, ours_median_composite=float(a_med[k]), ours_mean_composite=float(tbl_a.iloc[1][k]))
                       for k, v in PUBLISHED_A.items()])
    pb = pd.DataFrame([dict(period=k, published_lst_c=v["lst_c"], ours_lst_c=ours_b.get(k, {}).get("lst_c", float("nan")),
                            ours_scenes=ours_b.get(k, {}).get("scenes", 0), published_ndvi=v["ndvi"],
                            ours_ndvi=ours_b.get(k, {}).get("ndvi", float("nan"))) for k, v in PUBLISHED_B.items()])
    pc = pd.DataFrame([dict(period=k, published_pct_per_year=PUBLISHED_C["rate_pct_per_year"].get(k, float("nan")), ours_pct_per_year=v,
                            ours_three_year_median_pct_per_year=rates_smooth[k]) for k, v in rates.items()])
    w = weather
    L = ["# Our numbers next to published studies of Tashkent", "", "Generated by `python -m uhi.s10b_published`.", "",
         "## A. Summer 2025, urban against vegetated pixels (Muslimbekov et al. 2026)", "",
         f"Our composite: {len(ids)} clear scenes of June-August 2025, {city_km2:.0f} km2 of the twelve districts. "
         f"Urban: NDBI > {URBAN['ndbi_above']} and NDVI < {URBAN['ndvi_below']}; vegetated: NDVI > {RURAL['ndvi_above']} and NDBI < {RURAL['ndbi_below']}.", "",
         md_table(pa), "",
         f"Share of city pixels in the urban class: {a_med['urban_share']:.1%}; in the vegetated class: {a_med['rural_share']:.1%} "
         f"(median composite). Median NDBI of the city in our composite: {a_med['ndbi_city_p50']:.2f}, 95th percentile {a_med['ndbi_city_p95']:.2f}.", "",
         f"The same idea with NDVI alone (below 0.20 against above 0.50): {a_med['ndvi_below_0_20_mean_c']:.1f} against "
         f"{a_med['ndvi_above_0_50_mean_c']:.1f} deg C, a contrast of {a_med['ndvi_split_contrast_c']:.1f} deg C.", "",
         "## B. Single July scenes by period (Hydrometeorology and Environmental Monitoring 2026)", "", md_table(pb), "",
         md_table(tbl_b.fillna("")), "",
         f"Across the {w['scenes']} scenes of our archive the city median LST runs from {w['scene_median_min_c']:.1f} to {w['scene_median_max_c']:.1f} deg C "
         f"and follows the air temperature at the overpass (r = {w['r_lst_vs_air_temperature']:.2f}, {w['slope_c_per_c']:.2f} deg C per deg C). "
         f"Trend of the yearly median 2013-2026: {w['yearly_median_trend_c_per_decade']['value']:+.2f} deg C per decade "
         f"({w['yearly_median_trend_c_per_decade']['lo']:+.2f} to {w['yearly_median_trend_c_per_decade']['hi']:+.2f}); after removing the air temperature of "
         f"the day: {w['trend_after_removing_air_temperature_c_per_decade']['value']:+.2f} "
         f"({w['trend_after_removing_air_temperature_c_per_decade']['lo']:+.2f} to {w['trend_after_removing_air_temperature_c_per_decade']['hi']:+.2f}).", "",
         "## C. When the built surface grew (Nurjanah et al. 2026)", "",
         f"Ours: {summary['nurjanah_2026']['ours_definition']}. WorldCover 2021 built-up land inside the city: {wc_built_km2:.0f} km2.", "",
         md_table(pc), "", md_table(tbl_c), "",
         "## D. Green area on three Landsat scenes (Fayzullaev 2024)", "",
         f"The thesis counts pixels with NDVI above {GREEN_NDVI} on the scenes of {', '.join(SCENES_D.values())} and removes farmland mapped in "
         "OpenStreetMap. All three scenes are in our archive; we apply the same threshold to surface reflectance inside the twelve districts, "
         "with and without WorldCover cropland.", "",
         md_table(tbl_d[["year", "date", "published_km2", "ours_km2", "ours_without_cropland_km2", "ours_ndvi_above_0_40_km2", "ndvi_city_mean"]]), "",
         f"Change from the first to the last scene: published {change_d['published_km2']:+.0%}, ours {change_d['ours_km2']:+.0%} "
         f"({change_d['ours_without_cropland_km2']:+.0%} without cropland, {change_d['ours_ndvi_above_0_40_km2']:+.0%} with a threshold of 0.40). "
         "The levels differ by a factor of about two. The thesis applies its own atmospheric correction to the images and removes farmland "
         "mapped in OpenStreetMap; we use the USGS surface-reflectance product and WorldCover cropland. Which of these accounts for the gap "
         "cannot be told from the thesis. The decline is of the same order in every variant. The 2022 scene is two weeks earlier in June than the other two, when the city is greener, "
         "so the calendar does not explain the fall.", "",
         f"By district, the share of green land in the thesis and ours on the same scene: Spearman rho = {rank_d['ours_green_share_same_scene']['rho']:.2f}; "
         f"against our 1 m tree-canopy share: rho = {rank_d['ours_canopy_share']['rho']:.2f}.", "",
         md_table(tbl_dd), "",
         "## E. Air temperature measured in 30 green spaces (Mukhamedjanov, Isamukhamedova and Tang 2024)", "",
         f"The authors measured the air at 1.5 m on shaded paths of {field_summary['sites']} small parks and squares "
         f"({field_summary['area_ha']['min']:.1f} to {field_summary['area_ha']['max']:.1f} ha) between 12:00 and 15:00 in June, July and August 2022 "
         "and report the difference from the forecast of the day. We fitted that difference against their tree-canopy share, "
         "and the Landsat anomaly of our own green spaces against our canopy share.", "",
         md_table(tbl_e), "",
         f"On the ground the air in the shade is {abs(f_mean['slope'] * 10):.2f} deg C cooler for every 10 points of canopy "
         f"({f_mean['lo'] * 10:.2f} to {f_mean['hi'] * 10:.2f}); from orbit the surface of green spaces of similar size is "
         f"{abs(s_like['slope'] * 10):.2f} deg C cooler ({s_like['lo'] * 10:.2f} to {s_like['hi'] * 10:.2f}). "
         "Same sign and same order of magnitude, from two different quantities; the surface slope also depends on which green spaces are "
         "counted (step 12c repeats it for mapped parks only, where parks with few trees still read cool at the surface). "
         f"The fitted line crosses zero at {f_mean['zero_at']:.0f} % canopy: below that, a green space was warmer than the forecast. "
         f"The {field_summary['sites_with_canopy_75_or_more']} sites with {FIELD_COOL_CANOPY_PCT:.0f} % canopy or more were "
         f"{field_summary['their_mean_contrast_c']:+.1f} deg C against the forecast, the {field_summary['sites_with_canopy_under_20']} sites under 20 % "
         f"{field_summary['their_mean_contrast_c_under_20']:+.1f} deg C.", "",
         "Limits: the reference is a weather forecast, the thermometer is accurate to 1 deg C, each site was visited once a month, "
         "and the sites are not georeferenced, so the comparison is between slopes and not between places.", "",
         "## F. Three single figures from recent papers", "",
         f"- Built share of the city: {PUBLISHED_F['impervious_share']:.0%} impervious in Sharipov and Khayitmurodov 2024; "
         f"{context['built_share']['ours_worldcover_built']:.0%} built-up in WorldCover 2021 inside our boundary.",
         f"- The same paper compares two squares of 1 km2: {PUBLISHED_F['two_square_km']['green_gain_pp']:.0f} points more green and open land, "
         f"{PUBLISHED_F['two_square_km']['lst_drop_c']:.0f} deg C lower surface temperature, that is "
         f"{context['canopy_effect_c_per_10pp']['published_two_squares']:.1f} deg C per 10 points; our green spaces give "
         f"{context['canopy_effect_c_per_10pp']['ours_parks']:.1f} deg C per 10 points of canopy.",
         "- It also finds the summer maximum away from the centre, in the south-east towards the airport. Our districts with the largest share of "
         "persistent hotspots: " + ", ".join(f"{k} {v:.0%}" for k, v in context["hottest_districts_by_hot_share"].items())
         + "; the smallest: " + ", ".join(f"{k} {v:.0%}" for k, v in context["coolest_districts_by_hot_share"].items()) + ".",
         f"- Air temperature at the Tashkent station rose by {PUBLISHED_F['station_air_trend_c_per_decade']['lo']} to "
         f"{PUBLISHED_F['station_air_trend_c_per_decade']['hi']} deg C per decade in 2008-2024 (Ruziev et al. 2026, annual means). "
         f"Our summer surface trend after removing the air temperature of the day: "
         f"{w['trend_after_removing_air_temperature_c_per_decade']['value']:+.2f} deg C per decade (a different quantity, given for scale)."]
    (REPORTS / "published_tashkent_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[4:]))


if __name__ == "__main__":
    main()
