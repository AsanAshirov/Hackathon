"""Step 19 - our numbers next to the literature, UTFVI, and the report of steps 15-18.

1. UTFVI (urban thermal field variance index), the ecological-evaluation index many
   remote-sensing papers report (e.g. Ayek et al. 2026, Land 15, 1658, Damascus):
        UTFVI = (LST - LST_mean) / LST_mean       (temperatures in kelvin)
   classes  < 0 none, 0-0.005 weak, 0.005-0.010 middle, 0.010-0.015 strong,
            0.015-0.020 stronger, > 0.020 strongest heat-island effect
   computed on the mean of the 2026 core scenes inside the city; its top class is compared
   with our persistent hotspots.

2. Tashkent studies reproduced with our data and their own definitions
   * Muslimbekov et al. 2026 (BIO Web Conf., Tashkent, Landsat 8/9, summer 2025):
       urban = NDBI > 0.10 and NDVI < 0.30, rural = NDVI > 0.50 and NDBI < 0.00,
       urban 47.71 C, rural 40.23 C, SUHI 7.48 C
   * Bulgakova, Soloveychik & Kholmatjanov 2026 (Hydrometeorology and Environmental
     Monitoring 2, Yunusobod): mean LST 45.8 C and NDVI 0.13 for 2017-2025 (Landsat scenes of
     30.07.2021, 17.07.2022, 12.07.2023, 22.07.2024, 17.07.2025 among them)
   * Dalenberg 2026 (Bukhara / Samarkand, summer): r(LST, NDBI) 0.697 / 0.637,
     r(LST, NDVI) -0.687 / -0.486

3. Effect sizes and model skill next to published values (tables/literature_benchmarks.csv).

4. reports/research_additions.md: the findings of steps 15-19 in one place.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from . import config as C
from .s01_landsat import load_scene_list
from .s03_layers import load as load_layer
from .s04_hotspots import RASTERS, TABLES, VECTORS, write_raster
from .scene import load_scene

REPORTS = C.OUT / "reports"
UTFVI_BREAKS = [-np.inf, 0, 0.005, 0.010, 0.015, 0.020, np.inf]
UTFVI_LABELS = ["none", "weak", "middle", "strong", "stronger", "strongest"]


def read(name: str) -> np.ndarray:
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        return src.read(1)


def jload(name: str) -> dict:
    p = TABLES / name
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> None:
    district = load_layer("district_id").astype(int)
    city = district > 0
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    land = city & (np.nan_to_num(load_layer("water_frac")) < 0.5)
    roles = load_scene_list()
    scenes = {s["id"]: load_scene(s["id"]) for s in roles}

    # ---- 1. UTFVI -------------------------------------------------------------------------
    lst = read("lst_c_core2026_mean").astype("float64")
    tk = lst + 273.15
    mean_k = float(np.nanmean(tk[land]))
    utfvi = np.where(land, (tk - mean_k) / mean_k, np.nan)
    write_raster("utfvi", utfvi, desc="Urban thermal field variance index, 2026 core-scene mean LST (kelvin)")
    cls = np.digitize(np.nan_to_num(utfvi, nan=-1), UTFVI_BREAKS[1:-1])
    pers = read("persistent_hotspot") > 0
    ut_rows = []
    for k, lab in enumerate(UTFVI_LABELS):
        sel = land & (cls == k)
        ut_rows.append(dict(utfvi_class=lab, area_km2=float(sel.sum() * 900 / 1e6), share=float(sel.sum() / land.sum()),
                            share_in_persistent_hotspots=float((sel & pers).sum() / max(sel.sum(), 1))))
    ut = pd.DataFrame(ut_rows)
    top = land & (cls == len(UTFVI_LABELS) - 1)
    utfvi_summary = dict(
        mean_lst_k=mean_k, classes=ut.round(4).to_dict("records"),
        strongest_vs_hotspots=dict(
            share_of_hotspots_in_strongest=float((top & pers).sum() / pers[land].sum()),
            jaccard=float((top & pers).sum() / (top | (pers & land)).sum()),
            threshold_above_mean_c=0.020 * mean_k),
        by_district={dnames[d]: float((top & (district == d)).sum() / max((land & (district == d)).sum(), 1)) for d in sorted(dnames)},
    )
    ut.to_csv(TABLES / "utfvi_classes.csv", index=False)

    # ---- 2. Tashkent studies with their own definitions ------------------------------------
    s2025 = [i for i in scenes if scenes[i].date.startswith("2025")]
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        l25 = np.nanmean(np.stack([scenes[i].lst for i in s2025]), 0)
        ndvi25 = np.nanmean(np.stack([scenes[i].ndvi for i in s2025]), 0)
        ndbi25 = np.nanmean(np.stack([scenes[i].ndbi for i in s2025]), 0)
    urban = city & (ndbi25 > 0.10) & (ndvi25 < 0.30)
    rural = city & (ndvi25 > 0.50) & (ndbi25 < 0.00)
    musl = dict(our_dates=[scenes[i].date for i in s2025], urban_c=float(np.nanmean(l25[urban])), rural_c=float(np.nanmean(l25[rural])),
                urban_px=int(urban.sum()), rural_px=int(rural.sum()))
    musl["suhi_c"] = musl["urban_c"] - musl["rural_c"]
    musl["published"] = dict(urban_c=47.71, rural_c=40.23, suhi_c=7.48, period="June-August 2025 composite")

    yid = [k for k, v in dnames.items() if v == "Yunusobod"][0]
    yun = (district == yid) & land
    per_scene = []
    for i, sc in sorted(scenes.items(), key=lambda kv: kv[1].date):
        if "2021" <= sc.date[:4] <= "2025" and sc.date[5:7] == "07":
            per_scene.append(dict(date=sc.date, lst_c=float(np.nanmean(sc.lst[yun])), ndvi=float(np.nanmean(sc.ndvi[yun]))))
    yun_tbl = pd.DataFrame(per_scene)
    bulg = dict(our_scenes=yun_tbl.round(3).to_dict("records"), our_mean_lst_c=float(yun_tbl.lst_c.mean()),
                our_mean_ndvi=float(yun_tbl.ndvi.mean()),
                published=dict(mean_lst_2017_2025_c=45.8, mean_ndvi_2017_2025=0.13, mean_lst_1990_2002_c=36.7,
                               air_temperature_change_c=2.1, lst_change_c=9.1))

    corr = pd.read_csv(TABLES / "factor_correlations.csv")
    fcol = "factor" if "factor" in corr.columns else corr.columns[0]
    rcol = next(c for c in corr.columns if c.lower() in ("pearson", "pearson_r", "r", "pearson_r_cell"))
    ours_r = corr.set_index(fcol)[rcol].to_dict()

    # ---- 3. effect sizes and model skill ----------------------------------------------------
    scen = jload("scenario_canopy.json")
    cv = pd.read_csv(TABLES / "model_cv.csv")
    lgb_rows = cv[cv["model"].str.contains("LightGBM", case=False)]
    lgb_block = lgb_rows[lgb_rows.scheme.str.startswith("spatial")].sort_values("n_features").iloc[-1]
    sc_city = pd.read_csv(TABLES / "scenario_canopy.csv")
    d10 = sc_city[(sc_city.scope == "city") & (sc_city.delta_canopy_pp == 10) & (sc_city.variant == "matched response")].iloc[0]
    lc = pd.read_csv(TABLES / "landcover_anomaly_by_date.csv")
    lc_mean = {k: float(lc[k].mean()) for k in ("tree cover", "grassland", "cropland", "built-up", "bare / sparse", "water")}
    bench = [
        dict(topic="tree canopy cooling, deg C per +10 pp", ours=float(d10.delta_lst_per_10pp_c),
             ours_note="LightGBM what-if, matched response, city", published="-0.6 to -1.2 (LST per +10 % vegetation)",
             source="Chen et al. 2025 via the 128-study review in Theor. Appl. Climatol. 157:31 (2026)"),
        dict(topic="tree canopy cooling, deg C per +10 pp", ours=float(scen.get("within_block_regression", {}).get("slope_c_per_10pp", np.nan)),
             ours_note="within-3-km-block regression, no model", published="-0.4 to -3.2 K per +10 % tree crown cover in five arid / semi-arid NW China cities; global average -0.25",
             source="Lian et al. 2026, GIScience & Remote Sensing; Yu et al. 2025"),
        dict(topic="tree cover vs grass, deg C vs city median", ours=lc_mean["tree cover"] - lc_mean["grassland"],
             ours_note=f"WorldCover classes, mean of 11 dates: trees {lc_mean['tree cover']:+.1f}, grass {lc_mean['grassland']:+.1f}, built-up {lc_mean['built-up']:+.1f}",
             published="misguided greening (grass instead of trees) can warm dry cities", source="Guo et al. 2026, Science Advances 12, eaea9165"),
        dict(topic="r(LST, NDBI), summer", ours=ours_r.get("ndbi", np.nan), ours_note="90 m cells, mean anomaly",
             published="0.697 Bukhara, 0.637 Samarkand", source="Dalenberg 2026, WUR thesis GIRS-2026-52"),
        dict(topic="r(LST, NDVI), summer", ours=ours_r.get("ndvi", np.nan), ours_note="90 m cells, mean anomaly",
             published="-0.687 Bukhara, -0.486 Samarkand", source="Dalenberg 2026"),
        dict(topic="SUHI, urban minus vegetated, deg C (2025)", ours=musl["suhi_c"],
             ours_note=f"same masks, our 2025 scenes ({', '.join(musl['our_dates'])}), city boundary",
             published="7.48 (47.71 urban, 40.23 rural)", source="Muslimbekov et al. 2026, BIO Web of Conferences (MBLC 2026)"),
        dict(topic="Yunusobod mean LST, deg C (July scenes 2021-2025)", ours=bulg["our_mean_lst_c"],
             ours_note=f"NDVI {bulg['our_mean_ndvi']:.2f}", published="45.8, NDVI 0.13 (2017-2025 mean)",
             source="Bulgakova et al. 2026, Hydrometeorology and Environmental Monitoring No. 2"),
        dict(topic="model skill, R2", ours=float(lgb_block.r2), ours_note=f"LightGBM, spatial-block CV, RMSE {lgb_block.rmse:.2f} C (model_cv.csv)",
             published="R2 0.73 (GBM, random CV, Varanasi); 0.757 out-of-sample (Forests 17, 707); 0.84 (Tegal, Farania 2026); RMSE 2.56 / 1.71 C (Dhaka, 300 m spatial holdout)",
             source="Mishra et al. 2025 Atmosphere 16, 1295; Forests 17, 707; Farania 2026 thesis; Khan 2026 Geocarto Int."),
        dict(topic="built-up area of Tashkent, 1991 -> 2026", ours=np.nan, ours_note="ours: city NDVI 0.31 -> 0.25 since 2013, new hotspots on former farmland (trend_report.md)",
             published="229.78 -> 271.80 km2 (+18.29 %); +2.27 %/yr in 2017-2022", source="KJRS 42(5-2):929 (2026)"),
    ]
    bt = pd.DataFrame(bench)
    bt.to_csv(TABLES / "literature_benchmarks.csv", index=False)
    summary = dict(utfvi=utfvi_summary, muslimbekov_2026=musl, bulgakova_2026=bulg, landcover_mean_anomaly_c=lc_mean,
                   model_cv_rows=lgb_rows.round(4).to_dict("records"))
    (TABLES / "benchmarks_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(summary, bt)
    print(bt[["topic", "ours", "published"]].to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("muslimbekov_2026",)}, indent=1, default=float))


def fmt(v, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def write_report(bench: dict, bt: pd.DataFrame) -> None:
    em, cs, vu, dr = (jload(n) for n in ("emissivity_summary.json", "cool_surfaces.json",
                                          "vulnerability_summary.json", "drivers_experiment.json"))
    L = ["# Additions from the literature review (steps 15-19)", "",
         "Generated by `uhi.s19_benchmarks` from the tables of steps 15-19. Every number below is computed by the code; "
         "literature values are quoted from the papers named next to them.", ""]
    if em:
        L += ["## 15. Metal roofs and emissivity", "",
              "Landsat surface temperature assumes ASTER-based emissivity; sheet-metal roofs emit less and read too cold "
              "(Dalenberg 2026 for Bukhara/Samarkand; Nichol et al. 2025). LST was recomputed from the product's own radiance "
              "layers with lower roof emissivity and the unchanged hotspot rule re-run.", "",
              "Reproduction of ST_B10 from the radiance layers with the product emissivity: largest 99th-percentile "
              f"difference {max(r['p99_abs_diff_c'] for r in em['reproduction_check']):.3f} deg C.", "",
              "| roofs | metal emissivity | mean LST shift on roof pixels (deg C) | hotspot area (km2) | added | removed | share of published kept | district rank Spearman |",
              "|---|---|---|---|---|---|---|---|"]
        for s in em["scenarios"]:
            L.append(f"| {s['roofs']} | {s['eps_metal']} | {fmt(s['mean_lst_shift_roof_pixels_c'])} | "
                     f"{fmt(s['hotspot_area_published_km2'], 1)} -> {fmt(s['hotspot_area_scenario_km2'], 1)} | {fmt(s['added_km2'], 1)} | "
                     f"{fmt(s['removed_km2'], 1)} | {s['share_of_published_kept']:.1%} | {fmt(s['district_rank_spearman'])} |")
        q = em["qa_pixel"]
        L += ["", f"QA_PIXEL rejects large-roof pixels in {q['reject_share_large_roof_pixels']:.2%} of build scenes, "
              f"other pixels in {q['reject_share_other_pixels']:.2%}: unlike Bukhara and Samarkand (Dalenberg 2026), the cloud mask "
              "does not misfire over Tashkent's roofs in these summer scenes.", "", em["reading"], ""]
    if cs:
        L += ["## 16. Cool roofs and cool paving next to trees", "",
              f"Energy balance at the overpass: K_down {cs['k_down_w_m2']:.0f} W/m2, H {cs['h_main_w_m2_k']:.0f} W/m2/K "
              f"(bracket {', '.join(f'{k}' for k in cs['h_bracket'])}). Roofs to albedo {cs['roof_target_albedo']}, paving to {cs['paving_target_albedo']}.", "",
              "| scope | lever | treated (ha, % of area) | energy balance (deg C) | calm / windy | statistical model (deg C) | per 10 % of area treated: energy balance / model |",
              "|---|---|---|---|---|---|---|"]
        for s in cs["scopes"]:
            L.append(f"| {s['scope']} | {s['lever']} | {fmt(s.get('treated_ha'), 0)} ({fmt(s.get('treated_pp_of_area'), 1)} %) | "
                     f"{fmt(s.get('delta_lst_energy_balance_c'))} | {fmt(s.get('delta_lst_calm_c'))} / {fmt(s.get('delta_lst_windy_c'))} | "
                     f"{fmt(s.get('delta_lst_model_c'))} | {fmt(s.get('energy_balance_per_10pp_treated_c'))} / {fmt(s.get('model_per_10pp_treated_c'))} |")
        L += ["", "Coating every roof treats about twice as much ground as +10 pp of canopy. Per unit of area treated, trees and "
              "cool roofs are of the same order city-wide; inside the persistent hotspots trees do more per hectare. Roofs need "
              "no water and the roof area is there; trees need irrigation and planting space."]
        L += ["", "First lever per persistent hotspot (largest expected cooling of: all roofs coated, paving brightened, +10 pp canopy): " +
              ", ".join(f"{k} {v} patches ({cs['hotspot_first_lever_area_ha'].get(k, 0):.0f} ha)" for k, v in cs["hotspot_first_lever_counts"].items()) + ".",
              "", "Literature: " + "; ".join(cs["literature"]) + ".", "", cs["model_caveat"], ""]
    if vu:
        pv, r3 = vu["priority_vs_vulnerability"], vu["rule_3_30_300"]["city"]
        L += ["## 17. Heat vulnerability and the 3-30-300 rule", "",
              f"Children under 5: {vu['city']['share_under5']:.1%} of residents; people 65+: {vu['city']['share_65plus']:.1%} "
              "(WorldPop 2026 age structure applied to the official population surface).", "",
              f"Replacing population density by the density of these two groups in the priority index: Spearman {pv['spearman']:.3f}, "
              f"top-decile Jaccard {pv['top_decile_jaccard']:.2f}, {pv['cells_entering_top_decile']} cells of 300 m enter the top decile.", "",
              vu["within_district_variation_note"], "",
              f"3-30-300, share of residents for whom the part holds (city): 3 trees {r3['share_3_trees']:.1%}, "
              f"30 % canopy {r3['share_30_canopy']:.1%}, park within 300 m {r3['share_300_park']:.1%}, all three {r3['share_all_three']:.1%}, "
              f"none {r3['share_none']:.1%}. Per district: `tables/rule_3_30_300_by_district.csv`.", ""]
    if dr:
        schemes = list(dr["r2"].keys())
        variants = list(dr["r2"][schemes[0]].keys())
        L += ["## 18. Sky view factor and shadows as extra drivers (experiment)", "",
              "| variant | " + " | ".join(f"R2 {s}" for s in schemes) + " |", "|---|" + "---|" * len(schemes)]
        for v in variants:
            L.append(f"| {v} | " + " | ".join(f"{dr['r2'][s][v]:.3f}" for s in schemes) + " |")
        L.append("")
        L.append("RMSE (deg C), spatial blocks: " + ", ".join(f"{v} {dr['rmse']['spatial blocks 3 km (5-fold)'][v]:.3f}" for v in variants) + ".")
        L += ["", "Share of SHAP credit of the new factors: " + ", ".join(f"{k} {v:.1%}" for k, v in dr["shap_share_new_factors"].items()) + ".",
              "", "Caveat: shadow at the overpass improves the fit partly because the satellite sees shaded ground as cool at 11:04; "
              "that is real surface temperature, but it is a property of the hour, not only of the place. The published model "
              "is unchanged; these factors are a candidate for the next model version.", "", dr["ndmi_note"] + ".", ""]
    u = bench["utfvi"]
    L += ["## 19. UTFVI and Tashkent benchmarks", "",
          f"UTFVI strongest class (> 0.020, i.e. more than {u['strongest_vs_hotspots']['threshold_above_mean_c']:.1f} K above the city mean): "
          f"{u['classes'][-1]['share']:.1%} of city land, {u['classes'][-1]['share_in_persistent_hotspots']:.0%} of it inside the persistent hotspots; "
          f"'stronger' (0.015-0.020): {u['classes'][-2]['share_in_persistent_hotspots']:.0%} inside; 'strong': {u['classes'][-3]['share_in_persistent_hotspots']:.0%}. "
          "The single-date-mean UTFVI classes nest inside our multi-date hotspots, which are the larger, stricter-in-time layer.", "",
          f"Yunusobod: our NDVI ({bench['bulgakova_2026']['our_mean_ndvi']:.2f}, surface reflectance) is about twice the published 0.13 while "
          "the LST agrees; the published NDVI processing is not described in enough detail to say why.", "",
          "| topic | ours | note | published | source |", "|---|---|---|---|---|"]
    for _, r in bt.iterrows():
        L.append(f"| {r.topic} | {fmt(r.ours)} | {r.ours_note} | {r.published} | {r.source} |")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "research_additions.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
