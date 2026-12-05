"""Step 21 - green space per resident, measured against Uzbekistan's own planning norm.

The hokimiyat plans in square metres of public green space per resident, not in degrees.
The national urban planning code ShNQ 2.07.01-03* (article 82, table "relative area, m2 per
person") sets 17-19 m2 of general-use green space per resident for extra-large and large cities
on plains and foothills, which is how Tashkent is classed. Where housing comes with private
plots or gardens the norm may be lowered by up to 30-40 %. Source used here: Fayzullaev 2024,
MSc thesis, Akdeniz University (Tashkent green space adequacy), which quotes the code. The
figures must be checked against the official text on lex.uz before they are presented as the
law; the code says so in every output.

Three measures, so nobody has to trust one definition:
  public green  OSM general-use green: parks, gardens, nature reserves, recreation grounds,
                village greens, forests and woods (touching polygons merged; private access and
                cemeteries, orchards, allotments excluded). "broad" adds grass, meadow, grassland
                and scrub polygons (squares, boulevards, verges).
  active green  public green units with >= 10 % tree canopy (the thesis's definition:
                "parks, greenways and urban forests with at least 10 % tree cover").
  green cover   every 30 m pixel with mean summer NDVI >= 0.33 (2021-2026 build scenes), minus
                cropland and OSM orchards/allotments: the thesis's NDVI method, for a direct
                comparison with its district table (2022).

Per district: m2 per resident (official 2025 population, step 3), the gap to 17 m2 in hectares,
and whether the district stays below the norm even with the full 40 % allowance (10.2 m2).
Sensitivity: the Asian Development Bank's informal estimate of about 4 million residents.
Where: on the 30 m grid, public green within a 10-minute walk (800 m) per resident within 800 m;
the share of residents whose walkable neighbourhood is below 17 m2 and below 10.2 m2.

Outputs
   tables/green_norm_by_district.csv, tables/green_norm_summary.json,
   rasters/green_per_resident_800m.tif, reports/parks_and_green_norm.md (steps 20 and 21)
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from scipy import signal, stats

from . import config as C
from .grid import GRID
from .s03_layers import cover_fraction, load as load_layer, polys
from .s04_hotspots import RASTERS, TABLES, VECTORS, write_raster
from .s12_streets import structure
from .s20_parks import green_named, has_tag
from .fine import SGRID
from rasterio import features

NORM_LOW, NORM_HIGH = 17.0, 19.0  # m2 per resident, ShNQ 2.07.01-03* art. 82, large cities, plains/foothills
MAX_ALLOWANCE = 0.40  # private-plot housing: norm may be lowered by up to 30-40 %
NORM_FLOOR = NORM_LOW * (1 - MAX_ALLOWANCE)  # 10.2 m2
POP_ALT = 4_000_000  # informal estimate incl. unregistered migrants (Asian Development Bank 2021, via the thesis)
WALK_M = 800  # 10 minutes on foot for adults (the thesis, citing Turkish planning practice)
ACTIVE_CANOPY = 0.10
HEAT_SCOPE = "composite"  # district_stats.csv rows over the build scenes
NDVI_GREEN = 0.33  # the thesis's NDVI threshold

STRICT = {"leisure": {"park", "garden", "nature_reserve"},
          "landuse": {"recreation_ground", "village_green", "forest"},
          "natural": {"wood"}}
BROAD_EXTRA = {"landuse": {"grass", "meadow"}, "natural": {"grassland", "scrub"}}
AGRI = {"landuse": {"orchard", "allotments", "vineyard", "farmland"}}

# Fayzullaev 2024, table 4.3: NDVI green (>= 0.33, minus agriculture) per resident, 2022 population
THESIS_2022 = {"Bektemir": 39.9, "Yashnobod": 24.8, "Mirzo Ulug'bek": 22.3, "Chilonzor": 20.2, "Yangihayot": 19.8,
               "Sergeli": 18.9, "Yunusobod": 13.7, "Yakkasaroy": 12.1, "Uchtepa": 8.8, "Mirobod": 6.9,
               "Olmazor": 6.5, "Shayxontohur": 5.6}
THESIS_CITY = dict(ndvi_green_m2_per_resident=14.5, osm_green_m2_per_resident=8.87, osm_active_m2_per_resident=3.51,
                   population_2022=2_860_600)


def disk(radius_px: float) -> np.ndarray:
    r = int(np.ceil(radius_px))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x ** 2 + y ** 2 <= radius_px ** 2).astype("float32")


def weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def main() -> None:
    districts = gpd.read_file(VECTORS / "districts.geojson").to_crs(C.CRS)
    city_geom = districts.union_all()
    district = load_layer("district_id").astype(int)
    city = district > 0
    pop = np.where(city, np.nan_to_num(load_layer("pop_per_cell")), 0.0)

    g = polys(green_named()).to_crs(C.CRS)
    g = g[g.intersects(city_geom) & (g["access"] != "private")].copy()
    g["geometry"] = g.geometry.make_valid()
    strict = gpd.GeoDataFrame(geometry=list(shapely.get_parts(g[has_tag(g, STRICT)].geometry.union_all())), crs=C.CRS)
    broad_geom = g[has_tag(g, STRICT) | has_tag(g, BROAD_EXTRA)].geometry.union_all()

    # active green: strict units with >= 10 % canopy (10 m canopy of step 12)
    struct, _, _ = structure()
    strict["uid"] = np.arange(1, len(strict) + 1)
    lab10 = features.rasterize(zip(strict.geometry, strict.uid), out_shape=SGRID.shape, transform=SGRID.transform,
                               fill=0, dtype="int32")
    n = len(strict) + 1
    can = np.bincount(lab10.ravel(), weights=np.nan_to_num(struct["canopy"]).ravel(), minlength=n)
    cnt = np.bincount(lab10.ravel(), minlength=n)
    strict["canopy_share"] = (can / np.maximum(cnt, 1))[1:]
    active_geom = strict.loc[strict["canopy_share"] >= ACTIVE_CANOPY].geometry.union_all()
    strict_geom = strict.geometry.union_all()

    # green cover the thesis's way: NDVI >= 0.33 minus cropland and OSM agriculture
    with rasterio.open(RASTERS / "ndvi_mean.tif") as src:
        ndvi = src.read(1)
    allg = polys(green_named()).to_crs(C.CRS)
    agri = cover_fraction(allg[has_tag(allg, AGRI)].geometry)
    crop = np.nan_to_num(load_layer("wc_crop"))
    green_cover = (ndvi >= NDVI_GREEN) & city & (agri < 0.5) & (crop < 0.5)

    dn = districts.set_index("district_id")
    rows = []
    for did, d in dn.iterrows():
        geom = d.geometry
        p = float(pop[district == did].sum())
        r = dict(district=d["name"], population=p, area_km2=geom.area / 1e6,
                 public_green_ha=strict_geom.intersection(geom).area / 1e4,
                 public_green_broad_ha=broad_geom.intersection(geom).area / 1e4,
                 active_green_ha=active_geom.intersection(geom).area / 1e4,
                 green_cover_ndvi_ha=float(green_cover[district == did].sum() * GRID.res ** 2 / 1e4))
        rows.append(r)
    df = pd.DataFrame(rows)
    tot = df.drop(columns="district").sum()
    tot["district"] = "city"
    df = pd.concat([df, tot.to_frame().T], ignore_index=True)
    for k in ("public_green", "public_green_broad", "active_green", "green_cover_ndvi"):
        df[f"{k}_m2_per_resident"] = df[f"{k}_ha"].astype(float) * 1e4 / df["population"].astype(float)
    df["public_green_m2_per_resident_at_4m"] = df["public_green_m2_per_resident"] * (tot["population"] / POP_ALT)
    df["gap_to_17_m2"] = (NORM_LOW - df["public_green_m2_per_resident"]).clip(lower=0)
    df["gap_to_17_ha"] = df["gap_to_17_m2"] * df["population"].astype(float) / 1e4
    df["below_17"] = df["public_green_m2_per_resident"] < NORM_LOW
    df["gap_to_17_ha_broad"] = (NORM_LOW - df["public_green_broad_m2_per_resident"]).clip(lower=0) * df["population"].astype(float) / 1e4
    df["below_17_broad"] = df["public_green_broad_m2_per_resident"] < NORM_LOW
    df["below_10_2_even_with_allowance"] = df["public_green_m2_per_resident"] < NORM_FLOOR
    df["thesis_2022_ndvi_m2_per_resident"] = df["district"].map(THESIS_2022)
    df.loc[df.district == "city", "thesis_2022_ndvi_m2_per_resident"] = THESIS_CITY["ndvi_green_m2_per_resident"]

    # where: public green within 800 m per resident within 800 m
    gf = cover_fraction(list(shapely.get_parts(strict_geom)))
    k = disk(WALK_M / GRID.res)
    green_800 = signal.fftconvolve(gf * GRID.res ** 2, k, mode="same")
    pop_800 = signal.fftconvolve(pop, k, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        per_res = np.where(city & (pop_800 > 50), np.maximum(green_800, 0) / pop_800, np.nan).astype("float32")
    write_raster("green_per_resident_800m", per_res,
                 desc="public green space (m2) within 800 m per resident within 800 m (OSM, official 2025 population)")
    live = city & (pop > 0) & np.isfinite(per_res)
    walk = []
    for name, sel in [("city", live)] + [(dn.loc[d, "name"], live & (district == d)) for d in dn.index]:
        p_ = pop[sel]
        walk.append(dict(district=name,
                         walk_share_below_17=float(p_[per_res[sel] < NORM_LOW].sum() / p_.sum()),
                         walk_share_below_10_2=float(p_[per_res[sel] < NORM_FLOOR].sum() / p_.sum()),
                         walk_median_m2_per_resident=weighted_median(per_res[sel], p_)))
    df = df.merge(pd.DataFrame(walk), on="district", how="left")

    order = df[df.district != "city"].sort_values("public_green_m2_per_resident").district.tolist() + ["city"]
    df = df.set_index("district").loc[order].reset_index()
    df = df.infer_objects()
    df.round(3).to_csv(TABLES / "green_norm_by_district.csv", index=False)

    dd = df[df.district != "city"]
    rho = stats.spearmanr(dd["green_cover_ndvi_m2_per_resident"].astype(float), dd["thesis_2022_ndvi_m2_per_resident"])
    rho_pub = stats.spearmanr(dd["public_green_m2_per_resident"].astype(float), dd["thesis_2022_ndvi_m2_per_resident"])
    city_row = df[df.district == "city"].iloc[0]
    ds = pd.read_csv(TABLES / "district_stats.csv")
    ds = ds[ds["scope"] == HEAT_SCOPE].set_index("district") if HEAT_SCOPE in set(ds["scope"]) else None
    heat_link = {}
    if ds is not None:
        for col in ("hot_share", "anomaly_median_c"):
            r_ = stats.spearmanr(dd["public_green_m2_per_resident"].astype(float), ds.loc[dd["district"], col])
            heat_link[col] = dict(rho=float(r_.statistic), p=float(r_.pvalue))
    summary = dict(
        norm=dict(m2_per_resident=[NORM_LOW, NORM_HIGH], floor_with_max_allowance=NORM_FLOOR,
                  code="ShNQ 2.07.01-03*, article 82 (general-use green space, extra-large and large cities on plains "
                       "and foothills); allowance of up to 30-40 % where housing has private plots",
                  source="as quoted by Fayzullaev 2024 (MSc thesis, Akdeniz University, table 2.5)",
                  verify="check against the official text on lex.uz before presenting it as the legal norm"),
        city=dict(population=float(city_row["population"]),
                  public_green_ha=float(city_row["public_green_ha"]),
                  public_green_m2_per_resident=float(city_row["public_green_m2_per_resident"]),
                  public_green_broad_m2_per_resident=float(city_row["public_green_broad_m2_per_resident"]),
                  active_green_m2_per_resident=float(city_row["active_green_m2_per_resident"]),
                  green_cover_ndvi_m2_per_resident=float(city_row["green_cover_ndvi_m2_per_resident"]),
                  public_green_m2_per_resident_at_4m=float(city_row["public_green_m2_per_resident_at_4m"]),
                  gap_to_17_ha=float(df.loc[df.district != "city", "gap_to_17_ha"].sum()),
                  gap_to_17_ha_broad=float(df.loc[df.district != "city", "gap_to_17_ha_broad"].sum()),
                  walk_share_below_17=float(city_row["walk_share_below_17"]),
                  walk_share_below_10_2=float(city_row["walk_share_below_10_2"])),
        districts_below_17=dd.loc[dd["below_17"], "district"].tolist(),
        districts_below_17_broad=dd.loc[dd["below_17_broad"], "district"].tolist(),
        districts_below_10_2_even_with_allowance=dd.loc[dd["below_10_2_even_with_allowance"], "district"].tolist(),
        green_vs_heat_across_districts=heat_link,
        thesis_comparison=dict(thesis_city=THESIS_CITY,
                               spearman_green_cover_vs_thesis=dict(rho=float(rho.statistic), p=float(rho.pvalue)),
                               spearman_public_green_vs_thesis=dict(rho=float(rho_pub.statistic), p=float(rho_pub.pvalue)),
                               note="the thesis used 2022 population (2.86 M) and its own 2022 NDVI; "
                                    "here 2025 official population (3.11 M) and NDVI of 2021-2026"),
    )
    (TABLES / "green_norm_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    show = ["district", "population", "public_green_m2_per_resident", "public_green_broad_m2_per_resident",
            "active_green_m2_per_resident", "green_cover_ndvi_m2_per_resident", "thesis_2022_ndvi_m2_per_resident",
            "gap_to_17_ha", "below_10_2_even_with_allowance", "walk_share_below_17"]
    print(df[show].round(2).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("city", "districts_below_17", "districts_below_10_2_even_with_allowance",
                                              "thesis_comparison")}, indent=1, default=float))
    if (TABLES / "park_cards_summary.json").exists():
        write_report()



# ----------------------------------------------------------------------------- report for steps 20-21
def write_report() -> None:
    from .s20_parks import CANOPY_TARGET  # noqa: F401  (keeps the two steps' constants in one place)
    pk = json.loads((TABLES / "park_cards_summary.json").read_text())
    gn = json.loads((TABLES / "green_norm_summary.json").read_text())
    cards = pd.read_csv(TABLES / "park_cards.csv")
    gd = pd.read_csv(TABLES / "green_norm_by_district.csv")
    acc = pd.read_csv(TABLES / "park_cards_access_by_district.csv")
    by_c = pd.read_csv(TABLES / "park_cards_by_canopy.csv")
    by_n = pd.read_csv(TABLES / "park_cards_by_ndvi.csv")
    by_s = pd.read_csv(TABLES / "park_cards_by_size.csv")
    co, re_, ac, rf = pk["cooling"], pk["resolved"], pk["access_city"], pk["refuges"]
    reg = pk["regression"]
    c = gn["city"]

    def pct(x: float) -> str:
        return f"{100 * x:.0f} %"

    def table(df: pd.DataFrame, cols: dict) -> list[str]:
        L = ["| " + " | ".join(cols.values()) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            cells = []
            for k in cols:
                v = r[k]
                cells.append(f"{v:.2f}" if isinstance(v, float) and not k.startswith("share") else
                             (pct(v) if k.startswith("share") else str(v)))
            L.append("| " + " | ".join(cells) + " |")
        return L

    L = ["# Parks that cool, and green space per resident (steps 20-21)", "",
         "Generated by `uhi/s21_green_norm.py` from `tables/park_cards_summary.json` and "
         "`tables/green_norm_summary.json`. All temperatures are land surface temperatures at about 11:04 local "
         "time (Landsat 8/9), as anomalies against the city median of each date.", "",
         "## 1. Which parks cool, and why", "",
         f"- {pk['units']['n']} green spaces of at least 0.5 ha ({pk['units']['area_ha']:.0f} ha): "
         f"{pk['units']['kinds'].get('park', 0)} parks and gardens, {pk['units']['kinds'].get('woodland', 0)} woods "
         f"and tree belts, {pk['units']['kinds'].get('cemetery', 0)} cemeteries.",
         f"- {re_['n']} of them ({re_['area_ha']:.0f} ha) are wide enough for the 100 m thermal sensor. The other "
         f"{re_['unresolved_n']} are narrower than one thermal pixel and are marked \"unresolved\", never \"not cooling\".",
         f"- {co['n_cool']} of the {re_['n']} measurable green spaces ({pct(co['share_of_resolved'])}) are "
         f"significantly cooler than the streets within 300 m (95 % bootstrap interval over 9 dates above zero).",
         f"- Where they cool: median intensity {co['median_intensity_c']:.1f} deg C (IQR "
         f"{co['iqr_intensity_c'][0]:.1f}-{co['iqr_intensity_c'][1]:.1f}), median reach {co['median_distance_m']:.0f} m "
         f"(IQR {co['iqr_distance_m'][0]:.0f}-{co['iqr_distance_m'][1]:.0f}); {co['reach_beyond_300m']} still warming "
         "at 300 m. Zhengzhou: 3.22 deg C and 194 m (Cai et al. 2023); Mexicali: 0.81 deg C and 120 m (Garcia-Haro "
         "et al. 2025).", "",
         "What a park is made of matters; its size and shape much less:", ""]
    L += table(by_c, {"canopy_class": "tree canopy", "parks": "parks", "share_that_cool": "share that cool",
                      "median_contrast_c": "median park cooler by (deg C)"})
    L += [""]
    L += table(by_n, {"ndvi_class": "summer NDVI 2021-2026", "parks": "parks", "share_that_cool": "share that cool",
                      "median_contrast_c": "median park cooler by (deg C)"})
    L += [""]
    L += table(by_s, {"size_class": "size", "parks": "parks", "share_that_cool": "share that cool",
                      "median_contrast_c": "median park cooler by (deg C)"})
    sb, gb = reg["structure"]["standardised_beta"], reg["with_current_greenness"]["standardised_beta"]
    L += ["", f"Standardised regression of the park contrast (n = {reg['structure']['n']}): canopy {sb['canopy_share']:.2f}, "
          f"water {sb['water_share']:.2f}, ln(area) {sb['ln_area_ha']:.2f}, shape index {sb['lsi']:.2f} "
          f"(R2 {reg['structure']['r2']:.2f}). With current greenness (NDVI) added: NDVI {gb['ndvi_mean']:.2f}, "
          f"canopy {gb['canopy_share']:.2f}, ln(area) {gb['ln_area_ha']:.2f} (R2 {reg['with_current_greenness']['r2']:.2f}). "
          "The canopy map predates parks planted after about 2020 (Yangi O'zbekiston park: 1 % mapped canopy, "
          "NDVI 0.43, cools); NDVI from the 2021-2026 scenes sees them.", "",
          f"Size threshold of efficiency (TVoE, Zhengzhou 0.83 ha): fit {pk['tvoe']['fit']}, R2 {pk['tvoe']['r2']:.3f}, "
          f"p = {pk['tvoe']['p']:.2f}. Among Tashkent parks that cool, size does not predict how much, so no size "
          "threshold is claimed. The Tashkent rule is about canopy: every measurable green space with at least 50 % "
          "tree canopy (or summer NDVI of at least 0.5) cools; below 30 % canopy fewer than a third do. This agrees "
          "with Mukhamedjanov et al. 2024 (Tashkent field measurements: best cooling above 75 % canopy) and with "
          "Mexicali (area alone did not predict cooling).", "",
          "## 2. Who lives within reach", "",
          f"- {pct(ac['share_300m_any_green_1ha'])} of residents live within 300 m of a green space of at least 1 ha "
          f"(the 3-30-300 rule, step 17), but only {pct(ac['share_300m_cooling_park'])} within 300 m of one that "
          f"measurably cools, and {pct(ac['share_in_measured_reach'])} inside a park's measured cooling reach.",
          f"- {pct(ac['share_300m_shaded_refuge'])} live within 300 m and {pct(ac['share_800m_shaded_refuge'])} within "
          "800 m (10 minutes on foot) of a shaded refuge (at least half of the ground shaded at 13:00).", ""]
    L += table(acc.rename(columns={"share_300m_cooling_park": "share_c", "share_800m_shaded_refuge": "share_r",
                                   "share_300m_any_green_1ha": "share_a"}),
               {"district": "district", "share_a": "300 m to any 1 ha green", "share_c": "300 m to a cooling park",
                "share_r": "800 m to a shaded refuge"})
    L += ["", "## 3. Cool refuges: shade, not lawn", "",
          "A cooler surface is not cooler air. Parks in Perth were 10-15 deg C cooler at the surface but no cooler "
          "in the air except the largest (Grace et al. 2025); in Taipei radiant heat was higher inside parks "
          "(44.65 deg C) than outside (42.74 deg C) where shade was missing (Hung et al. 2026). Refuges are "
          "therefore ranked by shaded ground at 13:00 (`tables/park_refuges.csv`), and every school, kindergarten, "
          "clinic and hospital has its nearest shaded park (`tables/sensitive_sites_nearest_refuge.csv`).", "",
          f"- Green spaces other than cemeteries: {rf['classes'].get('shaded refuge', 0)} shaded refuges, "
          f"{rf['classes'].get('part shade', 0)} part shade, {rf['classes'].get('open: hot for people at midday', 0)} "
          "open and hot for people at midday.",
          f"- {pct(rf['sites_within_800m_of_shaded_park'])} of the {rf['sensitive_sites']} sensitive sites are within "
          f"800 m of a shaded refuge; median distance {rf['median_site_distance_m']:.0f} m.",
          "- Hot and open parks that measure as non-cooling: "
          + ", ".join(f"{r['name']} ({r['area_ha']:.0f} ha, {pct(r['canopy_share'])} canopy)"
                      for _, r in cards[(cards["kind"] == "park") & (cards["card"] == "no measurable cooling")
                                        & cards["name"].notna()].sort_values("area_ha", ascending=False).head(5).iterrows()),
          f"- {pk['greenness_falling']} green spaces have lost greenness since 2013 (NDVI trend <= -0.10 per decade): "
          "the card says \"check irrigation\".", "",
          "`web/measure_notes.json` gives the wording for every map layer: surface temperature, the time of day, "
          "measured or modelled, and what the layer does not show.", "",
          "## 4. Green space per resident against the national norm", "",
          f"Norm: {gn['norm']['m2_per_resident'][0]:.0f}-{gn['norm']['m2_per_resident'][1]:.0f} m2 of general-use "
          f"green space per resident ({gn['norm']['code']}), {gn['norm']['source']}. Lowest allowed with the full "
          f"allowance: {gn['norm']['floor_with_max_allowance']:.1f} m2. {gn['norm']['verify'].capitalize()}.", "",
          f"- City, OSM public green (parks, gardens, woods): {c['public_green_m2_per_resident']:.1f} m2 per resident "
          f"({c['public_green_ha']:.0f} ha for {c['population'] / 1e6:.2f} M residents); with squares, boulevards and "
          f"grass strips: {c['public_green_broad_m2_per_resident']:.1f} m2; with at least 10 % tree canopy: "
          f"{c['active_green_m2_per_resident']:.1f} m2. At 4 million residents: {c['public_green_m2_per_resident_at_4m']:.1f} m2.",
          f"- The thesis measured {gn['thesis_comparison']['thesis_city']['osm_green_m2_per_resident']} m2 (OSM green) "
          f"and {gn['thesis_comparison']['thesis_city']['osm_active_m2_per_resident']} m2 (active green) for 2022; "
          "the measures here reproduce both closely. District ranking of NDVI green cover vs the thesis: Spearman "
          f"{gn['thesis_comparison']['spearman_green_cover_vs_thesis']['rho']:.2f}.",
          f"- To reach 17 m2: about {c['gap_to_17_ha']:.0f} ha of new public green ({c['gap_to_17_ha_broad']:.0f} ha "
          "counting squares and boulevards).",
          f"- {pct(c['walk_share_below_17'])} of residents have less than 17 m2 per resident within a 10-minute walk, "
          f"{pct(c['walk_share_below_10_2'])} less than 10.2 m2.",
          f"- Districts with less public green per resident are hotter: Spearman "
          f"{gn['green_vs_heat_across_districts']['anomaly_median_c']['rho']:.2f} with the median LST anomaly "
          f"(p = {gn['green_vs_heat_across_districts']['anomaly_median_c']['p']:.2f}, 12 districts).", ""]
    L += table(gd[gd.district != "city"], {"district": "district", "public_green_m2_per_resident": "public green m2/resident",
                                            "public_green_broad_m2_per_resident": "incl. squares and verges",
                                            "thesis_2022_ndvi_m2_per_resident": "thesis 2022 (NDVI)",
                                            "gap_to_17_ha": "gap to 17 m2 (ha)"})
    (C.OUT / "reports").mkdir(parents=True, exist_ok=True)
    (C.OUT / "reports" / "parks_and_green_norm.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
