"""Step 12c - green spaces: enough canopy to be cool, and green space per resident against walking access.

Two questions raised by the 2022 field measurements in Tashkent (Mukhamedjanov, Isamukhamedova and Tang 2024)
and by the green-area thesis of Fayzullaev (2024), answered with the layers of steps 12 and 12b:

  1. parks and gardens   every park and garden of OpenStreetMap of 0.1 ha or more: tree canopy, shade at 13:00,
                         surface heat, the air-temperature difference that the field measurements predict for
                         that canopy, and the trees needed to reach two canopy targets - about 45 %, where the
                         field sites stopped being warmer than the forecast of the day, and 75 %, the target of
                         the paper itself
  2. districts           green space per resident (the planning norm is 17 m2) next to the share of residents
                         who can walk to a park of 1 ha or more in ten minutes

    python -m uhi.s12c_green_spaces        # needs steps 12 and 12b

Outputs: tables/green_spaces.csv, green_spaces_by_class.csv, green_by_district.csv, green_spaces_summary.json,
vectors/green_spaces.geojson, reports/green_spaces_report.md.

The field line is fitted on 30 sites that are not georeferenced; applying it to other parks is an estimate of
the air in their shade at midday, not a measurement. Canopy is also defined differently: crowns outlined by
hand on imagery in the paper, a 1 m canopy-height map here.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import quackosm as qosm
from rasterio.features import rasterize
from scipy import stats

from . import config as C
from . import fine as F
from .grid import GRID
from .s02_osm import OSM_DIR, PBF, _bbox_geom
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS
from .s05_features import read_out
from .s10b_published import FIELD_MONTHS, PUBLISHED_D, REFERENCE, slope_ci
from .s12_streets import read_fine
from .s12b_actions import CROWN, CROWN_M2, PARK_MIN_HA, WALK_M, log, md_table, rc10, zonal

REPORTS = C.OUT / "reports"
MIN_HA = 0.1  # the smallest field site is 0.09 ha
BREAK_EVEN = 0.45  # canopy share at which the field sites were as warm as the forecast (fitted: 43 %)
COOL = 0.75  # the paper's rule for a cool green space
NORM_M2 = PUBLISHED_D["norm_m2_per_resident"]  # green space per resident in the Uzbek planning norm, as cited in the thesis
NEAR_M = 300  # residents are counted within this distance of the edge of a green space
THERMAL_MIN_HA = 1.0  # below this a green space is smaller than one Landsat thermal pixel
CLASSES = [(0.0, 0.20, "under 20 %"), (0.20, BREAK_EVEN, "20 to 45 %"), (BREAK_EVEN, COOL, "45 to 75 %"), (COOL, 1.01, "75 % or more")]


def extract_parks() -> gpd.GeoDataFrame:
    """Parks and gardens with their names from the OpenStreetMap extract (cached)."""
    cache = OSM_DIR / "parks.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    gdf = qosm.convert_pbf_to_geodataframe(
        PBF, tags_filter={"leisure": ["park", "garden"]}, geometry_filter=_bbox_geom(),
        keep_all_tags=True, explode_tags=False, verbosity_mode="silent").reset_index()
    t = gdf["tags"].map(dict)
    for col in ("leisure", "name", "name:en", "name:ru", "name:uz", "access"):
        gdf[col.replace(":", "_")] = t.map(lambda d, c=col: d.get(c))
    gdf = gdf.drop(columns="tags").set_crs(4326, allow_override=True).to_crs(C.CRS)
    gdf.to_parquet(cache)
    return gdf


def canopy_class(share: np.ndarray) -> np.ndarray:
    """The four canopy classes; the two inner limits come from the field measurements."""
    out = np.full(len(share), "", dtype=object)
    for lo, hi, label in CLASSES:
        out[(share >= lo) & (share < hi)] = label
    return out


def trees_to(target: float, canopy_share: np.ndarray, area_m2: np.ndarray, crown_m2: float = CROWN_M2[CROWN]) -> np.ndarray:
    """Trees of one crown size that close the gap between the canopy of a site and a target share."""
    return np.ceil(np.clip(target - canopy_share, 0, None) * area_m2 / crown_m2).astype(int)


def residents_near(geoms, pop: np.ndarray, dist: float) -> np.ndarray:
    """Residents on the 30 m grid within `dist` metres of each geometry (the geometry itself included)."""
    out = np.zeros(len(geoms))
    for i, geom in enumerate(geoms):
        m = rasterize([(geom.buffer(dist), 1)], out_shape=GRID.shape, transform=GRID.transform, fill=0, dtype="uint8").astype(bool)
        out[i] = pop[m].sum()
    return out


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    struct = dict(np.load(F.FINE_DIR / "structure_10m.npz"))
    canopy10 = np.nan_to_num(struct["canopy"]).astype("float32")
    open_share = (1 - struct["bldg"]).astype("float32")
    up = lambda a: np.repeat(np.repeat(a, 3, axis=0), 3, axis=1)  # 30 m layer on the 10 m grid
    district10 = up(load_layer("district_id")).astype(int)
    pop30 = np.nan_to_num(load_layer("pop_per_cell"))
    names = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()

    # the field line: air in the shade against the forecast of the day, as a function of canopy
    field = pd.read_csv(REFERENCE / "mukhamedjanov_2024_green_spaces.csv")
    fit = slope_ci(field["canopy_pct"], field[list(FIELD_MONTHS.values())].mean(axis=1))

    # ---- 1. parks and gardens ----------------------------------------------------------------------------
    g = extract_parks()
    g = g[g.geom_type.isin(["Polygon", "MultiPolygon"]) & ~g["access"].isin(["private", "no"])]
    g = g[g.geometry.area >= MIN_HA * 1e4].reset_index(drop=True)
    cen = g.geometry.centroid
    r, c = rc10(cen.x.to_numpy(), cen.y.to_numpy())
    g["district"] = pd.Series(district10[r, c]).map(names).to_numpy()
    g = g[g["district"].notna()].reset_index(drop=True)
    cen = g.geometry.centroid.to_crs(4326)

    whole = zonal(g.geometry.values, {"canopy_share": canopy10, "landsat_anomaly_c": up(read_out("mean_anomaly_c"))}, np.ones(F.SGRID.shape, "float32"))
    ground = zonal(g.geometry.values, {"shade_13": struct["shade_13"], "street_level_anomaly_c": read_fine("street_heat_c")}, open_share)
    t = pd.DataFrame(dict(
        name=g["name_en"].fillna(g["name"]).fillna(g["name_ru"]).fillna(g["name_uz"]), kind=g["leisure"], district=g["district"],
        lat=cen.y.to_numpy(), lon=cen.x.to_numpy(), area_ha=g.geometry.area.to_numpy() / 1e4))
    t["canopy_share"] = whole["canopy_share"].clip(0, 1)
    t["canopy_class"] = canopy_class(t["canopy_share"].to_numpy())
    t["shade_13"] = ground["shade_13"]
    t["landsat_anomaly_c"] = whole["landsat_anomaly_c"].where(t["area_ha"] >= THERMAL_MIN_HA)
    t["street_level_anomaly_c"] = ground["street_level_anomaly_c"]
    t["field_rule_air_contrast_c"] = fit["intercept"] + fit["slope"] * t["canopy_share"] * 100
    area_m2 = t["area_ha"].to_numpy() * 1e4
    t["trees_to_45pct_canopy"] = trees_to(BREAK_EVEN, t["canopy_share"].to_numpy(), area_m2)
    t["trees_to_75pct_canopy"] = trees_to(COOL, t["canopy_share"].to_numpy(), area_m2)
    t["residents_300m"] = residents_near(g.geometry.values, pop30, NEAR_M)
    people01 = np.clip(t["residents_300m"] / t["residents_300m"].quantile(0.95), 0, 1)
    t["replant_score"] = 100 * np.clip(BREAK_EVEN - t["canopy_share"], 0, None) / BREAK_EVEN * people01
    t["geometry"] = g.geometry.values
    t = t[t["canopy_share"].notna()].sort_values("replant_score", ascending=False).reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    cols = [k for k in t.columns if k != "geometry"]
    t[cols].round(4).to_csv(TABLES / "green_spaces.csv", index=False)
    gpd.GeoDataFrame(t.round(4), geometry="geometry", crs=C.CRS).to_crs(4326).to_file(
        VECTORS / "green_spaces.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)

    by = t.groupby("canopy_class", sort=False)
    cls = pd.DataFrame(dict(
        green_spaces=by.size(), area_ha=by["area_ha"].sum(), mean_canopy_share=by["canopy_share"].mean(),
        mean_shade_13=by["shade_13"].mean(), mean_landsat_anomaly_c=by["landsat_anomaly_c"].mean(),
        with_landsat=by["landsat_anomaly_c"].count(), mean_street_level_anomaly_c=by["street_level_anomaly_c"].mean(),
        mean_field_rule_air_contrast_c=by["field_rule_air_contrast_c"].mean(),
        trees_to_45pct_canopy=by["trees_to_45pct_canopy"].sum(), trees_to_75pct_canopy=by["trees_to_75pct_canopy"].sum()))
    cls = cls.reindex([lab for *_, lab in CLASSES]).dropna(subset=["green_spaces"]).reset_index()
    cls["area_share"] = cls["area_ha"] / cls["area_ha"].sum()
    cls.to_csv(TABLES / "green_spaces_by_class.csv", index=False)
    below = t["canopy_share"] < BREAK_EVEN
    big = t["landsat_anomaly_c"].notna()
    own = slope_ci(t.loc[big, "canopy_share"] * 100, t.loc[big, "landsat_anomaly_c"])
    log(cls.round(2).to_string(index=False))

    # ---- 2. districts: green space per resident against walking access ---------------------------------
    city = district10 > 0
    canopy_m2 = np.bincount(district10[city], canopy10[city] * 100.0, minlength=max(names) + 1)
    dstat = pd.read_csv(TABLES / "district_stats.csv")
    dstat = dstat[dstat["scope"] == "composite"].set_index("district")
    ref = pd.read_csv(REFERENCE / "fayzullaev_2024_districts.csv").set_index("district")
    walk = pd.read_csv(TABLES / "walk_access_by_district.csv")
    walk = walk[walk["destination"].str.startswith("park")].set_index("district")
    rows = []
    for did, name in names.items():
        people = float(dstat.loc[name, "population"])
        mine = t[t["district"] == name]
        rows.append(dict(
            district=name, residents_2025=people, canopy_m2_per_resident=float(canopy_m2[did] / people),
            park_m2_per_resident=float(mine["area_ha"].sum() * 1e4 / people), parks_and_gardens=int(len(mine)),
            park_area_under_45pct_canopy_share=float(mine.loc[mine["canopy_share"] < BREAK_EVEN, "area_ha"].sum() / mine["area_ha"].sum()) if len(mine) else np.nan,
            published_green_m2_per_resident_2022=float(ref.loc[name, "green_m2_2022"] / ref.loc[name, "population_2022"]),
            residents_within_walk_of_park_share=float(walk.loc[name, "residents_within_walk"] / people) if name in walk.index else 0.0,
            mostly_shaded_walk_share=float(walk.loc[name, "mostly_shaded_walk_share_shortest"]) if name in walk.index else np.nan))
    d = pd.DataFrame(rows)
    d["meets_norm_on_paper"] = d["published_green_m2_per_resident_2022"] >= NORM_M2
    d = d.sort_values("residents_within_walk_of_park_share").reset_index(drop=True)
    d.to_csv(TABLES / "green_by_district.csv", index=False)
    rank = {k: dict(zip(("rho", "p"), map(float, stats.spearmanr(d[k], d["residents_within_walk_of_park_share"]))))
            for k in ("published_green_m2_per_resident_2022", "canopy_m2_per_resident", "park_m2_per_resident")}
    paper_only = d[d["meets_norm_on_paper"] & (d["residents_within_walk_of_park_share"] < 0.10)]
    log(d.round(2).to_string(index=False))

    summary = dict(
        source="OpenStreetMap parks and gardens of 0.1 ha or more that are not marked private",
        field_line=dict(source="Mukhamedjanov, Isamukhamedova and Tang 2024: air at 1.5 m in the shade against the forecast, 30 sites, mean of three visits",
                        intercept_c=fit["intercept"], c_per_10pp_canopy=fit["slope"] * 10, lo=fit["lo"] * 10, hi=fit["hi"] * 10, r2=fit["r2"],
                        no_effect_at_canopy_pct=fit["zero_at"]),
        break_even_canopy_share=BREAK_EVEN, cool_canopy_share=COOL, crown=CROWN, residents_within_m=NEAR_M,
        green_spaces=int(len(t)), area_ha=float(t["area_ha"].sum()), named=int(t["name"].notna().sum()),
        under_break_even=dict(green_spaces=int(below.sum()), share_of_green_spaces=float(below.mean()),
                              area_ha=float(t.loc[below, "area_ha"].sum()), share_of_area=float(t.loc[below, "area_ha"].sum() / t["area_ha"].sum())),
        at_cool_rule=dict(green_spaces=int((t["canopy_share"] >= COOL).sum()), share_of_area=float(t.loc[t["canopy_share"] >= COOL, "area_ha"].sum() / t["area_ha"].sum())),
        trees_to_45pct_canopy=int(t["trees_to_45pct_canopy"].sum()), trees_to_75pct_canopy=int(t["trees_to_75pct_canopy"].sum()),
        by_class=cls.to_dict("records"),
        landsat_c_per_10pp_canopy=dict(n=own["n"], value=own["slope"] * 10, lo=own["lo"] * 10, hi=own["hi"] * 10, r2=own["r2"],
                                       note=f"green spaces of {THERMAL_MIN_HA:.0f} ha or more"),
        districts=dict(norm_m2_per_resident=NORM_M2, walk_m=WALK_M, park_min_ha=PARK_MIN_HA, table=d.to_dict("records"), rank_against_walking_access=rank,
                       meet_norm_on_paper_but_under_10pct_can_walk=paper_only["district"].tolist()),
        limitations=[
            "Parks and gardens come from OpenStreetMap; courtyards and unmapped squares are missing, so counts are lower bounds.",
            "The field line comes from 30 sites measured in one summer against a weather forecast; applied to other parks it is an estimate.",
            "Canopy in the paper is outlined by hand on imagery; ours comes from a 1 m canopy-height map. The two are close but not identical.",
            f"Green spaces under {THERMAL_MIN_HA:.0f} ha are smaller than a Landsat thermal pixel: they have a modelled 10 m value only.",
            "Trees are counted with one crown size and the whole area of the site, ponds and paths included.",
        ])
    (TABLES / "green_spaces_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    # ---- report ------------------------------------------------------------------------------------------
    u, top = summary["under_break_even"], t[below].head(15)
    L = ["# Green spaces: enough canopy to be cool, and who can walk to one", "", "Generated by `python -m uhi.s12c_green_spaces`.", "",
         "## 1. Parks and gardens against the field-measured canopy rule", "",
         f"In summer 2022 the air in the shade of 30 Tashkent green spaces was {abs(fit['slope'] * 10):.2f} deg C cooler for every 10 points of tree "
         f"canopy ({fit['lo'] * 10:.2f} to {fit['hi'] * 10:.2f}, r2 = {fit['r2']:.2f}); below about {fit['zero_at']:.0f} % canopy a site was warmer than the "
         f"forecast of the day, and the authors recommend more than {COOL:.0%}. We apply both limits to the {len(t):,} parks and gardens of "
         f"OpenStreetMap of {MIN_HA} ha or more ({t['area_ha'].sum():,.0f} ha).", "",
         md_table(cls[["canopy_class", "green_spaces", "area_ha", "area_share", "mean_canopy_share", "mean_shade_13", "mean_landsat_anomaly_c",
                       "mean_street_level_anomaly_c", "mean_field_rule_air_contrast_c", "trees_to_45pct_canopy", "trees_to_75pct_canopy"]]), "",
         f"{u['green_spaces']:,} of {len(t):,} green spaces ({u['share_of_green_spaces']:.0%}), holding {u['share_of_area']:.0%} of the park area, have less than "
         f"{BREAK_EVEN:.0%} canopy; {summary['at_cool_rule']['green_spaces']} reach {COOL:.0%}. Bringing every one to {BREAK_EVEN:.0%} takes about "
         f"{summary['trees_to_45pct_canopy']:,} trees ({CROWN}); to {COOL:.0%}, {summary['trees_to_75pct_canopy']:,}.", "",
         f"Our own satellite data show the same gradient: among the {own['n']} green spaces of {THERMAL_MIN_HA:.0f} ha or more the Landsat surface is "
         f"{abs(own['slope'] * 10):.2f} deg C cooler per 10 points of canopy ({own['lo'] * 10:.2f} to {own['hi'] * 10:.2f}).", "",
         f"### The {len(top)} green spaces under {BREAK_EVEN:.0%} canopy with the most residents within {NEAR_M} m", "",
         md_table(top[["rank", "name", "district", "area_ha", "canopy_share", "shade_13", "street_level_anomaly_c", "field_rule_air_contrast_c",
                       "trees_to_45pct_canopy", "residents_300m", "replant_score"]].fillna({"name": "(unnamed)"})), "",
         "`field_rule_air_contrast_c`: what the field line predicts for the air in the shade of the site at midday, against the forecast of the day.", "",
         "## 2. Green space per resident against walking access", "",
         f"The planning norm cited in Fayzullaev (2024) is {NORM_M2:.0f} m2 of green space per resident. `published_green_m2_per_resident_2022` is the "
         f"thesis figure; `residents_within_walk_of_park_share` is the share of residents with a park of {PARK_MIN_HA:.0f} ha or more within {WALK_M} m "
         "along the street network (step 12b).", "",
         md_table(d), "",
         f"Rank correlation of walking access with green space per resident: published figure rho = {rank['published_green_m2_per_resident_2022']['rho']:+.2f}, "
         f"our canopy per resident rho = {rank['canopy_m2_per_resident']['rho']:+.2f}, mapped park area per resident rho = "
         f"{rank['park_m2_per_resident']['rho']:+.2f}. "
         + (f"Districts that meet the norm on paper while fewer than 10 % of residents can walk to a park: {', '.join(paper_only['district'])}."
            if len(paper_only) else "No district meets the norm on paper with fewer than 10 % of residents able to walk to a park."), "",
         "## Limitations", ""] + [f"- {x}" for x in summary["limitations"]]
    (REPORTS / "green_spaces_report.md").write_text("\n".join(L), encoding="utf-8")
    log(f"report: {REPORTS / 'green_spaces_report.md'}")


if __name__ == "__main__":
    main()
