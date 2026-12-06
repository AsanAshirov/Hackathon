"""Step 8b - three levers side by side: trees, light roofs, removing asphalt.

Step 8 asks "what if tree canopy were higher?". Trees need room and water, and in a dry city the literature
(Guo et al., Science Advances) expects reflective surfaces to do better than greening where water is short.
This step puts three levers on the same scale, with numbers measured in Tashkent:

  trees          +10 points of canopy where it physically fits (same rule as step 8)
  light roofs    half of the roof area brought to an albedo of 0.55 (an aged white coating)
  less asphalt   a quarter of the sealed ground that is neither building nor road turned into low vegetation

The size of each effect comes from one regression inside 3 km blocks (block fixed effects, standard errors
clustered by block) of the mean LST anomaly on canopy, buildings, roads, other sealed ground, bare ground, water,
albedo and industrial land. The roof estimate uses the albedo slope of built-up cells and is bracketed by an
energy-balance estimate that does not depend on the satellite at all.

    python -m uhi.s08b_levers

What the numbers are: associations across the city for the late-morning SURFACE temperature. They are not a
forecast, the three effects are added (no interaction is modelled), and bright metal roofs read colder from
space than they are (low emissivity), which flatters the statistical roof estimate.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config as C
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS, write_raster
from .s05_features import TABLE, cell
from .s06_model import TARGET, to_raster

REPORTS = C.OUT / "reports"
COLS = ["canopy_frac", "bldg_frac", "road_frac", "sealed_other", "wc_bare", "water_frac", "albedo", "industrial_frac"]
CANOPY_GAIN = 0.10  # trees: points of canopy added where it fits
ROOF_SHARE, ROOF_ALBEDO = 0.50, 0.55  # light roofs: share of the roof area treated, albedo after treatment
DEPAVE_SHARE = 0.25  # less asphalt: share of the other sealed ground turned into low vegetation
BUILT = 0.30  # a cell counts as built-up from this building share
K_DOWN_W_M2 = 850.0  # clear-sky solar irradiance at the Landsat overpass (about 11:04, sun 61 degrees high)
H_W_M2K = (18.0, 22.0, 25.0)  # combined convective and radiative heat transfer of a roof: low, central, high
MIN_EFFECT_C = 0.1  # below this no lever is named for a cell
LEVERS = ["trees", "light roofs", "less asphalt"]


def md_table(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:,.2f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


def within(df: pd.DataFrame, y: str, cols: list[str]):
    """Regression with 3 km block fixed effects (every variable demeaned inside its block), clustered by block."""
    d = df[[y, "block_id"] + cols].dropna()
    w = d[[y] + cols] - d.groupby("block_id")[[y] + cols].transform("mean")
    keep = [k for k in cols if w[k].std() > 1e-9]  # a class that is absent from the subset cannot be estimated
    return sm.OLS(w[y], w[keep]).fit(cov_type="cluster", cov_kwds={"groups": d["block_id"]})


def coef(m, name: str, scale: float = 1.0) -> dict:
    lo, hi = sorted(float(v) * scale for v in m.conf_int().loc[name])
    return dict(value=float(m.params[name]) * scale, lo=lo, hi=hi)


def contrast(m, plus: str, minus: str) -> dict:
    """Difference of two coefficients with its 95 % interval."""
    names = list(m.params.index)
    r = np.zeros(len(names))
    r[names.index(plus)], r[names.index(minus)] = 1, -1
    t = m.t_test(r)
    lo, hi = np.ravel(t.conf_int())
    return dict(value=float(np.ravel(t.effect)[0]), lo=float(lo), hi=float(hi))


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TABLE)
    df["sealed_other"] = (df["wc_built"] - df["bldg_frac"] - df["road_frac"]).clip(0, 1)
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    r, c = df["row"].to_numpy(), df["col"].to_numpy()
    hot = (df["hotspot_share"] >= 0.5).to_numpy()
    built = (df["bldg_frac"] >= BUILT).to_numpy()

    # ---- how large is each effect -------------------------------------------------------------------------
    m_all = within(df, TARGET, COLS)
    m_built = within(df[built], TARGET, COLS)
    m_open = within(df[df["bldg_frac"] < 0.10], TARGET, COLS)
    b_canopy = coef(m_all, "canopy_frac")  # deg C per unit of canopy share
    b_sealed = coef(m_all, "sealed_other")  # sealed ground against the omitted class, which is mostly low vegetation
    b_bare_vs_sealed = contrast(m_all, "wc_bare", "sealed_other")
    b_alb_built = coef(m_built, "albedo")  # deg C per unit of albedo, built-up cells
    b_alb_all = coef(m_all, "albedo")
    b_alb_open = coef(m_open, "albedo")
    roof_albedo = float(np.average(df.loc[df["bldg_frac"] >= 0.6, "albedo"], weights=df.loc[df["bldg_frac"] >= 0.6, "bldg_frac"]))
    d_alb_roof = ROOF_ALBEDO - roof_albedo
    physical = {k: -K_DOWN_W_M2 / h for k, h in zip(("lo", "value", "hi"), H_W_M2K)}  # deg C per unit of albedo, the roof itself

    per_m2 = pd.DataFrame([
        dict(lever="trees", change="bare or sealed ground under a tree crown", source="regression, all cells",
             effect_c=b_canopy["value"], lo_c=b_canopy["lo"], hi_c=b_canopy["hi"]),
        dict(lever="light roofs", change=f"roof albedo {roof_albedo:.2f} -> {ROOF_ALBEDO:.2f}", source="regression, built-up cells",
             effect_c=b_alb_built["value"] * d_alb_roof, lo_c=b_alb_built["lo"] * d_alb_roof, hi_c=b_alb_built["hi"] * d_alb_roof),
        dict(lever="light roofs", change=f"roof albedo {roof_albedo:.2f} -> {ROOF_ALBEDO:.2f}", source="regression, all cells",
             effect_c=b_alb_all["value"] * d_alb_roof, lo_c=b_alb_all["lo"] * d_alb_roof, hi_c=b_alb_all["hi"] * d_alb_roof),
        dict(lever="light roofs", change=f"roof albedo {roof_albedo:.2f} -> {ROOF_ALBEDO:.2f}", source="energy balance of the roof",
             effect_c=physical["value"] * d_alb_roof, lo_c=physical["lo"] * d_alb_roof, hi_c=physical["hi"] * d_alb_roof),
        dict(lever="less asphalt", change="sealed ground -> low vegetation", source="regression, all cells",
             effect_c=-b_sealed["value"], lo_c=-b_sealed["hi"], hi_c=-b_sealed["lo"]),
        dict(lever="less asphalt", change="sealed ground -> bare soil", source="regression, all cells",
             effect_c=b_bare_vs_sealed["value"], lo_c=b_bare_vs_sealed["lo"], hi_c=b_bare_vs_sealed["hi"]),
    ])
    per_m2.to_csv(TABLES / "levers_per_m2.csv", index=False)
    print(per_m2.round(2).to_string(index=False))

    # ---- the scenario, cell by cell -----------------------------------------------------------------------
    canopy30 = load_layer("canopy_frac")
    plantable30 = np.clip(1 - load_layer("bldg_frac") - load_layer("water_frac"), 0, 1)
    new30 = np.minimum(canopy30 + CANOPY_GAIN, np.maximum(canopy30, plantable30))
    d_canopy = np.clip(cell(new30)[r, c] - df["canopy_frac"].to_numpy(), 0, None)
    cell_roof_albedo = np.where(built, df["albedo"].to_numpy(), roof_albedo)  # the cell's own albedo where roofs dominate it
    d_albedo = ROOF_SHARE * df["bldg_frac"].to_numpy() * np.clip(ROOF_ALBEDO - cell_roof_albedo, 0, None)
    d_sealed = DEPAVE_SHARE * df["sealed_other"].to_numpy()
    amount = {"trees": d_canopy, "light roofs": d_albedo, "less asphalt": d_sealed}
    slope = {"trees": b_canopy, "light roofs": b_alb_built, "less asphalt": {k: -b_sealed[j] for k, j in (("value", "value"), ("lo", "hi"), ("hi", "lo"))}}
    delta = {k: {q: slope[k][q] * amount[k] for q in ("value", "lo", "hi")} for k in LEVERS}
    delta["all three"] = {q: sum(delta[k][q] for k in LEVERS) for q in ("value", "lo", "hi")}
    treated_ha = {"trees": d_canopy * 0.81, "light roofs": ROOF_SHARE * df["bldg_frac"].to_numpy() * 0.81, "less asphalt": d_sealed * 0.81}

    rows = []
    scopes = [("city", np.ones(len(df), bool)), ("persistent hotspots", hot)] + [(dnames[i], (df["district_id"] == i).to_numpy()) for i in sorted(dnames)]
    for scope, sel in scopes:
        for k in LEVERS + ["all three"]:
            rows.append(dict(scope=scope, lever=k, delta_lst_c=float(delta[k]["value"][sel].mean()), lo_c=float(delta[k]["lo"][sel].mean()),
                             hi_c=float(delta[k]["hi"][sel].mean()),
                             treated_ha=float(treated_ha[k][sel].sum()) if k in treated_ha else float(sum(treated_ha[j][sel].sum() for j in LEVERS)),
                             cells_cooled_by_half_a_degree_share=float((delta[k]["value"][sel] <= -0.5).mean())))
    scen = pd.DataFrame(rows)
    scen.to_csv(TABLES / "levers_scenario.csv", index=False)
    print(scen[scen["scope"].isin(["city", "persistent hotspots"])].round(3).to_string(index=False))

    # which lever does most in each cell, and where trees have no room
    stack = np.stack([delta[k]["value"] for k in LEVERS])
    best = np.where(stack.min(0) <= -MIN_EFFECT_C, stack.argmin(0) + 1, 0)
    no_room = d_canopy < 0.05  # less than 5 points of canopy fit
    best_tbl = pd.DataFrame([dict(scope=scope, **{f"best_{k.replace(' ', '_')}_share": float((best[sel] == i + 1).mean()) for i, k in enumerate(LEVERS)},
                                  no_lever_share=float((best[sel] == 0).mean()), no_room_for_trees_share=float(no_room[sel].mean()))
                             for scope, sel in scopes])
    best_tbl.to_csv(TABLES / "levers_best.csv", index=False)
    print(best_tbl.head(2).round(3).to_string(index=False))
    write_raster("lever_package_delta_c", to_raster(df, delta["all three"]["value"]),
                 desc="Association-based change of the LST anomaly for trees + light roofs + less asphalt, deg C")
    write_raster("lever_best", to_raster(df, best.astype("float32")),
                 desc="Lever with the largest effect in the cell: 1 trees, 2 light roofs, 3 less asphalt, 0 none above 0.1 deg C")

    # ---- do the dry-city caveats show up in Tashkent? -----------------------------------------------------
    q = df["dist_water_m"].quantile([0, 1 / 3, 2 / 3, 1]).to_numpy()
    by_water = []
    for i, label in enumerate(("nearest third", "middle third", "farthest third")):
        sel = (df["dist_water_m"] >= q[i]) & (df["dist_water_m"] <= q[i + 1])
        cc = coef(within(df[sel], TARGET, COLS), "canopy_frac", 0.1)
        by_water.append(dict(distance_to_water=label, from_m=float(q[i]), to_m=float(q[i + 1]), canopy_c_per_10pp=cc["value"], lo=cc["lo"], hi=cc["hi"],
                             ndvi_per_unit_canopy=float(np.polyfit(df.loc[sel, "canopy_frac"], df.loc[sel, "ndvi"], 1)[0])))
    by_scene = []
    for col in [x for x in df.columns if x.startswith("dT_2")]:
        ok = df[col].notna() & df["lst_" + col[3:]].notna()
        m = within(df[ok], col, COLS)
        by_scene.append(dict(scene=col[3:], city_median_lst_c=float(df.loc[ok, "lst_" + col[3:]].median()),
                             canopy_c_per_10pp=float(m.params["canopy_frac"]) / 10, albedo_c_per_0_1=float(m.params["albedo"]) / 10,
                             sealed_c=float(m.params["sealed_other"])))
    by_scene = pd.DataFrame(by_scene).sort_values("city_median_lst_c")
    pd.DataFrame(by_water).to_csv(TABLES / "levers_canopy_by_water.csv", index=False)
    by_scene.to_csv(TABLES / "levers_by_scene.csv", index=False)
    r_hot = float(np.corrcoef(by_scene["city_median_lst_c"], by_scene["canopy_c_per_10pp"])[0, 1])

    city = scen[scen["scope"] == "city"].set_index("lever")
    hs = scen[scen["scope"] == "persistent hotspots"].set_index("lever")
    step8 = pd.read_csv(TABLES / "scenario_canopy.csv")
    step8 = step8[(step8["scope"] == "city") & (step8["delta_canopy_pp"] == int(CANOPY_GAIN * 100))].set_index("variant")["delta_lst_c"].to_dict()
    summary = dict(
        label="association across the city for late-morning land surface temperature; not a forecast",
        definitions={"trees": f"+{CANOPY_GAIN * 100:.0f} points of canopy where it fits",
                     "light roofs": f"{ROOF_SHARE:.0%} of the roof area to albedo {ROOF_ALBEDO}",
                     "less asphalt": f"{DEPAVE_SHARE:.0%} of the sealed ground that is neither building nor road to low vegetation"},
        regression=dict(cells=int(m_all.nobs), r2_within=float(m_all.rsquared), fixed_effects="3 km blocks", se="clustered by block",
                        coefficients={k: coef(m_all, k) for k in COLS}),
        albedo_slope_c_per_0_1=dict(built_up_cells=coef(m_built, "albedo", 0.1), all_cells=coef(m_all, "albedo", 0.1),
                                    cells_with_few_buildings=coef(m_open, "albedo", 0.1),
                                    energy_balance_of_a_roof={k: v / 10 for k, v in physical.items()}),
        roof_albedo_now=roof_albedo, per_m2=per_m2.to_dict("records"),
        city={k: dict(delta_lst_c=float(city.loc[k, "delta_lst_c"]), lo_c=float(city.loc[k, "lo_c"]), hi_c=float(city.loc[k, "hi_c"]),
                      treated_ha=float(city.loc[k, "treated_ha"])) for k in LEVERS + ["all three"]},
        hotspots={k: dict(delta_lst_c=float(hs.loc[k, "delta_lst_c"]), lo_c=float(hs.loc[k, "lo_c"]), hi_c=float(hs.loc[k, "hi_c"]),
                          treated_ha=float(hs.loc[k, "treated_ha"])) for k in LEVERS + ["all three"]},
        light_roofs_city_energy_balance_c=float((physical["value"] * d_albedo).mean()),
        trees_city_step8_model_c=step8,
        best_lever=best_tbl.set_index("scope").loc[["city", "persistent hotspots"]].to_dict("index"),
        canopy_by_distance_to_water=by_water,
        canopy_slope_vs_scene_heat=dict(scenes=len(by_scene), r=r_hot, coolest_scene=by_scene.iloc[0].to_dict(), hottest_scene=by_scene.iloc[-1].to_dict()),
        limitations=[
            "Cross-sectional associations: places with more canopy or brighter roofs differ in other ways too.",
            "Surface temperature at about 11:04; air temperature and the evening respond less.",
            "Bright metal roofs have a low emissivity and read colder from space than they are, so the regression may overstate "
            "light roofs; the energy-balance estimate does not have this problem.",
            "Low vegetation cools only while it is watered; unwatered ground behaves like bare soil, which is hotter than asphalt here.",
            "Effects are added; shading of roofs by trees and other interactions are not modelled.",
        ])
    (TABLES / "levers_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    show = scen[scen["scope"].isin(["city", "persistent hotspots"])][["scope", "lever", "treated_ha", "delta_lst_c", "lo_c", "hi_c", "cells_cooled_by_half_a_degree_share"]]
    L = ["# Three levers side by side", "", "Generated by `python -m uhi.s08b_levers`. " + summary["label"] + ".", "",
         "## What treating one square metre does", "",
         "Change of the surface temperature of the treated square metre, deg C (95 % interval).", "", md_table(per_m2), "",
         "## The scenario", "", *[f"- **{k}**: {v}" for k, v in summary["definitions"].items()], "", md_table(show), "",
         f"Energy-balance estimate for the light roofs, city mean: {summary['light_roofs_city_energy_balance_c']:+.2f} deg C. "
         f"Step 8 model for the same trees: {', '.join(f'{k} {v:+.2f}' for k, v in step8.items())} deg C.", "",
         "## Which lever does most, cell by cell", "", md_table(best_tbl), "",
         "## Do the dry-city caveats show up here?", "",
         "Canopy slope by distance to open water (canals, rivers):", "", md_table(pd.DataFrame(by_water)), "",
         f"Canopy and albedo slopes scene by scene (r between the scene's median LST and the canopy slope: {r_hot:+.2f}):", "",
         md_table(by_scene), "", "## Limitations", "", *[f"- {x}" for x in summary["limitations"]]]
    (REPORTS / "levers_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"report: {REPORTS / 'levers_report.md'}")


if __name__ == "__main__":
    main()
