"""Step 16 - cool roofs and cool pavement next to trees: a second and third cooling lever.

The canopy what-if (step 8) answers one question. Planners in a dry city also need a
lever that does not need water. Brighter roofs and paving are that lever. The literature
gives the order of magnitude: Zhang et al. (2025, Earth's Future) model -0.68 deg C of
summer urban air temperature for high-albedo roofs over Central Asia; Mejia et al. (2026)
model -0.66 to -0.68 deg C of daily maximum air temperature for cool roofs, walls and paving
together in Phoenix and Las Vegas; Azmeer et al. (2026, KAUST, ENVI-met) find trees cool
the air by up to 3.72 deg C and cool paving by up to 1.53 deg C in an arid campus. This step sizes it for Tashkent's late-morning surface temperature,
in two independent ways.

A. Surface energy balance (physics, transparent)
       dT_surface = dA * K_down / H
   K_down  clear-sky shortwave at the overpass, from each scene's sun elevation
           (1361 W/m2 x 0.967 July Earth-Sun factor x clear-sky transmittance 0.75 x sin(elev))
   H       how strongly a surface sheds extra heat: longwave (~7 W/m2/K at 50 deg C) plus
           convection (8-18 W/m2/K for 1-4 m/s wind). Bracketed: 15 (calm) and 25 (windy).
   dA      the albedo gain, by surface:
             roofs     to 0.60 (aged white coating),  dA = clip(0.60 - A_pixel, 0, 0.45)
             paving    to 0.30 (light aggregate / coating), dA = clip(0.30 - A_pixel, 0, 0.20)
           A_pixel is the Landsat broadband albedo of the 30 m pixel (Liang 2001), averaged
           over the build scenes; already-bright pixels get little or nothing.
   The pixel change is the treated share of the pixel times the surface change (radiometric
   mixing, linear to first order). Heat carried to neighbouring pixels is ignored, so this
   is a near-field, lower-bound estimate for the pixel.

B. The validated statistical model (step 6), re-predicted with the higher albedo
   Same procedure as the canopy scenario: albedo of each 30 m pixel raised, cell and
   neighbourhood (150/250/500 m) albedo recomputed, five spatial-fold models give a spread,
   features clipped to the range seen in training. The model learned albedo from places
   that are bright for many reasons (bare soil is bright and hot), so it is a cross-check
   only, and it says so in the outputs.

C. Which lever per hotspot and per priority cell
   Trees (+10 pp canopy, step 8), cool roofs, cool paving: the expected change of each, and
   the largest one as the suggested first lever. Water need: trees need irrigation;
   roofs and paving do not (they carry a small winter heating penalty, Zhang et al. 2025).

Caveats travel with every number: daytime surface temperature, not air temperature; a
coated metal roof also emits more, which the satellite reads as warmer, so Landsat would
under-report the benefit of coating metal roofs (see step 15).
"""
from __future__ import annotations

import json

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from sklearn.model_selection import GroupKFold

from . import config as C
from .s01_landsat import load_scene_list
from .s03_layers import load as load_layer
from .s04_hotspots import EIGHT, RASTERS, TABLES, VECTORS, write_raster
from .s05_features import CONTEXT, SPECTRAL, STATIC, TABLE, WINDOWS, cell, focal_mean
from .s06_model import LGB_PARAMS, TARGET, to_raster
from .scene import load_scene

S0, EARTH_SUN_JULY, TAU_CLEAR = 1361.0, 0.967, 0.75
H_BRACKET = {"calm (H = 15 W/m2/K)": 15.0, "windy (H = 25 W/m2/K)": 25.0}
H_MAIN = 20.0
ROOF_TARGET, ROOF_MAX_GAIN = 0.60, 0.45
PAVE_TARGET, PAVE_MAX_GAIN = 0.30, 0.20


def read(name: str) -> np.ndarray:
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        return src.read(1).astype("float32")


def main() -> None:
    roles = load_scene_list()
    build = [s["id"] for s in roles if s["role"] != "holdout"]
    scenes = {i: load_scene(i) for i in build}
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        albedo30 = np.nanmean(np.stack([scenes[i].albedo for i in build]), 0)
    sun = np.array([float(scenes[i].meta["sun_elevation"]) for i in build])
    k_down = float(np.mean(S0 * EARTH_SUN_JULY * TAU_CLEAR * np.sin(np.radians(sun))))

    roof = np.nan_to_num(load_layer("bldg_frac"))
    road = np.nan_to_num(load_layer("road_frac"))
    canopy = np.nan_to_num(load_layer("canopy_frac"))
    road = np.clip(road - canopy, 0, None)  # paving under tree crowns is already shaded
    a = np.nan_to_num(albedo30, nan=ROOF_TARGET)
    dA_roof = np.clip(ROOF_TARGET - a, 0, ROOF_MAX_GAIN) * roof  # pixel-mean albedo gain
    dA_pave = np.clip(PAVE_TARGET - a, 0, PAVE_MAX_GAIN) * road

    lever_px = {"cool roofs": dA_roof, "cool paving": dA_pave, "cool roofs + paving": dA_roof + dA_pave}
    phys = {k: -v * k_down / H_MAIN for k, v in lever_px.items()}  # deg C at 30 m
    write_raster("cool_roofs_delta_c", phys["cool roofs"], desc="Energy-balance surface cooling, all roofs coated, deg C")
    write_raster("cool_paving_delta_c", phys["cool paving"], desc="Energy-balance surface cooling, paving brightened, deg C")

    # ---- B: statistical model re-predicted ------------------------------------------------
    df = pd.read_parquet(TABLE)
    feats = STATIC + SPECTRAL + [f"{k}_{t}" for k in CONTEXT for t in WINDOWS]
    X0 = df[feats].copy()
    y = df[TARGET].to_numpy()
    lo, hi = X0.quantile(0.01), X0.quantile(0.99)
    models = [lgb.LGBMRegressor(**LGB_PARAMS).fit(X0.to_numpy(), y)]
    for tr, _ in GroupKFold(5).split(X0, groups=df["block_id"]):
        models.append(lgb.LGBMRegressor(**LGB_PARAMS).fit(X0.to_numpy()[tr], y[tr]))
    Xc = X0.clip(lower=lo, upper=hi, axis=1)
    base = np.stack([m.predict(Xc.to_numpy()) for m in models])
    r, c = df["row"].to_numpy(), df["col"].to_numpy()
    model_cell = {}
    for name, dA in lever_px.items():
        X = X0.copy()
        new30 = albedo30 + dA
        X["albedo"] = cell(new30)[r, c]
        for tag, size in WINDOWS.items():
            X[f"albedo_{tag}"] = cell(focal_mean(new30, size))[r, c]
        X = X.clip(lower=lo, upper=hi, axis=1)
        model_cell[name] = np.stack([m.predict(X.to_numpy()) for m in models]) - base
    write_raster("cool_roofs_model_delta_c", to_raster(df, model_cell["cool roofs"][0]),
                 desc="Statistical-model change of the LST anomaly, all roofs coated, deg C (cross-check)")

    # ---- per scope: city, hotspots, districts --------------------------------------------
    district = load_layer("district_id").astype("uint8")
    city = district > 0
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    pers = read("persistent_hotspot") > 0
    trees10 = read("scenario_canopy_plus10_delta_c")
    hot90 = (df["hotspot_share"] >= 0.5).to_numpy()
    scopes = [("city", city, np.ones(len(df), bool)), ("persistent hotspots", pers & city, hot90)] + \
             [(dnames[d], district == d, (df["district_id"] == d).to_numpy()) for d in sorted(dnames)]
    sc_canopy = pd.read_csv(TABLES / "scenario_canopy.csv")
    sc_canopy = sc_canopy[(sc_canopy.delta_canopy_pp == 10) & (sc_canopy.variant == "matched response")].set_index("scope")
    rows = []
    for scope, sel30, sel90 in scopes:
        area_ha = float(sel30.sum() * 0.09)
        for name in lever_px:
            treated_ha = float(((roof if "roof" in name else 0) + (road if "paving" in name else 0))[sel30].sum() * 0.09)
            row = dict(scope=scope, lever=name, treated_ha=treated_ha, treated_pp_of_area=100 * treated_ha / area_ha,
                       mean_albedo_gain=float(lever_px[name][sel30].mean()),
                       delta_lst_energy_balance_c=float(phys[name][sel30].mean()))
            for hname, H in H_BRACKET.items():
                row[f"delta_lst_{hname.split()[0]}_c"] = float((-lever_px[name] * k_down / H)[sel30].mean())
            per_model = model_cell[name][:, sel90].mean(1)
            row.update(delta_lst_model_c=float(per_model[0]), delta_lst_model_fold_min_c=float(per_model[1:].min()),
                       delta_lst_model_fold_max_c=float(per_model[1:].max()))
            row["energy_balance_per_10pp_treated_c"] = row["delta_lst_energy_balance_c"] / max(row["treated_pp_of_area"] / 10, 1e-9)
            row["model_per_10pp_treated_c"] = row["delta_lst_model_c"] / max(row["treated_pp_of_area"] / 10, 1e-9)
            rows.append(row)
        gain = float(sc_canopy.loc[scope, "realised_canopy_gain_pp"]) if scope in sc_canopy.index else np.nan
        d_trees = float(np.nanmean(trees10[sel30]))
        rows.append(dict(scope=scope, lever="trees +10 pp canopy (step 8)", treated_ha=gain / 100 * area_ha,
                         treated_pp_of_area=gain, delta_lst_model_c=d_trees,
                         model_per_10pp_treated_c=d_trees / max(gain / 10, 1e-9)))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(TABLES / "cool_surfaces.csv", index=False)

    # ---- C: first lever per hotspot patch and per 300 m priority cell --------------------
    lab, n = ndimage.label(pers, structure=EIGHT)
    idx = np.arange(1, n + 1)
    mean_on = lambda arr: ndimage.mean(np.nan_to_num(arr), lab, idx)  # noqa: E731
    lv = pd.DataFrame({
        "patch": idx,
        "trees_10pp_c": mean_on(trees10), "cool_roofs_c": mean_on(phys["cool roofs"]),
        "cool_paving_c": mean_on(phys["cool paving"]),
        "roof_share": mean_on(roof), "road_share": mean_on(road), "canopy_share": mean_on(canopy),
        "construction_share": mean_on(load_layer("construction_frac")), "airfield_share": mean_on(load_layer("airfield_frac")),
        "area_ha": ndimage.sum(np.ones_like(lab), lab, idx) * 0.09,
    })
    lever_cols = {"trees_10pp_c": "trees", "cool_roofs_c": "cool roofs", "cool_paving_c": "cool paving"}
    lv["first_lever"] = lv[list(lever_cols)].idxmin(axis=1).map(lever_cols)
    lv.loc[lv["airfield_share"] >= 0.5, "first_lever"] = "none (airfield)"
    lv.loc[lv["construction_share"] >= 0.5, "first_lever"] = "planting rules for the construction site"
    lv.to_csv(TABLES / "hotspot_levers.csv", index=False)

    city_tbl = tbl[tbl.scope.isin(["city", "persistent hotspots"])]
    summary = dict(
        label="daytime (~11:04) land surface temperature; near-field estimate, not air temperature",
        k_down_w_m2=k_down, h_main_w_m2_k=H_MAIN, h_bracket=H_BRACKET,
        roof_target_albedo=ROOF_TARGET, paving_target_albedo=PAVE_TARGET,
        scopes=city_tbl.round(4).to_dict("records"),
        hotspot_first_lever_counts=lv["first_lever"].value_counts().to_dict(),
        hotspot_first_lever_area_ha=lv.groupby("first_lever")["area_ha"].sum().round(1).to_dict(),
        literature=[
            "Zhang et al. 2025 (Earth's Future): high-albedo roofs, Central Asia summer air temperature -0.68 C; winter heating penalty",
            "Mejia et al. 2026 (Environ. Res. Commun. 8, 011007): cool roofs, walls and paving, daily maximum air temperature -0.66 C (Phoenix) and -0.68 C (Las Vegas)",
            "Azmeer, Tahir & Al-Ghamdi 2026 (KAUST, ENVI-met): air temperature up to -3.72 C with trees, up to -1.53 C with cool paving",
        ],
        model_caveat=("The statistical model learned albedo from places that are bright for many reasons; "
                      "its numbers are a cross-check of sign and order of magnitude, not the estimate."),
    )
    (TABLES / "cool_surfaces.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"K_down at overpass {k_down:.0f} W/m2")
    print(city_tbl[["scope", "lever", "treated_ha", "treated_pp_of_area", "delta_lst_energy_balance_c", "delta_lst_model_c",
                    "energy_balance_per_10pp_treated_c", "model_per_10pp_treated_c"]].round(3).to_string(index=False))
    print(lv["first_lever"].value_counts().to_string())


if __name__ == "__main__":
    main()
