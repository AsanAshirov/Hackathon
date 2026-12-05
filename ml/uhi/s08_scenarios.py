"""Step 8 - "what if tree canopy were higher?" - a model-implied association, not a forecast.

For +5, +10 and +20 percentage points of tree canopy the script

  1. adds canopy at 30 m only where it physically fits (not on buildings or water),
  2. recomputes the canopy features of each 90 m cell and of its 150 / 250 / 500 m context,
  3. optionally moves the co-varying spectral features (NDVI, BSI, albedo, NDBI, tree-cover
     share, canopy height) by the slope observed across the city ("matched response"),
  4. clips every changed feature to the range the model has seen (1st-99th percentile),
  5. re-predicts with the full model and with five spatial-fold models (spread = uncertainty).

Two variants bracket the answer: "canopy only" (lower bound: greenness indices unchanged)
and "matched response". A model-free estimate is given next to them: the within-3-km-block
regression slope of the LST anomaly on canopy share, controlling for buildings, roads and
industrial land.

Caveats that must travel with every number: daytime (~11:04 local) SURFACE temperature,
cross-sectional association, no irrigation or species effects, single cells are within model error.
"""
from __future__ import annotations

import json

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold

from . import config as C
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS, write_raster
from .s05_features import CONTEXT, SPECTRAL, STATIC, TABLE, WINDOWS, cell, focal_mean
from .s06_model import LGB_PARAMS, TARGET, to_raster

DELTAS = [0.05, 0.10, 0.20]
RESPONSE = ["ndvi", "bsi", "albedo", "ndbi", "wc_tree", "canopy_height_m"]
CROWN_M2 = 50.0  # assumed crown area of one established street tree (8 m crown diameter)


def main() -> None:
    df = pd.read_parquet(TABLE)
    feats = STATIC + SPECTRAL + [f"{k}_{t}" for k in CONTEXT for t in WINDOWS]
    X0 = df[feats].copy()
    y = df[TARGET].to_numpy()
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    lo, hi = X0.quantile(0.01), X0.quantile(0.99)

    models = [lgb.LGBMRegressor(**LGB_PARAMS).fit(X0.to_numpy(), y)]
    for tr, _ in GroupKFold(5).split(X0, groups=df["block_id"]):
        models.append(lgb.LGBMRegressor(**LGB_PARAMS).fit(X0.to_numpy()[tr], y[tr]))
    base_pred = np.stack([m.predict(X0.to_numpy()) for m in models])

    # cross-sectional slopes of the co-varying features on canopy share (per unit of canopy share)
    slopes = {f: float(np.polyfit(df["canopy_frac"], df[f], 1)[0]) for f in RESPONSE}

    # model-free check: within-block slope with controls
    # (block fixed effects = demeaning every variable within its 3 km block)
    cols = [TARGET, "canopy_frac", "bldg_frac", "road_frac", "industrial_frac"]
    within = df[cols] - df.groupby("block_id")[cols].transform("mean")
    fe = sm.OLS(within[TARGET], within[cols[1:]]).fit(cov_type="cluster", cov_kwds={"groups": df["block_id"]})
    slope_fe = float(fe.params["canopy_frac"])
    ci_fe = [float(v) for v in fe.conf_int().loc["canopy_frac"]]

    canopy30 = load_layer("canopy_frac")
    plantable30 = np.clip(1 - load_layer("bldg_frac") - load_layer("water_frac"), 0, 1)
    r, c = df["row"].to_numpy(), df["col"].to_numpy()
    rows, curves = [], {}
    hot = (df["hotspot_share"] >= 0.5).to_numpy()
    for delta in DELTAS:
        new30 = np.minimum(canopy30 + delta, np.maximum(canopy30, plantable30))
        added = {"canopy_frac": cell(new30)[r, c] - df["canopy_frac"].to_numpy()}
        for tag, size in WINDOWS.items():
            added[f"canopy_frac_{tag}"] = cell(focal_mean(new30, size))[r, c] - df[f"canopy_frac_{tag}"].to_numpy()
        for variant in ("canopy only", "matched response"):
            X = X0.copy()
            for k, dv in added.items():
                X[k] = X[k] + dv
            if variant == "matched response":
                for f in RESPONSE:
                    X[f] = X[f] + slopes[f] * added["canopy_frac"]
                    for tag in WINDOWS:
                        if f"{f}_{tag}" in X:
                            X[f"{f}_{tag}"] = X[f"{f}_{tag}"] + slopes[f] * added[f"canopy_frac_{tag}"]
            # cells that the scenario (not the baseline) pushes outside the range seen in training
            clipped = float((((X > hi) & ~(X0 > hi)) | ((X < lo) & ~(X0 < lo))).any(axis=1).mean())
            X = X.clip(lower=lo, upper=hi, axis=1)
            d_pred = np.stack([m.predict(X.to_numpy()) for m in models]) - base_pred
            # the baseline itself contains values outside the clip range; remove that artefact
            d_pred -= np.stack([m.predict(X0.clip(lower=lo, upper=hi, axis=1).to_numpy()) for m in models]) - base_pred
            mean_cell = d_pred[0]
            for scope, sel in [("city", np.ones(len(df), bool)), ("persistent hotspots", hot)] + \
                              [(dnames[i], (df["district_id"] == i).to_numpy()) for i in sorted(dnames)]:
                per_model = d_pred[:, sel].mean(1)
                added_ha = float(added["canopy_frac"][sel].sum() * 0.81)
                rows.append(dict(
                    scope=scope, delta_canopy_pp=int(delta * 100), variant=variant,
                    realised_canopy_gain_pp=float(added["canopy_frac"][sel].mean() * 100),
                    delta_lst_c=float(per_model[0]), delta_lst_fold_min_c=float(per_model[1:].min()),
                    delta_lst_fold_max_c=float(per_model[1:].max()),
                    delta_lst_per_10pp_c=float(per_model[0] / max(added["canopy_frac"][sel].mean() * 10, 1e-9)),
                    canopy_added_ha=added_ha, trees_equivalent=int(added_ha * 1e4 / CROWN_M2),
                    cells_pushed_out_of_range_share=clipped))
            if variant == "matched response":
                write_raster(f"scenario_canopy_plus{int(delta * 100)}_delta_c", to_raster(df, mean_cell),
                             desc=f"Model-implied change of the LST anomaly for +{int(delta * 100)} pp tree canopy, deg C")
    tbl = pd.DataFrame(rows)
    tbl.to_csv(TABLES / "scenario_canopy.csv", index=False)
    for scope, g in tbl[tbl.variant == "matched response"].groupby("scope"):
        curves[scope] = g[["delta_canopy_pp", "realised_canopy_gain_pp", "delta_lst_c", "delta_lst_fold_min_c",
                           "delta_lst_fold_max_c", "trees_equivalent"]].round(3).to_dict("records")
    cv_rmse = json.loads((TABLES / "model_summary.json").read_text())["cv"]["spatial blocks 3 km (5-fold)"]["rmse"]
    summary = dict(
        label="model-implied association for late-morning land surface temperature; not a forecast",
        deltas_pp=[int(d * 100) for d in DELTAS], crown_area_m2_per_tree_assumed=CROWN_M2,
        matched_response_slopes_per_unit_canopy=slopes,
        within_block_regression=dict(slope_c_per_10pp=slope_fe / 10, ci95_c_per_10pp=[v / 10 for v in ci_fe],
                                     controls=["bldg_frac", "road_frac", "industrial_frac", "3 km block fixed effects"],
                                     se="clustered by block"),
        model_rmse_spatial_cv_c=cv_rmse,
        literature_benchmark="about -0.25 C daytime LST per +10 pp tree cover on average across 229 cities, weaker in arid zones (Yu et al. 2025, abstract level)",
        curves=curves,
    )
    (TABLES / "scenario_canopy.json").write_text(json.dumps(summary, indent=1, default=float))
    show = tbl[tbl.scope.isin(["city", "persistent hotspots"])]
    print(show[["scope", "delta_canopy_pp", "variant", "realised_canopy_gain_pp", "delta_lst_c", "delta_lst_fold_min_c",
                "delta_lst_fold_max_c", "delta_lst_per_10pp_c", "trees_equivalent", "cells_pushed_out_of_range_share"]].round(3).to_string(index=False))
    print(f"\nwithin-block regression: {slope_fe / 10:.3f} C per +10 pp canopy (95 % CI {ci_fe[0] / 10:.3f} .. {ci_fe[1] / 10:.3f})")
    d10 = tbl[(tbl.delta_canopy_pp == 10) & (tbl.variant == "matched response") & ~tbl.scope.isin(["city", "persistent hotspots"])]
    print(d10[["scope", "realised_canopy_gain_pp", "delta_lst_c", "trees_equivalent"]].round(3).sort_values("delta_lst_c").to_string(index=False))


if __name__ == "__main__":
    main()
