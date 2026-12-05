"""Step 18 - do street-canyon geometry and shadows improve the drivers model? (experiment)

The published model (step 6) explains the 90 m LST anomaly with 24 factors and their
neighbourhood means (spatial-block CV R2 0.87). Two kinds of factor suggested by the
literature are missing from it:

  * sky view factor (SVF): how much of the sky a point on the ground sees. Low SVF traps
    heat at night and shades streets by day; the Iberian study in our review found it
    matters mostly at night (remotesensing-17-01730), the Dalenberg thesis lists canyon
    geometry among the reasons LST and NDBI part ways.
  * cast shadow at the overpass: open ground that lies in a building's or a tree's shadow
    at 11:04 reads cool to the satellite whatever it is made of.

NDMI is not added: for Landsat 8/9 it is (B5 - B6) / (B5 + B6), exactly minus NDBI, which
the model already has. Several papers list both; they carry the same information.

Data: building heights (OSM tags, else GHSL 100 m, else a default by building type) and the
1 m canopy-height model, rasterised at 2.5 m and summarised at 10 m by step 12
(`s12_streets.structure`, cached). SVF is computed here at 10 m from building heights with
the horizon method: 16 azimuths, horizon searched to 100 m,
    SVF = 1 - mean_over_azimuths(sin^2(horizon angle)).

The experiment refits the same LightGBM with the same folds, with and without the new
factors, and reports R2 / RMSE under the three validation schemes and the new factors'
share of SHAP. The published model is not replaced by this step.

Outputs: tables/drivers_experiment.csv, tables/drivers_experiment.json, rasters/sky_view_factor.tif
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .grid import GRID
from .s04_hotspots import TABLES, write_raster
from .s05_features import TABLE, WINDOWS, cell, focal_mean
from .s06_model import LGB_PARAMS, SEED, TARGET, cross_validate, splits

N_AZ, MAX_DIST_M = 16, 100.0


def sky_view_factor(height: np.ndarray, res: float) -> np.ndarray:
    """Horizon-based SVF of every cell of a height raster (metres above ground)."""
    h = height.astype("float32")
    steps = int(MAX_DIST_M // res)
    acc = np.zeros_like(h)
    for k in range(N_AZ):
        az = 2 * np.pi * k / N_AZ
        best = np.zeros_like(h)  # tangent of the highest horizon angle seen so far
        for s in range(1, steps + 1):
            dy, dx = int(round(-np.cos(az) * s)), int(round(np.sin(az) * s))
            shifted = np.zeros_like(h)
            ys = slice(max(dy, 0), h.shape[0] + min(dy, 0))
            yd = slice(max(-dy, 0), h.shape[0] + min(-dy, 0))
            xs = slice(max(dx, 0), h.shape[1] + min(dx, 0))
            xd = slice(max(-dx, 0), h.shape[1] + min(-dx, 0))
            shifted[yd, xd] = h[ys, xs]
            dist = res * np.hypot(dx, dy)
            np.maximum(best, (shifted - h) / dist, out=best)
        acc += np.sin(np.arctan(best)) ** 2
    return (1 - acc / N_AZ).astype("float32")


def thirty(a10: np.ndarray) -> np.ndarray:
    """10 m layer -> 30 m grid (mean of 3 x 3)."""
    h, w = GRID.shape
    return a10[: h * 3, : w * 3].reshape(h, 3, w, 3).mean((1, 3)).astype("float32")


def main() -> None:
    from .s12_streets import structure
    st, _, _ = structure()
    bldg, bh = st["bldg"].astype("float32"), st["bldg_h"].astype("float32")
    with np.errstate(invalid="ignore", divide="ignore"):
        h10 = np.where(bldg >= 0.5, bh / np.maximum(bldg, 1e-6), 0.0)
    svf10 = sky_view_factor(h10, C.PIXEL / 3)
    open10 = (bldg < 0.5).astype("float32")
    svf30 = thirty(np.where(open10 > 0, svf10, 0)) / np.maximum(thirty(open10), 1e-6)
    svf30 = np.where(thirty(open10) > 0, svf30, np.nan).astype("float32")
    write_raster("sky_view_factor", svf30, desc="Sky view factor of open ground (buildings only), 30 m mean of 10 m")
    layers = {"svf": svf30, "shadow_overpass": thirty(np.nan_to_num(st["shadow_overpass"]).astype("float32")),
              "shade_day": thirty(np.nan_to_num(st["shade_day"]).astype("float32"))}

    df = pd.read_parquet(TABLE)
    base_feats = (C.INTERIM / "grid90_features.txt").read_text().split()
    r, c = df["row"].to_numpy(), df["col"].to_numpy()
    new = []
    for k, a in layers.items():
        df[k] = cell(a)[r, c]
        new.append(k)
        for tag, size in WINDOWS.items():
            if tag == "r150":
                df[f"{k}_{tag}"] = cell(focal_mean(a, size))[r, c]
                new.append(f"{k}_{tag}")
    df[new] = df[new].fillna(df[new].median())
    y = df[TARGET].to_numpy()
    folds = splits(df)
    variants = {"published (24 factors + context)": base_feats,
                "+ sky view factor": base_feats + [f for f in new if f.startswith("svf")],
                "+ shadows at overpass and day shade": base_feats + [f for f in new if not f.startswith("svf")],
                "+ all three": base_feats + new}
    rows = []
    for vname, feats in variants.items():
        X = df[feats].to_numpy()
        for sname, fl in folds.items():
            _, m = cross_validate(lambda: lgb.LGBMRegressor(**LGB_PARAMS), X, y, fl)
            rows.append(dict(variant=vname, validation=sname, n_features=len(feats), **{k: m[k] for k in ("r2", "rmse", "mae", "r2_fold_sd")}))
            print(f"  {vname:40s} {sname:30s} R2 {m['r2']:.3f}  RMSE {m['rmse']:.3f}", flush=True)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(TABLES / "drivers_experiment.csv", index=False)

    full = lgb.LGBMRegressor(**LGB_PARAMS).fit(df[base_feats + new].to_numpy(), y)
    contrib = full.predict(df[base_feats + new].to_numpy(), pred_contrib=True)[:, :-1]
    share = np.abs(contrib).mean(0) / np.abs(contrib).mean(0).sum()
    imp = pd.Series(share, index=base_feats + new).sort_values(ascending=False)
    corr = {k: float(np.corrcoef(df[k], df[TARGET])[0, 1]) for k in new}
    piv = tbl.pivot(index="variant", columns="validation", values="r2")
    summary = dict(
        r2=piv.round(4).to_dict(), rmse=tbl.pivot(index="variant", columns="validation", values="rmse").round(4).to_dict(),
        shap_share_new_factors=imp[new].round(4).to_dict(), shap_rank_new_factors={k: int(imp.index.get_loc(k)) + 1 for k in new},
        correlation_with_anomaly=corr,
        ndmi_note="NDMI = (B5-B6)/(B5+B6) = -NDBI for Landsat 8/9: no new information",
        seed=SEED,
    )
    (TABLES / "drivers_experiment.json").write_text(json.dumps(summary, indent=1, default=float))
    print(piv.round(3).to_string())
    print(imp[new].round(4).to_string())


if __name__ == "__main__":
    main()
