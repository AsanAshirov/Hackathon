"""Step 6 - how strongly is surface overheating associated with urban form?

Three levels, each answering a requirement of the brief:

  1. correlation   Pearson + Spearman of every factor with the LST anomaly, with
                   block-bootstrap confidence intervals (cells are spatially
                   autocorrelated, so naive p-values would all be ~0)
  2. regression    OLS with standardised coefficients and VIF
  3. explainable ML  LightGBM + TreeSHAP, contributions summed by physical group

Validation is reported under three cross-validation schemes side by side:
random 5-fold (optimistic, leaks through spatial autocorrelation), 3 km spatial
blocks, and leave-one-district-out. The gap between them is a result, not a flaw.
All statements are associations: the model is predictive, not causal.
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config as C
from .grid import GRID
from .s04_hotspots import TABLES, write_raster
from .s05_features import CONTEXT, SPECTRAL, STATIC, TABLE, WINDOWS, group_of

SEED = 42
TARGET = "dT_mean"
MODELS = C.OUT / "models"
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=40, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1)
OLS_FEATURES = ["ndvi", "ndbi", "bsi", "albedo", "canopy_frac", "bldg_frac", "road_frac", "industrial_frac",
                "ghsl_height_m", "dist_water_m", "dist_park_m", "elevation_m"]


# ----------------------------------------------------------------------------- pieces
def metrics(y, p) -> dict:
    return dict(r2=float(r2_score(y, p)), rmse=float(np.sqrt(mean_squared_error(y, p))),
                mae=float(mean_absolute_error(y, p)))


def splits(df: pd.DataFrame) -> dict:
    idx = np.arange(len(df))
    return {
        "random 5-fold": list(KFold(5, shuffle=True, random_state=SEED).split(idx)),
        "spatial blocks 3 km (5-fold)": list(GroupKFold(5).split(idx, groups=df["block_id"])),
        "leave-one-district-out": list(LeaveOneGroupOut().split(idx, groups=df["district_id"])),
    }


def cross_validate(make_model, X: np.ndarray, y: np.ndarray, folds) -> tuple[np.ndarray, dict]:
    oof = np.full(len(y), np.nan)
    per_fold = []
    for tr, te in folds:
        model = make_model().fit(X[tr], y[tr])
        oof[te] = model.predict(X[te])
        per_fold.append(metrics(y[te], oof[te]))
    out = metrics(y, oof)
    out["r2_fold_mean"] = float(np.mean([f["r2"] for f in per_fold]))
    out["r2_fold_sd"] = float(np.std([f["r2"] for f in per_fold]))
    out["rmse_fold_mean"] = float(np.mean([f["rmse"] for f in per_fold]))
    out["rmse_fold_sd"] = float(np.std([f["rmse"] for f in per_fold]))
    out["n_folds"] = len(folds)
    return oof, out


def block_bootstrap_ci(df: pd.DataFrame, x: str, y: str, n: int = 300) -> tuple[float, float]:
    """95 % CI of Spearman rho by resampling whole 3 km blocks (respects spatial dependence)."""
    rng = np.random.default_rng(SEED)
    groups = {k: g[[x, y]].to_numpy() for k, g in df.groupby("block_id")}
    keys = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys), replace=True)
        a = np.concatenate([groups[keys[i]] for i in pick])
        vals.append(stats.spearmanr(a[:, 0], a[:, 1]).statistic)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def morans_i(df: pd.DataFrame, values: np.ndarray, n_perm: int = 199) -> dict:
    """Moran's I with rook contiguity on the 90 m lattice; pseudo p-value by permutation."""
    shape = GRID.coarsen(C.GRID_FACTOR).shape
    r, c = df["row"].to_numpy(), df["col"].to_numpy()

    def stat(v: np.ndarray) -> float:
        g = np.full(shape, np.nan)
        g[r, c] = v - v.mean()
        pair_h = g[:, :-1] * g[:, 1:]
        pair_v = g[:-1, :] * g[1:, :]
        s0 = 2 * (np.isfinite(pair_h).sum() + np.isfinite(pair_v).sum())
        num = 2 * (np.nansum(pair_h) + np.nansum(pair_v))
        return float(len(v) / s0 * num / np.nansum(g ** 2))

    obs = stat(values)
    rng = np.random.default_rng(SEED)
    perm = np.array([stat(rng.permutation(values)) for _ in range(n_perm)])
    return dict(I=obs, p_perm=float(((perm >= obs).sum() + 1) / (n_perm + 1)), perm_mean=float(perm.mean()))


def to_raster(df: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """90 m cell values -> full 30 m grid (each cell repeated 3 x 3)."""
    f = C.GRID_FACTOR
    shape = GRID.coarsen(f).shape
    g = np.full(shape, np.nan, "float32")
    g[df["row"].to_numpy(), df["col"].to_numpy()] = values
    out = np.full(GRID.shape, np.nan, "float32")
    big = np.kron(g, np.ones((f, f), "float32"))
    out[: big.shape[0], : big.shape[1]] = big
    return out


# ----------------------------------------------------------------------------- main
def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TABLE)
    base = STATIC + SPECTRAL
    context = [f"{k}_{t}" for k in CONTEXT for t in WINDOWS]
    full = base + context
    independent = [f for f in full if f.split("_r")[0] not in SPECTRAL and f not in SPECTRAL]
    y = df[TARGET].to_numpy()
    folds = splits(df)
    print(f"{len(df):,} cells | target {TARGET}: mean {y.mean():.2f}, sd {y.std():.2f} C")

    # ---- 1. correlations ------------------------------------------------------------
    rows = []
    for f in base:
        lo, hi = block_bootstrap_ci(df, f, TARGET)
        rows.append(dict(factor=f, group=group_of(f), pearson_r=float(stats.pearsonr(df[f], y).statistic),
                         spearman_rho=float(stats.spearmanr(df[f], y).statistic), rho_ci95_low=lo, rho_ci95_high=hi))
    corr = pd.DataFrame(rows).sort_values("spearman_rho", key=np.abs, ascending=False)
    corr.to_csv(TABLES / "factor_correlations.csv", index=False)
    print("\ncorrelation with the LST anomaly (block-bootstrap 95 % CI):")
    print(corr.round(3).to_string(index=False))

    date_cols = sorted(c for c in df.columns if c.startswith("dT_2"))
    by_date = pd.DataFrame([{"date": c[3:], **{f: float(stats.spearmanr(df[f], df[c], nan_policy="omit").statistic)
                                                 for f in ("ndvi", "ndbi", "bsi", "canopy_frac", "bldg_frac", "road_frac")}}
                            for c in date_cols])
    by_date.to_csv(TABLES / "factor_correlations_by_date.csv", index=False)

    # ---- 2. OLS ------------------------------------------------------------------------
    Xs = (df[OLS_FEATURES] - df[OLS_FEATURES].mean()) / df[OLS_FEATURES].std()
    ols = sm.OLS(y, sm.add_constant(Xs)).fit()
    vif = [variance_inflation_factor(Xs.to_numpy(), i) for i in range(Xs.shape[1])]
    ols_tbl = pd.DataFrame(dict(factor=OLS_FEATURES, std_coef_c_per_sd=ols.params[1:].to_numpy(),
                                ci95_low=ols.conf_int()[0][1:].to_numpy(), ci95_high=ols.conf_int()[1][1:].to_numpy(),
                                vif=vif)).sort_values("std_coef_c_per_sd", key=np.abs, ascending=False)
    ols_tbl.to_csv(TABLES / "ols_standardised.csv", index=False)
    print(f"\nOLS (standardised, in-sample R2 {ols.rsquared:.3f}); confidence intervals assume independence and are too narrow:")
    print(ols_tbl.round(3).to_string(index=False))

    # ---- 3. models under three CV schemes -------------------------------------------------
    specs = {
        "OLS: NDVI + NDBI": (["ndvi", "ndbi"], lambda: make_pipeline(StandardScaler(), LinearRegression())),
        "OLS: 12 factors": (OLS_FEATURES, lambda: make_pipeline(StandardScaler(), LinearRegression())),
        "LightGBM: cell features only": (base, lambda: lgb.LGBMRegressor(**LGB_PARAMS)),
        "LightGBM: no Landsat indices (independent data only)": (independent, lambda: lgb.LGBMRegressor(**LGB_PARAMS)),
        "LightGBM: cell + neighbourhood context": (full, lambda: lgb.LGBMRegressor(**LGB_PARAMS)),
    }
    cv_rows, oof_store = [], {}
    for name, (feats, maker) in specs.items():
        X = df[feats].to_numpy()
        for scheme, fl in folds.items():
            oof, mt = cross_validate(maker, X, y, fl)
            cv_rows.append(dict(model=name, n_features=len(feats), scheme=scheme, **mt))
            oof_store[(name, scheme)] = oof
            print(f"  {name:55s} {scheme:30s} R2 {mt['r2']:.3f}  RMSE {mt['rmse']:.2f} C")
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(TABLES / "model_cv.csv", index=False)

    best = "LightGBM: cell + neighbourhood context"
    X = df[full].to_numpy()
    model = lgb.LGBMRegressor(**LGB_PARAMS).fit(X, y, feature_name=full)
    model.booster_.save_model(str(MODELS / "lgbm_lst_anomaly.txt"))
    (MODELS / "features.json").write_text(json.dumps(dict(features=full, target=TARGET, params=LGB_PARAMS,
                                                          groups={f: group_of(f) for f in full}), indent=2))

    # ---- 4. transfer in time: does the model built on the build scenes hold on unseen dates? ---
    oof_block = oof_store[(best, "spatial blocks 3 km (5-fold)")]
    roles = pd.read_csv(TABLES / "scenes.csv").set_index("date")["role"]
    trows = []
    for c in date_cols:
        date = f"{c[3:7]}-{c[7:9]}-{c[9:11]}"
        ok = df[c].notna().to_numpy()
        obs = df[c].to_numpy()[ok]
        trows.append(dict(date=date, role=roles.get(date),
                          **{f"model_{k}": v for k, v in metrics(obs, model.predict(X)[ok]).items()},
                          **{f"model_unseen_space_{k}": v for k, v in metrics(obs, oof_block[ok]).items()},
                          **{f"mean_anomaly_map_{k}": v for k, v in metrics(obs, y[ok]).items()}))
    transfer = pd.DataFrame(trows)
    transfer.to_csv(TABLES / "model_transfer_in_time.csv", index=False)
    print("\npredicting single dates (hold-out rows are unseen in time; 'unseen_space' also uses out-of-block predictions):")
    print(transfer[["date", "role", "model_r2", "model_rmse", "model_unseen_space_r2", "model_unseen_space_rmse",
                    "mean_anomaly_map_r2"]].round(3).to_string(index=False))

    # ---- 5. TreeSHAP ---------------------------------------------------------------------------
    contrib = model.booster_.predict(X, pred_contrib=True)  # exact TreeSHAP, last column = expected value
    sv, base_value = contrib[:, :-1], float(contrib[0, -1])
    try:  # cross-check LightGBM's TreeSHAP against the shap package on a sample
        import shap
        sample = np.random.default_rng(SEED).choice(len(df), 300, replace=False)
        ref = shap.TreeExplainer(model.booster_).shap_values(X[sample])
        shap_check = float(np.abs(ref - sv[sample]).max())
    except Exception as exc:  # pragma: no cover - shap is optional
        shap_check = f"shap package unavailable: {exc}"
    imp = pd.DataFrame(dict(feature=full, group=[group_of(f) for f in full], mean_abs_shap_c=np.abs(sv).mean(0)))
    imp["direction"] = [float(stats.spearmanr(X[:, j], sv[:, j]).statistic) for j in range(len(full))]
    imp["share"] = imp["mean_abs_shap_c"] / imp["mean_abs_shap_c"].sum()
    imp = imp.sort_values("mean_abs_shap_c", ascending=False)
    imp.to_csv(TABLES / "shap_feature_importance.csv", index=False)

    groups = sorted(set(imp["group"]))
    gsv = np.stack([sv[:, [j for j, f in enumerate(full) if group_of(f) == g]].sum(1) for g in groups], 1)
    gimp = pd.DataFrame(dict(group=groups, mean_abs_shap_c=np.abs(gsv).mean(0)))
    gimp["share"] = gimp["mean_abs_shap_c"] / gimp["mean_abs_shap_c"].sum()
    hot = (df["hotspot_share"] >= 0.5).to_numpy()
    gimp["mean_shap_in_hotspots_c"] = gsv[hot].mean(0)
    gimp = gimp.sort_values("share", ascending=False)
    gimp.to_csv(TABLES / "shap_group_contribution.csv", index=False)
    print("\nSHAP contribution by factor group:")
    print(gimp.round(3).to_string(index=False))
    print("\ntop features:")
    print(imp.head(12).round(3).to_string(index=False))

    curves = {}
    for f in imp["feature"].head(10):
        j = full.index(f)
        q = pd.qcut(X[:, j], 25, duplicates="drop")
        g = pd.DataFrame(dict(x=X[:, j], s=sv[:, j], q=q)).groupby("q", observed=True)
        curves[f] = dict(x=g["x"].mean().round(4).tolist(), shap_c=g["s"].mean().round(4).tolist(),
                         shap_p10=g["s"].quantile(0.1).round(4).tolist(), shap_p90=g["s"].quantile(0.9).round(4).tolist())
    (TABLES / "shap_dependence.json").write_text(json.dumps(curves, indent=1))

    for g_i, g in enumerate(groups):
        write_raster(f"shap_{g.split(' ')[0].replace('-', '')}_c", to_raster(df, gsv[:, g_i]),
                     desc=f"TreeSHAP contribution of the '{g}' group to the LST anomaly, deg C (90 m cells)")
    dominant = np.where(gsv.max(1) > 0, gsv.argmax(1) + 1, 0).astype("float32")
    dom = to_raster(df, dominant)
    write_raster("dominant_warming_factor", np.nan_to_num(dom, nan=255), "uint8", 255,
                 desc="Group with the largest positive SHAP contribution: " +
                      ", ".join(f"{i + 1}={g}" for i, g in enumerate(groups)) + ", 0=none")

    # ---- 6. residuals -----------------------------------------------------------------------------
    resid = y - oof_block
    write_raster("model_prediction_c", to_raster(df, model.predict(X)), desc="Model-fitted LST anomaly, deg C")
    write_raster("model_residual_c", to_raster(df, resid),
                 desc="Observed minus out-of-block predicted LST anomaly, deg C (where the model is wrong)")
    moran = dict(target=morans_i(df, y), residual_spatial_cv=morans_i(df, resid))
    out = df[["cell_id", "row", "col", "x", "y", "district_id", TARGET]].copy()
    out["pred_in_sample"] = model.predict(X)
    out["pred_spatial_cv"] = oof_block
    out["residual_spatial_cv"] = resid
    for g_i, g in enumerate(groups):
        out[f"shap_{g}"] = gsv[:, g_i]
    out.to_parquet(C.INTERIM / "grid90_model.parquet")

    pivot = cv.pivot(index="model", columns="scheme", values="r2")
    summary = dict(
        n_cells=int(len(df)), cell_size_m=90, target="mean LST anomaly vs in-city land median over the build scenes (deg C)",
        target_sd_c=float(y.std()), best_model=best, n_features=len(full),
        cv={scheme: {k: v for k, v in r.items() if k not in ("model", "scheme")}
            for scheme, r in ((r["scheme"], r) for r in cv_rows if r["model"] == best)},
        random_vs_spatial_r2_gap=float(pivot.loc[best, "random 5-fold"] - pivot.loc[best, "spatial blocks 3 km (5-fold)"]),
        morans_i=moran, shap_base_value_c=base_value, shap_vs_shap_package_max_abs_diff=shap_check,
        shap_groups=gimp.set_index("group")["share"].round(4).to_dict(),
        holdout_transfer=transfer[transfer.role == "holdout"].to_dict("records"),
    )
    (TABLES / "model_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nR2 by model and CV scheme:")
    print(pivot.round(3).to_string())
    print("\nMoran's I:", json.dumps(moran, default=float))
    print("TreeSHAP cross-check (max |LightGBM - shap|):", shap_check)


if __name__ == "__main__":
    main()
