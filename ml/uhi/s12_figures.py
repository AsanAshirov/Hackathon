"""Step 12 - static figures for the README, the methodology and the slides (outputs/figures)."""
from __future__ import annotations

import json

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from . import config as C
from .grid import GRID
from .s04_hotspots import RASTERS, TABLES, VECTORS

FIG = C.OUT / "figures"
EXTENT = (GRID.left, GRID.right, GRID.bottom, GRID.top)


def read(name: str) -> np.ndarray:
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        a = src.read(1).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            a[a == src.nodata] = np.nan
        return a


def base_map(ax, districts, title: str, labels: bool = True) -> None:
    districts.boundary.plot(ax=ax, color="black", linewidth=0.7)
    if labels:
        for r in districts.itertuples():
            p = r.geometry.representative_point()
            ax.annotate(r.name, (p.x, p.y), ha="center", va="center", fontsize=6.5, color="black",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65))
    ax.set_xlim(districts.total_bounds[0] - 800, districts.total_bounds[2] + 800)
    ax.set_ylim(districts.total_bounds[1] - 800, districts.total_bounds[3] + 800)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]), ax.set_yticks([])


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    d = gpd.read_file(VECTORS / "districts.geojson").to_crs(C.CRS)
    hs = gpd.read_file(VECTORS / "hotspots.geojson").to_crs(C.CRS)
    zones = gpd.read_file(VECTORS / "reference_zones.geojson").to_crs(C.CRS)

    # 1. the four maps
    fig, axes = plt.subplots(2, 2, figsize=(13, 11.5))
    im = axes[0, 0].imshow(read("lst_c_20260720"), extent=EXTENT, cmap="inferno", vmin=30, vmax=58)
    base_map(axes[0, 0], d, "Land surface temperature, 20 July 2026, 11:04 local (deg C)")
    fig.colorbar(im, ax=axes[0, 0], fraction=0.035, pad=0.01)
    im = axes[0, 1].imshow(read("mean_anomaly_c"), extent=EXTENT, cmap="RdBu_r", vmin=-10, vmax=10)
    base_map(axes[0, 1], d, "Mean LST anomaly vs city median, 9 scenes 2021-2026 (deg C)")
    fig.colorbar(im, ax=axes[0, 1], fraction=0.035, pad=0.01)
    im = axes[1, 0].imshow(read("hot_frequency"), extent=EXTENT, cmap="YlOrRd", vmin=0, vmax=1)
    hs.boundary.plot(ax=axes[1, 0], color="#4d004b", linewidth=0.5)
    base_map(axes[1, 0], d, f"Hot frequency and {len(hs)} persistent hotspots (outlined)", labels=False)
    fig.colorbar(im, ax=axes[1, 0], fraction=0.035, pad=0.01)
    im = axes[1, 1].imshow(read("priority_score"), extent=EXTENT, cmap="magma_r", vmin=0, vmax=100)
    base_map(axes[1, 1], d, "People-weighted cooling priority, 300 m cells (0-100)", labels=False)
    fig.colorbar(im, ax=axes[1, 1], fraction=0.035, pad=0.01)
    fig.tight_layout()
    fig.savefig(FIG / "maps_overview.png", dpi=150)
    plt.close(fig)

    # 2. reference zones
    z = pd.read_csv(TABLES / "reference_zones.csv").sort_values("anomaly_mean_c")
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#b2182b" if e == "hot" else "#2166ac" for e in z["expected"]]
    ax.barh(z["zone"], z["anomaly_mean_c"], color=colors,
            xerr=[z["anomaly_mean_c"] - z["anomaly_min_c"], z["anomaly_max_c"] - z["anomaly_mean_c"]], ecolor="#555", capsize=2)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("LST anomaly vs in-city land median, deg C (bar = mean of 11 scenes, whiskers = min-max)")
    ax.set_title("Reference zones of the brief: red = expected hot, blue = expected cool")
    fig.tight_layout()
    fig.savefig(FIG / "reference_zones.png", dpi=150)
    plt.close(fig)

    # 3. model validation + SHAP
    cv = pd.read_csv(TABLES / "model_cv.csv")
    piv = cv.pivot(index="model", columns="scheme", values="r2")[
        ["random 5-fold", "spatial blocks 3 km (5-fold)", "leave-one-district-out"]]
    piv = piv.loc[["OLS: NDVI + NDBI", "OLS: 12 factors", "LightGBM: no Landsat indices (independent data only)",
                   "LightGBM: cell features only", "LightGBM: cell + neighbourhood context"]]
    g = pd.read_csv(TABLES / "shap_group_contribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
    piv.plot.barh(ax=axes[0], color=["#bdbdbd", "#3182bd", "#08519c"], width=0.8)
    axes[0].set_xlabel("R2 (out-of-fold)"), axes[0].set_ylabel("")
    axes[0].set_title("Three validation schemes: random CV is optimistic", fontsize=10)
    axes[0].legend(fontsize=8, loc="lower right")
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.2f", fontsize=7, padding=2)
    g = g.sort_values("share")
    axes[1].barh(g["group"], g["share"] * 100, color="#d95f0e")
    axes[1].set_xlabel("share of mean |SHAP|, %")
    axes[1].set_title("Factor groups, share of mean |SHAP|", fontsize=10)
    for y, v in enumerate(g["share"] * 100):
        axes[1].text(v + 0.5, y, f"{v:.0f}%", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "model_validation_shap.png", dpi=150)
    plt.close(fig)

    # 4. temporal stability
    hold = pd.read_csv(TABLES / "holdout_metrics.csv")
    lodo = pd.read_csv(TABLES / "leave_one_date_out.csv")
    jac = pd.read_csv(TABLES / "hot_mask_jaccard.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    allp = pd.concat([lodo.assign(kind="leave-one-date-out")[["date", "precision", "base_rate", "kind"]],
                      hold.rename(columns=dict(hotspot_pixels_hot_on_holdout="precision", base_rate_hot="base_rate"))
                      .assign(kind="hold-out")[["date", "precision", "base_rate", "kind"]]]).sort_values("date")
    cols = ["#08519c" if k == "hold-out" else "#9ecae1" for k in allp["kind"]]
    axes[0].bar(allp["date"], allp["precision"] * 100, color=cols)
    axes[0].plot(allp["date"], allp["base_rate"] * 100, "k_", markersize=18, label="share expected by chance")
    axes[0].set_ylabel("% of hotspot pixels that are hot on the unseen date")
    axes[0].set_title("Hotspot map scored on dates it has not seen (dark = hold-out)")
    axes[0].tick_params(axis="x", rotation=60, labelsize=7), axes[0].legend(fontsize=8)
    im = axes[1].imshow(jac.values, cmap="viridis", vmin=0, vmax=1)
    axes[1].set_xticks(range(len(jac)), jac.columns, rotation=75, fontsize=6)
    axes[1].set_yticks(range(len(jac)), jac.index, fontsize=6)
    axes[1].set_title("Jaccard overlap of single-date hot masks")
    fig.colorbar(im, ax=axes[1], fraction=0.045)
    fig.tight_layout()
    fig.savefig(FIG / "temporal_stability.png", dpi=150)
    plt.close(fig)

    # 5. districts
    ds = pd.read_csv(TABLES / "district_stats.csv")
    comp = ds[ds.scope == "composite"].sort_values("hot_share")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].barh(comp["district"], comp["hot_share"] * 100, color="#cb181d")
    axes[0].set_xlabel("share of district land in persistent hotspots, %")
    axes[0].set_title("Overheated territory by district")
    c2 = comp.sort_values("anomaly_median_c")
    axes[1].barh(c2["district"], c2["anomaly_p95_c"], color="#fcae91", label="95th percentile")
    axes[1].barh(c2["district"], c2["anomaly_median_c"], color="#6baed6", label="median")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("LST anomaly vs city median, deg C"), axes[1].legend(fontsize=8)
    axes[1].set_title("District median and high percentile")
    fig.tight_layout()
    fig.savefig(FIG / "districts.png", dpi=150)
    plt.close(fig)

    # 6. SHAP dependence for the top features
    dep = json.loads((TABLES / "shap_dependence.json").read_text())
    feats = list(dep)[:6]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, f in zip(axes.ravel(), feats):
        c = dep[f]
        ax.fill_between(c["x"], c["shap_p10"], c["shap_p90"], color="#fdd0a2", alpha=0.7)
        ax.plot(c["x"], c["shap_c"], color="#d94801")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(f, fontsize=9), ax.set_ylabel("SHAP, deg C", fontsize=8)
    fig.suptitle("How the model's contribution changes with each top feature (line = mean, band = 10-90 %)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "shap_dependence.png", dpi=150)
    plt.close(fig)
    # 7. change since 2013 (only if step 10 has been run)
    if (TABLES / "trend_summary.json").exists():
        tr = json.loads((TABLES / "trend_summary.json").read_text())
        e, l = tr["early_period"], tr["late_period"]
        fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
        sig = read("anomaly_trend_significant")
        im = axes[0].imshow(np.where(sig == 1, read("anomaly_trend_c_per_decade"), np.nan), extent=EXTENT, cmap="RdBu_r", vmin=-4, vmax=4)
        base_map(axes[0], d, f"Significant trend of the LST anomaly {tr['years'][0]}-{tr['years'][-1]}, deg C per decade")
        fig.colorbar(im, ax=axes[0], fraction=0.035, pad=0.01)
        cls = read("hot_change_class")
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        axes[1].imshow(np.where(cls > 0, cls, np.nan), extent=EXTENT, cmap=ListedColormap(["#d7191c", "#7b3294", "#2b83ba"]),
                       vmin=0.5, vmax=3.5, interpolation="nearest")
        base_map(axes[1], d, f"Hotspots: {e[0]}-{e[1]} versus {l[0]}-{l[1]}", labels=False)
        a = tr["change"]["area_km2"]
        axes[1].legend(handles=[Patch(color="#d7191c", label=f"emerging, {a['emerging']:.1f} km2"),
                                Patch(color="#7b3294", label=f"persistent, {a['persistent']:.1f} km2"),
                                Patch(color="#2b83ba", label=f"faded, {a['faded']:.1f} km2")], loc="lower right", fontsize=8)
        pk = pd.read_csv(TABLES / "park_before_after.csv", parse_dates=["date"])
        axes[2].axhline(0, color="black", linewidth=0.7)
        axes[2].axvspan(pd.Timestamp("2021-05-01"), pd.Timestamp("2021-08-31"), color="#fdae61", alpha=0.5, label="construction, May-Aug 2021")
        mid = pd.to_datetime(pk["year"].astype(str) + "-07-15")
        for col, color, label in (("anomaly_mean_c", "#1a9641", "park"), ("ring_anomaly_mean_c", "#777777", "ring 300-900 m around it")):
            axes[2].plot(pk["date"], pk[col], "o", color=color, markersize=2.5, alpha=0.35)
            yearly = pk.groupby(mid)[col].mean()
            axes[2].plot(yearly.index, yearly.values, "o-", color=color, markersize=5, label=label + " (yearly mean)")
        axes[2].set_ylabel("LST anomaly, deg C (dots = single scenes)")
        axes[2].set_title("Yangi O'zbekiston Park: before, during and after", fontsize=10)
        axes[2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "change_since_2013.png", dpi=150)
        plt.close(fig)

        dy = pd.read_csv(TABLES / "district_anomaly_by_year.csv")
        fig, ax = plt.subplots(figsize=(11, 5))
        piv = dy.pivot(index="year", columns="district", values="anomaly_median_c")
        order = piv.iloc[-3:].mean().sort_values(ascending=False).index
        cmap_ = plt.get_cmap("tab20")
        for k, name in enumerate(order):
            ax.plot(piv.index, piv[name], "o-", markersize=3, color=cmap_(k), label=name)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_ylabel("district median LST anomaly vs city median, deg C")
        ax.set_title("District anomalies by year (mean of all clear summer scenes of the year)")
        ax.legend(fontsize=7, ncol=2, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        fig.savefig(FIG / "district_anomaly_by_year.png", dpi=150)
        plt.close(fig)
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
