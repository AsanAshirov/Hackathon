"""Step 14 - static figures for the README, the methodology and the slides (outputs/figures)."""
from __future__ import annotations

import json

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio import features

from . import config as C
from .grid import GRID
from .s04_hotspots import RASTERS, TABLES, VECTORS

FIG = C.OUT / "figures"
EXTENT = (GRID.left, GRID.right, GRID.bottom, GRID.top)
STREET_VIEW_LONLAT = (69.2790, 41.3110)  # centre of the street-level close-up: Amir Temur Square
STREET_VIEW_HALF_M = 1100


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
    ax.set_xticks([]), ax.set_yticks([]), ax.set_xlabel(""), ax.set_ylabel("")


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
    # 8. a second sensor and other times of day (only if step 11 has been run)
    if (TABLES / "modis_summary.json").exists():
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        mo = json.loads((TABLES / "modis_summary.json").read_text())
        city = features.geometry_mask(d.geometry, GRID.shape, GRID.transform, invert=True)
        fig = plt.figure(figsize=(20, 10.5))
        gs = fig.add_gridspec(2, 4, height_ratios=[1.12, 1])
        at = {o["overpass"]: o["local_time"] for o in mo["overpasses"]}  # clock time of the mean overpass
        maps = [("mean_anomaly_c", "Landsat, 11:04 (30 m)", 8), ("afternoon_anomaly_c", f"MODIS Aqua, about {at['aqua_day']} (1 km)", 5),
                ("evening_anomaly_c", f"MODIS Terra, about {at['terra_night']} (1 km)", 3),
                ("night_anomaly_c", f"MODIS Aqua, about {at['aqua_night']} (1 km)", 3)]
        for k, (name, title, lim) in enumerate(maps):
            ax = fig.add_subplot(gs[0, k])
            im = ax.imshow(np.where(city, read(name), np.nan), extent=EXTENT, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
            base_map(ax, d, f"{title}\nanomaly vs city median, deg C", labels=k == 0)
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)

        ax = fig.add_subplot(gs[1, 0])
        cls = read("day_night_class")
        colors = {1: "#a50026", 2: "#fdae61", 3: "#5e4fa2"}
        ax.imshow(np.where(cls > 0, cls, np.nan), extent=EXTENT, cmap=ListedColormap(list(colors.values())), vmin=0.5, vmax=3.5,
                  interpolation="nearest")
        base_map(ax, d, f"Upper third by day (Landsat) and by night (MODIS, {at['aqua_night']})", labels=False)
        area = {r["day_night_class"]: r["area_km2"] for r in mo["day_night_classes"]}
        ax.legend(handles=[Patch(color=c, label=f"{lab}, {area[lab]:.0f} km2") for c, lab in zip(colors.values(), area)],
                  loc="lower right", fontsize=7.5)

        ax = fig.add_subplot(gs[1, 1])
        ft = pd.read_csv(TABLES / "modis_factor_correlation.csv").set_index("factor")
        ft = ft.loc[ft["landsat_1104"].sort_values().index]
        y = np.arange(len(ft))
        for off, col, color, label in ((0.27, "landsat_1104", "#d95f02", "Landsat 11:04"), (0.0, "aqua_day", "#fdb863", f"MODIS {at['aqua_day']}"),
                                       (-0.27, "aqua_night", "#542788", f"MODIS {at['aqua_night']}")):
            ax.barh(y + off, ft[col], height=0.26, color=color, label=label)
        ax.set_yticks(y, [f.replace("_", " ") for f in ft.index], fontsize=8)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_xlabel("rank correlation with the anomaly pattern (1 km pixels inside the city)")
        ax.set_title("What goes with heat by day does not go with heat at night", fontsize=10)
        ax.legend(fontsize=8, loc="lower right")

        ax = fig.add_subplot(gs[1, 2])
        dn = pd.read_csv(TABLES / "district_day_night.csv")
        cols = ["rank_landsat_1104", "rank_aqua_day", "rank_aqua_night"]
        cmap_ = plt.get_cmap("tab20")
        for k, r in enumerate(dn.sort_values("rank_landsat_1104").itertuples()):
            ranks = [getattr(r, c) for c in cols]
            ax.plot(range(3), ranks, "o-", color=cmap_(k), linewidth=1.6, markersize=4)
            ax.annotate(r.district, (0, ranks[0]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=7.5)
            ax.annotate(r.district, (2, ranks[2]), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5)
        ax.set_xticks(range(3), ["Landsat\n11:04", f"MODIS\n{at['aqua_day']}", f"MODIS\n{at['aqua_night']}"])
        ax.set_xlim(-0.9, 2.9), ax.set_ylim(12.6, 0.4), ax.set_yticks(range(1, 13))
        ax.set_ylabel("district rank (1 = warmest relative to the city)")
        ax.set_title("District ranking by time of day", fontsize=10)

        ax = fig.add_subplot(gs[1, 3])
        cr = pd.read_csv(TABLES / "modis_vs_landsat.csv")
        sc_ = ax.scatter(cr["time_difference_h"] * 60, cr["bias_landsat_minus_modis_c"], c=cr["pearson_r"], cmap="viridis", vmin=0.2, vmax=0.9, s=16)
        bt = mo["cross_sensor"]["bias_vs_time_difference"]
        xs = np.array([cr["time_difference_h"].min(), cr["time_difference_h"].max()])
        ax.plot(xs * 60, bt["intercept_c"] + bt["slope_c_per_hour"] * xs, color="black", linewidth=1,
                label=f"{bt['slope_c_per_hour']:+.1f} deg C per hour, {bt['intercept_c']:+.1f} at the same time")
        ax.axhline(0, color="grey", linewidth=0.6), ax.axvline(0, color="grey", linewidth=0.6)
        ax.set_xlabel("Landsat overpass minus MODIS overpass, minutes of solar time")
        ax.set_ylabel("Landsat minus MODIS, deg C (1 km pixels)")
        ax.set_title(f"Same day, two sensors: {len(cr)} Landsat-MODIS pairs, 2013-2026", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        fig.colorbar(sc_, ax=ax, fraction=0.045, label="pattern correlation")
        fig.tight_layout()
        fig.savefig(FIG / "day_and_night.png", dpi=140)
        plt.close(fig)

    # 9. street level (only if step 12 has been run)
    if (TABLES / "street_summary.json").exists():
        from .s12_streets import read_fine
        ss = json.loads((TABLES / "street_summary.json").read_text(encoding="utf-8"))
        cx, cy = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True).transform(*STREET_VIEW_LONLAT)

        def crop(a: np.ndarray, res: float) -> tuple[np.ndarray, tuple]:
            r0, r1 = int((GRID.top - cy - STREET_VIEW_HALF_M) / res), int((GRID.top - cy + STREET_VIEW_HALF_M) / res)
            c0, c1 = int((cx - STREET_VIEW_HALF_M - GRID.left) / res), int((cx + STREET_VIEW_HALF_M - GRID.left) / res)
            return a[r0:r1, c0:c1], (GRID.left + c0 * res, GRID.left + c1 * res, GRID.top - r1 * res, GRID.top - r0 * res)

        fig = plt.figure(figsize=(20, 10.5))
        gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1])
        open_, ext10 = crop(read_fine("street_open"), 10)
        ground = open_ >= 0.5
        panels = [(crop(read("mean_anomaly_c"), 30)[0], crop(read("mean_anomaly_c"), 30)[1], "RdBu_r", -8, 8,
                   "Measured: Landsat anomaly, 30 m grid (100 m sensor), deg C"),
                  (np.where(ground, crop(read_fine("street_heat_c"), 10)[0], np.nan), ext10, "RdBu_r", -8, 8,
                   "Modelled: anomaly of the space between buildings, 10 m, deg C"),
                  (np.where(ground, crop(read_fine("street_shade"), 10)[0], np.nan), ext10, "YlGnBu", 0, 1,
                   "Share of open ground in shade (15 July, 10 / 13 / 16 h)")]
        for k, (a, ext, cmap, lo, hi, title) in enumerate(panels):
            ax = fig.add_subplot(gs[0, k])
            ax.set_facecolor("#bdbdbd")  # buildings
            im = ax.imshow(a, extent=ext, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(title, fontsize=10), ax.set_xticks([]), ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.01)
        ax = fig.add_subplot(gs[0, 3])
        ax.set_facecolor("#f2f2f2")
        ax.imshow(np.where(crop(read_fine("street_canopy"), 10)[0] >= 0.5, 1.0, np.nan), extent=ext10, cmap="Greens", vmin=0, vmax=1.6,
                  interpolation="nearest")
        seg_file = C.INTERIM / "fine" / "street_segments.parquet"
        seg = gpd.read_parquet(seg_file) if seg_file.exists() else gpd.read_file(VECTORS / "streets_priority.geojson").to_crs(C.CRS)
        seg = seg.cx[ext10[0]:ext10[1], ext10[2]:ext10[3]]
        seg = seg[seg["shade_priority"].notna()].sort_values("shade_priority")
        seg.plot(ax=ax, column="shade_priority", cmap="YlOrRd", vmin=20, vmax=90, linewidth=1.6, legend=True,
                 legend_kwds=dict(fraction=0.045, pad=0.01))
        ax.set_xlim(ext10[0], ext10[1]), ax.set_ylim(ext10[2], ext10[3]), ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel(""), ax.set_ylabel("")
        ax.set_title("Streets by shade-first priority (0-100); green = tree canopy", fontsize=10)

        ax = fig.add_subplot(gs[1, 0])
        lad = pd.read_csv(TABLES / "street_downscaling_validation.csv")
        lad = lad[lad["step"] == "270 m -> 90 m"].iloc[::-1].reset_index(drop=True)
        used = lad["method"].str.contains("(used)", regex=False)
        label = lad["method"].str.replace("linear unmixing, 8 predictors (used)", "linear unmixing, 8 predictors\n(used for the 10 m map)", regex=False)
        label = label.str.replace("the same linear model, slopes fitted one step up (810 m -> 270 m)",
                                  "same linear model, slopes fitted\none step up (810 m -> 270 m)", regex=False)
        label = label.str.replace("rejected: LightGBM on levels with neighbourhood context, fitted at 270 m",
                                  "rejected: global LightGBM on levels\nwith neighbourhood context", regex=False)
        rec = lad["detail_variance_recovered"] * 100
        colors = np.where(used, "#08519c", np.where(lad["method"].str.startswith("rejected"), "#bdbdbd", "#9ecae1"))
        ax.barh(label, rec, color=colors)
        has = lad["worst_district"].notna()
        ax.errorbar(rec[has], np.flatnonzero(has), xerr=[rec[has] - lad.loc[has, "worst_district"] * 100, lad.loc[has, "best_district"] * 100 - rec[has]],
                    fmt="none", ecolor="#333333", capsize=3, linewidth=1)
        edge = np.where(has, lad["best_district"] * 100, rec).clip(min=0)  # right end of the bar or of its whisker
        for y_, (v, e_) in enumerate(zip(rec, edge)):
            ax.text(e_ + 1.5, y_, f"{v:.1f} %" if abs(v) < 1 else f"{v:.0f} %", va="center", fontsize=8.5,
                    fontweight="bold" if used[y_] else "normal")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_xlim(min(rec.min() * 1.25, -5), max(rec.max() * 1.45, 60))
        ax.set_xlabel("sub-cell variance recovered at 270 m -> 90 m, %\n(0 = bilinear interpolation; whiskers = worst and best district left out)", fontsize=8.5)
        ax.set_title("Does sharpening add real detail? A test Landsat can referee", fontsize=10)

        ax = fig.add_subplot(gs[1, 1])
        sf = pd.read_csv(TABLES / "street_surface_classes.csv").sort_values("street_level_10m_anomaly_c")
        y = np.arange(len(sf))
        ax.barh(y + 0.2, sf["landsat_30m_anomaly_c"], height=0.38, color="#bdbdbd", label="Landsat pixel that contains it (30 m)")
        ax.barh(y - 0.2, sf["street_level_10m_anomaly_c"], height=0.38, color="#d95f02", label="street-level map (10 m)")
        ax.set_yticks(y, [s_.split(" (")[0].split(",")[0] for s_ in sf["surface"]], fontsize=8)
        ax.axvline(0, color="black", linewidth=0.7), ax.set_xlabel("mean anomaly vs city median, deg C")
        ax.set_title("What the 10 m map separates that a Landsat pixel blends", fontsize=10)
        ax.legend(fontsize=8, loc="lower right")

        ax = fig.add_subplot(gs[1, 2])
        cr_ = pd.read_csv(TABLES / "street_canopy_response.csv")
        bars = ax.bar(cr_["tree_canopy_over_street"], cr_["landsat_anomaly_c"], color=plt.get_cmap("Greens")(np.linspace(0.25, 0.9, len(cr_))))
        ax.bar_label(bars, labels=[f"{v:,.0f} km" for v in cr_["length_km"]], fontsize=8, padding=2)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_xlabel("tree canopy within about 15 m of the street centre line")
        ax.set_ylabel("measured Landsat anomaly along the street, deg C")
        ax.set_title(f"Streets under trees are cooler (Spearman {ss['streets']['canopy_vs_measured_anomaly_spearman']:.2f})", fontsize=10)

        ax = fig.add_subplot(gs[1, 3])
        ds_ = pd.read_csv(TABLES / "street_stats_by_district.csv").sort_values("hot_and_unshaded_length_share")
        ax.barh(ds_["district"], ds_["unshaded_length_share"] * 100, color="#fdd0a2", label="less than 10 % shade")
        ax.barh(ds_["district"], ds_["hot_and_unshaded_length_share"] * 100, color="#d94801", label="... and hot (z >= 1)")
        ax.set_xlabel("share of the district's street length, %")
        ax.set_title(f"Unshaded streets: {ss['streets']['hot_and_unshaded_km']:,.0f} km are both hot and without shade", fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIG / "street_level.png", dpi=140)
        plt.close(fig)

    # 10. three levers (only if step 8b has been run)
    if (TABLES / "levers_summary.json").exists():
        lev = json.loads((TABLES / "levers_summary.json").read_text(encoding="utf-8"))
        per = pd.read_csv(TABLES / "levers_per_m2.csv").iloc[::-1]
        colors = {"trees": "#1b9e77", "light roofs": "#7570b3", "less asphalt": "#d95f02"}
        fig, axes = plt.subplots(1, 3, figsize=(20, 6.8), gridspec_kw=dict(width_ratios=[1.25, 1, 1.05]))
        ax = axes[0]
        y = np.arange(len(per))
        ax.barh(y, per["effect_c"], color=[colors[k] for k in per["lever"]],
                xerr=[per["effect_c"] - per["lo_c"], per["hi_c"] - per["effect_c"]], ecolor="black", capsize=3)
        ax.set_yticks(y, [f"{c}\n({src})" for c, src in zip(per["change"], per["source"])], fontsize=8)
        ax.axvline(0, color="black", linewidth=0.8)
        for yi, v in zip(y, per["effect_c"]):
            ax.text(1.2 if v < 0 else -1.2, yi, f"{v:+.1f}", va="center", ha="left" if v < 0 else "right", fontsize=9, fontweight="bold")
        ax.set_xlim(per["lo_c"].min() - 1, 4.5)
        ax.set_xlabel("change of the surface temperature of the treated square metre, deg C (95 % interval)")
        ax.set_title("What treating one square metre does (late morning)", fontsize=10)
        ax = axes[1]
        names = ["trees", "light roofs", "less asphalt", "all three"]
        for i, (scope, key) in enumerate((("city", "city"), ("persistent hotspots", "hotspots"))):
            v = np.array([lev[key][k]["delta_lst_c"] for k in names])
            lo, hi = np.array([lev[key][k]["lo_c"] for k in names]), np.array([lev[key][k]["hi_c"] for k in names])
            x = np.arange(len(names)) + (i - 0.5) * 0.38
            ax.bar(x, v, 0.36, yerr=[v - lo, hi - v], capsize=3, color=[colors.get(k, "#444444") for k in names],
                   alpha=1.0 if i == 0 else 0.55, edgecolor="black", linewidth=0.5, label=scope)
            for xi, vi in zip(x, v):
                ax.text(xi, 0.04, f"{vi:.2f}", ha="center", va="bottom", fontsize=8)
        import textwrap
        ax.set_xticks(np.arange(len(names)), [k + "\n" + textwrap.fill(lev["definitions"].get(k, "added together"), 24) for k in names], fontsize=7.5)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylim(top=0.25)
        ax.set_ylabel("mean change of the LST anomaly, deg C")
        ax.set_title("The scenario: solid = whole city, pale = persistent hotspots", fontsize=10)
        ax = axes[2]
        best = read("lever_best")
        from matplotlib.colors import ListedColormap
        ax.imshow(np.where(best > 0, best, np.nan), extent=EXTENT, cmap=ListedColormap([colors[k] for k in ("trees", "light roofs", "less asphalt")]),
                  vmin=0.5, vmax=3.5, interpolation="nearest")
        base_map(ax, d, "Which lever cools the cell most", labels=False)
        bl = lev["best_lever"]["city"]
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in ("trees", "light roofs")],
                  labels=[f"trees ({bl['best_trees_share']:.0%} of cells)", f"light roofs ({bl['best_light_roofs_share']:.0%})"],
                  loc="lower left", fontsize=8, framealpha=0.9)
        fig.suptitle("Associations across the city for the late-morning surface temperature - not a forecast", fontsize=10, y=0.995)
        fig.tight_layout()
        fig.savefig(FIG / "levers.png", dpi=140)
        plt.close(fig)

    # 11. places without shade and cool walks (only if step 12b has been run)
    if (TABLES / "actions_summary.json").exists():
        act = json.loads((TABLES / "actions_summary.json").read_text(encoding="utf-8"))
        places = gpd.read_file(VECTORS / "open_places_shade.geojson").to_crs(C.CRS)
        fig, axes = plt.subplots(2, 2, figsize=(16, 13), gridspec_kw=dict(height_ratios=[1.35, 1]))
        ax = axes[0, 0]
        stops = places[places["kind"] == "bus_stop"]
        shaded, bare = stops[~stops["no_shade"].astype(bool)], stops[stops["no_shade"].astype(bool)]
        ax.scatter(shaded.geometry.x, shaded.geometry.y, s=5, color="#4575b4", alpha=0.7, label=f"some shade ({len(shaded):,})")
        ax.scatter(bare.geometry.x, bare.geometry.y, s=7, color="#d73027", label=f"no shade at 10:00, 13:00 and 16:00 ({len(bare):,})")
        base_map(ax, d, f"Bus stops: {len(bare) / len(stops):.0%} stand in the sun all day (15 July)", labels=False)
        ax.legend(fontsize=8, loc="lower left", framealpha=0.9)
        ax = axes[0, 1]
        im = ax.imshow(read("walk_to_metro_sun_share") * 100, extent=EXTENT, cmap="YlOrRd", vmin=20, vmax=100)
        base_map(ax, d, "Share of the walk to the nearest metro station that is in the sun, 16:00 (%)", labels=False)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
        ax = axes[1, 0]
        t = pd.DataFrame(act["open_places"]).sort_values("no_shade_share")
        labels = {"bus_stop": "bus stops", "school": "school grounds", "kindergarten": "kindergarten grounds", "playground": "playgrounds"}
        ax.barh([labels[k] for k in t["kind"]], t["no_shade_share"] * 100, color="#d73027")
        for i, r in enumerate(t.itertuples()):
            ax.text(r.no_shade_share * 100 + 0.6, i, f"{int(r.no_shade):,} of {int(r.places):,}", va="center", fontsize=9)
        ax.set_xlim(0, t["no_shade_share"].max() * 100 * 1.25)
        ax.set_xlabel("places with less than 10 % of the open ground in shade, %")
        pk = act["parking"]
        ax.set_title(f"Where people wait or play in the sun. Car parks: {pk['area_ha']:,.0f} ha, {pk['treeless_area_share']:.0%} of it treeless", fontsize=10)
        ax = axes[1, 1]
        w = pd.DataFrame(act["walks"]["access"])
        w = w[w["hour"] == "16:00"]
        dest = list(dict.fromkeys(w["destination"]))
        x = np.arange(len(dest))
        first = w[w["sun_penalty"] == w["sun_penalty"].min()].set_index("destination").loc[dest]
        strong = w[w["sun_penalty"] == w["sun_penalty"].max()].set_index("destination").loc[dest]
        for k, (vals, lab, col) in enumerate(((first["sun_share_shortest"], "shortest walk", "#d73027"),
                                              (first["sun_share_cool_route"], "cool route (a metre of sun = 2 m)", "#fdae61"),
                                              (strong["sun_share_cool_route"], "cool route (a metre of sun = 4 m)", "#abd9e9"))):
            ax.bar(x + (k - 1) * 0.27, vals * 100, 0.26, color=col, label=lab)
            for xi, v in zip(x + (k - 1) * 0.27, vals * 100):
                ax.text(xi, v + 0.8, f"{v:.0f}", ha="center", fontsize=8)
        ax.set_xticks(x, [f"{k}\n({first.loc[k, 'residents_within_walk_share']:.0%} of residents within {act['walks']['walk_m']} m)" for k in dest], fontsize=8)
        ax.set_ylabel("share of the walk in the sun at 16:00, %")
        ax.set_ylim(0, 85)
        ax.set_title("Routing around the sun helps little: shade has to be built", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(FIG / "shade_actions.png", dpi=140)
        plt.close(fig)

    # 12. published studies of Tashkent (only if step 10b has been run)
    if (TABLES / "published_tashkent.json").exists():
        pub = json.loads((TABLES / "published_tashkent.json").read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
        ax = axes[0]
        a = pub["muslimbekov_2026"]
        keys = list(a["published"])
        names = ["urban pixels,\nmean LST", "vegetated pixels,\nmean LST", "urban minus\nvegetated", "city mean minus\nvegetated"]
        x = np.arange(len(keys))
        ax.bar(x - 0.2, [a["published"][k] for k in keys], 0.38, color="#bdbdbd", label="published (Muslimbekov et al. 2026)")
        ax.bar(x + 0.2, [a["ours"][0][k] for k in keys], 0.38, color="#d94801", label=f"ours, same thresholds ({a['ours'][0]['scenes']} scenes)")
        for xi, k in zip(x, keys):
            ax.text(xi - 0.2, a["published"][k] + 0.6, f"{a['published'][k]:.2f}", ha="center", fontsize=8)
            ax.text(xi + 0.2, a["ours"][0][k] + 0.6, f"{a['ours'][0][k]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, names, fontsize=8)
        ax.set_ylabel("deg C")
        ax.set_ylim(0, 56)
        ax.set_title("Summer 2025 composite: urban against vegetated pixels", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax = axes[1]
        arch = pd.read_csv(TABLES / "archive_scenes.csv")
        hb = pd.DataFrame(pub["hydromet_2026"]["scenes"])
        used = arch["date"].isin(hb.loc[hb["in_our_archive"], "date"])
        ax.scatter(arch.loc[~used, "air_temp_overpass_c"], arch.loc[~used, "lst_median_c"], s=14, color="#9e9e9e", label="our archive, 2013-2026")
        ax.scatter(arch.loc[used, "air_temp_overpass_c"], arch.loc[used, "lst_median_c"], s=45, color="#d94801", zorder=3,
                   label="scenes used in the published period means")
        for r in arch[used].itertuples():
            ax.annotate(r.date, (r.air_temp_overpass_c, r.lst_median_c), xytext=(4, -9), textcoords="offset points", fontsize=7)
        wth = pub["hydromet_2026"]["weather"]
        ax.set_xlabel("air temperature at the overpass, deg C")
        ax.set_ylabel("city median LST of the scene, deg C")
        ax.set_title(f"A single scene follows the weather of its day (r = {wth['r_lst_vs_air_temperature']:.2f}, {wth['scenes']} scenes)", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax = axes[2]
        c = pd.DataFrame(pub["nurjanah_2026"]["ours_by_year"])
        ax.plot(c["year"], c["sparse_km2"], marker="o", color="#6a3d9a")
        rates, rpub = pub["nurjanah_2026"]["ours_rate_three_year_median_pct_per_year"], pub["nurjanah_2026"]["published"]["rate_pct_per_year"]
        for per_, v in rates.items():
            y0, y1 = (int(t) for t in per_.split("-"))
            ax.axvspan(y0, y1, color="#f0f0f0" if y0 != 2017 else "#fde0dd", zorder=0)
            ax.text((y0 + y1) / 2, c["sparse_km2"].min() - 6, f"ours {v:+.1f} %/yr" + (f"\npublished built-up\n{rpub[per_]:+.2f} %/yr" if per_ in rpub else ""),
                    ha="center", va="top", fontsize=8)
        ax.set_ylim(c["sparse_km2"].min() - 45, c["sparse_km2"].max() + 10)
        ax.set_ylabel("city land with a summer NDVI below 0.2, km2")
        ax.set_title("Vegetation was lost fastest in 2017-2022, when built-up growth peaked", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / "published_studies.png", dpi=140)
        plt.close(fig)

    # 13. ground measurements and green spaces (only if steps 10b and 12c have been run)
    green_file = TABLES / "green_spaces_summary.json"
    pub_file = TABLES / "published_tashkent.json"
    if green_file.exists() and pub_file.exists() and "mukhamedjanov_2024" in json.loads(pub_file.read_text(encoding="utf-8")):
        from .s10b_published import FIELD_MONTHS, REFERENCE
        pub = json.loads(pub_file.read_text(encoding="utf-8"))
        gs = json.loads(green_file.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(2, 2, figsize=(15, 11))
        ax = axes[0, 0]
        field = pd.read_csv(REFERENCE / "mukhamedjanov_2024_green_spaces.csv")
        y = field[list(FIELD_MONTHS.values())].mean(axis=1)
        line = gs["field_line"]
        xs = np.array([0, 90])
        ax.axhline(0, color="#636363", lw=0.8)
        ax.scatter(field["canopy_pct"], y, s=np.sqrt(field["area_ha"]) * 60, color="#238b45", alpha=0.75, edgecolor="white", label="one green space (size: area)")
        ax.plot(xs, line["intercept_c"] + line["c_per_10pp_canopy"] / 10 * xs, color="#00441b", lw=1.6,
                label=f"{line['c_per_10pp_canopy']:.2f} deg C per 10 points of canopy (r2 = {line['r2']:.2f})")
        for v, lab in ((line["no_effect_at_canopy_pct"], "no effect"), (gs["cool_canopy_share"] * 100, "target of the paper")):
            ax.axvline(v, color="#9e9e9e", ls="--", lw=0.9)
            ax.text(v + 1, 3.6, f"{lab}\n{v:.0f} %", fontsize=8, va="top")
        ax.set_xlabel("tree canopy over the green space, % (field survey)")
        ax.set_ylabel("air at 1.5 m in the shade minus the forecast of the day, deg C")
        ax.set_title("Measured on the ground in Tashkent, summer 2022\n(Mukhamedjanov, Isamukhamedova and Tang 2024; our fit)", fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
        ax = axes[0, 1]
        cls = pd.read_csv(TABLES / "green_spaces_by_class.csv")
        x = np.arange(len(cls))
        ax.axhline(0, color="#636363", lw=0.8)
        ax.bar(x - 0.2, cls["mean_landsat_anomaly_c"], 0.38, color="#2b8cbe", label="surface from orbit (Landsat anomaly, sites of 1 ha or more)")
        ax.bar(x + 0.2, cls["mean_field_rule_air_contrast_c"], 0.38, color="#d94801", label="air in the shade, predicted by the field line")
        for xi, r in zip(x, cls.itertuples()):
            ax.text(xi - 0.2, r.mean_landsat_anomaly_c - 0.25, f"{r.mean_landsat_anomaly_c:+.1f}", ha="center", va="top", fontsize=8)
            ax.text(xi + 0.2, r.mean_field_rule_air_contrast_c + (0.15 if r.mean_field_rule_air_contrast_c > 0 else -0.25), f"{r.mean_field_rule_air_contrast_c:+.1f}",
                    ha="center", va="bottom" if r.mean_field_rule_air_contrast_c > 0 else "top", fontsize=8)
        ax.set_xticks(x, [f"{r.canopy_class}\n{r.green_spaces:.0f} sites, {r.area_ha:.0f} ha" for r in cls.itertuples()], fontsize=8)
        ax.set_ylim(cls["mean_landsat_anomaly_c"].min() - 1.5, cls["mean_field_rule_air_contrast_c"].max() + 1.5)
        ax.set_ylabel("deg C")
        u = gs["under_break_even"]
        ax.set_title(f"{gs['green_spaces']} mapped parks and gardens by canopy class: {u['share_of_area']:.0%} of the park area\n"
                     f"is under {gs['break_even_canopy_share']:.0%} canopy - cool from orbit, not in the shade", fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
        ax = axes[1, 0]
        d = pd.DataFrame(pub["fayzullaev_2024"]["scenes"])
        for col, lab, colr in (("published_km2", "published (Fayzullaev 2024)", "#737373"), ("ours_without_cropland_km2", "ours, same scenes and threshold, cropland removed", "#238b45"),
                               ("ours_km2", "ours, all land", "#74c476")):
            ax.plot(d["year"], d[col] / d[col].iloc[0] * 100, marker="o", color=colr, label=f"{lab}: {d[col].iloc[0]:.0f} to {d[col].iloc[-1]:.0f} km2")
        ax.set_xticks(d["year"])
        ax.set_ylim(40, 105)
        ax.set_ylabel("green area (NDVI above 0.33), first scene = 100")
        ra = pub["fayzullaev_2024"]["district_rank_agreement"]["ours_green_share_same_scene"]["rho"]
        ax.set_title(f"Green area of the city on three June scenes; districts rank alike (rho = {ra:.2f})", fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
        ax = axes[1, 1]
        gd = pd.read_csv(TABLES / "green_by_district.csv")
        norm = gs["districts"]["norm_m2_per_resident"]
        ax.axvline(norm, color="#9e9e9e", ls="--", lw=0.9)
        ax.text(norm + 0.4, gd["residents_within_walk_of_park_share"].max() * 100, f"planning norm\n{norm:.0f} m2", fontsize=8, va="top")
        ax.scatter(gd["published_green_m2_per_resident_2022"], gd["residents_within_walk_of_park_share"] * 100,
                   s=gd["residents_2025"] / 1500, color=np.where(gd["meets_norm_on_paper"] & (gd["residents_within_walk_of_park_share"] < 0.10), "#d94801", "#6a51a3"), alpha=0.8)
        for r in gd.itertuples():
            # three neighbours on the plot: the label of one of them goes to the left of its point
            left = r.district == "Chilonzor"
            ax.annotate(r.district, (r.published_green_m2_per_resident_2022, r.residents_within_walk_of_park_share * 100),
                        xytext=(-9, 3) if left else (6, 3), ha="right" if left else "left", textcoords="offset points", fontsize=8)
        ax.set_xlabel("green space per resident in 2022, m2 (Fayzullaev 2024)")
        ax.set_xlim(gd["published_green_m2_per_resident_2022"].min() - 2, gd["published_green_m2_per_resident_2022"].max() + 5)
        ax.set_ylabel(f"residents with a park of 1 ha or more within {gs['districts']['walk_m']} m on foot, %")
        rho = gs["districts"]["rank_against_walking_access"]["published_green_m2_per_resident_2022"]["rho"]
        ax.set_title(f"Square metres per resident do not tell who can walk to a park (rho = {rho:+.2f})", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / "ground_check.png", dpi=140)
        plt.close(fig)
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
