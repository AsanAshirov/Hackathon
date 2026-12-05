"""Step 7 - from a heat map to a ranked list of places.

Two rankings are published side by side because they answer different questions:

  A. Heat hazard ranking (outputs/tables/hotspots_ranked.csv, built in step 4)
     persistent hotspot patches ordered by degree-hectares. Contains the industrial
     and logistics zones the brief expects. "Requires field survey."

  B. People-weighted cooling priority, 0-100, on a 300 m grid (this script)
        H  heat        mean of the percentile ranks of the mean LST anomaly and of the hot frequency
        E  exposure    percentile rank of population density (WorldPop 2026)
        G  green gap   mean of the percentile ranks of (1 - tree canopy share) and of the
                       distance to the nearest green space of >= 1 ha (capped at 1 km)
        score = 100 * (H * E * G) ** (1/3)
     A geometric mean requires all three to be high: a hot but empty field does not
     top the list, and neither does a dense but cool, leafy block.

Equal weights are the default; their influence is tested with 1000 random weight
vectors (Dirichlet) and cells that stay in the top decile in >= 90 % of the draws
are flagged "robust".
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats
from shapely.geometry import box

from . import config as C
from .grid import GRID, block_reduce
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS, write_raster
from .s05_features import read_out

P = C.PRIORITY_FACTOR
SEED = 42

ACTIONS = {
    "protect": "Protect existing canopy",
    "operational": "Operational site (airfield): no greening target; heat safety for staff",
    "temporary": "Construction site: temporary heat source, re-check after completion; require shade and trees in the design",
    "cool_roof": "Cool roofs (no water needed); verify on site - metal roofs bias LST",
    "survey": "Survey first; interim ground cover or planting if the use is permanent",
    "shade_sealed": "Shade trees with irrigation; shade structures over parking and stops",
    "street_trees": "Street-tree rows, pocket parks, shade at schools and playgrounds",
    "new_green": "New green space or greened canal corridor within 300 m",
    "monitor": "Monitor",
}


def pct_rank(v: np.ndarray) -> np.ndarray:
    return stats.rankdata(v, method="average") / len(v)


def cell(name_or_arr, func=np.nanmean) -> np.ndarray:
    a = load_layer(name_or_arr) if isinstance(name_or_arr, str) else name_or_arr
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        return block_reduce(a.astype("float32"), P, func)


def action_class(r: pd.Series) -> str:
    if r["canopy_frac"] >= 0.30 and r["H"] < 0.40:
        return "protect"
    if r["H"] < 0.50:
        return "monitor"
    if r["airfield_frac"] >= 0.40:
        return "operational"
    if r["construction_frac"] >= 0.40:
        return "temporary"
    if r["industrial_frac"] >= 0.40 or r["bldg_large_frac"] >= 0.20:
        return "cool_roof"
    if r["open_ground"] >= 0.50 and r["bldg_frac"] < 0.10:
        return "survey"
    if r["E"] >= 0.60 and r["canopy_frac"] < 0.15:
        return "street_trees"
    if r["sealed_open"] >= 0.45 and r["canopy_frac"] < 0.12:
        return "shade_sealed"
    if r["dist_park_m"] > 300:
        return "new_green"
    return "street_trees" if r["canopy_frac"] < 0.15 else "monitor"


def sensitive_sites(dnames: dict) -> pd.DataFrame:
    """Mean LST anomaly within ~100 m of schools, kindergartens, hospitals, clinics, playgrounds."""
    g = gpd.read_parquet(C.INTERIM / "osm" / "sensitive.parquet")
    g = g[g["kind"].isin(["school", "kindergarten", "hospital", "clinic", "playground", "nursing_home",
                          "social_facility", "university", "college"])].to_crs(C.CRS)
    g["geometry"] = g.geometry.representative_point()
    g = g.drop_duplicates(subset=["kind", "name", "geometry"])
    anomaly, freq = read_out("mean_anomaly_c"), read_out("hot_frequency")
    district, canopy = load_layer("district_id"), load_layer("canopy_frac")
    from scipy import ndimage
    k = 7  # 7 x 7 pixels of 30 m = 210 m window ~ 100 m around the site
    def focal(a):
        ok = np.isfinite(a)
        num = ndimage.uniform_filter(np.where(ok, a, 0.0), k, mode="nearest")
        den = ndimage.uniform_filter(ok.astype(float), k, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)
    a100, f100, c100 = focal(anomaly), focal(freq), focal(canopy)
    col = ((g.geometry.x - GRID.left) / GRID.res).astype(int).to_numpy()
    row = ((GRID.top - g.geometry.y) / GRID.res).astype(int).to_numpy()
    inside = (row >= 0) & (row < GRID.height) & (col >= 0) & (col < GRID.width)
    g, row, col = g[inside].copy(), row[inside], col[inside]
    g["district"] = [dnames.get(int(d)) for d in district[row, col]]
    g["anomaly_100m_c"] = a100[row, col]
    g["hot_frequency_100m"] = f100[row, col]
    g["canopy_share_100m"] = c100[row, col]
    g = g[g["district"].notna() & g["anomaly_100m_c"].notna()]
    g["rank_in_kind"] = g.groupby("kind")["anomaly_100m_c"].rank(ascending=False, method="first").astype(int)
    out = g.to_crs("EPSG:4326")
    out["lon"], out["lat"] = out.geometry.x.round(5), out.geometry.y.round(5)
    cols = ["feature_id", "kind", "name", "name_en", "name_ru", "name_uz", "district", "anomaly_100m_c",
            "hot_frequency_100m", "canopy_share_100m", "rank_in_kind", "lon", "lat", "geometry"]
    out = out[cols].sort_values("anomaly_100m_c", ascending=False)
    out.to_file(VECTORS / "sensitive_sites.geojson", driver="GeoJSON")
    pd.DataFrame(out.drop(columns="geometry")).to_csv(TABLES / "sensitive_sites.csv", index=False)
    return pd.DataFrame(out.drop(columns="geometry"))


def main() -> None:
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    district30 = load_layer("district_id").astype(int)
    city = district30 > 0
    land = city & (load_layer("water_frac") < 0.5)

    g300 = GRID.coarsen(P)
    rows, cols = np.indices(g300.shape)
    d = {
        "land_share": cell(land.astype("float32"), np.mean),
        "anomaly_c": cell(np.where(land, read_out("mean_anomaly_c"), np.nan)),
        "hot_frequency": cell(np.where(land, read_out("hot_frequency"), np.nan)),
        "hotspot_share": cell(((read_out("persistent_hotspot") > 0) & land).astype("float32"), np.mean),
        "population": cell(np.where(city, load_layer("pop_per_cell"), 0.0), np.nansum),
        "canopy_frac": cell("canopy_frac"), "dist_park_m": cell("dist_park_m"),
        "bldg_frac": cell("bldg_frac"), "bldg_large_frac": cell("bldg_large_frac"),
        "industrial_frac": cell("industrial_frac"), "road_frac": cell("road_frac"),
        "airfield_frac": cell("airfield_frac"), "construction_frac": cell("construction_frac"),
        "wc_built": cell("wc_built"), "wc_bare": cell("wc_bare"), "wc_crop": cell("wc_crop"), "wc_grass": cell("wc_grass"),
    }
    h, w = (GRID.height // P) * P, (GRID.width // P) * P
    blocks = district30[:h, :w].reshape(h // P, P, w // P, P).swapaxes(1, 2).reshape(h // P, w // P, P * P)
    d["district_id"] = np.apply_along_axis(lambda v: np.bincount(v, minlength=13)[1:].argmax() + 1
                                           if v.max() > 0 else 0, 2, blocks)
    df = pd.DataFrame({k: v.ravel() for k, v in d.items()})
    df["row"], df["col"] = rows.ravel(), cols.ravel()
    df = df[(df["land_share"] >= 0.5) & df["anomaly_c"].notna() & (df["district_id"] > 0)].reset_index(drop=True)
    df["district"] = df["district_id"].map(dnames)
    df["pop_density_km2"] = df["population"] / (df["land_share"] * (g300.res ** 2) / 1e6)
    df["open_ground"] = df[["wc_bare", "wc_crop", "wc_grass"]].sum(1)
    df["sealed_open"] = (df["wc_built"] - df["bldg_frac"]).clip(lower=0)

    df["H"] = (pct_rank(df["anomaly_c"]) + pct_rank(df["hot_frequency"].fillna(0))) / 2
    df["E"] = pct_rank(df["pop_density_km2"])
    df["G"] = (pct_rank(1 - df["canopy_frac"]) + pct_rank(df["dist_park_m"].clip(upper=1000))) / 2
    comp = df[["H", "E", "G"]].to_numpy()
    df["priority_score"] = 100 * comp.prod(1) ** (1 / 3)
    df["priority_score_arithmetic"] = 100 * comp.mean(1)
    df["priority_rank"] = df["priority_score"].rank(ascending=False, method="first").astype(int)

    # ---- weight sensitivity ---------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    weights = rng.dirichlet(np.ones(3), 1000)
    logc = np.log(np.clip(comp, 1e-6, None))
    base = df["priority_score"].to_numpy()
    top = base >= np.quantile(base, 0.9)
    in_top = np.zeros(len(df))
    rhos, jacs = [], []
    for wv in weights:
        s = np.exp(logc @ wv)
        t = s >= np.quantile(s, 0.9)
        in_top += t
        rhos.append(stats.spearmanr(s, base).statistic)
        jacs.append((t & top).sum() / (t | top).sum())
    df["top_decile_frequency"] = in_top / len(weights)
    df["robust_priority"] = (df["top_decile_frequency"] >= 0.9) & top
    arith_top = df["priority_score_arithmetic"] >= df["priority_score_arithmetic"].quantile(0.9)
    sens = dict(
        n_cells=int(len(df)), cell_size_m=int(g300.res), n_weight_draws=len(weights),
        spearman_vs_equal_weights=dict(median=float(np.median(rhos)), p05=float(np.percentile(rhos, 5)),
                                       min=float(np.min(rhos))),
        top_decile_jaccard_vs_equal_weights=dict(median=float(np.median(jacs)), p05=float(np.percentile(jacs, 5)),
                                                 min=float(np.min(jacs))),
        robust_cells=int(df["robust_priority"].sum()), top_decile_cells=int(top.sum()),
        robust_share_of_top_decile=float(df["robust_priority"].sum() / top.sum()),
        geometric_vs_arithmetic=dict(spearman=float(stats.spearmanr(base, df["priority_score_arithmetic"]).statistic),
                                     top_decile_jaccard=float((top & arith_top).sum() / (top | arith_top).sum())),
        hazard_only_vs_priority_top_decile_jaccard=float(
            ((df["H"] >= df["H"].quantile(0.9)) & top).sum() / ((df["H"] >= df["H"].quantile(0.9)) | top).sum()),
    )

    df["action_key"] = df.apply(action_class, axis=1)
    df["action"] = df["action_key"].map(ACTIONS)
    df["priority_class"] = pd.cut(df["priority_score"], [0, 40, 55, 70, 85, 100.01], right=False,
                                  labels=["very low", "low", "medium", "high", "very high"]).astype(str)

    # ---- outputs ----------------------------------------------------------------------------
    geoms = [box(g300.left + c * g300.res, g300.top - (r + 1) * g300.res,
                 g300.left + (c + 1) * g300.res, g300.top - r * g300.res) for r, c in zip(df["row"], df["col"])]
    keep = ["priority_rank", "priority_score", "priority_class", "robust_priority", "top_decile_frequency", "district",
            "H", "E", "G", "anomaly_c", "hot_frequency", "hotspot_share", "population", "pop_density_km2",
            "canopy_frac", "dist_park_m", "bldg_frac", "industrial_frac", "road_frac", "action_key", "action",
            "priority_score_arithmetic"]
    gdf = gpd.GeoDataFrame(df[keep].round(4), geometry=geoms, crs=C.CRS).sort_values("priority_rank")
    cen = gdf.geometry.centroid.to_crs("EPSG:4326")
    gdf["lon"], gdf["lat"] = cen.x.round(5), cen.y.round(5)
    gdf.to_crs("EPSG:4326").to_file(VECTORS / "priority_grid.geojson", driver="GeoJSON")
    pd.DataFrame(gdf.drop(columns="geometry")).to_csv(TABLES / "priority_ranked.csv", index=False)

    full = np.full(g300.shape, np.nan, "float32")
    full[df["row"], df["col"]] = df["priority_score"]
    ras = np.full(GRID.shape, np.nan, "float32")
    big = np.kron(full, np.ones((P, P), "float32"))
    ras[: big.shape[0], : big.shape[1]] = big
    write_raster("priority_score", ras, desc="People-weighted cooling priority 0-100 (300 m cells)")

    by_d = df.groupby("district").agg(
        cells=("priority_score", "size"), mean_priority=("priority_score", "mean"),
        very_high_cells=("priority_score", lambda s: int((s >= 85).sum())),
        robust_cells=("robust_priority", "sum"), population=("population", "sum"),
        population_in_top_decile=("population", lambda s: float(s[top[s.index]].sum())),
    ).sort_values("mean_priority", ascending=False)
    by_d.to_csv(TABLES / "priority_by_district.csv")
    actions = df[top].groupby("action")["priority_score"].agg(["size", "mean"]).sort_values("size", ascending=False)
    sens["actions_in_top_decile"] = actions["size"].to_dict()
    sens["population_in_top_decile"] = float(df.loc[top, "population"].sum())
    sens["population_total"] = float(df["population"].sum())
    (TABLES / "priority_summary.json").write_text(json.dumps(sens, indent=2, default=float))

    print(f"priority grid: {len(df):,} cells of {g300.res:.0f} m")
    print(gdf.head(12)[["priority_rank", "priority_score", "district", "anomaly_c", "pop_density_km2", "canopy_frac",
                        "robust_priority", "action_key"]].round(2).to_string(index=False))
    print("\nby district:\n", by_d.round(1).to_string())
    print("\nactions in the top decile:\n", actions.round(1).to_string())
    print("\nweight sensitivity:", json.dumps({k: sens[k] for k in ("spearman_vs_equal_weights",
          "top_decile_jaccard_vs_equal_weights", "robust_share_of_top_decile", "geometric_vs_arithmetic",
          "hazard_only_vs_priority_top_decile_jaccard")}, indent=1, default=float))

    sites = sensitive_sites(dnames)
    print(f"\nsensitive sites scored: {len(sites)}")
    print(sites.groupby("kind")["anomaly_100m_c"].agg(["size", "median", "max"]).round(2).to_string())
    hot_sites = sites[sites["kind"].isin(["school", "kindergarten", "hospital"])].head(10)
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print(hot_sites[["kind", "name", "district", "anomaly_100m_c", "canopy_share_100m"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
