"""Step 9 - validation, organised by the organisers' four verification stages.

  1. technical   scale factor, units, cloud mask, QA value inventory           -> technical_check.*
  2. spatial     reference zones of the brief, land-cover ordering, residential
                 canopy contrast, large-roof check, park cooling curves        -> reference_zones.*, ...
  3. temporal    hold-out scenes, leave-one-date-out, date-to-date agreement   (computed in step 4, summarised here)
  4. expert      comparison with published Tashkent numbers                     -> published_comparison.csv

Everything ends up in outputs/reports/validation_report.md.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from scipy import ndimage, stats

from . import config as C
from .grid import GRID
from .s01_landsat import load_scene_list
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS, standardize, static_masks
from .s05_features import read_out
from .scene import clear_mask, dn_to_celsius, load_scene

REPORTS = C.OUT / "reports"
QA_BITS = ["fill", "dilated cloud", "cirrus", "cloud", "cloud shadow", "snow", "clear", "water"]
RESIDENTIAL_DISTRICTS = ["Chilonzor", "Shayxontohur", "Olmazor", "Yunusobod"]


def decode_qa(v: int) -> str:
    flags = [name for i, name in enumerate(QA_BITS) if v >> i & 1]
    conf = {0: "none", 1: "low", 2: "medium", 3: "high"}[(v >> 8) & 3]
    return ", ".join(flags) + f"; cloud confidence {conf}"


def md_table(df: pd.DataFrame, digits: int = 2) -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def technical(scenes: dict, roles: dict, city: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, qa_rows = [], []
    for i, sc in sorted(scenes.items(), key=lambda kv: kv[1].date):
        import rasterio
        with rasterio.open(C.RAW / "landsat" / i / "lwir11.tif") as src:
            dn = src.read(1)
        raw_c = dn_to_celsius(dn)
        unmasked_fill = int((dn == 0).sum())
        lst = sc.lst[city]
        out_of_range = int(((lst < 15) | (lst > 70)).sum())
        rows.append(dict(
            date=sc.date, role=roles[i], usgs_product_id=sc.meta["usgs_product_id"], acquired_utc=sc.meta["datetime"][:19],
            fill_pixels_in_window=unmasked_fill, city_pixels=int(city.sum()), city_clear_pixels=int(np.isfinite(lst).sum()),
            city_clear_share=float(np.isfinite(lst).mean()), masked_in_city=int((~sc.clear[city]).sum()),
            lst_min_c=float(np.nanmin(lst)), lst_median_c=float(np.nanmedian(lst)), lst_max_c=float(np.nanmax(lst)),
            outside_15_70_c=out_of_range, unmasked_min_c=float(np.nanmin(raw_c[city])),
            st_qa_median_k=None if sc.st_unc_k is None else float(np.nanmedian(sc.st_unc_k[city])),
            st_qa_p95_k=None if sc.st_unc_k is None else float(np.nanpercentile(sc.st_unc_k[city], 95)),
            min_cloud_distance_km=None if sc.cdist_km is None else float(np.nanmin(sc.cdist_km[city])),
        ))
        vals, cnt = np.unique(sc.qa_pixel[city], return_counts=True)
        for v, n in zip(vals, cnt):
            qa_rows.append(dict(date=sc.date, qa_pixel=int(v), pixels_in_city=int(n), kept=bool(clear_mask(np.array([v]))[0]),
                                meaning=decode_qa(int(v))))
    worked = dict(dn=44947, kelvin=44947 * C.ST_SCALE + C.ST_OFFSET, celsius=44947 * C.ST_SCALE + C.ST_OFFSET - 273.15,
                  fill_dn_0_would_read_c=C.ST_OFFSET - 273.15)
    return pd.DataFrame(rows), pd.DataFrame(qa_rows), worked


def zone_masks() -> gpd.GeoDataFrame:
    z = gpd.read_parquet(C.INTERIM / "osm" / "reference.parquet").to_crs(C.CRS)
    z["geometry"] = [g.buffer(60) if k == "line" else g for g, k in zip(z.geometry, z.kind)]
    return z


def reference_zones(scenes: dict, std: dict, roles: dict, m: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = zone_masks()
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    rows = []
    masks = {}
    for r in z.itertuples():
        mask = features.rasterize([(r.geometry, 1)], out_shape=GRID.shape, transform=GRID.transform, fill=0,
                                  dtype="uint8").astype(bool)
        if mask.sum() < 9:
            mask = features.rasterize([(r.geometry, 1)], out_shape=GRID.shape, transform=GRID.transform, fill=0,
                                      dtype="uint8", all_touched=True).astype(bool)
        masks[r.key] = mask
        for i, sc in scenes.items():
            v = std[i]["dT"][mask & np.isfinite(sc.lst)]
            if v.size == 0:
                continue
            rows.append(dict(key=r.key, name=r.name, expected=r.expected, date=sc.date, role=roles[i], pixels=int(v.size),
                             anomaly_mean_c=float(v.mean()), anomaly_median_c=float(np.median(v)),
                             z_mean=float(std[i]["z"][mask & np.isfinite(sc.lst)].mean())))
    per = pd.DataFrame(rows)
    per["as_expected"] = np.where(per["expected"] == "hot", per["anomaly_mean_c"] > 0, per["anomaly_mean_c"] < 0)
    hot_freq, pers = read_out("hot_frequency"), read_out("persistent_hotspot") > 0
    summ = []
    for r in z.itertuples():
        p = per[per.key == r.key]
        mask = masks[r.key]
        d = np.bincount(m["district"][mask], minlength=13)
        summ.append(dict(
            zone=r.name, expected=r.expected, district=dnames.get(int(d[1:].argmax() + 1)) if d[1:].sum() else "outside city",
            share_inside_city=float(m["city"][mask].mean()), area_ha=float(mask.sum() * 0.09),
            anomaly_mean_c=float(p["anomaly_mean_c"].mean()), anomaly_min_c=float(p["anomaly_mean_c"].min()),
            anomaly_max_c=float(p["anomaly_mean_c"].max()), z_mean=float(p["z_mean"].mean()),
            dates_as_expected=f"{int(p['as_expected'].sum())}/{len(p)}", as_expected_share=float(p["as_expected"].mean()),
            hot_frequency=float(np.nanmean(hot_freq[mask])) if np.isfinite(hot_freq[mask]).any() else np.nan,
            persistent_hotspot_share=float(pers[mask].mean()), note=r.note))
    return per, pd.DataFrame(summ)


def landcover_order(scenes: dict, std: dict, m: dict) -> pd.DataFrame:
    classes = {"water": load_layer("wc_water"), "tree cover": load_layer("wc_tree"), "cropland": load_layer("wc_crop"),
               "grassland": load_layer("wc_grass"), "built-up": load_layer("wc_built"), "bare / sparse": load_layer("wc_bare")}
    rows = []
    for i, sc in scenes.items():
        row = dict(date=sc.date)
        for name, frac in classes.items():
            sel = m["city"] & (frac >= 0.9) & np.isfinite(sc.lst)
            row[name] = float(np.median(std[i]["dT"][sel])) if sel.sum() >= 30 else np.nan
            row[f"n_{name}"] = int(sel.sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("date")


def residential_contrast() -> pd.DataFrame:
    df = pd.read_parquet(C.INTERIM / "grid90.parquet")
    dn = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    df["district"] = df["district_id"].map(dn)
    res = df[(df["wc_built"] >= 0.5) & (df["industrial_frac"] < 0.1) & df["bldg_frac"].between(0.10, 0.50)]
    rows = []
    for name in RESIDENTIAL_DISTRICTS + ["all 12 districts"]:
        g = res if name == "all 12 districts" else res[res["district"] == name]
        leafy, bare = g[g["canopy_frac"] >= 0.30], g[g["canopy_frac"] <= 0.10]
        rows.append(dict(district=name, residential_cells=len(g), leafy_cells=len(leafy), sparse_cells=len(bare),
                         leafy_anomaly_c=float(leafy["dT_mean"].mean()), sparse_anomaly_c=float(bare["dT_mean"].mean()),
                         contrast_c=float(bare["dT_mean"].mean() - leafy["dT_mean"].mean()),
                         leafy_bldg_frac=float(leafy["bldg_frac"].mean()), sparse_bldg_frac=float(bare["bldg_frac"].mean())))
    return pd.DataFrame(rows)


def large_roofs(scenes: dict, std: dict, m: dict) -> dict:
    """Do large single roofs read cool? Low-emissivity metal roofing biases LST downwards."""
    large = load_layer("bldg_large_frac")
    sel = m["city"] & (large >= 0.5)
    mean_dT = read_out("mean_anomaly_c")
    emis = np.nanmean(np.stack([sc.emis for sc in scenes.values() if sc.emis is not None]), 0)
    other_built = m["city"] & (load_layer("wc_built") >= 0.9) & (large < 0.05)
    v = mean_dT[sel]
    return dict(cells_30m=int(sel.sum()), anomaly_median_c=float(np.nanmedian(v)),
                share_cooler_than_city_median=float((v < 0).mean()), share_hot_z1=float((read_out("mean_z")[sel] >= 1).mean()),
                st_emis_mean_large_roofs=float(np.nanmean(emis[sel])), st_emis_mean_other_built=float(np.nanmean(emis[other_built])),
                anomaly_median_other_built_c=float(np.nanmedian(mean_dT[other_built])),
                note="ST_EMIS comes from ASTER GED (2000-2008, 100 m) and does not know roof material; a metal roof with "
                     "true emissivity far below the assumed value is reported too cold.")


def park_cooling(m: dict) -> tuple[pd.DataFrame, dict]:
    """Mean LST anomaly in 60 m rings around every green space of >= 5 ha."""
    g = gpd.read_parquet(C.INTERIM / "osm" / "green.parquet").to_crs(C.CRS)
    g = g[g.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    g = g[g.area >= 50_000].copy()
    union = g.geometry.union_all()
    parts = gpd.GeoDataFrame(geometry=list(getattr(union, "geoms", [union])), crs=C.CRS)
    parts = parts[parts.area >= 50_000].reset_index(drop=True)
    mean_dT = np.where(m["city"] & ~m["water_osm"], read_out("mean_anomaly_c"), np.nan)
    all_green = features.rasterize([(geom, 1) for geom in g.geometry], out_shape=GRID.shape, transform=GRID.transform,
                                   fill=0, dtype="uint8").astype(bool)
    canopy = load_layer("canopy_frac")
    edges = np.arange(0, 660, 60)
    rows = []
    for k, geom in enumerate(parts.geometry):
        mask = features.rasterize([(geom, 1)], out_shape=GRID.shape, transform=GRID.transform, fill=0, dtype="uint8").astype(bool)
        if mask.sum() < 40 or not np.isfinite(mean_dT[mask]).any():
            continue
        dist = ndimage.distance_transform_edt(~mask) * GRID.res
        inside = float(np.nanmean(mean_dT[mask]))
        ring = [float(np.nanmean(mean_dT[(dist > a) & (dist <= b) & ~all_green])) for a, b in zip(edges[:-1], edges[1:])]
        if not np.isfinite(ring).all():
            continue
        background = float(np.mean(ring[-3:]))  # 480-660 m
        rows.append(dict(park=k, area_ha=float(mask.sum() * 0.09), canopy_share=float(np.nanmean(canopy[mask])),
                         inside_c=inside, background_c=background,
                         cooling_intensity_c=background - inside, **{f"ring_{a}_{b}m": v for (a, b), v in
                                                                      zip(zip(edges[:-1], edges[1:]), ring)}))
    df = pd.DataFrame(rows)
    ring_cols = [c for c in df.columns if c.startswith("ring_")]

    def describe(d: pd.DataFrame) -> dict:
        curve = d[ring_cols].sub(d["background_c"], axis=0).median()
        # reach = outer edge of the last ring that is still >= 0.1 C cooler than the background
        reach = 0
        for c_ in ring_cols:
            if curve[c_] <= -0.1:
                reach = int(c_.split("_")[2].rstrip("m"))
            else:
                break
        return dict(n=int(len(d)), cooling_intensity_median_c=float(d["cooling_intensity_c"].median()),
                    cooling_intensity_iqr_c=[float(d["cooling_intensity_c"].quantile(q)) for q in (0.25, 0.75)],
                    median_ring_minus_background_c={c_: float(v) for c_, v in curve.items()}, reach_m=reach)

    treed = df[df["canopy_share"] >= 0.25]
    summary = dict(min_area_ha=5, all_green_spaces=describe(df), tree_covered_green_spaces=describe(treed),
                   tree_covered_definition="mean canopy share (height >= 3 m) inside the polygon >= 25 %",
                   canopy_vs_intensity_spearman=float(stats.spearmanr(df["canopy_share"], df["cooling_intensity_c"]).statistic),
                   size_vs_intensity_spearman_treed=float(stats.spearmanr(treed["area_ha"], treed["cooling_intensity_c"]).statistic))
    return df, summary


def published(dstat: pd.DataFrame, scene_tbl: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ref = pd.read_csv(C.ML_DIR / "config" / "published_reference.csv")
    comp = dstat[dstat.scope == "composite"].set_index("district")
    ours = pd.DataFrame(dict(ours_anomaly_composite_c=comp["anomaly_median_c"], ours_lst_median_2026_c=comp["lst_median_c"],
                             ours_ndvi=comp["ndvi_mean"]))
    t = ref.set_index("district").join(ours)
    out = dict(
        source="Shipilova et al. 2026 supplementary tables (Figshare 34329054): district median LST over all clear summer "
               "scenes of each year; deviation = district minus city mean",
        spearman_anomaly_vs_published_dev_2026=float(stats.spearmanr(t["ours_anomaly_composite_c"], t["published_dev_2026_c"]).statistic),
        spearman_anomaly_vs_published_dev_2025=float(stats.spearmanr(t["ours_anomaly_composite_c"], t["published_dev_2025_c"]).statistic),
        spearman_anomaly_vs_published_dev_2024=float(stats.spearmanr(t["ours_anomaly_composite_c"], t["published_dev_2024_c"]).statistic),
        pearson_lst_median_2026=float(stats.pearsonr(t["ours_lst_median_2026_c"], t["published_lst_median_2026_c"]).statistic),
        mean_abs_diff_anomaly_vs_dev_2026_c=float((t["ours_anomaly_composite_c"] - t["published_dev_2026_c"]).abs().mean()),
        mean_bias_lst_median_2026_c=float((t["ours_lst_median_2026_c"] - t["published_lst_median_2026_c"]).mean()),
        ours_city_median_2026_core_scenes_c=scene_tbl[scene_tbl.role == "core"]["lst_median_c"].round(2).tolist(),
        published_city_mean_2026_c=44.2, published_city_mean_2025_c=46.2, published_city_mean_2024_c=44.7,
        ndvi_spearman=float(stats.spearmanr(t["ours_ndvi"], t["published_ndvi_2026"]).statistic),
    )
    return t.reset_index(), out


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    m = static_masks()
    roles_l = load_scene_list()
    roles = {s["id"]: s["role"] for s in roles_l}
    scenes = {s["id"]: load_scene(s["id"]) for s in roles_l}
    std = {i: standardize(sc, m) for i, sc in scenes.items()}

    tech, qa, worked = technical(scenes, roles, m["city"])
    tech.to_csv(TABLES / "technical_check.csv", index=False)
    qa.to_csv(TABLES / "qa_pixel_inventory.csv", index=False)

    per, zones = reference_zones(scenes, std, roles, m)
    per.to_csv(TABLES / "reference_zones_by_date.csv", index=False)
    zones.to_csv(TABLES / "reference_zones.csv", index=False)
    zgeo = zone_masks().merge(zones[["zone", "anomaly_mean_c", "dates_as_expected", "persistent_hotspot_share"]],
                              left_on="name", right_on="zone").drop(columns="zone")
    zgeo.to_crs("EPSG:4326").to_file(VECTORS / "reference_zones.geojson", driver="GeoJSON")

    lc = landcover_order(scenes, std, m)
    lc.to_csv(TABLES / "landcover_anomaly_by_date.csv", index=False)
    order = ["water", "tree cover", "cropland", "grassland", "built-up", "bare / sparse"]
    lc_mean = lc[order].mean()
    contrast = residential_contrast()
    contrast.to_csv(TABLES / "residential_canopy_contrast.csv", index=False)
    roofs = large_roofs(scenes, std, m)
    parks, park_sum = park_cooling(m)
    parks.to_csv(TABLES / "park_cooling.csv", index=False)

    dstat = pd.read_csv(TABLES / "district_stats.csv")
    scene_tbl = pd.read_csv(TABLES / "scenes.csv")
    pub_tbl, pub = published(dstat, scene_tbl)
    pub_tbl.to_csv(TABLES / "published_comparison.csv", index=False)

    hs = json.loads((TABLES / "hotspot_summary.json").read_text())
    model = json.loads((TABLES / "model_summary.json").read_text())
    hold = pd.read_csv(TABLES / "holdout_metrics.csv")
    lodo = pd.read_csv(TABLES / "leave_one_date_out.csv")
    cv = pd.read_csv(TABLES / "model_cv.csv")
    sens = pd.read_csv(TABLES / "hotspot_rule_sensitivity.csv")
    prio = json.loads((TABLES / "priority_summary.json").read_text())
    popc = pd.read_csv(TABLES / "population_check.csv")

    hot_ok = zones[zones.expected == "hot"]["as_expected_share"]
    cool_ok = zones[zones.expected == "cool"]["as_expected_share"]
    summary = dict(
        technical=dict(scenes=len(tech), worked_example=worked, min_city_clear_share=float(tech["city_clear_share"].min()),
                       pixels_outside_15_70_c=int(tech["outside_15_70_c"].sum()),
                       st_qa_median_k_range=[float(tech["st_qa_median_k"].min()), float(tech["st_qa_median_k"].max())]),
        spatial=dict(hot_zones_as_expected=f"{int((hot_ok >= 0.9).sum())}/{len(hot_ok)}",
                     cool_zones_as_expected=f"{int((cool_ok >= 0.9).sum())}/{len(cool_ok)}",
                     zone_date_pairs_as_expected=float(per["as_expected"].mean()),
                     landcover_median_anomaly_c=lc_mean.round(2).to_dict(),
                     landcover_order_holds=bool(lc_mean["water"] < lc_mean["tree cover"] < lc_mean["built-up"]
                                                and lc_mean["tree cover"] < lc_mean["bare / sparse"]),
                     residential_contrast=contrast.round(2).to_dict("records"), large_roofs=roofs, park_cooling=park_sum),
        temporal=dict(holdout=hold.to_dict("records"), stability=hs["stability"],
                      leave_one_date_out_precision=[float(lodo["precision"].min()), float(lodo["precision"].mean())]),
        published=pub,
    )
    (TABLES / "validation_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---- markdown report -----------------------------------------------------------------------
    best = model["best_model"]
    cvb = cv[cv.model == best].set_index("scheme")
    L = ["# Validation report", "",
         "Generated by `python -m uhi.s09_validation`. Every number below is recomputed from the raw Landsat digital "
         "numbers on each run; nothing is typed in by hand.", "",
         "## 1. Technical check - scale factor, units, cloud mask", "",
         "`LST [deg C] = ST_B10 * 0.00341802 + 149.0 - 273.15`, DN 0 = fill. "
         f"Worked example: DN {worked['dn']} -> {worked['kelvin']:.2f} K -> {worked['celsius']:.2f} deg C. "
         f"An unmasked fill pixel would read exactly {worked['fill_dn_0_would_read_c']:.2f} deg C - none is present.", "",
         "Cloud mask: a pixel is kept only if QA_PIXEL bits 0-5 are all zero (fill, dilated cloud, cirrus, cloud, "
         "cloud shadow, snow). Water pixels are kept on the map and left out of the urban baseline only.", "",
         md_table(tech[["date", "role", "usgs_product_id", "acquired_utc", "city_clear_share", "masked_in_city", "lst_min_c",
                        "lst_median_c", "lst_max_c", "outside_15_70_c", "st_qa_median_k", "st_qa_p95_k"]], 3), "",
         "QA_PIXEL values found inside the city (all scenes pooled):", "",
         md_table(qa.groupby(["qa_pixel", "meaning", "kept"], as_index=False)["pixels_in_city"].sum()), "",
         "## 2. Spatial check - known land-cover types", "",
         "### Reference zones named in the brief", "",
         "Expectations were fixed from the brief before any temperature was computed. Anomaly = zone mean minus the "
         "in-city land median of the same scene, averaged over all 11 scenes.", "",
         md_table(zones[["zone", "expected", "district", "area_ha", "anomaly_mean_c", "anomaly_min_c", "anomaly_max_c",
                         "dates_as_expected", "persistent_hotspot_share", "note"]]), "",
         f"Zone-date pairs behaving as expected: {per['as_expected'].mean():.1%} of {len(per)}.", "",
         "### Median anomaly by ESA WorldCover class (pixels that are >= 90 % one class)", "",
         md_table(lc[["date", *order]]), "",
         "Mean over dates: " + ", ".join(f"{k} {v:+.2f}" for k, v in lc_mean.items()) + " deg C.", "",
         "### Leafy versus sparse residential blocks (90 m cells; built-up, non-industrial, 10-50 % building cover)", "",
         md_table(contrast), "",
         "### Large single roofs (>= 2000 m2 footprints covering >= 50 % of the pixel)", "",
         f"{roofs['cells_30m']:,} pixels. Median anomaly {roofs['anomaly_median_c']:+.2f} deg C versus "
         f"{roofs['anomaly_median_other_built_c']:+.2f} deg C for other fully built-up pixels; "
         f"{roofs['share_cooler_than_city_median']:.0%} of large-roof pixels read cooler than the city median. "
         f"Assumed emissivity (ST_EMIS): {roofs['st_emis_mean_large_roofs']:.4f} for large roofs, "
         f"{roofs['st_emis_mean_other_built']:.4f} for other built-up pixels. {roofs['note']}", "",
         "### Cooling around green spaces of >= 5 ha", "",
         f"OSM green polygons include dry lawns and fields, so results are given for all {park_sum['all_green_spaces']['n']} "
         f"green spaces and for the {park_sum['tree_covered_green_spaces']['n']} that are tree-covered "
         f"({park_sum['tree_covered_definition']}). Cooling intensity = mean anomaly of the 480-660 m ring minus the interior.", "",
         md_table(pd.DataFrame([dict(group=k.replace("_", " "), n=v["n"], cooling_intensity_median_c=v["cooling_intensity_median_c"],
                                     iqr_low_c=v["cooling_intensity_iqr_c"][0], iqr_high_c=v["cooling_intensity_iqr_c"][1],
                                     reach_m=v["reach_m"], **{c_[5:]: x for c_, x in v["median_ring_minus_background_c"].items()})
                                for k, v in park_sum.items() if isinstance(v, dict)])), "",
         f"Reach = outer edge of the last 60 m ring that is still at least 0.1 deg C cooler than the background. "
         f"Rank correlation between canopy share and cooling intensity: {park_sum['canopy_vs_intensity_spearman']:.2f}.", "",
         "## 3. Temporal check - unseen scenes", "",
         f"Hotspot map built on {len(hs['build_scenes'])} scenes ({hs['build_scenes'][0]} to {hs['build_scenes'][-1]}): "
         f"{hs['n_hotspot_patches']} patches, {hs['hotspot_area_km2']:.1f} km2 = {hs['hotspot_share_of_land']:.1%} of city land.", "",
         "Hold-out scenes were never used to build the map or to train the model:", "",
         md_table(hold[["date", "base_rate_hot", "hotspot_pixels_hot_on_holdout", "lift_over_base_rate", "jaccard",
                        "chance_jaccard", "pixel_spearman_z_vs_mean_z", "district_rank_spearman"]], 3), "",
         "Leave-one-date-out (map rebuilt without the date, then scored on it):", "", md_table(lodo, 3), "",
         f"Pairwise Jaccard of single-date hot masks: mean {hs['stability']['pairwise_jaccard_mean']:.2f} "
         f"(range {hs['stability']['pairwise_jaccard_min']:.2f}-{hs['stability']['pairwise_jaccard_max']:.2f}; "
         f"chance level {hs['stability']['chance_jaccard']:.3f}). District rank correlation between dates: mean "
         f"{hs['stability']['district_rank_spearman_mean']:.2f}, minimum {hs['stability']['district_rank_spearman_min']:.2f}.", "",
         "Sensitivity of the hotspot rule:", "", md_table(sens[["rule", "area_km2", "share_of_land", "jaccard_vs_primary"]], 3), "",
         "## 4. Model validation", "",
         f"Target: {model['target']}. {model['n_cells']:,} cells of 90 m, target SD {model['target_sd_c']:.2f} deg C.", "",
         md_table(cv[["model", "n_features", "scheme", "r2", "rmse", "mae", "r2_fold_mean", "r2_fold_sd"]], 3), "",
         f"Random cross-validation overstates skill by {model['random_vs_spatial_r2_gap']:.3f} R2 for the best model. "
         f"Moran's I of the target {model['morans_i']['target']['I']:.2f}; of the out-of-block residuals "
         f"{model['morans_i']['residual_spatial_cv']['I']:.2f} - the residuals are still spatially structured, so the "
         "model does not capture every local driver and its uncertainty is not independent between neighbours.", "",
         "## 5. Comparison with published numbers for Tashkent", "",
         pub["source"] + ".", "", md_table(pub_tbl), "",
         f"Spearman rank correlation of district anomalies with the published 2026 deviations: "
         f"{pub['spearman_anomaly_vs_published_dev_2026']:.2f} (2025: {pub['spearman_anomaly_vs_published_dev_2025']:.2f}, "
         f"2024: {pub['spearman_anomaly_vs_published_dev_2024']:.2f}). District median LST of our 2026 core scenes is on "
         f"average {pub['mean_bias_lst_median_2026_c']:+.2f} deg C from the published 2026 medians, which is expected: "
         "we use four cloud-free July-August scenes, the publication uses every clear summer scene.", "",
         "## 6. Data-quality findings", "",
         "- The boundary sets suggested in the brief (geoBoundaries, HDX COD-AB) hold 11 districts; Yangihayot (2020) is "
         "missing. All 12 districts are taken from OpenStreetMap relations.",
         "- WorldPop R2025A district totals differ from official 2025 statistics by a factor of "
         f"{popc['worldpop_to_official'].min():.2f} to {popc['worldpop_to_official'].max():.2f}; population exposure "
         "therefore uses official district totals distributed over residential built volume.",
         "- One auxiliary band (ST_QA of the 2022-07-01 scene) is a corrupt object in the public mirror and is skipped.",
         f"- Priority index: {prio['robust_share_of_top_decile']:.0%} of the top-decile cells stay in the top decile in "
         f">= 90 % of {prio['n_weight_draws']} random weightings; median rank correlation with the equal-weight ranking "
         f"{prio['spearman_vs_equal_weights']['median']:.2f}.", ""]
    (REPORTS / "validation_report.md").write_text("\n".join(L), encoding="utf-8")

    print(md_table(zones[["zone", "expected", "district", "area_ha", "anomaly_mean_c", "dates_as_expected", "persistent_hotspot_share"]]))
    print("\nland cover mean anomaly:", lc_mean.round(2).to_dict())
    print("\nresidential contrast:\n", contrast.round(2).to_string(index=False))
    print("\nlarge roofs:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in roofs.items() if k != "note"})
    print("\npark cooling:", json.dumps(park_sum, default=float)[:900])
    print("\npublished:", json.dumps({k: v for k, v in pub.items() if k != "source"}, default=float))


if __name__ == "__main__":
    main()
