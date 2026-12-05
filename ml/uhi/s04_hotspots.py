"""Step 4 - LST maps, the hotspot rule, temporal persistence, district statistics.

Hotspot rule (relative, so it transfers to a scene never seen before):

  1. domain      clear land pixels inside the 12 districts on date t
  2. anomaly     dT_t(x) = LST_t(x) - median_domain(LST_t)                [deg C]
  3. z-score     z_t(x)  = dT_t(x) / (1.4826 * MAD_domain(LST_t))
  4. date class  hot: z >= 1, very hot: z >= 2, cool: z <= -1
  5. hotspot     hot in >= 75 % of clear observations (>= 5 observations),
                 connected patch of >= 11 pixels (~1 ha, one native TIRS footprint)

Hold-out scenes (role: holdout in config/scenes.yaml) are never used to build
the map; they are only scored against it at the end of this script.
"""
from __future__ import annotations

import gzip
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from scipy import ndimage, stats
from shapely.geometry import shape

from . import config as C
from .grid import GRID, block_reduce
from .s01_landsat import load_scene_list
from .s03_layers import load as load_layer
from .scene import Scene, load_scene, robust_center_scale

RASTERS = C.OUT / "rasters"
TABLES = C.OUT / "tables"
VECTORS = C.OUT / "vectors"
EIGHT = np.ones((3, 3), bool)


# ----------------------------------------------------------------------------- helpers
def write_raster(name: str, arr: np.ndarray, dtype: str = "float32", nodata=np.nan, desc: str = "") -> None:
    RASTERS.mkdir(parents=True, exist_ok=True)
    with rasterio.open(RASTERS / f"{name}.tif", "w", **GRID.profile(dtype, nodata)) as dst:
        dst.write(arr.astype(dtype), 1)
        dst.set_band_description(1, desc or name)


def static_masks() -> dict:
    district = load_layer("district_id").astype("uint8")
    city = district > 0
    water_osm = load_layer("water_frac") >= 0.5
    return dict(district=district, city=city, water_osm=water_osm)


def standardize(scene: Scene, m: dict) -> dict:
    """Per-scene anomaly and robust z-score against the in-city land baseline."""
    domain = m["city"] & ~m["water_osm"] & ~scene.water_qa & np.isfinite(scene.lst)
    med, sigma = robust_center_scale(scene.lst[domain])
    dT = scene.lst - med
    return dict(domain=domain, median=med, sigma=sigma, sd=float(np.nanstd(scene.lst[domain])),
                dT=dT.astype("float32"), z=(dT / sigma).astype("float32"))


def drop_small_patches(mask: np.ndarray, min_px: int = C.MIN_PATCH_PX) -> np.ndarray:
    lab, n = ndimage.label(mask, structure=EIGHT)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def persistence(hot: np.ndarray, valid: np.ndarray, freq_thr: float = C.PERSIST_FREQ,
                min_obs: int = C.PERSIST_MIN_OBS, min_px: int = C.MIN_PATCH_PX):
    """hot, valid: (T, H, W) bool. Returns frequency map, n observations, persistent mask."""
    nobs = valid.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = np.where(nobs >= min_obs, (hot & valid).sum(0) / np.maximum(nobs, 1), np.nan)
    pers = drop_small_patches(np.nan_to_num(freq, nan=-1) >= freq_thr, min_px)
    return freq.astype("float32"), nobs.astype("uint8"), pers


def jaccard(a: np.ndarray, b: np.ndarray, within: np.ndarray) -> float:
    a, b = a & within, b & within
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def kappa(a: np.ndarray, b: np.ndarray, within: np.ndarray) -> float:
    a, b = a[within], b[within]
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def getis_ord_gi_star(x: np.ndarray, radius: int = 2) -> np.ndarray:
    """Gi* z-scores on a regular grid with a square binary neighbourhood that includes the cell
    itself (Ord & Getis 1995). NaN cells are excluded from sums and counts."""
    ok = np.isfinite(x)
    xv = np.where(ok, x, 0.0)
    n = ok.sum()
    mean = xv.sum() / n
    s = np.sqrt((xv ** 2).sum() / n - mean ** 2)
    size = 2 * radius + 1
    k = np.ones((size, size))
    wx = ndimage.convolve(xv, k, mode="constant")
    w = ndimage.convolve(ok.astype(float), k, mode="constant")  # sum of weights (= sum of squared weights)
    denom = s * np.sqrt((n * w - w ** 2) / (n - 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (wx - mean * w) / denom
    return np.where(ok, g, np.nan)


def air_temperature(date: str, hour_utc: int = 6) -> dict:
    """Air temperature at Tashkent airport (WMO 38457) from the Meteostat hourly files.

    The source of the value is returned with it: 'metar' / 'synop' / 'isd_lite' are station
    observations, 'dwd_mosmix' and similar are model output and must not be read as measurements.
    """
    df = _weather()
    day = df[df["date"] == date]
    if day.empty or day["temp"].notna().sum() == 0:
        return {}
    at = day[day["hour"] == hour_utc]
    ok = len(at) and pd.notna(at["temp"].iloc[0])
    return dict(air_temp_overpass_c=float(at["temp"].iloc[0]) if ok else None,
                air_temp_source=str(at["source"].iloc[0]) if ok else None,
                air_temp_day_max_c=float(day["temp"].max()))


_WEATHER = {}


def _weather() -> pd.DataFrame:
    """Per-year files (with a source column) take precedence over the multi-year bulk file."""
    if "df" in _WEATHER:
        return _WEATHER["df"]
    folder, parts = C.RAW / "weather", []
    for path in sorted(folder.glob("meteostat_hourly_38457_*.csv.gz")):
        d = pd.read_csv(path, usecols=["year", "month", "day", "hour", "temp", "temp_source"])
        d["date"] = pd.to_datetime(d[["year", "month", "day"]]).dt.strftime("%Y-%m-%d")
        parts.append(d.rename(columns=dict(temp_source="source"))[["date", "hour", "temp", "source"]])
    bulk = folder / "meteostat_hourly_38457.csv.gz"
    if bulk.exists():
        cols = ["date", "hour", "temp", "dwpt", "rhum", "prcp", "snow", "wdir", "wspd", "wpgt", "pres", "tsun", "coco"]
        with gzip.open(bulk, "rt") as f:
            d = pd.read_csv(f, names=cols, usecols=["date", "hour", "temp"])
        parts.append(d.assign(source="meteostat bulk (source not given)"))
    df = pd.concat(parts) if parts else pd.DataFrame(columns=["date", "hour", "temp", "source"])
    _WEATHER["df"] = df.dropna(subset=["temp"]).drop_duplicates(["date", "hour"], keep="first")
    return _WEATHER["df"]


def green_reference(scene: Scene, m: dict, canopy_core: np.ndarray) -> np.ndarray:
    """In-city tree-canopy reference: cells whose whole 3x3 neighbourhood is mostly canopy
    (Meta canopy height >= 3 m) and that are green on this date (NDVI >= 0.4)."""
    return m["city"] & canopy_core & (scene.ndvi >= 0.4) & np.isfinite(scene.lst)


# ----------------------------------------------------------------------------- main
def main() -> None:
    for d in (RASTERS, TABLES, VECTORS):
        d.mkdir(parents=True, exist_ok=True)
    m = static_masks()
    city, district = m["city"], m["district"]
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    canopy = load_layer("canopy_frac")
    canopy_core = ndimage.minimum_filter(np.nan_to_num(canopy), size=3) >= 0.5
    pop = load_layer("pop_per_cell")

    roles = load_scene_list()
    scenes = {s["id"]: load_scene(s["id"]) for s in roles}
    role = {s["id"]: s["role"] for s in roles}
    std = {i: standardize(sc, m) for i, sc in scenes.items()}
    build = [i for i in scenes if role[i] != "holdout"]
    holdout = [i for i in scenes if role[i] == "holdout"]
    build.sort(key=lambda i: scenes[i].date)

    # ---- per-scene table + rasters ---------------------------------------------------
    rows = []
    for i, sc in sorted(scenes.items(), key=lambda kv: kv[1].date):
        s = std[i]
        land = s["domain"]
        ref = green_reference(sc, m, canopy_core)
        green_med = float(np.nanmedian(sc.lst[ref])) if ref.sum() >= 50 else np.nan
        s["green_median"], s["green_n"] = green_med, int(ref.sum())
        unc = sc.st_unc_k[city] if sc.st_unc_k is not None else None
        write_raster(f"lst_c_{sc.tag}", sc.lst, desc="Land surface temperature, deg C (ST_B10, QA_PIXEL-masked)")
        write_raster(f"anomaly_c_{sc.tag}", np.where(city, s["dT"], np.nan),
                     desc="LST minus in-city land median of the same scene, deg C")
        rows.append(dict(
            item_id=i, usgs_product_id=sc.meta["usgs_product_id"], role=role[i], date=sc.date,
            time_utc=sc.meta["datetime"][11:19], platform=sc.meta["platform"],
            scene_cloud_cover_pct=sc.meta["scene_cloud_cover"], sun_elevation_deg=sc.meta["sun_elevation"],
            city_clear_share=float(sc.clear[city].mean()),
            lst_min_c=float(np.nanmin(sc.lst[city])), lst_median_c=s["median"], lst_max_c=float(np.nanmax(sc.lst[city])),
            lst_p05_c=float(np.nanpercentile(sc.lst[land], 5)), lst_p95_c=float(np.nanpercentile(sc.lst[land], 95)),
            robust_sigma_c=s["sigma"], sd_c=s["sd"],
            hot_share=float((s["z"][land] >= C.Z_HOT).mean()), very_hot_share=float((s["z"][land] >= C.Z_VERY_HOT).mean()),
            green_ref_median_c=green_med, green_ref_pixels=int(ref.sum()),
            hot_minus_green_c=float(np.nanmean(sc.lst[land & (s["z"] >= C.Z_HOT)]) - green_med),
            st_qa_median_k=None if unc is None else float(np.nanmedian(unc)),
            st_qa_p95_k=None if unc is None else float(np.nanpercentile(unc, 95)),
            **air_temperature(sc.date),
        ))
    scene_tbl = pd.DataFrame(rows)
    scene_tbl.to_csv(TABLES / "scenes.csv", index=False)
    print(scene_tbl[["date", "role", "platform", "city_clear_share", "lst_median_c", "robust_sigma_c", "hot_share",
                     "green_ref_median_c", "st_qa_median_k", "air_temp_overpass_c"]].round(3).to_string(index=False))

    # ---- persistence on the build scenes ---------------------------------------------
    Z = np.stack([std[i]["z"] for i in build])
    DT = np.stack([std[i]["dT"] for i in build])
    LST = np.stack([scenes[i].lst for i in build])
    V = np.stack([std[i]["domain"] for i in build])
    HOT = (Z >= C.Z_HOT) & V
    freq, nobs, pers = persistence(HOT, V)
    freq_vh, _, pers_vh = persistence((Z >= C.Z_VERY_HOT) & V, V)
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        mean_dT = np.nanmean(np.where(V, DT, np.nan), 0)
        mean_z = np.nanmean(np.where(V, Z, np.nan), 0)
        sd_dT = np.nanstd(np.where(V, DT, np.nan), 0)
    land_any = V.any(0)
    core = [i for i in build if role[i] == "core"]
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        lst_core = np.nanmean(np.stack([scenes[i].lst for i in core]), 0)

    cls = np.zeros(GRID.shape, "uint8")  # 0 none, 1 persistent hot, 2 persistent very hot
    cls[pers] = 1
    cls[pers & pers_vh] = 2
    write_raster("hot_frequency", np.where(city, freq, np.nan), desc="Share of clear dates with z >= 1")
    write_raster("mean_anomaly_c", np.where(city, mean_dT, np.nan), desc="Mean LST anomaly over build scenes, deg C")
    write_raster("mean_z", np.where(city, mean_z, np.nan), desc="Mean robust z-score over build scenes")
    write_raster("anomaly_sd_c", np.where(city, sd_dT, np.nan), desc="Between-scene SD of the anomaly, deg C")
    write_raster("n_clear_obs", np.where(city, nobs, 0), "uint8", 255, desc="Number of clear land observations")
    write_raster("persistent_hotspot", cls, "uint8", 255, desc="0 none, 1 persistent hot, 2 persistent very hot")
    write_raster("lst_c_core2026_mean", lst_core, desc="Mean LST over the 2026 core scenes, deg C")

    land_px = int((city & land_any).sum())
    summary = dict(
        build_scenes=[scenes[i].date for i in build], holdout_scenes=[scenes[i].date for i in holdout],
        rule=dict(z_hot=C.Z_HOT, z_very_hot=C.Z_VERY_HOT, freq=C.PERSIST_FREQ, min_obs=C.PERSIST_MIN_OBS,
                  min_patch_px=C.MIN_PATCH_PX, min_patch_ha=C.MIN_PATCH_PX * 0.09),
        city_area_km2=float(city.sum() * 900 / 1e6), land_area_km2=land_px * 900 / 1e6,
        hotspot_area_km2=float(pers.sum() * 900 / 1e6), hotspot_share_of_land=float(pers.sum() / land_px),
        very_hot_area_km2=float((cls == 2).sum() * 900 / 1e6),
        hotspot_mean_anomaly_c=float(np.nanmean(mean_dT[pers])),
        hotspot_minus_green_c=float(np.nanmean([np.nanmean(scenes[i].lst[pers]) - std[i]["green_median"] for i in build])),
        population_in_hotspots=float(np.nansum(pop[pers])), population_city=float(np.nansum(pop[city])),
    )

    # ---- hotspot polygons with a surface type --------------------------------------------
    lab, n_patch = ndimage.label(pers, structure=EIGHT)
    idx = np.arange(1, n_patch + 1)
    mean_of = lambda a: ndimage.mean(np.nan_to_num(a), lab, idx)  # noqa: E731
    feat = {k: mean_of(load_layer(k)) for k in ("wc_built", "wc_bare", "wc_crop", "wc_grass", "wc_tree", "bldg_frac",
                                               "bldg_large_frac", "industrial_frac", "road_frac", "canopy_frac",
                                               "airfield_frac", "construction_frac")}
    ndvi_mean = np.nanmean(np.stack([scenes[i].ndvi for i in core]), 0)
    bsi_mean = np.nanmean(np.stack([scenes[i].bsi for i in core]), 0)
    geoms = {int(v): shape(g) for g, v in features.shapes(lab.astype("int32"), mask=pers, connectivity=8,
                                                           transform=GRID.transform)}
    # features.shapes can split a diagonal-connected patch into several rings: merge by label
    merged: dict[int, list] = {}
    for g, v in features.shapes(lab.astype("int32"), mask=pers, connectivity=8, transform=GRID.transform):
        merged.setdefault(int(v), []).append(shape(g))
    area_px = ndimage.sum(pers, lab, idx)
    dist_major = np.array([np.bincount(district[lab == k], minlength=13).argmax() for k in idx])
    recs = []
    for j, k in enumerate(idx):
        f = {name: float(v[j]) for name, v in feat.items()}
        if f["airfield_frac"] >= 0.5:
            kind = "airfield (apron, runways, dry grass)"
        elif f["construction_frac"] >= 0.5:
            kind = "construction site / brownfield"
        elif f["industrial_frac"] >= 0.5 or f["bldg_large_frac"] >= 0.25:
            kind = "industrial / commercial / large roofs"
        elif f["wc_built"] >= 0.5 and f["bldg_frac"] >= 0.20:
            kind = "dense built-up"
        elif f["wc_built"] >= 0.5:
            kind = "sealed open surface (roads, yards, parking)"
        elif f["wc_bare"] + f["wc_crop"] + f["wc_grass"] >= 0.5:
            kind = "bare ground / dry field / construction"
        else:
            kind = "mixed"
        from shapely.ops import unary_union
        recs.append(dict(
            hotspot_id=int(k), district=dnames.get(int(dist_major[j]), "outside"), surface_type=kind,
            area_ha=float(area_px[j] * 0.09),
            mean_anomaly_c=float(ndimage.mean(np.nan_to_num(mean_dT), lab, k)),
            max_anomaly_c=float(ndimage.maximum(np.nan_to_num(mean_dT), lab, k)),
            mean_hot_frequency=float(ndimage.mean(np.nan_to_num(freq), lab, k)),
            very_hot_share=float(ndimage.mean(cls == 2, lab, k)),
            ndvi=float(ndimage.mean(np.nan_to_num(ndvi_mean), lab, k)),
            bsi=float(ndimage.mean(np.nan_to_num(bsi_mean), lab, k)),
            population=float(ndimage.sum(np.nan_to_num(pop), lab, k)),
            **{f"share_{name}": v for name, v in f.items()},
            geometry=unary_union(merged[int(k)]),
        ))
    hs = gpd.GeoDataFrame(recs, geometry="geometry", crs=C.CRS)
    hs["degree_hectares"] = hs["mean_anomaly_c"] * hs["area_ha"]
    hs["rank_hazard"] = hs["degree_hectares"].rank(ascending=False, method="first").astype(int)
    hs = hs.sort_values("rank_hazard")
    cen = hs.geometry.representative_point().to_crs("EPSG:4326")
    hs["lon"], hs["lat"] = cen.x.round(5), cen.y.round(5)
    hs.to_crs("EPSG:4326").to_file(VECTORS / "hotspots.geojson", driver="GeoJSON")
    pd.DataFrame(hs.drop(columns="geometry")).to_csv(TABLES / "hotspots_ranked.csv", index=False)
    summary["n_hotspot_patches"] = int(n_patch)
    summary["hotspot_area_by_surface_type_ha"] = hs.groupby("surface_type")["area_ha"].sum().round(1).to_dict()
    print(f"\npersistent hotspots: {n_patch} patches, {summary['hotspot_area_km2']:.1f} km2 "
          f"= {summary['hotspot_share_of_land']:.1%} of city land; mean anomaly +{summary['hotspot_mean_anomaly_c']:.2f} C; "
          f"vs green reference +{summary['hotspot_minus_green_c']:.2f} C")
    print(hs.groupby("surface_type")["area_ha"].agg(["count", "sum"]).round(1).to_string())

    # ---- district statistics ------------------------------------------------------------
    airfield = load_layer("airfield_frac") >= 0.5
    drows = []
    for i in sorted(scenes, key=lambda i: scenes[i].date):
        sc, s = scenes[i], std[i]
        for did, name in dnames.items():
            sel = (district == did) & s["domain"]
            v = sc.lst[sel]
            if v.size == 0:
                continue
            total = int((district == did).sum())
            hotpx = int((s["z"][sel] >= C.Z_HOT).sum())
            drows.append(dict(
                district=name, scope=sc.date, role=role[i], n_valid_px=int(v.size), clear_share=float(v.size / total),
                lst_mean_c=float(v.mean()), lst_median_c=float(np.median(v)), lst_p90_c=float(np.percentile(v, 90)),
                lst_p95_c=float(np.percentile(v, 95)), anomaly_median_c=float(np.median(v) - s["median"]),
                vs_green_ref_c=float(np.median(v) - s["green_median"]),
                hot_area_ha=hotpx * 0.09, hot_share=float(hotpx / v.size),
            ))
    for did, name in dnames.items():
        sel = (district == did) & land_any
        v = lst_core[sel]
        v = v[np.isfinite(v)]
        a = mean_dT[sel]
        drows.append(dict(
            district=name, scope="composite", role="build", n_valid_px=int(sel.sum()),
            clear_share=float(sel.sum() / (district == did).sum()),
            lst_mean_c=float(v.mean()), lst_median_c=float(np.median(v)), lst_p90_c=float(np.percentile(v, 90)),
            lst_p95_c=float(np.percentile(v, 95)), anomaly_median_c=float(np.nanmedian(a)),
            anomaly_p90_c=float(np.nanpercentile(a, 90)), anomaly_p95_c=float(np.nanpercentile(a, 95)),
            vs_green_ref_c=float(np.mean([np.nanmedian(scenes[i].lst[sel]) - std[i]["green_median"] for i in build])),
            hot_area_ha=float(pers[sel].sum() * 0.09), hot_share=float(pers[sel].mean()),
            very_hot_area_ha=float((cls[sel] == 2).sum() * 0.09),
            # the airfield is one 4 km2 hotspot inside Sergeli; shown separately so that it does not hide the rest
            hot_area_excl_airfield_ha=float((pers & ~airfield)[sel].sum() * 0.09),
            hot_share_excl_airfield=float((pers & ~airfield)[sel].sum() / max((sel & ~airfield).sum(), 1)),
            mean_hot_frequency=float(np.nanmean(freq[sel])),
            population=float(np.nansum(pop[district == did])), population_in_hotspots=float(np.nansum(pop[sel & pers])),
            canopy_share=float(np.nanmean(canopy[district == did])), ndvi_mean=float(np.nanmean(ndvi_mean[sel])),
        ))
    dstat = pd.DataFrame(drows)
    dstat.to_csv(TABLES / "district_stats.csv", index=False)
    comp = dstat[dstat.scope == "composite"].sort_values("anomaly_median_c", ascending=False)
    print("\ndistrict composite (LST = mean of 2026 core scenes; anomaly/hotspots = all build scenes):")
    print(comp[["district", "lst_median_c", "lst_p95_c", "anomaly_median_c", "anomaly_p95_c", "vs_green_ref_c",
                "hot_area_ha", "hot_share", "canopy_share"]].round(2).to_string(index=False))

    # ---- stability: pairwise agreement between dates ------------------------------------------
    ids = sorted(scenes, key=lambda i: scenes[i].date)
    common = city & np.all([std[i]["domain"] for i in ids], axis=0)
    hot_by = {i: std[i]["z"] >= C.Z_HOT for i in ids}
    jac = pd.DataFrame([[jaccard(hot_by[a], hot_by[b], common) for b in ids] for a in ids],
                       index=[scenes[i].date for i in ids], columns=[scenes[i].date for i in ids])
    jac.to_csv(TABLES / "hot_mask_jaccard.csv")
    kap = pd.DataFrame([[kappa(hot_by[a], hot_by[b], common) for b in ids] for a in ids],
                       index=jac.index, columns=jac.columns)
    kap.to_csv(TABLES / "hot_mask_kappa.csv")
    rk = dstat[dstat.scope != "composite"].pivot(index="district", columns="scope", values="anomaly_median_c")
    rk.corr(method="spearman").to_csv(TABLES / "district_rank_spearman.csv")
    off = jac.values[~np.eye(len(ids), dtype=bool)]
    p = float(np.mean([hot_by[i][common].mean() for i in ids]))
    stab = dict(
        pairwise_jaccard_mean=float(off.mean()), pairwise_jaccard_min=float(off.min()), pairwise_jaccard_max=float(off.max()),
        pairwise_kappa_mean=float(kap.values[~np.eye(len(ids), dtype=bool)].mean()),
        mean_hot_share=p, chance_jaccard=p / (2 - p),
        district_rank_spearman_mean=float(rk.corr(method="spearman").values[~np.eye(rk.shape[1], dtype=bool)].mean()),
        district_rank_spearman_min=float(rk.corr(method="spearman").values.min()),
    )

    # leave-one-date-out: does the map built WITHOUT date t predict the hot mask of date t?
    lodo = []
    for k, i in enumerate(build):
        keep = [j for j in range(len(build)) if j != k]
        _, _, pk = persistence(HOT[keep], V[keep])
        dom = V[k]
        hot_t = HOT[k]
        lodo.append(dict(date=scenes[i].date, precision=float(hot_t[pk & dom].mean()),
                         recall=float(pk[hot_t & dom].mean()), jaccard=jaccard(pk, hot_t, dom),
                         base_rate=float(hot_t[dom].mean())))
    pd.DataFrame(lodo).to_csv(TABLES / "leave_one_date_out.csv", index=False)
    stab["leave_one_date_out_precision_mean"] = float(np.mean([r["precision"] for r in lodo]))

    # ---- hold-out scenes ---------------------------------------------------------------------
    hrows = []
    for i in holdout:
        sc, s = scenes[i], std[i]
        dom = s["domain"]
        hot_t = (s["z"] >= C.Z_HOT) & dom
        base = float(hot_t[dom].mean())
        both = dom & np.isfinite(mean_z)
        dmed_h = dstat[(dstat.scope == sc.date)].set_index("district")["anomaly_median_c"]
        dmed_c = dstat[(dstat.scope == "composite")].set_index("district")["anomaly_median_c"]
        hrows.append(dict(
            date=sc.date, usgs_product_id=sc.meta["usgs_product_id"], base_rate_hot=base,
            hotspot_pixels_hot_on_holdout=float(hot_t[pers & dom].mean()),
            lift_over_base_rate=float(hot_t[pers & dom].mean() / base),
            holdout_hot_inside_hotspot_map=float(pers[hot_t].mean()),
            jaccard=jaccard(pers, hot_t, dom), chance_jaccard=float(base / (2 - base)),
            mean_z_on_holdout_in_hotspots=float(np.nanmean(s["z"][pers & dom])),
            pixel_spearman_z_vs_mean_z=float(stats.spearmanr(s["z"][both][::7], mean_z[both][::7]).statistic),
            district_rank_spearman=float(stats.spearmanr(dmed_h, dmed_c.loc[dmed_h.index]).statistic),
        ))
    hold = pd.DataFrame(hrows)
    hold.to_csv(TABLES / "holdout_metrics.csv", index=False)
    print("\nhold-out scenes (never used to build the map):")
    print(hold.drop(columns="usgs_product_id").round(3).to_string(index=False))

    # ---- sensitivity of the rule ---------------------------------------------------------------
    srows = []
    for zt in (0.5, 1.0, 1.5, 2.0):
        for ft in (0.5, 0.75, 0.9, 1.0):
            _, _, pk = persistence((Z >= zt) & V, V, freq_thr=ft)
            srows.append(dict(rule=f"z>={zt}, freq>={ft}", z=zt, freq=ft, area_km2=pk.sum() * 900 / 1e6,
                              share_of_land=pk.sum() / land_px, jaccard_vs_primary=jaccard(pk, pers, city)))
    # alternative 1: top decile of each scene, same persistence
    thr = np.array([np.nanpercentile(np.where(V[k], LST[k], np.nan), 90) for k in range(len(build))])
    _, _, p_dec = persistence((LST >= thr[:, None, None]) & V, V)
    srows.append(dict(rule="top 10 % of each scene, freq>=0.75", area_km2=p_dec.sum() * 900 / 1e6,
                      share_of_land=p_dec.sum() / land_px, jaccard_vs_primary=jaccard(p_dec, pers, city)))
    # alternative 2: Getis-Ord Gi* (95 %) on the 90 m grid of the mean z-score
    f = C.GRID_FACTOR
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        z90 = block_reduce(np.where(city & land_any, mean_z, np.nan), f, np.nanmean)
    gi = getis_ord_gi_star(z90, radius=2)
    pers90 = block_reduce(pers.astype("float32"), f, np.mean) >= 0.5
    ok90 = np.isfinite(z90)
    # With strong spatial autocorrelation the conventional 95 % threshold flags a third of the city,
    # so stricter thresholds, a false-discovery-rate threshold and an equal-area threshold are reported too.
    pvals = stats.norm.sf(gi[ok90])
    order = np.sort(pvals)
    passed = order <= 0.05 * np.arange(1, order.size + 1) / order.size
    z_fdr = float(stats.norm.isf(order[np.nonzero(passed)[0].max()])) if passed.any() else np.inf
    z_area = float(np.nanquantile(gi[ok90], 1 - pers90[ok90].mean()))
    for label, thr_gi in [("Getis-Ord Gi* >= 1.96 (p < 0.05)", 1.96), ("Getis-Ord Gi* >= 2.58 (p < 0.01)", 2.58),
                          ("Getis-Ord Gi* >= 3.29 (p < 0.001)", 3.29),
                          (f"Getis-Ord Gi* >= {z_fdr:.2f} (FDR 0.05)", z_fdr),
                          (f"Getis-Ord Gi* >= {z_area:.2f} (same area as the primary rule)", z_area)]:
        gi_hot = gi >= thr_gi
        srows.append(dict(rule=label + ", 90 m grid, 450 m window", area_km2=gi_hot.sum() * (30 * f) ** 2 / 1e6,
                          share_of_land=gi_hot.sum() / ok90.sum(), jaccard_vs_primary=jaccard(gi_hot, pers90, ok90),
                          primary_inside_alternative=float(gi_hot[pers90 & ok90].mean())))
    gi30 = np.kron(gi, np.ones((f, f)))
    gi_full = np.full(GRID.shape, np.nan, "float32")
    gi_full[:gi30.shape[0], :gi30.shape[1]] = gi30
    write_raster("gi_star_z", gi_full, desc="Getis-Ord Gi* z-score of mean z (90 m cells, 450 m window)")
    sens = pd.DataFrame(srows)
    sens.to_csv(TABLES / "hotspot_rule_sensitivity.csv", index=False)
    print("\nrule sensitivity:")
    print(sens[["rule", "area_km2", "share_of_land", "jaccard_vs_primary"]].round(3).to_string(index=False))

    summary["stability"] = stab
    summary["holdout"] = hrows
    (TABLES / "hotspot_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nstability:", json.dumps(stab, indent=1, default=float))


if __name__ == "__main__":
    main()
