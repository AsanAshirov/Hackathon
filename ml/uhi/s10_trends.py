"""Step 10 - every clear summer scene of Landsat 8/9 since 2013: where heat emerged, where it faded.

    python -m uhi.s10_trends                 # fetch missing archive scenes, then analyse
    python -m uhi.s10_trends --no-download   # analyse what is on disk

A scene enters the archive if at least 95 % of the city is clear in QA_PIXEL (checked on the
remote file before anything else is downloaded). Each scene is first standardised against its
own in-city land median, as in step 4. Over thirteen years that median itself drifts, because
vegetated land at the city edge is built over; every scene is therefore re-referenced to the
median of land whose NDVI, NDBI and albedo did not change. A place that did not change then has
a zero trend.

  * pixel trend   yearly mean anomaly -> Theil-Sen slope (deg C per decade), Mann-Kendall test,
                  Benjamini-Hochberg control of the false discovery rate
  * change map    hot frequency 2013-2017 versus 2022-2026: emerging, persistent, faded hotspots,
                  each with its change of NDVI, NDBI and albedo
  * districts     yearly median anomaly and its trend
  * before/after  yearly anomaly of the reference zones; Yangi O'zbekiston Park is compared with a
                  300-900 m ring around it (difference-in-differences)

The archive is descriptive. It does not feed the hotspot map, the model or the hold-out test.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from scipy import ndimage, stats
from shapely.geometry import shape
from shapely.ops import unary_union

from . import config as C
from .grid import GRID
from .s01_landsat import discover, download_item, get_item, read_window, scene_dir
from .s03_layers import load as load_layer
from .s04_hotspots import (EIGHT, TABLES, VECTORS, air_temperature, drop_small_patches, standardize, static_masks,
                           write_raster)
from .scene import clear_mask, load_scene

REPORTS = C.OUT / "reports"
INDEX = C.INTERIM / "archive_index.csv"
YEARS = (2013, 2026)
EARLY, LATE = (2013, 2017), (2022, 2026)
MIN_CITY_CLEAR = 0.95
MAX_SCENE_CLOUD = 60.0  # scene-wide cloud cover above which the remote check is not even attempted
MIN_YEARS = 8  # a pixel needs this many years with data for a trend
FDR = 0.05
PARK_KEY = "yangi_uzbekiston_park"
# a pixel is "unchanged" if its mean indices moved by no more than this between the early and the late period
STABLE = dict(ndvi=0.03, ndbi=0.03, albedo=0.015)


# ----------------------------------------------------------------------------- archive
def _fetch(s: dict, city: np.ndarray) -> dict:
    row = dict(id=s["id"], date=s["datetime"][:10], platform=s["platform"], scene_cloud_cover=s["scene_cloud_cover"])
    try:
        if (scene_dir(s["id"]) / "item.json").exists():
            return row | dict(status="ok")
        if (s["scene_cloud_cover"] or 0) > MAX_SCENE_CLOUD:
            return row | dict(status="scene too cloudy")
        qa = read_window(get_item(s["id"])["assets"]["qa_pixel"]["href"])
        share = float(clear_mask(qa)[city].mean())
        if share < MIN_CITY_CLEAR:
            return row | dict(status="city not clear", city_clear_share_remote=share)
        download_item(s["id"])
        return row | dict(status="ok", city_clear_share_remote=share)
    except Exception as exc:  # one broken scene must not stop the archive
        return row | dict(status=f"failed: {type(exc).__name__}")


def build_archive(workers: int = 4) -> pd.DataFrame:
    city = static_masks()["city"]
    known = pd.read_csv(INDEX).set_index("id").to_dict("index") if INDEX.exists() else {}
    todo, rows = [], []
    for s in discover(*YEARS):
        k = known.get(s["id"])
        if k and (k["status"] in ("city not clear", "scene too cloudy") or
                  (k["status"] == "ok" and (scene_dir(s["id"]) / "item.json").exists())):
            rows.append(dict(id=s["id"], **k))
        else:
            todo.append(s)
    print(f"archive: {len(rows)} scenes already indexed, {len(todo)} to check", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for n, row in enumerate(pool.map(lambda s: _fetch(s, city), todo), 1):
            rows.append(row)
            print(f"  [{n}/{len(todo)}] {row['id']}  {row['status']}", flush=True)
            pd.DataFrame(rows).sort_values("date").to_csv(INDEX, index=False)
    idx = pd.DataFrame(rows).sort_values("date")
    idx.to_csv(INDEX, index=False)
    return idx


# ----------------------------------------------------------------------------- statistics
def theil_sen_mann_kendall(y: np.ndarray, t: np.ndarray, min_n: int = MIN_YEARS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise Theil-Sen slope and Mann-Kendall p-value.

    y: (T, N) with NaN for missing years; t: (T,) years. Returns slope per unit of t, two-sided p
    (normal approximation with continuity correction, no tie correction: the data are continuous)
    and the number of valid years. Columns with fewer than min_n valid years get NaN.
    """
    T, N = y.shape
    n = np.isfinite(y).sum(0)
    s = np.zeros(N, "float32")
    pairs = [(i, j) for i in range(T) for j in range(i + 1, T)]
    slopes = np.full((len(pairs), N), np.nan, "float32")
    for k, (i, j) in enumerate(pairs):
        d = y[j] - y[i]
        s += np.nan_to_num(np.sign(d))
        slopes[k] = d / (t[j] - t[i])
    slope = np.nanmedian(slopes, 0)
    var = n * (n - 1) * (2 * n + 5) / 18.0
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(s > 0, (s - 1) / np.sqrt(var), np.where(s < 0, (s + 1) / np.sqrt(var), 0.0))
    p = 2 * stats.norm.sf(np.abs(z))
    bad = n < min_n
    return np.where(bad, np.nan, slope), np.where(bad, np.nan, p), n


def benjamini_hochberg(p: np.ndarray, q: float = FDR) -> np.ndarray:
    """Boolean mask of the p-values that are significant at false discovery rate q."""
    ok = np.isfinite(p)
    pv = p[ok]
    order = np.argsort(pv)
    thresh = q * np.arange(1, pv.size + 1) / pv.size
    passed = pv[order] <= thresh
    out = np.zeros(p.shape, bool)
    if passed.any():
        cut = pv[order][np.nonzero(passed)[0].max()]
        out[ok] = pv <= cut
    return out


def series_trend(years: np.ndarray, values: np.ndarray) -> dict:
    ok = np.isfinite(values)
    if ok.sum() < 5:
        return dict(slope_per_decade=np.nan, p_value=np.nan, n_years=int(ok.sum()))
    slope = stats.theilslopes(values[ok], years[ok])[0]
    return dict(slope_per_decade=float(slope * 10), p_value=float(stats.kendalltau(years[ok], values[ok]).pvalue),
                n_years=int(ok.sum()))


def in_period(year: int, period: tuple[int, int]) -> bool:
    return period[0] <= year <= period[1]


# ----------------------------------------------------------------------------- analysis
def analyse() -> None:
    for d in (TABLES, VECTORS, REPORTS):
        d.mkdir(parents=True, exist_ok=True)
    m = static_masks()
    city, district = m["city"], m["district"]
    land = city & ~m["water_osm"]
    shp = GRID.shape
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    zones = gpd.read_parquet(C.INTERIM / "osm" / "reference.parquet").to_crs(C.CRS)
    zones["geometry"] = [g.buffer(60) if k == "line" else g for g, k in zip(zones.geometry, zones.kind)]
    zmask = {r.key: features.rasterize([(r.geometry, 1)], out_shape=shp, transform=GRID.transform, fill=0,
                                       dtype="uint8", all_touched=r.geometry.area < 9 * 900).astype(bool)
             for r in zones.itertuples()}
    park = zmask[PARK_KEY]
    dist_park = ndimage.distance_transform_edt(~park) * GRID.res
    ring = (dist_park > 300) & (dist_park <= 900) & land & ~(load_layer("park_frac") >= 0.1)
    # pixels whose anomaly is kept for every scene: the city plus the parts of reference zones outside it
    flat = np.flatnonzero(city | np.any(list(zmask.values()), axis=0))
    cityf = city.ravel()[flat]

    # ---- pass over the archive: keep the anomaly of every city pixel, accumulate the indices --------------
    ids = sorted(p.parent.name for p in (C.RAW / "landsat").glob("*/item.json"))
    years = list(range(YEARS[0], YEARS[1] + 1))
    spec = ("ndvi", "ndbi", "albedo")
    per = {k: dict(n=np.zeros(shp, "uint16"), **{s: np.zeros(shp, "float32") for s in spec}) for k in ("early", "late")}
    ndvi_year = {y: [np.zeros(flat.size, "float32"), np.zeros(flat.size, "uint8")] for y in years}
    stack, meta = [], []
    for item_id in ids:
        sc = load_scene.__wrapped__(item_id)  # no cache: the archive would not fit in memory
        year, month = int(sc.date[:4]), int(sc.date[5:7])
        share = float(sc.clear[city].mean())
        if month not in (6, 7, 8) or year not in ndvi_year or share < MIN_CITY_CLEAR:
            continue
        s = standardize(sc, m)
        stack.append(s["dT"].ravel()[flat].astype("float16"))
        ok = np.isfinite(sc.ndvi)
        okf = ok.ravel()[flat]
        ndvi_year[year][0][okf] += sc.ndvi.ravel()[flat][okf]
        ndvi_year[year][1][okf] += 1
        for k, period in (("early", EARLY), ("late", LATE)):
            if in_period(year, period):
                per[k]["n"][ok] += 1
                for name in spec:
                    per[k][name][ok] += getattr(sc, name)[ok]
        lst_land = sc.lst[s["domain"]]
        meta.append(dict(item_id=item_id, date=sc.date, year=year, platform=sc.meta["platform"], city_clear_share=share,
                         lst_median_c=s["median"], robust_sigma_c=s["sigma"],
                         p95_minus_p05_c=float(np.percentile(lst_land, 95) - np.percentile(lst_land, 5)),
                         ndvi_city_mean=float(np.nanmean(sc.ndvi[s["domain"]])), **air_temperature(sc.date)))
    scenes = pd.DataFrame(meta)
    DT = np.stack(stack).astype("float32")  # (scenes, city pixels), anomaly vs the city median of each scene
    yr = scenes["year"].to_numpy()
    sigma = scenes["robust_sigma_c"].to_numpy("float32")
    is_early, is_late = (yr >= EARLY[0]) & (yr <= EARLY[1]), (yr >= LATE[0]) & (yr <= LATE[1])

    def pmean(k: str, name: str) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(per[k]["n"] >= 5, per[k][name] / np.maximum(per[k]["n"], 1), np.nan).astype("float32")

    d_ndvi, d_ndbi, d_alb = (pmean("late", s) - pmean("early", s) for s in spec)

    # ---- a baseline that does not move: pixels whose surface did not change ------------------------------
    # The city median itself drifts when farmland at the edge is built over. Each scene is therefore
    # re-referenced to the median of spectrally unchanged land, so a place that did not change gets a zero trend.
    stable = land & (np.abs(d_ndvi) <= STABLE["ndvi"]) & (np.abs(d_ndbi) <= STABLE["ndbi"]) & (np.abs(d_alb) <= STABLE["albedo"])
    sf = stable.ravel()[flat]
    offset = np.nanmedian(DT[:, sf], 1)  # anomaly of unchanged land versus the city median, per scene
    shift = offset - offset[is_late].mean()  # zero on average in the late period
    DTa = DT - shift[:, None]
    scenes["stable_land_offset_c"] = offset
    scenes["baseline_shift_c"] = shift
    scenes.to_csv(TABLES / "archive_scenes.csv", index=False)
    per_year = scenes.groupby("year").agg(
        scenes=("date", "count"), lst_median_c=("lst_median_c", "mean"), robust_sigma_c=("robust_sigma_c", "mean"),
        p95_minus_p05_c=("p95_minus_p05_c", "mean"), ndvi_city_mean=("ndvi_city_mean", "mean"),
        baseline_shift_c=("baseline_shift_c", "mean")).reset_index()
    per_year.to_csv(TABLES / "archive_by_year.csv", index=False)
    drift = float(shift[is_late].mean() - shift[is_early].mean())
    print(f"archive: {len(scenes)} clear summer scenes, {scenes.year.nunique()} years; stable land {stable.sum() / city.sum():.1%} of the city; "
          f"city median moved {-drift:+.2f} C against unchanged land between the periods")
    print(per_year.round(3).to_string(index=False))

    def full(v, fill=np.nan, dtype="float32"):
        out = np.full(shp, fill, dtype)
        out.ravel()[flat] = v
        return out

    # ---- pixel trend -----------------------------------------------------------------------------------------
    used = np.array(sorted(scenes.year.unique()), "float32")

    def yearly(a: np.ndarray) -> np.ndarray:
        with np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            return np.stack([np.nanmean(a[yr == y], 0) for y in used.astype(int)])

    slope, p, _ = theil_sen_mann_kendall(yearly(DTa), used)
    sig = benjamini_hochberg(np.where(cityf, p, np.nan))
    slope_raw, p_raw, _ = theil_sen_mann_kendall(yearly(DT), used)
    sig_raw = benjamini_hochberg(np.where(cityf, p_raw, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        nd = np.stack([np.where(ndvi_year[int(y)][1] > 0, ndvi_year[int(y)][0] / np.maximum(ndvi_year[int(y)][1], 1), np.nan)
                       for y in used])
    ndvi_slope, _, _ = theil_sen_mann_kendall(nd.astype("float32"), used)
    trend = np.where(city, full(slope * 10), np.nan)
    sig_map = np.where(city, full(sig.astype("uint8"), 255, "uint8"), 255).astype("uint8")
    write_raster("anomaly_trend_c_per_decade", trend,
                 desc="Theil-Sen trend of the yearly mean LST anomaly relative to unchanged land, deg C per decade")
    write_raster("anomaly_trend_significant", sig_map, dtype="uint8", nodata=255,
                 desc=f"1 = Mann-Kendall trend significant at FDR {FDR}")
    write_raster("ndvi_trend_per_decade", np.where(city, full(ndvi_slope * 10), np.nan), desc="Theil-Sen trend of the yearly mean NDVI, per decade")
    write_raster("stable_land", np.where(city, stable, 255).astype("uint8"), dtype="uint8", nodata=255,
                 desc="1 = spectrally unchanged land used as the fixed baseline")

    # ---- early versus late ---------------------------------------------------------------------------------------
    def period_stats(sel: np.ndarray):
        a = DTa[sel]
        valid = np.isfinite(a)
        n = valid.sum(0)
        hot = ((a / sigma[sel][:, None]) >= C.Z_HOT) & valid
        with np.errstate(invalid="ignore", divide="ignore"):
            freq = np.where(n >= 5, hot.sum(0) / np.maximum(n, 1), np.nan)
            mean = np.where(n >= 5, np.nansum(a, 0) / np.maximum(n, 1), np.nan)
        return full(freq), full(mean)

    fe, mean_e = period_stats(is_early)
    fl, mean_l = period_stats(is_late)
    d_anom = mean_l - mean_e
    both = land & np.isfinite(fe) & np.isfinite(fl)
    masks = dict(emerging=drop_small_patches(both & (fe <= 0.25) & (fl >= 0.75)),
                 persistent=drop_small_patches(both & (fe >= 0.75) & (fl >= 0.75)),
                 faded=drop_small_patches(both & (fe >= 0.75) & (fl <= 0.25)))
    cls = np.zeros(shp, "uint8")
    for code, name in enumerate(masks, 1):
        cls[masks[name]] = code
    tag_e, tag_l = f"{EARLY[0]}_{EARLY[1]}", f"{LATE[0]}_{LATE[1]}"
    write_raster(f"hot_frequency_{tag_e}", np.where(city, fe, np.nan), desc=f"Hot frequency {EARLY[0]}-{EARLY[1]}")
    write_raster(f"hot_frequency_{tag_l}", np.where(city, fl, np.nan), desc=f"Hot frequency {LATE[0]}-{LATE[1]}")
    write_raster("anomaly_change_c", np.where(city, d_anom, np.nan),
                 desc=f"Mean anomaly {LATE[0]}-{LATE[1]} minus {EARLY[0]}-{EARLY[1]} relative to unchanged land, deg C")
    write_raster("ndvi_change", np.where(city, d_ndvi, np.nan), desc="Mean NDVI, late minus early period")
    write_raster("albedo_change", np.where(city, d_alb, np.nan), desc="Mean shortwave albedo, late minus early period")
    write_raster("hot_change_class", cls, dtype="uint8", nodata=0, desc="1 emerging, 2 persistent, 3 faded hotspot")

    bldg, large, industrial = load_layer("bldg_frac"), load_layer("bldg_large_frac"), load_layer("industrial_frac")
    construction, canopy = load_layer("construction_frac"), load_layer("canopy_frac")
    class_rows = []
    for name, mk in masks.items():
        class_rows.append(dict(
            change=name, area_km2=float(mk.sum() * 9e-4), anomaly_change_c=float(np.nanmean(d_anom[mk])),
            ndvi_change=float(np.nanmean(d_ndvi[mk])), ndbi_change=float(np.nanmean(d_ndbi[mk])),
            albedo_change=float(np.nanmean(d_alb[mk])), share_industrial_land=float((industrial[mk] >= 0.5).mean()),
            share_large_roofs=float((large[mk] >= 0.25).mean()), share_construction_land=float((construction[mk] >= 0.5).mean()),
            building_share_today=float(np.nanmean(bldg[mk])), canopy_share_today=float(np.nanmean(canopy[mk]))))
    class_tbl = pd.DataFrame(class_rows)
    class_tbl.to_csv(TABLES / "hotspot_change_classes.csv", index=False)

    recs = []
    for name in ("emerging", "faded"):
        lab, _ = ndimage.label(masks[name], structure=EIGHT)
        geoms: dict[int, list] = {}
        for g, v in features.shapes(lab.astype("int32"), mask=masks[name], connectivity=8, transform=GRID.transform):
            geoms.setdefault(int(v), []).append(shape(g))
        for k, parts in geoms.items():
            sel = lab == k
            dn, db, da = (float(np.nanmean(a[sel])) for a in (d_ndvi, d_ndbi, d_alb))
            if name == "emerging":
                why = ("vegetation or cropland lost: new development or cleared land" if dn <= -0.05 else
                       "surface became more built-up or bare" if db >= 0.02 else "no clear spectral change: verify on site")
            else:
                why = ("greening: new park, planting or irrigation" if dn >= 0.05 else
                       "brighter surface: new or re-roofed buildings, new paving (metal roofs read too cold: verify)" if da >= 0.02
                       else "no clear spectral change: verify on site")
            did = np.bincount(district[sel], minlength=13)[1:].argmax() + 1
            recs.append(dict(
                change=name, district=dnames[int(did)], area_ha=float(sel.sum() * 0.09),
                hot_frequency_early=float(np.nanmean(fe[sel])), hot_frequency_late=float(np.nanmean(fl[sel])),
                anomaly_change_c=float(np.nanmean(d_anom[sel])), ndvi_change=dn, ndbi_change=db, albedo_change=da,
                trend_c_per_decade=float(np.nanmean(trend[sel])), building_share_today=float(np.nanmean(bldg[sel])),
                large_roof_share_today=float(np.nanmean(large[sel])), industrial_share_today=float(np.nanmean(industrial[sel])),
                likely_reason=why, geometry=unary_union(parts)))
    change = gpd.GeoDataFrame(recs, crs=C.CRS)
    change = change.sort_values(["change", "area_ha"], ascending=[True, False]).reset_index(drop=True)
    change.insert(0, "change_id", change.index + 1)
    c = change.to_crs("EPSG:4326").geometry.representative_point()
    change["lon"], change["lat"] = c.x.round(5), c.y.round(5)
    num = change.select_dtypes("number").columns.difference(["lon", "lat"])
    change[num] = change[num].round(3)
    change.to_crs("EPSG:4326").to_file(VECTORS / "hotspot_change.geojson", driver="GeoJSON")
    change.drop(columns="geometry").to_csv(TABLES / "hotspot_change_ranked.csv", index=False)

    # ---- districts ---------------------------------------------------------------------------------------------------
    landf, distf = land.ravel()[flat], district.ravel()[flat]
    drows = []
    for did, name in dnames.items():
        sel = (distf == did) & landf
        a = DTa[:, sel]
        with np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            med = np.nanmedian(a, 1)
            med_raw = np.nanmedian(DT[:, sel], 1)
            hot = np.nanmean(np.where(np.isfinite(a), (a / sigma[:, None]) >= C.Z_HOT, np.nan), 1)
        for k in range(len(scenes)):
            drows.append(dict(date=scenes.date[k], year=int(yr[k]), district=name, anomaly_median_c=float(med[k]),
                              anomaly_median_vs_city_median_c=float(med_raw[k]), hot_share=float(hot[k])))
    dyear = pd.DataFrame(drows).groupby(["district", "year"], as_index=False)[
        ["anomaly_median_c", "anomaly_median_vs_city_median_c", "hot_share"]].mean()
    dyear.to_csv(TABLES / "district_anomaly_by_year.csv", index=False)
    trows = []
    for name, g in dyear.groupby("district"):
        y = g["year"].to_numpy(float)
        e, l = g[g.year.between(*EARLY)], g[g.year.between(*LATE)]
        t_adj, t_raw = series_trend(y, g["anomaly_median_c"].to_numpy()), series_trend(y, g["anomaly_median_vs_city_median_c"].to_numpy())
        t_hot = series_trend(y, g["hot_share"].to_numpy() * 100)
        sel = (district == [k for k, v in dnames.items() if v == name][0]) & city
        trows.append(dict(
            district=name, anomaly_early_c=float(e["anomaly_median_c"].mean()), anomaly_late_c=float(l["anomaly_median_c"].mean()),
            trend_c_per_decade=t_adj["slope_per_decade"], trend_p_value=t_adj["p_value"],
            trend_vs_moving_city_median_c_per_decade=t_raw["slope_per_decade"],
            hot_share_early=float(e["hot_share"].mean()), hot_share_late=float(l["hot_share"].mean()),
            hot_share_trend_pp_per_decade=t_hot["slope_per_decade"], hot_share_p_value=t_hot["p_value"],
            ndvi_change=float(np.nanmean(d_ndvi[sel & land])),
            area_emerging_ha=float(masks["emerging"][sel].sum() * 0.09), area_faded_ha=float(masks["faded"][sel].sum() * 0.09),
            share_significant_warming=float(((sig_map == 1) & (trend > 0))[sel].mean()),
            share_significant_cooling=float(((sig_map == 1) & (trend < 0))[sel].mean())))
    dtr = pd.DataFrame(trows).sort_values("trend_c_per_decade", ascending=False)
    dtr.to_csv(TABLES / "district_trends.csv", index=False)

    # ---- reference zones and the park -------------------------------------------------------------------------------------
    zrows = []
    ringf = ring.ravel()[flat]
    for r in zones.itertuples():
        zf = zmask[r.key].ravel()[flat]
        if zf.sum() < 5:
            continue
        with np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            a = np.nanmean(DTa[:, zf], 1)
            rg = np.nanmean(DTa[:, ringf], 1) if r.key == PARK_KEY else np.full(len(scenes), np.nan)
        for k in range(len(scenes)):
            zrows.append(dict(key=r.key, zone=r.name, expected=r.expected, date=scenes.date[k], year=int(yr[k]),
                              anomaly_mean_c=float(a[k]), ring_anomaly_mean_c=float(rg[k])))
    zz = pd.DataFrame(zrows)
    zyear = zz.groupby(["key", "zone", "expected", "year"], as_index=False)[["anomaly_mean_c"]].mean()
    with np.errstate(invalid="ignore"):
        for r in zones.itertuples():  # NDVI by year from the yearly sums
            zf = zmask[r.key].ravel()[flat]
            for k, y in enumerate(used.astype(int)):
                zyear.loc[(zyear.key == r.key) & (zyear.year == y), "ndvi_mean"] = float(np.nanmean(nd[k, zf])) if zf.sum() else np.nan
    zyear.to_csv(TABLES / "reference_zones_by_year.csv", index=False)
    pk = zz[zz.key == PARK_KEY].sort_values("date").copy()
    pk["park_minus_ring_c"] = pk["anomaly_mean_c"] - pk["ring_anomaly_mean_c"]
    pk = pk.merge(zyear[zyear.key == PARK_KEY][["year", "ndvi_mean"]], on="year")
    pk.to_csv(TABLES / "park_before_after.csv", index=False)
    pky = pk.groupby("year")[["anomaly_mean_c", "ring_anomaly_mean_c", "park_minus_ring_c", "ndvi_mean"]].mean()
    # first trees were planted on 1 May 2021, the park opened on 31 August 2021 (president.uz)
    phases = {"up to 2020": pk[pk.year <= 2020], "2021 (construction)": pk[pk.year == 2021], "2022 onwards": pk[pk.year >= 2022]}
    park_sum = dict(
        zone="Yangi O'zbekiston Park", area_ha=float(park.sum() * 0.09),
        control="ring 300-900 m around the park, without green spaces and water", control_area_ha=float(ring.sum() * 0.09),
        phases={k: dict(scenes=int(len(v)), park_anomaly_c=float(v["anomaly_mean_c"].mean()),
                        ring_anomaly_c=float(v["ring_anomaly_mean_c"].mean()),
                        park_minus_ring_c=float(v["park_minus_ring_c"].mean()), ndvi=float(v["ndvi_mean"].mean()))
                for k, v in phases.items() if len(v)},
        by_year=pky.round(3).reset_index().to_dict("records"))
    ph = park_sum["phases"]
    if "up to 2020" in ph and "2022 onwards" in ph:
        park_sum["difference_in_differences_c"] = ph["2022 onwards"]["park_minus_ring_c"] - ph["up to 2020"]["park_minus_ring_c"]
    if "2021 (construction)" in ph and "2022 onwards" in ph:
        park_sum["change_since_construction_c"] = ph["2022 onwards"]["park_minus_ring_c"] - ph["2021 (construction)"]["park_minus_ring_c"]

    # ---- summary -----------------------------------------------------------------------------------------------------------
    cityv = city & np.isfinite(trend)
    yrs = per_year["year"].to_numpy(float)

    def shares(sg: np.ndarray, sl: np.ndarray) -> dict:
        ok = np.isfinite(sl) & cityf
        return dict(share_significant_warming=float((sg & (sl > 0))[ok].mean()), share_significant_cooling=float((sg & (sl < 0))[ok].mean()),
                    area_significant_warming_km2=float((sg & (sl > 0) & ok).sum() * 9e-4),
                    area_significant_cooling_km2=float((sg & (sl < 0) & ok).sum() * 9e-4),
                    trend_p05_p50_p95_c_per_decade=[float(v) for v in np.nanpercentile(sl[ok] * 10, [5, 50, 95])])

    summary = dict(
        scenes=int(len(scenes)), years=sorted(int(y) for y in scenes.year.unique()), first_date=scenes.date.min(),
        last_date=scenes.date.max(), scenes_per_year={int(k): int(v) for k, v in per_year.set_index("year")["scenes"].items()},
        early_period=list(EARLY), late_period=list(LATE), scenes_early=int(is_early.sum()), scenes_late=int(is_late.sum()),
        baseline=dict(
            definition=f"land with |NDVI change| <= {STABLE['ndvi']}, |NDBI change| <= {STABLE['ndbi']} and |albedo change| <= "
                       f"{STABLE['albedo']} between the periods",
            stable_share_of_city=float(stable.sum() / city.sum()), stable_area_km2=float(stable.sum() * 9e-4),
            city_median_rise_vs_unchanged_land_c=-drift,
            explanation="The city median rises as vegetated land is built over, which makes every unchanged place look "
                        "cooler in anomaly terms. Trends are therefore measured against unchanged land."),
        pixel_trend=dict(method="Theil-Sen slope of the yearly mean anomaly, Mann-Kendall test, Benjamini-Hochberg FDR",
                         fdr=FDR, min_years=MIN_YEARS, pixels=int(cityv.sum()), **shares(sig, slope),
                         against_moving_city_median=shares(sig_raw, slope_raw)),
        change=dict(
            definition=f"hot frequency <= 25 % in {EARLY[0]}-{EARLY[1]} and >= 75 % in {LATE[0]}-{LATE[1]} (emerging); "
                       "the reverse (faded); >= 75 % in both (persistent); patches >= 1 ha",
            area_km2={k: float(v.sum() * 9e-4) for k, v in masks.items()},
            patches={k: int((change.change == k).sum()) for k in ("emerging", "faded")},
            classes=class_tbl.round(3).to_dict("records"),
            emerging_by_reason_ha=change[change.change == "emerging"].groupby("likely_reason")["area_ha"].sum().round(1).to_dict(),
            faded_by_reason_ha=change[change.change == "faded"].groupby("likely_reason")["area_ha"].sum().round(1).to_dict(),
            pixel_correlation_anomaly_change_vs_ndvi_change=float(stats.spearmanr(
                d_anom[both][::5], d_ndvi[both][::5], nan_policy="omit").statistic)),
        city=dict(ndvi_city_mean=series_trend(yrs, per_year["ndvi_city_mean"].to_numpy()),
                  ndvi_city_mean_early=float(per_year[per_year.year.between(*EARLY)]["ndvi_city_mean"].mean()),
                  ndvi_city_mean_late=float(per_year[per_year.year.between(*LATE)]["ndvi_city_mean"].mean()),
                  robust_sigma=series_trend(yrs, per_year["robust_sigma_c"].to_numpy()),
                  p95_minus_p05=series_trend(yrs, per_year["p95_minus_p05_c"].to_numpy())),
        park=park_sum,
        caveat="Anomalies are measured against spectrally unchanged land in the same scene. They describe how the surface "
               "temperature of a place changed relative to places that did not change, at about 11:04 local time; they are "
               "not air-temperature or climate trends.",
    )
    (TABLES / "trend_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---- report ------------------------------------------------------------------------------------------------------------------
    from .s09_validation import md_table
    pt, ch, bl = summary["pixel_trend"], summary["change"], summary["baseline"]
    cols = ["change_id", "district", "area_ha", "hot_frequency_early", "hot_frequency_late", "anomaly_change_c", "ndvi_change",
            "albedo_change", "large_roof_share_today", "likely_reason", "lat", "lon"]
    zp = zyear.pivot(index="zone", columns="year", values="anomaly_mean_c").round(1).reset_index()
    L = ["# Fourteen summers of surface temperature: what changed", "",
         "Generated by `python -m uhi.s10_trends`.", "",
         f"Archive: {summary['scenes']} Landsat 8/9 scenes with >= {MIN_CITY_CLEAR:.0%} of the city clear, June-August "
         f"{summary['first_date'][:4]}-{summary['last_date'][:4]}. " + summary["caveat"], "",
         md_table(per_year, 3), "",
         "## A baseline that does not move", "",
         f"{bl['explanation']} Unchanged land = {bl['definition']}: {bl['stable_area_km2']:.0f} km2, "
         f"{bl['stable_share_of_city']:.0%} of the city. Between {EARLY[0]}-{EARLY[1]} and {LATE[0]}-{LATE[1]} the city median "
         f"rose by {bl['city_median_rise_vs_unchanged_land_c']:+.2f} deg C relative to unchanged land. "
         f"City-mean NDVI fell from {summary['city']['ndvi_city_mean_early']:.3f} to {summary['city']['ndvi_city_mean_late']:.3f} "
         f"(trend {summary['city']['ndvi_city_mean']['slope_per_decade']:+.3f} per decade, p = {summary['city']['ndvi_city_mean']['p_value']:.4f}).", "",
         "## Pixel trend", "",
         f"{pt['method']} at {pt['fdr']:.0%}. Significant warming on {pt['area_significant_warming_km2']:.1f} km2 "
         f"({pt['share_significant_warming']:.1%} of the city), significant cooling on {pt['area_significant_cooling_km2']:.1f} km2 "
         f"({pt['share_significant_cooling']:.1%}). 5th / 50th / 95th percentile: " +
         " / ".join(f"{v:+.2f}" for v in pt["trend_p05_p50_p95_c_per_decade"]) + " deg C per decade. "
         f"Measured against the moving city median instead, the shares would be "
         f"{pt['against_moving_city_median']['share_significant_warming']:.1%} warming and "
         f"{pt['against_moving_city_median']['share_significant_cooling']:.1%} cooling - the difference is the baseline drift.", "",
         "## Emerging and faded hotspots", "", ch["definition"] + ".", "", md_table(class_tbl, 3), "",
         "A faded hotspot is not automatically a success. Where vegetation did not increase, the drop of the anomaly "
         "coincides with brighter surfaces and with large roofs: new or re-roofed halls. Sheet-metal roofing has a much "
         "lower emissivity than the value assumed in the Landsat product, so such roofs are reported colder than they "
         "are. These places need a check on site before any conclusion.", "",
         "Emerging, by likely reason (ha): " + "; ".join(f"{k}: {v}" for k, v in ch["emerging_by_reason_ha"].items()) + ".", "",
         "Faded, by likely reason (ha): " + "; ".join(f"{k}: {v}" for k, v in ch["faded_by_reason_ha"].items()) + ".", "",
         "Largest emerging hotspots:", "", md_table(change[change.change == "emerging"].head(12)[cols]), "",
         "Largest faded hotspots:", "", md_table(change[change.change == "faded"].head(12)[cols]), "",
         "## Districts", "", md_table(dtr, 3), "",
         "## Reference zones by year (anomaly, deg C)", "", md_table(zp, 1), "",
         "## Before and after: Yangi O'zbekiston Park", "",
         "First trees were planted on 1 May 2021 and the park opened on 31 August 2021. "
         f"Park polygon {park_sum['area_ha']:.0f} ha; control = {park_sum['control']} ({park_sum['control_area_ha']:.0f} ha).", "",
         md_table(pd.DataFrame([dict(phase=k, **v) for k, v in ph.items()])), "", md_table(pky.reset_index(), 3), ""]
    if "difference_in_differences_c" in park_sum:
        L += [f"Difference-in-differences (park minus ring, 2022 onwards versus up to 2020): "
              f"{park_sum['difference_in_differences_c']:+.2f} deg C. The site was vegetated land before construction, so this "
              "is the gain over the previous land use, not over bare ground; the contrast was already shrinking before 2021.", ""]
    if "change_since_construction_c" in park_sum:
        L += [f"Park minus ring, 2022 onwards versus the 2021 construction summer: {park_sum['change_since_construction_c']:+.2f} deg C.", ""]
    (REPORTS / "trend_report.md").write_text("\n".join(L), encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ("baseline", "pixel_trend")}, indent=1, default=float))
    print(class_tbl.round(3).to_string(index=False))
    print(json.dumps({k: ch[k] for k in ("patches", "emerging_by_reason_ha", "faded_by_reason_ha")}, indent=1))
    print(pd.DataFrame([dict(phase=k, **v) for k, v in ph.items()]).round(2).to_string(index=False))
    print(dtr.round(3).to_string(index=False))
    print(zp.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()
    if not args.no_download:
        idx = build_archive()
        print(idx["status"].value_counts().to_string())
    if not args.download_only:
        analyse()


if __name__ == "__main__":
    main()
