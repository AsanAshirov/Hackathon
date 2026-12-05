"""Step 11 - a second, independent sensor: MODIS daily LST (MOD11A1 / MYD11A1 v6.1, 1 km).

Landsat sees Tashkent once, at about 11:04 local time. MODIS on Terra and Aqua sees it four
times a day at 1 km. This step uses it for two things the Landsat analysis cannot do:

  1. cross-sensor check   On every Landsat date of the archive, Landsat LST is averaged to the
                          MODIS pixels and compared with the MODIS daytime LST of the same day
                          (pattern correlation, bias, time and view-angle difference).
  2. other times of day   Summer composites 2021-2026 of the MODIS anomaly for the four overpasses
                          (Terra day, Aqua day, Terra night, Aqua night): does the late-morning pattern
                          hold in the afternoon and at night?

Both satellites have stopped keeping their orbits, so the overpass times are no longer the nominal
10:30 / 13:30 / 22:30 / 01:30. The times actually flown are read from the product (`*_view_time`)
and reported as Tashkent clock time; over 2021-2026 they average about 10:45, 14:05, 21:45 and 03:00.

Night-time surface temperature is closer to night-time air temperature than daytime LST is to
daytime air temperature, and warm nights are what matters most for health.

The priority grid and the hotspot table receive a `night_anomaly_c` column (information only:
the priority score itself is not changed). Source: Microsoft Planetary Computer, anonymous.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds
from rasterio.windows import transform as window_transform
from scipy import stats

from . import config as C
from .grid import GRID
from .s01_landsat import GDAL_ENV
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS, write_raster
from .s05_features import read_out
from .scene import load_scene, robust_center_scale

COLLECTION = "modis-11A1-061"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/modiseuwest/modis-061-cogs"
RAW = C.RAW / "modis"
REPORTS = C.OUT / "reports"
ASSETS = ("LST_Day_1km", "QC_Day", "Day_view_time", "Day_view_angl", "LST_Night_1km", "QC_Night", "Night_view_time",
          "Night_view_angl")
YEARS = (2021, 2026)  # summers used for the composites (same span as the Landsat hotspot map)
LON = 69.28  # for local solar time
UTC_OFFSET_H = 5  # Tashkent clock time
PASSES = {("terra", "Day"): "terra_day", ("aqua", "Day"): "aqua_day", ("terra", "Night"): "terra_night",
          ("aqua", "Night"): "aqua_night"}
MIN_CITY_VALID = 0.7  # share of city pixels that must be valid for an overpass to enter a composite
MIN_OBS = 20

_token: tuple[str, float] | None = None


def clock(solar_h: float) -> str:
    """Local solar time of the product (UTC + longitude / 15, hours) -> Tashkent clock time, rounded to 5 minutes."""
    minutes = int(round(((solar_h + UTC_OFFSET_H - LON / 15) % 24) * 60 / 5) * 5) % 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def token() -> str:
    global _token
    if _token is None or _token[1] - time.time() < 300:
        body = requests.get(TOKEN_URL, timeout=60).json()
        _token = (body["token"], datetime.fromisoformat(body["msft:expiry"].replace("Z", "+00:00")).timestamp())
    return _token[0]


def search(start: str, end: str) -> list[dict]:
    """All MOD11A1 / MYD11A1 items over the study area between two dates (inclusive)."""
    body = {"collections": [COLLECTION], "bbox": list(C.BBOX_LONLAT), "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
            "limit": 200}
    out, url = [], f"{C.STAC_API}/search"
    while True:
        r = requests.post(url, json=body, timeout=120)
        r.raise_for_status()
        j = r.json()
        out += j["features"]
        nxt = [l for l in j.get("links", []) if l["rel"] == "next"]
        if not nxt:
            return out
        body = nxt[0].get("body", body)
        url = nxt[0]["href"]


def fetch(item: dict) -> str:
    """Read the study-area window of the eight needed layers and cache it as one .npz."""
    out = RAW / f"{item['id']}.npz"
    if out.exists():
        return "cached"
    arrays, meta = {}, {}
    for attempt in range(3):
        try:
            with rasterio.Env(**GDAL_ENV):
                for name in ASSETS:
                    with rasterio.open(f"{item['assets'][name]['href']}?{token()}") as src:
                        b = transform_bounds("EPSG:4326", src.crs, *C.BBOX_LONLAT, densify_pts=21)
                        win = from_bounds(*b, src.transform).round_offsets().round_lengths()
                        arrays[name] = src.read(1, window=win)
                        meta = dict(crs=src.crs.to_wkt(), transform=list(window_transform(win, src.transform))[:6])
            break
        except rasterio.errors.RasterioIOError:
            if attempt == 2:
                return "failed"
            time.sleep(3 * (attempt + 1))
    # MOD11A1 = Terra, MYD11A1 = Aqua (the "platform" property is missing from some items)
    platform = "terra" if item["id"].startswith("MOD") else "aqua"
    np.savez_compressed(out, meta=json.dumps(dict(meta, id=item["id"], platform=platform,
                                                  date=item["properties"]["start_datetime"][:10])), **arrays)
    return "ok"


def download(dates_extra: list[str]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    items = []
    for year in range(YEARS[0], YEARS[1] + 1):
        for a, b in ((f"{year}-06-01", f"{year}-06-30"), (f"{year}-07-01", f"{year}-07-31"), (f"{year}-08-01", f"{year}-08-31")):
            items += search(a, b)
    have = {i["properties"]["start_datetime"][:10] for i in items}
    for d in sorted(set(dates_extra) - have):
        items += search(d, d)
    todo = [i for i in items if not (RAW / f"{i['id']}.npz").exists()]
    print(f"MODIS: {len(items)} daily tiles, {len(todo)} to download", flush=True)
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(fetch, todo))
    if res:
        print("  ", pd.Series(res).value_counts().to_dict(), flush=True)


# ----------------------------------------------------------------------------- decoding
def decode(z, when: str) -> dict:
    """LST in deg C (NaN where the quality flags reject it), local solar time, view zenith angle."""
    dn, qc = z[f"LST_{when}_1km"], z[f"QC_{when}"]
    # QC bits 0-1: 0 good, 1 other quality (inspect the rest), 2-3 not produced; bits 6-7: LST error <=1 K, <=2 K, <=3 K, >3 K
    ok = (dn > 0) & ((qc & 0b11) <= 1) & (((qc >> 6) & 0b11) <= 1)
    lst = np.where(ok, dn * 0.02 - 273.15, np.nan).astype("float32")
    t = z[f"{when}_view_time"].astype("float32")
    a = z[f"{when}_view_angl"].astype("float32")
    return dict(lst=lst, time=np.where(t == 255, np.nan, t * 0.1), angle=np.where(a == 255, np.nan, a - 65.0))


class ModisGrid:
    def __init__(self, meta: dict, shape: tuple[int, int]):
        self.crs = rasterio.crs.CRS.from_wkt(meta["crs"])
        self.transform = rasterio.Affine(*meta["transform"])
        self.shape = shape

    def from_landsat(self, arr: np.ndarray, how: Resampling = Resampling.average) -> np.ndarray:
        dst = np.full(self.shape, np.nan, "float32")
        reproject(arr.astype("float32"), dst, src_transform=GRID.transform, src_crs=C.CRS, src_nodata=np.nan,
                  dst_transform=self.transform, dst_crs=self.crs, dst_nodata=np.nan, resampling=how)
        return dst

    def to_landsat(self, arr: np.ndarray) -> np.ndarray:
        dst = np.full(GRID.shape, np.nan, "float32")
        reproject(arr.astype("float32"), dst, src_transform=self.transform, src_crs=self.crs, src_nodata=np.nan,
                  dst_transform=GRID.transform, dst_crs=C.CRS, dst_nodata=np.nan, resampling=Resampling.nearest)
        return dst


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    landsat_ids = sorted(p.parent.name for p in (C.RAW / "landsat").glob("*/item.json"))
    lmeta = {i: json.loads((C.RAW / "landsat" / i / "item.json").read_text()) for i in landsat_ids}
    download([m["datetime"][:10] for m in lmeta.values()])

    files = sorted(RAW.glob("*.npz"))
    first = np.load(files[0])
    mg = ModisGrid(json.loads(str(first["meta"])), first["LST_Day_1km"].shape)

    # ---- static layers on the MODIS grid --------------------------------------------------------------
    district30 = load_layer("district_id")
    city_frac = mg.from_landsat((district30 > 0).astype("float32"))
    water_frac = mg.from_landsat(load_layer("water_frac"))
    city = (city_frac >= 0.5) & (water_frac < 0.5)
    rural = (city_frac == 0) & (water_frac < 0.5)
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    dfrac = {name: mg.from_landsat((district30 == did).astype("float32")) for did, name in dnames.items()}
    landsat_anom = mg.from_landsat(np.where(district30 > 0, read_out("mean_anomaly_c"), np.nan))
    factors = {k: mg.from_landsat(v) for k, v in dict(
        ndvi=read_out("ndvi_mean"), bare_soil_index=read_out("bsi_mean"), albedo=read_out("albedo_mean"),
        tree_canopy=load_layer("canopy_frac"), building_share=load_layer("bldg_frac"),
        built_volume=load_layer("ghsl_height_m") * load_layer("ghsl_built_frac"),
        road_share=load_layer("road_frac"), industrial_share=load_layer("industrial_frac"),
        water_share=load_layer("water_frac")).items()}
    print(f"MODIS grid {mg.shape[1]} x {mg.shape[0]} px of {mg.transform.a:.0f} m; city pixels {int(city.sum())}, "
          f"surrounding land pixels {int(rural.sum())}")

    # ---- every overpass: anomaly against the city median of that overpass ---------------------------------
    comp = {p: dict(sum=np.zeros(mg.shape, "float64"), n=np.zeros(mg.shape, "int32"), hot=np.zeros(mg.shape, "int32"))
            for p in PASSES.values()}
    orows, day_by_date = [], {}
    for f in files:
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        year, month = int(meta["date"][:4]), int(meta["date"][5:7])
        for when in ("Day", "Night"):
            d = decode(z, when)
            if when == "Day":
                day_by_date[(meta["date"], meta["platform"])] = d
            if not (YEARS[0] <= year <= YEARS[1] and month in (6, 7, 8)):
                continue
            valid = np.isfinite(d["lst"])
            share = float(valid[city].mean())
            name = PASSES[(meta["platform"], when)]
            row = dict(date=meta["date"], overpass=name, city_valid_share=share)
            if share >= MIN_CITY_VALID:
                med, sig = robust_center_scale(d["lst"][city])
                an = d["lst"] - med
                c = comp[name]
                c["sum"][valid] += an[valid]
                c["n"][valid] += 1
                c["hot"][valid & (an / sig >= C.Z_HOT)] += 1
                row.update(used=True, city_median_c=med, robust_sigma_c=sig, solar_time_h=float(np.nanmean(d["time"][city])),
                           view_angle_deg=float(np.nanmean(d["angle"][city])),
                           city_minus_surroundings_c=float(np.nanmean(d["lst"][city]) - np.nanmean(d["lst"][rural & valid]))
                           if (rural & valid).sum() >= 50 else np.nan)
            orows.append(row)
    over = pd.DataFrame(orows)
    over.to_csv(TABLES / "modis_overpasses.csv", index=False)
    anom, freq = {}, {}
    for name, c in comp.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            anom[name] = np.where(c["n"] >= MIN_OBS, c["sum"] / np.maximum(c["n"], 1), np.nan).astype("float32")
            freq[name] = np.where(c["n"] >= MIN_OBS, c["hot"] / np.maximum(c["n"], 1), np.nan).astype("float32")
    used = over[over.get("used") == True]  # noqa: E712
    pass_tbl = used.groupby("overpass").agg(
        overpasses=("date", "count"), solar_time_h=("solar_time_h", "mean"), city_median_c=("city_median_c", "mean"),
        robust_sigma_c=("robust_sigma_c", "mean"), city_minus_surroundings_c=("city_minus_surroundings_c", "mean"),
        city_minus_surroundings_sd_c=("city_minus_surroundings_c", "std")).reindex(list(PASSES.values())).reset_index()
    pass_tbl["p95_minus_p05_within_city_c"] = [float(np.nanpercentile(anom[p][city], 95) - np.nanpercentile(anom[p][city], 5))
                                               for p in pass_tbl["overpass"]]
    pass_tbl.insert(2, "local_time", pass_tbl["solar_time_h"].map(clock))
    at = dict(zip(pass_tbl["overpass"], pass_tbl["local_time"]))
    by_year = used.assign(year=used["date"].str[:4]).pivot_table(index="year", columns="overpass", values="solar_time_h", aggfunc="mean")
    by_year = by_year[list(PASSES.values())].map(clock).reset_index()

    # ---- 1. Landsat against MODIS on the same day ---------------------------------------------------------
    crows = []
    for item_id, m in lmeta.items():
        date = m["datetime"][:10]
        pairs = [(pl, day_by_date[(date, pl)]) for pl in ("terra", "aqua") if (date, pl) in day_by_date]
        if not pairs:
            continue
        sc = load_scene.__wrapped__(item_id)
        clear = mg.from_landsat(np.isfinite(sc.lst).astype("float32"))
        l1k = np.where(clear >= 0.9, mg.from_landsat(sc.lst), np.nan)
        utc = int(m["datetime"][11:13]) + int(m["datetime"][14:16]) / 60
        for platform, d in pairs:
            ok = np.isfinite(l1k) & np.isfinite(d["lst"]) & (water_frac < 0.5)
            if ok.sum() < 200:
                continue
            x, y = d["lst"][ok], l1k[ok]
            fit = stats.linregress(x, y)
            crows.append(dict(
                date=date, landsat=m["platform"], modis=platform, pixels=int(ok.sum()),
                landsat_solar_time_h=utc + LON / 15, modis_solar_time_h=float(np.nanmean(d["time"][ok])),
                modis_view_angle_deg=float(np.nanmean(d["angle"][ok])),
                pearson_r=float(fit.rvalue), spearman_rho=float(stats.spearmanr(x, y).statistic),
                bias_landsat_minus_modis_c=float((y - x).mean()), rmse_c=float(np.sqrt(((y - x) ** 2).mean())),
                rmse_after_removing_bias_c=float((y - x).std()), slope=float(fit.slope),
                landsat_mean_c=float(y.mean()), modis_mean_c=float(x.mean())))
    cross = pd.DataFrame(crows)
    cross["time_difference_h"] = cross["landsat_solar_time_h"] - cross["modis_solar_time_h"]
    cross.to_csv(TABLES / "modis_vs_landsat.csv", index=False)
    close = cross[(cross["time_difference_h"].abs() <= 0.75) & (cross["modis_view_angle_deg"].abs() <= 40)]
    tfit = stats.linregress(cross["time_difference_h"], cross["bias_landsat_minus_modis_c"])
    # the ceiling for such a comparison: MODIS against MODIS (Terra and Aqua on the same day, about 3 h apart)
    twin = []
    for (date, platform), d in day_by_date.items():
        other = day_by_date.get((date, "aqua"))
        if platform != "terra" or other is None:
            continue
        ok = np.isfinite(d["lst"]) & np.isfinite(other["lst"]) & (water_frac < 0.5)
        if ok.sum() >= 1000:
            twin.append(float(np.corrcoef(d["lst"][ok], other["lst"][ok])[0, 1]))

    def agree(d: pd.DataFrame) -> dict:
        return dict(pairs=int(len(d)), pearson_r_median=float(d["pearson_r"].median()),
                    pearson_r_min=float(d["pearson_r"].min()), bias_median_c=float(d["bias_landsat_minus_modis_c"].median()),
                    bias_iqr_c=[float(d["bias_landsat_minus_modis_c"].quantile(q)) for q in (0.25, 0.75)],
                    rmse_after_removing_bias_median_c=float(d["rmse_after_removing_bias_c"].median()),
                    slope_median=float(d["slope"].median()))

    # ---- 2. the four times of day ------------------------------------------------------------------------------
    names = ["landsat_1104"] + list(PASSES.values())
    maps = dict(landsat_1104=landsat_anom, **anom)
    okc = city & np.all([np.isfinite(v) for v in maps.values()], axis=0)
    okp = okc & (city_frac >= 0.9)  # pattern statistics: pixels that lie almost wholly inside the city
    pattern = pd.DataFrame([[float(stats.spearmanr(maps[a][okp], maps[b][okp]).statistic) for b in names] for a in names],
                           index=names, columns=names)
    pattern.to_csv(TABLES / "modis_pattern_correlation.csv")
    frows = [dict(factor=k, **{n: float(stats.spearmanr(v[okp], maps[n][okp]).statistic) for n in names}) for k, v in factors.items()]
    ftab = pd.DataFrame(frows)
    ftab.to_csv(TABLES / "modis_factor_correlation.csv", index=False)

    drows = []
    for name, w in dfrac.items():
        row = dict(district=name)
        for n in names:
            ok = np.isfinite(maps[n]) & (w > 0) & (water_frac < 0.5)
            row[f"{n}_anomaly_c"] = float(np.average(maps[n][ok], weights=w[ok]))
        drows.append(row)
    dtab = pd.DataFrame(drows)
    for n in names:
        dtab[f"rank_{n}"] = dtab[f"{n}_anomaly_c"].rank(ascending=False).astype(int)
    dtab = dtab.sort_values("aqua_night_anomaly_c", ascending=False)
    dtab.to_csv(TABLES / "district_day_night.csv", index=False)
    rank_corr = {n: float(stats.spearmanr(dtab["landsat_1104_anomaly_c"], dtab[f"{n}_anomaly_c"]).statistic) for n in names[1:]}

    # day-night classes inside the city (terciles of the city's own distribution)
    day, night = landsat_anom, anom["aqua_night"]
    hi_d, hi_n = np.nanpercentile(day[okc], 100 * 2 / 3), np.nanpercentile(night[okc], 100 * 2 / 3)
    cls = np.zeros(mg.shape, "float32")
    cls[okc & (day >= hi_d) & (night >= hi_n)] = 1
    cls[okc & (day >= hi_d) & (night < hi_n)] = 2
    cls[okc & (day < hi_d) & (night >= hi_n)] = 3
    labels = {1: "hot by day and warm at night", 2: "hot by day, cools at night", 3: "warm at night only"}
    class_rows = []
    for code, label in labels.items():
        sel = cls == code
        class_rows.append(dict(day_night_class=label, area_km2=float(sel.sum() * abs(mg.transform.a * mg.transform.e) / 1e6),
                               share_of_city=float(sel.sum() / okc.sum()),
                               **{k: float(np.nanmean(v[sel])) for k, v in factors.items() if k not in ("water_share", "albedo")}))
    ctab = pd.DataFrame(class_rows)
    ctab.to_csv(TABLES / "day_night_classes.csv", index=False)

    # ---- rasters on the 30 m grid (each MODIS pixel repeated) and columns for the vector layers -------------------------
    city30 = district30 > 0
    night30 = np.where(city30, mg.to_landsat(anom["aqua_night"]), np.nan)
    write_raster("night_anomaly_c", night30, desc=f"MODIS Aqua night (about {at['aqua_night']}) LST anomaly vs city median, summers 2021-2026, 1 km")
    write_raster("evening_anomaly_c", np.where(city30, mg.to_landsat(anom["terra_night"]), np.nan),
                 desc=f"MODIS Terra night (about {at['terra_night']}) LST anomaly vs city median, summers 2021-2026, 1 km")
    write_raster("afternoon_anomaly_c", np.where(city30, mg.to_landsat(anom["aqua_day"]), np.nan),
                 desc=f"MODIS Aqua day (about {at['aqua_day']}) LST anomaly vs city median, summers 2021-2026, 1 km")
    write_raster("day_night_class", np.where(city30, np.nan_to_num(mg.to_landsat(cls)), 0), dtype="uint8", nodata=0,
                 desc="1 hot by day and warm at night, 2 hot by day and cools at night, 3 warm at night only (1 km)")

    def sample(lon: pd.Series, lat: pd.Series) -> np.ndarray:
        from pyproj import Transformer
        x, y = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True).transform(lon.to_numpy(), lat.to_numpy())
        col, row = ~GRID.transform * (x, y)
        r, c_ = np.clip(row.astype(int), 0, GRID.height - 1), np.clip(col.astype(int), 0, GRID.width - 1)
        return night30[r, c_]

    night_thr = float(hi_n)
    for vec, table in (("priority_grid", "priority_ranked"), ("hotspots", "hotspots_ranked")):
        g = gpd.read_file(VECTORS / f"{vec}.geojson")
        g["night_anomaly_c"] = np.round(sample(g["lon"], g["lat"]), 2)
        g["warm_at_night"] = g["night_anomaly_c"] >= night_thr
        g.to_file(VECTORS / f"{vec}.geojson", driver="GeoJSON")
        g.drop(columns="geometry").to_csv(TABLES / f"{table}.csv", index=False)
    pg = gpd.read_file(VECTORS / "priority_grid.geojson")
    hs = gpd.read_file(VECTORS / "hotspots.geojson")
    top = pg[pg["priority_score"] >= pg["priority_score"].quantile(0.9)]

    summary = dict(
        product="MOD11A1 / MYD11A1 v6.1 daily LST, 1 km; quality flags: LST produced, error <= 2 K",
        composite_period=f"June-August {YEARS[0]}-{YEARS[1]}", min_overpasses_per_pixel=MIN_OBS,
        cross_sensor=dict(
            pairs_all=agree(cross), pairs_within_45_min_and_40_deg=agree(close),
            modis_terra_vs_aqua_same_day=dict(pairs=len(twin), pearson_r_median=float(np.median(twin)),
                                              pearson_r_iqr=[float(np.percentile(twin, q)) for q in (25, 75)]),
            bias_vs_time_difference=dict(slope_c_per_hour=float(tfit.slope), intercept_c=float(tfit.intercept), r=float(tfit.rvalue)),
            note="Landsat averaged to MODIS pixels with >= 90 % clear cover. The bias mixes the difference in overpass time "
                 "(the surface warms by several deg C per hour in the morning), view angle and algorithm."),
        overpasses=pass_tbl.round(3).to_dict("records"),
        overpass_local_time_by_year=by_year.to_dict("records"),
        overpass_time_note="Tashkent clock time (UTC+5) of the mean overpass. Terra and Aqua no longer keep their orbits: "
                           "Terra passes earlier and Aqua later every year, so a composite mixes times about two hours apart.",
        pattern_spearman_vs_landsat={n: float(pattern.loc["landsat_1104", n]) for n in names[1:]},
        district_rank_spearman_vs_landsat=rank_corr,
        day_night_classes=ctab.round(3).to_dict("records"), night_warm_threshold_c=night_thr,
        priority_top_decile_warm_at_night_share=float(top["warm_at_night"].mean()),
        robust_priority_warm_at_night_share=float(pg[pg["robust_priority"]]["warm_at_night"].mean()),
        hotspot_area_warm_at_night_share=float(hs.loc[hs["warm_at_night"], "area_ha"].sum() / hs["area_ha"].sum()),
        hotspot_area_warm_at_night_by_type_share=(hs[hs["warm_at_night"]].groupby("surface_type")["area_ha"].sum() /
                                                  hs.groupby("surface_type")["area_ha"].sum()).fillna(0).round(3).to_dict(),
        caveat="1 km pixels mix many surfaces; night results describe neighbourhoods, not blocks. MODIS view angles reach "
               "65 degrees, which enlarges and shifts the footprint.",
    )
    (TABLES / "modis_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    from .s09_validation import md_table
    cs = summary["cross_sensor"]
    L = ["# A second sensor: MODIS", "", "Generated by `python -m uhi.s11_modis`.", "",
         summary["product"] + ". " + summary["caveat"], "",
         "## 1. Landsat against MODIS on the same day", "", cs["note"], "",
         md_table(pd.DataFrame([dict(subset="all pairs", **cs["pairs_all"]),
                                dict(subset="within 45 min and 40 deg view angle", **cs["pairs_within_45_min_and_40_deg"])])), "",
         f"For scale: MODIS against MODIS on the same day (Terra and Aqua, about three hours apart, {cs['modis_terra_vs_aqua_same_day']['pairs']} "
         f"days) gives a median pattern correlation of {cs['modis_terra_vs_aqua_same_day']['pearson_r_median']:.2f}.", "",
         f"The bias grows with the time between the two overpasses: {cs['bias_vs_time_difference']['slope_c_per_hour']:+.2f} deg C "
         f"per hour (r = {cs['bias_vs_time_difference']['r']:.2f}); extrapolated to simultaneous overpasses it is "
         f"{cs['bias_vs_time_difference']['intercept_c']:+.2f} deg C: the Landsat product reads warmer than MOD11A1. A cold bias of 3-5 K of the "
         "MOD11 split-window product over arid and semi-arid land is documented by NASA (it is the reason the MOD21 product exists); "
         "the size found here fits that. It is one more reason why this project works with within-scene anomalies and not with "
         "absolute temperatures.", "",
         md_table(cross[["date", "landsat", "modis", "pixels", "time_difference_h", "modis_view_angle_deg", "pearson_r",
                         "bias_landsat_minus_modis_c", "rmse_after_removing_bias_c", "slope"]].sort_values(["date", "modis"])), "",
         f"## 2. Four times of day, {summary['composite_period']}", "",
         "Anomaly = LST minus the median of the city pixels of the same overpass. `city_minus_surroundings` compares the city "
         "with the land around it inside the study window (41.15-41.45 N, 69.10-69.50 E). `local_time` is Tashkent clock "
         "time, `solar_time_h` the local solar time stored in the product.", "",
         md_table(pass_tbl, 2), "",
         summary["overpass_time_note"] + " Mean clock time of the overpasses used, by summer:", "", md_table(by_year), "",
         "Rank correlation of the anomaly pattern inside the city (1 km pixels):", "", md_table(pattern.reset_index(), 2), "",
         "Rank correlation of each pattern with urban factors (1 km pixels inside the city):", "", md_table(ftab, 2), "",
         "## 3. Districts by day and by night", "", md_table(dtab, 2), "",
         "Rank correlation of district anomalies with the Landsat late-morning ranking: " +
         ", ".join(f"{k} {v:.2f}" for k, v in rank_corr.items()) + ".", "",
         "## 4. Hot by day, warm at night", "",
         f"Upper third of the city by day (Landsat, 11:04) and by night (Aqua, about {at['aqua_night']}; threshold {night_thr:+.2f} deg C).", "",
         md_table(ctab, 2), "",
         f"{summary['hotspot_area_warm_at_night_share']:.0%} of the persistent-hotspot area lies in pixels that are also warm at "
         f"night; by surface type: " + ", ".join(f"{k} {v:.0%}" for k, v in summary["hotspot_area_warm_at_night_by_type_share"].items()) + ". "
         f"{summary['priority_top_decile_warm_at_night_share']:.0%} of the top-decile priority cells and "
         f"{summary['robust_priority_warm_at_night_share']:.0%} of the robust priority cells are warm at night as well.", ""]
    (REPORTS / "modis_report.md").write_text("\n".join(L), encoding="utf-8")

    pd.set_option("display.width", 250)
    print(json.dumps(cs, indent=1, default=float))
    print(pass_tbl.round(2).to_string(index=False))
    print(pattern.round(2).to_string())
    print(ftab.round(2).to_string(index=False))
    print(dtab.round(2).to_string(index=False))
    print(ctab.round(2).to_string(index=False))
    print({k: summary[k] for k in ("district_rank_spearman_vs_landsat", "priority_top_decile_warm_at_night_share",
                                    "robust_priority_warm_at_night_share", "hotspot_area_warm_at_night_share",
                                    "hotspot_area_warm_at_night_by_type_share")})


if __name__ == "__main__":
    main()
