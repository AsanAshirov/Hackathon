"""Optional step - ECOSTRESS: the city at 70 m at other times of day, including the night.

Landsat sees Tashkent at about 11:04. MODIS (step 11) adds the afternoon and the night, but at 1 km.
ECOSTRESS on the International Space Station measures land surface temperature at about 70 m, and
because the station's orbit is not sun-synchronous the overpass time changes from day to day. Summer
scenes can therefore be grouped into night, morning, midday and evening.

The files are free but are served only to logged-in users of NASA Earthdata. Create an account at
https://urs.earthdata.nasa.gov and put the login into the file .netrc in your home folder:

    machine urs.earthdata.nasa.gov login <login> password <password>

    python -m uhi.ecostress --list       # what exists for the city; needs no login
    python -m uhi.ecostress              # download, composites, comparison with Landsat and MODIS, report

Product: ECO_L2T_LSTE version 002 (tiled, 70 m, MGRS tile 42TWL), NASA LP DAAC.
Everything else in the project works without this step, and nothing in the delivered results comes from it.

Status: the catalogue listing (`--list`) and the helper functions are tested. The download and the processing
have not been run on real files yet; the assumptions about the file format (kelvin as float32, cloud = 1,
quality bits 0-1) must be checked on the first downloaded scene before any number from it is used.
"""
from __future__ import annotations

import argparse
import json
import netrc
from collections import Counter
from datetime import datetime, timedelta, timezone

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import stats

from . import config as C
from .grid import GRID
from .s03_layers import load as load_layer
from .s04_hotspots import RASTERS, TABLES, VECTORS, write_raster
from .s05_features import cell, read_out
from .scene import robust_center_scale

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
PRODUCT, VERSION, TILE = "ECO_L2T_LSTE", "002", "42TWL"
LOGIN_HOST = "urs.earthdata.nasa.gov"
ASSETS = ("LST", "LST_err", "QC", "cloud", "view_zenith")
RAW = C.RAW / "ecostress"
REPORTS = C.OUT / "reports"
YEARS = (2021, 2026)  # summers used for the composites (same span as the Landsat hotspot map)
MONTHS = (6, 7, 8)
UTC_OFFSET_H = 5  # Tashkent clock time
# parts of the day in Tashkent clock time [from, to); in summer the sun rises at about 05:00 and sets at about 20:00
PARTS = {"night": (22, 5), "morning": (5, 10), "midday": (10, 15), "evening": (15, 22)}
MIN_CITY_VALID = 0.7  # share of city pixels that must be valid for a scene to be used
MIN_OBS = 3  # scenes per pixel for a composite value
MAX_ERR_K = 2.5  # per-pixel LST uncertainty reported by the product
MIN_AGREEMENT = 0.3  # a scene must correlate at least this much with the other scenes of its part of the day
FACTORS = dict(ndvi=("out", "ndvi_mean"), bare_soil_index=("out", "bsi_mean"), albedo=("out", "albedo_mean"),
               tree_canopy=("layer", "canopy_frac"), building_share=("layer", "bldg_frac"), road_share=("layer", "road_frac"),
               industrial_share=("layer", "industrial_frac"), water_share=("layer", "water_frac"))


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- catalogue (no login needed)
def local_time(utc: datetime) -> datetime:
    return utc + timedelta(hours=UTC_OFFSET_H)


def part_of_day(hour: float) -> str:
    for name, (start, end) in PARTS.items():
        if (start <= hour < end) if start < end else (hour >= start or hour < end):
            return name
    raise ValueError(hour)


def search(years: tuple[int, int] = YEARS, months: tuple[int, ...] = MONTHS) -> list[dict]:
    """Granules of the city's tile from the public CMR catalogue, with clock time and file links."""
    out, page = {}, 1
    while True:
        r = requests.get(CMR, timeout=180, params={
            "short_name": PRODUCT, "version": VERSION, "readable_granule_name[]": f"*_{TILE}_*",
            "options[readable_granule_name][pattern]": "true", "page_size": 400, "page_num": page,
            "temporal": f"{years[0]}-01-01T00:00:00Z,{years[1]}-12-31T23:59:59Z"})
        r.raise_for_status()
        entries = r.json()["feed"].get("entry", [])
        for e in entries:
            utc = datetime.fromisoformat(e["time_start"][:19]).replace(tzinfo=timezone.utc)
            loc = local_time(utc)
            if loc.month not in months:
                continue
            gid = e["producer_granule_id"]
            links = {a: l["href"] for l in e["links"] for a in ASSETS
                     if l["href"].startswith("https://") and l["href"].endswith(f"{gid}_{a}.tif")}
            out[gid] = dict(id=gid, utc=utc.isoformat(), local=loc.strftime("%Y-%m-%d %H:%M"), year=loc.year,
                            hour=loc.hour + loc.minute / 60, part=part_of_day(loc.hour + loc.minute / 60), links=links)
        if len(entries) < 400:
            break
        page += 1
    return sorted(out.values(), key=lambda g: g["utc"])


# ----------------------------------------------------------------------------- download (Earthdata login)
def session() -> requests.Session:
    """A session that logs in with the entry of ~/.netrc. The password is read by `requests`, never printed."""
    try:
        found = netrc.netrc().authenticators(LOGIN_HOST)
    except (FileNotFoundError, netrc.NetrcParseError):
        found = None
    if not found:
        raise SystemExit(
            "No NASA Earthdata login found. ECOSTRESS files are free but need an account:\n"
            "  1. register at https://urs.earthdata.nasa.gov\n"
            f"  2. add this line to the file .netrc in your home folder:\n     machine {LOGIN_HOST} login <login> password <password>\n"
            "The rest of the project does not need this step.")
    return requests.Session()


def fetch(s: requests.Session, url: str, path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    r = s.get(url, stream=True, timeout=180)
    if r.status_code in (401, 403):
        raise SystemExit(f"NASA Earthdata refused the download (HTTP {r.status_code}). Check the login in ~/.netrc. If it is right, "
                         f"open this address once in a browser, log in and approve the application it asks for:\n  {url}")
    r.raise_for_status()
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    tmp.replace(path)


def download(granules: list[dict]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [(g, a) for g in granules for a in ASSETS if not (RAW / g["id"] / f"{a}.tif").exists()]
    if not todo:
        log(f"ECOSTRESS: {len(granules)} scenes already on disk")
        return
    s = session()
    log(f"ECOSTRESS: downloading {len(todo)} files of {len(granules)} scenes")
    for i, (g, a) in enumerate(todo, 1):
        (RAW / g["id"]).mkdir(exist_ok=True)
        if a not in g["links"]:
            continue
        fetch(s, g["links"][a], RAW / g["id"] / f"{a}.tif")
        if i % 50 == 0:
            log(f"  {i}/{len(todo)}")


# ----------------------------------------------------------------------------- one scene on the Landsat grid
def to_grid(path, how: Resampling, fill=np.nan) -> np.ndarray:
    dst = np.full(GRID.shape, fill, "float32")
    with rasterio.open(path) as src:
        nodata = src.nodata
        reproject(rasterio.band(src, 1), dst, src_nodata=nodata, dst_transform=GRID.transform, dst_crs=C.CRS,
                  dst_nodata=fill, resampling=how)
    return dst


def kelvin_to_celsius(lst: np.ndarray) -> np.ndarray:
    """The tiled product stores LST in kelvin as float32; 0 and non-finite values are gaps."""
    lst = np.where(np.isfinite(lst) & (lst > 150) & (lst < 400), lst, np.nan)
    return (lst - 273.15).astype("float32")


def clear_mask(qc: np.ndarray, cloud: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Mandatory QA (bits 0-1 of QC) 0 = best or 1 = nominal, final cloud mask clear, reported error small."""
    q = np.nan_to_num(qc, nan=3).astype("uint16") & 3
    return (q <= 1) & (np.nan_to_num(cloud, nan=1) == 0) & (np.nan_to_num(err, nan=99) <= MAX_ERR_K)


def load_scene(gid: str) -> dict | None:
    d = RAW / gid
    if not all((d / f"{a}.tif").exists() for a in ASSETS):
        return None
    lst = kelvin_to_celsius(to_grid(d / "LST.tif", Resampling.bilinear))
    ok = clear_mask(to_grid(d / "QC.tif", Resampling.nearest), to_grid(d / "cloud.tif", Resampling.nearest),
                    to_grid(d / "LST_err.tif", Resampling.nearest))
    return dict(lst=np.where(ok, lst, np.nan), zenith=to_grid(d / "view_zenith.tif", Resampling.nearest))


def corr(a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 200:
        return dict(cells=int(ok.sum()), pearson_r=np.nan, spearman_rho=np.nan)
    return dict(cells=int(ok.sum()), pearson_r=float(np.corrcoef(a[ok], b[ok])[0, 1]),
                spearman_rho=float(stats.spearmanr(a[ok], b[ok]).statistic))


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        return np.nanmean(a[:h, :w].reshape(h // f, f, w // f, f), axis=(1, 3))


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="only list what the catalogue holds (no login needed)")
    ap.add_argument("--limit", type=int, help="use only the first N scenes (for a quick test)")
    args = ap.parse_args()

    granules = search()
    counts = Counter((g["year"], g["part"]) for g in granules)
    log(f"ECOSTRESS {PRODUCT} v{VERSION}, tile {TILE}: {len(granules)} summer scenes {YEARS[0]}-{YEARS[1]}")
    log(pd.DataFrame([{"year": y, **{p: counts.get((y, p), 0) for p in PARTS}} for y in range(YEARS[0], YEARS[1] + 1)]).to_string(index=False))
    if args.list:
        return
    if args.limit:
        granules = granules[: args.limit]
    download(granules)
    REPORTS.mkdir(parents=True, exist_ok=True)

    district = load_layer("district_id")
    city = (district > 0) & (load_layer("water_frac") < 0.5)
    city90 = cell(city.astype("float32")) >= 0.5

    # ---- every scene: anomaly against the city median of that scene --------------------------------------
    rows, anom30, anom90 = [], {}, {}
    for g in granules:
        row = dict(scene=g["id"], local_time=g["local"], part=g["part"], used=False)
        sc = load_scene(g["id"])
        if sc is None:
            rows.append({**row, "reason": "files missing"})
            continue
        share = float(np.isfinite(sc["lst"][city]).mean())
        row["city_valid_share"] = share
        if share < MIN_CITY_VALID:
            rows.append({**row, "reason": "cloud or gaps over the city"})
            continue
        med, sig = robust_center_scale(sc["lst"][city])
        an = np.where(city, sc["lst"] - med, np.nan).astype("float32")
        anom30[g["id"]], anom90[g["id"]] = an.astype("float16"), np.where(city90, cell(an), np.nan)
        rows.append({**row, "used": True, "city_median_c": med, "robust_sigma_c": sig,
                     "view_zenith_deg": float(np.nanmean(sc["zenith"][city]))})
    scenes = pd.DataFrame(rows)

    # ---- drop scenes that disagree with the other scenes of the same part of the day ---------------------
    # (ECOSTRESS scenes can be shifted by geolocation errors or keep thin cloud that the mask missed)
    for part in PARTS:
        ids = [i for i in scenes.loc[scenes["used"] & (scenes["part"] == part), "scene"]]
        if len(ids) < 3:
            continue
        stack = np.stack([anom90[i] for i in ids])
        total, n = np.nansum(stack, axis=0), np.isfinite(stack).sum(axis=0)
        for k, i in enumerate(ids):
            others = (total - np.nan_to_num(stack[k])) / np.maximum(n - np.isfinite(stack[k]), 1)
            others[(n - np.isfinite(stack[k])) < 1] = np.nan
            r = corr(stack[k], others)["pearson_r"]
            scenes.loc[scenes["scene"] == i, "agreement_with_other_scenes_r"] = r
            if np.isfinite(r) and r < MIN_AGREEMENT:
                scenes.loc[scenes["scene"] == i, ["used", "reason"]] = [False, "disagrees with the other scenes"]
    scenes.to_csv(TABLES / "ecostress_scenes.csv", index=False)

    # ---- composites --------------------------------------------------------------------------------------
    comp, comp90, part_rows = {}, {}, []
    for part in PARTS:
        sel = scenes[scenes["used"] & (scenes["part"] == part)]
        if len(sel) < MIN_OBS:
            log(f"  {part}: {len(sel)} usable scenes, no composite")
            continue
        stack = np.stack([anom30[i].astype("float32") for i in sel["scene"]])
        n = np.isfinite(stack).sum(axis=0)
        with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            mean = np.where(n >= MIN_OBS, np.nanmean(stack, axis=0), np.nan).astype("float32")
        comp[part], comp90[part] = mean, np.where(city90, cell(mean), np.nan)
        hours = pd.to_datetime(sel["local_time"]).dt.hour + pd.to_datetime(sel["local_time"]).dt.minute / 60
        part_rows.append(dict(
            part=part, scenes=len(sel), first_local_time=sel["local_time"].min()[11:], last_local_time=sel["local_time"].max()[11:],
            median_hour=float(((hours - 12) % 24).median() + 12) % 24, city_median_c=float(sel["city_median_c"].mean()),
            robust_sigma_c=float(sel["robust_sigma_c"].mean()), city_covered_share=float(np.isfinite(mean[city]).mean()),
            p95_minus_p05_within_city_c=float(np.nanpercentile(mean[city], 95) - np.nanpercentile(mean[city], 5))))
        write_raster(f"eco_{part}_anomaly_c", mean,
                     desc=f"ECOSTRESS {part} LST anomaly vs city median, {len(sel)} scenes, summers {YEARS[0]}-{YEARS[1]}, 70 m")
    parts = pd.DataFrame(part_rows)
    log(parts.round(2).to_string(index=False))
    if parts.empty:
        raise SystemExit("No part of the day has enough clear scenes.")

    # ---- 1. against Landsat (90 m cells) and MODIS (1 km blocks) -----------------------------------------
    landsat90 = np.where(city90, cell(np.where(city, read_out("mean_anomaly_c"), np.nan)), np.nan)
    modis = {k: np.where(city, read_out(v), np.nan) for k, v in dict(
        modis_afternoon="afternoon_anomaly_c", modis_evening="evening_anomaly_c", modis_night="night_anomaly_c").items()
        if (RASTERS / f"{v}.tif").exists()}
    km = 33  # 33 x 30 m = 990 m, about one MODIS pixel
    prow = []
    for part in comp:
        r = dict(part=part, **{f"landsat_90m_{k}": v for k, v in corr(comp90[part], landsat90).items() if k != "cells"})
        for name, m in modis.items():
            r[f"{name}_1km_spearman"] = corr(block_mean(comp[part], km), block_mean(m, km))["spearman_rho"]
        prow.append(r)
    pattern = pd.DataFrame(prow)
    pattern.to_csv(TABLES / "ecostress_pattern_correlation.csv", index=False)
    log(pattern.round(2).to_string(index=False))

    # ---- 2. what goes with heat at each part of the day (90 m cells) -------------------------------------
    fac = {k: np.where(city90, cell((read_out if kind == "out" else load_layer)(name)), np.nan) for k, (kind, name) in FACTORS.items()}
    factor = pd.DataFrame([{"factor": k, "landsat_11h": corr(landsat90, v)["spearman_rho"],
                            **{p: corr(comp90[p], v)["spearman_rho"] for p in comp}} for k, v in fac.items()])
    factor.to_csv(TABLES / "ecostress_factor_correlation.csv", index=False)
    log(factor.round(2).to_string(index=False))

    # ---- 3. districts ------------------------------------------------------------------------------------
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    drow = []
    for did, name in dnames.items():
        m = (district == did) & city
        drow.append({"district": name, "landsat_11h_c": float(np.nanmean(read_out("mean_anomaly_c")[m])),
                     **{f"{p}_c": float(np.nanmean(comp[p][m])) for p in comp}})
    dist = pd.DataFrame(drow)
    for c in [c for c in dist.columns if c.endswith("_c")]:
        dist[c.replace("_c", "_rank")] = dist[c].rank(ascending=False).astype(int)
    dist.to_csv(TABLES / "ecostress_district.csv", index=False)

    # ---- 4. hot by day, warm at night: classes at 70 m -----------------------------------------------------
    summary = dict(product=f"{PRODUCT} v{VERSION}", tile=TILE, resolution_m=70, summers=list(YEARS),
                   scenes_found=len(granules), scenes_used=int(scenes["used"].sum()),
                   scenes_dropped=scenes.loc[~scenes["used"], "reason"].value_counts().to_dict(),
                   parts=parts.to_dict("records"), pattern=pattern.to_dict("records"))
    if "night" in comp:
        day, night = np.where(city, read_out("mean_anomaly_c"), np.nan), comp["night"]
        ok = np.isfinite(day) & np.isfinite(night)
        hi_d, hi_n = np.nanpercentile(day[ok], 200 / 3), np.nanpercentile(night[ok], 200 / 3)
        cls = np.zeros(GRID.shape, "uint8")
        cls[ok & (day >= hi_d) & (night >= hi_n)] = 1
        cls[ok & (day >= hi_d) & (night < hi_n)] = 2
        cls[ok & (day < hi_d) & (night >= hi_n)] = 3
        write_raster("eco_day_night_class", cls, dtype="uint8", nodata=0,
                     desc="1 hot by day and warm at night, 2 hot by day and cools at night, 3 warm at night only (Landsat 11 h, ECOSTRESS night, 70 m)")
        ha = 0.09
        hot = read_out("persistent_hotspot") > 0
        inside = hot & ok
        summary["night"] = dict(
            day_night_rank_correlation_90m=corr(comp90["night"], landsat90)["spearman_rho"],
            class_km2={"hot by day and warm at night": float((cls == 1).sum() * ha / 100),
                       "hot by day, cools at night": float((cls == 2).sum() * ha / 100),
                       "warm at night only": float((cls == 3).sum() * ha / 100)},
            hotspot_area_with_night_data_share=float(inside.sum() / max(hot.sum(), 1)),
            hotspot_area_warm_at_night_share=float((night[inside] >= hi_n).mean()) if inside.any() else None,
            hotspot_mean_night_anomaly_c=float(np.nanmean(night[inside])) if inside.any() else None,
            warmest_districts_at_night=dist.sort_values("night_c", ascending=False)["district"].head(3).tolist(),
            coolest_districts_at_night=dist.sort_values("night_c")["district"].head(3).tolist())
    summary["limitations"] = [
        "ECOSTRESS passes at irregular times: a composite mixes hours within its part of the day, and the number of clear scenes is small.",
        "Scenes can be shifted by a pixel or more; scenes that disagree with the others of their part of the day are dropped.",
        "The retrieval uses the same kind of emissivity estimate as Landsat: metal roofs read too cold here as well.",
        "Surface temperature at night is not air temperature either, but the two are closer at night than by day.",
    ]
    (TABLES / "ecostress_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    # ---- report ----------------------------------------------------------------------------------------------
    md = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + [
        "| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in df.itertuples(index=False)])
    L = ["# ECOSTRESS: the city at 70 m at other times of day", "", "Generated by `python -m uhi.ecostress`.", "",
         f"{summary['scenes_found']} summer scenes {YEARS[0]}-{YEARS[1]} of tile {TILE}; {summary['scenes_used']} used. "
         f"Dropped: {summary['scenes_dropped']}.", "", "## 1. Parts of the day", "", md(parts), "",
         "## 2. Agreement with Landsat (90 m cells) and MODIS (1 km blocks)", "", md(pattern), "",
         "## 3. What goes with heat at each part of the day (Spearman, 90 m cells)", "", md(factor), "",
         "## 4. Districts", "", md(dist), ""]
    if "night" in summary:
        n = summary["night"]
        L += ["## 5. Hot by day, warm at night", "",
              f"Rank correlation of the night pattern with the Landsat late-morning pattern: {n['day_night_rank_correlation_90m']:.2f}.", "",
              f"Classes (upper third of the city by day and by night): {n['class_km2']} km2.", "",
              f"{n['hotspot_area_warm_at_night_share']:.0%} of the persistent-hotspot area is still in the warm third at night "
              f"(night data cover {n['hotspot_area_with_night_data_share']:.0%} of it).", ""]
    L += ["## Limitations", ""] + [f"- {x}" for x in summary["limitations"]]
    (REPORTS / "ecostress_report.md").write_text("\n".join(L), encoding="utf-8")
    log(f"report: {REPORTS / 'ecostress_report.md'}")


if __name__ == "__main__":
    main()
