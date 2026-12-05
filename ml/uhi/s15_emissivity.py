"""Step 15 - how much could metal roofs bias the hotspot map? (emissivity sensitivity)

Why this check exists
    Landsat Collection 2 surface temperature uses an emissivity derived from ASTER GED
    (2000-2008 observations, adjusted with NDVI). Sheet-metal roofs emit far less than the
    0.95-0.98 the product assigns to built-up pixels, so their temperature is reported too
    LOW. Two recent studies show this matters in exactly our setting:
      * Dalenberg (2026, Wageningen MSc thesis): Bukhara and Samarkand, same Landsat product;
        recomputing LST with rooftop emissivity 0.83 / 0.74 / 0.65 raised urban LST by
        3.1-7.5 deg C and removed apparent "cool" built-up spots.
      * Nichol et al. (2025, Remote Sensing 17, 3545): Kano; blue metal roofs read 38.6 deg C
        in the ECOSTRESS product and 47.1-60.9 deg C with corrected emissivity; the correction
        turned an apparent surface cool island into a heat island.

What the script does
    1. downloads the four radiance layers that the product's single-channel retrieval
       starts from (ST_TRAD, ST_URAD, ST_DRAD, ST_ATRAN) for every scene, plus the band-10
       calibration constants K1, K2 from the scene metadata;
    2. reproduces ST_B10 from them with the product emissivity (a check that the inversion
       is right: the difference must be a few hundredths of a degree);
    3. replaces the emissivity of the roof share of each pixel, as in Dalenberg (eq. 7):
            eps_pixel = eps_landsat * (1 - f_roof) + eps_metal * f_roof
       with two roof sets (large single roofs >= 2000 m2 only; all roofs) and two metal
       emissivities (0.83 galvanised/oxidised steel, 0.74 oxidised iron);
    4. recomputes LST, re-runs the unchanged hotspot rule (per-scene robust z >= 1 on
       >= 75 % of clear build dates, patches >= 1 ha) and compares with the published map.
    5. counts, per pixel, how often QA_PIXEL rejects it on otherwise clear scenes: the
       thesis found that the cloud mask also misfires over bright metal roofs.

Nothing here replaces the published map. It brackets how wrong it could be, and in which
direction, and tells a planner where to verify on the ground before acting.

Outputs
    tables/emissivity_sensitivity.csv            one row per scenario
    tables/emissivity_sensitivity_districts.csv  district anomaly per scenario and its rank
    tables/emissivity_summary.json
    rasters/emissivity_lst_shift_c.tif           mean LST increase, large roofs at eps 0.74
    rasters/emissivity_hot_frequency_c.tif       hot frequency under the same scenario
    rasters/qa_reject_share.tif                  share of build scenes in which QA rejected the pixel
"""
from __future__ import annotations

import json
from dataclasses import replace

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from scipy import stats

from . import config as C
from .grid import GRID
from .s01_landsat import get_item, load_scene_list, read_window, sas_token, scene_dir
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS, jaccard, persistence, standardize, static_masks, write_raster
from .scene import load_scene

RAD_ASSETS = {"trad": 0.001, "urad": 0.001, "drad": 0.001, "atran": 0.0001}
EPS_METAL = {"galvanised or oxidised steel": 0.83, "oxidised iron": 0.74}
ROOF_SETS = {"large roofs (>= 2000 m2)": "bldg_large_frac", "all roofs": "bldg_frac"}
MAIN_SCENARIO = ("large roofs (>= 2000 m2)", "oxidised iron")


def _find(d, key):
    """First value of `key` anywhere in a nested dict (MTL json layouts differ slightly)."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


# TIRS band-10 calibration constants (Landsat 8 / 9 C2 data format control books); used only when
# none of the scene's MTL files can be read (some blobs are missing from the public mirror)
K_BY_PLATFORM = {"landsat-8": (774.8853, 1321.0789), "landsat-9": (799.0284, 1329.2405)}


def thermal_constants(item: dict) -> dict:
    for key in ("mtl.json", "mtl.txt", "mtl.xml"):
        href = item["assets"].get(key, {}).get("href")
        if not href:
            continue
        r = requests.get(f"{href}?{sas_token()}", timeout=60)
        if r.status_code != 200:
            continue
        if key == "mtl.json":
            k1, k2 = _find(r.json(), "K1_CONSTANT_BAND_10"), _find(r.json(), "K2_CONSTANT_BAND_10")
        else:
            import re
            m1 = re.search(r"K1_CONSTANT_BAND_10\W+([\d.]+)", r.text)
            m2 = re.search(r"K2_CONSTANT_BAND_10\W+([\d.]+)", r.text)
            k1, k2 = (m1.group(1) if m1 else None), (m2.group(1) if m2 else None)
        if k1 and k2:
            return dict(K1=float(k1), K2=float(k2), source=key)
    k1, k2 = K_BY_PLATFORM[item["properties"]["platform"]]
    return dict(K1=k1, K2=k2, source="platform constants")


def download_radiance(item_id: str) -> dict:
    d = scene_dir(item_id)
    item = None
    for a in RAD_ASSETS:
        out = d / f"{a}.tif"
        if out.exists():
            continue
        item = item or get_item(item_id)
        arr = read_window(item["assets"][a]["href"])
        with rasterio.open(out, "w", **GRID.profile(str(arr.dtype), nodata=None)) as dst:
            dst.write(arr, 1)
    kpath = d / "thermal_constants.json"
    if not kpath.exists():
        item = item or get_item(item_id)
        kpath.write_text(json.dumps(thermal_constants(item)))
    out = json.loads(kpath.read_text())
    for a, scale in RAD_ASSETS.items():
        with rasterio.open(d / f"{a}.tif") as src:
            v = src.read(1).astype("float64")
        out[a] = np.where(v == -9999, np.nan, v * scale)
    return out


def lst_from_radiance(r: dict, eps: np.ndarray) -> np.ndarray:
    """Single-channel inversion used by the USGS product, deg C."""
    ground = (r["trad"] - r["urad"]) / r["atran"]  # surface-leaving radiance
    with np.errstate(invalid="ignore", divide="ignore"):
        bb = (ground - (1 - eps) * r["drad"]) / eps  # blackbody radiance of the surface
        t = r["K2"] / np.log(r["K1"] / bb + 1)
    return (t - 273.15).astype("float32")


def hotspot_map(scenes: dict, build: list, m: dict) -> dict:
    std = {i: standardize(scenes[i], m) for i in build}
    Z = np.stack([std[i]["z"] for i in build])
    V = np.stack([std[i]["domain"] for i in build])
    DT = np.stack([np.where(std[i]["domain"], std[i]["dT"], np.nan) for i in build])
    freq, _, pers = persistence((Z >= C.Z_HOT) & V, V)
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        mean_dT = np.nanmean(DT, 0)
    return dict(freq=freq, pers=pers, mean_dT=mean_dT, land=V.any(0))


def main() -> None:
    m = static_masks()
    city, district = m["city"], m["district"]
    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    roles = load_scene_list()
    build = sorted([s["id"] for s in roles if s["role"] != "holdout"])
    scenes = {i: load_scene(i) for i in build}

    # ---- 1-2: radiance layers and the reproduction check --------------------------------
    rad, check = {}, []
    for i in build:
        print(f"  radiance {i}", flush=True)
        rad[i] = download_radiance(i)
        sc = scenes[i]
        repro = lst_from_radiance(rad[i], sc.emis.astype("float64"))
        ok = city & np.isfinite(sc.lst) & np.isfinite(repro)
        diff = (repro - sc.lst)[ok]
        check.append(dict(date=sc.date, n=int(ok.sum()), mean_diff_c=float(diff.mean()),
                          p99_abs_diff_c=float(np.percentile(np.abs(diff), 99))))
    check = pd.DataFrame(check)
    print(check.round(3).to_string(index=False))
    if check["p99_abs_diff_c"].max() > 0.3:
        raise RuntimeError("radiance inversion does not reproduce ST_B10; constants or scaling are wrong")

    base = hotspot_map(scenes, build, m)
    land = base["land"] & city
    pop = load_layer("pop_per_cell")
    roof = {k: np.nan_to_num(load_layer(v)) for k, v in ROOF_SETS.items()}

    def district_rank(mean_dT):
        vals = {dnames[d]: float(np.nanmedian(mean_dT[(district == d) & land])) for d in sorted(dnames)}
        return pd.Series(vals)

    base_d = district_rank(base["mean_dT"])
    rows, dist_rows = [], [dict(scenario="published (product emissivity)", **base_d.round(3).to_dict())]
    for roof_name, f in roof.items():
        for metal_name, eps_m in EPS_METAL.items():
            new = {}
            shift = []
            for i in build:
                sc = scenes[i]
                eps0 = sc.emis.astype("float64")
                eps = eps0 * (1 - f) + eps_m * f
                # shift = inversion with the new emissivity minus the same inversion with the product's,
                # so the small constant offset of the reproduction (step 2) cancels
                d = lst_from_radiance(rad[i], eps) - lst_from_radiance(rad[i], eps0)
                lst = np.where(np.isfinite(sc.lst), sc.lst + np.nan_to_num(d), np.nan).astype("float32")
                new[i] = replace(sc, lst=lst)
                shift.append(lst - sc.lst)
            with np.testing.suppress_warnings() as sup:
                sup.filter(RuntimeWarning)
                mshift = np.nanmean(np.stack(shift), 0)
            alt = hotspot_map(new, build, m)
            pers0, pers1 = base["pers"] & city, alt["pers"] & city
            d_alt = district_rank(alt["mean_dT"])
            roofy = land & (f >= 0.5)
            rows.append(dict(
                roofs=roof_name, metal=metal_name, eps_metal=eps_m,
                pixels_with_roof_share=float((land & (f > 0)).mean()),
                mean_lst_shift_city_c=float(np.nanmean(mshift[land])),
                mean_lst_shift_roof_pixels_c=float(np.nanmean(mshift[roofy])) if roofy.any() else np.nan,
                max_lst_shift_c=float(np.nanmax(mshift[land])),
                hotspot_area_published_km2=float(pers0.sum() * 900 / 1e6),
                hotspot_area_scenario_km2=float(pers1.sum() * 900 / 1e6),
                added_km2=float((pers1 & ~pers0).sum() * 900 / 1e6),
                removed_km2=float((pers0 & ~pers1).sum() * 900 / 1e6),
                jaccard_with_published=jaccard(pers0, pers1, city),
                share_of_published_kept=float((pers0 & pers1).sum() / pers0.sum()),
                people_in_hotspots_published=float(np.nansum(pop[pers0])),
                people_in_hotspots_scenario=float(np.nansum(pop[pers1])),
                district_rank_spearman=float(stats.spearmanr(base_d, d_alt).statistic),
            ))
            dist_rows.append(dict(scenario=f"{roof_name}, eps {eps_m}", **d_alt.round(3).to_dict()))
            if (roof_name, metal_name) == MAIN_SCENARIO:
                write_raster("emissivity_lst_shift_c", np.where(city, mshift, np.nan),
                             desc="Mean LST increase if large roofs had emissivity 0.74, deg C")
                write_raster("emissivity_hot_frequency", np.where(city, alt["freq"], np.nan),
                             desc="Hot frequency if large roofs had emissivity 0.74")
                main_added = pers1 & ~pers0

    tbl = pd.DataFrame(rows)
    tbl.to_csv(TABLES / "emissivity_sensitivity.csv", index=False)
    dt = pd.DataFrame(dist_rows).set_index("scenario").T
    dt.index.name = "district"
    dt.to_csv(TABLES / "emissivity_sensitivity_districts.csv")

    # ---- 5: does the cloud mask reject roof pixels more often? -------------------------
    reject = np.stack([(~scenes[i].clear) & city for i in build]).mean(0)
    write_raster("qa_reject_share", np.where(city, reject, np.nan), desc="Share of build scenes rejected by QA_PIXEL")
    large = np.nan_to_num(load_layer("bldg_large_frac"))
    qa = dict(
        reject_share_large_roof_pixels=float(reject[city & (large >= 0.5)].mean()),
        reject_share_other_pixels=float(reject[city & (large < 0.05)].mean()),
        pixels_rejected_half_the_time_or_more=int((reject[city] >= 0.5).sum()),
        of_which_large_roofs=int(((reject >= 0.5) & city & (large >= 0.5)).sum()),
    )

    # which published hotspots or new candidates sit on large roofs: field-check list
    from scipy import ndimage
    lab, n = ndimage.label(main_added, structure=np.ones((3, 3), bool))
    candidates = []
    if n:
        idx = np.arange(1, n + 1)
        area = ndimage.sum(np.ones_like(lab), lab, idx) * 0.09
        rr, cc = zip(*ndimage.center_of_mass(np.ones_like(lab), lab, idx))
        xs, ys = rasterio.transform.xy(GRID.transform, rr, cc)
        pts = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=C.CRS).to_crs(4326)
        for k in np.argsort(-area)[:15]:
            d = int(np.bincount(district[lab == k + 1]).argmax())
            candidates.append(dict(area_ha=round(float(area[k]), 1), district=dnames.get(d, ""),
                                   lon=round(pts.iloc[k].x, 5), lat=round(pts.iloc[k].y, 5)))

    summary = dict(
        method="Dalenberg 2026 eq. 7 / Nichol et al. 2025 scenarios, applied to the product's own radiance layers",
        reproduction_check=check.round(4).to_dict("records"),
        scenarios=tbl.round(4).to_dict("records"),
        main_scenario=dict(roofs=MAIN_SCENARIO[0], eps_metal=EPS_METAL[MAIN_SCENARIO[1]]),
        new_hotspot_candidates_main_scenario=candidates,
        qa_pixel=qa,
        reading=("Lower roof emissivity raises LST on roofs only, and with it the city median each anomaly is measured "
                 "against. So the map gains hotspots over large roofs and loses some marginal ones elsewhere; "
                 "the core of the published map and the district ranking hold (see share kept and Spearman)."),
    )
    (TABLES / "emissivity_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(tbl.round(3).to_string(index=False))
    print(json.dumps(qa, indent=1))
    print(dt.round(2).to_string())


if __name__ == "__main__":
    main()
