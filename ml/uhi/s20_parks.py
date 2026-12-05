"""Step 20 - parks: how much each green space cools, how far, and what makes the difference.

Judges and the greening department ask the same question: which parks actually cool, and how
far does it reach? This step measures it for every park, garden, wood and cemetery in the city
from the same Landsat scenes as the hotspot map, with methods taken from recent park-cooling
studies, and turns the result into a card per park and a Tashkent-specific planning rule.

1. Green-space units
   OSM polygons tagged leisure = park / garden / nature_reserve, landuse = forest /
   recreation_ground / village_green / cemetery, natural = wood. Touching polygons are merged
   into one unit (a park with a wood inside it is one park). Units of >= 0.5 ha (WHO: access to
   >= 0.5 ha of green space within 300 m) inside the 12 districts are kept. Lawns, verges, dry
   grassland, orchards and allotments are not units, but they are kept out of the rings below.

2. Cooling profile (Cai et al. 2023, Zhengzhou; Garcia-Haro et al. 2025, Mexicali)
   Each 30 m pixel outside the units is assigned to its nearest unit and to a 30 m distance
   ring (ring k covers about (k-1)*30 to k*30 m from the park edge). Rings exclude water and
   other green land, as in Zhengzhou ("excluded large areas of green belt and water bodies").
   For each of the 9 build scenes the mean LST anomaly of the park interior and of every ring is
   computed; the profile is their mean over scenes.
       cubic fit over 0-300 m (the interval Zhengzhou found best), first local maximum:
       cooling distance  L = its distance          (LdTmax, m; 300 m = "reaches beyond 300 m")
       cooling intensity dTmax = T_fit(L) - T_park  (deg C)
       gradient          G = dTmax / (L / 100 m)   (deg C per 100 m)
   Robustness (Krakow, Glowienka & Kucza 2025: bootstrap CIs of park minus surroundings):
       contrast_c = mean of rings within 300 m minus park, per scene; 95 % bootstrap CI over
       scenes. A park "cools" when that CI is above zero and the interior is cooler than the
       first 60 m (the Mexicali null rule, adapted to 30 m pixels).

3. What the satellite can resolve (Grace et al. 2025, Perth)
   Landsat measures heat with a 100 m thermal sensor; the 30 m product is resampled. A park
   narrower than 100 m (diameter of the largest circle that fits inside) is "unresolved": its
   cooling cannot be measured and it is never called non-cooling.

4. Park characteristics, from data already in the pipeline
   area, Landscape Shape Index LSI = P / (2 sqrt(pi A)), fractal dimension FD = 2 ln P / ln A
   (Mexicali), tree canopy share and shade at 13:00 and over the day (10 m, step 12), water
   inside, NDVI and its 2013-2026 trend (step 10), residents within 300 m and within the reach.

5. A Tashkent rule
   - size threshold of efficiency TVoE (Yu et al. 2017, used in Zhengzhou: 0.83 ha): fit
     dTmax = a ln(area_ha) + b over parks that cool; the slope a / area equals 1 deg C per ha at
     area = a ha.
   - cooling by size class and by canopy class, to test the local field result of
     Mukhamedjanov et al. 2024 (Tashkent, 30 green spaces: best cooling with > 75 % canopy).
   - access: residents within 300 m of a park that measurably cools, next to the 3-30-300
     figure of step 17 (any green space of >= 1 ha).

6. Cool refuges for heatwave days: shade, not lawn (item 4 of the second literature review)
   Surface temperature is not felt temperature: in Perth parks were 10-15 deg C cooler at the
   surface but no cooler in the air except the largest; in Taipei mean radiant temperature was
   higher inside parks (44.65 deg C) than outside (42.74 deg C) where shade was missing. People
   are cooled by shade. Parks are therefore ranked as refuges by their shaded ground at 13:00,
   and every school, kindergarten, clinic and hospital gets its nearest shaded park.
   web/measure_notes.json gives the wording for every map layer: what it measures, at what
   time, and what it does not show.

Outputs
   vectors/park_cards.geojson, rasters/park_cooling_reach_c.tif,
   tables/park_cards.csv, park_cards_profiles.csv, park_cards_by_size.csv, park_cards_by_canopy.csv,
   park_cards_by_ndvi.csv, park_cards_access_by_district.csv, park_cards_summary.json,
   park_refuges.csv, sensitive_sites_nearest_refuge.csv, web/measure_notes.json
   (step 9 keeps its own tables/park_cooling.csv: the validation check on the largest parks)
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features
from scipy import ndimage, stats
from shapely.geometry import box

from . import config as C
from .fine import SGRID
from .grid import GRID
from .s01_landsat import load_scene_list
from .s02_osm import LAYERS, OSM_DIR, PBF
from .s03_layers import load as load_layer, polys
from .s04_hotspots import RASTERS, TABLES, VECTORS, write_raster
from .s12_streets import structure

UNIT_TAGS = {"leisure": {"park", "garden", "nature_reserve"},
             "landuse": {"forest", "recreation_ground", "village_green", "cemetery"},
             "natural": {"wood"}}
PUBLIC_PARK_TAGS = {"leisure": {"park", "garden", "nature_reserve"},
                    "landuse": {"recreation_ground", "village_green"}}
MIN_UNIT_HA = 0.5
THERMAL_NATIVE_M = 100.0  # Landsat 8/9 TIRS footprint
RING_M = C.PIXEL
N_RINGS = 17  # profile to ~500 m
FIT_RINGS = 10  # cubic fit over 0-300 m
MIN_RING_PX = 3
MIN_INTERIOR_PX = 4
MIN_SCENES = 5
N_BOOT = 2000
SIZE_BINS = [0.5, 1, 2, 5, 10, 50, np.inf]
SIZE_LABELS = ["0.5-1 ha", "1-2 ha", "2-5 ha", "5-10 ha", "10-50 ha", ">= 50 ha"]
CANOPY_BINS = [0, 0.30, 0.50, 0.75, 1.01]
CANOPY_LABELS = ["< 30 %", "30-50 %", "50-75 %", ">= 75 %"]
CANOPY_TARGET = 0.75  # Mukhamedjanov et al. 2024 (Tashkent)
REFUGE_SHADE, PART_SHADE = 0.50, 0.25
NDVI_FALLING = -0.10  # NDVI per decade, mean over the park (city median about -0.03)
NDVI_BINS = [-1, 0.30, 0.40, 0.50, 1.01]
NDVI_LABELS = ["NDVI < 0.30", "0.30-0.40", "0.40-0.50", ">= 0.50"]
RNG = np.random.default_rng(42)


# ----------------------------------------------------------------------------- 1. units
def green_named() -> gpd.GeoDataFrame:
    """OSM green polygons with their names (step 2 keeps only the tags)."""
    cache = OSM_DIR / "green_named.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    import quackosm as qosm
    gdf = qosm.convert_pbf_to_geodataframe(
        PBF, tags_filter=LAYERS["green"], geometry_filter=box(*C.BBOX_LONLAT),
        keep_all_tags=True, explode_tags=False, verbosity_mode="silent").reset_index()
    t = gdf["tags"].map(dict)
    for tag in ("leisure", "landuse", "natural", "name", "name:en", "name:ru", "name:uz", "access"):
        gdf[tag.replace(":", "_")] = t.map(lambda d, k=tag: d.get(k))
    gdf = gdf.drop(columns="tags")
    gdf.to_parquet(cache)
    return gdf


def has_tag(df: pd.DataFrame, tags: dict) -> pd.Series:
    out = pd.Series(False, index=df.index)
    for k, v in tags.items():
        out |= df[k].isin(v)
    return out


def best_name(row: pd.Series) -> str | None:
    for k in ("name_en", "name", "name_uz", "name_ru"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def build_units(city_geom) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    g = polys(green_named()).to_crs(C.CRS)
    g = g[g.intersects(city_geom)].copy()
    g["geometry"] = g.geometry.make_valid()
    sel = g[has_tag(g, UNIT_TAGS) & (g["access"] != "private")].copy()
    sel["is_park"] = has_tag(sel, PUBLIC_PARK_TAGS)
    sel["is_cemetery"] = sel["landuse"] == "cemetery"
    merged = gpd.GeoDataFrame(geometry=list(shapely.get_parts(sel.geometry.union_all())), crs=C.CRS)
    merged = merged[merged.area >= MIN_UNIT_HA * 1e4].copy()
    merged = merged[merged.representative_point().within(city_geom)].reset_index(drop=True)
    # attributes from the member polygons
    j = gpd.sjoin(sel.assign(member_area=sel.area, geometry=sel.representative_point()), merged,
                  predicate="within", how="inner")
    rows = []
    for u, grp in j.groupby("index_right"):
        grp = grp.sort_values("member_area", ascending=False)
        named = grp[grp.apply(best_name, axis=1).notna()]
        park_a, cem_a = grp.loc[grp.is_park, "member_area"].sum(), grp.loc[grp.is_cemetery, "member_area"].sum()
        kind = "park" if park_a > 0 else ("cemetery" if cem_a >= 0.5 * grp.member_area.sum() else "woodland")
        rows.append(dict(index=u, name=best_name(named.iloc[0]) if len(named) else None, kind=kind,
                         osm_ids=",".join(grp["feature_id"].head(5))))
    attr = pd.DataFrame(rows).set_index("index")
    merged = merged.join(attr)
    merged["kind"] = merged["kind"].fillna("woodland")
    merged = merged.assign(_a=merged.area).sort_values("_a", ascending=False).drop(columns="_a").reset_index(drop=True)
    merged.insert(0, "park_id", np.arange(1, len(merged) + 1))
    other_green = g[~g.index.isin(sel.index)]
    return merged, other_green


def shape_metrics(units: gpd.GeoDataFrame) -> pd.DataFrame:
    a, p = units.area.to_numpy(), units.length.to_numpy()
    radius = np.array([shapely.maximum_inscribed_circle(geom, tolerance=1.0).length for geom in units.geometry])
    return pd.DataFrame(dict(area_ha=a / 1e4, perimeter_m=p, lsi=p / (2 * np.sqrt(np.pi * a)),
                             fd=2 * np.log(p) / np.log(a), width_m=2 * radius), index=units.index)


# ----------------------------------------------------------------------------- 2. profiles
def first_peak(x: np.ndarray, y: np.ndarray, w: np.ndarray, xmax: float) -> tuple[float, float, str]:
    """Cubic fit; distance of the first local maximum and the fitted value there."""
    c = np.polyfit(x, y, 3, w=w)
    d1, d2 = np.polyder(c), np.polyder(c, 2)
    roots = np.roots(d1)
    roots = np.sort(roots[np.isreal(roots)].real)
    peaks = [r for r in roots if x[0] <= r <= xmax and np.polyval(d2, r) < 0]
    if peaks:
        return float(peaks[0]), float(np.polyval(c, peaks[0])), "turning point"
    grid = np.linspace(x[0], xmax, 200)
    yy = np.polyval(c, grid)
    i = int(np.argmax(yy))
    return float(grid[i]), float(yy[i]), ("still rising at 300 m" if i == len(grid) - 1 else "maximum of the fit")


def profiles(units: gpd.GeoDataFrame, other_green: gpd.GeoDataFrame, masks: dict) -> dict:
    n = len(units)
    lab = features.rasterize(zip(units.geometry, units.park_id), out_shape=GRID.shape, transform=GRID.transform,
                             fill=0, dtype="int32")
    other = features.rasterize(((g, 1) for g in other_green.geometry), out_shape=GRID.shape,
                               transform=GRID.transform, fill=0, dtype="uint8").astype(bool)
    dist, (ri, ci) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    nearest = lab[ri, ci]
    ring = np.where(lab > 0, 0, np.ceil(dist - 1e-9)).astype(int)
    ok_ring = (lab > 0) | ((ring <= N_RINGS) & masks["city"] & ~masks["water"] & ~other)
    idx = np.where(ok_ring, nearest * (N_RINGS + 1) + np.minimum(ring, N_RINGS), -1)

    roles = load_scene_list()
    dates = [s["id"].split("_")[3] for s in roles if s["role"] != "holdout"]
    S = len(dates)
    mean = np.full((S, n + 1, N_RINGS + 1), np.nan)
    cnt = np.zeros((S, n + 1, N_RINGS + 1))
    for s, d in enumerate(dates):
        with rasterio.open(RASTERS / f"anomaly_c_{d}.tif") as src:
            a = src.read(1)
        v = (idx >= 0) & np.isfinite(a)
        size = (n + 1) * (N_RINGS + 1)
        sm = np.bincount(idx[v], weights=a[v], minlength=size).reshape(n + 1, N_RINGS + 1)
        ct = np.bincount(idx[v], minlength=size).reshape(n + 1, N_RINGS + 1).astype(float)
        cnt[s] = ct
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[s] = np.where(ct >= MIN_RING_PX, sm / ct, np.nan)
    n_px = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
    # the park interior needs at least half of its pixels clear on a date
    interior_ok = cnt[:, :, 0] >= np.maximum(0.5 * n_px[None, :], 1)
    mean[:, :, 0] = np.where(interior_ok, mean[:, :, 0], np.nan)
    return dict(mean=mean, cnt=cnt, n_px=n_px, lab=lab, dist_m=dist * GRID.res, nearest=nearest, ok_ring=ok_ring,
                dates=dates)


def cooling_metrics(P: dict, n: int) -> pd.DataFrame:
    mean, cnt = P["mean"], P["cnt"]
    centers = (np.arange(1, N_RINGS + 1) - 0.5) * RING_M
    rows = []
    for u in range(1, n + 1):
        m = mean[:, u, :]
        ok_scene = np.isfinite(m[:, 0]) & (np.isfinite(m[:, 1:FIT_RINGS + 1]).sum(1) >= 6)
        r = dict(park_id=u, n_scenes=int(ok_scene.sum()), interior_px=int(P["n_px"][u]))
        if ok_scene.sum() < MIN_SCENES or P["n_px"][u] < 1:
            rows.append(r)
            continue
        mm = m[ok_scene]
        prof = np.nanmean(mm, axis=0)
        w = np.nanmean(cnt[ok_scene, u, :], axis=0)
        t_park = prof[0]
        fit_sel = np.isfinite(prof[1:FIT_RINGS + 1])
        x, y, ww = centers[:FIT_RINGS][fit_sel], prof[1:FIT_RINGS + 1][fit_sel], np.sqrt(w[1:FIT_RINGS + 1][fit_sel])
        L, t_peak, how = first_peak(x, y, ww, FIT_RINGS * RING_M)
        # per-scene contrast: pixel-weighted mean of rings within 300 m minus the park
        rings = mm[:, 1:FIT_RINGS + 1]
        wr = cnt[ok_scene, u, 1:FIT_RINGS + 1]
        with np.errstate(invalid="ignore"):
            ring_mean = np.nansum(np.nan_to_num(rings) * wr, 1) / np.where(np.isfinite(rings), wr, 0).sum(1)
        contrast = ring_mean - mm[:, 0]
        boot = RNG.choice(contrast, size=(N_BOOT, len(contrast)), replace=True).mean(1)
        near60 = np.nanmean(prof[1:3])
        r.update(park_anomaly_c=t_park, ring_0_300_anomaly_c=float(np.nanmean(ring_mean)),
                 contrast_c=float(contrast.mean()), contrast_ci_low=float(np.percentile(boot, 2.5)),
                 contrast_ci_high=float(np.percentile(boot, 97.5)), scenes_park_cooler=float((contrast > 0).mean()),
                 cooler_than_first_60m=bool(t_park < near60),
                 cooling_distance_m=L, cooling_intensity_c=t_peak - t_park, profile_shape=how,
                 profile=prof)
        r["gradient_c_per_100m"] = r["cooling_intensity_c"] / (L / 100) if L > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("park_id")


# ----------------------------------------------------------------------------- 3-4. characteristics
def fine_zonal(units: gpd.GeoDataFrame, struct: dict) -> pd.DataFrame:
    lab10 = features.rasterize(zip(units.geometry, units.park_id), out_shape=SGRID.shape,
                               transform=SGRID.transform, fill=0, dtype="int32")
    n = len(units) + 1
    out = {}
    k = lab10.ravel()
    cnt = np.bincount(k, minlength=n).astype(float)
    for name in ("canopy", "water", "bldg"):
        out[f"{name}_share"] = np.bincount(k, weights=np.nan_to_num(struct[name]).ravel(), minlength=n) / np.maximum(cnt, 1)
    for name in ("shade_13", "shade_day"):
        a = struct[name].ravel()
        v = np.isfinite(a)
        out[f"{name}_share"] = (np.bincount(k[v], weights=a[v], minlength=n)
                                / np.maximum(np.bincount(k[v], minlength=n), 1))
    df = pd.DataFrame(out).iloc[1:]
    df.index = units.park_id.to_numpy()
    return df


def zonal30(lab: np.ndarray, arr: np.ndarray, n: int, func=np.nanmean) -> np.ndarray:
    v = (lab > 0) & np.isfinite(arr)
    s = np.bincount(lab[v], weights=arr[v], minlength=n + 1)
    c = np.bincount(lab[v], minlength=n + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s / c)[1:]


def label(row: pd.Series) -> tuple[str, str]:
    """Card class and the suggested action."""
    if not row["resolved"]:
        return ("unresolved: narrower than the 100 m thermal pixel",
                "the satellite cannot measure it; judge by tree canopy on site")
    if not row["cools"]:
        if row["canopy_share"] < 0.30:
            what = "decorative" if row.get("kind") == "park" else "little shade"
            return ("no measurable cooling", f"{what}: plant shade trees (Tashkent target: > 75 % canopy)")
        return ("no measurable cooling", "trees present but no cooling: check watering, paving and what surrounds it")
    if row["canopy_share"] < CANOPY_TARGET:
        young = (" - the canopy map predates recent planting, check on site"
                 if row["canopy_share"] < 0.30 and row["ndvi_mean"] >= 0.40 else "")
        return ("cools", f"cools; more canopy would cool more (mapped {row['canopy_share']:.0%}, target > 75 %){young}")
    return ("cools", "cools well: protect the trees and the watering")


# ----------------------------------------------------------------------------- main
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    districts = gpd.read_file(VECTORS / "districts.geojson").to_crs(C.CRS)
    city_geom = districts.union_all()
    district = load_layer("district_id").astype(int)
    city = district > 0
    masks = dict(city=city, water=np.nan_to_num(load_layer("water_frac")) >= 0.3)
    pop = np.where(city, np.nan_to_num(load_layer("pop_per_cell")), 0.0)
    dnames = districts.set_index("district_id")["name"].to_dict()

    units, other_green = build_units(city_geom)
    n = len(units)
    print(f"green-space units >= {MIN_UNIT_HA} ha: {n} ({units.area.sum() / 1e4:.0f} ha); kinds "
          f"{units.kind.value_counts().to_dict()}", flush=True)
    shp = shape_metrics(units)
    shp.index = units.park_id.to_numpy()

    P = profiles(units, other_green, masks)
    cm = cooling_metrics(P, n)
    struct, _, _ = structure()
    fz = fine_zonal(units, struct)

    lab = P["lab"]
    ndvi = zonal30(lab, load_layer_raster("ndvi_mean"), n)
    ndvi_tr = zonal30(lab, load_layer_raster("ndvi_trend_per_decade"), n)
    dmaj = np.array([np.bincount(district[lab == u]).argmax() if (lab == u).any() else 0 for u in range(1, n + 1)])
    rp = units.representative_point()
    pt_r = ((GRID.top - rp.y) // GRID.res).astype(int).clip(0, GRID.height - 1).to_numpy()
    pt_c = ((rp.x - GRID.left) // GRID.res).astype(int).clip(0, GRID.width - 1).to_numpy()
    dmaj = np.where(dmaj > 0, dmaj, district[pt_r, pt_c])

    df = units.drop(columns="geometry").set_index("park_id").join(shp).join(fz)
    df = df.join(cm.drop(columns=["profile"], errors="ignore"))
    df["ndvi_mean"], df["ndvi_trend_per_decade"] = ndvi, ndvi_tr
    df["district"] = [dnames.get(int(d), None) for d in dmaj]
    df["resolved"] = (df["width_m"] >= THERMAL_NATIVE_M) & (df["interior_px"] >= MIN_INTERIOR_PX) & (df["n_scenes"] >= MIN_SCENES)
    df["cools"] = df["resolved"] & (df["contrast_ci_low"] > 0) & df["cooler_than_first_60m"].fillna(False).astype(bool) \
        & (df["cooling_intensity_c"] > 0)
    df["greenness_falling"] = df["ndvi_trend_per_decade"] <= NDVI_FALLING
    lab_act = df.apply(label, axis=1, result_type="expand")
    df["card"], df["action"] = lab_act[0], lab_act[1]
    df.loc[df["greenness_falling"], "action"] += "; greenness falling since 2013: check irrigation"
    for k in ("cooling_intensity_c", "cooling_distance_m", "gradient_c_per_100m"):
        df.loc[~df["cools"], k] = np.nan

    # residents near each park and within its measured reach
    near = P["nearest"]
    dist_m = np.where(lab > 0, 0.0, P["dist_m"] - GRID.res / 2)
    reach_m = df["cooling_distance_m"].reindex(range(n + 1)).to_numpy()
    in_reach = (near > 0) & (dist_m <= np.nan_to_num(reach_m[near], nan=-1)) & city & (lab == 0)
    df["residents_300m"] = np.bincount(near[(dist_m <= 300) & city].ravel(), weights=pop[(dist_m <= 300) & city].ravel(),
                                       minlength=n + 1)[1:]
    df["residents_in_reach"] = np.bincount(near[in_reach], weights=pop[in_reach], minlength=n + 1)[1:]
    inten = df["cooling_intensity_c"].reindex(range(n + 1)).to_numpy()
    reach_r = np.where(in_reach | ((lab > 0) & np.isfinite(inten[lab])), inten[near], np.nan)
    write_raster("park_cooling_reach_c", reach_r.astype("float32"),
                 desc="cooling intensity (deg C) of the park whose measured cooling reaches this pixel")

    # ---- refuges by shade ----------------------------------------------------------------------
    df["shaded_ha_13"] = df["area_ha"] * (1 - df["bldg_share"]) * df["shade_13_share"]
    df["refuge_class"] = np.select([df["kind"] == "cemetery", df["shade_13_share"] >= REFUGE_SHADE,
                                    df["shade_13_share"] >= PART_SHADE],
                                   ["not a public refuge (cemetery)", "shaded refuge", "part shade"],
                                   "open: hot for people at midday")
    ref = df[df["kind"] != "cemetery"].sort_values(["refuge_class", "shaded_ha_13"], ascending=[False, False])
    order = {"shaded refuge": 0, "part shade": 1, "open: hot for people at midday": 2}
    ref = ref.assign(o=ref["refuge_class"].map(order)).sort_values(["o", "shaded_ha_13"], ascending=[True, False])
    ref = ref.drop(columns="o")
    ref.insert(0, "refuge_rank", np.arange(1, len(ref) + 1))
    ref_cols = ["refuge_rank", "name", "district", "kind", "area_ha", "refuge_class", "shade_13_share", "shade_day_share",
                "shaded_ha_13", "canopy_share", "card", "cooling_intensity_c", "residents_300m"]
    ref[ref_cols].round(3).to_csv(TABLES / "park_refuges.csv")

    good = df.index[(df["refuge_class"] == "shaded refuge")].to_numpy()
    lab_good = np.where(np.isin(lab, good), lab, 0)
    dg, (gr, gc) = ndimage.distance_transform_edt(lab_good == 0, return_indices=True)
    sites = gpd.read_file(VECTORS / "sensitive_sites.geojson")
    sx = sites.to_crs(C.CRS)
    r_ = ((GRID.top - sx.geometry.y) // GRID.res).astype(int).clip(0, GRID.height - 1).to_numpy()
    c_ = ((sx.geometry.x - GRID.left) // GRID.res).astype(int).clip(0, GRID.width - 1).to_numpy()
    pid = lab_good[gr[r_, c_], gc[r_, c_]]
    keep_cols = ["feature_id", "name", "kind", "district", "anomaly_100m_c", "canopy_share_100m"]
    ns = sites[keep_cols].copy()
    ns["nearest_shaded_park"] = df["name"].reindex(pid).fillna("(unnamed)").to_numpy()
    ns["nearest_shaded_park_id"] = pid
    ns["distance_m"] = np.maximum(dg[r_, c_] * GRID.res - GRID.res / 2, 0).round(0)
    ns["within_10_min_walk"] = ns["distance_m"] <= 800
    ns["lon"], ns["lat"] = sites.geometry.x.round(6), sites.geometry.y.round(6)
    ns.to_csv(TABLES / "sensitive_sites_nearest_refuge.csv", index=False)

    # ---- the Tashkent rule ------------------------------------------------------------------------
    res = df[df["resolved"]].copy()
    res["size_class"] = pd.cut(res["area_ha"], SIZE_BINS, labels=SIZE_LABELS, right=False)
    res["canopy_class"] = pd.cut(res["canopy_share"], CANOPY_BINS, labels=CANOPY_LABELS, right=False)
    res["ndvi_class"] = pd.cut(res["ndvi_mean"], NDVI_BINS, labels=NDVI_LABELS, right=False)

    def tab(by: str) -> pd.DataFrame:
        g = res.groupby(by, observed=False)
        return pd.DataFrame(dict(
            parks=g.size(), share_that_cool=g["cools"].mean(),
            median_contrast_c=g["contrast_c"].median(),
            median_cooling_intensity_c=g["cooling_intensity_c"].median(),
            median_cooling_distance_m=g["cooling_distance_m"].median(),
            median_canopy_share=g["canopy_share"].median(), median_area_ha=g["area_ha"].median()))
    by_size, by_canopy, by_ndvi = tab("size_class"), tab("canopy_class"), tab("ndvi_class")
    by_ndvi.to_csv(TABLES / "park_cards_by_ndvi.csv")
    by_size.to_csv(TABLES / "park_cards_by_size.csv")
    by_canopy.to_csv(TABLES / "park_cards_by_canopy.csv")

    cool = res[res["cools"]]
    a, b, r, p, _ = stats.linregress(np.log(cool["area_ha"]), cool["cooling_intensity_c"])
    tvoe = dict(fit=f"dTmax = {a:.4f} ln(area_ha) + {b:.4f}", a=a, b=b, r2=r ** 2, p=p, n=len(cool),
                tvoe_ha=a if (a > 0 and p < 0.05) else None,
                note="TVoE = a: where the slope a / area falls to 1 deg C per ha (Yu et al. 2017; Zhengzhou 0.83 ha). "
                     "It depends on the units chosen, so it is reported next to the size-class table, not instead of it. "
                     "No threshold is given when the fit is not significant (p >= 0.05).")
    corr = {}
    for v in ("area_ha", "canopy_share", "shade_day_share", "ndvi_mean", "lsi", "fd", "water_share", "width_m"):
        corr[v] = {}
        for t in ("contrast_c", "cooling_intensity_c", "cooling_distance_m"):
            d = res[[v, t]].dropna() if t == "contrast_c" else cool[[v, t]].dropna()
            rho, pv = stats.spearmanr(d[v], d[t])
            corr[v][t] = dict(rho=float(rho), p=float(pv), n=int(len(d)))
    # standardised multiple regressions of the contrast (resolved parks): what the park is made of vs its size and shape
    def std_ols(cols: list[str]) -> dict:
        X = res[cols].assign(**({"area_ha": np.log(res["area_ha"])} if "area_ha" in cols else {})).dropna()
        yv = res.loc[X.index, "contrast_c"]
        Z = np.c_[np.ones(len(X)), ((X - X.mean()) / X.std()).to_numpy()]
        yz = ((yv - yv.mean()) / yv.std()).to_numpy()
        beta, *_ = np.linalg.lstsq(Z, yz, rcond=None)
        r2 = 1 - np.sum((yz - Z @ beta) ** 2) / np.sum(yz ** 2)
        names = ["ln_area_ha" if c == "area_ha" else c for c in cols]
        return dict(n=int(len(X)), r2=float(r2), standardised_beta=dict(zip(names, map(float, beta[1:]))))
    reg = dict(target="contrast_c (rings within 300 m minus park), resolved parks",
               structure=std_ols(["canopy_share", "water_share", "area_ha", "lsi"]),
               with_current_greenness=std_ols(["canopy_share", "water_share", "ndvi_mean", "area_ha", "lsi"]),
               note="canopy share comes from a canopy-height map that predates parks planted after about 2020; "
                    "NDVI is the mean of the 2021-2026 build scenes")

    # ---- access: 300 m to a park that measurably cools ---------------------------------------------------
    cool_ids = df.index[df["cools"]].to_numpy()
    d_cool = ndimage.distance_transform_edt(~np.isin(lab, cool_ids)) * GRID.res - GRID.res / 2
    d_ref = ndimage.distance_transform_edt(~np.isin(lab, good)) * GRID.res - GRID.res / 2
    d_any = np.nan_to_num(load_layer("dist_park_m"), nan=1e9)
    acc = []
    for name, sel in [("city", city)] + [(dnames[d], district == d) for d in sorted(dnames)]:
        p_ = pop[sel]
        acc.append(dict(district=name, population=float(p_.sum()),
                        share_300m_any_green_1ha=float(p_[d_any[sel] <= 300].sum() / p_.sum()),
                        share_300m_cooling_park=float(p_[d_cool[sel] <= 300].sum() / p_.sum()),
                        share_300m_shaded_refuge=float(p_[d_ref[sel] <= 300].sum() / p_.sum()),
                        share_800m_shaded_refuge=float(p_[d_ref[sel] <= 800].sum() / p_.sum()),
                        share_in_measured_reach=float(p_[(in_reach | (lab > 0))[sel]].sum() / p_.sum())))
    acc = pd.DataFrame(acc)
    acc.to_csv(TABLES / "park_cards_access_by_district.csv", index=False)

    # ---- profiles table ----------------------------------------------------------------------------------
    prof_rows = []
    for u in df.index[df["n_scenes"] >= MIN_SCENES]:
        prof = np.nanmean(P["mean"][:, u, :], axis=0)
        for k in range(N_RINGS + 1):
            prof_rows.append(dict(park_id=u, ring=k, distance_m=0.0 if k == 0 else (k - 0.5) * RING_M,
                                  anomaly_mean_c=prof[k]))
    pd.DataFrame(prof_rows).round(3).to_csv(TABLES / "park_cards_profiles.csv", index=False)

    # ---- write ----------------------------------------------------------------------------------------
    cols = ["name", "kind", "district", "card", "action", "area_ha", "width_m", "lsi", "fd", "canopy_share",
            "shade_13_share", "shade_day_share", "shaded_ha_13", "refuge_class", "water_share", "ndvi_mean",
            "ndvi_trend_per_decade", "greenness_falling", "resolved", "cools", "n_scenes", "park_anomaly_c",
            "contrast_c", "contrast_ci_low", "contrast_ci_high", "scenes_park_cooler", "cooling_intensity_c",
            "cooling_distance_m", "gradient_c_per_100m", "profile_shape", "residents_300m", "residents_in_reach",
            "osm_ids"]
    out = df[cols].copy()
    for k in out.columns:
        if out[k].dtype.kind == "f":
            out[k] = out[k].round(3)
    out.to_csv(TABLES / "park_cards.csv")
    gj = gpd.GeoDataFrame(out.reset_index(), geometry=units.set_index("park_id").loc[out.index].geometry.simplify(3).values,
                          crs=C.CRS).to_crs(4326)
    gj.to_file(VECTORS / "park_cards.geojson", driver="GeoJSON")

    city_row = acc[acc.district == "city"].iloc[0]
    summary = dict(
        units=dict(n=n, area_ha=float(df["area_ha"].sum()), kinds=df["kind"].value_counts().to_dict(),
                   definition="OSM park/garden/nature_reserve/forest/recreation_ground/village_green/cemetery/wood, "
                              f"touching polygons merged, >= {MIN_UNIT_HA} ha, inside the 12 districts"),
        scenes=P["dates"],
        resolved=dict(n=int(df["resolved"].sum()), area_ha=float(df.loc[df["resolved"], "area_ha"].sum()),
                      unresolved_n=int((~df["resolved"]).sum()),
                      rule=f"largest inscribed circle >= {THERMAL_NATIVE_M:.0f} m (Landsat thermal footprint), "
                           f">= {MIN_INTERIOR_PX} interior pixels, >= {MIN_SCENES} clear scenes"),
        cooling=dict(n_cool=int(df["cools"].sum()), share_of_resolved=float(df.loc[df["resolved"], "cools"].mean()),
                     median_intensity_c=float(cool["cooling_intensity_c"].median()),
                     iqr_intensity_c=[float(cool["cooling_intensity_c"].quantile(q)) for q in (0.25, 0.75)],
                     median_distance_m=float(cool["cooling_distance_m"].median()),
                     iqr_distance_m=[float(cool["cooling_distance_m"].quantile(q)) for q in (0.25, 0.75)],
                     reach_beyond_300m=int((cool["profile_shape"] == "still rising at 300 m").sum()),
                     median_contrast_resolved_c=float(res["contrast_c"].median())),
        tvoe=tvoe, spearman=corr, regression=reg,
        by_size=by_size.reset_index().round(3).to_dict("records"),
        by_canopy=by_canopy.reset_index().round(3).to_dict("records"),
        by_ndvi=by_ndvi.reset_index().round(3).to_dict("records"),
        access_city=city_row.drop("district").round(4).to_dict(),
        refuges=dict(classes=df.loc[df["kind"] != "cemetery", "refuge_class"].value_counts().to_dict(),
                     sensitive_sites=int(len(ns)), sites_within_800m_of_shaded_park=float(ns["within_10_min_walk"].mean()),
                     median_site_distance_m=float(ns["distance_m"].median())),
        greenness_falling=int(df["greenness_falling"].sum()),
        literature=dict(
            zhengzhou="Cai et al. 2023 (HSSC 10:420): 28 parks, mean dTmax 3.22 deg C, mean LdTmax 194.02 m, TVoE 0.83 ha",
            mexicali="Garcia-Haro et al. 2025 (Remote Sens. 17:3296): 435 parks, mean daytime dTmax 0.81 deg C, mean Lmax 120.15 m, up to 35 % of parks without cooling",
            krakow="Glowienka & Kucza 2025 (Remote Sens. 17:3608): park interiors ~2-3 deg C cooler than adjacent areas, bootstrap CIs",
            tashkent="Mukhamedjanov et al. 2024 (IRSPSD 12:9): best cooling when tree canopy shades > 75 % of the area",
            perth="Grace et al. 2025 (Land 14:1686): surface 10-15 deg C cooler, air no different except the largest park",
            taipei="Hung et al. 2026 (Urban Sci. 10:504): MRT 44.65 deg C inside 12 parks vs 42.74 deg C outside"),
    )
    (TABLES / "park_cards_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_measure_notes()

    print(df["card"].value_counts().to_string())
    print(by_size.round(3).to_string())
    print(by_canopy.round(3).to_string())
    print(by_ndvi.round(3).to_string())
    print(json.dumps(dict(tvoe=tvoe, regression=reg, cooling=summary["cooling"], access=summary["access_city"],
                          refuges=summary["refuges"]), indent=1, default=float))


def load_layer_raster(name: str) -> np.ndarray:
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        return src.read(1).astype("float32")


# ----------------------------------------------------------------------------- 6. wording for the map
SURFACE = ("Land surface temperature: how hot the ground, roofs and tree crowns are, seen from space by Landsat "
           "at about 11:04 local time on clear summer days. It is not the air temperature people feel.")
MEASURE_NOTES = {
    "groups": {
        "LST by date": dict(measures=SURFACE, time="about 11:04 local (Landsat 8/9 overpass)", kind="measured",
                            not_shown="air temperature, afternoon peak, night"),
        "Anomaly by date": dict(measures=SURFACE + " Shown as the difference from the city median of the same date.",
                                time="about 11:04 local", kind="measured"),
        "Composite": dict(measures=SURFACE, time="about 11:04 local, mean of several dates", kind="measured"),
        "Hotspots": dict(measures="Places whose surface is hot on most clear summer mornings (11:04).",
                         time="about 11:04 local", kind="measured"),
        "Quality": dict(measures="How reliable the surface temperature is at each place.", kind="measured"),
        "Priority": dict(measures="Where surface heat, residents and missing green coincide.", kind="index"),
        "Drivers": dict(measures="What explains the surface temperature (statistical model).", kind="modelled"),
        "Scenario": dict(measures="Model-implied change of the surface temperature at 11:04.", kind="modelled",
                         not_shown="change of air temperature or of felt heat"),
        "Change": dict(measures="Change of the surface temperature anomaly at about 11:00, 2013-2026.", kind="measured"),
        "Day and night": dict(measures="Surface temperature from MODIS (1 km) in the afternoon, evening and night.",
                              kind="measured", not_shown="air temperature"),
        "Street level": dict(measures="Modelled 10 m surface temperature between buildings at 11:04, and shade from "
                                      "trees and buildings at 10:00, 13:00 and 16:00. Shade is what people feel.",
                             kind="modelled"),
        "Factors": dict(measures="Inputs of the model.", kind="measured"),
    },
    "parks": dict(
        measures="Park cooling is measured on the surface at 11:04: how much cooler the park is than the streets "
                 "around it and how far that reaches.",
        felt_heat="A cooler surface is not the same as cooler air. Studies that measured both found parks "
                  "10-15 deg C cooler at the surface but barely cooler in the air except the largest (Perth), and "
                  "radiant heat higher inside parks without shade (Taipei). For people on hot days, shade counts: "
                  "refuges are ranked by shaded ground at 13:00.",
        unresolved="Parks narrower than 100 m are smaller than Landsat's thermal pixel; their cooling cannot be "
                   "measured from space and they are never shown as non-cooling."),
    "label_rule": "Every temperature on the map says 'surface' and the time of day; anything at 10 m says 'modelled'.",
}


def write_measure_notes() -> None:
    web = C.OUT / "web"
    web.mkdir(parents=True, exist_ok=True)
    notes = dict(MEASURE_NOTES)
    man = web / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        notes["layers"] = {l["id"]: MEASURE_NOTES["groups"].get(l["group"], {}) | dict(title=l["title"])
                           for l in m["layers"]}
    (web / "measure_notes.json").write_text(json.dumps(notes, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
