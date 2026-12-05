"""Step 12 - street level: a 10 m heat map of the space between buildings, shade, streets, 3-D buildings.

Landsat measures surface temperature with 100 m detectors: a street, a courtyard or a row of trees
is blurred into its surroundings. This step adds a street-level layer on top of the measurement:

  1. predictors at 10 m      Sentinel-2 summer composite (NDVI, NDMI, NDBI, BSI, MNDWI, albedo), tree canopy from
                             the 1 m canopy-height model, building footprints and heights, roads, water, building
                             shadow at the Landsat overpass, each also as 50-500 m neighbourhood means
  2. thermal sharpening      10 m map = Landsat interpolated from 90 m + modelled detail. The detail is linear in
                             the detail of eight predictors (a cell warmer than its surroundings has less
                             vegetation, less canopy, less shadow ... than its surroundings): linear mixing of
                             surface types. The slopes are fitted where Landsat can still check them, on 90 m
                             cells against the 270 m map, and the result is forced to reproduce the measurement
                             when averaged back to 90 m
  3. is that allowed?        leave-one-district-out test at 270 m -> 90 m and 810 m -> 270 m against bilinear
                             interpolation, NDVI-only sharpening (TsHARP), a non-linear model on the same
                             deviations and the usual global machine-learning downscaling, which fails the test
  4. shade                   shadows of buildings and trees on a 2.5 m surface model for 15 July at 10:00, 13:00
                             and 16:00 local time; share of open ground in shade
  5. streets                 OpenStreetMap streets cut into pieces of <= 100 m with heat, tree canopy, shade,
                             residents within 150 m and a shade-first priority; named streets and districts ranked
  6. 3-D                     buildings with heights and streets as vector tiles for the web map

The 10 m values are modelled, not measured: there is no thermal sensor finer than Landsat to check them
against. What is checked is the method (point 3) and the agreement with the measurement at 90 m.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from lightgbm import LGBMRegressor
from scipy import ndimage, stats
from shapely.ops import substring
from sklearn.linear_model import LinearRegression

from . import config as C
from . import fine as F
from .grid import GRID, block_reduce
from .s01_landsat import load_scene_list
from .s03_layers import CANOPY_MIN_HEIGHT_M, OSM, ROAD_HALF_WIDTH, WATERWAY_HALF_WIDTH, polys
from .s03_layers import load as load_layer
from .s04_hotspots import RASTERS, TABLES, VECTORS
from .s05_features import focal_mean, read_out
from .s06_model import LGB_PARAMS
from .scene import robust_center_scale
from .tiles import LINE, POLYGON, write_tiles

REPORTS = C.OUT / "reports"
TILES = C.OUT / "web" / "tiles"
SHADE_DAY = (7, 15)
SHADE_HOURS = (10, 13, 16)  # local clock time
# neighbourhood means: predictor -> half-widths of the square window in 10 m cells
CONTEXT = {"ndvi": (5, 15, 50), "canopy": (5, 15, 50), "bldg": (5, 15, 50), "albedo": (5, 15, 50),
           "road": (15,), "water": (15,), "bsi": (15,)}  # used only by the rejected global model
PARAMS = {**LGB_PARAMS, "n_estimators": 400}
# predictors of the detail model: two spectral indices and albedo, four area shares, shadow at the overpass
LOCAL = ("ndvi", "albedo", "bsi", "canopy", "bldg", "road", "water", "shadow_overpass")
DEV_PARAMS = {**LGB_PARAMS, "n_estimators": 300, "num_leaves": 15, "min_child_samples": 100}  # non-linear comparison
USED = "linear unmixing, 8 predictors (used)"
SEG_LEN = 100.0  # m
NO_PEDESTRIANS = {"motorway", "trunk", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
MAJOR = {"motorway", "trunk", "primary", "secondary", "tertiary"}
HEAT_CLASSES = ["cool", "mild", "warm", "hot", "very hot"]  # z < -1, < 0, < 1, < 2, >= 2
# scaled integer GeoTIFFs on the 10 m grid: name -> (scale, dtype, nodata, description)
FINE_RASTERS = {
    "street_heat_c": (0.01, "int16", -32768, "Downscaled LST anomaly vs city median, 10 m (modelled), deg C"),
    "street_shade": (0.01, "uint8", 255, "Share of open ground in shade, mean of 10:00, 13:00, 16:00 on 15 July"),
    "street_canopy": (0.01, "uint8", 255, "Tree canopy share of the 10 m cell (canopy height >= 3 m)"),
    "street_open": (0.01, "uint8", 255, "Share of the 10 m cell that is not a building"),
}


def log(msg: str) -> None:
    print(msg, flush=True)


def block(a: np.ndarray, f: int, func=np.nanmean) -> np.ndarray:
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        return block_reduce(np.asarray(a, dtype="float32"), f, func)


def block_target(y: np.ndarray, f: int, min_share: float = 0.6) -> np.ndarray:
    share = block(np.isfinite(y).astype("float32"), f, np.mean)
    return np.where(share >= min_share, block(y, f), np.nan).astype("float32")


def upsample(a: np.ndarray, f: int) -> np.ndarray:
    """Bilinear interpolation of block values to an f times finer grid, ignoring NaN."""
    ok = np.isfinite(a)
    num = ndimage.zoom(np.where(ok, a, 0).astype("float32"), f, order=1, mode="nearest", grid_mode=True)
    den = ndimage.zoom(ok.astype("float32"), f, order=1, mode="nearest", grid_mode=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.5, num / den, np.nan).astype("float32")


def write_fine(name: str, arr: np.ndarray) -> None:
    scale, dtype, nodata, desc = FINE_RASTERS[name]
    data = np.where(np.isfinite(arr), np.rint(np.nan_to_num(arr) / scale), nodata).astype(dtype)
    profile = F.SGRID.profile(dtype, nodata)
    with rasterio.open(RASTERS / f"{name}.tif", "w", **profile) as dst:
        dst.write(data, 1)
        dst.scales = (scale,)
        dst.set_band_description(1, desc)


def read_fine(name: str) -> np.ndarray:
    """A 10 m output raster as float32 with NaN (the stored integers times the scale factor)."""
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        a = src.read(1)
        return np.where(a == src.nodata, np.nan, a.astype("float32") * src.scales[0]).astype("float32")


# ----------------------------------------------------------------------------- 1. structure on the 2.5 m grid
def overpass_sun() -> tuple[float, float]:
    rows = [json.loads((C.RAW / "landsat" / s["id"] / "item.json").read_text()) for s in load_scene_list()
            if s["role"] != "holdout"]
    return float(np.mean([r["sun_elevation"] for r in rows])), float(np.mean([r["sun_azimuth"] for r in rows]))


def structure(force: bool = False) -> tuple[dict[str, np.ndarray], gpd.GeoDataFrame, dict]:
    """10 m layers derived from the 2.5 m canopy, building, road and water rasters, plus the buildings table."""
    F.FINE_DIR.mkdir(parents=True, exist_ok=True)
    cache, bpath, mpath = F.FINE_DIR / "structure_10m.npz", F.FINE_DIR / "buildings.parquet", F.FINE_DIR / "structure.json"
    if cache.exists() and bpath.exists() and not force:
        log("structure: cached")
        return dict(np.load(cache)), gpd.read_parquet(bpath), json.loads(mpath.read_text())
    log("canopy height 1 m -> 2.5 m")
    canopy_h = F.canopy_height_dgrid()
    canopy = canopy_h >= CANOPY_MIN_HEIGHT_M

    log("buildings: heights and 2.5 m raster")
    b = polys(gpd.read_parquet(OSM / "buildings.parquet")).to_crs(C.CRS).reset_index(drop=True)
    pt = b.geometry.representative_point()
    row = ((GRID.top - pt.y) / GRID.res).astype(int).clip(0, GRID.height - 1).to_numpy()
    col = ((pt.x - GRID.left) / GRID.res).astype(int).clip(0, GRID.width - 1).to_numpy()
    ghsl = pd.Series(load_layer("ghsl_height_m")[row, col], index=b.index)
    h, src = b["height_m"].astype(float), b["height_source"].astype(object)
    use = h.isna() & (ghsl >= 2.5)
    h, src = h.where(~use, ghsl), src.mask(use, "ghsl 100 m mean")
    use = h.isna()
    h, src = h.where(~use, F.default_height(b["building"])), src.mask(use, "default by type")
    b["height_m"], b["height_source"], b["area_m2"] = h.clip(2.5, 250).round(1), src, b.area.round(0)
    b["x"], b["y"] = pt.x.to_numpy(), pt.y.to_numpy()
    order = np.argsort(b["height_m"].to_numpy(), kind="stable")  # taller buildings are burnt last
    bh = F.rasterize_dgrid(zip(b.geometry.values[order], np.rint(b["height_m"].to_numpy()[order]).clip(1, 250)))

    r = gpd.read_parquet(OSM / "roads.parquet").to_crs(C.CRS)
    r = r[r.geometry.geom_type.isin(["LineString", "MultiLineString"])]
    half = r["highway"].map(ROAD_HALF_WIDTH).fillna(3.0)
    out = {"road": F.to_sgrid(F.rasterize_dgrid((g, 1) for g in r.geometry.buffer(half, cap_style="flat")))}
    w = gpd.read_parquet(OSM / "water.parquet").to_crs(C.CRS)
    wl = w[w.geometry.geom_type.isin(["LineString", "MultiLineString"])]
    wl_half = wl["waterway"].map(WATERWAY_HALF_WIDTH).fillna(2.0).clip(lower=1.0)
    out["water"] = F.to_sgrid(F.rasterize_dgrid((g, 1) for g in [*polys(w).geometry, *wl.geometry.buffer(wl_half)]))

    log("shadows")
    obstacle = np.maximum(bh, np.where(canopy, canopy_h, 0).astype("uint8"))
    ground = bh == 0
    n_ground = F.to_sgrid(ground, np.sum)
    meta = {"sun": {}, "cell_m": F.DGRID.res}
    for hour in SHADE_HOURS:
        el, az = F.sun_position(F.local_time(*SHADE_DAY, hour))
        cast = F.cast_shadows(obstacle, el, az, F.DGRID.res)
        shaded = F.to_sgrid(ground & (cast | canopy), np.sum)
        out[f"shade_{hour:02d}"] = np.where(n_ground > 0, shaded / np.maximum(n_ground, 1), np.nan).astype("float32")
        meta["sun"][f"{hour:02d}:00"] = dict(elevation_deg=round(el, 1), azimuth_deg=round(az, 1))
        log(f"  {hour:02d}:00  sun elevation {el:.1f}, azimuth {az:.1f}: open ground in shade "
            f"{np.nansum(shaded) / n_ground.sum():.1%} (whole window)")
    el, az = overpass_sun()
    meta["sun"]["landsat overpass"] = dict(elevation_deg=round(el, 1), azimuth_deg=round(az, 1))
    # open, tree-free ground lying in a cast shadow when Landsat passes: what the satellite sees as cool
    out["shadow_overpass"] = F.to_sgrid(ground & ~canopy & F.cast_shadows(obstacle, el, az, F.DGRID.res))
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        out["shade_day"] = np.nanmean([out[f"shade_{h:02d}"] for h in SHADE_HOURS], axis=0).astype("float32")
    out["canopy"], out["bldg"], out["bldg_h"] = F.to_sgrid(canopy), F.to_sgrid(bh > 0), F.to_sgrid(bh)
    np.savez_compressed(cache, **out)
    b.to_parquet(bpath)
    mpath.write_text(json.dumps(meta))
    return out, b, meta


# ----------------------------------------------------------------------------- 2. predictors at 10 m
def predictors(struct: dict[str, np.ndarray], force: bool = False) -> tuple[np.ndarray, list[str]]:
    """All predictors as one float16 array (feature, row, col) kept on disk and memory-mapped."""
    path, npath = F.FINE_DIR / "predictors_10m.npy", F.FINE_DIR / "predictors_10m.json"
    if path.exists() and npath.exists() and not force:
        log("predictors: cached")
        return np.load(path, mmap_mode="r"), json.loads(npath.read_text())
    base = F.s2_indices(F.s2_composite())
    for k in ("canopy", "bldg", "bldg_h", "road", "water", "shadow_overpass"):
        base[k] = struct[k]
    base["industrial"] = np.repeat(np.repeat(load_layer("industrial_frac"), F.S_FACTOR, 0), F.S_FACTOR, 1)
    names = list(base) + [f"{k}_r{r * 10}" for k, radii in CONTEXT.items() for r in radii]
    X = np.lib.format.open_memmap(path, mode="w+", dtype="float16", shape=(len(names), *F.SGRID.shape))
    for i, k in enumerate(base):
        X[i] = base[k]
    i = len(base)
    for k, radii in CONTEXT.items():
        for r in radii:
            X[i] = focal_mean(base[k], 2 * r + 1)
            i += 1
    X.flush()
    npath.write_text(json.dumps(names))
    log(f"predictors: {len(names)} layers at 10 m")
    return np.load(path, mmap_mode="r"), names


# ----------------------------------------------------------------------------- 3. sharpening
def deviation(a: np.ndarray, f: int) -> np.ndarray:
    """The part of a field that interpolation from its f x f block means cannot see (trailing cells are trimmed)."""
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    a = np.asarray(a[:h, :w], dtype="float32")
    return a - upsample(block(a, f), f)


def detail_scores(pred: np.ndarray, true: np.ndarray) -> dict:
    """How much of the true detail a predicted detail gets right; 0 = no better than interpolation."""
    return dict(detail_variance_recovered=float(1 - np.sum((pred - true) ** 2) / np.sum(true ** 2)),
                detail_correlation=float(np.corrcoef(pred, true)[0, 1]) if pred.std() > 0 else float("nan"),
                detail_sd_predicted_c=float(pred.std()), detail_sd_true_c=float(true.std()),
                rmse_sharpened_c=float(np.sqrt(np.mean((pred - true) ** 2))), rmse_bilinear_c=float(np.sqrt(np.mean(true ** 2))))


def step_deviations(X: np.ndarray, y: np.ndarray, ok: np.ndarray, groups: np.ndarray, f: int, cols) -> tuple:
    """One scale step: detail of the predictors [cells, predictors], detail of the target, group of each cell."""
    h, w = (y.shape[0] // f) * f, (y.shape[1] // f) * f
    yt = np.where(ok, y, np.nan)[:h, :w]
    dy = yt - upsample(block_target(yt, f), f)
    D = np.stack([deviation(X[i], f) for i in cols])
    m = np.isfinite(dy) & np.all(np.isfinite(D), axis=0)
    return D[:, m].T, dy[m], groups[:h, :w][m]


def leave_one_group_out(make, A: np.ndarray, t: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predictions for every group from a model that has not seen it, and the coefficients of each fit."""
    pred, coefs = np.zeros_like(t), []
    for k in np.unique(g):
        test = g == k
        model = make().fit(A[~test], t[~test])
        pred[test] = model.predict(A[test])
        coefs.append(getattr(model, "coef_", np.full(A.shape[1], np.nan)))
    return pred, np.array(coefs)


def lightgbm_model(names: list[str]):
    return lambda: LGBMRegressor(**PARAMS), slice(None)


def scale_step(X: np.ndarray, y: np.ndarray, ok: np.ndarray, factor: int, make, cols) -> dict:
    """Global model on levels: fit at the coarse scale, predict the fine scale, compare with the fine truth."""
    h, w = (y.shape[0] // factor) * factor, (y.shape[1] // factor) * factor
    X, y, ok = X[cols, :h, :w], y[:h, :w], ok[:h, :w]
    Xc = np.stack([block(x, factor) for x in X])
    yc = block_target(np.where(ok, y, np.nan), factor)
    okc = np.isfinite(yc) & np.all(np.isfinite(Xc), axis=0)
    okf = ok & np.all(np.isfinite(X), axis=0)
    model = make().fit(Xc[:, okc].T, yc[okc])
    res = np.full(yc.shape, np.nan, "float32")
    res[okc] = yc[okc] - model.predict(Xc[:, okc].T)
    sharp = np.full(y.shape, np.nan, "float32")
    sharp[okf] = model.predict(X[:, okf].T)
    sharp += upsample(res, factor)
    base = upsample(yc, factor)
    m = okf & np.isfinite(sharp) & np.isfinite(base)
    t, s, b = y[m], sharp[m], base[m]
    nearest = np.repeat(np.repeat(yc, factor, 0), factor, 1)[m]

    def rmse(p):
        return float(np.sqrt(np.nanmean((p - t) ** 2)))

    return dict(cells=int(m.sum()), training_cells=int(okc.sum()), rmse_sharpened_c=rmse(s), rmse_bilinear_c=rmse(b),
                rmse_block_c=rmse(nearest), detail_variance_recovered=float(1 - np.sum((s - t) ** 2) / np.sum((b - t) ** 2)),
                detail_correlation=float(np.corrcoef(t - b, s - b)[0, 1]),
                detail_sd_true_c=float((t - b).std()), detail_sd_predicted_c=float((s - b).std()))


def sharpen(X: np.ndarray, names: list[str], city10: np.ndarray) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict]:
    f9 = C.GRID_FACTOR * F.S_FACTOR  # 9 cells of 10 m in a 90 m cell
    log("aggregating predictors to 90 m")
    X90 = np.stack([block(X[i], f9) for i in range(len(names))])
    y90 = block_target(read_out("mean_anomaly_c"), C.GRID_FACTOR)
    district = load_layer("district_id").astype("float32")
    city90 = block((district > 0).astype("float32"), C.GRID_FACTOR, np.mean) >= 0.5
    d90 = block(district, C.GRID_FACTOR, np.max).astype(int)  # district of a 90 m cell (0 = outside)
    ok90 = city90 & np.isfinite(y90)
    cols = [names.index(k) for k in LOCAL]

    log("scale-step validation")
    X270 = np.stack([block(x, 3) for x in X90])
    y270 = block_target(np.where(ok90, y90, np.nan), 3)
    d270 = d90[1::3, 1::3][:y270.shape[0], :y270.shape[1]]
    steps = {"270 m -> 90 m": step_deviations(X90, y90, ok90, d90, 3, cols),
             "810 m -> 270 m": step_deviations(X270, y270, np.isfinite(y270), d270, 3, cols)}

    def ols():
        return LinearRegression(fit_intercept=False)

    ndvi = [LOCAL.index("ndvi")]
    rows, slopes_cv = [], None
    for step, (A, t, g) in steps.items():
        for method, run in (("linear on NDVI only (TsHARP)", lambda: leave_one_group_out(ols, A[:, ndvi], t, g)),
                            (USED, lambda: leave_one_group_out(ols, A, t, g)),
                            ("LightGBM on the same deviations", lambda: leave_one_group_out(lambda: LGBMRegressor(**DEV_PARAMS), A, t, g))):
            pred, coefs = run()
            by_g = [1 - np.sum((pred[g == k] - t[g == k]) ** 2) / np.sum(t[g == k] ** 2) for k in np.unique(g) if (g == k).sum() >= 50]
            rows.append(dict(step=step, method=method, tested_on="districts left out of the fit", cells=len(t),
                             **detail_scores(pred, t), worst_district=min(by_g), best_district=max(by_g)))
            if step == "270 m -> 90 m" and method == USED:
                slopes_cv = coefs
    A90, t90, _ = steps["270 m -> 90 m"]
    A270, t270, _ = steps["810 m -> 270 m"]
    rows.append(dict(step="270 m -> 90 m", method="the same linear model, slopes fitted one step up (810 m -> 270 m)",
                     tested_on="a finer scale than the fit", cells=len(t90), **detail_scores(ols().fit(A270, t270).predict(A90), t90)))
    make, every = lightgbm_model(names)
    glob = scale_step(X90, y90, ok90, 3, make, every)
    rows.append(dict(step="270 m -> 90 m", method="rejected: LightGBM on levels with neighbourhood context, fitted at 270 m",
                     tested_on="a finer scale than the fit", cells=glob["cells"],
                     **{k: glob[k] for k in ("detail_variance_recovered", "detail_correlation", "detail_sd_predicted_c",
                                             "detail_sd_true_c", "rmse_sharpened_c", "rmse_bilinear_c")}))
    ladder = pd.DataFrame(rows)
    log(ladder.round(3).to_string(index=False))

    log("slopes from 90 m cells, detail at 10 m")
    beta = ols().fit(A90, t90).coef_
    h, w = y90.shape[0] * f9, y90.shape[1] * f9
    detail, sd10 = np.zeros((h, w), "float32"), []
    for k, b in zip(LOCAL, beta):
        d = deviation(X[names.index(k)][:h, :w], f9)
        sd10.append(float(np.nanstd(d[city10[:h, :w]])))
        detail += b * np.nan_to_num(d)
    fine = np.full(F.SGRID.shape, np.nan, "float32")
    fine[:h, :w] = upsample(y90, f9) + detail
    info = dict(in_sample_detail_variance_recovered=float(detail_scores(A90 @ beta, t90)["detail_variance_recovered"]),
                consistency_rmse_c=[])
    passes = 6  # make the 90 m mean of the 10 m map equal to the measurement
    for i in range(passes + 1):
        diff = y90 - block(fine[:h, :w], f9)
        info["consistency_rmse_c"].append(float(np.sqrt(np.nanmean(diff[ok90] ** 2))))
        if i < passes:
            fine[:h, :w] += np.nan_to_num(upsample(diff, f9))
    info["within_90m_cell_sd_c_median"] = float(np.nanmedian(block(fine[:h, :w], f9, np.nanstd)[ok90]))
    slopes = pd.DataFrame(dict(predictor=LOCAL, slope_c_per_unit=beta, slope_min_leave_one_district_out=slopes_cv.min(0),
                               slope_max_leave_one_district_out=slopes_cv.max(0), deviation_sd_at_90m=A90.std(0),
                               deviation_sd_at_10m=sd10))
    slopes["typical_effect_at_10m_c"] = slopes["slope_c_per_unit"] * slopes["deviation_sd_at_10m"]
    log(slopes.round(3).to_string(index=False))
    return np.where(city10, fine, np.nan).astype("float32"), ladder, slopes, info


def surface_table(fine: np.ndarray, X: np.ndarray, names: list[str], city10: np.ndarray) -> pd.DataFrame:
    """What the sharpening does to recognisable surfaces: measured 30 m value against the 10 m value."""
    g = {k: np.asarray(X[names.index(k)], dtype="float32") for k in ("canopy", "bldg", "road", "water", "ndvi")}
    landsat = np.repeat(np.repeat(read_out("mean_anomaly_c"), F.S_FACTOR, 0), F.S_FACTOR, 1)
    classes = {
        "tree canopy (>= 75 % of the cell)": g["canopy"] >= 0.75,
        "water (>= 50 %)": g["water"] >= 0.5,
        "low vegetation, no trees (NDVI >= 0.4)": (g["canopy"] < 0.1) & (g["ndvi"] >= 0.4) & (g["bldg"] < 0.1),
        "building (>= 75 %)": g["bldg"] >= 0.75,
        "road, no trees (>= 60 % carriageway)": (g["road"] >= 0.6) & (g["canopy"] < 0.1),
        "open, unvegetated, unbuilt (NDVI < 0.15)": (g["canopy"] < 0.05) & (g["ndvi"] < 0.15) & (g["bldg"] < 0.05) & (g["road"] < 0.1) & (g["water"] < 0.05),
    }
    rows = []
    for label, m in classes.items():
        m = m & city10 & np.isfinite(fine) & np.isfinite(landsat)
        rows.append(dict(surface=label, area_km2=m.sum() * 1e-4, landsat_30m_anomaly_c=float(landsat[m].mean()),
                         street_level_10m_anomaly_c=float(fine[m].mean())))
    t = pd.DataFrame(rows)
    t["difference_c"] = t["street_level_10m_anomaly_c"] - t["landsat_30m_anomaly_c"]
    return t


# ----------------------------------------------------------------------------- 5. streets
def street_segments(fine: np.ndarray, struct: dict, sigma: float) -> gpd.GeoDataFrame:
    st = gpd.read_parquet(OSM / "streets.parquet").to_crs(C.CRS)
    st = st[(st.geometry.geom_type == "LineString") & st["tunnel"].isna()].reset_index(drop=True)
    geoms, src = [], []
    for i, g in enumerate(st.geometry.values):
        length = g.length
        if length < 5:
            continue
        n = max(1, math.ceil(length / SEG_LEN))
        for k in range(n):
            geoms.append(g if n == 1 else substring(g, k * length / n, (k + 1) * length / n))
            src.append(i)
    seg = gpd.GeoDataFrame(st.iloc[src][["highway", "name", "name_en"]].reset_index(drop=True), geometry=geoms, crs=C.CRS)
    seg["length_m"] = seg.length
    # sample points every ~10 m along each piece
    length = seg["length_m"].to_numpy()
    m = np.maximum(1, np.rint(length / 10).astype(int))
    rep = np.repeat(np.arange(len(seg)), m)
    pos = np.concatenate([(np.arange(k) + 0.5) / k for k in m])
    xy = shapely.get_coordinates(shapely.line_interpolate_point(seg.geometry.values[rep], pos * length[rep]))

    def sample(arr: np.ndarray, res: float) -> np.ndarray:
        r = ((GRID.top - xy[:, 1]) / res).astype(int).clip(0, arr.shape[0] - 1)
        c = ((xy[:, 0] - GRID.left) / res).astype(int).clip(0, arr.shape[1] - 1)
        v = arr[r, c].astype("float64")
        ok = np.isfinite(v)
        n = np.bincount(rep, ok, len(seg))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, np.bincount(rep, np.where(ok, v, 0), len(seg)) / n, np.nan)

    open_share = 1 - struct["bldg"]
    with np.errstate(invalid="ignore", divide="ignore"):
        shade_corridor = np.clip(focal_mean(np.nan_to_num(struct["shade_day"]) * open_share, 3) / focal_mean(open_share, 3), 0, 1)
    pop = np.nan_to_num(load_layer("pop_per_cell"))
    seg["anomaly_c"] = sample(fine, 10)
    seg["landsat_anomaly_c"] = sample(read_out("mean_anomaly_c"), 30)
    seg["hot_frequency"] = sample(read_out("hot_frequency"), 30)
    seg["canopy_share"] = sample(np.clip(focal_mean(struct["canopy"], 3), 0, 1), 10)  # within ~15 m of the centre line
    seg["shade_share"] = sample(shade_corridor, 10)
    seg["pop_150m"] = sample(ndimage.uniform_filter(pop, size=11, mode="constant") * 121, 30)
    mid = shapely.get_coordinates(shapely.line_interpolate_point(seg.geometry.values, 0.5, normalized=True))
    did = load_layer("district_id")[((GRID.top - mid[:, 1]) / 30).astype(int).clip(0, GRID.height - 1),
                                    ((mid[:, 0] - GRID.left) / 30).astype(int).clip(0, GRID.width - 1)].astype(int)
    names = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    seg["district"] = pd.Series(did).map(names).to_numpy()
    seg = seg[seg["district"].notna() & seg["anomaly_c"].notna() & seg["shade_share"].notna()].reset_index(drop=True)
    seg["street"] = seg["name_en"].fillna(seg["name"])
    seg["z"] = seg["anomaly_c"] / sigma
    seg["heat_class"] = pd.cut(seg["z"], [-np.inf, -1, 0, 1, 2, np.inf], labels=HEAT_CLASSES, right=False).astype(str)
    # shade-first priority: hot, sunny, and people live along it
    walk = ~seg["highway"].isin(NO_PEDESTRIANS)
    a = seg.loc[walk, "anomaly_c"]
    lo, hi = a.quantile(0.05), a.quantile(0.95)
    heat = ((seg["anomaly_c"] - lo) / (hi - lo)).clip(0, 1)
    sun = (1 - seg["shade_share"]).clip(0, 1)
    people = (np.log1p(seg["pop_150m"]) / np.log1p(seg.loc[walk, "pop_150m"].quantile(0.95))).clip(0, 1)
    seg["shade_priority"] = (100 * (heat * sun * people) ** (1 / 3)).where(walk)
    seg["priority_rank"] = seg["shade_priority"].rank(ascending=False, method="first")
    return seg


def weighted(g: pd.DataFrame, col: str) -> float:
    ok = g[col].notna()
    return float(np.average(g.loc[ok, col], weights=g.loc[ok, "length_m"])) if ok.any() else float("nan")


def street_tables(seg: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def summary(g: pd.DataFrame) -> pd.Series:
        w = g["length_m"]
        return pd.Series(dict(
            length_km=w.sum() / 1000, pieces=len(g), anomaly_c=weighted(g, "anomaly_c"),
            landsat_anomaly_c=weighted(g, "landsat_anomaly_c"), hot_length_share=w[g["z"] >= 1].sum() / w.sum(),
            canopy_share=weighted(g, "canopy_share"), shade_share=weighted(g, "shade_share"),
            unshaded_length_share=w[g["shade_share"] < 0.10].sum() / w.sum(),
            hot_and_unshaded_length_share=w[(g["z"] >= 1) & (g["shade_share"] < 0.10)].sum() / w.sum(),
            residents_within_150m=weighted(g, "pop_150m"),
            shade_priority=float(np.average(g["shade_priority"].fillna(0), weights=w))))

    named = seg[seg["street"].notna()].groupby(["street", "district"]).apply(summary, include_groups=False).reset_index()
    named = named[named["length_km"] >= 0.4].sort_values("shade_priority", ascending=False).reset_index(drop=True)
    named.insert(0, "rank", named.index + 1)
    district = seg.groupby("district").apply(summary, include_groups=False).reset_index().sort_values("anomaly_c", ascending=False)
    named["pieces"], district["pieces"] = named["pieces"].astype(int), district["pieces"].astype(int)
    # tree canopy over the street against the *measured* Landsat anomaly of the same pieces
    bins = pd.cut(seg["canopy_share"], [-0.01, 0.05, 0.15, 0.30, 0.50, 1.01], labels=["< 5 %", "5-15 %", "15-30 %", "30-50 %", "> 50 %"])
    canopy = seg.groupby(bins, observed=True).apply(lambda g: pd.Series(dict(
        length_km=g["length_m"].sum() / 1000, landsat_anomaly_c=weighted(g, "landsat_anomaly_c"),
        street_level_anomaly_c=weighted(g, "anomaly_c"), shade_share=weighted(g, "shade_share"))), include_groups=False)
    return named, district, canopy.rename_axis("tree_canopy_over_street").reset_index()


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="ignore cached 2.5 m structure, Sentinel-2 composite and predictors")
    args, _ = ap.parse_known_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    REPORTS.mkdir(parents=True, exist_ok=True)
    city30 = load_layer("district_id") > 0
    city10 = np.repeat(np.repeat(city30, F.S_FACTOR, 0), F.S_FACTOR, 1)
    _, sigma = robust_center_scale(read_out("mean_anomaly_c")[city30])

    struct, buildings, meta = structure(args.rebuild)
    X, names = predictors(struct, args.rebuild)
    fine, ladder, slopes, info = sharpen(X, names, city10)
    surfaces = surface_table(fine, X, names, city10)
    log(surfaces.round(2).to_string(index=False))

    write_fine("street_heat_c", fine)
    write_fine("street_shade", np.where(city10, struct["shade_day"], np.nan))
    write_fine("street_canopy", np.where(city10, struct["canopy"], np.nan))
    write_fine("street_open", np.where(city10, 1 - struct["bldg"], np.nan))

    log("streets")
    seg = street_segments(fine, struct, sigma)
    named, district, canopy = street_tables(seg)
    seg.to_parquet(F.FINE_DIR / "street_segments.parquet")
    ladder.to_csv(TABLES / "street_downscaling_validation.csv", index=False)
    slopes.to_csv(TABLES / "street_sharpening_slopes.csv", index=False)
    surfaces.to_csv(TABLES / "street_surface_classes.csv", index=False)
    named.to_csv(TABLES / "streets_ranked.csv", index=False)
    district.to_csv(TABLES / "street_stats_by_district.csv", index=False)
    canopy.to_csv(TABLES / "street_canopy_response.csv", index=False)
    cols = ["street", "highway", "district", "length_m", "anomaly_c", "landsat_anomaly_c", "heat_class", "canopy_share",
            "shade_share", "pop_150m", "shade_priority", "priority_rank", "geometry"]
    top = seg.nsmallest(500, "priority_rank")[cols].to_crs("EPSG:4326")
    top.geometry = shapely.set_precision(top.geometry.values, 1e-6)
    top = top.round({"length_m": 0, "anomaly_c": 2, "landsat_anomaly_c": 2, "canopy_share": 3, "shade_share": 3, "pop_150m": 0, "shade_priority": 1})
    top.to_file(VECTORS / "streets_priority.geojson", driver="GeoJSON")

    log("buildings and vector tiles")
    r = ((GRID.top - buildings["y"]) / 10).astype(int).clip(0, fine.shape[0] - 1).to_numpy()
    c = ((buildings["x"] - GRID.left) / 10).astype(int).clip(0, fine.shape[1] - 1).to_numpy()
    buildings["anomaly_c"] = fine[r, c]
    inside = buildings[city10[r, c]]
    bt = inside[["height_m", "height_source", "anomaly_c", "geometry"]].to_crs("EPSG:4326")
    bt["height_m"], bt["anomaly_c"] = bt["height_m"].round(0).astype(int), bt["anomaly_c"].round(1).astype(float)
    area = inside["area_m2"].to_numpy()
    stt = seg[["street", "highway", "heat_class", "geometry"]].to_crs("EPSG:4326")
    stt["anomaly_c"] = seg["anomaly_c"].round(1).astype(float).to_numpy()
    stt["shade_pct"] = (100 * seg["shade_share"]).round(0).astype(int).to_numpy()
    stt["canopy_pct"] = (100 * seg["canopy_share"]).round(0).astype(int).to_numpy()
    stt["priority"] = seg["shade_priority"].round(0).to_numpy()
    stt["street"] = stt["street"].where(stt["street"].notna(), None)
    hw = seg["highway"].to_numpy()
    if TILES.exists():
        shutil.rmtree(TILES)
    tstats = write_tiles(TILES, {
        "buildings": dict(gdf=bt, kind=POLYGON, keep={12: area >= 1500, 13: area >= 300}),
        "streets": dict(gdf=stt, kind=LINE, keep={12: np.isin(hw, list(MAJOR)), 13: hw != "service"}),
    }, zooms=(12, 13, 14))
    w, s, e, n = gpd.read_file(VECTORS / "city.geojson").total_bounds
    (TILES / "metadata.json").write_text(json.dumps(dict(
        tilejson="3.0.0", name="Tashkent street level", scheme="xyz", format="pbf", tiles=["tiles/{z}/{x}/{y}.pbf"],
        minzoom=12, maxzoom=14, bounds=[round(float(v), 5) for v in (w, s, e, n)],
        note="Not gzipped. Zoom 14 holds every feature; overzoom beyond it. Zooms 12-13 hold larger buildings and main streets.",
        vector_layers=[
            dict(id="buildings", geometry="polygon", fields=dict(
                height_m="building height in metres (see height_source)",
                height_source="osm height | osm levels | ghsl 100 m mean | default by type",
                anomaly_c="modelled 10 m LST anomaly at the building, deg C vs city median")),
            dict(id="streets", geometry="line", fields=dict(
                street="name (English where OpenStreetMap has one)", highway="OpenStreetMap class",
                anomaly_c="modelled 10 m LST anomaly along the piece, deg C vs city median",
                heat_class=" | ".join(HEAT_CLASSES), shade_pct="share of open ground in shade within ~15 m, %",
                canopy_pct="tree canopy within ~15 m, %", priority="shade-first priority 0-100 (absent on roads without pedestrians)")),
        ]), indent=1))
    log(f"  {tstats['tiles']} tiles, {tstats['bytes'] / 1e6:.1f} MB")

    # ---- summary and report ------------------------------------------------------------------------------------------
    open10 = (1 - struct["bldg"]) * city10
    total_km = seg["length_m"].sum() / 1000
    walk = seg[seg["shade_priority"].notna()]
    rho = stats.spearmanr(seg["canopy_share"], seg["landsat_anomaly_c"], nan_policy="omit").statistic
    at90 = ladder[ladder["step"] == "270 m -> 90 m"].set_index("method")
    best, tsharp, tree = at90.loc[USED], at90.loc["linear on NDVI only (TsHARP)"], at90.loc["LightGBM on the same deviations"]
    one_up = at90[at90.index.str.startswith("the same linear model")].iloc[0]
    rejected = at90[at90.index.str.startswith("rejected")].iloc[0]
    coarse = ladder[(ladder["step"] == "810 m -> 270 m") & (ladder["method"] == USED)].iloc[0]
    stretch = float((slopes["deviation_sd_at_10m"] / slopes["deviation_sd_at_90m"]).median())
    summary = dict(
        resolution_m=10, sentinel2_scenes=[str(s) for s in np.load(F.S2_RAW / f"composite_{F.S2_YEAR}.npz")["scenes"]],
        predictors=list(LOCAL), sun=meta["sun"], city_sigma_c=float(sigma), downscaling=dict(
            method="Landsat interpolated from 90 m plus a linear model of the detail (slopes fitted on 90 m cells against the "
                   "270 m map), forced to reproduce the measurement at 90 m",
            scale_step_validation=ladder.round(4).to_dict("records"), slopes=slopes.round(4).to_dict("records"), **info,
            wording="modelled from 10 m predictors and constrained to the Landsat measurement at 90 m; not a measurement"),
        surfaces=surfaces.round(3).to_dict("records"),
        shade=dict(open_ground_in_shade_share={f"{h:02d}:00": float(np.nansum(struct[f"shade_{h:02d}"] * open10) / open10.sum())
                                               for h in SHADE_HOURS},
                   tree_canopy_share_of_city=float(struct["canopy"][city10].mean())),
        buildings=dict(count=int(len(inside)), height_source_share=inside["height_source"].value_counts(normalize=True).round(4).to_dict()),
        streets=dict(pieces=int(len(seg)), length_km=float(total_km), named_length_share=float(seg.loc[seg["street"].notna(), "length_m"].sum() / 1000 / total_km),
                     length_km_by_heat_class=(seg.groupby("heat_class")["length_m"].sum() / 1000).reindex(HEAT_CLASSES).round(1).to_dict(),
                     unshaded_length_share=float(seg.loc[seg["shade_share"] < 0.10, "length_m"].sum() / 1000 / total_km),
                     hot_and_unshaded_km=float(seg.loc[(seg["z"] >= 1) & (seg["shade_share"] < 0.10), "length_m"].sum() / 1000),
                     canopy_vs_measured_anomaly_spearman=float(rho), canopy_response=canopy.round(3).to_dict("records"),
                     priority_top_decile_km=float(walk[walk["shade_priority"] >= walk["shade_priority"].quantile(0.9)]["length_m"].sum() / 1000),
                     top_named_streets=named.head(15).round(3).to_dict("records")),
        tiles=dict(tstats, path="web/tiles/{z}/{x}/{y}.pbf"),
        limitations=[
            "The 10 m values are modelled. No thermal sensor finer than Landsat (100 m) exists to check them against.",
            "The method is checked one scale step up, where the truth is known; applying it to a further ninefold step is an extrapolation.",
            "The slopes are fitted on Landsat data that are themselves smoothed by a 100 m sensor: contrasts at 10 m are understated.",
            f"Only {inside['height_source'].isin(['osm height', 'osm levels']).mean():.0%} of buildings have a height in OpenStreetMap; "
            "the rest use the GHSL 100 m mean or a default, so building shadows are approximate. Tree shade comes from 1 m data.",
            "Shade is geometric (sun position, heights) for a clear 15 July; it is not thermal comfort (no wind, humidity or radiation balance).",
            "Sentinel-2 is a 2026 summer composite, the Landsat anomaly a 2021-2026 mean: places rebuilt in between are inconsistent.",
        ])
    (TABLES / "street_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    from .s09_validation import md_table
    d = summary["downscaling"]
    L = ["# Street level: heat, shade and streets at 10 m", "", "Generated by `python -m uhi.s12_streets`.", "",
         "**The 10 m map is modelled, not measured.** " + summary["limitations"][0].split(". ", 1)[1] + " " + summary["limitations"][1], "",
         "## 1. Does sharpening add real detail? A test where the answer is known", "",
         "The 10 m map is the Landsat map interpolated from 90 m plus a modelled detail. The detail model is linear: how much "
         "warmer a cell is than its surroundings is explained by how much less vegetation, tree canopy, shadow ... it has than "
         "its surroundings (" + ", ".join(LOCAL) + "). That is linear mixing of surface types. "
         "The slopes are fitted where Landsat can still say whether the answer is right: on 90 m cells against the map "
         "interpolated from 270 m. Every district is predicted by a model that has not seen it.", "",
         "`detail_variance_recovered` is the share of the variation that interpolation misses and the method gets right: "
         "0 = no better than bilinear interpolation, below 0 = worse.", "",
         md_table(ladder.drop(columns=["cells", "rmse_sharpened_c", "rmse_bilinear_c"]), 3), "",
         f"- **The model used recovers {best['detail_variance_recovered']:.0%} of the sub-cell variance at 270 m -> 90 m** "
         f"({best['worst_district']:.0%} to {best['best_district']:.0%} by district; RMSE {best['rmse_sharpened_c']:.2f} against "
         f"{best['rmse_bilinear_c']:.2f} deg C for interpolation) and {coarse['detail_variance_recovered']:.0%} at 810 m -> 270 m. "
         f"Its detail is {'smaller' if best['detail_sd_predicted_c'] < best['detail_sd_true_c'] else 'larger'} than the true one "
         f"({best['detail_sd_predicted_c']:.2f} against {best['detail_sd_true_c']:.2f} deg C): contrasts are "
         f"{'understated, not exaggerated' if best['detail_sd_predicted_c'] < best['detail_sd_true_c'] else 'not understated'}.",
         f"- NDVI alone, the classic TsHARP sharpening, recovers {tsharp['detail_variance_recovered']:.0%}.",
         f"- A non-linear model on the same deviations recovers {tree['detail_variance_recovered']:.0%}. It is not used: at 10 m "
         f"the deviations are about {stretch:.1f} times larger than those it is trained on, and a tree model cannot extrapolate. "
         "A linear mixing model can.",
         f"- Slopes fitted one step up overshoot at this step (predicted detail {one_up['detail_sd_predicted_c']:.2f} against "
         f"{one_up['detail_sd_true_c']:.2f} deg C, {one_up['detail_variance_recovered']:.0%}): the closer to the 100 m resolution "
         "of the thermal sensor, the more the measurement itself is smoothed. This is why the slopes are fitted at the finest "
         "step that can be checked, and why they are a lower bound for what a 10 m thermometer would see.",
         f"- **Rejected.** The usual machine-learning downscaling (a LightGBM model on levels with neighbourhood means, fitted "
         f"at the coarse scale and applied at the fine one) does not beat interpolation at this step "
         f"({rejected['detail_variance_recovered']:.1%}; its detail correlates with the true one at "
         f"{rejected['detail_correlation']:.2f} but is too strong). It was the first version of this step.", "",
         "Slopes of the detail model (deg C per unit of the predictor; shares run from 0 to 1), their range over the twelve "
         "leave-one-district-out fits, and the spread of each predictor's detail at the scale of the fit and at 10 m:", "",
         md_table(slopes, 3), "",
         f"After the correction the 10 m map averaged to 90 m differs from the Landsat composite by "
         f"{d['consistency_rmse_c'][-1]:.3f} deg C (RMSE; {d['consistency_rmse_c'][0]:.3f} before). "
         f"Inside a 90 m cell the 10 m values vary by {d['within_90m_cell_sd_c_median']:.2f} deg C (median standard deviation).", "",
         "## 2. What the 10 m map changes", "", md_table(surfaces, 2), "",
         "## 3. Shade", "",
         "Sun position and share of open ground (everything that is not a building) in the shade of trees or buildings, 15 July:", "",
         md_table(pd.DataFrame([dict(time=k, **v, open_ground_in_shade=summary["shade"]["open_ground_in_shade_share"].get(k))
                                for k, v in meta["sun"].items()]), 3), "",
         "Building height sources: " + ", ".join(f"{k} {v:.1%}" for k, v in summary["buildings"]["height_source_share"].items()) + ".", "",
         "## 4. Streets", "",
         f"{len(seg):,} pieces, {total_km:,.0f} km. {summary['streets']['unshaded_length_share']:.0%} of the street length has less than "
         f"10 % shade; {summary['streets']['hot_and_unshaded_km']:,.0f} km are both hot (z >= 1) and unshaded.", "",
         "Tree canopy over the street against the Landsat anomaly **measured** on the same pieces "
         f"(Spearman {rho:.2f}):", "", md_table(canopy, 2), "",
         "Named streets ranked by shade-first priority (hot, sunny, people living along them; at least 400 m):", "",
         md_table(named.head(20)[["rank", "street", "district", "length_km", "anomaly_c", "shade_share", "canopy_share",
                                  "residents_within_150m", "shade_priority"]], 2), "",
         "By district:", "", md_table(district, 2), "",
         "## 5. Limitations", "", *[f"- {x}" for x in summary["limitations"]], ""]
    (REPORTS / "street_level_report.md").write_text("\n".join(L), encoding="utf-8")
    log(json.dumps({k: summary[k] for k in ("shade", "buildings")}, indent=1, default=float))
    log(json.dumps({k: v for k, v in summary["streets"].items() if k not in ("top_named_streets", "canopy_response")}, indent=1, default=float))
    log(canopy.round(2).to_string(index=False))
    log(json.dumps(info, indent=1, default=float))
    log((REPORTS / "street_level_report.md").read_text(encoding="utf-8")[:3500])


if __name__ == "__main__":
    main()
