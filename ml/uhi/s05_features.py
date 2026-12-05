"""Step 5 - the analysis table: one row per 90 m cell inside the city.

Why 90 m: the Landsat thermal band is acquired at 100 m and resampled by USGS to
30 m, so neighbouring 30 m pixels are not independent observations. A 3 x 3 block
is one operation in numpy and close to the true resolution of the sensor.

Target      mean LST anomaly over the build scenes (deg C vs the in-city land median)
Features    nothing derived from the thermal band, no coordinates.
            * spectral indices from the same Landsat scenes (NDVI, NDBI, BSI, albedo, MNDWI)
            * independent urban form: OSM buildings / roads / water / parks / industrial land,
              GHSL height, Meta canopy height, WorldCover shares, elevation
            * neighbourhood context: the same quantities averaged in windows of
              150 / 250 / 500 m half-width (heat is advected and the TIRS footprint is wide)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from . import config as C
from .grid import GRID, block_reduce
from .s01_landsat import load_scene_list
from .s03_layers import load as load_layer
from .s04_hotspots import RASTERS, standardize, static_masks
from .scene import load_scene

F = C.GRID_FACTOR
TABLE = C.INTERIM / "grid90.parquet"

STATIC = ["bldg_frac", "bldg_large_frac", "road_frac", "industrial_frac", "ghsl_height_m", "ghsl_built_frac",
          "canopy_frac", "canopy_height_m", "park_frac", "water_frac", "dist_water_m", "dist_park_m",
          "dist_major_road_m", "wc_tree", "wc_grass", "wc_crop", "wc_built", "wc_bare", "elevation_m"]
SPECTRAL = ["ndvi", "ndbi", "bsi", "albedo", "mndwi"]
# quantities that get neighbourhood-context versions
CONTEXT = ["ndvi", "bsi", "albedo", "canopy_frac", "bldg_frac", "road_frac", "wc_built", "water_frac", "industrial_frac"]
WINDOWS = {"r150": 11, "r250": 17, "r500": 33}  # window width in 30 m pixels (odd) ~ 2 * half-width

# feature -> group used when SHAP credit is reported (credit between correlated features is arbitrary,
# so contributions are summed by physical group)
GROUP = {
    "ndvi": "vegetation", "canopy_frac": "vegetation", "canopy_height_m": "vegetation", "park_frac": "vegetation",
    "wc_tree": "vegetation", "wc_grass": "vegetation", "wc_crop": "vegetation", "dist_park_m": "vegetation",
    "ndbi": "built-up", "bldg_frac": "built-up", "bldg_large_frac": "built-up", "ghsl_height_m": "built-up",
    "ghsl_built_frac": "built-up", "wc_built": "built-up", "industrial_frac": "built-up",
    "bsi": "bare soil & albedo", "albedo": "bare soil & albedo", "wc_bare": "bare soil & albedo",
    "road_frac": "roads", "dist_major_road_m": "roads",
    "water_frac": "water", "dist_water_m": "water", "mndwi": "water",
    "elevation_m": "terrain",
}


def group_of(feature: str) -> str:
    base = feature
    for suffix in WINDOWS:
        if feature.endswith("_" + suffix):
            base = feature[: -len(suffix) - 1]
    return GROUP[base]


def focal_mean(a: np.ndarray, size: int) -> np.ndarray:
    """Mean in a size x size window, ignoring NaN (normalised convolution)."""
    ok = np.isfinite(a)
    num = ndimage.uniform_filter(np.where(ok, a, 0.0).astype("float64"), size=size, mode="nearest")
    den = ndimage.uniform_filter(ok.astype("float64"), size=size, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan).astype("float32")


def read_out(name: str) -> np.ndarray:
    with rasterio.open(RASTERS / f"{name}.tif") as src:
        return src.read(1)


def cell(a: np.ndarray, func=np.nanmean) -> np.ndarray:
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        return block_reduce(a.astype("float32"), F, func)


def main() -> None:
    m = static_masks()
    roles = load_scene_list()
    scenes = {s["id"]: load_scene(s["id"]) for s in roles}
    build = [s["id"] for s in roles if s["role"] != "holdout"]

    layers30: dict[str, np.ndarray] = {k: load_layer(k) for k in STATIC}
    with np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        for k in SPECTRAL:  # multi-date mean of the indices over the build scenes
            layers30[k] = np.nanmean(np.stack([getattr(scenes[i], k) for i in build]), 0)

    cols: dict[str, np.ndarray] = {k: cell(v) for k, v in layers30.items()}
    for k in CONTEXT:
        for tag, size in WINDOWS.items():
            cols[f"{k}_{tag}"] = cell(focal_mean(layers30[k], size))

    # targets
    cols["dT_mean"] = cell(read_out("mean_anomaly_c"))
    cols["z_mean"] = cell(read_out("mean_z"))
    cols["hot_freq"] = cell(read_out("hot_frequency"))
    cols["hotspot_share"] = cell((read_out("persistent_hotspot") > 0).astype("float32"), np.mean)
    cols["dT_sd"] = cell(read_out("anomaly_sd_c"))
    for i, sc in scenes.items():
        s = standardize(sc, m)
        cols[f"dT_{sc.tag}"] = cell(np.where(s["domain"], s["dT"], np.nan))
        cols[f"lst_{sc.tag}"] = cell(np.where(s["domain"], sc.lst, np.nan))

    cols["pop"] = cell(load_layer("pop_per_cell"), np.nansum)
    cols["land_share"] = cell((m["city"] & ~m["water_osm"]).astype("float32"), np.mean)
    d30 = m["district"]
    h, w = (d30.shape[0] // F) * F, (d30.shape[1] // F) * F
    blocks = d30[:h, :w].reshape(h // F, F, w // F, F).swapaxes(1, 2).reshape(h // F, w // F, F * F)
    cols["district_id"] = np.apply_along_axis(lambda v: np.bincount(v, minlength=13).argmax(), 2, blocks)

    g90 = GRID.coarsen(F)
    rows, colsi = np.indices(g90.shape)
    df = pd.DataFrame({k: v.ravel() for k, v in cols.items()})
    df["row"], df["col"] = rows.ravel(), colsi.ravel()
    df["x"] = g90.left + (df["col"] + 0.5) * g90.res
    df["y"] = g90.top - (df["row"] + 0.5) * g90.res
    # 3 km x 3 km blocks for spatially blocked cross-validation
    df["block_id"] = (df["row"] // 33) * 1000 + (df["col"] // 33)

    features = STATIC + SPECTRAL + [f"{k}_{t}" for k in CONTEXT for t in WINDOWS]
    keep = (df["land_share"] >= 8 / 9) & df["dT_mean"].notna() & (df["district_id"] > 0) & df[features].notna().all(axis=1)
    df = df[keep].reset_index(drop=True)
    df["cell_id"] = df["row"] * 10_000 + df["col"]
    df.attrs["features"] = features
    C.INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TABLE)
    (C.INTERIM / "grid90_features.txt").write_text("\n".join(features))
    print(f"analysis table: {len(df):,} cells of {g90.res:.0f} m, {len(features)} features, "
          f"{df.block_id.nunique()} CV blocks, {df.district_id.nunique()} districts")
    print(df[["dT_mean", "ndvi", "ndbi", "bsi", "albedo", "canopy_frac", "bldg_frac", "road_frac"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
