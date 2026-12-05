"""Score ANY Landsat 8/9 scene of path 154 / row 031 against the published hotspot map.

This is the organisers' "temporal check on an unseen summer scene" as one command:

    python -m uhi.score_scene --item LC09_L2SP_154031_20260805_02_T1
    python -m uhi.s01_landsat --discover 2026 2026        # list available item ids

The scene is downloaded, converted to deg C with the same QA_PIXEL bitmask, standardised
against its own in-city median (no threshold in deg C is carried over from other dates),
and compared with the persistent-hotspot map that was built without it.

Outputs go to outputs/unseen/<item id>/: lst_c.tif, hot_mask.tif, metrics.json, districts.csv.
"""
from __future__ import annotations

import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy import stats

from . import config as C
from .grid import GRID
from .s01_landsat import download_item, load_scene_list
from .s04_hotspots import TABLES, VECTORS, jaccard, standardize, static_masks
from .s05_features import read_out
from .scene import load_scene


def score(item_id: str) -> dict:
    known = {s["id"]: s["role"] for s in load_scene_list()}
    download_item(item_id)
    sc = load_scene(item_id)
    m = static_masks()
    s = standardize(sc, m)
    dom = s["domain"]
    pers = read_out("persistent_hotspot") > 0
    mean_z = read_out("mean_z")
    hot = (s["z"] >= C.Z_HOT) & dom
    base = float(hot[dom].mean())
    both = dom & np.isfinite(mean_z)

    dnames = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    rows = []
    for did, name in dnames.items():
        sel = (m["district"] == did) & dom
        v = sc.lst[sel]
        if v.size:
            rows.append(dict(district=name, n_valid_px=int(v.size), lst_mean_c=float(v.mean()), lst_median_c=float(np.median(v)),
                             lst_p90_c=float(np.percentile(v, 90)), lst_p95_c=float(np.percentile(v, 95)),
                             anomaly_median_c=float(np.median(v) - s["median"]),
                             hot_area_ha=float((s["z"][sel] >= C.Z_HOT).sum() * 0.09),
                             hot_share=float((s["z"][sel] >= C.Z_HOT).mean())))
    districts = pd.DataFrame(rows)
    comp = pd.read_csv(TABLES / "district_stats.csv")
    comp = comp[comp.scope == "composite"].set_index("district")["anomaly_median_c"]
    metrics = dict(
        item_id=item_id, usgs_product_id=sc.meta["usgs_product_id"], acquired_utc=sc.meta["datetime"][:19],
        used_to_build_the_map=known.get(item_id) in ("core", "persist"),
        role_in_config=known.get(item_id, "not in config (unseen)"),
        city_clear_share=float(sc.clear[m["city"]].mean()), lst_median_c=s["median"], robust_sigma_c=s["sigma"],
        base_rate_hot=base,
        hotspot_pixels_hot_on_this_scene=float(hot[pers & dom].mean()) if (pers & dom).any() else None,
        lift_over_base_rate=float(hot[pers & dom].mean() / base) if base > 0 and (pers & dom).any() else None,
        this_scene_hot_inside_hotspot_map=float(pers[hot].mean()) if hot.any() else None,
        jaccard=jaccard(pers, hot, dom), chance_jaccard=base / (2 - base),
        mean_z_in_hotspots=float(np.nanmean(s["z"][pers & dom])) if (pers & dom).any() else None,
        pixel_spearman_z_vs_mean_z=float(stats.spearmanr(s["z"][both][::7], mean_z[both][::7]).statistic),
        district_rank_spearman=float(stats.spearmanr(districts.set_index("district")["anomaly_median_c"],
                                                     comp.loc[districts["district"]]).statistic),
    )
    if metrics["city_clear_share"] < 0.9:
        metrics["warning"] = "less than 90 % of the city is clear on this scene: agreement metrics are not comparable"

    out = C.OUT / "unseen" / item_id
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out / "lst_c.tif", "w", **GRID.profile("float32", np.nan)) as dst:
        dst.write(sc.lst, 1)
    with rasterio.open(out / "hot_mask.tif", "w", **GRID.profile("uint8", 255)) as dst:
        dst.write(np.where(dom, hot, 255).astype("uint8"), 1)
    districts.to_csv(out / "districts.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item", required=True, action="append")
    for item in ap.parse_args().item:
        print(json.dumps(score(item), indent=2, default=float))


if __name__ == "__main__":
    main()
