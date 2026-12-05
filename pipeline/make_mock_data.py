"""Generate SYNTHETIC demo data in the exact format described in DATA_CONTRACT.md.

Every file written here is a placeholder. When the remote-sensing pipeline is ready,
it writes the same files (same names, same fields) into data/ and this script is no
longer needed. Real district boundaries (OSM via Nominatim) are used; all temperatures,
indices and model outputs are invented but shaped like Tashkent's expected pattern.

Run:  .venv/bin/python pipeline/make_mock_data.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import STRtree, points
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "pipeline" / "raw" / "districts_raw.geojson"
OUT = ROOT / "data"
(OUT / "rasters").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- constants
CELL_M = 300                     # reporting grid cell size (m)
PX_PER_CELL = 10                 # raster: 30 m pixels, 10x10 per cell
LAT0 = 41.30
M_PER_DEG_LAT = 110_950.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))
DLON = CELL_M / M_PER_DEG_LON
DLAT = CELL_M / M_PER_DEG_LAT
LST_DOMAIN = (30.0, 60.0)        # fixed colour domain shared by every date (deg C)

# (id, date, role, sensor, scene mean, contrast) - scene IDs from data/datasets_access_tooling.md
SCENES = [
    ("2024-07-22", "LC08_L2SP_154031_20240722_02_T1", "multi-year", 44.6, 1.05),
    ("2025-07-25", "LC08_L2SP_154031_20250725_02_T1", "multi-year", 43.8, 1.00),
    ("2026-07-20", "LC09_L2SP_154031_20260720_02_T1", "core", 45.5, 1.10),
    ("2026-07-28", "LC08_L2SP_154031_20260728_02_T1", "core", 44.1, 1.00),
    ("2026-08-21", "LC09_L2SP_154031_20260821_02_T1", "core", 42.6, 0.92),
    ("2026-08-29", "LC08_L2SP_154031_20260829_02_T1", "holdout", 40.9, 0.88),
]

# Benchmark reference zones from the challenge brief (approximate centroids, for display only)
REF_ZONES = [
    ("Tashkent International Airport apron", "expected_hot", 69.2811, 41.2579),
    ("Sergeli industrial zone", "expected_hot", 69.2230, 41.2200),
    ("Bektemir industrial zone", "expected_hot", 69.3350, 41.2150),
    ("Yashnobod industrial / logistics", "expected_hot", 69.3450, 41.2900),
    ("Yangihayot industrial area", "expected_hot", 69.1900, 41.2150),
    ("Botanical Garden", "expected_cool", 69.3220, 41.3440),
    ("Alisher Navoi National Park", "expected_cool", 69.2410, 41.3120),
    ("Yangi O'zbekiston Park", "expected_cool", 69.3330, 41.3460),
    ("Ecopark", "expected_cool", 69.2960, 41.3190),
    ("Ankhor canal corridor", "expected_cool", 69.2560, 41.3270),
]
# rough river / canal polylines used only to shape the synthetic field
RIVERS = [
    [(69.33, 41.40), (69.29, 41.35), (69.26, 41.33), (69.23, 41.30), (69.20, 41.27)],   # Ankhor-like
    [(69.36, 41.42), (69.30, 41.38), (69.25, 41.36), (69.19, 41.33)],                   # Bozsu-like
    [(69.42, 41.30), (69.38, 41.24), (69.33, 41.19)],                                   # Chirchik-side
]


def smooth_noise(h: int, w: int, scale: int, seed: int) -> np.ndarray:
    """Cheap value noise: random low-res grid, bilinear upsampled."""
    r = np.random.default_rng(seed)
    gh, gw = h // scale + 2, w // scale + 2
    g = r.normal(size=(gh, gw))
    yy = np.linspace(0, gh - 2, h)
    xx = np.linspace(0, gw - 2, w)
    y0 = yy.astype(int); x0 = xx.astype(int)
    fy = (yy - y0)[:, None]; fx = (xx - x0)[None, :]
    a = g[y0][:, x0]; b = g[y0][:, x0 + 1]; c = g[y0 + 1][:, x0]; d = g[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def dist_to_polyline_m(lon, lat, line):
    best = np.full(lon.shape, np.inf)
    for (x1, y1), (x2, y2) in zip(line[:-1], line[1:]):
        ax = (lon - x1) * M_PER_DEG_LON; ay = (lat - y1) * M_PER_DEG_LAT
        bx = (x2 - x1) * M_PER_DEG_LON; by = (y2 - y1) * M_PER_DEG_LAT
        t = np.clip((ax * bx + ay * by) / (bx * bx + by * by), 0, 1)
        best = np.minimum(best, np.hypot(ax - t * bx, ay - t * by))
    return best


def gauss(lon, lat, x, y, sigma_m):
    d2 = ((lon - x) * M_PER_DEG_LON) ** 2 + ((lat - y) * M_PER_DEG_LAT) ** 2
    return np.exp(-d2 / (2 * sigma_m ** 2))


def ipcc_temp_seq():
    stops = ["#fefecb", "#fae892", "#f1c25f", "#e99a52", "#dd744f", "#b84f47", "#7f3b34", "#482a1b", "#191900"]
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in stops], float)
    xs = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, xs, rgb[:, k]) for k in range(3)], 1).astype(np.uint8)


def main():
    raw = json.loads(RAW.read_text())
    districts = []
    for f in raw["features"]:
        g = shape(f["geometry"]).buffer(0)
        districts.append((f["properties"]["name"], g))
    districts.sort(key=lambda d: d[0])
    city = unary_union([g for _, g in districts])
    minx, miny, maxx, maxy = city.bounds

    # ------------------------------------------------ grid aligned with raster
    ncols = int(math.ceil((maxx - minx) / DLON)); nrows = int(math.ceil((maxy - miny) / DLAT))
    H, W = nrows * PX_PER_CELL, ncols * PX_PER_CELL
    px_lon = minx + (np.arange(W) + 0.5) * DLON / PX_PER_CELL
    px_lat = maxy - (np.arange(H) + 0.5) * DLAT / PX_PER_CELL
    LON, LAT = np.meshgrid(px_lon, px_lat)

    # ------------------------------------------------ synthetic "structure" field (unitless)
    s = np.zeros((H, W))
    s += 0.35 * (LAT.max() - LAT) / (LAT.max() - LAT.min())               # hotter to the south
    s += 0.6 * smooth_noise(H, W, 60, 7) + 0.35 * smooth_noise(H, W, 12, 2)
    for name, kind, x, y in REF_ZONES:
        if kind == "expected_hot":
            s += 2.6 * gauss(LON, LAT, x, y, 1100)
        elif "canal" not in name:
            s -= 2.4 * gauss(LON, LAT, x, y, 450)
    river_cool = np.zeros_like(s)
    for line in RIVERS:
        river_cool = np.maximum(river_cool, np.exp(-dist_to_polyline_m(LON, LAT, line) / 180))
    s -= 2.0 * river_cool
    s = (s - s.mean()) / s.std()

    # NDVI / NDBI / building density roughly anti-/co-linear with structure + own noise
    ndvi_px = np.clip(0.30 - 0.11 * s + 0.06 * smooth_noise(H, W, 8, 3) + 0.25 * river_cool, 0.02, 0.80)
    ndbi_px = np.clip(-0.05 + 0.09 * s - 0.4 * (ndvi_px - 0.3) + 0.04 * smooth_noise(H, W, 8, 4), -0.45, 0.35)

    # pixel mask inside city
    cell_boxes, cell_rc = [], []
    for r in range(nrows):
        for c in range(ncols):
            x0 = minx + c * DLON; y1 = maxy - r * DLAT
            cell_boxes.append(box(x0, y1 - DLAT, x0 + DLON, y1)); cell_rc.append((r, c))
    centers = points([((b.bounds[0] + b.bounds[2]) / 2, (b.bounds[1] + b.bounds[3]) / 2) for b in cell_boxes])
    tree = STRtree([g for _, g in districts])
    cells = []
    for i, pt in enumerate(centers):
        hits = tree.query(pt, predicate="within")
        if len(hits):
            cells.append((cell_rc[i], cell_boxes[i], districts[int(hits[0])][0]))
    cell_mask = np.zeros((nrows, ncols), bool)
    for (r, c), _, _ in cells:
        cell_mask[r, c] = True
    pix_mask = np.kron(cell_mask, np.ones((PX_PER_CELL, PX_PER_CELL), bool))

    # ------------------------------------------------ per-date LST
    lut = ipcc_temp_seq()
    lst = {}
    for i, (date, scene, role, mean, contrast) in enumerate(SCENES):
        field = mean + 3.4 * contrast * s + 0.7 * smooth_noise(H, W, 20, 100 + i) + 0.3 * smooth_noise(H, W, 3, 200 + i)
        lst[date] = np.where(pix_mask, field, np.nan)
        t = np.clip((field - LST_DOMAIN[0]) / (LST_DOMAIN[1] - LST_DOMAIN[0]), 0, 1)
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[..., :3] = lut[(t * 255).astype(int)]
        rgba[..., 3] = np.where(pix_mask, 255, 0)
        Image.fromarray(rgba, "RGBA").save(OUT / "rasters" / f"lst_{date}.png", optimize=True)
        np.save(OUT / "rasters" / f"lst_{date}.npy", lst[date].astype(np.float32))  # raw values for the API

    def block_mean(a):
        return np.nanmean(a.reshape(nrows, PX_PER_CELL, ncols, PX_PER_CELL), axis=(1, 3))

    cell_lst = {d: block_mean(v) for d, v in lst.items()}
    cell_ndvi = block_mean(np.where(pix_mask, ndvi_px, np.nan))
    cell_ndbi = block_mean(np.where(pix_mask, ndbi_px, np.nan))
    cell_river = block_mean(river_cool)

    # ------------------------------------------------ per-date z-scores, hot frequency
    analysis_dates = [d for d, _, role, _, _ in SCENES if role != "holdout"]
    core_dates = [d for d, _, role, _, _ in SCENES if role == "core"]
    holdout = [d for d, _, role, _, _ in SCENES if role == "holdout"][0]
    z = {}
    for d in cell_lst:
        v = cell_lst[d][cell_mask]
        med, sd = np.median(v), v.std()
        z[d] = (cell_lst[d] - med) / sd
    hot_count = sum((z[d] >= 1).astype(int) for d in analysis_dates)
    hot_freq = hot_count / len(analysis_dates)
    core_mean = np.mean([cell_lst[d] for d in core_dates], axis=0)
    core_med_city = np.median(core_mean[cell_mask])
    green_ref = np.median(core_mean[cell_mask & (cell_ndvi >= 0.5)])

    # population (mock) - denser in centre, sparse in industrial south-east
    cx, cy = 69.27, 41.31
    pop = np.zeros((nrows, ncols))
    for (r, c), b, _ in cells:
        x, y = b.centroid.x, b.centroid.y
        d_km = math.hypot((x - cx) * M_PER_DEG_LON, (y - cy) * M_PER_DEG_LAT) / 1000
        pop[r, c] = max(200, 1600 * math.exp(-d_km / 7) * (1 + 0.35 * rng.normal()))  # people per cell (9 ha)

    def pct_rank(a):
        flat = a[cell_mask]
        order = flat.argsort().argsort() / (len(flat) - 1)
        out = np.full(a.shape, np.nan); out[cell_mask] = order
        return out

    anom = core_mean - core_med_city
    H_ = (pct_rank(anom) + hot_freq) / 2
    E_ = pct_rank(pop)
    V_ = pct_rank(1 - cell_ndvi)
    risk = np.cbrt(np.clip(H_, 1e-3, 1) * np.clip(E_, 1e-3, 1) * np.clip(V_, 1e-3, 1))
    plantable = np.clip(0.55 - cell_ndbi - cell_ndvi * 0.5 + 0.1 * rng.normal(size=cell_ndvi.shape), 0, 1)
    opportunity = pct_rank(plantable)

    # ------------------------------------------------ grid.geojson
    feats = []
    for (r, c), b, dist in cells:
        lst_by_date = {d: round(float(cell_lst[d][r, c]), 2) for d in cell_lst}
        hf = float(hot_freq[r, c])
        persistence = "persistent" if hf >= 0.75 else "frequent" if hf >= 0.5 else "occasional" if hf >= 0.25 else "none"
        rk = float(risk[r, c]); op = float(opportunity[r, c])
        action = ("act_first" if rk >= 0.62 and op >= 0.5 else "survey_non_green" if rk >= 0.62 else "monitor" if rk >= 0.45 else "low")
        ndvi = float(cell_ndvi[r, c]); ndbi = float(cell_ndbi[r, c])
        surface = "vegetated" if ndvi >= 0.45 else "built_up" if ndbi > 0.02 else "bare_or_mixed"
        feats.append({
            "type": "Feature",
            "id": f"c{r:03d}_{c:03d}",
            "properties": {
                "id": f"c{r:03d}_{c:03d}", "district": dist,
                "lst": lst_by_date,
                "lst_core_mean": round(float(core_mean[r, c]), 2),
                "anomaly_urban": round(float(anom[r, c]), 2),
                "anomaly_green": round(float(core_mean[r, c] - green_ref), 2),
                "z_core": round(float(np.mean([z[d][r, c] for d in core_dates])), 2),
                "hot_freq": round(hf, 2), "persistence": persistence,
                "ndvi": round(ndvi, 3), "ndbi": round(ndbi, 3),
                "building_density": round(float(np.clip(0.15 + 0.9 * ndbi + 0.05 * rng.normal(), 0, 0.8)), 3),
                "water_dist_m": int(max(0, -180 * math.log(max(cell_river[r, c], 1e-6)))),
                "surface": surface,
                "population": int(pop[r, c]),
                "hazard": round(float(H_[r, c]), 3), "exposure": round(float(E_[r, c]), 3),
                "vulnerability": round(float(V_[r, c]), 3),
                "priority": round(100 * rk, 1), "opportunity": round(op, 3), "action": action,
            },
            "geometry": {"type": "Polygon", "coordinates": [[[round(x, 5), round(y, 5)] for x, y in b.exterior.coords]]},
        })
    (OUT / "grid.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")))

    # ------------------------------------------------ hotspots.geojson (persistent zones)
    hot_boxes = [b for (r, c), b, _ in cells if hot_freq[r, c] >= 0.75]
    merged = unary_union(hot_boxes)
    parts = list(merged.geoms) if merged.geom_type == "MultiPolygon" else [merged]
    hz = []
    for k, p in enumerate(sorted(parts, key=lambda g: -g.area)):
        inside = [(r, c, d) for (r, c), b, d in cells if hot_freq[r, c] >= 0.75 and p.contains(b.centroid)]
        area_km2 = len(inside) * CELL_M * CELL_M / 1e6
        if area_km2 < 0.01:
            continue
        ml = float(np.mean([core_mean[r, c] for r, c, _ in inside]))
        nd = float(np.mean([cell_ndvi[r, c] for r, c, _ in inside])); nb = float(np.mean([cell_ndbi[r, c] for r, c, _ in inside]))
        dists = sorted({d for _, _, d in inside})
        hz.append({"type": "Feature", "properties": {
            "id": f"hz{k + 1:02d}", "area_km2": round(area_km2, 2), "lst_core_mean": round(ml, 2),
            "anomaly_urban": round(ml - core_med_city, 2), "anomaly_green": round(ml - green_ref, 2),
            "surface": "built_up" if nb > 0.02 else "bare_or_mixed", "districts": dists,
            "persistence": "persistent"}, "geometry": mapping(p.simplify(0.0002))})
    (OUT / "hotspots.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": hz}, separators=(",", ":")))

    # ------------------------------------------------ districts.geojson with stats
    dfeats = []
    for name, g in districts:
        idx = [(r, c) for (r, c), _, d in cells if d == name]
        vals = np.array([core_mean[r, c] for r, c in idx])
        per_date = {d: {"median": round(float(np.median([cell_lst[d][r, c] for r, c in idx])), 2),
                        "p90": round(float(np.percentile([cell_lst[d][r, c] for r, c in idx], 90)), 2)} for d in cell_lst}
        n_hot = sum(1 for r, c in idx if hot_freq[r, c] >= 0.75)
        area_km2 = len(idx) * CELL_M * CELL_M / 1e6
        dfeats.append({"type": "Feature", "properties": {
            "name": name, "area_km2": round(area_km2, 1),
            "lst_mean": round(float(vals.mean()), 2), "lst_median": round(float(np.median(vals)), 2),
            "lst_p90": round(float(np.percentile(vals, 90)), 2),
            "anomaly_urban": round(float(np.median(vals) - core_med_city), 2),
            "anomaly_green": round(float(np.median(vals) - green_ref), 2),
            "hotspot_area_km2": round(n_hot * CELL_M * CELL_M / 1e6, 2),
            "hotspot_share": round(n_hot / max(len(idx), 1), 3),
            "ndvi_mean": round(float(np.mean([cell_ndvi[r, c] for r, c in idx])), 3),
            "ndbi_mean": round(float(np.mean([cell_ndbi[r, c] for r, c in idx])), 3),
            "population": int(sum(pop[r, c] for r, c in idx)),
            "priority_mean": round(float(np.mean([100 * risk[r, c] for r, c in idx])), 1),
            "act_first_cells": int(sum(1 for f in feats if f["properties"]["district"] == name and f["properties"]["action"] == "act_first")),
            "by_date": per_date,
        }, "geometry": mapping(g.simplify(0.0003))})
    ranked = sorted(dfeats, key=lambda f: -f["properties"]["lst_median"])
    for i, f in enumerate(ranked):
        f["properties"]["rank_lst"] = i + 1
    (OUT / "districts.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": dfeats}, separators=(",", ":")))

    # ------------------------------------------------ drivers.json (correlation + linear "model")
    mk = cell_mask
    y = core_mean[mk]
    X = {"NDVI": cell_ndvi[mk], "NDBI": cell_ndbi[mk],
         "Building density": np.array([f["properties"]["building_density"] for f in feats]),
         "Distance to water (km)": np.array([f["properties"]["water_dist_m"] / 1000 for f in feats])}

    def spearman(a, b):
        ra, rb = a.argsort().argsort(), b.argsort().argsort()
        return float(np.corrcoef(ra, rb)[0, 1])

    Xm = np.column_stack([(v - v.mean()) / v.std() for v in X.values()] + [np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    pred = Xm @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    imp = {k: abs(float(c)) for k, c in zip(X, coef)}
    tot = sum(imp.values())
    sample = rng.choice(len(y), size=min(1500, len(y)), replace=False)
    drivers = {
        "source": "MOCK linear model on synthetic data - replace with the trained model's outputs",
        "unit": "grid_300m", "n": int(len(y)), "target": "LST core-summer mean (deg C)",
        "model": {"name": "mock-linear", "r2_cv": round(float(r2) - 0.04, 3), "r2_train": round(float(r2), 3),
                  "rmse_c": round(float(np.sqrt(((y - pred) ** 2).mean())), 2), "cv": "spatial block CV (5 folds) - mock"},
        "factors": [{"name": k, "spearman_rho": round(spearman(v, y), 3), "coef_per_sd_c": round(float(c), 2),
                     "importance_share": round(imp[k] / tot, 3),
                     "curve": [{"x": round(float(np.percentile(v, q)), 3),
                                "y": round(float(np.mean(y[(v >= np.percentile(v, q - 5)) & (v <= np.percentile(v, q + 5))])), 2)}
                               for q in range(5, 100, 10)]}
                    for (k, v), c in zip(X.items(), coef)],
        "scatter": [{"ndvi": round(float(X["NDVI"][i]), 3), "ndbi": round(float(X["NDBI"][i]), 3), "lst": round(float(y[i]), 2)} for i in sample],
    }
    (OUT / "drivers.json").write_text(json.dumps(drivers, separators=(",", ":")))

    # ------------------------------------------------ whatif.json (precomputed look-up curves)
    ndvi_coef = float(np.polyfit(X["NDVI"], y, 1)[0])  # univariate slope, deg C per unit NDVI
    drivers["ndvi_slope_c_per_unit"] = round(ndvi_coef, 2)
    (OUT / "drivers.json").write_text(json.dumps(drivers, separators=(",", ":")))
    steps = [0, 0.05, 0.10, 0.15, 0.20, 0.25]
    whatif = {"source": "MOCK - derived from mock-linear NDVI coefficient with saturation; label as model-implied association",
              "lever": "ndvi_delta", "steps": steps, "districts": {}}
    for f in dfeats:
        p = f["properties"]
        whatif["districts"][p["name"]] = [{"ndvi_delta": s_, "lst_delta_c": round(ndvi_coef * s_ * (1 - 0.8 * s_), 2),
                                           "lo": round(ndvi_coef * s_ * (1 - 0.8 * s_) * 1.35, 2), "hi": round(ndvi_coef * s_ * (1 - 0.8 * s_) * 0.65, 2)}
                                          for s_ in steps]
    (OUT / "whatif.json").write_text(json.dumps(whatif, separators=(",", ":")))

    # ------------------------------------------------ validation.json
    hot_sets = {d: (z[d] >= 1) & mk for d in cell_lst}
    def jacc(a, b):
        return float((a & b).sum() / max((a | b).sum(), 1))
    dnames = [f["properties"]["name"] for f in dfeats]
    def dmed(d):
        return np.array([f["properties"]["by_date"][d]["median"] for f in dfeats])
    persistent = (hot_freq >= 0.75) & mk
    ref = []
    for name, kind, x, y_ in REF_ZONES:
        c = int((x - minx) / DLON); r = int((maxy - y_) / DLAT)
        ok = 0 <= r < nrows and 0 <= c < ncols and cell_mask[r, c]
        a = float(anom[r, c]) if ok else None
        ref.append({"name": name, "expected": kind, "lon": x, "lat": y_, "anomaly_urban": None if a is None else round(a, 2),
                    "pass": None if a is None else (a > 1 if kind == "expected_hot" else a < -1)})
    validation = {
        "source": "MOCK",
        "pairwise_jaccard": [{"a": a, "b": b, "jaccard": round(jacc(hot_sets[a], hot_sets[b]), 3)}
                             for i, a in enumerate(analysis_dates) for b in analysis_dates[i + 1:]],
        "district_rank_spearman": [{"a": a, "b": b, "rho": round(spearman(dmed(a), dmed(b)), 3)}
                                   for i, a in enumerate(analysis_dates) for b in analysis_dates[i + 1:]],
        "holdout": {"date": holdout, "scene": [s_[1] for s_ in SCENES if s_[0] == holdout][0],
                    "persistent_hot_on_holdout": round(float((persistent & hot_sets[holdout]).sum() / max(persistent.sum(), 1)), 3),
                    "holdout_hot_inside_persistent": round(float((persistent & hot_sets[holdout]).sum() / max(hot_sets[holdout].sum(), 1)), 3)},
        "reference_zones": ref,
        "checks": [
            {"name": "ST_B10 scale factor", "detail": "LST_C = DN * 0.00341802 + 149.0 - 273.15", "status": "pending_real_data"},
            {"name": "Cloud mask", "detail": "QA_PIXEL: drop bits 1-4 (dilated cloud, cirrus, cloud, shadow); keep bit 6 clear", "status": "pending_real_data"},
        ],
    }
    (OUT / "validation.json").write_text(json.dumps(validation, separators=(",", ":")))

    # ------------------------------------------------ reference_zones.geojson
    (OUT / "reference_zones.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": n, "expected": k, "approximate": True},
         "geometry": {"type": "Point", "coordinates": [x, y_]}} for n, k, x, y_ in REF_ZONES]}))

    # ------------------------------------------------ meta.json
    city_core = core_mean[mk]
    meta = {
        "synthetic": True,
        "title": "Tashkent Urban Heat - Land Surface Temperature",
        "city": "Tashkent", "crs": "EPSG:4326",
        "bounds": [minx, miny, minx + ncols * DLON, maxy - 0 * DLAT],
        "raster_bounds": [[minx, maxy], [minx + ncols * DLON, maxy], [minx + ncols * DLON, maxy - nrows * DLAT], [minx, maxy - nrows * DLAT]],
        "raster_shape": [H, W],
        "grid": {"origin_lon": minx, "origin_lat": maxy, "step_lon": DLON, "step_lat": DLAT, "rows": nrows, "cols": ncols, "px_per_cell": PX_PER_CELL}, "pixel_m": CELL_M // PX_PER_CELL, "grid_cell_m": CELL_M,
        "lst_domain_c": list(LST_DOMAIN), "colormap": "ipcc_temp_seq",
        "overpass_local_time": "~11:04 (UTC+5)",
        "variable": "Land Surface Temperature (LST), Landsat 8/9 C2 L2 ST_B10 - NOT air temperature",
        "scenes": [{"date": d, "scene_id": sid, "role": role, "png": f"rasters/lst_{d}.png",
                    "city_median_c": round(float(np.median(cell_lst[d][mk])), 2),
                    "city_p90_c": round(float(np.percentile(cell_lst[d][mk], 90)), 2),
                    "clear_fraction": 1.0} for d, sid, role, _, _ in SCENES],
        "core_dates": core_dates, "holdout_date": holdout,
        "city_stats": {"area_km2": round(len(cells) * CELL_M * CELL_M / 1e6, 1),
                       "lst_median_c": round(float(np.median(city_core)), 2),
                       "lst_p90_c": round(float(np.percentile(city_core, 90)), 2),
                       "green_reference_c": round(float(green_ref), 2),
                       "hotspot_area_km2": round(float(persistent.sum() * CELL_M * CELL_M / 1e6), 1),
                       "hotspot_share": round(float(persistent.sum() / mk.sum()), 3)},
        "hotspot_rule": {
            "anomaly": "dT = LST - median(LST over clear city land pixels), per date",
            "score": "z = dT / sd(city), per date",
            "hot": "z >= 1 (approx. top 16%)",
            "zone": "hot on >= 75% of clear dates (>= 5 dates, >= 2 summers), patch >= 1 ha",
            "grades": {"persistent": ">= 75%", "frequent": "50-75%", "occasional": "25-50%"}},
        "priority_formula": "Risk = cbrt(Hazard x Exposure x Vulnerability), each percentile-ranked 0-1; Hazard = mean(rank(anomaly), hot_freq); Exposure = population; Vulnerability = 1 - NDVI. Action: act_first if Risk >= 0.62 and Opportunity >= 0.5; survey_non_green if Risk >= 0.62; monitor if Risk >= 0.45",
        "caveat": "Satellite land surface temperature measures how hot the ground, roofs and roads are at about 11:00 local time. It is not the air temperature people feel, and it is not the afternoon maximum.",
        "attribution": ["Landsat 8/9 Collection 2 Level-2 courtesy of the U.S. Geological Survey", "District boundaries (c) OpenStreetMap contributors, ODbL"],
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"cells={len(cells)} raster={W}x{H} hotspots={len(hz)} city_median={meta['city_stats']['lst_median_c']} "
          f"hot_share={meta['city_stats']['hotspot_share']} r2={drivers['model']['r2_train']}")
    for f in sorted(dfeats, key=lambda f: f["properties"]["rank_lst"]):
        p = f["properties"]; print(f"  {p['rank_lst']:>2} {p['name']:<14} med={p['lst_median']} p90={p['lst_p90']} hot={p['hotspot_share']:.0%}")


if __name__ == "__main__":
    import sys
    if "--force" not in sys.argv:
        sys.exit("make_mock_data.py writes SYNTHETIC data in the pre-merge format and would overwrite the real data in data/.\n"
                 "The dashboard now reads the ML results: run pipeline/build_dashboard_data.py instead (--force to run this anyway).")
    main()
