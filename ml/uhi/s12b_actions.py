"""Step 12b - from the shade map to things a city can do.

Uses the outputs of step 12 (10 m shade at 10:00, 13:00 and 16:00 on 15 July, tree canopy, the modelled
street-level anomaly, street pieces) and places from OpenStreetMap:

  1. open places   bus stops, school and kindergarten grounds, playgrounds: where people wait or play in the sun
  2. parking       open-air car parks: area, heat, tree cover, trees that would fit
  3. planting      trees needed to bring the priority streets to 30 % canopy
  4. cool walks    a walking graph weighted by sun exposure; the walk to the nearest metro station, park and
                   school by the shortest and by the shadiest reasonable route, and how many residents have one

    python -m uhi.s12b_actions

Everything here is geometry and counting on top of step 12: shade is geometric (sun position, heights), the
10 m heat values are modelled, and OpenStreetMap is incomplete, so counts of places are lower bounds.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import quackosm as qosm
import shapely
from rasterio.features import rasterize
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from . import config as C
from . import fine as F
from .grid import GRID
from .s02_osm import OSM_DIR, PBF, _bbox_geom
from .s03_layers import load as load_layer
from .s04_hotspots import TABLES, VECTORS, write_raster
from .s05_features import focal_mean, read_out
from .s12_streets import NO_PEDESTRIANS, read_fine

REPORTS = C.OUT / "reports"
HOURS = (10, 13, 16)
TARGET_CANOPY = 0.30  # canopy share that the planting plan aims for
CORRIDOR_M = 30.0  # width over which canopy is measured along a street (3 cells of 10 m)
CROWN_M2 = {"small crown, 6 m": 28.0, "medium crown, 8 m": 50.0, "large crown, 10 m": 79.0}
CROWN = "medium crown, 8 m"
SUN_PENALTY = 1.0  # a metre in full sun costs as much as (1 + penalty) metres in full shade
PENALTIES = (1.0, 3.0)  # the default and a strong preference for shade, to show how much the choice matters
WALK_M = 800  # about ten minutes at 4.8 km/h
WALK_SPEED_M_MIN = 80.0
NO_SHADE = 0.10
GROUND_KINDS = ("school", "kindergarten", "playground")
PARK_MIN_HA = 1.0


def log(msg: str) -> None:
    print(msg, flush=True)


def md_table(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:,.2f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)])


# ----------------------------------------------------------------------------- inputs
def extract_places() -> gpd.GeoDataFrame:
    """Metro stations and entrances, and car parks with their type, from the OpenStreetMap extract."""
    cache = OSM_DIR / "places.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    gdf = qosm.convert_pbf_to_geodataframe(
        PBF, tags_filter={"railway": ["station", "subway_entrance"], "amenity": ["parking"]}, geometry_filter=_bbox_geom(),
        keep_all_tags=True, explode_tags=False, verbosity_mode="silent").reset_index()
    t = gdf["tags"].map(dict)
    for col in ("railway", "station", "subway", "amenity", "parking", "name", "name:en"):
        gdf[col.replace(":", "_")] = t.map(lambda d, c=col: d.get(c))
    gdf = gdf.drop(columns="tags").set_crs(4326, allow_override=True).to_crs(C.CRS)
    gdf.to_parquet(cache)
    return gdf


def rc10(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (((GRID.top - y) / 10).astype(int).clip(0, F.SGRID.height - 1),
            ((x - GRID.left) / 10).astype(int).clip(0, F.SGRID.width - 1))


def zonal(geoms, layers: dict[str, np.ndarray], weight: np.ndarray) -> pd.DataFrame:
    """Weighted means of 10 m layers inside each geometry (weight = share of open ground of the cell)."""
    n = len(geoms)
    ids = rasterize(((g, i + 1) for i, g in enumerate(geoms)), out_shape=F.SGRID.shape, transform=F.SGRID.transform,
                    fill=0, dtype="int32", all_touched=True)
    m = ids > 0
    k, w = ids[m], weight[m].astype("float64")
    out = {"cells": np.bincount(k, minlength=n + 1)[1:], "open_m2": np.bincount(k, w, n + 1)[1:] * 100.0}
    for name, a in layers.items():
        v = a[m].astype("float64")
        ok = np.isfinite(v)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = (np.bincount(k, np.where(ok, v * w, 0), n + 1) / np.bincount(k, np.where(ok, w, 0), n + 1))[1:]
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- walking graph
def build_graph(seg: gpd.GeoDataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Split street pieces at every vertex they share: edges (u, v, piece, length, geometry) and node coordinates."""
    coords, idx = shapely.get_coordinates(seg.geometry.values, return_index=True)
    lattice = np.round(coords / 0.5).astype(np.int64)
    key = lattice[:, 0] * 100_000_000 + lattice[:, 1]
    uk, inv = np.unique(key, return_inverse=True)
    pieces_at = np.bincount(np.unique(np.stack([inv, idx], 1), axis=0)[:, 0], minlength=len(uk))
    new = np.r_[True, idx[1:] != idx[:-1]]
    is_node = new | np.r_[new[1:], True] | (pieces_at[inv] >= 2)
    step = np.hypot(*np.diff(coords, axis=0, prepend=coords[:1]).T)
    step[new] = 0.0
    cum = np.cumsum(step)
    p = np.flatnonzero(is_node)
    a, b = p[:-1], p[1:]
    same = idx[a] == idx[b]
    a, b = a[same], b[same]
    length = cum[b] - cum[a]
    keep = (length > 0.2) & (inv[a] != inv[b])
    a, b, length = a[keep], b[keep], length[keep]
    nodes, flat = np.unique(np.r_[inv[a], inv[b]], return_inverse=True)
    u, v = flat[: len(a)], flat[len(a):]
    xy = np.zeros((len(nodes), 2))
    xy[u], xy[v] = coords[a], coords[b]
    counts = b - a + 1  # vertices of every edge, as one flat index into `coords`
    offsets = np.cumsum(counts) - counts
    flat_idx = np.arange(counts.sum()) - np.repeat(offsets - a, counts)
    geom = shapely.linestrings(coords[flat_idx], indices=np.repeat(np.arange(len(a)), counts))
    edges = pd.DataFrame(dict(u=u, v=v, piece=idx[a], length_m=length))
    return edges, xy, geom


def matrices(edges: pd.DataFrame, cost: np.ndarray, n: int) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    """Cost matrix with one edge per node pair (the cheapest), and that edge table, keyed for look-up."""
    e = edges.assign(cost=cost, lo=np.minimum(edges["u"], edges["v"]), hi=np.maximum(edges["u"], edges["v"]))
    e = e.sort_values("cost").drop_duplicates(["lo", "hi"])
    m = sparse.coo_matrix((e["cost"], (e["lo"], e["hi"])), shape=(n, n)).tocsr()
    return m, e


def tree_sums(dist: np.ndarray, pred: np.ndarray, e: pd.DataFrame, n: int, cols: list[str]) -> dict[str, np.ndarray]:
    """Accumulate edge attributes from the sources along the shortest-path tree."""
    out = {}
    v = np.flatnonzero((pred >= 0) & np.isfinite(dist))
    lo, hi = np.minimum(pred[v], v), np.maximum(pred[v], v)
    order = v[np.argsort(dist[v], kind="stable")]
    for c in cols:
        m = sparse.coo_matrix((e[c] + 1e-9, (e["lo"], e["hi"])), shape=(n, n)).tocsr()
        step = np.zeros(n)
        step[v] = np.asarray(m[lo, hi]).ravel() - 1e-9
        acc = np.where(np.isfinite(dist), 0.0, np.nan)
        for k in order:
            acc[k] = acc[pred[k]] + step[k]
        out[c] = acc
    return out


def nearest_nodes(tree: cKDTree, pts: np.ndarray, max_m: float) -> np.ndarray:
    d, i = tree.query(pts, distance_upper_bound=max_m)
    return np.unique(i[np.isfinite(d)])


def wmedian(v: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(v) & (w > 0)
    if not ok.any():
        return float("nan")
    o = np.argsort(v[ok])
    cw = np.cumsum(w[ok][o])
    return float(v[ok][o][np.searchsorted(cw, cw[-1] / 2)])


# ----------------------------------------------------------------------------- main
def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    struct = dict(np.load(F.FINE_DIR / "structure_10m.npz"))
    heat = read_fine("street_heat_c")  # modelled 10 m anomaly of the space between buildings
    open_share = (1 - struct["bldg"]).astype("float32")
    up = lambda a: np.repeat(np.repeat(a, 3, axis=0), 3, axis=1)  # 30 m layer on the 10 m grid
    landsat10 = up(read_out("mean_anomaly_c"))
    district10 = up(load_layer("district_id")).astype(int)
    pop30 = np.nan_to_num(load_layer("pop_per_cell"))
    pop150 = up(ndimage.uniform_filter(pop30, size=11, mode="constant") * 121)
    names = gpd.read_file(VECTORS / "districts.geojson").set_index("district_id")["name"].to_dict()
    with np.errstate(invalid="ignore", divide="ignore"):
        near = {h: np.clip(focal_mean(np.nan_to_num(struct[f"shade_{h:02d}"]) * open_share, 3) / focal_mean(open_share, 3), 0, 1)
                for h in HOURS}  # shade of the open ground within about 15 m
        heat_near = focal_mean(heat, 3)
    canopy_near = np.clip(focal_mean(struct["canopy"], 3), 0, 1)
    city_sigma = json.loads((TABLES / "street_summary.json").read_text(encoding="utf-8"))["city_sigma_c"]

    seg = gpd.read_parquet(F.FINE_DIR / "street_segments.parquet")
    walk = seg[~seg["highway"].isin(NO_PEDESTRIANS)].reset_index(drop=True)
    lo, hi = walk["anomaly_c"].quantile(0.05), walk["anomaly_c"].quantile(0.95)
    heat01 = lambda a: np.clip((np.asarray(a, "float64") - lo) / (hi - lo), 0, 1)
    people01 = lambda p: np.clip(np.log1p(np.asarray(p, "float64")) / np.log1p(walk["pop_150m"].quantile(0.95)), 0, 1)

    sens = gpd.read_parquet(OSM_DIR / "sensitive.parquet").set_crs(4326, allow_override=True).to_crs(C.CRS)
    sens["name"] = sens["name_en"].fillna(sens["name"]).fillna(sens["name_ru"]).fillna(sens["name_uz"])
    places = extract_places()
    summary: dict = dict(shade_date="15 July, clear sky", hours=[f"{h}:00" for h in HOURS])

    # ---- 1. open places ----------------------------------------------------------------------------------
    stops = sens[sens["kind"] == "bus_stop"].copy()
    stops["geometry"] = stops.geometry.centroid
    r, c = rc10(stops.geometry.x.to_numpy(), stops.geometry.y.to_numpy())
    inside = district10[r, c] > 0
    stops, r, c = stops[inside].reset_index(drop=True), r[inside], c[inside]
    st = pd.DataFrame({"kind": "bus_stop", "name": stops["name"], "district": pd.Series(district10[r, c]).map(names),
                       **{f"shade_{h}": near[h][r, c] for h in HOURS}, "canopy_share": canopy_near[r, c],
                       "anomaly_c": heat_near[r, c], "landsat_anomaly_c": landsat10[r, c], "residents_150m": pop150[r, c]})
    st["shade_share"] = st[[f"shade_{h}" for h in HOURS]].mean(axis=1)
    st["no_shade"] = st[[f"shade_{h}" for h in HOURS]].max(axis=1) < NO_SHADE
    st["need_score"] = 100 * (heat01(st["anomaly_c"]) * (1 - st["shade_share"]) * people01(st["residents_150m"])) ** (1 / 3)
    st["mapped_as_point"] = True
    st["geometry"] = stops.geometry.values

    grounds = sens[sens["kind"].isin(GROUND_KINDS)].copy()
    point = grounds.geom_type == "Point"
    grounds["mapped_as_point"] = point
    grounds.loc[point, "geometry"] = grounds[point].geometry.buffer(20)  # a place mapped as a point: 20 m around it
    grounds = grounds[grounds.geometry.centroid.within(shapely.box(GRID.left, GRID.bottom, GRID.right, GRID.top))].reset_index(drop=True)
    parts = []
    for kind in GROUND_KINDS:
        g = grounds[grounds["kind"] == kind].reset_index(drop=True)
        z = zonal(g.geometry.values, {**{f"shade_{h}": struct[f"shade_{h:02d}"] for h in HOURS}, "canopy_share": struct["canopy"],
                                      "anomaly_c": heat, "landsat_anomaly_c": landsat10}, open_share)
        cen = g.geometry.centroid
        rr, cc = rc10(cen.x.to_numpy(), cen.y.to_numpy())
        z.insert(0, "district", pd.Series(district10[rr, cc]).map(names))
        z.insert(0, "name", g["name"])
        z.insert(0, "kind", kind)
        z["mapped_as_point"] = g["mapped_as_point"].to_numpy()
        z["geometry"] = cen.values
        parts.append(z)
    gr = pd.concat(parts, ignore_index=True)
    gr = gr[gr["district"].notna() & (gr["open_m2"] >= 100) & gr["shade_10"].notna() & gr["anomaly_c"].notna()].reset_index(drop=True)
    gr["shade_share"] = gr[["shade_10", "shade_13"]].mean(axis=1)  # the hours when grounds are in use
    gr["no_shade"] = gr["shade_share"] < NO_SHADE
    gr["need_score"] = 100 * (heat01(gr["anomaly_c"]) * (1 - gr["shade_share"])) ** 0.5
    st = st[st["district"].notna() & st["shade_share"].notna() & st["anomaly_c"].notna()].reset_index(drop=True)
    openp = pd.concat([st, gr], ignore_index=True)
    openp["rank_in_kind"] = openp.groupby("kind")["need_score"].rank(ascending=False, method="first").astype(int)
    openp = openp.sort_values(["kind", "rank_in_kind"]).reset_index(drop=True)
    place_tbl = openp.groupby("kind").agg(
        places=("kind", "size"), no_shade=("no_shade", "sum"), no_shade_share=("no_shade", "mean"),
        shade_share=("shade_share", "mean"), canopy_share=("canopy_share", "mean"), anomaly_c=("anomaly_c", "mean")).reset_index()
    cols = ["kind", "rank_in_kind", "name", "district", "need_score", "shade_share", "shade_10", "shade_13", "shade_16", "no_shade",
            "canopy_share", "anomaly_c", "landsat_anomaly_c", "residents_150m", "open_m2", "mapped_as_point"]
    openp[cols].round(3).to_csv(TABLES / "open_places_shade.csv", index=False)
    place_tbl.to_csv(TABLES / "open_places_summary.csv", index=False)
    gpd.GeoDataFrame(openp[cols].round(3), geometry=gpd.GeoSeries(openp["geometry"], crs=C.CRS)).to_crs(4326).to_file(
        VECTORS / "open_places_shade.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)
    summary["open_places"] = place_tbl.to_dict("records")
    log(place_tbl.round(3).to_string(index=False))

    # ---- 2. open-air car parks ---------------------------------------------------------------------------
    park = places[(places["amenity"] == "parking") & places.geom_type.isin(["Polygon", "MultiPolygon"])
                  & ~places["parking"].isin(["underground", "multi-storey", "rooftop"])].reset_index(drop=True)
    z = zonal(park.geometry.values, {"shade_13": struct["shade_13"], "canopy_share": struct["canopy"], "building_share": struct["bldg"],
                                     "anomaly_c": heat, "landsat_anomaly_c": landsat10}, np.ones_like(open_share))
    cen = park.geometry.centroid
    rr, cc = rc10(cen.x.to_numpy(), cen.y.to_numpy())
    z.insert(0, "district", pd.Series(district10[rr, cc]).map(names))
    z.insert(0, "name", park["name_en"].fillna(park["name"]))
    z["area_m2"] = park.geometry.area.to_numpy()
    z["geometry"] = park.geometry.values
    lots = z[z["district"].notna() & (z["building_share"] < 0.5) & (z["area_m2"] >= 200) & z["anomaly_c"].notna()].reset_index(drop=True)
    lots["trees_to_30pct_canopy"] = np.ceil(np.clip(TARGET_CANOPY - lots["canopy_share"], 0, None) * lots["area_m2"] / CROWN_M2[CROWN]).astype(int)
    lots["treeless"] = lots["canopy_share"] < 0.05
    lots["need_score"] = 100 * (heat01(lots["anomaly_c"]) * (1 - lots["canopy_share"].clip(0, 1))) ** 0.5 * np.sqrt((lots["area_m2"] / 10_000).clip(upper=1))
    lots = lots.sort_values("need_score", ascending=False).reset_index(drop=True)
    lots.insert(0, "rank", lots.index + 1)
    lcols = ["rank", "name", "district", "area_m2", "canopy_share", "shade_13", "anomaly_c", "landsat_anomaly_c", "treeless",
             "trees_to_30pct_canopy", "need_score"]
    lots[lcols].round(3).to_csv(TABLES / "parking_lots.csv", index=False)
    gpd.GeoDataFrame(lots[lcols].round(3), geometry=gpd.GeoSeries(lots["geometry"], crs=C.CRS)).to_crs(4326).to_file(
        VECTORS / "parking_lots.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)
    big = lots[lots["area_m2"] >= 5000]
    w = lots["area_m2"]
    summary["parking"] = dict(
        lots=len(lots), area_ha=float(w.sum() / 1e4), treeless_lots=int(lots["treeless"].sum()),
        treeless_area_share=float(w[lots["treeless"]].sum() / w.sum()), canopy_share=float(np.average(lots["canopy_share"], weights=w)),
        modelled_anomaly_c=float(np.average(lots["anomaly_c"], weights=w)),
        lots_of_half_a_hectare_or_more=len(big), landsat_anomaly_of_those_c=float(np.average(big["landsat_anomaly_c"], weights=big["area_m2"])),
        trees_to_30pct_canopy=int(lots["trees_to_30pct_canopy"].sum()),
        note="Car parks mapped in OpenStreetMap only: a lower bound. Lots under 0.5 ha are smaller than a Landsat thermal pixel; "
             "their anomaly is the modelled 10 m value.")
    log(json.dumps({k: v for k, v in summary["parking"].items() if k != "note"}, indent=1, default=float))

    # ---- 3. planting plan for the priority streets -------------------------------------------------------
    pr = walk[walk["shade_priority"].notna()].copy()
    pr["gap"] = np.clip(TARGET_CANOPY - pr["canopy_share"], 0, None)
    pr["canopy_m2_needed"] = pr["gap"] * pr["length_m"] * CORRIDOR_M
    top = pr[pr["shade_priority"] >= pr["shade_priority"].quantile(0.9)]
    plan_rows = []
    for label, sel in (("priority streets (top decile)", top), ("all streets with pedestrians", pr)):
        for crown, m2 in CROWN_M2.items():
            plan_rows.append(dict(streets=label, crown=crown, street_km=float(sel["length_m"].sum() / 1000),
                                  km_below_target=float(sel.loc[sel["gap"] > 0, "length_m"].sum() / 1000),
                                  mean_canopy_share=float(np.average(sel["canopy_share"], weights=sel["length_m"])),
                                  new_canopy_ha=float(sel["canopy_m2_needed"].sum() / 1e4),
                                  trees=int(np.ceil(sel["canopy_m2_needed"].sum() / m2)),
                                  trees_per_100m_where_planted=float(sel["canopy_m2_needed"].sum() / m2
                                                                     / max(sel.loc[sel["gap"] > 0, "length_m"].sum() / 100, 1))))
    plan = pd.DataFrame(plan_rows)
    plan.to_csv(TABLES / "planting_plan.csv", index=False)
    by_d = top.groupby("district").apply(lambda g: pd.Series(dict(
        priority_street_km=g["length_m"].sum() / 1000, mean_canopy_share=np.average(g["canopy_share"], weights=g["length_m"]),
        trees=np.ceil(g["canopy_m2_needed"].sum() / CROWN_M2[CROWN]), residents_along=g["pop_150m"].mean(),
        landsat_anomaly_c=np.average(g["landsat_anomaly_c"], weights=g["length_m"]))), include_groups=False).reset_index()
    by_d = by_d.sort_values("trees", ascending=False)
    by_d["trees"] = by_d["trees"].astype(int)
    by_d.to_csv(TABLES / "planting_plan_by_district.csv", index=False)
    # what the measurement says about streets that already have the target canopy, district by district
    have = pr[(pr["canopy_share"] >= 0.30) & (pr["canopy_share"] < 0.50)]
    ref = have.groupby("district").apply(lambda g: np.average(g["landsat_anomaly_c"], weights=g["length_m"]), include_groups=False)
    cur = top.groupby("district").apply(lambda g: np.average(g["landsat_anomaly_c"], weights=g["length_m"]), include_groups=False)
    wd = top.groupby("district")["length_m"].sum()
    diff = (ref - cur).dropna()
    bare = pr[pr["canopy_share"] < 0.05]
    cur0 = bare.groupby("district").apply(lambda g: np.average(g["landsat_anomaly_c"], weights=g["length_m"]), include_groups=False)
    wd0 = bare.groupby("district")["length_m"].sum()
    diff0 = (ref - cur0).dropna()
    summary["planting"] = dict(
        target_canopy_share=TARGET_CANOPY, corridor_m=CORRIDOR_M, crown=CROWN, plan=plan.to_dict("records"),
        by_district=by_d.to_dict("records"),
        measured_difference_c=float(np.average(diff0, weights=wd0.reindex(diff0.index))),
        measured_difference_vs_priority_streets_c=float(np.average(diff, weights=wd.reindex(diff.index))),
        measured_difference_note="Landsat anomaly of streets that already have 30-50 % canopy minus that of streets with under 5 % "
                                 "canopy, compared inside each district and averaged by length. An association, not the effect of "
                                 "planting: leafy streets also differ in width, building type and irrigation. The difference against "
                                 "the priority streets is larger because those were chosen for being hot.",
        note="Canopy area at maturity; crowns of 6 to 10 m. Trees in Tashkent need irrigation: without water, shade structures "
             "or light surfaces are the alternative.")
    log(plan.round(2).to_string(index=False))
    log(f"  measured difference, streets at 30-50 % canopy vs under 5 %: {summary['planting']['measured_difference_c']:.2f} deg C "
        f"(vs priority streets {summary['planting']['measured_difference_vs_priority_streets_c']:.2f})")

    # ---- 4. cool walks -----------------------------------------------------------------------------------
    length = walk["length_m"].to_numpy()
    m = np.maximum(1, np.rint(length / 10).astype(int))
    rep = np.repeat(np.arange(len(walk)), m)
    pos = np.concatenate([(np.arange(k) + 0.5) / k for k in m])
    xy = shapely.get_coordinates(shapely.line_interpolate_point(walk.geometry.values[rep], pos * length[rep]))
    rr, cc = rc10(xy[:, 0], xy[:, 1])
    for h in HOURS:
        walk[f"shade_{h}"] = np.bincount(rep, near[h][rr, cc], len(walk)) / m
    edges, nxy, egeom = build_graph(walk)
    n = len(nxy)
    for h in HOURS:
        edges[f"sun_{h}"] = edges["length_m"] * (1 - walk[f"shade_{h}"].to_numpy()[edges["piece"]])
    ncomp, comp = csgraph.connected_components(sparse.coo_matrix((np.ones(len(edges)), (edges["u"], edges["v"])), shape=(n, n)), directed=False)
    main_comp = np.bincount(comp).argmax()
    log(f"walking graph: {n:,} nodes, {len(edges):,} edges, {edges['length_m'].sum() / 1000:,.0f} km; "
        f"{(comp == main_comp).mean():.1%} of nodes in the main connected part")
    graph = gpd.GeoDataFrame(dict(
        u=edges["u"], v=edges["v"], length_m=edges["length_m"].round(1), street=walk["street"].to_numpy()[edges["piece"]],
        highway=walk["highway"].to_numpy()[edges["piece"]], anomaly_c=walk["anomaly_c"].to_numpy()[edges["piece"]].round(1),
        **{f"shade_{h}": walk[f"shade_{h}"].to_numpy()[edges["piece"]].round(3) for h in HOURS}), geometry=egeom, crs=C.CRS)
    graph.to_parquet(VECTORS / "walk_graph.parquet")

    tree = cKDTree(nxy)
    ys, xs = np.nonzero((pop30 > 0) & (load_layer("district_id") > 0))
    cell_xy = np.c_[GRID.left + (xs + 0.5) * 30, GRID.top - (ys + 0.5) * 30]
    d, i = tree.query(cell_xy, distance_upper_bound=150)
    okc = np.isfinite(d)
    node_pop = np.bincount(i[okc], pop30[ys, xs][okc], n)
    r_, c_ = rc10(nxy[:, 0], nxy[:, 1])
    node_district = pd.Series(district10[r_, c_]).map(names).to_numpy()
    total_pop = float(pop30[ys, xs].sum())

    metro = places[(places["railway"] == "subway_entrance") | ((places["railway"] == "station") & ((places["station"] == "subway") | (places["subway"] == "yes")))]
    parks = gpd.read_parquet(OSM_DIR / "green.parquet").set_crs(4326, allow_override=True).to_crs(C.CRS)
    parks = parks[(parks["leisure"] == "park") & (parks.geometry.area >= PARK_MIN_HA * 1e4)]
    schools = sens[sens["kind"] == "school"]
    park_edge = shapely.get_coordinates(shapely.segmentize(parks.geometry.boundary.values, 25))
    dest = {"metro station": nearest_nodes(tree, shapely.get_coordinates(metro.geometry.centroid.values), 150),
            f"park of {PARK_MIN_HA:.0f} ha or more": nearest_nodes(tree, park_edge, 40),
            "school": nearest_nodes(tree, shapely.get_coordinates(schools.geometry.centroid.values), 120)}
    summary["walks"] = dict(sun_penalty=SUN_PENALTY, walk_m=WALK_M, graph_km=float(edges["length_m"].sum() / 1000), nodes=n,
                            residents_on_the_graph_share=float(node_pop.sum() / total_pop),
                            destinations={"metro stations and entrances": len(metro), "parks": len(parks), "schools": len(schools)})
    sun_cols = [f"sun_{h}" for h in HOURS]
    wrows, drows, keep_for_map = [], [], {}
    for name, src in dest.items():
        if len(src) == 0:
            continue
        ms, es = matrices(edges, edges["length_m"].to_numpy(), n)
        dist_s, pred_s = csgraph.dijkstra(ms, directed=False, indices=src, min_only=True, return_predecessors=True)[:2]
        short = tree_sums(dist_s, pred_s, es, n, sun_cols)
        reach = np.isfinite(dist_s) & (dist_s <= WALK_M) & (node_pop > 0)
        w = node_pop[reach]
        base = dict(destination=name, residents_within_walk=float(w.sum()), residents_within_walk_share=float(w.sum() / total_pop),
                    median_walk_m=wmedian(dist_s[reach], w))
        for h, pen in [(h, pen) for h in (13, 16) for pen in PENALTIES]:
            cost = edges["length_m"].to_numpy() + pen * edges[f"sun_{h}"].to_numpy()
            mc, ec = matrices(edges, cost, n)
            dist_c, pred_c = csgraph.dijkstra(mc, directed=False, indices=src, min_only=True, return_predecessors=True)[:2]
            cool = tree_sums(dist_c, pred_c, ec, n, ["length_m", f"sun_{h}"])
            with np.errstate(invalid="ignore", divide="ignore"):
                share_s = short[f"sun_{h}"] / np.maximum(dist_s, 1)
                share_c = cool[f"sun_{h}"] / np.maximum(cool["length_m"], 1)
            wrows.append(dict(
                **base, hour=f"{h}:00", sun_penalty=pen,
                sun_share_shortest=float(np.average(share_s[reach], weights=w)), sun_share_cool_route=float(np.average(share_c[reach], weights=w)),
                median_sun_m_shortest=wmedian(short[f"sun_{h}"][reach], w), median_sun_m_cool_route=wmedian(cool[f"sun_{h}"][reach], w),
                mostly_shaded_walk_share_shortest=float(w[share_s[reach] <= 0.5].sum() / w.sum()),
                mostly_shaded_walk_share_cool_route=float(w[share_c[reach] <= 0.5].sum() / w.sum()),
                mean_detour_m=float(np.average((cool["length_m"] - dist_s)[reach], weights=w)),
                mean_sun_m_saved=float(np.average((short[f"sun_{h}"] - cool[f"sun_{h}"])[reach], weights=w))))
            if h == 16 and pen == SUN_PENALTY:
                for dname in sorted(set(node_district[reach]) - {np.nan}):
                    sel = reach & (node_district == dname)
                    ww = node_pop[sel]
                    drows.append(dict(destination=name, district=dname, residents_within_walk=float(ww.sum()),
                                      sun_share_shortest=float(np.average(share_s[sel], weights=ww)),
                                      mostly_shaded_walk_share_shortest=float(ww[share_s[sel] <= 0.5].sum() / ww.sum()),
                                      mostly_shaded_walk_share_cool_route=float(ww[share_c[sel] <= 0.5].sum() / ww.sum())))
                if name == "metro station":
                    keep_for_map = dict(dist=dist_s, share=share_s)
    walks = pd.DataFrame(wrows)
    walks.to_csv(TABLES / "walk_access.csv", index=False)
    pd.DataFrame(drows).to_csv(TABLES / "walk_access_by_district.csv", index=False)
    summary["walks"]["access"] = walks.to_dict("records")
    log(walks.round(2).to_string(index=False))

    if keep_for_map:  # share of the shortest walk to the metro that is in the sun at 16:00, on the 30 m grid
        ok = np.isfinite(keep_for_map["dist"]) & (keep_for_map["dist"] <= 1200)
        t2 = cKDTree(nxy[ok])
        cy, cx = np.nonzero(load_layer("district_id") > 0)
        dd, ii = t2.query(np.c_[GRID.left + (cx + 0.5) * 30, GRID.top - (cy + 0.5) * 30], distance_upper_bound=60)
        out = np.full(GRID.shape, np.nan, "float32")
        fin = np.isfinite(dd)
        out[cy[fin], cx[fin]] = keep_for_map["share"][ok][ii[fin]]
        write_raster("walk_to_metro_sun_share", out,
                     desc="Share of the shortest walk to the nearest metro station that is in the sun at 16:00 on 15 July (streets within a 15-minute walk)")

    summary["limitations"] = [
        "Shade is geometric, for a clear 15 July; only 10 % of buildings have a height in OpenStreetMap, so building shade is approximate.",
        "Shade of a street is the shade of the open ground within about 15 m of its centre line, not of one pavement.",
        "The walking graph is the OpenStreetMap street network: no footpaths through courtyards, no crossings or underpasses.",
        "Places come from OpenStreetMap and are incomplete: counts of stops, playgrounds and car parks are lower bounds.",
        f"The cool route treats a metre in full sun as {1 + PENALTIES[0]:.0f} (or {1 + PENALTIES[-1]:.0f}) metres in shade; that trade-off is an assumption.",
        "Schools are on holiday in July; the shade of their grounds in May and September is longer than on 15 July.",
    ]
    (TABLES / "actions_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    # ---- report ------------------------------------------------------------------------------------------
    top_tbl = lambda kind, k=10: openp[openp["kind"] == kind].head(k)[
        ["rank_in_kind", "name", "district", "shade_10", "shade_13", "shade_16", "canopy_share", "anomaly_c", "need_score"]].fillna({"name": "(unnamed)"})
    p = summary["parking"]
    L = ["# From the shade map to action", "", "Generated by `python -m uhi.s12b_actions`. Shade: 15 July, clear sky, at 10:00, 13:00 and 16:00.", "",
         "## 1. Where people wait or play in the sun", "",
         "`no_shade`: less than 10 % of the open ground is shaded (bus stops: at all three hours within about 15 m; "
         "grounds: mean of 10:00 and 13:00).", "", md_table(place_tbl), "",
         "Bus stops to shade first (hot, sunny, people live around them):", "", md_table(top_tbl("bus_stop", 15)), "",
         "Kindergarten grounds:", "", md_table(top_tbl("kindergarten")), "", "School grounds:", "", md_table(top_tbl("school")), "",
         "Playgrounds:", "", md_table(top_tbl("playground")), "",
         "## 2. Open-air car parks", "",
         f"{p['lots']:,} car parks, {p['area_ha']:,.0f} ha. {p['treeless_area_share']:.0%} of that area has less than 5 % tree canopy "
         f"(mean canopy {p['canopy_share']:.0%}). The {p['lots_of_half_a_hectare_or_more']} lots of half a hectare or more are "
         f"{p['landsat_anomaly_of_those_c']:+.1f} deg C against the city median in the Landsat measurement. "
         f"Bringing every lot to 30 % canopy takes about {p['trees_to_30pct_canopy']:,} trees with 8 m crowns.", "",
         md_table(lots.head(15)[lcols].fillna({"name": "(unnamed)"})), "",
         "## 3. Trees for the priority streets", "",
         f"Target: {TARGET_CANOPY:.0%} canopy over a {CORRIDOR_M:.0f} m corridor along the street.", "", md_table(plan), "",
         f"Streets that already have 30-50 % canopy are {summary['planting']['measured_difference_c']:+.1f} deg C against streets with "
         "under 5 % canopy in the same district in the Landsat measurement (an association, not the effect of planting; against the "
         f"priority streets, which were chosen for being hot, {summary['planting']['measured_difference_vs_priority_streets_c']:+.1f} deg C).", "",
         md_table(by_d), "",
         "## 4. Cool walks", "",
         f"Walking graph: {summary['walks']['graph_km']:,.0f} km. A walk counts if the destination is within {WALK_M} m "
         f"(about {WALK_M / WALK_SPEED_M_MIN:.0f} minutes). The cool route minimises length + penalty x metres in the sun "
         f"(penalty {' and '.join(f'{x:.0f}' for x in PENALTIES)}). `mostly_shaded`: at least half of the walk is in shade.", "",
         md_table(walks[["destination", "hour", "sun_penalty", "residents_within_walk_share", "median_walk_m", "sun_share_shortest",
                         "sun_share_cool_route", "mostly_shaded_walk_share_shortest", "mostly_shaded_walk_share_cool_route",
                         "mean_detour_m", "mean_sun_m_saved"]]), "",
         "## Limitations", ""] + [f"- {x}" for x in summary["limitations"]]
    (REPORTS / "actions_report.md").write_text("\n".join(L), encoding="utf-8")
    log(f"report: {REPORTS / 'actions_report.md'}")


if __name__ == "__main__":
    main()
