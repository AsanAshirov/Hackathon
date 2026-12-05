"""Cool route between two points: the shortest walk and the walk with the least sun.

Uses the walking graph written by step 12b (`outputs/vectors/walk_graph.parquet`): street edges with their
length and the share of open ground in shade at 10:00, 13:00 and 16:00 on a clear 15 July.

    python -m uhi.route --from 41.3111,69.2797 --to 41.3265,69.2281 --hour 16
    python -m uhi.route --from 41.3111,69.2797 --to 41.3265,69.2281 --hour 13 --penalty 3 --out route.geojson

From Python (the graph is loaded once and cached):

    from uhi.route import route
    fc = route(41.3111, 69.2797, 41.3265, 69.2281, hour=16)   # GeoJSON FeatureCollection, WGS 84

The cool route minimises  length + penalty x metres in the sun.  With penalty 1 a metre in full sun counts as two
metres in shade. Shade is geometric and the graph is the OpenStreetMap street network (no paths through
courtyards), so the result is an indication, not navigation.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache

import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from . import config as C

GRAPH = C.OUT / "vectors" / "walk_graph.parquet"
HOURS = (10, 13, 16)
WALK_SPEED_M_MIN = 80.0
MAX_SNAP_M = 400.0


class Graph:
    def __init__(self) -> None:
        g = gpd.read_parquet(GRAPH)
        self.u, self.v = g["u"].to_numpy(), g["v"].to_numpy()
        self.length = g["length_m"].to_numpy("float64")
        self.shade = {h: g[f"shade_{h}"].to_numpy("float64") for h in HOURS}
        self.anomaly = g["anomaly_c"].to_numpy("float64")
        self.street = g["street"].to_numpy()
        self.geom = g.geometry.values
        self.n = int(max(self.u.max(), self.v.max())) + 1
        self.xy = np.zeros((self.n, 2))
        self.xy[self.u] = shapely.get_coordinates(shapely.get_point(self.geom, 0))
        self.xy[self.v] = shapely.get_coordinates(shapely.get_point(self.geom, -1))
        adj = sparse.coo_matrix((np.ones(len(self.u)), (self.u, self.v)), shape=(self.n, self.n))
        self.component = csgraph.connected_components(adj, directed=False)[1]
        self.tree = cKDTree(self.xy)
        self.to_utm = Transformer.from_crs(4326, C.CRS, always_xy=True)
        self.to_wgs = Transformer.from_crs(C.CRS, 4326, always_xy=True)

    def snap(self, lat: float, lon: float, component: int | None = None) -> tuple[int, float]:
        """Nearest graph node (optionally inside one connected part) and the distance to it in metres."""
        x, y = self.to_utm.transform(lon, lat)
        if component is None:
            d, i = self.tree.query([x, y])
            return int(i), float(d)
        idx = np.flatnonzero(self.component == component)
        d = np.hypot(self.xy[idx, 0] - x, self.xy[idx, 1] - y)
        return int(idx[d.argmin()]), float(d.min())

    def path(self, src: int, dst: int, cost: np.ndarray) -> np.ndarray | None:
        """Edge indices of the cheapest path from src to dst (None if they are not connected)."""
        lo, hi = np.minimum(self.u, self.v), np.maximum(self.u, self.v)
        order = np.argsort(cost, kind="stable")
        first = order[np.unique(lo[order] * self.n + hi[order], return_index=True)[1]]  # cheapest edge of each node pair
        m = sparse.coo_matrix((cost[first], (lo[first], hi[first])), shape=(self.n, self.n)).tocsr()
        dist, pred = csgraph.dijkstra(m, directed=False, indices=src, return_predecessors=True)
        if not np.isfinite(dist[dst]):
            return None
        lookup = dict(zip((lo[first] * self.n + hi[first]).tolist(), first.tolist()))
        edges, node = [], dst
        while node != src:
            prev = int(pred[node])
            edges.append(lookup[min(prev, node) * self.n + max(prev, node)])
            node = prev
        return np.array(edges[::-1], dtype=int)

    def feature(self, edges: np.ndarray, src: int, hour: int, kind: str) -> dict:
        coords, node = [], src
        for e in edges:  # orient every edge along the walk
            xy = shapely.get_coordinates(self.geom[e])
            if self.u[e] != node:
                xy = xy[::-1]
            node = self.v[e] if self.u[e] == node else self.u[e]
            coords.append(xy if not coords else xy[1:])
        xy = np.concatenate(coords) if coords else self.xy[[src]]
        lon, lat = self.to_wgs.transform(xy[:, 0], xy[:, 1])
        length = float(self.length[edges].sum())
        sun = float((self.length[edges] * (1 - self.shade[hour][edges])).sum())
        streets = [s for s in dict.fromkeys(self.street[edges].tolist()) if isinstance(s, str)]
        return dict(type="Feature", geometry=dict(type="LineString", coordinates=np.c_[lon, lat].round(6).tolist()),
                    properties=dict(route=kind, hour=f"{hour}:00", length_m=round(length), minutes=round(length / WALK_SPEED_M_MIN, 1),
                                    sun_m=round(sun), shade_m=round(length - sun), sun_share=round(sun / max(length, 1), 3),
                                    modelled_anomaly_c=round(float(np.average(self.anomaly[edges], weights=self.length[edges])), 2) if len(edges) else None,
                                    streets=streets[:12]))


@lru_cache(maxsize=1)
def graph() -> Graph:
    return Graph()


def route(lat1: float, lon1: float, lat2: float, lon2: float, hour: int = 16, penalty: float = 1.0) -> dict:
    """Shortest and coolest walk between two points as a GeoJSON FeatureCollection (WGS 84)."""
    if hour not in HOURS:
        raise ValueError(f"hour must be one of {HOURS}")
    g = graph()
    a, da = g.snap(lat1, lon1)
    b, db = g.snap(lat2, lon2)
    if g.component[a] != g.component[b]:  # one of the points sits on an isolated bit of the network
        main = int(np.bincount(g.component).argmax())
        a, da = g.snap(lat1, lon1, main)
        b, db = g.snap(lat2, lon2, main)
    if max(da, db) > MAX_SNAP_M:
        raise ValueError(f"no street within {MAX_SNAP_M:.0f} m of a point (the map covers Tashkent only)")
    short = g.path(a, b, g.length)
    cool = g.path(a, b, g.length + penalty * g.length * (1 - g.shade[hour]))
    f_short, f_cool = g.feature(short, a, hour, "shortest"), g.feature(cool, a, hour, "coolest")
    ps, pc = f_short["properties"], f_cool["properties"]
    return dict(type="FeatureCollection", features=[f_short, f_cool], properties=dict(
        hour=f"{hour}:00", shade_date="15 July, clear sky", sun_penalty=penalty,
        snapped_m=dict(start=round(da), end=round(db)), detour_m=pc["length_m"] - ps["length_m"],
        sun_m_saved=ps["sun_m"] - pc["sun_m"], note="Shade is geometric (sun position, building and tree heights); streets from OpenStreetMap."))


def main() -> None:
    ap = argparse.ArgumentParser(description="Shortest and coolest walk between two points in Tashkent")
    ap.add_argument("--from", dest="start", required=True, help="lat,lon")
    ap.add_argument("--to", dest="end", required=True, help="lat,lon")
    ap.add_argument("--hour", type=int, default=16, choices=HOURS)
    ap.add_argument("--penalty", type=float, default=1.0, help="extra cost of a metre in full sun, in metres (default 1)")
    ap.add_argument("--out", help="write the GeoJSON here instead of printing a summary")
    a = ap.parse_args()
    (lat1, lon1), (lat2, lon2) = ([float(x) for x in s.split(",")] for s in (a.start, a.end))
    fc = route(lat1, lon1, lat2, lon2, a.hour, a.penalty)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(fc, f)
    for ft in fc["features"]:
        p = ft["properties"]
        print(f"{p['route']:>8}: {p['length_m']:>5} m, {p['minutes']:>4} min, {p['sun_m']:>5} m in the sun ({p['sun_share']:.0%}), "
              f"modelled anomaly {p['modelled_anomaly_c']:+.1f} deg C | {', '.join(p['streets'][:5])}")
    print(json.dumps(fc["properties"], ensure_ascii=False))


if __name__ == "__main__":
    main()
