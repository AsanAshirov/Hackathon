"""Mapbox Vector Tiles written from scratch (specification 2.1), no extra dependency.

A static pyramid `{z}/{x}/{y}.pbf` that MapLibre, Mapbox GL, deck.gl and OpenLayers read directly from any
static file server. Tiles are not gzipped. Geometry is clipped to the tile plus a small buffer and rounded
to the 4096-unit tile lattice (about 0.45 m at zoom 14 in Tashkent).

Only what this project needs is implemented: polygons and lines, string / number / boolean properties.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

EXTENT = 4096
BUFFER = 64
POLYGON, LINE = 3, 2


# ----------------------------------------------------------------------------- protobuf primitives
def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def zigzag(n: int) -> int:
    return (n << 1) ^ (n >> 63)


def field(number: int, wire_type: int, payload: bytes) -> bytes:
    head = varint((number << 3) | wire_type)
    return head + (varint(len(payload)) if wire_type == 2 else b"") + payload


def encode_value(v) -> bytes:
    if isinstance(v, (bool, np.bool_)):
        return field(7, 0, varint(int(v)))
    if isinstance(v, (int, np.integer)):
        return field(5, 0, varint(int(v))) if v >= 0 else field(6, 0, varint(zigzag(int(v))))
    if isinstance(v, (float, np.floating)):  # double: a float32 reads back in JavaScript as 0.8999999761581421
        return field(3, 1, struct.pack("<d", float(v)))
    return field(1, 2, str(v).encode("utf-8"))


# ----------------------------------------------------------------------------- geometry
def signed_area(ring: np.ndarray) -> float:
    """Surveyor's formula; positive = clockwise on screen, because tile y points down."""
    x, y = ring[:, 0].astype("int64"), ring[:, 1].astype("int64")
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2


def _path(points: np.ndarray, cursor: tuple[int, int], close: bool) -> tuple[list[int], tuple[int, int]]:
    d = np.diff(np.vstack([cursor, points]), axis=0)
    cmds = [(1 & 7) | (1 << 3), zigzag(int(d[0, 0])), zigzag(int(d[0, 1])), (2 & 7) | ((len(points) - 1) << 3)]
    for dx, dy in d[1:]:
        cmds += [zigzag(int(dx)), zigzag(int(dy))]
    if close:
        cmds.append((7 & 7) | (1 << 3))
    return cmds, (int(points[-1, 0]), int(points[-1, 1]))


def _dedupe(pts: np.ndarray) -> np.ndarray:
    keep = np.ones(len(pts), bool)
    keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    return pts[keep]


def encode_geometry(geom, origin: tuple[float, float], want: int = POLYGON) -> tuple[int, list[int]] | None:
    """Tile-local integer command stream for one (multi)polygon or (multi)line in world tile units.

    `want` is the layer's geometry type; parts of any other type (clipping debris) are ignored.
    """
    cmds: list[int] = []
    cursor = (0, 0)
    kind = None
    for part in shapely.get_parts(geom):
        t = shapely.get_type_id(part)
        if t == 3 and want == POLYGON:
            rings = [part.exterior, *part.interiors]
            for i, ring in enumerate(rings):
                pts = _dedupe(np.rint(shapely.get_coordinates(ring) - origin).astype("int64")[:-1])
                if len(pts) >= 2 and np.all(pts[0] == pts[-1]):
                    pts = pts[:-1]
                area = signed_area(pts) if len(pts) >= 3 else 0.0
                if area == 0:
                    if i == 0:
                        break  # degenerate exterior: drop the whole polygon
                    continue
                if (area > 0) != (i == 0):  # exterior rings positive, holes negative
                    pts = pts[::-1]
                c, cursor = _path(pts, cursor, close=True)
                cmds += c
                kind = POLYGON
        elif t == 1 and want == LINE:
            pts = _dedupe(np.rint(shapely.get_coordinates(part) - origin).astype("int64"))
            if len(pts) >= 2:
                c, cursor = _path(pts, cursor, close=False)
                cmds += c
                kind = LINE
    return (kind, cmds) if kind else None


def encode_layer(name: str, geoms, props: list[dict], origin: tuple[float, float], want: int = POLYGON) -> bytes | None:
    keys: dict[str, int] = {}
    values: dict[bytes, int] = {}
    feats = []
    for geom, p in zip(geoms, props):
        enc = encode_geometry(geom, origin, want)
        if enc is None:
            continue
        tags = []
        for k, v in p.items():
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            ev = encode_value(v)
            tags += [keys.setdefault(k, len(keys)), values.setdefault(ev, len(values))]
        feats.append(field(2, 2, b"".join(varint(t) for t in tags)) + field(3, 0, varint(enc[0]))
                     + field(4, 2, b"".join(varint(c) for c in enc[1])))
    if not feats:
        return None
    body = field(15, 0, varint(2)) + field(1, 2, name.encode())
    body += b"".join(field(2, 2, f) for f in feats)
    body += b"".join(field(3, 2, k.encode()) for k in keys)
    body += b"".join(field(4, 2, v) for v in values)
    body += field(5, 0, varint(EXTENT))
    return field(3, 2, body)


# ----------------------------------------------------------------------------- pyramid
def to_world(geoms: np.ndarray, z: int) -> np.ndarray:
    """EPSG:4326 geometries -> Web-Mercator tile units of zoom z (one tile = EXTENT units, y down)."""
    n = (2 ** z) * EXTENT

    def f(c: np.ndarray) -> np.ndarray:
        x = (c[:, 0] + 180.0) / 360.0 * n
        y = (1.0 - np.arcsinh(np.tan(np.radians(c[:, 1]))) / np.pi) / 2.0 * n
        return np.column_stack([x, y])

    return shapely.transform(geoms, f)


def tile_of(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    return (int((lon + 180.0) / 360.0 * n),
            int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n))


def write_tiles(out_dir: Path, layers: dict[str, dict], zooms: tuple[int, ...]) -> dict:
    """layers = {name: {"gdf": GeoDataFrame in EPSG:4326, "kind": POLYGON or LINE, "keep": {zoom: mask} (optional)}}.

    Every non-geometry column becomes a feature property. Returns counts for the metadata file.
    """
    stats = {"tiles": 0, "bytes": 0, "features": {}}
    for z in zooms:
        per_tile: dict[tuple[int, int], dict[str, tuple]] = {}
        for name, spec in layers.items():
            gdf: gpd.GeoDataFrame = spec["gdf"]
            keep = spec.get("keep", {}).get(z)
            if keep is not None:
                gdf = gdf[keep]
            if gdf.empty:
                continue
            world = to_world(gdf.geometry.values, z)
            props = gdf.drop(columns=gdf.geometry.name).to_dict("records")
            b = shapely.bounds(world)
            tx0, ty0 = np.floor((b[:, 0] - BUFFER) / EXTENT).astype(int), np.floor((b[:, 1] - BUFFER) / EXTENT).astype(int)
            tx1, ty1 = np.floor((b[:, 2] + BUFFER) / EXTENT).astype(int), np.floor((b[:, 3] + BUFFER) / EXTENT).astype(int)
            single = (tx0 == tx1) & (ty0 == ty1)
            members: dict[tuple[int, int], list[int]] = {}
            for key, idx in pd.Series(np.flatnonzero(single)).groupby([tx0[single], ty0[single]]):
                members[key] = idx.tolist()
            for i in np.flatnonzero(~single):
                for tx in range(tx0[i], tx1[i] + 1):
                    for ty in range(ty0[i], ty1[i] + 1):
                        members.setdefault((tx, ty), []).append(int(i))
            for key, idx in members.items():
                per_tile.setdefault(key, {})[name] = (world, props, idx, single, spec.get("kind", POLYGON))
            stats["features"].setdefault(name, {})[z] = int(len(gdf))
        for (tx, ty), content in per_tile.items():
            x0, y0 = tx * EXTENT, ty * EXTENT
            blob = b""
            for name, (world, props, idx, single, want) in content.items():
                idx = np.asarray(idx)
                g = world[idx]
                cross = ~single[idx]
                if cross.any():
                    g = g.copy()
                    g[cross] = shapely.clip_by_rect(g[cross], x0 - BUFFER, y0 - BUFFER, x0 + EXTENT + BUFFER, y0 + EXTENT + BUFFER)
                layer = encode_layer(name, g, [props[i] for i in idx], (x0, y0), want)
                if layer:
                    blob += layer
            if blob:
                path = out_dir / str(z) / str(tx) / f"{ty}.pbf"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
                stats["tiles"] += 1
                stats["bytes"] += len(blob)
    return stats


# ----------------------------------------------------------------------------- reader (for tests and checks)
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _fields(buf: bytes):
    pos = 0
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _read_varint(buf, pos)
        elif wire == 2:
            size, pos = _read_varint(buf, pos)
            value, pos = buf[pos:pos + size], pos + size
        elif wire == 5:
            value, pos = buf[pos:pos + 4], pos + 4
        elif wire == 1:
            value, pos = buf[pos:pos + 8], pos + 8
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield number, wire, value


def _packed(buf: bytes) -> list[int]:
    out, pos = [], 0
    while pos < len(buf):
        v, pos = _read_varint(buf, pos)
        out.append(v)
    return out


def decode_tile(blob: bytes) -> dict[str, list[dict]]:
    """{layer: [{"type": 2|3, "properties": {...}, "rings": [[(x, y), ...], ...]}]} in tile units."""
    out: dict[str, list[dict]] = {}
    for number, _, layer in _fields(blob):
        if number != 3:
            continue
        name, keys, values, feats = "", [], [], []
        for n, wire, v in _fields(layer):
            if n == 1:
                name = v.decode()
            elif n == 2:
                feats.append(v)
            elif n == 3:
                keys.append(v.decode())
            elif n == 4:
                (vn, vw, vv), = list(_fields(v))
                values.append(vv.decode() if vn == 1 else struct.unpack("<f", vv)[0] if vn == 2
                              else struct.unpack("<d", vv)[0] if vn == 3 else bool(vv) if vn == 7
                              else (vv >> 1) ^ -(vv & 1) if vn == 6 else vv)
        decoded = []
        for f in feats:
            tags, kind, geom = [], 0, []
            for n, wire, v in _fields(f):
                if n == 2:
                    tags = _packed(v)
                elif n == 3:
                    kind = v
                elif n == 4:
                    geom = _packed(v)
            rings, x, y, i = [], 0, 0, 0
            while i < len(geom):
                cmd, count = geom[i] & 7, geom[i] >> 3
                i += 1
                if cmd == 7:
                    continue
                for _ in range(count):
                    x += (geom[i] >> 1) ^ -(geom[i] & 1)
                    y += (geom[i + 1] >> 1) ^ -(geom[i + 1] & 1)
                    i += 2
                    if cmd == 1:
                        rings.append([])
                    rings[-1].append((x, y))
            decoded.append(dict(type=kind, rings=rings,
                                properties={keys[tags[j]]: values[tags[j + 1]] for j in range(0, len(tags), 2)}))
        out[name] = decoded
    return out
