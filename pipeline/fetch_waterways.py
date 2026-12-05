"""Fetch Tashkent's canals, rivers, streams and ariqs (irrigation ditches) from OpenStreetMap once.

    .venv/bin/python pipeline/fetch_waterways.py        # -> pipeline/sources/waterways.geojson

The ML pipeline computes the same distance-to-water layer (ml/uhi/s03_layers.py, `dist_water_m`) but keeps it in
ml/data/interim, which is not part of ml/outputs. Until it is exported there, the dashboard uses this file to tell
the tree planner how far each block is from water for irrigation. Only the city's bounding box is sent to the
Overpass API; the result is committed so that build_dashboard_data.py runs offline.
Data (c) OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "pipeline" / "sources" / "waterways.geojson"
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter"]
KINDS = ["river", "canal", "stream", "ditch", "drain"]


def main() -> None:
    w, s, e, n = json.loads((ROOT / "data" / "meta.json").read_text(encoding="utf-8"))["bounds"]
    pad = 0.02
    bbox = f"{s - pad},{w - pad},{n + pad},{e + pad}"
    query = f'[out:json][timeout:120];way["waterway"~"^({"|".join(KINDS)})$"]({bbox});out tags geom;'
    els, errors = None, []
    for url in OVERPASS:  # the public servers are often busy: try the next one
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": query}).encode(),
                                     headers={"User-Agent": "tashkent-heat-atlas/0.1 (hackathon dashboard)"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                els = json.load(r)["elements"]
            break
        except Exception as ex:  # noqa: BLE001
            errors.append(f"{url}: {ex}")
    if els is None:
        raise SystemExit("all Overpass servers failed:\n  " + "\n  ".join(errors))
    feats = []
    for el in els:
        g = el.get("geometry") or []
        if len(g) < 2:
            continue
        t = el.get("tags", {})
        feats.append({"type": "Feature", "properties": {"osm_id": f"way/{el['id']}", "waterway": t.get("waterway"),
                                                        "name": t.get("name:en") or t.get("name") or None},
                      "geometry": {"type": "LineString", "coordinates": [[round(p["lon"], 6), round(p["lat"], 6)] for p in g]}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"type": "FeatureCollection", "attribution": "(c) OpenStreetMap contributors, ODbL",
                               "query": query, "features": feats}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    by = {}
    for f in feats:
        by[f["properties"]["waterway"]] = by.get(f["properties"]["waterway"], 0) + 1
    print(f"{len(feats)} waterways {by} -> {OUT}")


if __name__ == "__main__":
    main()
