"""Save an offline copy of the Light, Streets and Dark base maps for Tashkent, so the demo does not depend on the
venue's internet or on OpenFreeMap being reachable.

    .venv/bin/python pipeline/fetch_basemap.py          # -> data/basemap/ (about 1,200 files, ~60 MB)

What is saved: the OpenFreeMap vector tiles (OpenMapTiles schema, the same data the online styles use) for
Central Asia at zoom 0-7, the Tashkent region at 8-11 and the city with a margin at 12-14 (MapLibre over-zooms
14 for closer views); the Natural Earth shaded relief the styles use at small scales; the fonts and icons; and
the three styles rewritten to point at these files. The backend serves them at /basemap and answers tiles outside
the saved area with an empty tile. The dashboard uses this copy when it exists and the online maps otherwise.
Map data (c) OpenMapTiles (c) OpenStreetMap contributors; served by OpenFreeMap.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import math
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "basemap"
OFM = "https://tiles.openfreemap.org"
STYLES = {"light": "positron", "streets": "liberty", "dark": "dark"}
FONTS = ["Noto Sans Regular", "Noto Sans Bold", "Noto Sans Italic"]
# Latin, Latin extended (incl. the Uzbek oʻ / gʻ letters), Greek, Cyrillic and its supplement, Latin extended additional,
# punctuation, letter-like symbols (№), arrows and maths, Latin extended C/D, presentation forms
RANGES = [0, 256, 512, 768, 1024, 1280, 7680, 7936, 8192, 8448, 8704, 11264, 42752, 64256, 65024, 65280]
UA = {"User-Agent": "tashkent-heat-atlas/0.1 (hackathon dashboard; offline basemap)"}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        b = r.read()
    return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b


def tiles_in(box: tuple[float, float, float, float], z: int):
    w, s, e, n = box
    def xy(lon: float, lat: float):
        k = 2 ** z
        x = int((lon + 180) / 360 * k)
        y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * k)
        return min(max(x, 0), k - 1), min(max(y, 0), k - 1)
    (x0, y0), (x1, y1) = xy(w, n), xy(e, s)
    return [(z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]


def main() -> None:
    w, s, e, n = json.loads((ROOT / "data" / "meta.json").read_text(encoding="utf-8"))["bounds"]
    region = (55.0, 35.0, 80.0, 48.0)                    # Central Asia
    near = (w - 1.0, s - 0.6, e + 1.0, n + 0.6)          # Tashkent region
    city = (w - 0.08, s - 0.06, e + 0.08, n + 0.06)      # the city and a margin
    boxes = [(range(0, 8), region), (range(8, 12), near), (range(12, 15), city)]

    tj = json.loads(get(f"{OFM}/planet"))
    src = tj["tiles"][0]
    jobs = [(src.format(z=z, x=x, y=y), OUT / "tiles" / f"{z}/{x}/{y}.pbf") for zs, box in boxes for z in zs for z, x, y in tiles_in(box, z)]
    relief = json.loads(get(f"{OFM}/styles/positron"))["sources"]["ne2_shaded"]
    jobs += [(relief["tiles"][0].format(z=z, x=x, y=y), OUT / "ne2" / f"{z}/{x}/{y}.png") for z in range(0, relief.get("maxzoom", 6) + 1) for z, x, y in tiles_in(region, z)]
    jobs += [(f"{OFM}/fonts/{urllib.request.quote(f)}/{r}-{r + 255}.pbf", OUT / "fonts" / f / f"{r}-{r + 255}.pbf") for f in FONTS for r in RANGES]

    styles = {k: json.loads(get(f"{OFM}/styles/{v}")) for k, v in STYLES.items()}
    sprite = styles["light"]["sprite"]
    jobs += [(f"{sprite}{sfx}", OUT / "sprites" / f"ofm{sfx}") for sfx in (".json", ".png", "@2x.json", "@2x.png")]

    def fetch(job):
        url, path = job
        if path.exists() and path.stat().st_size:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        b = get(url)
        path.write_bytes(b)
        return len(b)
    with cf.ThreadPoolExecutor(6) as ex:  # a few at a time: OpenFreeMap is a free service
        total = sum(ex.map(fetch, jobs))

    # styles pointing at the saved files; "{origin}" is replaced by the page's origin in the browser
    for k, st in styles.items():
        st["sources"]["openmaptiles"] = {"type": "vector", "tiles": ["{origin}/basemap/tiles/{z}/{x}/{y}.pbf"], "minzoom": 0, "maxzoom": 14,
                                         "attribution": tj.get("attribution", "© OpenMapTiles © OpenStreetMap contributors")}
        if "ne2_shaded" in st["sources"]:
            st["sources"]["ne2_shaded"]["tiles"] = ["{origin}/basemap/ne2/{z}/{x}/{y}.png"]
        st["glyphs"] = "{origin}/basemap/fonts/{fontstack}/{range}.pbf"
        st["sprite"] = "{origin}/basemap/sprites/ofm"
        (OUT / "styles").mkdir(parents=True, exist_ok=True)
        (OUT / "styles" / f"{k}.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    index = {"source": src, "boxes": {f"{min(zs)}-{max(zs)}": box for zs, box in boxes}, "styles": list(styles),
             "fonts": FONTS, "attribution": "© OpenMapTiles © OpenStreetMap contributors, via OpenFreeMap"}
    (OUT / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{len(jobs)} files ({total / 1e6:.1f} MB downloaded now), {size / 1e6:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
