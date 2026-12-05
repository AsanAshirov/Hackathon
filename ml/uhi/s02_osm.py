"""Step 2 - OpenStreetMap: district boundaries and urban-form layers.

Source: Geofabrik Uzbekistan extract (.osm.pbf), parsed locally with QuackOSM.
The 12 districts are taken by OSM relation id because geoBoundaries / HDX COD-AB
(the boundary sets suggested in the brief) only hold 11 districts: they predate
Yangihayot district, created in November 2020.

Outputs
    outputs/vectors/districts.geojson   12 polygons, EPSG:4326
    outputs/vectors/city.geojson        their union
    data/interim/osm/<layer>.parquet    buildings, roads, water, green, industrial, sensitive, reference
"""
from __future__ import annotations

import warnings

import geopandas as gpd
import pandas as pd
import quackosm as qosm
from shapely.geometry import box

from . import config as C
from .validation_zones import REFERENCE_ZONES

PBF = C.RAW / "osm" / "uzbekistan-latest.osm.pbf"
OSM_DIR = C.INTERIM / "osm"

ROAD_CLASSES = [
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "living_street", "service", "motorway_link", "trunk_link", "primary_link", "secondary_link",
    "tertiary_link",
]

LAYERS = {
    "buildings": {"building": True},
    "roads": {"highway": ROAD_CLASSES},
    "water": {"natural": ["water"], "waterway": ["river", "canal", "stream", "riverbank", "drain"],
              "landuse": ["reservoir", "basin"]},
    "green": {"leisure": ["park", "garden", "nature_reserve"],
              "landuse": ["forest", "grass", "recreation_ground", "cemetery", "orchard", "meadow",
                          "village_green", "allotments", "vineyard"],
              "natural": ["wood", "scrub", "grassland"]},
    "industrial": {"landuse": ["industrial", "commercial", "retail", "railway", "construction",
                               "brownfield", "garages", "depot"],
                   "aeroway": ["aerodrome", "apron", "runway", "taxiway", "terminal"],
                   "amenity": ["marketplace", "parking"]},
    "sensitive": {"amenity": ["school", "kindergarten", "hospital", "clinic", "university", "college",
                              "nursing_home", "social_facility"],
                  "highway": ["bus_stop"], "leisure": ["playground"]},
}


def _bbox_geom():
    return box(*C.BBOX_LONLAT)


def extract_districts() -> gpd.GeoDataFrame:
    ids = [f"relation/{r}" for r in C.DISTRICT_RELATIONS]
    # Selection by id happens in pandas: QuackOSM's own id filter trips a DuckDB internal error here.
    gdf = qosm.convert_pbf_to_geodataframe(
        PBF, tags_filter={"boundary": "administrative"}, geometry_filter=_bbox_geom(),
        keep_all_tags=True, explode_tags=False, verbosity_mode="silent",
    )
    gdf = gdf.reset_index()
    gdf = gdf[gdf["feature_id"].isin(ids)].copy()
    gdf["osm_relation_id"] = gdf["feature_id"].str.split("/").str[1].astype(int)
    missing = set(C.DISTRICT_RELATIONS) - set(gdf["osm_relation_id"])
    if missing:
        raise RuntimeError(f"district relations missing from the PBF: {sorted(missing)}")
    gdf["name"] = gdf["osm_relation_id"].map(C.DISTRICT_RELATIONS)
    gdf["name_osm"] = gdf["tags"].map(lambda t: dict(t).get("name"))
    gdf["name_en_osm"] = gdf["tags"].map(lambda t: dict(t).get("name:en"))
    gdf["admin_level"] = gdf["tags"].map(lambda t: dict(t).get("admin_level"))
    gdf = gdf[["osm_relation_id", "name", "name_osm", "name_en_osm", "admin_level", "geometry"]]
    gdf = gdf.sort_values("name").reset_index(drop=True)
    gdf["district_id"] = range(1, len(gdf) + 1)
    gdf["area_km2"] = gdf.to_crs(C.CRS).area / 1e6
    return gdf


def extract_layer(name: str, tags: dict) -> gpd.GeoDataFrame:
    if name == "sensitive":  # keep names so that a school or a hospital can be listed by name
        gdf = qosm.convert_pbf_to_geodataframe(
            PBF, tags_filter=tags, geometry_filter=_bbox_geom(),
            keep_all_tags=True, explode_tags=False, verbosity_mode="silent",
        ).reset_index()
        t = gdf["tags"].map(dict)
        gdf["kind"] = t.map(lambda d: d.get("amenity") if d.get("amenity") in tags["amenity"]
                            else ("bus_stop" if d.get("highway") == "bus_stop" else d.get("leisure")))
        for col in ("name", "name:en", "name:ru", "name:uz"):
            gdf[col.replace(":", "_")] = t.map(lambda d, c=col: d.get(c))
        return gdf.drop(columns="tags")
    gdf = qosm.convert_pbf_to_geodataframe(
        PBF, tags_filter=tags, geometry_filter=_bbox_geom(),
        keep_all_tags=False, explode_tags=True, verbosity_mode="silent",
    )
    return gdf.reset_index()


def extract_reference() -> gpd.GeoDataFrame:
    broad = {k: True for k in ("aeroway", "landuse", "leisure", "amenity", "waterway", "natural",
                                 "shop", "man_made", "tourism", "boundary", "industrial", "place")}
    gdf = qosm.convert_pbf_to_geodataframe(
        PBF, tags_filter=broad, geometry_filter=_bbox_geom(),
        keep_all_tags=True, explode_tags=False, verbosity_mode="silent",
    ).reset_index()
    gdf["name"] = gdf["tags"].map(lambda t: dict(t).get("name"))
    gdf["waterway"] = gdf["tags"].map(lambda t: dict(t).get("waterway"))
    rows = []
    for z in REFERENCE_ZONES:
        if z["kind"] == "line":
            part = gdf[gdf["waterway"].isin(["river", "canal"]) & gdf["name"].isin(z["waterway_names"])]
        else:
            part = gdf[gdf["feature_id"].isin(z["osm_ids"])]
        if part.empty:
            warnings.warn(f"reference zone not found in PBF: {z['key']} {z['osm_ids']}")
            continue
        rows.append(dict(key=z["key"], name=z["name"], expected=z["expected"], kind=z["kind"],
                         osm_ids=",".join(z["osm_ids"] or sorted(part["feature_id"])), note=z.get("note", ""),
                         geometry=part.geometry.union_all()))
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def main() -> None:
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    vec = C.OUT / "vectors"
    vec.mkdir(parents=True, exist_ok=True)

    districts = extract_districts()
    districts.to_file(vec / "districts.geojson", driver="GeoJSON")
    city = gpd.GeoDataFrame({"name": ["Tashkent city (12 districts)"]},
                            geometry=[districts.geometry.union_all()], crs="EPSG:4326")
    city["area_km2"] = city.to_crs(C.CRS).area / 1e6
    city.to_file(vec / "city.geojson", driver="GeoJSON")
    print(f"districts: {len(districts)}  city area {city.area_km2.iloc[0]:.1f} km2")
    print(districts[["district_id", "name", "name_osm", "admin_level", "area_km2"]].to_string(index=False))

    for name, tags in LAYERS.items():
        gdf = extract_layer(name, tags)
        gdf.to_parquet(OSM_DIR / f"{name}.parquet")
        kinds = gdf.geometry.geom_type.value_counts().to_dict()
        print(f"{name}: {len(gdf)} features {kinds}")

    ref = extract_reference()
    ref.to_parquet(OSM_DIR / "reference.parquet")
    print(f"reference zones: {len(ref)} of {len(REFERENCE_ZONES)}")
    print(pd.DataFrame(ref.drop(columns='geometry'))[["key", "expected", "kind"]].to_string(index=False))


if __name__ == "__main__":
    main()
