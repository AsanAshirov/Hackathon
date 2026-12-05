"""Central configuration: study area, grid, scene roles, paths, OSM identifiers.

Everything that another script needs to agree on lives here, so a number is
defined exactly once.
"""
from __future__ import annotations

from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
DATA = ML_DIR / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
OUT = ML_DIR / "outputs"

# --- Study area -----------------------------------------------------------
# lon/lat rectangle that contains all 12 districts of Tashkent city plus a
# margin (southern industrial zone, eastern Yangi O'zbekiston park).
BBOX_LONLAT = (69.10, 41.15, 69.50, 41.45)
CRS = "EPSG:32642"  # WGS 84 / UTM zone 42N - native CRS of Landsat path 154 row 031
PIXEL = 30.0  # m, Landsat Level-2 grid (thermal band is 100 m native, resampled by USGS)

# --- Landsat Collection 2 Level-2 ----------------------------------------
STAC_API = "https://planetarycomputer.microsoft.com/api/stac/v1"
SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
COLLECTION = "landsat-c2-l2"
WRS_PATH, WRS_ROW = 154, 31

# Planetary Computer asset key -> USGS band name
ASSETS = {
    "lwir11": "ST_B10",
    "qa_pixel": "QA_PIXEL",
    "qa": "ST_QA",
    "red": "SR_B4",
    "nir08": "SR_B5",
    "swir16": "SR_B6",
    "swir22": "SR_B7",
    "green": "SR_B3",
    "blue": "SR_B2",
    "emis": "ST_EMIS",
    "cdist": "ST_CDIST",
}

REQUIRED_ASSETS = {"lwir11", "qa_pixel", "red", "nir08", "swir16", "swir22", "green", "blue"}

# USGS scale factors (Landsat 8-9 C2 L2 Science Product Guide, LSDS-1619)
ST_SCALE, ST_OFFSET = 0.00341802, 149.0  # Kelvin
SR_SCALE, SR_OFFSET = 0.0000275, -0.2
ST_QA_SCALE = 0.01  # Kelvin
EMIS_SCALE = 0.0001
CDIST_SCALE = 0.01  # km

# QA_PIXEL bits 0-5: fill, dilated cloud, cirrus, cloud, cloud shadow, snow
QA_BAD_BITS = 0b111111
QA_WATER_BIT = 1 << 7

# --- Hotspot rule ---------------------------------------------------------
Z_HOT = 1.0  # per-scene robust z-score threshold for "hot"
Z_VERY_HOT = 2.0
Z_COOL = -1.0
PERSIST_FREQ = 0.75  # hot in >= 75 % of clear observations
PERSIST_MIN_OBS = 5
MIN_PATCH_PX = 11  # ~1 ha at 30 m (11 * 900 m2 = 0.99 ha)

# --- Analysis grid --------------------------------------------------------
GRID_FACTOR = 3  # 3 x 3 Landsat pixels = 90 m analysis cell (close to native TIRS 100 m)
PRIORITY_FACTOR = 10  # 300 m priority cell

# --- Districts: OpenStreetMap relation ids (admin_level=6) ----------------
# geoBoundaries / HDX COD-AB list only 11 districts (no Yangihayot, created 2020).
DISTRICT_RELATIONS = {
    1751444: "Yashnobod",
    2434059: "Uchtepa",
    2439529: "Shayxontohur",
    2441651: "Olmazor",
    2441810: "Chilonzor",
    2443769: "Yakkasaroy",
    2447546: "Sergeli",
    2447560: "Bektemir",
    2447634: "Mirobod",
    2448072: "Yunusobod",
    5620904: "Mirzo Ulug'bek",
    12030887: "Yangihayot",
}

# Resident population by district on 1 January 2025 (Statistics Agency of Uzbekistan,
# as tabulated by citypopulation.de/en/uzbekistan/admin/UZ26__toshkent_shahri/). Total 3,112,748.
DISTRICT_POPULATION_2025 = {
    "Bektemir": 65_514, "Chilonzor": 276_680, "Mirobod": 154_172, "Mirzo Ulug'bek": 337_090,
    "Olmazor": 412_011, "Sergeli": 173_156, "Shayxontohur": 369_635, "Uchtepa": 301_653,
    "Yakkasaroy": 139_687, "Yangihayot": 188_221, "Yashnobod": 309_730, "Yunusobod": 385_199,
}

OSM_PBF_URL = "https://download.geofabrik.de/asia/uzbekistan-latest.osm.pbf"
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_N39E069_Map.tif"
)
WORLDCOVER_CLASSES = {
    10: "tree_cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built_up",
    60: "bare_sparse",
    70: "snow_ice",
    80: "water",
    90: "herbaceous_wetland",
    95: "mangroves",
    100: "moss_lichen",
}
