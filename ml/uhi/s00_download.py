"""Step 0 - download the ancillary open datasets (no account or key needed).

    OpenStreetMap  Geofabrik Uzbekistan extract (.osm.pbf, ~126 MB)                 ODbL 1.0
    GHSL R2023A    built height (AGBH 2018) and built surface (2025), tile R5_C24    CC BY 4.0 (JRC)
    WorldPop       R2025A 2026 constrained 100 m (comparison only)                   CC BY 4.0
    Meta / WRI     canopy height v2, 1 m, four tiles                                 see AWS registry entry
    Meteostat      hourly air temperature, WMO 38457 Tashkent                        CC BY-NC 4.0
    NOAA GHCN-D    daily station file UZM00038457                                    public domain

Landsat is fetched in step 1, WorldCover and the DEM as windows in step 3.
"""
from __future__ import annotations

import zipfile

import requests

from . import config as C

GHSL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
CHM = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm"
FILES = {
    "osm/uzbekistan-latest.osm.pbf": C.OSM_PBF_URL,
    "worldpop/uzb_pop_2026_CN_100m_R2025A_v1.tif":
        "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2026/UZB/v1/100m/constrained/"
        "uzb_pop_2026_CN_100m_R2025A_v1.tif",
    "ghsl/GHS_BUILT_H_AGBH_R5_C24.zip":
        f"{GHSL}/GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/"
        "GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0_R5_C24.zip",
    "ghsl/GHS_BUILT_S_E2025_R5_C24.zip":
        f"{GHSL}/GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2025_GLOBE_R2023A_54009_100/V1-0/tiles/"
        "GHS_BUILT_S_E2025_GLOBE_R2023A_54009_100_V1_0_R5_C24.zip",
    **{f"chm/{t}.tif": f"{CHM}/{t}.tif" for t in ("1213222320", "1213222321", "1213222322", "1213222323")},
    "weather/meteostat_hourly_38457.csv.gz": "https://bulk.meteostat.net/v2/hourly/38457.csv.gz",
    "weather/meteostat_hourly_38457_2026.csv.gz": "https://data.meteostat.net/hourly/2026/38457.csv.gz",
    "weather/ghcn_daily_UZM00038457.csv":
        "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/UZM00038457.csv",
}


def fetch(rel: str, url: str) -> None:
    out = C.RAW / rel
    if out.exists() and out.stat().st_size > 0:
        print(f"  have   {rel}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(out)
    print(f"  got    {rel}  ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    for rel, url in FILES.items():
        fetch(rel, url)
    for z in (C.RAW / "ghsl").glob("*.zip"):
        target = z.with_suffix("")
        if not target.exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)
            print(f"  unzip  {z.name}")


if __name__ == "__main__":
    main()
