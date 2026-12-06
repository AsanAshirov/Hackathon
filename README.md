# Centrum Heat: Tashkent urban heat map

Uzspace Hackathon, Challenge 3 - Urban Heat Islands: an urban overheating map.

Where does Tashkent overheat, is it the same place every summer, what is it made of, who lives
there, and where would cooling help most people? The answer is built from open satellite data with
a reproducible pipeline (`ml/`), checked on scenes the method has never seen, and delivered as an
interactive map, Centrum Heat (`backend/` + `frontend/`).

![LST, anomaly, persistent hotspots and priority](ml/outputs/figures/maps_overview.png)

## Findings

- **Persistent hotspots cover 5.1 % of the city** (22.1 km2 in 233 patches). They are on average
  4.9 deg C hotter than the city median and 13 deg C hotter than tree-covered reference areas at the
  time of the Landsat overpass (about 11:04). About 66,000 people live inside them.
- **They are stable.** On two scenes held out from the analysis, 92.5 % and 91.6 % of hotspot pixels
  are hot again, nine times the rate expected by chance. Any other scene can be checked with one
  command.
- **All 14 reference zones of the brief behave as expected** on every date: airport, industrial
  zones and wholesale markets hot (+1.8 to +6.3 deg C), parks and canal corridors cool (-3.6 to
  -9.8 deg C). The single exception out of 154 zone-date pairs is Yangi O'zbekiston Park in July
  2021, when it was a construction site.
- **Bare ground and missing vegetation, not buildings as such, are what the hot places have in
  common.** In a model validated on parts of the city it has not seen (R2 0.83-0.87), bare soil and
  albedo account for 39 % of the explained contrast, vegetation for 32 %, built-up density for 14 %.
  Residential blocks with at least 30 % tree canopy are 5.2 deg C cooler than blocks of the same
  building density with less than 10 %.
- **The hottest places are not where cooling helps most people.** The airfield is the largest
  hotspot and has no residents. A people-weighted priority index points to dense, tree-poor
  neighbourhoods in Shayxontohur, Uchtepa and Olmazor; 121 cells of 300 m stay in the top decile
  whatever weights are chosen.
- **Since 2013 the city has lost green cover and gained heat at its edges.** City-mean NDVI fell
  from 0.31 to 0.25. 5.5 km2 of new hotspots emerged, mostly on former farmland; Yangihayot warmed
  by 2.0 deg C per decade relative to unchanged land. The 104-hectare Yangi O'zbekiston Park went
  from +2.7 deg C during construction to -5.3 deg C since.
- **A second, independent sensor sees the same city by day, and a different one at night.** On the
  same day MODIS (1 km) agrees with Landsat on where it is hot almost as well as two MODIS
  instruments agree with each other (pattern correlation 0.74 against 0.86). By 03:00 the map has
  changed: bare ground has cooled, the dense centre (Yakkasaroy, Mirobod, Chilonzor) is the warmest
  part of the city, and 40 % of the hotspot area is still warm - the airfield, sealed yards and
  industrial roofs. The night pattern is unrelated to the late-morning one (rank correlation -0.14).
- **Below the Landsat pixel: streets.** A 10 m map of the space between buildings is modelled from
  Sentinel-2, 1 m tree heights, building footprints and shadows, and tied to the Landsat measurement.
  Tested where Landsat knows the answer, it recovers 40 % of the sub-pixel variation in districts it
  has not seen (interpolation: 0; the common machine-learning recipe: -0.3 %, tried and rejected).
  31 % of the city's 7,670 km of streets have less than 10 % shade, and 348 km are both hot and
  unshaded. Streets with more than 50 % tree canopy over them are 6 deg C cooler in the Landsat
  measurement than streets with less than 5 %.

![Change since 2013](ml/outputs/figures/change_since_2013.png)

![Four times of day](ml/outputs/figures/day_and_night.png)

![Street level](ml/outputs/figures/street_level.png)

## Required deliverables

| # | Deliverable | Where |
|---|---|---|
| 1 | Interactive map | web application: `backend/` + `frontend/` (see [Run](#run)) |
| 2 | LST map in deg C with a QA_PIXEL cloud mask | `ml/outputs/rasters/lst_c_<date>.tif`, 11 dates; [`s04_hotspots.py`](ml/uhi/s04_hotspots.py), [`scene.py`](ml/uhi/scene.py); in the map: "Surface temp." with the date bar |
| 3 | Hotspot layer with a justified rule | `ml/outputs/vectors/hotspots.geojson`; rule and justification in [methodology, section 4](docs/methodology.md#4-hotspot-rule); in the map: black outlines, "Inspect hotspots" |
| 4 | District statistics | `ml/outputs/tables/district_stats.csv`, `ml/outputs/vectors/districts_stats.geojson` (12 districts); in the map: "Districts" tab |
| 5 | At least three urban factors against LST | 24 factors: `ml/outputs/tables/factor_correlations.csv`; in the map: "Drivers" tab |
| 6 | Quantitative relationship analysis | correlation, OLS and LightGBM + SHAP under three validation schemes: `model_cv.csv`, `shap_group_contribution.csv` |
| 7 | Priority ranking map | `ml/outputs/vectors/priority_grid.geojson`, `priority_ranked.csv`; in the map: "Priority" tab |
| 8 | Reproducible code and methodology | [`ml/`](ml/README.md), [`docs/methodology.md`](docs/methodology.md) |
| 9 | Hotspot stability across dates | hold-out scenes, leave-one-date-out, pairwise Jaccard: [validation report](ml/outputs/reports/validation_report.md); in the map: "Validation" tab |

Beyond the brief:

| Addition | Where |
|---|---|
| A second sensor (MODIS): cross-check of the Landsat map, afternoon and night patterns | [`modis_report.md`](ml/outputs/reports/modis_report.md) |
| Street level: 10 m modelled heat, shade at three hours, 7,700 km of streets ranked for shade, 257,000 buildings in 3-D as vector tiles | [`street_level_report.md`](ml/outputs/reports/street_level_report.md), [`docs/street_level_preview.html`](docs/street_level_preview.html) |
| Change since 2013: trends, emerging and faded hotspots, a park before and after | [`trend_report.md`](ml/outputs/reports/trend_report.md) |
| What-if scenarios for tree canopy; schools and hospitals ranked by heat; an uncertainty layer | `scenario_canopy.csv`, `sensitive_sites.geojson`, `anomaly_sd_c` |
| One-command check of any unseen Landsat scene | `python -m uhi.score_scene` |
| From a 67-paper literature review: metal-roof emissivity check, cool roofs vs trees, heat vulnerability and the 3-30-300 rule, sky view factor experiment, Tashkent studies reproduced | [`research_additions.md`](ml/outputs/reports/research_additions.md), methodology section 15 |
| From a second review of 45 papers: a cooling card for every park (which cool, how far, why), heatwave refuges ranked by shade, green space per resident against the national norm | [`parks_and_green_norm.md`](ml/outputs/reports/parks_and_green_norm.md), methodology section 16 |

## Team

<!-- TODO (team): names and roles -->

| Member | Role |
|---|---|
| _to be filled_ | Data and ML: datasets, processing, hotspot method, modelling, validation |
| _to be filled_ | Backend and frontend: interactive map, presentation |

## Repository

```
ml/          data and ML pipeline, tests, and all results in ml/outputs/          -> ml/README.md
pipeline/    build_dashboard_data.py: ml/outputs/ -> data/ (the only bridge between the two halves)
data/        what the map reads (DATA_CONTRACT.md); generated, never edited by hand
backend/     FastAPI: serves data/, pixel and polygon queries on the 30 m rasters, what-if
frontend/    React 19 + Vite + Tailwind 4 + MapLibre 5 (react-map-gl 8) + Recharts 3
tests/       checks that data/ and the API say what ml/outputs/ says
docs/        methodology.md, data_contract.md (what each file of ml/outputs/ contains)
```

How the two halves meet: the ML pipeline writes `ml/outputs/`; `pipeline/build_dashboard_data.py`
reshapes those files into `data/` without computing anything new; the API and the frontend read
only `data/`. No number shown in the map is typed in or modelled by the web application.

## Run

Python 3.12 and Node 20+.

```bash
# one-time
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
#   (without uv: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt;
#    Windows: .venv\Scripts\python -m pip install -r requirements.txt)
cd frontend && npm install && cd ..
# frontend/public/data is a symlink to ../../data; on Windows recreate it or copy data/ there

# data for the map, from the committed ML results (about 10 s; repeat whenever ml/outputs/ changes)
.venv/bin/python pipeline/build_dashboard_data.py
.venv/bin/python -m pytest tests -q

# optional, once: offline copy of the Light / Streets / Dark maps for Tashkent (~65 MB in data/basemap, not committed),
# so the demo works without internet; without it the dashboard uses the online maps
.venv/bin/python pipeline/fetch_basemap.py

# demo: one process serves the API and the built frontend
cd frontend && npm run build && cd ..
.venv/bin/uvicorn backend.app.main:app --port 8010          # http://localhost:8010

# development: API + hot-reloading frontend
.venv/bin/uvicorn backend.app.main:app --reload --port 8010
cd frontend && npm run dev                                  # http://localhost:5173  (/api proxied to :8010)
```

If the API is down the frontend falls back to the static files in `data/` (footer shows "Static
mode"): everything works except the 30 m pixel statistics of drawn areas. After rebuilding `data/`
while the API runs: `curl -X POST localhost:8010/api/reload`.

The ML pipeline itself (only needed to recompute the results, which are committed):

```bash
cd ml
pip install -r requirements.txt       # its own, larger dependency list
python -m pytest                      # checks formulas, masks, statistics and the delivered outputs
python -m uhi.pipeline --to 9         # the required deliverables (~25 min, ~0.7 GB of downloads)
python -m uhi.pipeline                # everything: + archive since 2013, MODIS, street level (~2 h, ~3 GB)

python -m uhi.score_scene --item LC09_L2SP_154031_20260805_02_T1   # temporal check on an unseen scene
python -m uhi.query 69.2812 41.2579                                # everything known about a point
```

No accounts or API keys are needed.

## The map

- **Views:** Surface temp. (300 m cells or the 30 m raster), Anomaly, Vegetation, Persistence, Priority, plus 3D
  (cells extruded by LST). One fixed colour scale (IPCC AR6 `temp_seq`, 30-60 deg C) for all 11 dates.
- **Date bar:** 11 scenes 2021-2026, grouped by year; the two hold-out scenes are marked.
- **Swipe:** each side has its own basemap, layer and date. Presets: Imagery ⇆ Heat, Heat 2021 ⇆ 2026,
  Imagery 2018 ⇆ 2025 (Sentinel-2 annual mosaics), Heat ⇆ Vegetation, Imagery ⇆ Persistence.
- **Districts:** ranking, share of territory in hotspots, per-date profile, what-if for more tree canopy.
- **Hotspot inspector:** the 233 patches in the pipeline's hazard order (area × excess over the city median),
  people in the zone, surface type, recommended measure, `hotspots_review_queue.csv` export.
- **Area comparison:** rectangle, polygon or district as area A and B: 30 m pixel statistics per date
  (`POST /api/area`), factors, priority mix, before/after relative to the city, what-if, CSV export.
- **What-if:** tree canopy +5 / +10 / +20 percentage points as re-predicted by the pipeline's model
  (`ml/uhi/s08_scenarios.py`), interpolated in between; districts also show the spread of the five
  spatial-fold models and the number of trees. Always labelled "model-implied association".
- **Basemaps:** Light, Streets, Dark (OpenFreeMap), Satellite (Esri World Imagery), Sentinel-2 cloudless
  (EOX, CC BY-NC-SA - fine for a non-commercial demo).

Not in the map yet (the results exist in `ml/outputs/`, the overlays in `ml/outputs/web/` share the
extent of the LST rasters): change since 2013, schools and hospitals ranked by heat, SHAP maps per
factor group, uncertainty layers.

## Method in brief

| Step | Method |
|---|---|
| Data | Landsat 8/9 Collection 2 Level-2, path 154 / row 031; 11 clear summer scenes 2021-2026 for the map, 87 scenes 2013-2026 for change; OpenStreetMap, ESA WorldCover, GHSL, Meta/WRI canopy height, Copernicus DEM, official district population |
| LST | `ST_B10 * 0.00341802 + 149.0 - 273.15`; pixels kept only if QA_PIXEL bits 0-5 are zero |
| Hotspots | robust z-score within each scene (median, MAD) >= 1 on >= 75 % of clear dates, patches >= 1 ha |
| Factors | 51 features on 90 m cells: spectral indices, canopy, buildings, roads, land use, water, terrain, each also as 150-500 m neighbourhood means |
| Model | LightGBM + TreeSHAP; random, 3 km spatial-block and leave-one-district-out validation |
| Priority | geometric mean of heat, population exposure and green gap on a 300 m grid; 1,000 random weightings |
| Change | re-referencing to spectrally unchanged land, Theil-Sen trend, Mann-Kendall test, false discovery rate 5 % |
| Second sensor | MODIS MOD11A1 / MYD11A1 daily LST, 1,053 tiles; same-day comparison with Landsat; composites at the four overpass times actually flown |
| Street level | Landsat interpolated from 90 m plus a linear mixing model of the detail on 10 m predictors (Sentinel-2, 1 m canopy heights, buildings, shadow), forced to reproduce Landsat at 90 m; shade from a 2.5 m surface model |

Full description, data licences and justification: [`docs/methodology.md`](docs/methodology.md).

![Validation schemes and factor groups](ml/outputs/figures/model_validation_shap.png)

## Validation

| Organisers' stage | Result |
|---|---|
| Technical: scale factor and cloud mask | DN 44947 -> 302.63 K -> 29.48 deg C; no value outside 15-70 deg C; QA_PIXEL inventory in the report |
| Spatial: reference zones | 14 of 14 zones as expected |
| Temporal: unseen scenes | 92.5 % and 91.6 % of hotspot pixels hot again; district rank correlation 0.92 and 0.97 |
| Expert: published numbers | district ranking agrees with published 2024-2026 medians, Spearman 0.83-0.90 |
| Added: a second sensor | MODIS on the same day: pattern correlation 0.74 (two MODIS instruments with each other: 0.86) |
| Added: street level | 10 m sharpening tested at 270 m -> 90 m on districts left out of the fit: 40 % of the sub-cell variance recovered (25-51 %); the 10 m map averaged back to 90 m matches Landsat within 0.01 deg C |

Details: [`ml/outputs/reports/validation_report.md`](ml/outputs/reports/validation_report.md).
The web application has its own check that it repeats these numbers faithfully: `tests/`.

## Limitations

- This is **surface** temperature at about **11:04 local time**, not air temperature. The afternoon
  and the night, which matters most for health, are covered only by MODIS at 1 km: neighbourhoods,
  not blocks. The hotspot and priority maps are daytime maps.
- The thermal band is acquired at 100 m; objects smaller than about 1 ha cannot be separated. The
  10 m street-level map is **modelled**, not measured; its contrasts are understated by design.
- Only 10 % of buildings have a height in OpenStreetMap; building shadows are approximate.
- Metal roofs are reported too cold by the satellite product. Large roofs are flagged; part of the
  apparent cooling of industrial areas since 2013 may be this artefact.
- Factor contributions and the tree-canopy scenarios are associations found across the city, not
  measured effects of planting. The scenario numbers are an upper bound.
- Random cross-validation overstates model skill (0.93 against 0.83-0.87 on unseen areas), and the
  model's errors are spatially clustered.
- Population is modelled from official district totals and building volume. WorldPop was rejected
  because its district totals are off by a factor of 0.3 to 3.7.
- The priority index is a screening tool for where to look first.

The complete list is in [methodology, section 13](docs/methodology.md#13-limitations).

## Disclosure of AI-assisted components

<!-- TODO (team): review this section so that it states exactly what happened -->

| Component | AI assistance |
|---|---|
| Literature and data-source survey before implementation | AI-assisted search and summarising (Claude, Anthropic); sources are cited in the methodology |
| Pipeline code in `ml/uhi/`, tests in `ml/tests/` | written with an AI coding assistant (Claude Code, Anthropic) under the direction of the team |
| `docs/`, this README and the reports in `ml/outputs/reports/` | drafted with the same assistant. The reports are written by the code; the numbers quoted in `docs/` and here are copied from those outputs |
| Analytical results | computed by the code in this repository from open data; no AI model is involved in producing any map or number |
| Web application (`backend/`, `frontend/`, `pipeline/`, `tests/`) | _to be filled by the team_ |

No third-party code was copied. Open data and libraries are listed with their licences in
[methodology, sections 2 and 14](docs/methodology.md#2-data).

## Data credits

Landsat 8/9 Collection 2 courtesy of the U.S. Geological Survey, accessed through the Microsoft
Planetary Computer. Map data (c) OpenStreetMap contributors, ODbL. ESA WorldCover 2021 (c) ESA
WorldCover project, CC BY 4.0. GHSL (c) European Union, CC BY 4.0. Global canopy height by Meta and
the World Resources Institute. Copernicus DEM (c) DLR e.V. 2010-2014 and (c) Airbus Defence and
Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA. WorldPop, CC BY 4.0.
Meteostat, CC BY-NC 4.0. MODIS MOD11A1 and MYD11A1 v6.1 courtesy of NASA LP DAAC. Contains modified
Copernicus Sentinel data (2026). MODIS and Sentinel-2 accessed through the Microsoft Planetary Computer.
Basemaps: OpenFreeMap, Esri World Imagery, Sentinel-2 cloudless by EOX.
