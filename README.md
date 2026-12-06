# Centrum Heat: Tashkent urban heat map

| | |
|---|---|
| **Event** | Uzspace Hackathon 2026, Tashkent, 5-6 December 2026 |
| **Challenge** | Challenge 3 - Urban Heat Islands: an urban overheating map |
| **Team** | Centrum Heat |
| **Live demo** | **http://199.247.2.127/** (the interactive map; plain HTTP, no account needed) |
| **Demo video** | [Watch the demo on YouTube](https://youtu.be/Hu6OfHVDQe0) |
| **Members** | Ashirov Asan (ML Engineer), Axmedov Feruzbek (Software Engineer), Axmedov Amirshoh (Product Manager), Baxtiyorov Botirxo'ja (Project Manager) |

An urban overheating map of Tashkent from open satellite data: where the city overheats, whether it
is the same place every summer, what those places are made of, who lives there, and where cooling
helps most people.

**In one sentence:** Centrum Heat helps the Tashkent hokimiyat and its greening and planning
departments decide where to plant trees, shade bus stops and lighten roofs first, using Landsat 8/9
land surface temperature and an explainable model of 51 urban factors, verified on two summer scenes
kept out of the analysis (92 % of hotspot pixels hot again), on 14 of 14 reference zones of the
brief and against a second satellite.

`Python 3.12` | `Node 20+` | `101 automated tests (87 ML + 14 dashboard)` | `open data only, no API keys` | `results committed with the code`

**Where each required README item is answered**

| Required item | Section |
|---|---|
| 1. Team name and selected challenge | the table above |
| 2. Team members and their roles | [Team](#team) |
| 3. Project description and proposed solution | [Key numbers](#key-numbers), [Findings](#findings), [How it works](#how-it-works), [The map](#the-map) |
| 4. Methodology and data sources | [Method in brief](#method-in-brief), [Data sources](#data-sources), [`docs/methodology.md`](docs/methodology.md) |
| 5. Dependencies and installation | [Run](#run); [`requirements.txt`](requirements.txt), [`ml/requirements.txt`](ml/requirements.txt), [`frontend/package.json`](frontend/package.json) |
| 6. Running the prototype and reproducing the results | [Run](#run) |
| 7. Disclosure of AI-assisted components | [Disclosure of AI-assisted components](#disclosure-of-ai-assisted-components) |

**Technical paper (10 pages, 48 references with DOIs):** [Persistent Urban Overheating in Tashkent from Landsat 8/9: Hotspots, Drivers, Validation and Priorities for Cooling](docs/paper/Centrum_Heat_Tashkent_urban_heat_2026.pdf) · [same PDF on Google Drive](https://drive.google.com/file/d/1ng_zyHixOVZ2s7Wk3dDKcuFYckJEO3pp/view?usp=sharing)

Evidence for the jury's criteria: validation in [Validation](#validation) and
[`ml/outputs/reports/validation_report.md`](ml/outputs/reports/validation_report.md); limitations in
[Limitations](#limitations); exportable results (GeoTIFF, GeoJSON, CSV) in [`ml/outputs/`](ml/outputs/).

The repository holds both the data and machine-learning pipeline ([`ml/`](ml/README.md), with
every result as rasters, vectors, tables, reports and ready-made web layers in
[`ml/outputs/`](ml/outputs/)) and the interactive map, **Centrum Heat** (`backend/` + `frontend/`,
reading `data/` via `pipeline/build_dashboard_data.py` and [`DATA_CONTRACT.md`](DATA_CONTRACT.md)).
The ML outputs contract lives in [`docs/data_contract.md`](docs/data_contract.md).

![LST, anomaly, persistent hotspots and priority](ml/outputs/figures/maps_overview.png)

## Contents

1. [Key numbers](#key-numbers)
2. [Findings](#findings)
3. [Required deliverables](#required-deliverables)
4. [How it works](#how-it-works)
5. [Repository](#repository)
6. [Run](#run)
7. [The map](#the-map)
8. [Data sources](#data-sources)
9. [Method in brief](#method-in-brief)
10. [Validation](#validation)
11. [Limitations](#limitations)
12. [References](#references) and the [technical paper](docs/paper/Centrum_Heat_Tashkent_urban_heat_2026.pdf)
13. [Team](#team)
14. [Disclosure of AI-assisted components](#disclosure-of-ai-assisted-components)
15. [Data credits](#data-credits)

## Key numbers

| Question | Answer |
|---|---|
| How much of the city is a persistent hotspot? | 22.1 km2 in 233 patches, 5.1 % of the city, 4.9 deg C above the city median at 11:04 |
| Is it the same place every summer? | On two scenes kept out of the analysis, 92.5 % and 91.6 % of hotspot pixels are hot again |
| Do known places behave as expected? | 14 of 14 reference zones of the brief, on every date |
| How well do urban factors explain the pattern? | R2 0.83-0.87 on parts of the city the model has not seen |
| Does another satellite agree? | MODIS on the same day: pattern correlation 0.74 (two MODIS instruments with each other: 0.86) |
| Does a ground measurement agree? | Air in the shade of 30 green spaces: -0.65 deg C per 10 points of canopy; surface from orbit: -0.5 to -1.1 |
| What can be done? | 742 bus stops without shade, 115,000 trees for 708 km of priority streets, 64 % of park area short of canopy, light roofs as strong as trees per square metre |

All numbers are surface temperature in the late morning unless stated otherwise. Scenario and lever
figures are associations across the city, not forecasts.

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
- **From the map to a to-do list.** 742 of the 2,023 mapped bus stops (37 %) have no shade at 10:00,
  13:00 or 16:00. Open-air car parks cover 322 ha and 48 % of that area is treeless. The 708 km of
  priority streets have 3 % tree canopy; bringing them to 30 % takes about 115,000 trees. The
  shortest walk to a metro station is 64 % in the sun at 16:00, and the best alternative route still
  58-61 %: shade cannot be found by choosing another street, it has to be built. Every stop, school
  ground, playground and car park is ranked, and a route service returns the coolest walk between
  two points.
- **A light roof does as much as a tree, without water.** Per square metre treated, a tree crown and
  a roof brought to an albedo of 0.55 both lower the late-morning surface temperature by about
  10 deg C (two independent estimates for the roof: 9.8 and 11.8). Removing asphalt gives 1.8 deg C
  if low vegetation replaces it, and makes things 1.0 deg C hotter if bare soil does. Light roofs are
  the stronger lever in half of the city, above all in the dense low-rise districts where trees have
  no room. +10 points of canopy, half of the roofs light and a quarter of the sealed yards greened
  add up to -2.1 deg C for the city mean - an association, not a forecast.
- **Measured on the ground, the same direction.** The only field measurements we found for Tashkent
  (30 small parks and squares, summer 2022, Mukhamedjanov et al. 2024) give 0.65 deg C less air
  temperature in the shade for every 10 points of tree canopy. The Landsat surface of our green
  spaces falls by 0.5 to 1.1 deg C per 10 points, depending on which green spaces are counted: same
  sign, same order of magnitude, two different quantities.
- **Most park area has too little canopy to be cool to stand in.** In the field data a green space
  with less than about 45 % canopy was warmer than the forecast of the day. 46 of the 91 mapped parks
  and gardens, holding 64 % of the park area, are below that line; 10 reach the 75 % the authors
  recommend. Parks with under 20 % canopy still read 2.9 deg C cooler than the city from orbit,
  while the field line puts the air in them an estimated 2.3 deg C above the forecast: a surface
  map alone flatters a park without trees.
  About 19,600 trees bring every mapped park to 45 % canopy; the parks are ranked.
- **Square metres of green per resident do not tell who can walk to a park.** Bektemir has the most
  green space per resident in a 2024 thesis (40 m2, the norm is 17) and 2 % of its residents within a
  ten-minute walk of a park; Mirobod has 7 m2 and 36 %. Across the twelve districts the two measures
  are unrelated (rank correlation -0.29).

![Change since 2013](ml/outputs/figures/change_since_2013.png)

![Four times of day](ml/outputs/figures/day_and_night.png)

![Street level](ml/outputs/figures/street_level.png)

![Shade and action](ml/outputs/figures/shade_actions.png)

![Three levers](ml/outputs/figures/levers.png)

![Ground measurements and green spaces](ml/outputs/figures/ground_check.png)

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
| Places without shade (bus stops, school grounds, playgrounds), car parks, a planting plan, cool walks to metro, parks and schools, and the coolest route between two points | [`actions_report.md`](ml/outputs/reports/actions_report.md), `python -m uhi.route` |
| Three levers side by side: trees, light roofs, less asphalt | [`levers_report.md`](ml/outputs/reports/levers_report.md) |
| Five published studies of Tashkent repeated on our archive, among them ground measurements of air temperature | [`published_tashkent_report.md`](ml/outputs/reports/published_tashkent_report.md) |
| Parks and gardens against a field-measured canopy rule; green space per resident against walking access | [`green_spaces_report.md`](ml/outputs/reports/green_spaces_report.md) |
| Change since 2013: trends, emerging and faded hotspots, a park before and after | [`trend_report.md`](ml/outputs/reports/trend_report.md) |
| What-if scenarios for tree canopy; schools and hospitals ranked by heat; an uncertainty layer | `scenario_canopy.csv`, `sensitive_sites.geojson`, `anomaly_sd_c` |
| One-command check of any unseen Landsat scene | `python -m uhi.score_scene` |
| From a 67-paper literature review: metal-roof emissivity check, cool roofs vs trees, heat vulnerability and the 3-30-300 rule, sky view factor experiment, Tashkent studies reproduced | [`research_additions.md`](ml/outputs/reports/research_additions.md), methodology section 15 |
| From a second review of 45 papers: a cooling card for every park (which cool, how far, why), heatwave refuges ranked by shade, green space per resident against the national norm | [`parks_and_green_norm.md`](ml/outputs/reports/parks_and_green_norm.md), methodology section 16 |

## How it works

```mermaid
flowchart LR
  subgraph SRC["Open data"]
    L["Landsat 8/9 C2 L2<br/>87 scenes, 2013-2026"]
    M["MODIS LST<br/>day and night, 1 km"]
    S["Sentinel-2 L2A<br/>10 m"]
    O["OpenStreetMap"]
    A["WorldCover, GHSL,<br/>canopy height, DEM"]
    R["Published tables:<br/>field measurements,<br/>district figures"]
  end
  subgraph PIPE["ml/uhi - pipeline, steps 0 to 14"]
    P1["1-4 LST in deg C, cloud mask,<br/>anomaly, persistent hotspots"]
    P2["5-6 51 factors on 90 m cells,<br/>LightGBM and SHAP"]
    P3["7-8 priority index,<br/>scenarios, three levers"]
    P4["10-11 change since 2013,<br/>second sensor, night"]
    P5["12 street level: 10 m heat,<br/>shade, streets, walks, parks"]
    P6["9 validation and<br/>published comparisons"]
  end
  subgraph OUT["ml/outputs"]
    W["web: overlays, vector tiles,<br/>manifest.json, summary.json"]
    T["rasters, vectors, tables"]
    D["reports, figures"]
  end
  L --> P1 --> P2 --> P3
  L --> P4
  M --> P4
  S --> P5
  O --> P1
  O --> P5
  A --> P2
  A --> P5
  R --> P6
  P1 --> P5
  P1 --> P6
  P3 --> W
  P4 --> T
  P5 --> W
  P6 --> D
  P2 --> T
```

Every step is one module in [`ml/uhi/`](ml/uhi/) and can be run on its own; the step table with
inputs and outputs is in [`ml/README.md`](ml/README.md#steps). Design choices that matter:

- **Contrasts within a scene, not absolute temperatures.** Each scene is centred on its own city
  median and scaled by its own spread, so weather and sensor bias cancel before dates are combined.
- **Validation before interpretation.** Two scenes are never used for building anything. Model skill
  is reported for random folds, 3 km spatial blocks and whole districts left out, side by side.
- **Nothing finer than the sensor is called measured.** The 10 m street map is modelled, tested one
  scale step up where Landsat knows the answer, and labelled as modelled everywhere.
- **External checks are repeated, not quoted.** Published figures are recomputed with the authors'
  own thresholds on our archive; where the numbers differ, the report says why.
- **No hidden state.** Constants live in [`ml/uhi/config.py`](ml/uhi/config.py), reports are written
  by the code, and the numbers in this README are copied from those reports.

## Repository

```
README.md                    this file
DATA_CONTRACT.md             schema of data/ read by the backend and frontend
docs/
  methodology.md             what was done and why, data and licences, limitations
  data_contract.md           every ml/outputs/ file and field
  street_level_preview.html  a working MapLibre example of the street-level layers
  example_route.geojson      one answer of the route service
ml/
  README.md                  how to run, step table, layout
  requirements.txt           pinned versions
  config/                    scene list and roles, published district figures
  reference/                 tables copied from two publications, with sources
  uhi/                       the pipeline, one module per step, plus route, query and scoring tools
  tests/                     87 tests: formulas and masks, statistics, and the delivered outputs
  outputs/                   rasters, vectors, tables, models, reports, figures, web layers
pipeline/                    build_dashboard_data.py: ml/outputs/ -> data/ (the bridge between the two halves)
data/                        what the map reads (DATA_CONTRACT.md); generated, never edited by hand
backend/                     FastAPI: serves data/, pixel and polygon queries on the 30 m rasters, what-if
frontend/                    React 19 + Vite + Tailwind 4 + MapLibre 5 (react-map-gl 8) + Recharts 3
tests/                       14 checks that data/ and the API say what ml/outputs/ says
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

**Live deployment.** The same build runs at http://199.247.2.127/ on a Vultr cloud server (4 vCPU, 8 GB RAM,
Frankfurt, Ubuntu 24.04): `uvicorn backend.app.main:app` with 4 workers as a systemd service behind nginx
(gzip, short cache for the static layers). It was set up with exactly the commands above; the 14 dashboard
tests pass on the server. The address is plain HTTP; if a browser or security tool blocks it, run the map
locally with the commands above.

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
python -m uhi.route --from 41.3111,69.2797 --to 41.3265,69.2281 --hour 16   # shortest and coolest walk
```

No accounts or API keys are needed for the dashboard or the pipeline. The one exception is the optional module
`uhi.ecostress` (ECOSTRESS night-time LST at 70 m, NASA Earthdata login): it is outside the pipeline,
its processing has not been run on real files, and no delivered result depends on it. Python 3.12; ML dependencies in
[`ml/requirements.txt`](ml/requirements.txt). The results are committed, so the map and the tests
work on a fresh clone without running the pipeline (86 of the 87 ML tests plus 14 dashboard tests; one ML test needs an intermediate
layer and is skipped until the pipeline has been run).

## The map

- **Views:** Surface temp. (300 m cells or the 30 m raster), Anomaly, Vegetation, Persistence, Priority, Street level (10 m modelled heat and shade), Night (MODIS ~03:00), plus 3D (cells extruded by LST and 3D buildings). One fixed colour scale (IPCC AR6 `temp_seq`, 30-60 deg C) for all 11 dates.
- **Date bar:** 11 scenes 2021-2026, grouped by year; the two hold-out scenes are marked.
- **Swipe:** each side has its own basemap, layer and date. Presets: Imagery ⇆ Heat, Heat 2021 ⇆ 2026,
  Imagery 2018 ⇆ 2025 (Sentinel-2 annual mosaics), Heat ⇆ Vegetation, Imagery ⇆ Persistence.
- **Tasks:** Plant trees (budgeted 300 m / 90 m planting planner with CSV export), Heatwave refuges (sensitive sites ranked by surroundings temperature and distance to the nearest shaded park), Cooling parks (park cooling cards, reach and canopy bands), and Compare areas (draw rectangle, polygon or select districts for 30 m pixel statistics via `POST /api/area`).
- **Districts:** ranking, share of territory in hotspots, public green space per resident against the norm, 3-30-300 rule, per-date profile, what-if for more tree canopy.
- **Hotspot inspector:** the 233 patches in the pipeline's hazard order (area × excess over the city median),
  people in the zone, surface type, modelled cooling levers, recommended measure, `hotspots_review_queue.csv` export.
- **What-if:** tree canopy +5 / +10 / +20 percentage points as re-predicted by the pipeline's model
  (`ml/uhi/s08_scenarios.py`), interpolated in between; districts also show the spread of the five
  spatial-fold models and the number of trees. Always labelled "model-implied association".
- **Basemaps:** Light, Streets, Dark (OpenFreeMap, with optional offline copy in `data/basemap`), Satellite (Esri World Imagery), Sentinel-2 cloudless (EOX, CC BY-NC-SA - fine for a non-commercial demo).

## Data sources

| Source | What is taken from it | Licence | Access |
|---|---|---|---|
| [Landsat 8/9 Collection 2 Level-2](https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products), path 154 / row 031 | surface temperature, reflectance, cloud mask: 11 scenes for the map, 87 for change | USGS, public domain | [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/) STAC, anonymous |
| MODIS [MOD11A1](https://lpdaac.usgs.gov/products/mod11a1v061/) / [MYD11A1](https://lpdaac.usgs.gov/products/myd11a1v061/) v6.1, 1 km | second sensor, afternoon and night | NASA LP DAAC, no restrictions | Planetary Computer |
| [Sentinel-2 Level-2A](https://dataspace.copernicus.eu/), tile 42TWL | 10 m predictors of the street-level map | Copernicus, free and open | Planetary Computer |
| [OpenStreetMap](https://www.openstreetmap.org/copyright), [Geofabrik Uzbekistan extract](https://download.geofabrik.de/asia/uzbekistan.html) | districts, buildings, streets, water, green space, stops, schools, car parks | ODbL 1.0 | download.geofabrik.de |
| [ESA WorldCover 2021 v200](https://esa-worldcover.org/), 10 m | land-cover shares | CC BY 4.0 | ESA public bucket |
| [GHSL R2023A](https://human-settlement.emergence.jrc.ec.europa.eu/), 100 m | building height and built surface | CC BY 4.0 | JRC open data |
| [Meta / WRI global canopy height](https://registry.opendata.aws/dataforgood-fb-forests/) v2, about 1 m | tree canopy, tree height, tree shade | as in the AWS Open Data registry | public bucket |
| [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) | elevation | Copernicus DEM licence | Planetary Computer |
| District population 2025 | population exposure | national statistics, secondary compilation | [`ml/uhi/config.py`](ml/uhi/config.py) |
| WorldPop R2025A, Meteostat station 38457 | comparison and context only | CC BY 4.0, CC BY-NC 4.0 | worldpop.org, meteostat.net |
| Published tables | district temperatures, field measurements in 30 green spaces, green area by district | cited, see [References](#references) | [`ml/config/`](ml/config/), [`ml/reference/`](ml/reference/README.md) |

Versions, resolutions and the use of each band are in
[methodology, section 2](docs/methodology.md#2-data). Scene identifiers and download times are in
`ml/outputs/tables/scenes.csv`.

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
| Shade and action | zonal shade of OpenStreetMap places; a walking graph of 7,291 km with shade by hour; shortest path against the path that minimises length plus metres in the sun |
| Levers | regression inside 3 km blocks (fixed effects, clustered errors) for canopy, albedo and sealed ground; the roof estimate is bracketed by an energy balance |
| Ground check and green spaces | a line fitted to published air temperatures of 30 green spaces against their canopy (bootstrap interval), applied to every mapped park; green space per resident set next to walking access |

Full description, data licences and justification: [`docs/methodology.md`](docs/methodology.md).

![Validation schemes and factor groups](ml/outputs/figures/model_validation_shap.png)

## Validation

| Organisers' stage | Result |
|---|---|
| Technical: scale factor and cloud mask | DN 44947 -> 302.63 K -> 29.48 deg C; no value outside 15-70 deg C; QA_PIXEL inventory in the report |
| Spatial: reference zones | 14 of 14 zones as expected |
| Temporal: unseen scenes | 92.5 % and 91.6 % of hotspot pixels hot again; district rank correlation 0.92 and 0.97 |
| Expert: published numbers | district ranking agrees with published 2024-2026 medians, Spearman 0.83-0.90 |
| Expert: a published summer-2025 composite repeated with its own thresholds | urban pixels 47.75 deg C against 47.71 published, vegetated 40.32 against 40.23, contrast 7.43 against 7.48 |
| Expert: green area on the three Landsat scenes of a 2024 thesis, same NDVI threshold | published -46 % from 2013 to 2022, ours -36 %; districts rank alike, Spearman 0.90 |
| Ground: air temperature measured in 30 green spaces in 2022 | -0.65 deg C per 10 points of canopy on the ground; -0.5 to -1.1 deg C for the surface from orbit |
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
- Factor contributions and the scenarios for trees, light roofs and asphalt are associations found
  across the city, not measured effects of an intervention. The scenario numbers are an upper bound.
- Bus stops, playgrounds, car parks and the walking network come from OpenStreetMap: counts are lower
  bounds, and paths through courtyards are missing from the routes.
- The air-temperature figures for parks are a line fitted to 30 field sites of one summer and applied
  to other parks: estimates, not measurements. They are the only air-temperature figures here.
- Random cross-validation overstates model skill (0.93 against 0.83-0.87 on unseen areas), and the
  model's errors are spatially clustered.
- Population is modelled from official district totals and building volume. WorldPop was rejected
  because its district totals are off by a factor of 0.3 to 3.7.
- The priority index is a screening tool for where to look first.

The complete list is in [methodology, section 13](docs/methodology.md#13-limitations).

## References

The full numbered reference list, 48 entries with DOIs checked against Crossref and DataCite (data
products, methods, studies of Tashkent and of other dry cities), is in the
[technical paper](docs/paper/Centrum_Heat_Tashkent_urban_heat_2026.pdf).

Studies of Tashkent whose figures are repeated or compared in
[methodology, section 12](docs/methodology.md#12-validation-following-the-organisers-four-stages):

- Shipilova et al. (2026), supplementary district tables of land surface temperature 2024-2026 (Figshare).
- Muslimbekov, B., Mukumov, A., Yuldoshev, J., Mirjalalov, N., Egamberdiev, A., Choriyev, A. (2026). Assessment of urban heat island intensity in Tashkent city using Landsat 8/9. BIO Web of Conferences 257, 01020. https://doi.org/10.1051/bioconf/202625701020
- Hydrometeorology and Environmental Monitoring (2026), issue 2: LST of Tashkent by period.
- Nurjanah et al. (2026). Korean Journal of Remote Sensing 42(5-2).
- Fayzullaev, S. (2024). Evaluation of the changes, adequacies and accessibilities of urban green areas: the case study of Tashkent (in Turkish, English title as given in the thesis). MSc thesis, Akdeniz University, Antalya.
- Mukhamedjanov, A., Isamukhamedova, D., Tang, B.-S. (2024). Green Spaces for Summer Cooling: Case Study of Tashkent, Uzbekistan. International Review for Spatial Planning and Sustainable Development C 12(2), 163-180. https://doi.org/10.14246/irspsd.12.2_163
- Sharipov, S., Khayitmurodov, A. (2024). The impacts of green spaces on mitigating the urban hot island effect in the city of Tashkent. BIO Web of Conferences 105, 06013. https://doi.org/10.1051/bioconf/202410506013
- Ruziev, D., Babajanonov, F., Zokirov, I. (2026). Impact of climate change on meteorological trends in the Chirchik River basin: an analysis of 2008-2024. Journal of Hydraulic and Environmental Engineering 4(1).
- Kreuzberg, E. Characterizing urban changes in post-Soviet Central Asian cities through urban morphology: a case study of Tashkent, Uzbekistan, and Almaty, Kazakhstan. MSc thesis report GIRS-2024-20, Wageningen University.

Other dry cities, for context:

- Gourfi, A., Taïbi, A. N., Salhi, S., El Hannani, M., Boujrouf, S. (2022). The surface urban heat island and key mitigation factors in arid climate cities, case of Marrakesh, Morocco. Remote Sensing 14(16), 3935. https://doi.org/10.3390/rs14163935
- Olgun, R., Karakuş, N., Selim, S., et al. (2025). Impacts of landscape composition on land surface temperature in expanding desert cities: a case study in Arizona, USA. Land 14(6), 1274. https://doi.org/10.3390/land14061274
- Grace, B., Bolleter, J., Barghchi, M., Lund, J. (2025). Unpacking park cool island effects using remote-sensed, measured and modelled microclimatic data. Land 14(8), 1686. https://doi.org/10.3390/land14081686

Methods, with the original publications:

- LST product: Cook et al. (2014), https://doi.org/10.3390/rs61111244; Malakar et al. (2018), https://doi.org/10.1109/TGRS.2018.2824828
- Indices: NDVI, Tucker (1979), https://doi.org/10.1016/0034-4257(79)90013-0; NDBI, Zha et al. (2003), https://doi.org/10.1080/01431160304987; MNDWI, Xu (2006), https://doi.org/10.1080/01431160600589179; albedo, Liang (2001), https://doi.org/10.1016/S0034-4257(00)00205-4
- Model and attribution: LightGBM, Ke et al. (2017), NeurIPS 30; SHAP, Lundberg and Lee (2017), NeurIPS 30; TreeSHAP, Lundberg et al. (2020), https://doi.org/10.1038/s42256-019-0138-9; spatial cross-validation, Roberts et al. (2017), https://doi.org/10.1111/ecog.02881
- Trends: Sen (1968), https://doi.org/10.1080/01621459.1968.10480934; Mann (1945), https://doi.org/10.2307/1907187; Benjamini and Hochberg (1995), https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Hot-spot statistic for comparison: Getis and Ord (1992), https://doi.org/10.1111/j.1538-4632.1992.tb00261.x
- Thermal sharpening baseline: Kustas et al. (2003), https://doi.org/10.1016/S0034-4257(03)00036-1; Agam et al. (2007), https://doi.org/10.1016/j.rse.2006.10.006

What is ours, what is reused and what was AI-assisted is listed in [methodology, section 14](docs/methodology.md#14-what-is-ours-what-is-reused-what-was-ai-assisted).

## Team

| Member | Role | Part of the project | Where to look |
|---|---|---|---|
| Ashirov Asan | ML Engineer | data and machine learning: datasets, processing, hotspot rule, modelling, validation, research papers | [`ml/`](ml/README.md), [`docs/methodology.md`](docs/methodology.md) |
| Axmedov Feruzbek | Software Engineer | the interactive map: API, frontend, the bridge from the ML results to the map, its tests | `backend/`, `frontend/`, `pipeline/`, `tests/`, [`DATA_CONTRACT.md`](DATA_CONTRACT.md) |
| Axmedov Amirshoh | Product Manager | product: who the map is for, which questions it answers, user scenarios | [The map](#the-map) |
| Baxtiyorov Botirxo'ja | Project Manager | project: plan, coordination, submission and presentation | - |

Questions about data, methods and validation go to the ML Engineer; questions about the application
and the live demo go to the Software Engineer.

## Disclosure of AI-assisted components

AI tools were used for coding, literature work and drafting, as the rules allow. What was assisted
and what the team did itself:

| Component | AI assistance |
|---|---|
| Literature and data-source survey before implementation | AI-assisted search and summarising (Claude, Anthropic); sources are cited in the methodology |
| Pipeline code in `ml/uhi/`, tests in `ml/tests/` | written with an AI coding assistant (Claude Code, Anthropic) under the direction of the team |
| `docs/`, this README and the reports in `ml/outputs/reports/` | drafted with the same assistant. The reports are written by the code; the numbers quoted in `docs/` and here are copied from those outputs |
| Reading of the research papers collected by the team; the two tables in `ml/reference/` | papers summarised and the tables transcribed with the same assistant; the transcription is checked by a test against totals printed in the sources |
| Analytical results | computed by the code in this repository from open data; no AI model is involved in producing any map or number |
| Web application (`backend/`, `frontend/`, `pipeline/`, `tests/`) | written with an AI coding assistant (Claude Code, Anthropic) under the direction of the Software Engineer; the commits carry the assistant as co-author |

**The team's own contribution:** the choice of the challenge, of the users and of the questions the
map must answer; the collection of the research papers on Tashkent and on urban heat (more than 150
files) that the results are checked against; the direction of the work: which data to use, what to
build, how far to take the validation, and how the two halves meet (the data contracts); and the
product itself, its presentation and demo. The assistant's output is not treated as evidence: every
number comes from code that runs on open data, and the evidence is the 101 automated tests and the
validation report.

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
