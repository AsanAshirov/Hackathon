# Tashkent Urban Heat Map

Uzspace Hackathon, Challenge 3 - Urban Heat Islands: an urban overheating map.

Where does Tashkent overheat, is it the same place every summer, what is it made of, who lives
there, and where would cooling help most people? The answer is built from open satellite data with
a reproducible pipeline, checked on scenes the method has never seen, and delivered as an
interactive map.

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

![Change since 2013](ml/outputs/figures/change_since_2013.png)

## Required deliverables

| # | Deliverable | Where |
|---|---|---|
| 1 | Interactive map | web application (see below), layers from `ml/outputs/web/manifest.json` |
| 2 | LST map in deg C with a QA_PIXEL cloud mask | `ml/outputs/rasters/lst_c_<date>.tif`, 11 dates; [`s04_hotspots.py`](ml/uhi/s04_hotspots.py), [`scene.py`](ml/uhi/scene.py) |
| 3 | Hotspot layer with a justified rule | `ml/outputs/vectors/hotspots.geojson`; rule and justification in [methodology, section 4](docs/methodology.md#4-hotspot-rule) |
| 4 | District statistics | `ml/outputs/tables/district_stats.csv`, `ml/outputs/vectors/districts_stats.geojson` (12 districts) |
| 5 | At least three urban factors against LST | 24 factors: `ml/outputs/tables/factor_correlations.csv` |
| 6 | Quantitative relationship analysis | correlation, OLS and LightGBM + SHAP under three validation schemes: `model_cv.csv`, `shap_group_contribution.csv` |
| 7 | Priority ranking map | `ml/outputs/vectors/priority_grid.geojson`, `priority_ranked.csv` |
| 8 | Reproducible code and methodology | [`ml/`](ml/README.md), [`docs/methodology.md`](docs/methodology.md) |
| 9 | Hotspot stability across dates | hold-out scenes, leave-one-date-out, pairwise Jaccard: [validation report](ml/outputs/reports/validation_report.md) |

Beyond the brief: what-if scenarios for tree canopy, schools and hospitals ranked by heat, change
since 2013 with emerging and faded hotspots, an uncertainty layer, and a one-command check of any
unseen scene.

## Team

<!-- TODO (team): names and roles -->

| Member | Role |
|---|---|
| _to be filled_ | Data and ML: datasets, processing, hotspot method, modelling, validation |
| _to be filled_ | Backend and frontend: interactive map, presentation |

## Repository

```
ml/        data and ML pipeline, tests, and all results in ml/outputs/     -> ml/README.md
docs/      methodology.md, data_contract.md (what each output file contains)
```

<!-- TODO (web): add the application folder, its dependencies and how to start it -->

## Run

```bash
cd ml
python -m venv ../.venv && ../.venv/Scripts/activate      # Linux/macOS: source ../.venv/bin/activate
pip install -r requirements.txt

python -m pytest                      # checks formulas, masks, statistics and the delivered outputs
python -m uhi.pipeline --to 9         # rebuild everything except the 2013-2026 archive (~25 min)
python -m uhi.pipeline                # everything (~1.5 h, ~2.5 GB of downloads)

python -m uhi.score_scene --item LC09_L2SP_154031_20260805_02_T1   # temporal check on an unseen scene
python -m uhi.query 69.2812 41.2579                                # everything known about a point
```

No accounts or API keys are needed. Python 3.12; dependencies in
[`ml/requirements.txt`](ml/requirements.txt). The results are committed, so the map and the tests
work on a fresh clone without running the pipeline.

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

Full description, data licences and justification: [`docs/methodology.md`](docs/methodology.md).

![Validation schemes and factor groups](ml/outputs/figures/model_validation_shap.png)

## Validation

| Organisers' stage | Result |
|---|---|
| Technical: scale factor and cloud mask | DN 44947 -> 302.63 K -> 29.48 deg C; no value outside 15-70 deg C; QA_PIXEL inventory in the report |
| Spatial: reference zones | 14 of 14 zones as expected |
| Temporal: unseen scenes | 92.5 % and 91.6 % of hotspot pixels hot again; district rank correlation 0.92 and 0.97 |
| Expert: published numbers | district ranking agrees with published 2024-2026 medians, Spearman 0.83-0.90 |

Details: [`ml/outputs/reports/validation_report.md`](ml/outputs/reports/validation_report.md).

## Limitations

- This is **surface** temperature at about **11:04 local time**, not air temperature, not the
  afternoon peak and not the night, which matters most for health.
- The thermal band is acquired at 100 m; objects smaller than about 1 ha cannot be separated.
- Metal roofs are reported too cold by the satellite product. Large roofs are flagged; part of the
  apparent cooling of industrial areas since 2013 may be this artefact.
- Factor contributions and the tree-canopy scenarios are associations found across the city, not
  measured effects of planting. The scenario numbers are an upper bound.
- Random cross-validation overstates model skill (0.93 against 0.83-0.87 on unseen areas), and the
  model's errors are spatially clustered.
- Population is modelled from official district totals and building volume. WorldPop was rejected
  because its district totals are off by a factor of 0.3 to 3.7.
- The priority index is a screening tool for where to look first.

The complete list is in [methodology, section 11](docs/methodology.md#11-limitations).

## Disclosure of AI-assisted components

<!-- TODO (team): review this section so that it states exactly what happened -->

| Component | AI assistance |
|---|---|
| Literature and data-source survey before implementation | AI-assisted search and summarising (Claude, Anthropic); sources are cited in the methodology |
| Pipeline code in `ml/uhi/`, tests in `ml/tests/` | written with an AI coding assistant (Claude Code, Anthropic) under the direction of the team |
| `docs/` and the generated reports | drafted with the same assistant; all numbers come from the code, none are typed in by hand |
| Analytical results | computed by the code in this repository from open data; no AI model is involved in producing any map or number |
| Web application | _to be filled_ |

No third-party code was copied. Open data and libraries are listed with their licences in
[methodology, sections 2 and 12](docs/methodology.md#2-data).

## Data credits

Landsat 8/9 Collection 2 courtesy of the U.S. Geological Survey, accessed through the Microsoft
Planetary Computer. Map data (c) OpenStreetMap contributors, ODbL. ESA WorldCover 2021 (c) ESA
WorldCover project, CC BY 4.0. GHSL (c) European Union, CC BY 4.0. Global canopy height by Meta and
the World Resources Institute. Copernicus DEM (c) DLR e.V. 2010-2014 and (c) Airbus Defence and
Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA. WorldPop, CC BY 4.0.
Meteostat, CC BY-NC 4.0.
