# ML and data pipeline

Everything that turns raw Landsat digital numbers into the maps, tables and numbers shown in the
application lives here. The web application only reads `ml/outputs/`.

- Methods and their justification: [`../docs/methodology.md`](../docs/methodology.md)
- Results of every verification stage: [`outputs/reports/validation_report.md`](outputs/reports/validation_report.md)
- Change since 2013: [`outputs/reports/trend_report.md`](outputs/reports/trend_report.md)
- A second sensor, afternoon and night: [`outputs/reports/modis_report.md`](outputs/reports/modis_report.md)
- Street level (10 m heat, shade, streets): [`outputs/reports/street_level_report.md`](outputs/reports/street_level_report.md)
- What each output file contains: [`../docs/data_contract.md`](../docs/data_contract.md)

## Run it

Python 3.12, no accounts, no API keys. All sources are open and are downloaded by the code.

```bash
cd ml
python -m venv ../.venv && ../.venv/Scripts/activate      # Linux/macOS: source ../.venv/bin/activate
pip install -r requirements.txt

python -m uhi.pipeline                # everything, about 2 h on a laptop, ~3 GB of downloads
python -m uhi.pipeline --to 9         # the required deliverables only: ~25 min, ~0.7 GB
python -m uhi.pipeline --from 4       # recompute from cached data
python -m uhi.pipeline --from 15 --to 21   # additions from the literature reviews (after 0-12)
python -m pytest                      # 87 tests: formulas, masks, statistics, delivered outputs
```

The repository already contains the results in `outputs/`, so the map and the tests work on a
fresh clone without running the pipeline. On a fresh clone 86 of the 87 tests run; the check of the
population raster against the district totals needs an intermediate layer and is skipped until the
pipeline has been run.

### Check an unseen scene (the organisers' temporal check)

```bash
python -m uhi.s01_landsat --discover 2026 2026                      # list scene ids
python -m uhi.score_scene --item LC09_L2SP_154031_20260805_02_T1    # any Landsat 8/9 scene of path 154 / row 031
```

The scene is downloaded, converted with the same scale factor and QA_PIXEL bitmask, standardised
against its own city median and compared with the published hotspot map. Result:
`outputs/unseen/<item id>/metrics.json` (share of hotspot pixels that are hot again, lift over
chance, Jaccard, district rank correlation), plus the LST raster and district statistics.

### Ask the outputs about a place

```bash
python -m uhi.query 69.2812 41.2579       # lon lat -> every layer value, hotspot, priority cell, factor contributions
python -m uhi.query Sergeli               # district profile
```

`uhi.query.point_profile(lon, lat)` and `district_profile(name)` return plain dictionaries and need
only `outputs/`; they are meant to be called from a backend.

## Steps

| # | Module | What it does | Main outputs |
|---|---|---|---|
| 0 | `s00_download` | OSM extract, GHSL, WorldPop, canopy height, station weather | `data/raw/` |
| 1 | `s01_landsat` | Study-area windows of 11 Landsat 8/9 C2 L2 scenes from the Planetary Computer; raw DN kept | `data/raw/landsat/` |
| 2 | `s02_osm` | 12 districts from OSM relations, buildings, roads, water, green, land use, schools and hospitals, reference zones | `outputs/vectors/districts.geojson` |
| 3 | `s03_layers` | All ancillary data on the 30 m Landsat grid; population from official district totals | `data/interim/layers/` |
| 4 | `s04_hotspots` | LST in deg C with cloud mask, per-scene anomaly and robust z, persistent hotspots, district statistics, stability, hold-out test | `rasters/lst_c_*.tif`, `vectors/hotspots.geojson`, `tables/district_stats.csv` |
| 5 | `s05_features` | 90 m analysis table: 51 factors (cell + 150/250/500 m context) | `data/interim/grid90.parquet` |
| 6 | `s06_model` | Correlations with block-bootstrap CIs, OLS + VIF, LightGBM under three validation schemes, TreeSHAP | `tables/model_cv.csv`, `rasters/shap_*_c.tif` |
| 7 | `s07_priority` | People-weighted priority index (300 m), weight sensitivity, action classes, schools and hospitals | `vectors/priority_grid.geojson` |
| 8 | `s08_scenarios` | What-if: +5 / +10 / +20 pp tree canopy, with spread and a model-free check | `tables/scenario_canopy.csv` |
| 8b | `s08b_levers` | Trees, light roofs and less asphalt on one scale: regression inside 3 km blocks, an energy-balance bracket for roofs, which lever wins where | `reports/levers_report.md`, `rasters/lever_best.tif` |
| 9 | `s09_validation` | Technical, spatial, temporal checks and comparison with published numbers | `reports/validation_report.md` |
| 10 | `s10_trends` | Every clear summer scene since 2013: Theil-Sen trend, emerging and faded hotspots, park before/after | `reports/trend_report.md`, `vectors/hotspot_change.geojson` |
| 10b | `s10b_published` | The headline figures of five published studies of Tashkent repeated on the archive, among them air temperatures measured in 30 green spaces | `reports/published_tashkent_report.md` |
| 11 | `s11_modis` | MODIS daily LST at 1 km: same-day comparison with Landsat, afternoon and night composites, day/night classes | `reports/modis_report.md`, `rasters/night_anomaly_c.tif` |
| 12 | `s12_streets` | Street level: Sentinel-2 composite, shade from a 2.5 m surface model, LST sharpened to 10 m and tested one scale step up, streets ranked for shade, 3-D buildings as vector tiles | `reports/street_level_report.md`, `rasters/street_heat_c.tif`, `web/tiles/` |
| 12b | `s12b_actions` | Bus stops, school grounds and playgrounds without shade, car parks, planting plan, walking graph and cool walks to metro, parks and schools | `reports/actions_report.md`, `vectors/open_places_shade.geojson`, `vectors/walk_graph.parquet` |
| 12c | `s12c_green_spaces` | Parks and gardens against the canopy at which field measurements found them cool, trees needed, green space per resident against walking access | `reports/green_spaces_report.md`, `vectors/green_spaces.geojson`, `tables/green_by_district.csv` |
| 13 | `s13_export` | PNG overlays in Web Mercator, manifest, headline numbers | `outputs/web/` |
| 14 | `s14_figures` | Figures for the README and slides | `outputs/figures/` |
| 15 | `s15_emissivity` | Metal roofs: LST recomputed from the radiance layers with lower roof emissivity, hotspot rule re-run | `tables/emissivity_sensitivity.csv` |
| 16 | `s16_cool_surfaces` | Cool roofs and paving (energy balance + model) next to trees; first lever per hotspot | `tables/cool_surfaces.csv`, `hotspot_levers.csv` |
| 17 | `s17_vulnerability` | Children and elderly (WorldPop age structure), vulnerability-weighted priority, 3-30-300 rule | `vectors/vulnerability_grid.geojson` |
| 18 | `s18_drivers` | Experiment: sky view factor and shadows as extra model factors | `tables/drivers_experiment.csv` |
| 19 | `s19_benchmarks` | UTFVI, Tashkent studies reproduced, literature benchmarks, report | `reports/research_additions.md` |
| 20 | `s20_parks` | A card per park: cooling intensity and reach, what makes parks cool, heatwave refuges by shade, nearest shaded park for every school and hospital, wording for every layer | `tables/park_cards.csv`, `park_refuges.csv`, `web/measure_notes.json` |
| 21 | `s21_green_norm` | Green space per resident against the national norm (17-19 m2), by district and within a 10-minute walk; report for 20-21 | `tables/green_norm_by_district.csv`, `reports/parks_and_green_norm.md` |

Steps 10, 11 and 12 are independent of each other and optional: the export and the figures use
whatever has been built. Steps 8b, 10b, 12b and 12c run right after 8, 10 and 12 in `uhi.pipeline`; each
can also be run on its own (`python -m uhi.s12b_actions`, about one minute). Steps 15-19 come from a
review of 67 recent papers, steps 20-21 from a second review of 45; they read the published outputs,
change none of them, and are run with `--from 15 --to 21` (steps 18 and 20 need step 12's cache).

Shared code: `config.py` (all constants and thresholds in one place), `grid.py` (analysis grid snapped
to the Landsat pixel lattice), `scene.py` (DN to physical units, masks, indices),
`validation_zones.py` (reference zones fixed before any temperature was computed), `fine.py` (the
10 m and 2.5 m grids nested in the Landsat grid, Sentinel-2 composite, sun position, shadow casting),
`tiles.py` (Mapbox Vector Tile writer and reader, no extra dependency), `route.py` (shortest and
coolest walk between two points on the graph of step 12b), `query.py` (point and district profiles).

## Layout

```
ml/
  config/scenes.yaml              the 11 scenes and their roles: core / persist / holdout
  config/published_reference.csv  district numbers from the literature used for comparison
  reference/                      tables copied from two publications (field measurements in 30 green
                                  spaces, green area by district), with their sources
  uhi/                            the pipeline (one module per step)
  tests/                          pytest suite
  data/                           raw and intermediate data (not in git, re-created by the pipeline)
  outputs/
    rasters/   GeoTIFF, EPSG:32642, 30 m (street_*.tif: 10 m, scaled integers)
    vectors/   GeoJSON, EPSG:4326 (walk_graph.parquet: GeoParquet, EPSG:32642)
    tables/    CSV and JSON
    models/    LightGBM model text file and the feature list
    reports/   validation, trend, MODIS, street-level, levers, actions, green-space and published-studies reports (generated)
    figures/   PNG figures (generated)
    web/       overlays + vector tiles + manifest.json + summary.json for the map
    unseen/    results of score_scene
```

## Conventions

- Coordinates: analysis in EPSG:32642 (UTM 42N, the native Landsat projection for Tashkent) on the
  Landsat 30 m lattice, without resampling of the satellite data. Vectors are delivered in EPSG:4326.
- `anomaly` always means "minus the median of in-city land pixels of the same scene".
- Hold-out scenes (2026-08-29, 2025-08-10) are never used to build the hotspot map or to train.
- Random seeds are fixed (42). Re-running gives the same numbers.
- Anything at 10 m is called "modelled". Measurements are Landsat (30 m grid, 100 m sensor) and MODIS (1 km).
