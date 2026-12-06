# Data contract: what the dashboard reads from `data/`

The dashboard reads **only** the files below. They are generated from the ML pipeline's results by

```bash
.venv/bin/python pipeline/build_dashboard_data.py      # ml/outputs/ -> data/, about 10 s
curl -X POST localhost:8010/api/reload                  # if the API is running
```

and must not be edited by hand. The script computes nothing new: it renames fields, takes zonal
means of the pipeline's 30 m rasters over the 300 m cells and re-projects the LST rasters for the
map. What `ml/outputs/` itself contains is described in [`docs/data_contract.md`](docs/data_contract.md).
`tests/` checks that `data/` and the API repeat the pipeline's numbers.

All temperatures are **Land Surface Temperature in °C** (Landsat 8/9 C2 L2 `ST_B10`,
`DN * 0.00341802 + 149.0 - 273.15`, QA_PIXEL cloud-masked) at about 11:04 local time. Not air
temperature. Coordinates are WGS84 (EPSG:4326) lon/lat. Dates are `YYYY-MM-DD`.

| File | What | From `ml/outputs/` | Used by |
|---|---|---|---|
| `meta.json` | scenes, colour domain, city stats, rule texts | `tables/scenes.csv`, `hotspot_summary.json`, `web/summary.json` | everything |
| `rasters/lst_<date>.png` + `.npy` | LST map per date, clipped to the city | `rasters/lst_c_<yyyymmdd>.tif` | map, small multiples, point and area queries |
| `grid.geojson` | 4,829 cells of 300 m | `vectors/priority_grid.geojson` + zonal means of rasters | hover, all map views, area comparison, what-if |
| `districts.geojson` | 12 districts + statistics | `vectors/districts_stats.geojson`, `tables/district_stats.csv` | ranking, drawer |
| `hotspots.geojson` | 233 persistent hotspot patches | `vectors/hotspots.geojson` | outlines, hotspot inspector |
| `drivers.json` | model quality, factor importance, curves, scatter sample | `model_summary.json`, `shap_feature_importance.csv`, `factor_correlations.csv`, `ols_standardised.csv` | Drivers tab |
| `whatif.json` | tree-canopy scenario curves per district | `tables/scenario_canopy.json` | what-if (also when the API is off) |
| `validation.json` | stability, hold-out scenes, reference zones, checks | `hot_mask_jaccard.csv`, `district_rank_spearman.csv`, `holdout_metrics.csv`, `validation_summary.json` | Validation tab |
| `reference_zones.geojson` | the brief's reference zones (one point inside each) | `vectors/reference_zones.geojson` | map markers |
| `sites.geojson` | 1,924 schools, kindergartens, hospitals, clinics, playgrounds, care homes | `vectors/sensitive_sites.geojson` | Plant and Heatwave tasks |
| `grid90.json` | 52,631 model cells of 90 m (columns) with residents, land cover, canopy scenarios, distance to water | 30 m rasters (3 x 3 blocks), `pipeline/sources/waterways.geojson` | Plant task at 90 m |
| `rasters/plantable.png` | 30 m open ground: not building, road, canopy or water, NDVI 0-0.3 | `bldg_frac, road_frac, canopy_frac, ndvi_mean` | Plant task, inside planned cells |

## `meta.json`
```jsonc
{
  "synthetic": false,
  "bounds": [minLon, minLat, maxLon, maxLat],             // city
  "raster_bounds": [[x0,y0],[x1,y0],[x1,y1],[x0,y1]],     // TL, TR, BR, BL of the PNGs (all dates share it)
  "raster_shape": [rows, cols],
  "raster_crs": "EPSG:3857",          // rows evenly spaced in Web-Mercator y (same grid as ml/outputs/web/overlays);
                                      // "EPSG:4326" = evenly spaced in latitude (pipeline/ingest_geotiffs.py)
  "grid_cell_m": 300, "pixel_m": 30,
  "lst_domain_c": [30, 60],           // ONE fixed colour range for every date; do not stretch per scene
  "overpass_local_time": "~11:04 (UTC+5)", "variable": "...",
  "scenes": [{"date": "2026-07-20", "scene_id": "LC09_L2SP_154031_20260720_02_T1", "product_id": "...",
              "role": "core|multi-year|holdout", "png": "rasters/lst_2026-07-20.png",
              "city_median_c": 47.75,   // the in-city land median every anomaly of this scene is measured against
              "city_p90_c": 50.57, "clear_fraction": 0.9999, "green_reference_c": 39.37}],
  "core_dates": ["2026-07-20", "..."],     // the four 2026 scenes behind "core summer" LST
  "build_dates": ["2021-07-30", "..."],    // the nine scenes the hotspot map is built from
  "build_period": "2021-2026",
  "holdout_date": "2026-08-29", "holdout_dates": ["2026-08-29", "2025-08-10"],
  "city_stats": {"area_km2": 437.7, "lst_median_c": 45.55, "lst_p90_c": 48.26, "green_reference_c": 37.55,
                 "hotspot_area_km2": 22.13, "hotspot_share": 0.0512, "hotspot_patches": 233,
                 "population": 3112748, "population_in_hotspots": 66091},
  "hotspot_rule": {"anomaly": "...", "score": "...", "hot": "...", "zone": "...", "grades": {}},
  "priority_formula": "...", "caveat": "...", "limitations": ["..."], "attribution": ["..."]
}
```
Optional per scene: `"rgb": "rasters/rgb_<date>.png"` (true-colour image on the same extent) switches
on a "Landsat RGB" layer. The pipeline does not export one at present.

## Rasters
`lst_<date>.png` is coloured with the IPCC `temp_seq` ramp on `lst_domain_c`, transparent outside the
city and under cloud; `lst_<date>.npy` holds the values (float32, NaN = no data) on the same pixel
grid for `/api/point` and `/api/area`. The `.npy` files are not committed (`.gitignore`); run the
build script after cloning.

## `grid.geojson` (one Feature per 300 m cell, Polygon)
| property | type | meaning |
|---|---|---|
| `id` | str | `c<row>_<col>` on the pipeline's 300 m lattice |
| `district` | str | district name, matches `districts.geojson` |
| `lst` | {date: °C} | mean LST of the cell's in-city pixels per scene (a date is missing if the cell had no clear pixel) |
| `lst_core_mean` | °C | mean over the four 2026 core scenes |
| `anomaly_urban` | °C | mean anomaly against the city median over the build scenes |
| `anomaly_green` | °C | the same against the tree-canopy reference |
| `z_core` | float | mean robust z-score over the build scenes |
| `hot_freq` | 0–1 | share of clear scenes with z ≥ 1 |
| `persistence` | str | `persistent` ≥ 0.75, `frequent` 0.5–0.75, `occasional` 0.25–0.5, `none` |
| `hotspot_share` | 0–1 | share of the cell inside a persistent hotspot patch |
| `ndvi`, `ndbi`, `albedo` | float | mean of the build scenes |
| `building_density`, `road_share`, `canopy` | 0–1 | OSM building and road share, tree canopy share |
| `park_dist_m` | int | distance to the nearest green space of at least 1 ha |
| `surface` | str | `built_up`, `bare_or_mixed`, `vegetated` (coarse, derived from the factors above) |
| `population` | int | residents in the cell |
| `hazard`, `exposure`, `vulnerability` | 0–1 | priority components H (heat), E (exposure), G (green gap) |
| `priority`, `priority_rank`, `priority_class`, `robust` | | score 0–100, its rank, class, and whether it stays in the top decile under random weights |
| `action` | str | `act_first` / `survey_non_green` = top-decile cell whose recommended measure is / is not greening; `monitor` = score ≥ 55; `low` |
| `action_key`, `action_label`, `action_text` | str | the pipeline's recommended measure |
| `wi5`, `wi10`, `wi20` | °C | model-implied LST change for +5 / +10 / +20 pp tree canopy (cell mean of the scenario rasters) |

## `districts.geojson` (12 features)
`name, area_km2, lst_mean, lst_median, lst_p90, lst_p95` (core summer 2026), `anomaly_urban, anomaly_green,
hotspot_area_km2, hotspot_share` (build scenes), `ndvi_mean, ndbi_mean, canopy_share, population,
population_in_hotspots, priority_mean, act_first_cells, robust_cells, rank_lst, by_date: {date: {median, p90}}`

## `hotspots.geojson` (sorted by `rank`)
`id` (`h<hotspot_id>`), `rank` (hazard rank of the pipeline, 1 = worst), `area_km2, lst_core_mean, anomaly_urban,
anomaly_green, max_anomaly, surface, districts[], persistence, hot_freq, heat_load` (km²·°C = area × excess over the
city median), `population, ndvi, canopy, priority` (mean score of the 300 m cells it covers), `status`
(`ACT FIRST` / `REQUIRES SURVEY` / `MONITOR`, from the `action` of those cells), `action_text, lon, lat`

## `sites.geojson` (one Point per site)
`id` (OSM id), `kind` (`school`, `kindergarten`, `hospital`, `clinic`, `playground`, `college`, `university`,
`nursing_home`, `social_facility`), `name` (OSM name, may be null), `district`, `cell` (id of the 300 m cell of
`grid.geojson` that contains the site, null outside the grid), `cell90` (id of its 90 m cell in `grid90.json`),
`anomaly_c`, `hot_freq`, `canopy` (100 m surroundings, from the pipeline), `rank_in_kind` (1 = hottest of its kind).
`grid.geojson` cells also carry `water_m`: metres from the cell to the nearest canal, river, stream or ariq.

## `grid90.json` (columns of equal length `n`)
The lattice the ML model works on: 3 x 3 pixels of the 30 m grid, cells at least half inside the city.
`row, col` (cell id `n<row:03>_<col:03>`), `lon, lat` (centre), `district` (index into `districts`), `population`
(sum of `pop_per_cell`), `canopy, building, road` (shares), `anomaly` (mean LST anomaly, deg C), `lst` (core-summer
mean LST), `wi5, wi10, wi20` (the model's canopy scenarios, deg C), `water_m` (metres to the nearest waterway, -1 =
no data). Waterways come from OpenStreetMap through `pipeline/fetch_waterways.py` (run once; the file is kept).

## `rasters/plantable.png`
Same footprint as the LST PNGs (`meta.raster_bounds`, Web Mercator). Green where a 30 m pixel is in the city, at least
half open ground (1 - building - road - canopy), NDVI 0-0.3 (bare or sparsely grown) and not on a mapped waterway;
more opaque = more open ground. The map draws it only inside the cells of the current plan. Path in `meta.overlays.plantable`.

## `drivers.json`
```jsonc
{"source": "...", "unit": "90 m cells", "n": 52631, "n_features": 51, "target": "...",
 "model": {"name": "LightGBM + TreeSHAP", "r2_cv": 0.869,            // 3 km spatial blocks
           "r2_random": 0.933, "r2_leave_one_district_out": 0.831, "rmse_c": 1.15, "cv": "..."},
 "groups": [{"name": "bare soil & albedo", "share": 0.3876}],        // mean |SHAP| share per factor group
 "factors": [{"key": "ndvi", "name": "NDVI (vegetation)", "group": "vegetation",
              "spearman_rho": -0.634,            // with the LST anomaly, 90 m cells
              "coef_per_sd_c": -1.38,            // standardised OLS coefficient (null if not in the OLS)
              "importance_share": 0.125,         // mean |SHAP| share of the factor incl. its 150/250/500 m context
              "direction": -1,                   // sign of the model's response
              "curve": [{"x": 0.07, "y": 46.5}]}], // binned mean LST of 30 m pixels ([] if no raster of the factor)
 "scatter": [{"ndvi": 0.21, "ndbi": 0.03, "lst": 46.2}],             // 2000 sampled 300 m cells
 "canopy_slope_c_per_10pp": -0.99, "wording": "..."}
```

## `whatif.json`
```jsonc
{"lever": "canopy_pp", "steps": [0, 5, 10, 20], "label": "model-implied association ...",
 "districts": {"Sergeli": [{"canopy_pp": 10, "lst_delta_c": -1.121,
                            "lo": -1.143, "hi": -1.054,     // spread of the five spatial-fold models
                            "trees": 99211}]},              // canopy added / 50 m2 crown
 "city": [...], "hotspots": [...], "within_block_slope_c_per_10pp": -0.99}
```

## `validation.json`
`pairwise_jaccard[{a,b,jaccard}]`, `chance_jaccard`, `district_rank_spearman[{a,b,rho}]`,
`holdouts[{date, scene, persistent_hot_on_holdout, holdout_hot_inside_persistent, lift, jaccard, ...}]`
(`holdout` = the first of them), `reference_zones[{name, expected, lon, lat, anomaly_urban, pass, dates_as_expected}]`
(`expected`: `expected_hot` / `expected_cool`), `checks[{name, detail, status}]` (`status`: `pass`, `fail`).

## What-if API
`POST /api/predict` with `{"district": "Sergeli", "canopy_pp": 10}` or `{"cell_ids": ["c041_023", ...], "canopy_pp": 10}`,
`canopy_pp` between 0 and the last step (20). The model is not re-run per request: a scenario changes a
cell's surroundings and needs the pipeline's 30 m input layers, so the pipeline publishes its re-predictions
and the API interpolates between them (`backend/app/model_adapter.py`). Districts answer from `whatif.json`
(with `interval_c` and `trees`), cell sets from the `wi*` properties of `grid.geojson`.

## Layers served from ml/outputs/web (`/ml-web`)

The backend mounts `ml/outputs/web` at `/ml-web`; `build_dashboard_data.py` records the layers in `meta.json` but does not copy them into `data/` (too large).

- `meta.web_layers.{street_heat, street_shade, night, evening, afternoon, day_night}`: `file`, `title`, `unit`, `type`, `legend` (`{value, color, label?}` stops), `note`, `resolution_m`. Every PNG covers `meta.raster_bounds`.
- `file` is a `/ml-web/...` URL, except `street_heat`: `rasters/street_heat.png` in `data/`, the 10 m street heat re-rendered by the bridge in the dashboard's anomaly colours (−8…+8 °C, as the Anomaly legend) on the 30 m Web-Mercator grid made three times finer (3369 × 3363 px).
- `meta.street_tiles`: `{tiles: ["/ml-web/tiles/{z}/{x}/{y}.pbf"], minzoom: 12, maxzoom: 14}`. Layers `buildings` (`height_m`, `height_source`, `anomaly_c`) and `streets` (`street`, `highway`, `anomaly_c`, `heat_class`, `shade_pct`, `canopy_pct`, `priority`); see `docs/data_contract.md`.
- `meta.street_level`: wording, limitations, building count, `height_source_share`, `streets_km`, `hot_and_unshaded_km`.
- `meta.night_overpass`: local time of the MODIS night overpass.
- `grid.geojson` cells carry `night_anomaly` (°C vs city median, MODIS ~03:00, 1 km pixel; shown on hover, not used in the priority).

## Research additions (ML steps 15-21)

Written only when the research steps have run; the dashboard hides what is missing.

- `parks.geojson`: one polygon per green space of at least 0.5 ha (step 20 park cooling cards), simplified to ~4 m. `id` (`p001`...), `name` (null if unnamed), `kind` (park / woodland / cemetery), `district`, `card`, `action` (advice as the ML step wrote it), `area_ha`, `canopy` and `shade13` (0-1, tree canopy and ground in shade at 13:00), `refuge` (`shaded refuge` / `part shade` / `open: hot for people at midday` / `not a public refuge (cemetery)`), `resolved` (wide enough for the 100 m thermal pixel), `cools` (significantly cooler than the streets within 300 m; only when resolved), `contrast_c`, `cooling_c`, `reach_m`, `falling` (greenness falling since 2013), `residents_300m`, `lon`/`lat` (a point inside).
- `sites.geojson`: `refuge: {park, name, m}`, the nearest shaded park and the distance in metres.
- `hotspots.geojson`: `levers: {trees_c, roofs_c, paving_c, roof_share, first}`, modelled surface cooling of +10 points of canopy, every roof coated and paving brightened (step 16), and the largest of them (`first`, or `none (airfield)` / `planting rules for the construction site`).
- `districts.geojson`: `green: {green_m2, green_broad_m2, gap_ha, near_green, near_cooling_park, walk_refuge, rule3, rule30, rule300, rule_all, under5, over65}` (steps 17, 20, 21; shares 0-1).
- `meta.research`: `parks` (city summary, share cooling by canopy band), `green_norm` (17-19 m² per resident, its source and the note to verify it on lex.uz, city values), `metal_roofs` (hotspot area corrected for large metal roofs), `cool_surfaces` (city and hotspot results per lever), `benchmarks` (our numbers against published Tashkent studies), `utfvi`.
