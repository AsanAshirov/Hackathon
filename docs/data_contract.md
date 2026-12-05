# Data contract: what `ml/outputs/` contains

Everything the application shows comes from this folder. File names and field names are stable;
the pipeline rewrites the files in place.

## 1. Map layers: `web/manifest.json` + `web/overlays/*.png`

Every raster layer is delivered twice:

- `web/overlays/<id>.png` - coloured RGBA image in Web Mercator, transparent where there is no data.
  **All overlays share the same bounds**, given once in the manifest.
- `rasters/<id>.tif` - the values (GeoTIFF, EPSG:32642, 30 m), for point queries and GIS users.

Two exceptions, both marked in the manifest:

- **MODIS layers** (group `Day and night`) are 1 km measurements repeated on the 30 m grid. Show them
  without smoothing and keep the layer's `note` next to them.
- **Street-level layers** (group `Street level`) are 10 m. Their PNG covers the same bounds with three
  times the pixels (`image_size` and `resolution_m` are given in the layer entry), so the same overlay
  definition works. Their GeoTIFFs are scaled integers: `value = stored * 0.01` (the scale is in the
  GeoTIFF metadata; no-data is -32768 for `street_heat_c` and 255 for the three share layers).

```jsonc
// web/manifest.json
{
  "bounds_leaflet": [[41.148531, 69.099332], [41.451143, 69.502855]],   // [[south, west], [north, east]]
  "image_size": [1123, 1121],
  "layers": [
    {
      "id": "lst_c_20260720",
      "title": "Land surface temperature, 2026-07-20",
      "group": "LST by date",              // use as a section in the layer switcher
      "unit": "deg C",
      "type": "continuous",                // or "categorical"
      "file": "overlays/lst_c_20260720.png",
      "geotiff": "../rasters/lst_c_20260720.tif",
      "legend": [{"value": 28.0, "color": "#000004"}, "..."],   // categorical: {"value", "label", "color"}
      "date": "2026-07-20", "role": "core", "note": "...",      // optional
      "image_size": [3369, 3363], "resolution_m": 10            // only on the 10 m street-level layers
    }
  ],
  "vectors": [{"id": "hotspots", "file": "../vectors/hotspots.geojson", "title": "..."}],
  "vector_tiles": {"tiles": ["tiles/{z}/{x}/{y}.pbf"], "minzoom": 12, "maxzoom": 14, "vector_layers": ["..."]},
  "tables": ["district_stats.csv", "..."]
}
```

Leaflet:

```js
const m = await (await fetch("ml/outputs/web/manifest.json")).json();
const layer = m.layers.find(l => l.id === "mean_anomaly_c");
L.imageOverlay("ml/outputs/web/" + layer.file, m.bounds_leaflet, {opacity: 0.75}).addTo(map);
```

MapLibre: an `image` source with `coordinates` = the four corners in the order
top-left, top-right, bottom-right, bottom-left, built from the same bounds.

Layer groups: `LST by date`, `Anomaly by date`, `Composite`, `Hotspots`, `Priority`, `Drivers`,
`Scenario`, `Change`, `Day and night`, `Street level`, `Factors`, `Quality`.

| Layer id | Meaning |
|---|---|
| `lst_c_<yyyymmdd>` | Land surface temperature of one scene, deg C, cloud-masked |
| `anomaly_c_<yyyymmdd>` | LST minus the in-city land median of the same scene |
| `lst_c_core2026_mean` | Mean LST of the four 2026 scenes |
| `mean_anomaly_c` | Mean anomaly over the nine build scenes (2021-2026) |
| `hot_frequency` | Share of clear dates on which the pixel is hot (z >= 1) |
| `persistent_hotspot` | 1 = hot on >= 75 % of dates, 2 = very hot (z >= 2) on >= 75 % of dates; patches >= 1 ha |
| `anomaly_sd_c`, `n_clear_obs` | Uncertainty: between-date spread and number of clear observations |
| `priority_score` | People-weighted cooling priority, 0-100, 300 m cells |
| `dominant_warming_factor`, `shap_<group>_c` | Factor group contributions to the anomaly (TreeSHAP), deg C |
| `model_prediction_c`, `model_residual_c` | Model fit and what it does not explain |
| `scenario_canopy_plus{5,10,20}_delta_c` | Model-implied change for more tree canopy |
| `anomaly_trend_c_per_decade`, `anomaly_trend_significant_c_per_decade` | Theil-Sen trend of the anomaly since 2013 |
| `anomaly_change_c`, `ndvi_change`, `hot_frequency_2013_2017`, `hot_frequency_2022_2026` | Early versus late period |
| `hot_change_class` | 1 emerging, 2 persistent in both periods, 3 faded hotspot |
| `afternoon_anomaly_c`, `evening_anomaly_c`, `night_anomaly_c` | MODIS anomaly vs city median at the Aqua day, Terra night and Aqua night overpass, summers 2021-2026, 1 km. The clock time of each overpass is in the layer title and in `summary.json` |
| `day_night_class` | 1 hot by day (Landsat) and warm at night (MODIS), 2 hot by day and cools at night, 3 warm at night only; 1 km |
| `street_heat_c` | **Modelled** 10 m anomaly of the space between buildings, tied to the Landsat measurement at 90 m; buildings are transparent |
| `street_shade` | Share of open ground in the shade of trees and buildings, mean of 10:00, 13:00 and 16:00 on 15 July; 10 m |
| `ndvi_mean`, `ndbi_mean`, `bsi_mean`, `albedo_mean`, `canopy_frac`, `bldg_frac`, `road_frac`, `pop_per_cell` | Urban factors |

## 2. Vectors: `vectors/*.geojson` (EPSG:4326)

| File | Features | Key properties |
|---|---|---|
| `districts_stats.geojson` | 12 districts | `name`, `area_km2`, `lst_mean_c`, `lst_median_c`, `lst_p90_c`, `lst_p95_c`, `anomaly_median_c`, `hot_area_ha`, `hot_share` (0-1), `hot_share_pct`, `very_hot_area_ha`, `population`, `population_in_hotspots`, `canopy_share`, `ndvi_mean`, `mean_priority`, `rank_hot_share`, `rank_anomaly_median`, `scenario_plus10pp_delta_lst_c`, `scenario_plus10pp_trees` |
| `hotspots.geojson` | persistent hotspot patches | `hotspot_id`, `rank_hazard` (1 = worst), `district`, `surface_type`, `area_ha`, `mean_anomaly_c`, `max_anomaly_c`, `mean_hot_frequency`, `population`, `degree_hectares`, `night_anomaly_c`, `warm_at_night`, `lon`, `lat` |
| `priority_grid.geojson` | 300 m cells | `priority_rank`, `priority_score` (0-100), `priority_class`, `robust_priority` (stays in the top decile under 90 % of random weightings), `H`, `E`, `G` (heat, exposure, green gap; 0-1), `population`, `canopy_frac`, `dist_park_m`, `action_key`, `action`, `night_anomaly_c`, `warm_at_night` |
| `streets_priority.geojson` | the 500 street pieces (<= 100 m each) to shade first | `priority_rank`, `shade_priority` (0-100), `street`, `highway`, `district`, `length_m`, `anomaly_c` (modelled, 10 m), `landsat_anomaly_c` (measured), `heat_class`, `canopy_share`, `shade_share`, `pop_150m` |
| `sensitive_sites.geojson` | schools, kindergartens, hospitals, clinics, playgrounds | `kind`, `name`, `district`, `anomaly_100m_c`, `hot_frequency_100m`, `canopy_share_100m`, `rank_in_kind` |
| `hotspot_change.geojson` | emerging and faded hotspots since 2013-2017 | `change` (`emerging` / `faded`), `district`, `area_ha`, `hot_frequency_early`, `hot_frequency_late`, `anomaly_change_c`, `ndvi_change`, `likely_reason` |
| `reference_zones.geojson` | the brief's hot and cool reference zones | `name`, `expected`, `anomaly_mean_c`, `dates_as_expected` |
| `districts.geojson`, `city.geojson` | boundaries only | `name`, `district_id`, `area_km2` |

District statistics per single date are in `tables/district_stats.csv` (`scope` = a date or `composite`).

`night_anomaly_c` is the MODIS night anomaly of the 1 km pixel the feature lies in; `warm_at_night`
is true in the upper third of the city at night. They are information only: no ranking uses them.

## 2a. Vector tiles: `web/tiles/{z}/{x}/{y}.pbf`

Every building with a height and every street piece with its heat, shade and priority, as Mapbox
Vector Tiles (XYZ scheme, zoom 12-14, **not gzipped**; serve them as static files and let the map
overzoom beyond 14). `manifest.vector_tiles` is a TileJSON-style description of the two layers:

| Layer | Geometry | Properties |
|---|---|---|
| `buildings` | polygon | `height_m`, `height_source` (`osm height`, `osm levels`, `ghsl 100 m mean`, `default by type`), `anomaly_c` (modelled 10 m anomaly at the building) |
| `streets` | line, pieces of <= 100 m | `street` (name, absent if unnamed), `highway`, `anomaly_c`, `heat_class` (`cool`, `mild`, `warm`, `hot`, `very hot`), `shade_pct`, `canopy_pct`, `priority` (0-100; absent on roads without pedestrians) |

Zoom 14 holds every feature; zooms 12 and 13 hold the larger buildings and the main streets.
Numbers are stored as integers or doubles, so `anomaly_c` reads as `0.9`, not `0.8999999761581421`.
The tiles are written by our own encoder (`ml/uhi/tiles.py`) and were checked with an independent
decoder (`mapbox-vector-tile`): layers, feature counts, properties and geometry types are identical.
About 0.02 % of the building outlines self-intersect after snapping to the tile grid; map renderers
draw them normally.

```js
map.addSource("city", {type: "vector", tiles: [base + "tiles/{z}/{x}/{y}.pbf"], minzoom: 12, maxzoom: 14});
map.addLayer({id: "buildings", type: "fill-extrusion", source: "city", "source-layer": "buildings",
              paint: {"fill-extrusion-height": ["get", "height_m"], "fill-extrusion-color": "#d9d9d9"}});
map.addLayer({id: "streets", type: "line", source: "city", "source-layer": "streets",
              paint: {"line-color": ["match", ["get", "heat_class"], "cool", "#2166ac", "mild", "#92c5de",
                                     "warm", "#fdae61", "hot", "#d7301f", "very hot", "#7f0000", "#999"]}});
```

A complete working example (MapLibre, 3-D buildings over the 10 m heat map, clickable streets) is
[`street_level_preview.html`](street_level_preview.html): run `python -m http.server 8000` in the
repository root and open `http://localhost:8000/docs/street_level_preview.html`. Its base map is the
OpenStreetMap tile server, which needs no key and is meant for light use; put your own base map there.

## 3. Headline numbers: `web/summary.json`

One file with the numbers for cards and slides: `city`, `data`, `hotspots`, `districts`, `stability`,
`drivers`, `validation`, `priority`, `scenario`, `trends`, `day_and_night`, `street_level`,
`limitations`. The `limitations` lists (the general one and the one inside `street_level`) are meant
to be shown in the application as they are.

## 4. Tables: `tables/`

| File | Use |
|---|---|
| `scenes.csv` | Scene list with product ids, acquisition time, clear share, city median, air temperature |
| `district_stats.csv`, `district_trends.csv`, `district_anomaly_by_year.csv` | District charts |
| `hotspots_ranked.csv`, `priority_ranked.csv`, `priority_by_district.csv`, `sensitive_sites.csv` | Ranked lists |
| `factor_correlations.csv`, `ols_standardised.csv`, `shap_feature_importance.csv`, `shap_group_contribution.csv`, `shap_dependence.json` | Factor analysis charts |
| `model_cv.csv`, `model_summary.json`, `model_transfer_in_time.csv` | Model quality |
| `scenario_canopy.csv`, `scenario_canopy.json` | What-if curves by district |
| `holdout_metrics.csv`, `leave_one_date_out.csv`, `hot_mask_jaccard.csv`, `hotspot_rule_sensitivity.csv` | Stability |
| `technical_check.csv`, `qa_pixel_inventory.csv`, `reference_zones.csv`, `landcover_anomaly_by_date.csv`, `park_cooling.csv`, `published_comparison.csv` | Validation |
| `archive_scenes.csv`, `hotspot_change_ranked.csv`, `park_before_after.csv`, `trend_summary.json` | Change since 2013 |
| `modis_summary.json`, `modis_overpasses.csv`, `modis_vs_landsat.csv`, `modis_pattern_correlation.csv`, `modis_factor_correlation.csv`, `district_day_night.csv`, `day_night_classes.csv` | Second sensor; afternoon and night |
| `street_summary.json`, `streets_ranked.csv` (named streets, at least 400 m, by shade-first priority), `street_stats_by_district.csv`, `street_canopy_response.csv`, `street_surface_classes.csv`, `street_downscaling_validation.csv` (the scale-step test of the sharpening), `street_sharpening_slopes.csv` (slopes of the detail model with their leave-one-district-out range) | Street level |

Additions from the literature review (steps 15-19; methodology section 15):

| File | Use |
|---|---|
| `emissivity_sensitivity.csv`, `emissivity_sensitivity_districts.csv`, `emissivity_summary.json` | Metal-roof emissivity scenarios: hotspot area, share kept, district ranking, field-check candidates |
| `cool_surfaces.csv`, `cool_surfaces.json`, `hotspot_levers.csv` | Cool roofs / cool paving / trees by scope; first lever per hotspot patch (patch = label of `persistent_hotspot` > 0, 8-connected) |
| `vulnerability_by_district.csv`, `rule_3_30_300_by_district.csv`, `vulnerability_summary.json` | Age shares, vulnerability-weighted priority, 3-30-300 by district |
| `drivers_experiment.csv`, `drivers_experiment.json` | Model with sky view factor and shadows, three validation schemes |
| `utfvi_classes.csv`, `literature_benchmarks.csv`, `benchmarks_summary.json` | UTFVI classes; our numbers next to published ones, with sources |

Rasters (30 m, EPSG:32642): `emissivity_lst_shift_c`, `emissivity_hot_frequency`, `qa_reject_share`,
`cool_roofs_delta_c`, `cool_paving_delta_c`, `cool_roofs_model_delta_c`, `sky_view_factor`, `utfvi`.
Vector: `vulnerability_grid.geojson`, the 300 m priority cells with `vulnerability_score`, `S`,
`children_u5`, `elderly_65plus`, `sensitive_sites`, `rule3_share`, `rule30_share`, `rule300_share`,
`canopy_nbhd`. Report: `reports/research_additions.md`.

Second review (steps 20-21; methodology section 16). Step 9's `park_cooling.csv` is unchanged; the
new park tables are called `park_cards*`.

| File | Use |
|---|---|
| `park_cards.csv` | One row per green space of >= 0.5 ha (`park_id`): `name`, `kind` (park / woodland / cemetery), `district`, `card` (cools / no measurable cooling / unresolved), `action`, `area_ha`, `width_m`, `lsi`, `fd`, `canopy_share`, `shade_13_share`, `shade_day_share`, `shaded_ha_13`, `refuge_class`, `water_share`, `ndvi_mean`, `ndvi_trend_per_decade`, `greenness_falling`, `resolved`, `cools`, `park_anomaly_c`, `contrast_c` with `contrast_ci_low/high` (rings within 300 m minus park), `cooling_intensity_c`, `cooling_distance_m`, `gradient_c_per_100m` (only where `cools`), `profile_shape`, `residents_300m`, `residents_in_reach` |
| `park_cards_profiles.csv` | Mean anomaly of the park (ring 0) and of 30 m rings out to 510 m, per park |
| `park_cards_by_size.csv`, `park_cards_by_canopy.csv`, `park_cards_by_ndvi.csv` | Share of measurable parks that cool and median cooling, by class |
| `park_cards_access_by_district.csv` | Share of residents within 300 m of any 1 ha green, of a cooling park, of a shaded refuge; within 800 m of a shaded refuge; inside a measured reach |
| `park_cards_summary.json` | All headline numbers, regressions, size-threshold fit, literature values |
| `park_refuges.csv` | Heatwave refuges ranked by shaded ground at 13:00 (`refuge_class`: shaded refuge >= 50 % shade, part shade >= 25 %, open) |
| `sensitive_sites_nearest_refuge.csv` | Each school, kindergarten, clinic, hospital (`feature_id` as in `sensitive_sites.geojson`): nearest shaded park, `distance_m`, `within_10_min_walk` (<= 800 m) |
| `green_norm_by_district.csv`, `green_norm_summary.json` | Public / broad / active green and NDVI green cover per resident, gap to 17 m2 in ha, flags against 17 and 10.2 m2, the thesis's 2022 values, walkable shares |

Rasters: `park_cooling_reach_c` (cooling intensity of the park whose measured reach covers the pixel),
`green_per_resident_800m` (m2 of public green within 800 m per resident within 800 m).
Vector: `park_cards.geojson` (the park polygons with the columns of `park_cards.csv`).
Web: `web/measure_notes.json`. For each layer id of `manifest.json`: `measures`, `time`, `kind`
(measured / modelled / index) and `not_shown`. It also holds a park note and the labelling rule; the
dashboard can show these as each layer's caption. Report: `reports/parks_and_green_norm.md`.

## 5. Point and district queries from Python

```python
from uhi.query import point_profile, district_profile   # run with ml/ as the working directory
point_profile(69.2812, 41.2579)    # lon, lat
district_profile("Sergeli")
```

`point_profile` returns the district, every layer value at the point (including the modelled 10 m
street-level anomaly, shade and tree canopy, and the MODIS afternoon, evening and night anomalies),
LST and anomaly by date, the hotspot the point lies in (or the nearest one), its 300 m priority cell
with the recommended action, and the factor contributions. It reads only `ml/outputs/`.

## 6. Wording that must stay with the numbers

- "Land surface temperature at about 11:04 local time", never "air temperature".
- Factor contributions and scenarios: "model-implied association", never "will reduce by".
- Priority: "screening for where to look first", not a budget decision.
- Street level (10 m): "modelled", never "measured". No thermal sensor finer than Landsat exists.
- Shade: "geometric shade on a clear 15 July", not thermal comfort.
- Night: "MODIS, 1 km: neighbourhoods, not blocks"; surface temperature, not air temperature.
