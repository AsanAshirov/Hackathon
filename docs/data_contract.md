# Data contract: what `ml/outputs/` contains

Everything the application shows comes from this folder. File names and field names are stable;
the pipeline rewrites the files in place.

## 1. Map layers: `web/manifest.json` + `web/overlays/*.png`

Every raster layer is delivered twice:

- `web/overlays/<id>.png` - coloured RGBA image in Web Mercator, transparent where there is no data.
  **All overlays share the same bounds**, given once in the manifest.
- `rasters/<id>.tif` - the values (GeoTIFF, EPSG:32642, 30 m), for point queries and GIS users.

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
      "date": "2026-07-20", "role": "core", "note": "..."       // optional
    }
  ],
  "vectors": [{"id": "hotspots", "file": "../vectors/hotspots.geojson", "title": "..."}],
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
`Scenario`, `Change`, `Factors`, `Quality`.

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
| `ndvi_mean`, `ndbi_mean`, `bsi_mean`, `albedo_mean`, `canopy_frac`, `bldg_frac`, `road_frac`, `pop_per_cell` | Urban factors |

## 2. Vectors: `vectors/*.geojson` (EPSG:4326)

| File | Features | Key properties |
|---|---|---|
| `districts_stats.geojson` | 12 districts | `name`, `area_km2`, `lst_mean_c`, `lst_median_c`, `lst_p90_c`, `lst_p95_c`, `anomaly_median_c`, `hot_area_ha`, `hot_share` (0-1), `hot_share_pct`, `very_hot_area_ha`, `population`, `population_in_hotspots`, `canopy_share`, `ndvi_mean`, `mean_priority`, `rank_hot_share`, `rank_anomaly_median`, `scenario_plus10pp_delta_lst_c`, `scenario_plus10pp_trees` |
| `hotspots.geojson` | persistent hotspot patches | `hotspot_id`, `rank_hazard` (1 = worst), `district`, `surface_type`, `area_ha`, `mean_anomaly_c`, `max_anomaly_c`, `mean_hot_frequency`, `population`, `degree_hectares`, `lon`, `lat` |
| `priority_grid.geojson` | 300 m cells | `priority_rank`, `priority_score` (0-100), `priority_class`, `robust_priority` (stays in the top decile under 90 % of random weightings), `H`, `E`, `G` (heat, exposure, green gap; 0-1), `population`, `canopy_frac`, `dist_park_m`, `action_key`, `action` |
| `sensitive_sites.geojson` | schools, kindergartens, hospitals, clinics, playgrounds | `kind`, `name`, `district`, `anomaly_100m_c`, `hot_frequency_100m`, `canopy_share_100m`, `rank_in_kind` |
| `hotspot_change.geojson` | emerging and faded hotspots since 2013-2017 | `change` (`emerging` / `faded`), `district`, `area_ha`, `hot_frequency_early`, `hot_frequency_late`, `anomaly_change_c`, `ndvi_change`, `likely_reason` |
| `reference_zones.geojson` | the brief's hot and cool reference zones | `name`, `expected`, `anomaly_mean_c`, `dates_as_expected` |
| `districts.geojson`, `city.geojson` | boundaries only | `name`, `district_id`, `area_km2` |

District statistics per single date are in `tables/district_stats.csv` (`scope` = a date or `composite`).

## 3. Headline numbers: `web/summary.json`

One file with the numbers for cards and slides: `city`, `data`, `hotspots`, `districts`, `stability`,
`drivers`, `validation`, `priority`, `scenario`, `trends`, `limitations`. The `limitations` list is
meant to be shown in the application as it is.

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

## 5. Point and district queries from Python

```python
from uhi.query import point_profile, district_profile   # run with ml/ as the working directory
point_profile(69.2812, 41.2579)    # lon, lat
district_profile("Sergeli")
```

`point_profile` returns the district, every layer value at the point, LST and anomaly by date, the
hotspot the point lies in (or the nearest one), its 300 m priority cell with the recommended action,
and the factor contributions. It reads only `ml/outputs/`.

## 6. Wording that must stay with the numbers

- "Land surface temperature at about 11:04 local time", never "air temperature".
- Factor contributions and scenarios: "model-implied association", never "will reduce by".
- Priority: "screening for where to look first", not a budget decision.
