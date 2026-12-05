# Methodology

Challenge 3, Urban Heat Islands: an urban overheating map of Tashkent.
Every number in this document is produced by the code in `ml/uhi/` and can be found in
`ml/outputs/tables/` or in the two generated reports
([validation](../ml/outputs/reports/validation_report.md), [change since 2013](../ml/outputs/reports/trend_report.md)).

## 1. What is measured, and what is not

The product maps **land surface temperature (LST)**: the radiative temperature of roofs, asphalt,
soil and tree crowns as seen by Landsat 8 and 9 at about **11:04 local time** (06:04 UTC). It is not
air temperature and not the daily maximum. On the dates used, the city-median LST is 10 to 13 deg C
above the air temperature reported for the airport station at the same hour.

Because the absolute level depends on the weather of the day, all analysis is done on the
**anomaly**: LST minus the median of the in-city land pixels of the same scene. A threshold in
degrees is never carried from one date to another.

## 2. Data

| Data | Version, resolution | Used for | Licence | Access |
|---|---|---|---|---|
| Landsat 8/9 Collection 2 Level-2 (`ST_B10`, `SR_B2-B7`, `QA_PIXEL`, `ST_QA`, `ST_EMIS`, `ST_CDIST`) | WRS-2 path 154 / row 031, 30 m grid (thermal band acquired at 100 m) | LST, cloud mask, NDVI, NDBI, MNDWI, BSI, albedo | USGS, public domain | Microsoft Planetary Computer STAC, anonymous |
| OpenStreetMap | Geofabrik Uzbekistan extract | 12 district boundaries, buildings, roads, water, green space, land use, schools and hospitals, reference zones | ODbL 1.0, (c) OpenStreetMap contributors | download.geofabrik.de |
| ESA WorldCover | 2021 v200, 10 m | Land-cover shares, validation by class | CC BY 4.0 | ESA public bucket |
| GHSL built-up height and surface | R2023A, 100 m | Building height, built fraction, residential volume | CC BY 4.0, European Commission JRC | JRC open data |
| Meta / WRI global canopy height | v2, about 1 m | Tree canopy share (height >= 3 m), canopy height | as stated in the AWS Open Data registry entry | public S3 bucket |
| Copernicus DEM | GLO-30 | Elevation | Copernicus DEM licence, attribution required | Planetary Computer |
| Official district population | 2025, 12 districts, 3,112,748 residents | Population exposure | national statistics, taken from a secondary compilation; to be re-checked against stat.uz | `ml/uhi/config.py` |
| WorldPop | R2025A, 2026, constrained, 100 m | Comparison only (see 2.2) | CC BY 4.0 | data.worldpop.org |
| Meteostat hourly, station 38457 | bulk + 2026 file | Air temperature for context only | CC BY-NC 4.0 | meteostat.net |
| Shipilova et al. 2026, supplementary tables | district LST 2024-2026 | External comparison | as on Figshare | `ml/config/published_reference.csv` |

Product identifiers, acquisition times and download timestamps of every scene are stored in
`ml/outputs/tables/scenes.csv` and in each scene's `item.json`. No Google Earth Engine account, API
key or manual download is needed.

### 2.1 Scenes

Eleven scenes with at least 99.8 % of the city clear, each with a fixed role
(`ml/config/scenes.yaml`):

| Role | Dates | Use |
|---|---|---|
| core | 2026-07-20, 2026-07-28, 2026-08-13, 2026-08-21 | current-summer LST map and district LST |
| persist | 2021-07-30, 2022-07-01, 2023-07-12, 2024-07-22, 2025-07-25 | persistence across years |
| hold-out | 2026-08-29, 2025-08-10 | never used to build the map or to train; scored once at the end |

For the change analysis (section 9) every clear summer scene since 2013 is added: 87 scenes.

### 2.2 Three data problems found and how they were handled

1. **District boundaries.** geoBoundaries and HDX COD-AB hold 11 districts; Yangihayot, created in
   2020, is missing. All 12 districts are taken from OpenStreetMap administrative relations.
2. **Population.** WorldPop district totals differ from official statistics by a factor of 0.32
   (Chilonzor) to 3.71 (Bektemir). Exposure therefore uses official district totals, distributed
   within each district in proportion to residential built volume (building footprint x GHSL height,
   large single roofs and industrial land removed). WorldPop is kept only for comparison.
3. **A corrupt file in the public mirror.** `ST_QA` of the 2022-07-01 scene is an HTML error page.
   Auxiliary bands are optional in the code; the bands the analysis depends on are not.

## 3. From digital numbers to degrees Celsius

```
LST [deg C] = ST_B10 * 0.00341802 + 149.0 - 273.15        (DN 0 = fill, set to no-data)
reflectance = SR_Bx * 0.0000275 - 0.2
clear       = (QA_PIXEL & 0b111111) == 0                   bits 0-5: fill, dilated cloud, cirrus, cloud, shadow, snow
water       = QA_PIXEL bit 7
```

Worked example: DN 44947 -> 302.63 K -> 29.48 deg C. The mask is a bit test, not a comparison with
the value 21824, which would silently drop clear water pixels (21952). Water is shown on the map
but left out of the urban baseline. Scenes are read as windows on the native Landsat 30 m lattice in
EPSG:32642; the satellite data are never resampled. City-median LST ranges from 42.8 to 49.9 deg C
between dates; no pixel falls outside 15-70 deg C; the product's own uncertainty band (`ST_QA`) has
a median of 1.6 to 2.2 K.

## 4. Hotspot rule

A pixel is **hot** on a date if its robust z-score is at least 1:

```
z = (LST - median) / (1.4826 * MAD)       median and MAD over in-city land pixels of that scene
```

A **persistent hotspot** is a pixel that is hot on at least 75 % of its clear dates (at least 5
clear dates), in an 8-connected patch of at least 11 pixels (about 1 ha, the size of one native
thermal pixel). "Very hot" uses z >= 2.

Why this rule:

- It is relative to the city on the same day, so a heat-wave scene and a mild scene are comparable.
- Median and MAD are not moved by the cold tail of water and irrigated parks, unlike mean and
  standard deviation.
- Persistence removes what is hot once (a harvested field, a wet day elsewhere); the minimum patch
  size removes objects the thermal sensor cannot resolve.

Result: 233 patches, 22.1 km2, 5.1 % of city land, on average 4.9 deg C above the city median and
13.0 deg C above the tree-canopy reference. About 66,000 residents live inside them.

Sensitivity (`hotspot_rule_sensitivity.csv`): replacing the z-score with "top 10 % of each scene"
gives nearly the same map (Jaccard 0.91). Getis-Ord Gi* at the conventional 95 % level flags 36 %
of the city, because LST is strongly autocorrelated; it is reported but not used as the rule. At
equal area Gi* overlaps the primary rule with Jaccard 0.49: it finds the cores of large hot areas
and drops the small ones.

Each hotspot is labelled with a surface type from independent data: airfield 482 ha, industrial /
commercial / large roofs 829 ha, dense built-up 415 ha, bare ground and dry fields 330 ha, sealed
open surfaces 132 ha, construction sites 22 ha.

## 5. District statistics

For each of the 12 districts and each date: mean, median, 90th and 95th percentile of LST, median
anomaly, hot area and share. The composite row uses the mean LST of the four 2026 scenes and the
persistent-hotspot map. The airfield (4 km2, one hotspot) lies in Sergeli; hotspot area is given
with and without it so that it does not hide the rest of the district: Sergeli has the largest
hotspot share with the airfield (12.9 %), Shayxontohur without it (8.3 %, followed by Yashnobod 6.5 %,
Yangihayot 6.1 % and Sergeli 5.8 %).

## 6. Urban factors and their relationship with LST

Analysis unit: 90 m cells (3 x 3 pixels, close to the native thermal resolution), 52,631 cells.
Target: mean anomaly over the nine build scenes.

Factors (24 at cell level): NDVI, NDBI, MNDWI, bare soil index, albedo (Liang 2001); tree canopy
share and height; WorldCover shares; building footprint share, share of large roofs, GHSL height and
built fraction; road surface share and distance to major roads; industrial land share; water share
and distance; park share and distance; elevation. Nine of them are also averaged over 150, 250 and
500 m neighbourhoods, giving 51 features. Coordinates, district identifiers and anything derived
from the thermal band are excluded.

Three levels of analysis, from simple to flexible:

1. **Rank correlation** with confidence intervals from a bootstrap over 3 km blocks (not over cells,
   which are not independent). Strongest: bare soil index +0.65, NDVI -0.63, NDBI +0.61, tree cover
   -0.50, canopy share -0.47. Building footprint share alone is weak (+0.13).
2. **OLS** on standardised factors with variance inflation factors. NDVI + NDBI explain 45 % of the
   variance; 12 factors 63 %. BSI and NDBI are collinear (VIF 42 and 35), so their individual
   coefficients are not interpreted.
3. **LightGBM** with TreeSHAP. Contributions are summed by physical group, which is stable under
   collinearity inside a group: bare soil and albedo 39 %, vegetation 32 %, built-up 14 %, roads
   8 %, water 5 %, terrain 3 %.

### 6.1 Validation of the model

| Model | Random 5-fold | Spatial blocks 3 km | Leave-one-district-out |
|---|---|---|---|
| OLS: NDVI + NDBI | 0.46 | 0.45 | 0.45 |
| OLS: 12 factors | 0.65 | 0.63 | 0.62 |
| LightGBM, independent data only (no Landsat indices) | 0.87 | 0.67 | 0.52 |
| LightGBM, cell features | 0.86 | 0.79 | 0.76 |
| **LightGBM, cell + neighbourhood** | **0.93** | **0.87** | **0.83** |

R2, out-of-fold. Neighbouring cells are near-duplicates, so random cross-validation is optimistic;
the honest figure for a part of the city the model has not seen is 0.83-0.87 (RMSE 1.15-1.30 deg C
against a target standard deviation of 3.17). On the two hold-out dates the model reaches R2 0.85.

What the model does not do:

- Moran's I of the out-of-block residuals is 0.72 (target: 0.92). The residuals are spatially
  structured: local drivers are missing (irrigation, roof material, traffic, anthropogenic heat).
- SHAP values describe the model, and the model describes associations. Two examples that must not be
  read causally: road share and building height are associated with *lower* late-morning LST. Tall
  buildings shade the ground at 11:04 and main streets in Tashkent are tree-lined; neither means
  that building higher or wider cools the city.
- The spectral indices come from the same sensor and the same overpass as the target. The model
  without them (independent data only) is the stricter test, and it transfers much worse to an
  unseen district (0.52).

## 7. Priority ranking

On a 300 m grid (4,829 cells) three components are ranked from 0 to 1:

- **H, heat**: mean anomaly and hot frequency;
- **E, exposure**: residents per km2;
- **G, green gap**: lack of tree canopy and distance to the nearest green space of at least 1 ha.

`priority = 100 * (H * E * G)^(1/3)`. The geometric mean demands that all three are present: a very
hot place with no residents (the airfield) does not rank high. The top decile of the heat-only
ranking and of the priority ranking overlap with a Jaccard index of only 0.11; this is the difference between
"where it is hottest" and "where cooling helps most people".

Weights are a value judgement, so the ranking is recomputed for 1,000 random weightings (Dirichlet).
Median rank correlation with the equal-weight ranking is 0.86; 121 cells (25 % of the top decile)
stay in the top decile under at least 90 % of the weightings and are marked `robust_priority`. These
are the cells to act on first; the rest of the top decile depends on what the decision-maker values.

Each cell gets one of eight action classes (or "monitor") from simple, documented rules (`s07_priority.py`):
street trees and pocket parks, shade for sealed surfaces, new green space within 300 m, cool roofs
(no irrigation water needed), survey first, protect existing canopy, operational site, temporary
construction site. In the top decile: street trees 397 cells, shade for sealed surfaces 45, new
green space 24. Schools, kindergartens, hospitals and playgrounds (1,924 sites) are scored
separately by the anomaly within 100 m.

## 8. What-if: more tree canopy

For +5, +10 and +20 percentage points of canopy, added only where it fits (not on buildings or
water), the features are recomputed and the model is asked again. Two variants bracket the answer:

| +10 pp canopy, city mean | Change of LST |
|---|---|
| canopy features only (greenness indices unchanged): lower bound | -0.57 deg C |
| canopy plus the co-varying indices moved by their observed slope | -1.22 deg C |
| model-free check: regression inside 3 km blocks with controls | -0.99 deg C (95 % CI -1.07 to -0.90) |

Inside persistent hotspots the model-implied change is larger (-0.8 to -1.8 deg C). The spread over
five models trained on different parts of the city is about 0.1 deg C. A 229-city study reports
about -0.25 deg C per +10 pp on average and less in arid cities; our cross-sectional numbers are
several times larger, because in Tashkent tree canopy comes together with irrigation and with older
low-rise neighbourhoods. The numbers are therefore **an upper bound of what planting alone would
do**, for late-morning surface temperature, with established and irrigated trees.

## 9. Change since 2013

All 87 clear summer scenes of 2013-2026. Over that time the city median itself moved: vegetated land
at the edge was built over (city-mean NDVI fell from 0.31 to 0.25), which makes every unchanged place
look cooler in anomaly terms. Each scene is therefore re-referenced to the median of land whose
NDVI, NDBI and albedo did not change (46 km2); against it the city median rose by 0.67 deg C.

- **Pixel trend**: Theil-Sen slope of the yearly mean anomaly, Mann-Kendall test, false discovery
  rate 5 %. Significant warming on 129 km2 (29 % of the city), significant cooling on 74 km2 (17 %).
- **Emerging hotspots** (hot on <= 25 % of dates in 2013-2017 and >= 75 % in 2022-2026): 5.5 km2,
  mean NDVI change -0.15: farmland and orchards converted to development. **Faded**: 7.9 km2;
  **persistent in both periods**: 11.0 km2.
- **Districts**: Yangihayot +2.0, Uchtepa +1.5, Sergeli +0.9 deg C per decade; Mirobod -0.5,
  Yakkasaroy -0.4.
- **Faded is not the same as fixed.** Only 15 ha of the faded hotspots gained vegetation. 480 ha
  became brighter (albedo +0.03 on average) and lie mostly on industrial land: new or re-roofed
  halls. Sheet metal has a far lower emissivity than the product assumes, so part of this "cooling"
  may be an artefact of the measurement. It is flagged for a check on site, not counted as success.

Events the archive picks up without being told (all confirmed afterwards from public sources):

| Place | What the data show | What happened |
|---|---|---|
| Yangi O'zbekiston Park | -3.7 deg C up to 2020 (vegetated land), **+2.7 in summer 2021**, -5.3 since 2022 | first trees planted 1 May 2021, opened 31 August 2021 |
| Tashkent Metallurgical Plant | -1 to -5 deg C up to 2016 (NDVI 0.5-0.6), **+5.2 in 2017**, about +4 since | construction started February 2017, commissioned December 2020 |
| Alisher Navoi National Park | -8 to -9 deg C, **-2 to -4 in 2018-2022**, -7 to -8 again from 2023 | reconstruction of the park, during which its lake was drained |

For Yangi O'zbekiston Park the comparison with a 300-900 m ring around it gives a
difference-in-differences of -2.5 deg C against the previous land use and -7.3 deg C against the
construction summer. The contrast was already shrinking before 2021, so the first number is not a
clean causal estimate.

## 10. Validation, following the organisers' four stages

| Stage | Check | Result |
|---|---|---|
| Technical | scale factor, units, fill, cloud mask, QA value inventory | formula reproduced from raw DN; 0 pixels outside 15-70 deg C; 37 automated tests |
| Spatial | 7 hot and 7 cool reference zones from the brief, fixed before any temperature was computed | 14 / 14 as expected; 153 of 154 zone-date pairs (the exception: the park under construction) |
| Spatial | WorldCover classes | water -7.2, tree cover -5.7, cropland -0.7, built-up +0.4, grassland +1.3, bare +1.4 deg C |
| Spatial | leafy vs sparse residential blocks at equal building density | 5.2 deg C cooler with >= 30 % canopy than with <= 10 % |
| Spatial | cooling around tree-covered green spaces >= 5 ha | 3.7 deg C cooler inside; detectable up to about 400 m, 0.9 deg C at 60-120 m |
| Temporal | two hold-out scenes | 92.5 % and 91.6 % of hotspot pixels hot again (9 times the base rate); district rank correlation 0.92 and 0.97 |
| Temporal | leave-one-date-out, 9 dates | precision 0.79-0.91 |
| Temporal | any other scene, one command (`uhi.score_scene`) | 2026-08-05, never seen: 90.7 %, lift 8.6 |
| Expert | district ranking vs published 2024-2026 medians | Spearman 0.83-0.90 |

## 11. Limitations

1. Late-morning surface temperature. Night-time heat, which matters most for health, is not
   observed by Landsat. Air temperature can differ strongly from LST, especially under trees.
2. The thermal band is acquired at 100 m and resampled to 30 m by USGS. Objects below about 1 ha are
   blended with their surroundings; this is why the analysis unit is 90 m and patches below 1 ha are
   dropped.
3. Absolute accuracy of the Landsat surface-temperature product is about 2-4 K in the literature
   and has not been validated in Central Asia. Conclusions rest on contrasts within a scene.
4. Emissivity comes from ASTER GED (2000-2008). Metal roofs are reported too cold; surfaces that
   changed since then carry an outdated emissivity. Large roofs are flagged, not corrected.
5. Eleven scenes over six summers for the main map; one overpass time; clear days only.
6. Factor contributions and scenarios are associations in a cross-section, not effects of an
   intervention. Residuals are spatially autocorrelated.
7. Population is modelled from official district totals and building volume. OSM building coverage
   and the 2018 GHSL height are incomplete for the newest developments. District totals come from a
   secondary compilation of official statistics and should be re-checked against the primary source.
8. Canopy height imagery is partly several years old; trees planted recently are missed.
9. The priority index is a screening tool. It says where to look first, not what to build.
10. Air temperature for 2026 dates in `scenes.csv` is model output (flagged in the `air_temp_source`
    column), not a station measurement.

## 12. What is ours, what is reused, what was AI-assisted

| Component | Status |
|---|---|
| Landsat C2 L2 surface temperature, WorldCover, GHSL, canopy height, DEM, OSM | reused open data, see section 2 |
| numpy, scipy, pandas, rasterio, geopandas, scikit-learn, LightGBM, shap, statsmodels, QuackOSM | reused open-source libraries |
| Scale factor, QA_PIXEL bit definitions, index formulas, Liang albedo coefficients, Getis-Ord Gi*, Theil-Sen, Mann-Kendall, Benjamini-Hochberg | published methods, implemented in this repository |
| Windowed download on the Landsat lattice, anomaly and persistence rule, hold-out design, dasymetric population, spatial validation scheme, grouped SHAP, priority index with weight sensitivity, canopy scenarios, fixed-baseline change analysis, reference-zone validation | designed and implemented for this project |
| Code, tests and documentation in `ml/` and `docs/` | written with an AI coding assistant (Claude Code, Anthropic) under the direction of the team; see the README for the full disclosure |

No third-party code was copied into the repository.
