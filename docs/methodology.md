# Methodology

Challenge 3, Urban Heat Islands: an urban overheating map of Tashkent.
Every number in this document is produced by the code in `ml/uhi/` and can be found in
`ml/outputs/tables/` or in the four generated reports
([validation](../ml/outputs/reports/validation_report.md), [change since 2013](../ml/outputs/reports/trend_report.md),
[second sensor and night](../ml/outputs/reports/modis_report.md), [street level](../ml/outputs/reports/street_level_report.md)).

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
| MODIS daily LST, MOD11A1 (Terra) and MYD11A1 (Aqua) | v6.1, 1 km, day and night | Cross-sensor check; afternoon and night patterns (section 10) | NASA LP DAAC, no restrictions | Planetary Computer STAC, anonymous |
| Sentinel-2 Level-2A | tile 42TWL, 10 m and 20 m, eight clearest scenes of summer 2026 | 10 m predictors of the street-level map (section 11) | Copernicus Sentinel data, free and open | Planetary Computer STAC, anonymous |
| OpenStreetMap | Geofabrik Uzbekistan extract | 12 district boundaries, buildings with heights and levels, roads and named streets, water, green space, land use, schools and hospitals, reference zones | ODbL 1.0, (c) OpenStreetMap contributors | download.geofabrik.de |
| ESA WorldCover | 2021 v200, 10 m | Land-cover shares, validation by class | CC BY 4.0 | ESA public bucket |
| GHSL built-up height and surface | R2023A, 100 m | Building height, built fraction, residential volume | CC BY 4.0, European Commission JRC | JRC open data |
| Meta / WRI global canopy height | v2, about 1 m | Tree canopy share (height >= 3 m), canopy height, tree shade | as stated in the AWS Open Data registry entry | public S3 bucket |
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

## 10. A second sensor, and the rest of the day

Everything above rests on one sensor at one time of day. MODIS on Terra and Aqua (MOD11A1 and
MYD11A1 v6.1) measures the same quantity independently, at 1 km, four times a day. 1,053 daily
tiles were read: every day of June-August 2021-2026 and the date of every Landsat scene of the
archive. A pixel is kept if the quality flags say "produced" with an error of at most 2 K; an
overpass enters a composite if at least 70 % of the city pixels are valid; a composite pixel needs
at least 20 overpasses. Report: [`modis_report.md`](../ml/outputs/reports/modis_report.md).

**Overpass times are read from the data, not assumed.** Terra and Aqua no longer keep their orbits:
between 2021 and 2026 the Terra daytime overpass moved from 11:20 to 09:30 clock time and the Aqua
one from 13:35 to 15:30. The composites are labelled with the mean time actually flown: about
10:45, 14:05, 21:45 and 03:00.

### 10.1 Does MODIS see the same pattern as Landsat?

Landsat LST is averaged to the MODIS pixels (at least 90 % clear) and compared with the MODIS
daytime LST of the same day: 155 pairs since 2013.

| Pairs | Pattern correlation, median | RMSE after removing the bias | Slope |
|---|---|---|---|
| all 155 (up to 5 h apart, view angles up to 65 deg) | 0.63 | 2.3 deg C | 0.87 |
| 21 pairs within 45 minutes and 40 deg of view angle | 0.74 | 2.0 deg C | 0.95 |
| for scale: MODIS Terra against MODIS Aqua on the same day, 352 days | 0.86 | | |

Two instruments with different pixel sizes, algorithms and emissivity sources agree on where the
city is hot about as well as two MODIS instruments agree with each other three hours apart. They do
not agree on the level: Landsat reads warmer, by 1.4 deg C more for every hour it passes later, and
by 4.4 deg C when extrapolated to the same moment. A cold bias of 3-5 K of the MOD11 product over
arid and semi-arid land is documented by its producers (it is why the MOD21 product was created).
This is one more reason to work with anomalies inside a scene and never with absolute degrees.

### 10.2 Afternoon and night

| Overpass | Clock time | Overpasses | City median LST | City minus surrounding land | Spread inside the city (p95 - p05) |
|---|---|---|---|---|---|
| Terra, day | about 10:45 | 360 | 40.9 deg C | +2.8 deg C | 4.3 deg C |
| Aqua, day | about 14:05 | 338 | 45.0 | +3.2 | 5.2 |
| Terra, night | about 21:45 | 339 | 25.0 | +3.2 | 3.5 |
| Aqua, night | about 03:00 | 254 | 21.7 | +2.9 | 3.3 |

Rank correlation of each anomaly pattern with the Landsat late-morning pattern (1 km pixels inside
the city): Terra day 0.68, Aqua day 0.64, Terra night -0.09, Aqua night -0.14. The two daytime
MODIS patterns correlate at 0.91 with each other and the two night patterns at 0.94.

**The afternoon map is the late-morning map. The night map is a different map.**

| Factor (rank correlation, 1 km) | Landsat 11:04 | MODIS 14:05 | MODIS 03:00 |
|---|---|---|---|
| bare soil index | +0.81 | +0.61 | -0.12 |
| NDVI | -0.78 | -0.68 | -0.02 |
| tree canopy | -0.57 | -0.29 | +0.43 |
| albedo | +0.37 | +0.24 | -0.45 |
| road share | -0.24 | +0.04 | +0.50 |
| built volume (footprint x height) | +0.09 | +0.30 | +0.43 |

By day the hot places are bare, dry and bright. At night those places cool quickly, and the warm
places are the dense, sealed, dark centre, which stores the day's heat; the old centre is also the
leafiest part of the city, hence the positive sign for tree canopy, which says nothing about what
trees do at night. Districts change places accordingly: Sergeli and Shayxontohur lead by day,
Yakkasaroy, Mirobod and Chilonzor at night (Chilonzor is 11th of 12 by day and 3rd at night). The
district ranking at 03:00 is unrelated to the Landsat ranking (Spearman -0.14).

Splitting the city into thirds by day (Landsat) and by night (Aqua): 35 km2 are hot by day **and**
warm at night, 110 km2 are hot by day and cool down, 110 km2 are warm at night only.

### 10.3 What this means for the hotspot and priority maps

- 40 % of the persistent-hotspot area is also warm at night: the airfield (84 %), sealed open
  surfaces (74 %) and industrial land and large roofs (43 %). Hotspots on bare ground and dry fields
  are a daytime phenomenon (0 %).
- Of the top decile of the priority index, 18 % of the cells are warm at night; of the 121 robust
  priority cells, one. **The priority index is a daytime index.** It answers "where does shade
  help most people", which is a daytime question. Night-time heat, which matters most for health,
  is concentrated in the centre and needs different measures (less stored heat, ventilation), and
  at 1 km it can be located only by neighbourhood.

`night_anomaly_c` and `warm_at_night` are attached to every priority cell and hotspot for
information. No score uses them: mixing a 1 km night layer into a 300 m daytime index would hide
both.

## 11. Street level

Landsat's thermal detector is 100 m wide: a street, a courtyard or a row of trees is averaged with
whatever surrounds it. This step adds what can honestly be said below that scale, and keeps the
measured and the modelled apart. Report:
[`street_level_report.md`](../ml/outputs/reports/street_level_report.md).

### 11.1 Ingredients at 10 m and 2.5 m

Two grids are nested in the Landsat grid (10 m: 3 x 3 cells per Landsat pixel; 2.5 m: 12 x 12), so
block means are exact.

- **Sentinel-2 L2A**: median of the eight clearest scenes of summer 2026 (17 July to 28 August),
  masked with the scene classification layer: NDVI, bare soil index, broadband albedo.
- **Tree crowns**: the 1 m canopy-height model, as a 2.5 m crown mask (3 m or taller) with heights.
- **Buildings**: 257,067 OpenStreetMap footprints. Height from the `height` tag (0.6 % of buildings)
  or from `building:levels` x 3 m (9.2 %); otherwise the GHSL 100 m mean (77 %) or a default by
  building type (13 %).
- **Roads** (width assumed by class) and **water** from OpenStreetMap.
- **Shadows**: rays are marched across the 2.5 m surface of buildings and crowns for the sun
  position of the Landsat overpass (elevation 60.9, azimuth 135.4 degrees) and for 15 July at 10:00,
  13:00 and 16:00. The sun-position code reproduces the angles in the Landsat metadata within one
  degree.

### 11.2 Sharpening the temperature map

```
10 m map  =  Landsat anomaly interpolated from 90 m  +  detail
detail    =  sum over predictors of  slope * (predictor at 10 m - predictor interpolated from 90 m)
```

A cell with more tree canopy than its surroundings is cooler than its surroundings, in proportion:
linear mixing of surface types. Eight predictors are used: NDVI, albedo, bare soil index, the shares
of tree canopy, building, road and water, and the share of open ground in cast shadow at the
overpass. The slopes are fitted on 52,733 cells of 90 m against the map interpolated from 270 m,
which is the finest scale step at which Landsat itself can say whether the answer is right. The
finished map is corrected until its 90 m block means equal the measurement (RMSE 0.01 deg C).

| Predictor (per unit; shares run from 0 to 1) | Slope, deg C | Range over 12 leave-one-district-out fits |
|---|---|---|
| open ground in cast shadow at the overpass | -11.7 | -12.0 to -11.5 |
| albedo | -14.5 | -15.3 to -14.2 |
| NDVI | -5.2 | -5.3 to -5.1 |
| bare soil index | +2.7 | +2.3 to +2.9 |
| tree canopy share | -2.0 | -2.1 to -2.0 |
| water share | -1.9 | -2.6 to -1.2 |
| road share | -1.2 | -1.3 to -1.1 |
| building share | -0.3 | -0.4 to -0.3 |

### 11.3 Is that allowed? A test where the answer is known

The same procedure is run where the truth exists: fit, predict 90 m cells from the 270 m map, and
compare with Landsat at 90 m. Every district is predicted by a model that has not seen it. The score
is the share of the variation that interpolation misses and the method gets right (0 = no better
than bilinear interpolation).

| Method, 270 m -> 90 m | Sub-cell variance recovered |
|---|---|
| bilinear interpolation | 0 |
| NDVI only (the classic TsHARP sharpening) | 18 % |
| **linear mixing, 8 predictors (used)** | **40 %** (25 % to 51 % by district) |
| LightGBM on the same deviations | 45 % |
| the same linear model with slopes fitted one step up (810 m -> 270 m) | -14 % |
| the usual machine-learning downscaling: LightGBM on levels with neighbourhood context, fitted at 270 m | -0.3 % |

At 810 m -> 270 m the model used recovers 65 % (38 % to 80 % by district).

1. **Sharpening adds real detail**, out of sample, in every district, at both scale steps.
2. **The first version of this step failed the test and was replaced.** A global LightGBM model on
   levels, the common recipe, produced a convincing 10 m map and did not beat interpolation (-0.3 %).
   It learns mostly from neighbourhood context, which does not vary inside a cell.
3. **The slopes get flatter towards the sensor's own resolution**: fitted one step up, they overshoot
   (predicted detail 1.52 deg C against a true 1.11). At 90 m Landsat is already a smoothed
   measurement. The slopes are therefore fitted at the finest testable step, and they are a lower
   bound for what a 10 m thermometer would see: the model's detail is 0.71 deg C where the true one
   is 1.11.
4. **The step from 90 m to 10 m itself cannot be tested.** There the predictors deviate about 2.3
   times more than in the fit. A linear mixing model extrapolates that in proportion; a tree model
   cannot extrapolate at all, which is why the linear one is used although LightGBM scores higher.

### 11.4 What the 10 m map separates

| Surface (10 m cells) | Landsat pixel that contains it | Street-level map |
|---|---|---|
| tree canopy (at least 75 % of the cell) | -3.6 deg C | -4.7 deg C |
| water | -2.1 | -3.3 |
| low vegetation without trees | -3.3 | -3.5 |
| road without trees | -0.2 | +0.1 |
| open, unvegetated, unbuilt | +1.3 | +1.6 |

Inside one 90 m cell the 10 m values differ by 1.1 deg C (median standard deviation).

### 11.5 Shade and streets

On 15 July 22 % of the open ground of the city is in the shade of trees or buildings at 10:00, 17 %
at 13:00 and 27 % at 16:00. Tree crowns cover 14 % of the city.

OpenStreetMap streets are cut into 103,630 pieces of at most 100 m (7,670 km). Each piece carries the
modelled 10 m anomaly, the measured Landsat anomaly, tree canopy and shade within about 15 m of the
centre line, and the residents within 150 m.

- **31 % of the street length has less than 10 % shade; 348 km are both hot (z >= 1) and unshaded.**
- Streets under trees are cooler **in the Landsat measurement**, not only in the model:

  | Tree canopy over the street | < 5 % | 5-15 % | 15-30 % | 30-50 % | > 50 % |
  |---|---|---|---|---|---|
  | Street length, km | 2,761 | 1,793 | 1,490 | 970 | 654 |
  | Landsat anomaly, deg C | +0.6 | -0.1 | -1.2 | -3.2 | -5.4 |

  This is an association (Spearman -0.53): tree-lined streets lie in irrigated, older neighbourhoods.
- **Shade-first priority** of a piece: `100 * (heat * sun * people)^(1/3)`, each from 0 to 1: modelled
  anomaly, share of open ground without shade, residents within 150 m. Roads without pedestrians
  (motorways, trunk roads, links) are left out. The highest-ranking named streets are in the low-rise
  neighbourhoods of Shayxontohur and Olmazor (Farovon, Xonqa, Yangi Jarariq); 708 km are in the top
  decile.
- By district, Bektemir and Sergeli have the least shade (60 % and 57 % of the street length
  unshaded), Mirzo Ulug'bek and Uchtepa the most (14 % and 15 %).

Delivered as `streets_priority.geojson` (the 500 pieces to shade first), `streets_ranked.csv` (named
streets) and vector tiles with every street piece and every building in 3-D
([data contract, section 2a](data_contract.md#2a-vector-tiles-webtileszxypbf)).

## 12. Validation, following the organisers' four stages

| Stage | Check | Result |
|---|---|---|
| Technical | scale factor, units, fill, cloud mask, QA value inventory | formula reproduced from raw DN; 0 pixels outside 15-70 deg C; 55 automated tests |
| Spatial | 7 hot and 7 cool reference zones from the brief, fixed before any temperature was computed | 14 / 14 as expected; 153 of 154 zone-date pairs (the exception: the park under construction) |
| Spatial | WorldCover classes | water -7.2, tree cover -5.7, cropland -0.7, built-up +0.4, grassland +1.3, bare +1.4 deg C |
| Spatial | leafy vs sparse residential blocks at equal building density | 5.2 deg C cooler with >= 30 % canopy than with <= 10 % |
| Spatial | cooling around tree-covered green spaces >= 5 ha | 3.7 deg C cooler inside; detectable up to about 400 m, 0.9 deg C at 60-120 m |
| Temporal | two hold-out scenes | 92.5 % and 91.6 % of hotspot pixels hot again (9 times the base rate); district rank correlation 0.92 and 0.97 |
| Temporal | leave-one-date-out, 9 dates | precision 0.79-0.91 |
| Temporal | any other scene, one command (`uhi.score_scene`) | 2026-08-05, never seen: 90.7 %, lift 8.6 |
| Expert | district ranking vs published 2024-2026 medians | Spearman 0.83-0.90 |
| Added: second sensor | MODIS LST of the same day, 21 pairs within 45 minutes and 40 deg view angle | pattern correlation 0.74; for scale, two MODIS instruments with each other: 0.86 |
| Added: street level | sharpening tested at 270 m -> 90 m on districts left out of the fit | 40 % of sub-cell variance recovered (25-51 % by district); the common ML recipe: -0.3 %, rejected |
| Added: street level | 10 m map averaged back to 90 m against the Landsat composite | RMSE 0.01 deg C |

## 13. Limitations

1. Late-morning surface temperature. Night-time heat, which matters most for health, is not
   observed by Landsat. MODIS shows it at 1 km only, and its pattern is unrelated to the daytime one
   (section 10): the hotspot map and the priority index are daytime products. Air temperature can
   differ strongly from LST, especially under trees.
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
11. The 10 m street-level map is modelled. No thermal sensor finer than Landsat exists to check it
    against; the method is tested one scale step up, and the step to 10 m is an extrapolation whose
    contrasts are understated by construction.
12. Only 10 % of buildings carry a height in OpenStreetMap. Building shadows are approximate; tree
    shade comes from 1 m data. Shade is geometric, for a clear 15 July; it is not thermal comfort.
13. Sentinel-2 is a summer-2026 composite and the Landsat anomaly a 2021-2026 mean: places rebuilt in
    between are inconsistent in the street-level map.
14. MODIS pixels are 1 km and view angles reach 65 degrees. Terra and Aqua drift: a 2021-2026
    composite mixes overpass times about two hours apart. MOD11 reads several degrees colder than
    Landsat over this kind of land; only patterns are compared.

## 14. What is ours, what is reused, what was AI-assisted

| Component | Status |
|---|---|
| Landsat C2 L2 surface temperature, WorldCover, GHSL, canopy height, DEM, OSM | reused open data, see section 2 |
| numpy, scipy, pandas, rasterio, geopandas, scikit-learn, LightGBM, shap, statsmodels, QuackOSM | reused open-source libraries |
| MODIS MOD11A1 / MYD11A1, Sentinel-2 L2A | reused open data, see section 2 |
| Scale factor, QA_PIXEL bit definitions, index formulas, Liang albedo coefficients, Getis-Ord Gi*, Theil-Sen, Mann-Kendall, Benjamini-Hochberg, MODIS quality flags, Sentinel-2 albedo weights (Bonafoni and Sekertekin 2020), TsHARP sharpening (as a baseline), NOAA solar position equations, Mapbox Vector Tile specification 2.1 | published methods, implemented in this repository |
| Windowed download on the Landsat lattice, anomaly and persistence rule, hold-out design, dasymetric population, spatial validation scheme, grouped SHAP, priority index with weight sensitivity, canopy scenarios, fixed-baseline change analysis, reference-zone validation, cross-sensor check with overpass times read from the product, day/night classes, linear-mixing sharpening with a leave-one-district-out scale-step test, shade model on a 2.5 m surface, shade-first street priority, dependency-free vector-tile writer | designed and implemented for this project |
| Code, tests and documentation in `ml/` and `docs/` | written with an AI coding assistant (Claude Code, Anthropic) under the direction of the team; see the README for the full disclosure |

No third-party code was copied into the repository.

## 15. Additions from the literature review

A review of 67 recent papers (2025-2026, including six on Tashkent and Uzbekistan) led to five
optional steps. They read the published outputs and change none of them. Run them with
`python -m uhi.pipeline --from 15 --to 19`. All numbers are collected in
[`research_additions.md`](../ml/outputs/reports/research_additions.md).

**15. Metal roofs (`s15_emissivity`).** The product's emissivity comes from ASTER GED. Sheet-metal
roofs emit less and are reported too cold: Dalenberg (2026) found false cold spots of this kind in
Bukhara and Samarkand, using the same product. To test this, LST was recomputed from the product's
own radiance layers (`ST_TRAD`, `ST_URAD`, `ST_DRAD`, `ST_ATRAN`). With the product emissivity, the
recomputation matches `ST_B10` to within 0.2 deg C. The roof share of each pixel was then given
emissivity 0.83 or 0.74 (Dalenberg's equation 7), and the hotspot rule was run again unchanged.
- If large roofs (>= 2000 m2) are metal, hotspot area grows from 22.1 to 27.0-30.2 km2.
- 79-84 % of the published hotspots stay, and the district ranking holds (Spearman 0.98-0.99).
- The extreme bound, every roof metal at 0.74, gives 43.8 km2.
- The published map is therefore conservative over industrial roofs. The new candidates are a
  field-check list in `emissivity_summary.json`.
- Unlike in Bukhara and Samarkand, QA_PIXEL does not misfire over Tashkent's roofs: 0.27 % of scenes.

**16. Cool roofs and cool paving (`s16_cool_surfaces`).** Two independent estimates were made:
- a surface energy balance, dT = dA K_down / H, with K_down 862 W/m2 at the overpass and
  H 15-25 W/m2/K;
- the drivers model, re-predicted with the higher albedo.

Coating all roofs to albedo 0.6 lowers the late-morning city surface temperature by 3.2 deg C by the
energy balance (2.6-4.3 over the H bracket), or 2.2 deg C by the model. +10 pp of canopy gives 1.2 deg C.
Per 10 % of area treated, the two levers are of the same order across the city. Inside hotspots,
trees do more per hectare. `hotspot_levers.csv` names the lever with the largest expected cooling for
each hotspot: cool roofs for 150 patches, trees for 60. This is daytime surface temperature. Air
temperature responds far less: Zhang et al. (2025) model -0.68 deg C for Central Asia.

**17. Vulnerability and 3-30-300 (`s17_vulnerability`).**
- WorldPop 2026 age structures give the shares of children under 5 (12.3 %) and of people 65+ (5.9 %).
- Weighting the priority index by these groups barely changes it (Spearman 0.999). The age shares
  are almost constant within each district (SD < 0.3 percentage points), because WorldPop spreads
  census proportions. This layer compares districts; it does not locate single blocks.
- The 3-30-300 rule, as the share of residents for whom each part holds:
  - 92.5 % have three trees near home (approximated as >= 150 m2 of crown in the 90 m block);
  - 15.2 % live with 30 % canopy within about 250 m;
  - 31.0 % live within 300 m of a green space of 1 ha or more;
  - 6.8 % meet all three.
- Sergeli and Bektemir are furthest from the rule.

**18. Sky view factor and shadows (`s18_drivers`, experiment).** Three factors were computed at
10 m from building heights and the 1 m canopy model, using the cache of step 12:
- sky view factor;
- shadow on open ground at the overpass;
- shade over the day.

With all three added, spatial-block R2 rises from 0.867 to 0.885 (RMSE 1.15 -> 1.07 deg C), and
leave-one-district-out R2 from 0.832 to 0.853. Part of the shadow gain is a property of the 11:04
hour. The published model is not replaced. NDMI is not added, because for Landsat 8/9 it equals
-NDBI.

**19. UTFVI and benchmarks (`s19_benchmarks`).**
- The strongest UTFVI class covers 1.0 % of city land, and 98 % of it lies inside our persistent
  hotspots.
- Studies reproduced with their own definitions:
  - Yunusobod July LST 2021-2025 is 45.75 deg C, against 45.8 deg C published (Bulgakova et al. 2026);
  - the urban-vegetated surface heat island for 2025 is 8.4 deg C, against 7.48 deg C (Muslimbekov
    et al. 2026; our two scenes are late July and August, theirs a June-August composite).
- Effect sizes against the literature: canopy -1.26 (model) and -0.99 (no model) deg C per +10 pp,
  against -0.6 to -1.2 (128-study review) and -0.4 to -3.2 for arid NW China (Lian et al. 2026).
- Trees are 7.0 deg C cooler than grass here, which supports trees, not lawns (Guo et al. 2026).
- `literature_benchmarks.csv` lists every comparison with its source.

## 16. Parks that cool, green space per resident, surface vs felt heat

A second review of 45 papers (including a Tashkent MSc thesis on green-space adequacy and a field
study of 30 Tashkent green spaces) led to two more optional steps. Like steps 15-19 they read the
published outputs and change none of them: `python -m uhi.pipeline --from 20 --to 21`. All numbers
are collected in [`parks_and_green_norm.md`](../ml/outputs/reports/parks_and_green_norm.md).

**20. A card for every park (`s20_parks`).** Extends the validation check of step 9 (113 green
spaces of 5 ha or more, mean anomaly) to every park, garden, wood and cemetery of 0.5 ha or more,
scene by scene.
- Units: OSM polygons, touching ones merged; 427 units, 1,479 ha.
- Profile: mean LST anomaly of the park and of 30 m rings out to 510 m. Rings exclude water and other
  green land; every outside pixel belongs to its nearest park only. Computed on each of the 9 build
  dates, then averaged.
- Cooling intensity and distance: first turning point of a cubic fit over 0-300 m (Cai et al. 2023,
  Zhengzhou). A park "cools" when the 95 % bootstrap interval over dates of (rings within 300 m
  minus park) is above zero and the park is cooler than its first 60 m (the Mexicali null rule;
  Garcia-Haro et al. 2025).
- Resolution: a park whose largest inscribed circle is narrower than 100 m (the thermal sensor's
  footprint) is "unresolved", never "not cooling". 299 of the 427 units are unresolved, mostly tree
  belts.
- Results: 81 of the 128 measurable units cool. Median intensity 3.8 deg C, median reach 243 m
  (Zhengzhou: 3.22 deg C and 194 m).
- What decides it is what a park is made of. Every measurable unit with at least 50 % tree canopy
  cools; below 30 % fewer than a third do. Standardised regression: canopy 0.64, ln(area) 0.21, shape
  0.01. With current NDVI included, NDVI takes over (0.71), because the canopy map predates parks
  planted after 2020. The size threshold of efficiency (TVoE) is not significant (p = 0.26), so no size
  rule is claimed. This agrees with the Tashkent field study (best cooling above 75 % canopy;
  Mukhamedjanov et al. 2024).
- Access: 31 % of residents live within 300 m of any green space of 1 ha (step 17), 11 % within
  300 m of one that measurably cools.
- Card per park: class, suggested action, and "check irrigation" where NDVI has fallen by 0.10 or
  more per decade since 2013 (70 units).

**Surface vs felt heat.** Surface temperature is not air temperature. In Perth, parks were 10-15 deg C
cooler at the surface but no cooler in the air, except the largest (Grace et al. 2025). In Taipei,
radiant heat was higher inside parks than outside where shade was missing (Hung et al. 2026). So:
- Heatwave refuges are ranked by shaded ground at 13:00 (10 m shade of step 12), not by lawn or
  surface temperature: `park_refuges.csv`.
- Every school, kindergarten, clinic and hospital gets its nearest shaded park:
  `sensitive_sites_nearest_refuge.csv`. 65 % are within 800 m; the median distance is 545 m.
- `web/measure_notes.json` gives the wording for every map layer: what it measures, the time of
  day, measured or modelled, and what it does not show. Every temperature on the map says
  "surface" and the time; anything at 10 m says "modelled".

**21. Green space per resident against the national norm (`s21_green_norm`).** The planning code
ShNQ 2.07.01-03* (article 82) sets 17-19 m2 of general-use green space per resident for large cities
on plains and foothills. It allows up to 30-40 % less where housing has private plots (floor
10.2 m2). The figures are quoted from Fayzullaev (2024) and must be checked against the official text.
- Three measures:
  - OSM public green: parks, gardens, woods, recreation grounds;
  - a broad variant that adds squares, boulevards and grass strips;
  - active green: public green with at least 10 % tree canopy, the thesis's definition.
- Population: official 2025 figures. Sensitivity at 4 million residents (ADB estimate).
- City results: 4.1 m2 per resident (broad 8.4, active 3.4).
- The thesis found 8.87 and 3.51 m2 for 2022; our broad and active measures reproduce both.
- District ranking of NDVI green cover against the thesis: Spearman 0.92.
- Every district is below 17 m2 on the public-green measure; three reach it on the broad measure
  (Sergeli, Yashnobod, Bektemir). Olmazor, Yangihayot, Mirobod, Sergeli, Shayxontohur and Uchtepa
  have less than 3 m2.
- Reaching 17 m2 needs about 4,000 ha of new public green.
- Districts with less green per resident are hotter (Spearman -0.63 with the median anomaly,
  p = 0.03).
- A raster gives public green within 800 m (10 minutes on foot) per resident within 800 m.
