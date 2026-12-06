# Reference tables transcribed from published studies

Small tables copied by hand from the papers below, so that the pipeline can repeat their analysis next to
ours (steps 10b and 12c). Nothing here trains the model or feeds the map. Each number was checked against a
second number in the same source (see `tests/test_core.py::test_reference_tables_are_internally_consistent`).

| File | Source | What it holds |
|---|---|---|
| `mukhamedjanov_2024_green_spaces.csv` | Mukhamedjanov, A., Isamukhamedova, D., Tang, B.-S. (2024). Green Spaces for Summer Cooling: Case Study of Tashkent, Uzbekistan. *International Review for Spatial Planning and Sustainable Development C* 12(2), 163-180. https://doi.org/10.14246/irspsd.12.2_163 (Table 1, Table 2 and its appendix) | 30 public green spaces of Tashkent visited in June, July and August 2022: total, green and paved area, tree-canopy area and share, and the "contrast" between the air temperature measured at 1.5 m on a shaded path at 12:00-15:00 and the forecast for the day (positive: warmer than the forecast) |
| `fayzullaev_2024_districts.csv` | Fayzullaev, S. (2024). Kentsel yeşil alanların değişimlerinin, yeterliliklerinin ve erişilebilirliklerinin değerlendirilmesi: Taşkent örneği [English title in the thesis: Evaluation of the changes, adequacies and accessibilities of urban green areas: the case study of Tashkent]. MSc thesis, Akdeniz University, Antalya (Table 4.3) | The twelve districts: population in 2022, area, and green area on the Landsat scene of 7 June 2022 (NDVI above 0.33, farmland of OpenStreetMap removed) |

Limits to keep in mind

- The field study does not publish the coordinates of its 30 sites, only a map; they cannot be matched to our
  rasters one by one. The comparison is between slopes (degrees per 10 points of canopy), not between places.
- Its reference temperature is a weather forecast, its thermometer is accurate to 1 deg C, and each site was
  visited once a month.
- District names are written as in our `districts.geojson`.
