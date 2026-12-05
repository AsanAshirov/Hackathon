"""Run the whole workflow, or a range of steps.

    python -m uhi.pipeline                # everything (downloads ~3 GB on the first run)
    python -m uhi.pipeline --to 9         # the required deliverables only (~0.7 GB)
    python -m uhi.pipeline --from 4       # recompute from the hotspot step using cached data
    python -m uhi.pipeline --only 9

Steps
    0 download ancillary data      5 90 m analysis table              10 trends 2013-2026 (large download)
    1 Landsat windows              6 correlation, OLS, LightGBM+SHAP  11 MODIS: second sensor, afternoon, night
    2 OSM districts and layers     7 priority index                   12 street level: 10 m heat, shade, streets, tiles
    3 layers on the 30 m grid      8 canopy scenarios, three levers   13 web export
    4 LST, hotspots, persistence   9 validation report                14 figures

Steps 10, 11 and 12 are optional and independent of each other; 13 and 14 use whatever has been built.
Three steps have follow-up parts that run right after them: 8b three levers (trees, light roofs, less asphalt),
10b comparison with published Tashkent studies and field measurements, 12b places without shade, car parks,
planting plan, cool walks, 12c parks against the field-measured canopy rule and green space per resident.
"""
from __future__ import annotations

import argparse
import importlib
import time

STEPS = {
    0: "s00_download", 1: "s01_landsat", 2: "s02_osm", 3: "s03_layers", 4: "s04_hotspots", 5: "s05_features",
    6: "s06_model", 7: "s07_priority", 8: "s08_scenarios", 9: "s09_validation", 10: "s10_trends",
    11: "s11_modis", 12: "s12_streets", 13: "s13_export", 14: "s14_figures",
}
FOLLOW_UP = {8: ["s08b_levers"], 10: ["s10b_published"], 12: ["s12b_actions", "s12c_green_spaces"]}  # run right after the step


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--to", dest="stop", type=int, default=max(STEPS))
    ap.add_argument("--only", type=int)
    args = ap.parse_args()
    todo = [args.only] if args.only is not None else [k for k in STEPS if args.start <= k <= args.stop]
    import sys
    argv = sys.argv
    for k in todo:
        for name in [STEPS[k]] + FOLLOW_UP.get(k, []):
            print(f"\n===== step {k}: {name} =====", flush=True)
            t0 = time.time()
            sys.argv = [name]  # the step modules parse their own (empty) command line
            importlib.import_module(f"uhi.{name}").main()
            print(f"===== step {k} ({name}) done in {time.time() - t0:.0f} s =====", flush=True)
    sys.argv = argv


if __name__ == "__main__":
    main()
