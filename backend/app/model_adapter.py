"""What-if adapter: tree-canopy scenarios of the ML pipeline.

The model (LightGBM on 51 features of 90 m cells and their 150-500 m surroundings, ml/uhi/s06_model.py)
is not re-run per request: a scenario changes the canopy of a cell *and of its neighbours*, adds canopy
only where it physically fits and moves the co-varying spectral features, which needs the 30 m input
layers (ml/uhi/s08_scenarios.py). The pipeline therefore publishes the re-predicted change for
+5, +10 and +20 percentage points of tree canopy, and this adapter reads it:

  district        -> data/whatif.json   (curve with the spread of the five spatial-fold models, tree count)
  any set of cells -> grid.geojson      (wi5 / wi10 / wi20 = zonal mean of the scenario rasters per 300 m cell)

Values between the modelled steps are linearly interpolated (0 pp = no change).
"""
from __future__ import annotations

import numpy as np

LABEL = "model-implied association for late-morning land surface temperature, not a forecast"


class ScenarioAdapter:
    def __init__(self, drivers: dict, whatif: dict, grid: dict[str, dict]):
        self.grid = grid
        self.whatif = whatif
        self.steps = [float(s) for s in whatif["steps"]]  # [0, 5, 10, 20]
        self.model = {
            "kind": "lightgbm-scenarios", "name": drivers["model"]["name"], "r2_cv": drivers["model"]["r2_cv"],
            "rmse_c": drivers["model"]["rmse_c"], "cv": drivers["model"]["cv"], "n_cells": drivers["n"],
            "n_features": drivers.get("n_features"), "lever": whatif["lever"], "steps_pp": self.steps,
            "note": "precomputed re-predictions of the trained model; values between steps are interpolated",
        }

    def info(self):
        return self.model

    @property
    def max_pp(self) -> float:
        return self.steps[-1]

    def _at(self, pp: float, values: list[float]) -> float:
        return float(np.interp(pp, self.steps, values))

    def predict_district(self, name: str, ids: list[str], pp: float):
        curve = self.whatif["districts"][name]
        get = lambda k: self._at(pp, [r[k] for r in curve])  # noqa: E731
        base = float(np.mean([self.grid[i]["lst_core_mean"] for i in ids]))
        d = get("lst_delta_c")
        return {"model": self.info(), "scope": name, "n_cells": len(ids), "canopy_pp": pp, "lst_base_c": round(base, 2),
                "lst_delta_c": round(d, 2), "lst_new_c": round(base + d, 2), "interval_c": [round(get("lo"), 2), round(get("hi"), 2)],
                "trees": int(round(get("trees"), -2)), "label": LABEL}

    def predict_cells(self, ids: list[str], pp: float):
        cells = [self.grid[i] for i in ids if i in self.grid]
        base = [c["lst_core_mean"] for c in cells if c.get("lst_core_mean") is not None]
        deltas = [self._at(pp, [0.0] + [c[f"wi{int(s)}"] for s in self.steps[1:]]) for c in cells
                  if all(c.get(f"wi{int(s)}") is not None for s in self.steps[1:])]
        if not base or not deltas:
            return None
        b, d = float(np.mean(base)), float(np.mean(deltas))
        return {"model": self.info(), "scope": "cells", "n_cells": len(deltas), "canopy_pp": pp, "lst_base_c": round(b, 2),
                "lst_delta_c": round(d, 2), "lst_new_c": round(b + d, 2), "interval_c": None, "trees": None, "label": LABEL}


def load_adapter(drivers: dict, whatif: dict, grid: dict[str, dict]):
    return ScenarioAdapter(drivers, whatif, grid)
