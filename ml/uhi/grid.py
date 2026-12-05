"""The single analysis grid shared by every raster in the project.

The grid is the study-area rectangle snapped outwards to the native Landsat
30 m pixel lattice in EPSG:32642, so Landsat windows are read without any
resampling. Landsat Level-2 pixel edges sit at 15 m + k * 30 m in UTM.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from affine import Affine
from pyproj import Transformer

from . import config as C


@dataclass(frozen=True)
class Grid:
    left: float
    bottom: float
    right: float
    top: float
    res: float = C.PIXEL

    @property
    def width(self) -> int:
        return int(round((self.right - self.left) / self.res))

    @property
    def height(self) -> int:
        return int(round((self.top - self.bottom) / self.res))

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0.0, self.left, 0.0, -self.res, self.top)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.left, self.bottom, self.right, self.top

    def profile(self, dtype: str, nodata, count: int = 1) -> dict:
        return dict(
            driver="GTiff", height=self.height, width=self.width, count=count, dtype=dtype,
            crs=C.CRS, transform=self.transform, nodata=nodata, compress="deflate",
            predictor=3 if "float" in dtype else 2, tiled=True, blockxsize=256, blockysize=256,
        )

    def coarsen(self, factor: int) -> "Grid":
        """Grid of factor x factor blocks; the extent is trimmed to a whole number of blocks."""
        h = (self.height // factor) * factor
        w = (self.width // factor) * factor
        return Grid(self.left, self.top - h * self.res, self.left + w * self.res, self.top, self.res * factor)


def _snap(v: float, down: bool, res: float = C.PIXEL, origin: float = 15.0) -> float:
    k = (v - origin) / res
    return origin + (math.floor(k) if down else math.ceil(k)) * res


def make_grid() -> Grid:
    tr = Transformer.from_crs("EPSG:4326", C.CRS, always_xy=True)
    w, s, e, n = C.BBOX_LONLAT
    xs, ys = tr.transform([w, w, e, e], [s, n, s, n])
    return Grid(_snap(min(xs), True), _snap(min(ys), True), _snap(max(xs), False), _snap(max(ys), False))


GRID = make_grid()


def block_reduce(a: np.ndarray, factor: int, func=np.nanmean) -> np.ndarray:
    """Aggregate a 2-D array over factor x factor blocks (trailing rows/cols are trimmed)."""
    h = (a.shape[0] // factor) * factor
    w = (a.shape[1] // factor) * factor
    v = a[:h, :w].reshape(h // factor, factor, w // factor, factor).swapaxes(1, 2).reshape(h // factor, w // factor, -1)
    return func(v, axis=-1)
