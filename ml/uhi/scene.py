"""Turn one downloaded Landsat C2 L2 window into physical quantities.

    LST (deg C)   = ST_B10 * 0.00341802 + 149.0 - 273.15        (DN 0 = fill)
    reflectance   = SR_Bx  * 0.0000275  - 0.2                   (DN 0 = fill), clipped to 0..1
    clear pixel   = QA_PIXEL bits 0-5 all zero                   (fill, dilated cloud, cirrus,
                                                                  cloud, cloud shadow, snow)

The mask is a bitwise test, not a comparison with "clear" values such as 21824:
a value list silently drops water (21952), and the QA "clear" bit (6) alone stays
set for medium-confidence cloud. Water pixels are kept on the map; they are only
left out of the urban baseline statistics.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import rasterio

from . import config as C


def dn_to_celsius(dn: np.ndarray) -> np.ndarray:
    """USGS Collection 2 Level-2 surface temperature: Kelvin = DN * 0.00341802 + 149.0."""
    out = dn.astype("float64") * C.ST_SCALE + C.ST_OFFSET - 273.15
    return np.where(dn == 0, np.nan, out)


def dn_to_reflectance(dn: np.ndarray) -> np.ndarray:
    out = dn.astype("float64") * C.SR_SCALE + C.SR_OFFSET
    return np.where(dn == 0, np.nan, np.clip(out, 0.0, 1.0))


def clear_mask(qa_pixel: np.ndarray) -> np.ndarray:
    """True where none of QA_PIXEL bits 0-5 is set."""
    return (qa_pixel & C.QA_BAD_BITS) == 0


def water_mask(qa_pixel: np.ndarray) -> np.ndarray:
    return (qa_pixel & C.QA_WATER_BIT) != 0


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (a - b) / (a + b)
    return np.where(np.isfinite(out), out, np.nan)


def _read(item_id: str, asset: str) -> np.ndarray | None:
    path = C.RAW / "landsat" / item_id / f"{asset}.tif"
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        return src.read(1)


@dataclass
class Scene:
    item_id: str
    meta: dict
    lst: np.ndarray  # deg C, NaN where not clear
    clear: np.ndarray  # bool
    water_qa: np.ndarray  # bool, QA_PIXEL water bit
    ndvi: np.ndarray
    ndbi: np.ndarray
    mndwi: np.ndarray
    bsi: np.ndarray
    albedo: np.ndarray
    st_unc_k: np.ndarray | None  # ST_QA, Kelvin
    emis: np.ndarray | None
    cdist_km: np.ndarray | None
    qa_pixel: np.ndarray = field(repr=False, default=None)

    @property
    def date(self) -> str:
        return self.meta["datetime"][:10]

    @property
    def tag(self) -> str:
        return self.date.replace("-", "")


@lru_cache(maxsize=64)
def load_scene(item_id: str) -> Scene:
    meta = json.loads((C.RAW / "landsat" / item_id / "item.json").read_text())
    qa = _read(item_id, "qa_pixel")
    st = _read(item_id, "lwir11")
    clear = clear_mask(qa) & (st != 0)
    lst = np.where(clear, dn_to_celsius(st), np.nan).astype("float32")

    refl = {a: np.where(clear, dn_to_reflectance(_read(item_id, a)), np.nan)
            for a in ("blue", "green", "red", "nir08", "swir16", "swir22")}
    blue, green, red, nir, sw1, sw2 = (refl[a] for a in ("blue", "green", "red", "nir08", "swir16", "swir22"))
    ndvi = normalized_difference(nir, red)  # (B5 - B4) / (B5 + B4)
    ndbi = normalized_difference(sw1, nir)  # (B6 - B5) / (B6 + B5)
    mndwi = normalized_difference(green, sw1)  # (B3 - B6) / (B3 + B6)
    bsi = normalized_difference(sw1 + red, nir + blue)  # bare soil index
    # Broadband shortwave albedo, Liang (2001) Landsat coefficients applied to OLI bands 2,4,5,6,7
    albedo = 0.356 * blue + 0.130 * red + 0.373 * nir + 0.085 * sw1 + 0.072 * sw2 - 0.0018

    unc = _read(item_id, "qa")
    emis = _read(item_id, "emis")
    cdist = _read(item_id, "cdist")
    f32 = lambda a: a.astype("float32")  # noqa: E731
    return Scene(
        item_id=item_id, meta=meta, lst=lst, clear=clear, water_qa=water_mask(qa),
        ndvi=f32(ndvi), ndbi=f32(ndbi), mndwi=f32(mndwi), bsi=f32(bsi), albedo=f32(albedo),
        st_unc_k=None if unc is None else np.where(unc == -9999, np.nan, unc * C.ST_QA_SCALE).astype("float32"),
        emis=None if emis is None else np.where(emis == -9999, np.nan, emis * C.EMIS_SCALE).astype("float32"),
        cdist_km=None if cdist is None else np.where(cdist == -9999, np.nan, cdist * C.CDIST_SCALE).astype("float32"),
        qa_pixel=qa,
    )


def robust_center_scale(values: np.ndarray) -> tuple[float, float]:
    """Median and robust sigma (1.4826 * MAD) of the finite values."""
    v = values[np.isfinite(values)]
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med)))
