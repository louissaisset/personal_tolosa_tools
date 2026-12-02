"""Height from a GeoTIFF raster: real bathymetry used as background data.

The raster is sampled at each point bilinearly between pixel centres (or by
nearest neighbour). On the raster's own grid both give the pixel values. Its
nodata pixels
(and points outside it) have no value, so they are NaN and the per-pixel
maximum of :func:`heightmap_cad.compose` ignores them: a feature on top of
nodata still shows, and the background shows wherever no feature is higher.

The raster must be in the local oblique stereographic projection centred on
``(lon_0, lat_0)``; :func:`heightmap_cad.io.raster.background_project` checks
this and proposes a reprojected copy when it is not.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import rasterio

from ..registry import param
from .definitions import HeightDefinition, register_height

__all__ = ["RasterHeight", "RasterData", "read_raster"]


@dataclass(frozen=True)
class RasterData:
    """A raster held in memory: heights (NaN = no data), affine and CRS."""

    values: np.ndarray
    transform: Any
    crs_wkt: str


_CACHE: dict[str, tuple[float, RasterData]] = {}


def read_raster(path) -> RasterData:
    """Read band 1 of a GeoTIFF once; reread it when the file changes."""
    p = os.path.abspath(os.fspath(path))
    mtime = os.path.getmtime(p)  # raises FileNotFoundError when missing
    cached = _CACHE.get(p)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    with rasterio.open(p) as src:
        values = src.read(1).astype(float)
        if src.nodata is not None:
            values[values == src.nodata] = np.nan
        values[~np.isfinite(values)] = np.nan
        if src.transform.b != 0 or src.transform.d != 0:
            raise ValueError(f"{p}: rotated rasters are not supported (north-up only)")
        data = RasterData(values, src.transform, src.crs.to_wkt())
    _CACHE[p] = (mtime, data)
    return data


@lru_cache(maxsize=8)
def _transformer(proj4: str, crs_wkt: str):
    from pyproj import Transformer

    return Transformer.from_crs(proj4, crs_wkt, always_xy=True)


@register_height("raster", "Raster (GeoTIFF)")
@dataclass(kw_only=True)
class RasterHeight(HeightDefinition):
    """Heights read from a GeoTIFF, for points given on the stereographic
    plane of ``(lon_0, lat_0)``.

    ``source`` is the GeoTIFF path. ``lon_0``/``lat_0`` must be the project's
    projection centre: the editor keeps them in step with it. Points outside
    the raster, and nodata pixels, get NaN.
    """

    interpolation: str = param("bilinear", kind="choice", choices=("bilinear", "nearest"), label="interpolation",
                               doc="bilinear: smooth on a grid finer than the raster (nearest is used next to "
                                   "nodata); nearest: the raster's pixels as blocks")
    source: str = param("", kind="path", label="GeoTIFF file", file_filter="GeoTIFF (*.tif *.tiff);;All files (*)",
                        doc="Path of the background GeoTIFF")
    lon_0: float = param(0.0, unit="deg", decimals=6, label="plane centre lon", group="Plane (follows the project)",
                         doc="Projection centre longitude of the points sampled (the project's)")
    lat_0: float = param(0.0, unit="deg", decimals=6, label="plane centre lat", group="Plane (follows the project)",
                         doc="Projection centre latitude of the points sampled (the project's)")

    def _proj4(self) -> str:
        from ..core.projection import Projection  # local import: core imports heights

        return Projection(lon_0=self.lon_0, lat_0=self.lat_0).proj4

    def evaluate(self, x, y, shape):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        out = np.full(np.broadcast(x, y).shape, np.nan)
        if not self.source:
            return out
        raster = read_raster(self.source)
        sx, sy = _transformer(self._proj4(), raster.crs_wkt).transform(x, y)
        t = raster.transform
        fc = (np.asarray(sx) - t.c) / t.a  # continuous column, 0 at the west edge
        fr = (np.asarray(sy) - t.f) / t.e
        col = np.floor(fc).astype(np.int64)
        row = np.floor(fr).astype(np.int64)
        v = raster.values
        nrows, ncols = v.shape
        inside = (col >= 0) & (col < ncols) & (row >= 0) & (row < nrows)
        out[inside] = v[row[inside], col[inside]]
        if self.interpolation == "bilinear" and inside.any():
            # weights between the four surrounding pixel centres (edges clamped)
            gc, gr = fc[inside] - 0.5, fr[inside] - 0.5
            c0, r0 = np.floor(gc).astype(np.int64), np.floor(gr).astype(np.int64)
            wx, wy = gc - c0, gr - r0
            c0c, c1c = np.clip(c0, 0, ncols - 1), np.clip(c0 + 1, 0, ncols - 1)
            r0c, r1c = np.clip(r0, 0, nrows - 1), np.clip(r0 + 1, 0, nrows - 1)
            z = ((1 - wx) * (1 - wy) * v[r0c, c0c] + wx * (1 - wy) * v[r0c, c1c]
                 + (1 - wx) * wy * v[r1c, c0c] + wx * wy * v[r1c, c1c])
            ok = np.isfinite(z)  # next to nodata, keep the nearest value
            vals = out[inside]
            vals[ok] = z[ok]
            out[inside] = vals
        return out

    @classmethod
    def from_dict(cls, data: dict):
        # projects saved by the first version kept the path next to "params"
        if "source" in data and "source" not in data.get("params", {}):
            data = {**data, "params": {**data.get("params", {}), "source": str(data["source"])}}
        return super().from_dict(data)
