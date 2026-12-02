"""Hillshading for previews."""

from __future__ import annotations

import math

import numpy as np

__all__ = ["hillshade"]


def hillshade(z: np.ndarray, res_x: float, res_y: float, azimuth: float = 315.0,
              altitude: float = 45.0, z_factor: float = 1.0, nodata=None) -> np.ndarray:
    """Lambertian hillshade in [0, 1] of a north-up height array.

    ``azimuth`` is the light direction in compass degrees (315 = from the
    northwest), ``altitude`` its elevation above the horizon. Nodata pixels
    (and NaN) return NaN.
    """
    z = np.asarray(z, dtype=float).copy()
    invalid = ~np.isfinite(z)
    if nodata is not None:
        invalid |= z == nodata
    if invalid.all():
        return np.full(z.shape, np.nan)
    z[invalid] = np.nanmean(np.where(invalid, np.nan, z)) if invalid.any() else 0.0
    # rows go north -> south, so d/dy(north) = -d/drow
    dz_drow, dz_dcol = np.gradient(z * z_factor)
    dzdx = dz_dcol / res_x
    dzdy = -dz_drow / res_y
    az = math.radians(azimuth)
    alt = math.radians(altitude)
    # light vector (east, north, up)
    lx, ly, lz = math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)
    norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0)
    shade = (-dzdx * lx - dzdy * ly + lz) / norm
    shade = np.clip(shade, 0.0, 1.0)
    shade[invalid] = np.nan
    return shade
