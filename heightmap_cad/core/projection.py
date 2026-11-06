"""Local oblique stereographic projection centered on a longitude/latitude."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np
from pyproj import CRS, Transformer

__all__ = ["Projection"]


@dataclass(frozen=True)
class Projection:
    """``+proj=stere +lat_0=<lat> +lon_0=<lon> +k=1 +x_0=0 +y_0=0 +ellps=WGS84``.

    The local plane's origin ``(0, 0)`` is the projection center, x points
    east and y north, in meters.
    """

    lon_0: float = 0.0
    lat_0: float = 0.0

    def __post_init__(self):
        if not (math.isfinite(self.lon_0) and -180.0 <= self.lon_0 <= 180.0):
            raise ValueError(f"lon_0 must be in [-180, 180], got {self.lon_0}")
        if not (math.isfinite(self.lat_0) and -90.0 <= self.lat_0 <= 90.0):
            raise ValueError(f"lat_0 must be in [-90, 90], got {self.lat_0}")

    @property
    def proj4(self) -> str:
        """PROJ string of the projection."""
        return (f"+proj=stere +lat_0={self.lat_0!r} +lon_0={self.lon_0!r} "
                "+k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs")

    @cached_property
    def crs(self) -> CRS:
        """The projection as a :class:`pyproj.CRS`."""
        return CRS.from_proj4(self.proj4)

    @cached_property
    def _to_geo(self) -> Transformer:
        return Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)

    @cached_property
    def _from_geo(self) -> Transformer:
        return Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)

    def to_lonlat(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Local plane meters -> WGS84 longitude, latitude (degrees)."""
        return self._to_geo.transform(x, y)

    def from_lonlat(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        """WGS84 longitude, latitude (degrees) -> local plane meters."""
        return self._from_geo.transform(lon, lat)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Projection":
        return cls(**data)
