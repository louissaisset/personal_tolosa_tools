"""Raster grid on the local plane.

Convention: the grid is centered on ``(center_x, center_y)`` (the projection
origin by default), rows run north to south and columns west to east, and
every value is sampled at the pixel center. The number of pixels is
``ceil(width / res_x)`` by ``ceil(height / res_y)``, so a width that is not a
multiple of the resolution grows to the next whole pixel, symmetrically.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from affine import Affine

__all__ = ["Grid"]


@dataclass
class Grid:
    """North-up raster grid in meters.

    Attributes:
        width, height: Requested extent (m).
        res_x, res_y: Pixel size (m), both positive.
        center_x, center_y: Center of the extent in the local plane (m).
    """

    width: float = 2000.0
    height: float = 2000.0
    res_x: float = 5.0
    res_y: float = 5.0
    center_x: float = 0.0
    center_y: float = 0.0

    def __post_init__(self):
        for name in ("width", "height", "res_x", "res_y"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"Grid.{name} must be > 0, got {value}")
            setattr(self, name, float(value))
        self.center_x = float(self.center_x)
        self.center_y = float(self.center_y)

    # -- size and placement ----------------------------------------------
    @property
    def ncols(self) -> int:
        return max(1, math.ceil(self.width / self.res_x - 1e-9))

    @property
    def nrows(self) -> int:
        return max(1, math.ceil(self.height / self.res_y - 1e-9))

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)`` of the raster."""
        return (self.nrows, self.ncols)

    @property
    def west(self) -> float:
        return self.center_x - self.ncols * self.res_x / 2

    @property
    def north(self) -> float:
        return self.center_y + self.nrows * self.res_y / 2

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Actual raster ``(xmin, ymin, xmax, ymax)`` (pixel edges)."""
        return (self.west, self.north - self.nrows * self.res_y,
                self.west + self.ncols * self.res_x, self.north)

    @property
    def transform(self) -> Affine:
        """Affine pixel -> plane transform (pixel corner convention, as GDAL)."""
        return Affine(self.res_x, 0.0, self.west, 0.0, -self.res_y, self.north)

    # -- coordinates ----------------------------------------------------------
    def x_centers(self, cols: slice = slice(None)) -> np.ndarray:
        j = np.arange(self.ncols)[cols]
        return self.west + (j + 0.5) * self.res_x

    def y_centers(self, rows: slice = slice(None)) -> np.ndarray:
        i = np.arange(self.nrows)[rows]
        return self.north - (i + 0.5) * self.res_y

    def pixel_centers(self, window: tuple[slice, slice] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """2D arrays ``(X, Y)`` of pixel-center coordinates, optionally for a
        ``(rows, cols)`` window."""
        rows, cols = window if window is not None else (slice(None), slice(None))
        return np.meshgrid(self.x_centers(cols), self.y_centers(rows))

    def window_for_bounds(self, bounds) -> tuple[slice, slice] | None:
        """Rows and columns whose pixel centers fall inside ``bounds``.

        Returns ``None`` when no pixel center lies inside.
        """
        xmin, ymin, xmax, ymax = bounds
        c0 = max(0, math.ceil((xmin - self.west) / self.res_x - 0.5 - 1e-9))
        c1 = min(self.ncols - 1, math.floor((xmax - self.west) / self.res_x - 0.5 + 1e-9))
        r0 = max(0, math.ceil((self.north - ymax) / self.res_y - 0.5 - 1e-9))
        r1 = min(self.nrows - 1, math.floor((self.north - ymin) / self.res_y - 0.5 + 1e-9))
        if c1 < c0 or r1 < r0:
            return None
        return (slice(r0, r1 + 1), slice(c0, c1 + 1))

    def coarsened(self, max_pixels: int) -> "Grid":
        """Same extent with pixels enlarged so that neither side exceeds
        ``max_pixels`` (used for fast previews)."""
        f = max(1.0, self.ncols / max_pixels, self.nrows / max_pixels)
        if f == 1.0:
            return self
        cols, rows = self.ncols * self.res_x, self.nrows * self.res_y
        return Grid(width=cols, height=rows, res_x=self.res_x * f, res_y=self.res_y * f,
                    center_x=self.center_x, center_y=self.center_y)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Grid":
        return cls(**data)
