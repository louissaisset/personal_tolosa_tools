"""Combine features into one height map by per-pixel maximum."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .feature import Feature
from .grid import Grid

__all__ = ["compose", "compose_points", "DEFAULT_NODATA"]

DEFAULT_NODATA = -9999.0


def compose(features: Iterable[Feature], grid: Grid, nodata: float = DEFAULT_NODATA,
            dtype=np.float32, include_hidden: bool = False) -> np.ndarray:
    """Rasterize ``features`` on ``grid`` and keep, per pixel, the highest
    height of all features covering it.

    Edges are sharp (a pixel is covered when its center is inside the
    footprint). Pixels covered by no feature, or whose heights are all NaN,
    get ``nodata``. Hidden features are skipped unless ``include_hidden``.

    Returns an array of shape ``grid.shape`` (rows north to south).
    """
    out = np.full(grid.shape, -np.inf, dtype=np.float64)
    for feature in features:
        if not (feature.visible or include_hidden):
            continue
        r = feature.rasterize(grid)
        if r is None or not r.mask.any():
            continue
        block = out[r.window]
        # NaN heights inside the mask are ignored by fmax
        np.fmax(block, np.where(r.mask, r.heights, -np.inf), out=block)
    out[~np.isfinite(out)] = nodata
    return out.astype(dtype, copy=False)


def compose_points(features: Iterable[Feature], x, y, nodata: float = DEFAULT_NODATA,
                   include_hidden: bool = False) -> np.ndarray:
    """Same rule as :func:`compose` at arbitrary points ``(x, y)`` (arrays of
    equal shape): the highest height of the features covering each point,
    ``nodata`` where none does. Used for cross-sections."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    out = np.full(x.shape, -np.inf)
    for feature in features:
        if not (feature.visible or include_hidden):
            continue
        m = np.asarray(feature.shape.contains(x, y), dtype=bool)
        if m.any():
            out[m] = np.fmax(out[m], feature.height.evaluate(x[m], y[m], feature.shape))
    out[~np.isfinite(out)] = nodata
    return out
