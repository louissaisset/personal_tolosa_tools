"""Height of a coastal structure: the elevations of its own cross-section."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .definitions import HeightDefinition, register_height

__all__ = ["StructureHeight"]


@register_height("structure", "Structure profile")
@dataclass(kw_only=True)
class StructureHeight(HeightDefinition):
    """Elevations of a coastal structure's cross-section swept along its crest
    line (see :mod:`heightmap_cad.geometry.structures`). The levels are
    parameters of the shape. On a shape that is not a structure it gives no
    value (NaN), so the feature does not show."""

    def evaluate(self, x, y, shape):
        f = getattr(shape, "section_height", None)
        if f is None:
            return np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, np.nan)
        return f(x, y)
