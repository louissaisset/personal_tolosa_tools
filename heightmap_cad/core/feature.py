"""A feature pairs a shape (footprint) with a height definition."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np

from ..geometry import SHAPES, Shape
from ..heights import HEIGHTS, HeightDefinition
from .grid import Grid

__all__ = ["Feature", "FeatureRaster"]


@dataclass
class FeatureRaster:
    """A feature rasterized on a grid window.

    ``heights`` holds valid values only where ``mask`` is True (NaN elsewhere).
    """

    window: tuple[slice, slice]
    mask: np.ndarray
    heights: np.ndarray


@dataclass
class Feature:
    """A footprint plus a height definition, as one item of a project."""

    shape: Shape
    height: HeightDefinition
    name: str = ""
    visible: bool = True
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def __post_init__(self):
        if not self.name:
            self.name = f"{self.shape.type_label} / {self.height.type_label}"

    def rasterize(self, grid: Grid) -> FeatureRaster | None:
        """Evaluate the footprint and heights at the pixel centers covered by
        the shape's raster bounds (its bounding box, cut to the sector's wedge
        for a sector). Returns ``None`` when no pixel is covered."""
        window = grid.window_for_bounds(self.shape.raster_bounds())
        if window is None:
            return None
        X, Y = grid.pixel_centers(window)
        mask = np.asarray(self.shape.contains(X, Y), dtype=bool)
        heights = np.full(X.shape, np.nan)
        if mask.any():
            heights[mask] = self.height.evaluate(X[mask], Y[mask], self.shape)
        return FeatureRaster(window, mask, heights)

    def copy(self, new_id: bool = True) -> "Feature":
        return Feature(self.shape.copy(), self.height.copy(), self.name, self.visible,
                       uuid.uuid4().hex[:12] if new_id else self.id)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "visible": self.visible,
                "shape": self.shape.to_dict(), "height": self.height.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "Feature":
        kw = {}
        if "id" in data:
            kw["id"] = data["id"]
        return cls(shape=SHAPES.create(data["shape"]), height=HEIGHTS.create(data["height"]),
                   name=data.get("name", ""), visible=data.get("visible", True), **kw)
