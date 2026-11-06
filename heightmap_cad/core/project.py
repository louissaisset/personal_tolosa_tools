"""Project: the whole scene (features, grid, projection, nodata)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .composer import DEFAULT_NODATA, compose
from .feature import Feature
from .grid import Grid
from .projection import Projection

__all__ = ["Project", "PROJECT_FORMAT", "PROJECT_VERSION"]

PROJECT_FORMAT = "heightmap_cad.project"
PROJECT_VERSION = 1


@dataclass
class Project:
    """Everything needed to rebuild and export a height map."""

    features: list[Feature] = field(default_factory=list)
    grid: Grid = field(default_factory=Grid)
    projection: Projection = field(default_factory=Projection)
    nodata: float = DEFAULT_NODATA

    # -- feature list --------------------------------------------------------
    def add(self, feature: Feature) -> Feature:
        self.features.append(feature)
        return feature

    def remove(self, feature_id: str) -> Feature:
        f = self.get(feature_id)
        self.features.remove(f)
        return f

    def get(self, feature_id: str) -> Feature:
        for f in self.features:
            if f.id == feature_id:
                return f
        raise KeyError(feature_id)

    def index_of(self, feature_id: str) -> int:
        return self.features.index(self.get(feature_id))

    # -- evaluation ---------------------------------------------------------
    def compose(self, grid: Grid | None = None, dtype=np.float32) -> np.ndarray:
        """Height map on ``grid`` (the project grid by default)."""
        return compose(self.features, grid or self.grid, self.nodata, dtype=dtype)

    def export_geotiff(self, path: str | Path, **kwargs) -> Path:
        """Compose and write a GeoTIFF; see :func:`heightmap_cad.io.write_geotiff`."""
        from ..io.geotiff import export_project

        return export_project(self, path, **kwargs)

    # -- serialization --------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": PROJECT_FORMAT,
            "version": PROJECT_VERSION,
            "projection": self.projection.to_dict(),
            "grid": self.grid.to_dict(),
            "nodata": float(self.nodata),
            "features": [f.to_dict() for f in self.features],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Project":
        if data.get("format", PROJECT_FORMAT) != PROJECT_FORMAT:
            raise ValueError(f"Not a heightmap_cad project (format={data.get('format')!r})")
        if data.get("version", PROJECT_VERSION) > PROJECT_VERSION:
            raise ValueError(f"Project version {data['version']} is newer than supported ({PROJECT_VERSION})")
        return cls(
            features=[Feature.from_dict(f) for f in data.get("features", [])],
            grid=Grid.from_dict(data.get("grid", {})),
            projection=Projection.from_dict(data.get("projection", {})),
            nodata=float(data.get("nodata", DEFAULT_NODATA)),
        )
