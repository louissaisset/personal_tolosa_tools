"""GeoTIFF export with rasterio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS as RioCRS

from ..core.grid import Grid
from ..core.projection import Projection

__all__ = ["write_geotiff", "export_project"]


def write_geotiff(path: str | Path, data: np.ndarray, grid: Grid, projection: Projection,
                  nodata: float = -9999.0, compress: str = "deflate", tags: dict | None = None) -> Path:
    """Write a single-band float32 GeoTIFF.

    The file carries the stereographic CRS of ``projection``, the affine
    transform of ``grid`` (pixel size and north-west corner in meters) and
    ``nodata``. ``data`` must have shape ``grid.shape``.
    """
    path = Path(path)
    data = np.asarray(data, dtype=np.float32)
    if data.shape != grid.shape:
        raise ValueError(f"Data shape {data.shape} does not match grid {grid.shape}")
    profile = dict(
        driver="GTiff",
        width=grid.ncols,
        height=grid.nrows,
        count=1,
        dtype="float32",
        crs=RioCRS.from_wkt(projection.crs.to_wkt()),
        transform=grid.transform,
        nodata=float(nodata),
        compress=compress,
        predictor=3 if compress else 1,  # floating-point predictor
        tiled=grid.ncols >= 256 and grid.nrows >= 256,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(
            SOFTWARE="heightmap_cad",
            PROJ_CENTER_LON=str(projection.lon_0),
            PROJ_CENTER_LAT=str(projection.lat_0),
            **(tags or {}),
        )
        dst.update_tags(1, UNITS="m")
        dst.set_band_description(1, "height (m)")
    return path


def export_project(project, path: str | Path, compress: str = "deflate") -> Path:
    """Compose ``project`` on its grid and write it with :func:`write_geotiff`."""
    data = project.compose(dtype=np.float32)
    return write_geotiff(path, data, project.grid, project.projection, project.nodata,
                         compress=compress, tags={"FEATURES": str(len(project.features))})
