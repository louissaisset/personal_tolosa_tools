"""Background rasters: check a GeoTIFF's coordinate system, reproject it to
the stereographic projection centred on it, and build a project on it.

A background raster is only usable when its CRS is the oblique stereographic
projection centred on the raster's own centre. That is the local plane of
heightmap_cad, so the features added afterwards are placed in the same
metres as the raster pixels, and the per-pixel maximum combines them.
Anything else (a geographic file, a UTM zone, a stereographic centred
elsewhere) raises a :class:`RasterCRSWarning` with the proposal below.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.crs import CRS as RioCRS
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

from ..core.grid import Grid
from ..core.project import Project
from ..core.projection import Projection
from ..geometry import Rectangle
from ..heights.raster import RasterHeight
from ..core.feature import Feature
from .geotiff import write_geotiff

__all__ = [
    "raster_crs_status",
    "raster_grid_projection",
    "background_feature",
    "sync_raster_heights",
    "RasterCRSWarning",
    "stereo_projection_for",
    "is_stereo_centered",
    "make_projected_copy",
    "background_project",
]

NODATA_DEFAULT = -9999.0


class RasterCRSWarning(UserWarning):
    """A raster is not in the stereographic projection centred on itself."""


def stereo_projection_for(src) -> Projection:
    """The stereographic projection centred on an open raster.

    Files written by heightmap_cad carry their projection centre in the
    ``PROJ_CENTER_LON``/``PROJ_CENTER_LAT`` tags, which is used exactly.
    Other files are centred on the centre of their bounding box.
    """
    tags = src.tags()
    if "PROJ_CENTER_LON" in tags and "PROJ_CENTER_LAT" in tags:
        return Projection(lon_0=float(tags["PROJ_CENTER_LON"]), lat_0=float(tags["PROJ_CENTER_LAT"]))
    cx = (src.bounds.left + src.bounds.right) / 2
    cy = (src.bounds.bottom + src.bounds.top) / 2
    lon, lat = _to_lonlat(src.crs, cx, cy)
    return Projection(lon_0=float(lon), lat_0=float(lat))


def _to_lonlat(crs, x: float, y: float) -> tuple[float, float]:
    t = Transformer.from_crs(CRS.from_user_input(crs.to_wkt()), "EPSG:4326", always_xy=True)
    lon, lat = t.transform(x, y)
    return float(lon), float(lat)


def is_stereo_centered(src) -> bool:
    """True when the raster's CRS is the stereographic projection centred on it."""
    proj = stereo_projection_for(src)
    return CRS.from_user_input(src.crs.to_wkt()).equals(proj.crs, ignore_axis_order=False)


def _grid_of(transform, width: int, height: int, projection: Projection) -> Grid:
    res_x, res_y = float(transform.a), float(-transform.e)
    west, north = float(transform.c), float(transform.f)
    return Grid(width=width * res_x, height=height * res_y, res_x=res_x, res_y=res_y,
                center_x=west + width * res_x / 2, center_y=north - height * res_y / 2)


def make_projected_copy(path, out=None, resolution: float | None = None) -> Path:
    """Write a copy of a raster in the stereographic projection centred on it.

    The default output is ``<name>_stereo.tif`` next to the source. Heights
    are resampled bilinearly, nodata is kept. ``resolution`` (m) sets the
    pixel size; by default the source's pixel size is kept on average.
    """
    path = Path(path)
    out = Path(out) if out is not None else path.with_name(path.stem + "_stereo.tif")
    with rasterio.open(path) as src:
        proj = stereo_projection_for(src)
        dst_crs = RioCRS.from_wkt(proj.crs.to_wkt())
        nodata = float(src.nodata) if src.nodata is not None else NODATA_DEFAULT
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=resolution)
        data = np.full((height, width), nodata, dtype=np.float32)
        reproject(source=rasterio.band(src, 1), destination=data,
                  src_transform=src.transform, src_crs=src.crs, src_nodata=nodata,
                  dst_transform=transform, dst_crs=dst_crs, dst_nodata=nodata,
                  resampling=Resampling.bilinear)
    grid = _grid_of(transform, width, height, proj)
    write_geotiff(out, data, grid, proj, nodata=nodata, tags={"SOURCE": path.name})
    return out


def background_project(path, reproject: bool = False, out=None,
                       resolution: float | None = None) -> Project:
    """A project whose grid is the raster, pixel for pixel, with the raster
    as its first feature (:class:`RasterHeight`, covering the whole grid).

    If the raster is not in the stereographic projection centred on itself,
    a :class:`RasterCRSWarning` is emitted with the proposed projected copy.
    Pass ``reproject=True`` to create that copy (``out``, default
    ``<name>_stereo.tif``) and build the project on it. Without it, the
    function stops with ``ValueError``.

    The returned project has the usual API: add features with
    ``project.add(Feature(shape, height))`` and combine them with the
    background by per-pixel maximum.
    """
    path = Path(path)
    ok, msg, proposed = raster_crs_status(path, out)
    if not ok:
        warnings.warn(msg + " Made with make_projected_copy() or background_project(..., reproject=True).",
                      RasterCRSWarning, stacklevel=2)
        if not reproject:
            raise ValueError(msg + " Stopped: pass reproject=True to create the copy.")
        path = make_projected_copy(path, out=proposed, resolution=resolution)

    grid, proj = raster_grid_projection(path)
    project = Project(grid=grid, projection=proj)
    project.add(background_feature(path, grid, proj))
    return project


def raster_crs_status(path, out=None) -> tuple[bool, str, Path]:
    """``(ok, message, proposed)``: whether a raster is in the stereographic
    projection centred on itself; if not, the warning text and the path
    proposed for its projected copy (``out``, default ``<name>_stereo.tif``)."""
    path = Path(path)
    proposed = Path(out) if out is not None else path.with_name(path.stem + "_stereo.tif")
    with rasterio.open(path) as src:
        if is_stereo_centered(src):
            return True, "", proposed
        hint = stereo_projection_for(src)
        crs = src.crs
    msg = (f"{path.name} is in {_describe(crs)}, not in the stereographic projection centred "
           f"on its centre (lon_0={hint.lon_0:.6f}, lat_0={hint.lat_0:.6f}). "
           f"Proposed: a projected copy {proposed}.")
    return False, msg, proposed


def raster_grid_projection(path) -> tuple[Grid, Projection]:
    """The grid of a raster, pixel for pixel, and its centred projection."""
    with rasterio.open(path) as src:
        proj = stereo_projection_for(src)
        return _grid_of(src.transform, src.width, src.height, proj), proj


def background_feature(path, grid: Grid, projection: Projection) -> Feature:
    """A :class:`RasterHeight` feature covering ``grid``, sampling ``path``
    for points on the plane of ``projection``."""
    xmin, ymin, xmax, ymax = grid.bounds
    shape = Rectangle(cx=(xmin + xmax) / 2, cy=(ymin + ymax) / 2, width=xmax - xmin, height=ymax - ymin)
    height = RasterHeight(lon_0=projection.lon_0, lat_0=projection.lat_0, source=os.path.abspath(path))
    return Feature(shape, height, name=f"background: {Path(path).name}")


def sync_raster_heights(project: Project) -> int:
    """Put the project's projection centre into every :class:`RasterHeight`
    (needed after the projection changes, so the rasters stay where they are
    on the Earth). Returns the number of features updated."""
    n = 0
    for f in project.features:
        if isinstance(f.height, RasterHeight) and (f.height.lon_0, f.height.lat_0) != (
                project.projection.lon_0, project.projection.lat_0):
            f.height.update(lon_0=project.projection.lon_0, lat_0=project.projection.lat_0)
            n += 1
    return n


def _describe(crs) -> str:
    """Short CRS description for messages (EPSG code when there is one)."""
    if crs is None:
        return "an undefined CRS"
    auth = crs.to_authority()
    if auth is not None:
        return f"{auth[0]}:{auth[1]}"
    if crs.is_geographic:
        return "a geographic CRS (degrees)"
    return "a projected CRS other than the centred stereographic one"
