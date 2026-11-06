"""heightmap_cad: parametric height maps of fictitious landscapes.

Build features (a shape paired with a height definition), combine them on a
grid with a per-pixel maximum, and export a georeferenced float32 GeoTIFF in
a local oblique stereographic projection.

Quick start::

    from heightmap_cad import (Project, Feature, Grid, Projection,
                               Rectangle, Circle, ConstantHeight, RadialSlope,
                               CosineRamp)

    project = Project(grid=Grid(width=2000, height=2000, res_x=5, res_y=5),
                      projection=Projection(lon_0=6.86, lat_0=45.83))
    project.add(Feature(Rectangle(width=2000, height=2000), ConstantHeight(h=0)))
    project.add(Feature(Circle(radius=400),
                        RadialSlope(amplitude=300, invert=True, profile=CosineRamp())))
    project.export_geotiff("hill.tif")
"""

from .geometry import (SHAPES, Circle, CrossSectionStructure, Ellipse, GeneralizedSquircle, Polygon, Rectangle,
                       RubbleMound, SeaDike, Shape, Squircle, Triangle, VerticalWall, register_shape)
from .heights import (
    HEIGHTS,
    CenterToBoundary,
    PROFILES,
    ConstantHeight,
    CosineRamp,
    GaussianBump,
    GaussianHill,
    HeightDefinition,
    LinearProfile,
    LinearSlope,
    Logarithmic,
    PlaneGradient,
    PowerCurve,
    Profile,
    RadialSlope,
    Smoothstep,
    Spherical,
    SumHeight,
    register_height,
    register_profile,
)
from .registry import Registry, load_plugins
from .core import DEFAULT_NODATA, Feature, Grid, History, Project, Projection, compose, compose_points
from .io import (BoundaryOptions, MeshOptions, RasterCRSWarning, background_project, export_meshtool_case,
                 export_project, load_project, make_projected_copy, save_project, stereo_projection_for,
                 write_geotiff)
from .heights.raster import RasterHeight
from .heights.structure import StructureHeight

__version__ = "0.1.0"

__all__ = [
    "Project", "Feature", "Grid", "Projection", "History", "compose", "compose_points", "DEFAULT_NODATA",
    "save_project", "load_project", "write_geotiff", "export_project",
    "export_meshtool_case", "BoundaryOptions", "MeshOptions",
    "background_project", "make_projected_copy", "stereo_projection_for", "RasterCRSWarning", "RasterHeight",
    "CrossSectionStructure", "SeaDike", "RubbleMound", "VerticalWall", "StructureHeight",
    "SHAPES", "HEIGHTS", "PROFILES", "Registry", "load_plugins",
    "register_shape", "register_height", "register_profile",
    "Shape", "Circle", "Ellipse", "Rectangle", "Squircle", "GeneralizedSquircle", "Triangle", "Polygon",
    "HeightDefinition", "ConstantHeight", "PlaneGradient", "LinearSlope", "RadialSlope", "CenterToBoundary",
    "GaussianHill", "SumHeight",
    "Profile", "LinearProfile", "Smoothstep", "CosineRamp", "GaussianBump", "PowerCurve",
    "Logarithmic", "Spherical",
]
