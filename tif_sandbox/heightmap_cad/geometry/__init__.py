"""2D footprints. Shapes know position, size and angles, nothing about height."""

from .base import SHAPES, ControlPoint, SectorMixin, Shape, register_shape
from .shapes import CenteredShape, Circle, Ellipse, GeneralizedSquircle, Polygon, Rectangle, Squircle, Triangle
from .structures import CrossSectionStructure, RubbleMound, SeaDike, VerticalWall

__all__ = [
    "SHAPES",
    "ControlPoint",
    "SectorMixin",
    "Shape",
    "register_shape",
    "CenteredShape",
    "Circle",
    "Ellipse",
    "GeneralizedSquircle",
    "Polygon",
    "Rectangle",
    "Squircle",
    "Triangle",
    "CrossSectionStructure",
    "SeaDike",
    "RubbleMound",
    "VerticalWall",
]
