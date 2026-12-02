"""Height definitions: how a feature turns ``(x, y)`` into an elevation.

A height definition is independent of the shape it is paired with, but it
receives the shape at evaluation time so that it can use its center or its
extent (for example to spread a ramp across the footprint).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..registry import Parametric, Registry, param
from .profiles import PROFILES, LinearProfile, Profile

if TYPE_CHECKING:  # pragma: no cover
    from ..geometry import Shape

__all__ = [
    "HEIGHTS",
    "register_height",
    "HeightDefinition",
    "ProfiledHeight",
    "ConstantHeight",
    "PlaneGradient",
    "LinearSlope",
    "RadialSlope",
    "CenterToBoundary",
    "GaussianHill",
    "SumHeight",
]

HEIGHTS = Registry("height")
"""Registry of every height-definition class, keyed by ``type_name``."""


def register_height(name: str, label: str | None = None):
    """Class decorator: register a :class:`HeightDefinition` subclass."""
    return HEIGHTS.register(name, label)


@dataclass(kw_only=True)
class HeightDefinition(Parametric, ABC):
    """Abstract height definition."""

    registry: ClassVar[Registry] = HEIGHTS

    @abstractmethod
    def evaluate(self, x, y, shape: "Shape") -> np.ndarray:
        """Heights (m) at points ``(x, y)`` (arrays of equal shape)."""


@dataclass(kw_only=True)
class ProfiledHeight(HeightDefinition):
    """Base for slopes of the form ``base + amplitude * profile(t)``.

    Subclasses define how the normalized coordinate ``t`` is computed in
    :meth:`normalized`; any registered :class:`Profile` can be plugged in.
    """

    base: float = param(0.0, unit="m", doc="Height where profile(t) = 0 (m)")
    amplitude: float = param(100.0, unit="m", doc="Height added where profile(t) = 1 (m); may be negative")
    profile: Profile = param(LinearProfile(), kind="nested", family=PROFILES, doc="Profile applied to t")

    @abstractmethod
    def normalized(self, x, y, shape: "Shape") -> np.ndarray:
        """Normalized coordinate ``t`` (clipped to [0, 1] by the profile)."""

    def evaluate(self, x, y, shape):
        return self.base + self.amplitude * self.profile(self.normalized(x, y, shape))


@register_height("constant", "Constant")
@dataclass(kw_only=True)
class ConstantHeight(HeightDefinition):
    """Flat surface at height ``h``."""

    h: float = param(100.0, unit="m", label="height", doc="Height (m)")

    def evaluate(self, x, y, shape):
        return np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, self.h, dtype=float)


@register_height("plane", "Plane (gradient)")
@dataclass(kw_only=True)
class PlaneGradient(HeightDefinition):
    """Tilted plane ``h0 + gradient * ((p - c) . d)``.

    ``c`` is the shape center (so the plane moves with the shape), ``d`` the
    unit vector at ``direction`` degrees (the uphill direction) and
    ``gradient`` the rise in meters per meter (0.1 = 10 %).
    """

    h0: float = param(100.0, unit="m", label="height at center", doc="Height at the shape center (m)")
    gradient: float = param(0.1, unit="m/m", step=0.01, doc="Rise per meter along the direction")
    direction: float = param(0.0, kind="angle", step=5.0, doc="Uphill direction, CCW from east (deg)")

    def evaluate(self, x, y, shape):
        cx, cy = shape.center
        a = math.radians(self.direction)
        s = (np.asarray(x, dtype=float) - cx) * math.cos(a) + (np.asarray(y, dtype=float) - cy) * math.sin(a)
        return self.h0 + self.gradient * s


@register_height("linear", "Linear slope")
@dataclass(kw_only=True)
class LinearSlope(ProfiledHeight):
    """Ramp across the footprint along a fixed direction.

    ``t`` is 0 on the footprint's back edge and 1 on its front edge, measured
    along ``direction``: the height goes from ``base`` to ``base + amplitude``
    across the shape whatever its size (start/end-height form). With the
    linear profile the gradient is ``amplitude / extent``.
    """

    direction: float = param(0.0, kind="angle", step=5.0, doc="Direction in which t increases, CCW from east (deg)")

    def normalized(self, x, y, shape):
        a = math.radians(self.direction)
        s = np.asarray(x, dtype=float) * math.cos(a) + np.asarray(y, dtype=float) * math.sin(a)
        smin, smax = shape.extent_along(self.direction)
        if smax - smin <= 0:
            return np.zeros_like(s)
        return (s - smin) / (smax - smin)


@register_height("center_boundary", "Center → boundary")
@dataclass(kw_only=True)
class CenterToBoundary(HeightDefinition):
    """Height given at the shape's center and on its boundary.

    Along every ray from the center, ``t`` runs from 0 at the center to 1
    where the ray meets the outline (:meth:`Shape.radial_coordinate`), and::

        height = h_center + (h_boundary - h_center) * profile(t)

    Because each ray is normalized by its own length, the slope is not
    constant over a non-circular shape, even with the linear profile: on a
    200 x 100 m rectangle the ramp is twice as steep towards the long sides.
    Every point of the outline is at ``h_boundary``.

    * ``reverse`` uses ``1 - profile(1 - t)``, i.e. the profile is read from
      the boundary inwards. Example: spherical + reverse with the center
      higher gives a dome (a half-ellipsoid on an ellipse); spherical without
      reverse gives a cone-like peak with a flat foot.
    * For rings, ``h_center`` applies on the inner edge.
    * ``center_dx``/``center_dy`` move the center point (the peak of a hill);
      ``t`` is then computed by ray casting, which assumes every ray from the
      center crosses the outline (true for convex shapes).
    """

    h_center: float = param(300.0, unit="m", label="center height", doc="Height at the center (m)")
    h_boundary: float = param(100.0, unit="m", label="boundary height", doc="Height on the outline (m)")
    profile: Profile = param(LinearProfile(), kind="nested", family=PROFILES,
                             doc="Profile of t (0 at the center, 1 on the boundary)")
    reverse: bool = param(False, label="reverse profile", doc="Use 1 - profile(1 - t)")
    center_dx: float = param(0.0, unit="m", label="center dx", doc="Center offset from the shape center, east (m)")
    center_dy: float = param(0.0, unit="m", label="center dy", doc="Center offset from the shape center, north (m)")

    def normalized(self, x, y, shape) -> np.ndarray:
        """``t`` in [0, 1] for each point."""
        cx, cy = shape.center
        return shape.radial_coordinate(x, y, (cx + self.center_dx, cy + self.center_dy))

    def evaluate(self, x, y, shape):
        t = self.normalized(x, y, shape)
        f = 1.0 - self.profile(1.0 - t) if self.reverse else self.profile(t)
        return self.h_center + (self.h_boundary - self.h_center) * f


@register_height("radial", "Radial / polar")
@dataclass(kw_only=True)
class RadialSlope(ProfiledHeight):
    """Slope about a center point (the shape center plus an offset).

    * ``mode = "distance"``: ``t = r / radius``. ``radius = 0`` uses the
      farthest footprint point, so the slope spans the whole shape.
    * ``mode = "angle"``: ``t = ((theta - angle_start) mod 360) / angle_span``,
      an angular (spiral) ramp.

    ``invert`` replaces ``t`` with ``1 - t``. Examples: a cone is
    distance + linear + invert; a dome is distance + spherical (or cosine) +
    invert; a crater rim is distance + gaussian with ``mu`` near 1.
    """

    mode: str = param("distance", kind="choice", choices=("distance", "angle"), doc="What t measures")
    invert: bool = param(False, doc="Use 1 - t (peak at the center for distance mode)")
    radius: float = param(0.0, unit="m", minimum=0.0, doc="Distance where t = 1; 0 = automatic (farthest footprint point)")
    center_dx: float = param(0.0, unit="m", label="center dx", doc="Center offset from the shape center, east (m)")
    center_dy: float = param(0.0, unit="m", label="center dy", doc="Center offset from the shape center, north (m)")
    angle_start: float = param(0.0, kind="angle", step=5.0, doc="Angle mode: angle where t = 0 (deg)")
    angle_span: float = param(360.0, kind="angle", minimum=1e-6, maximum=360.0, step=5.0,
                              doc="Angle mode: angular distance over which t goes 0 -> 1 (deg)")

    def slope_center(self, shape) -> tuple[float, float]:
        cx, cy = shape.center
        return cx + self.center_dx, cy + self.center_dy

    def normalized(self, x, y, shape):
        px, py = self.slope_center(shape)
        dx = np.asarray(x, dtype=float) - px
        dy = np.asarray(y, dtype=float) - py
        if self.mode == "distance":
            radius = self.radius if self.radius > 0 else shape.max_distance_from(px, py)
            t = np.hypot(dx, dy) / radius if radius > 0 else np.zeros_like(dx)
        else:
            theta = np.degrees(np.arctan2(dy, dx))
            t = ((theta - self.angle_start) % 360.0) / self.angle_span
        t = np.clip(t, 0.0, 1.0)
        return 1.0 - t if self.invert else t


@register_height("gaussian2d", "Gaussian hill (2D)")
@dataclass(kw_only=True)
class GaussianHill(HeightDefinition):
    """Elliptical Gaussian bump::

        height = base + amplitude * exp(-((u / sigma_u)^2 + (v / sigma_v)^2) / 2)

    ``(u, v)`` are coordinates in a frame centered on the shape center plus
    ``(center_dx, center_dy)``, with the ``u`` axis pointing at ``rotation``
    degrees (absolute, CCW from east, like sector angles; it does not follow
    the shape's own rotation). The footprint only limits where it applies, so
    the same bump can sit on any shape. Combine it with another height in a
    ``sum`` to put bumps on a slope.
    """

    base: float = param(0.0, unit="m", doc="Height far from the bump (m)")
    amplitude: float = param(10.0, unit="m", doc="Height added at the bump center (m); may be negative")
    sigma_u: float = param(50.0, unit="m", minimum=1e-9, label="sigma u", doc="Standard deviation along u (m)")
    sigma_v: float = param(20.0, unit="m", minimum=1e-9, label="sigma v", doc="Standard deviation along v (m)")
    rotation: float = param(0.0, kind="angle", step=5.0, doc="Direction of the u axis, CCW from east (deg)")
    center_dx: float = param(0.0, unit="m", label="center dx", doc="Bump center offset from the shape center, east (m)")
    center_dy: float = param(0.0, unit="m", label="center dy", doc="Bump center offset from the shape center, north (m)")

    def evaluate(self, x, y, shape):
        cx, cy = shape.center
        a = math.radians(self.rotation)
        dx = np.asarray(x, dtype=float) - (cx + self.center_dx)
        dy = np.asarray(y, dtype=float) - (cy + self.center_dy)
        u = (dx * math.cos(a) + dy * math.sin(a)) / self.sigma_u
        v = (-dx * math.sin(a) + dy * math.cos(a)) / self.sigma_v
        return self.base + self.amplitude * np.exp(-0.5 * (u * u + v * v))


@register_height("sum", "Sum (A + B)")
@dataclass(kw_only=True)
class SumHeight(HeightDefinition):
    """Sum of two height definitions evaluated on the same shape.

    Both terms see the feature's shape, so a slope term behaves exactly as it
    would alone on that footprint. Example: ``first`` = the linear slope of a
    hillside, ``second`` = a ``gaussian2d`` with ``base = 0``: a bump riding
    on the slope. Terms can themselves be sums.
    """

    first: HeightDefinition = param(ConstantHeight(h=0.0), kind="nested", family=HEIGHTS, label="A",
                                    doc="First term")
    second: HeightDefinition = param(GaussianHill(), kind="nested", family=HEIGHTS, label="B",
                                     doc="Second term")

    def evaluate(self, x, y, shape):
        return np.asarray(self.first.evaluate(x, y, shape), dtype=float) + self.second.evaluate(x, y, shape)
