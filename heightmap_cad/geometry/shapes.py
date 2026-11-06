"""Concrete shapes: disk, ellipse, rectangle, squircle, triangle and polygon."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon as ShapelyPolygon

from ..registry import param
from .base import ControlPoint, Shape, local_to_world, register_shape, rotate_to_local

__all__ = ["CenteredShape", "Circle", "Ellipse", "Rectangle", "Squircle", "Triangle", "Polygon"]

_EPS = 1e-9


@dataclass(kw_only=True)
class CenteredShape(Shape):
    """Shape positioned by a center point ``(cx, cy)``, optionally rotated."""

    cx: float = param(0.0, unit="m", label="center x", doc="Center easting in the local plane (m)")
    cy: float = param(0.0, unit="m", label="center y", doc="Center northing in the local plane (m)")

    @property
    def center(self) -> tuple[float, float]:
        return (self.cx, self.cy)

    def translate(self, dx: float, dy: float) -> None:
        self.update(cx=self.cx + dx, cy=self.cy + dy)

    @property
    def _rotation(self) -> float:
        return getattr(self, "rotation", 0.0)

    def _rotation_grip(self, half_extent_v: float, size: float) -> ControlPoint:
        x, y = local_to_world(0.0, half_extent_v + 0.3 * size, self.cx, self.cy, self._rotation)
        return ControlPoint("rotation", float(x), float(y), "angle", (self.cx, self.cy))

    def _drag_rotation(self, x: float, y: float) -> None:
        self.update(rotation=(self._angle_deg(x, y, self.cx, self.cy) - 90.0) % 360.0)


@register_shape("disk", "Disk")
@dataclass(kw_only=True)
class Circle(CenteredShape):
    """Disk of radius ``radius`` centered on ``(cx, cy)``."""

    radius: float = param(100.0, unit="m", minimum=_EPS, doc="Radius (m)")

    def contains_full(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return (x - self.cx) ** 2 + (y - self.cy) ** 2 <= self.radius**2 * (1 + 1e-12)

    def gauge(self, x, y):
        return np.hypot(np.asarray(x, dtype=float) - self.cx, np.asarray(y, dtype=float) - self.cy) / self.radius

    def bounds(self):
        r = self.radius
        return (self.cx - r, self.cy - r, self.cx + r, self.cy + r)

    def outline(self, n: int = 360):
        t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        return np.column_stack([self.cx + self.radius * np.cos(t), self.cy + self.radius * np.sin(t)])

    @classmethod
    def from_bbox(cls, xmin, ymin, xmax, ymax):
        return cls(cx=(xmin + xmax) / 2, cy=(ymin + ymax) / 2,
                   radius=max(min(xmax - xmin, ymax - ymin) / 2, 1e-3))

    def control_points(self):
        return super().control_points() + [ControlPoint("radius", self.cx + self.radius, self.cy)]

    def drag_control_point(self, name, x, y):
        if name == "radius":
            self.update(radius=max(math.hypot(x - self.cx, y - self.cy), 1e-3))
        else:
            super().drag_control_point(name, x, y)


@dataclass(kw_only=True)
class _AxesShape(CenteredShape):
    """Shared grips for shapes defined by semi-axes ``a`` (local x), ``b``
    (local y) and ``rotation``."""

    a: float = param(150.0, unit="m", minimum=_EPS, label="semi-axis a", doc="Semi-axis along the local x axis (m)")
    b: float = param(100.0, unit="m", minimum=_EPS, label="semi-axis b", doc="Semi-axis along the local y axis (m)")
    rotation: float = param(0.0, kind="angle", step=5.0, doc="Rotation, CCW (deg)")

    @classmethod
    def from_bbox(cls, xmin, ymin, xmax, ymax):
        return cls(cx=(xmin + xmax) / 2, cy=(ymin + ymax) / 2,
                   a=max((xmax - xmin) / 2, 1e-3), b=max((ymax - ymin) / 2, 1e-3))

    def control_points(self):
        ax, ay = local_to_world(self.a, 0.0, self.cx, self.cy, self.rotation)
        bx, by = local_to_world(0.0, self.b, self.cx, self.cy, self.rotation)
        return super().control_points() + [
            ControlPoint("a", float(ax), float(ay)),
            ControlPoint("b", float(bx), float(by)),
            self._rotation_grip(self.b, max(self.a, self.b)),
        ]

    def drag_control_point(self, name, x, y):
        u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
        if name == "a":
            self.update(a=max(abs(float(u)), 1e-3))
        elif name == "b":
            self.update(b=max(abs(float(v)), 1e-3))
        elif name == "rotation":
            self._drag_rotation(x, y)
        else:
            super().drag_control_point(name, x, y)


@register_shape("ellipse", "Ellipse")
@dataclass(kw_only=True)
class Ellipse(_AxesShape):
    """Ellipse with semi-axes ``a`` and ``b`` rotated by ``rotation``."""

    def contains_full(self, x, y):
        u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
        return (u / self.a) ** 2 + (v / self.b) ** 2 <= 1.0 + 1e-12

    def gauge(self, x, y):
        u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
        return np.hypot(u / self.a, v / self.b)

    def bounds(self):
        th = math.radians(self.rotation)
        hx = math.hypot(self.a * math.cos(th), self.b * math.sin(th))
        hy = math.hypot(self.a * math.sin(th), self.b * math.cos(th))
        return (self.cx - hx, self.cy - hy, self.cx + hx, self.cy + hy)

    def outline(self, n: int = 360):
        t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        x, y = local_to_world(self.a * np.cos(t), self.b * np.sin(t), self.cx, self.cy, self.rotation)
        return np.column_stack([x, y])


@register_shape("squircle", "Squircle")
@dataclass(kw_only=True)
class Squircle(_AxesShape):
    """Superellipse ``|u/a|^n + |v/b|^n <= 1`` in the rotated local frame.

    ``n = 2`` is an ellipse, ``n -> inf`` tends to a rectangle, ``n = 1`` a
    rhombus and ``n < 1`` a concave star (astroid-like).
    """

    n: float = param(4.0, minimum=0.1, maximum=200.0, step=0.5, label="exponent n", doc="Superellipse exponent")

    def contains_full(self, x, y):
        u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
        return np.abs(u / self.a) ** self.n + np.abs(v / self.b) ** self.n <= 1.0 + 1e-12

    def gauge(self, x, y):
        u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
        # (|u/a|^n + |v/b|^n)^(1/n), factoring out the max to avoid overflow
        p, q = np.abs(u / self.a), np.abs(v / self.b)
        m = np.maximum(p, q)
        with np.errstate(divide="ignore", invalid="ignore"):
            rest = np.where(m > 0, np.minimum(p, q) / m, 0.0)
        return m * (1.0 + rest**self.n) ** (1.0 / self.n)

    def bounds(self):
        # The superellipse always fits in its 2a x 2b box; bound the rotated box.
        th = math.radians(self.rotation)
        c, s = abs(math.cos(th)), abs(math.sin(th))
        hx = self.a * c + self.b * s
        hy = self.a * s + self.b * c
        return (self.cx - hx, self.cy - hy, self.cx + hx, self.cy + hy)

    def outline(self, n: int = 360):
        t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        ct, st = np.cos(t), np.sin(t)
        e = 2.0 / self.n
        u = self.a * np.sign(ct) * np.abs(ct) ** e
        v = self.b * np.sign(st) * np.abs(st) ** e
        x, y = local_to_world(u, v, self.cx, self.cy, self.rotation)
        return np.column_stack([x, y])


@register_shape("gsquircle", "N-sided squircle")
@dataclass(kw_only=True)
class GeneralizedSquircle(_AxesShape):
    """Squircle generalized to ``sides`` (N) sides: a rounded regular N-gon.

    In the frame of each edge (x along the edge normal, y along the edge,
    after scaling by ``a`` and ``b``) the boundary is the Lamé curve::

        x^n + tan(pi/N)^(2 - n) * |y|^n = 1

    * ``N = 4``: exactly :class:`Squircle` (``|u/a|^n + |v/b|^n = 1``).
    * ``n = 2``: exactly an ellipse (a circle when ``a = b``), for every N.
    * ``n -> inf``: the regular N-gon with apothem 1 (straight edges).
    * ``n < 2``: the vertices pull in (``n = 1`` is the N-gon rotated by
      half a sector); ``n < 1`` gives a concave star.

    The curve is smooth where sectors meet for every N and n > 1. With
    ``rotation = 0`` the edge normals point at ``360 * k / N`` degrees, so an
    edge faces east. With ``a = b`` the edge midpoints are at distance ``a``
    from the center and the vertices (large n) at ``a / cos(pi/N)``.
    """

    a: float = param(150.0, unit="m", minimum=_EPS, label="semi-axis a",
                     doc="Apothem along the local x axis (m)")
    b: float = param(150.0, unit="m", minimum=_EPS, label="semi-axis b",
                     doc="Apothem along the local y axis (m)")
    sides: int = param(6, minimum=3, maximum=64, label="sides N", doc="Number of sides")
    n: float = param(6.0, minimum=0.1, maximum=200.0, step=0.5, label="exponent n",
                     doc="2 = circle/ellipse, large = sharp N-gon")

    @property
    def half_angle(self) -> float:
        """Half the angular width of one side, pi/N (radians)."""
        return math.pi / self.sides

    def _unit_gauge(self, xs, ys) -> np.ndarray:
        """Gauge in the scaled local frame (boundary = 1)."""
        alpha = self.half_angle
        rho = np.hypot(xs, ys)
        phi = np.arctan2(ys, xs)
        psi = phi - np.round(phi / (2 * alpha)) * (2 * alpha)  # angle from the nearest edge normal
        p = np.cos(psi)
        q = math.tan(alpha) ** ((2.0 - self.n) / self.n) * np.abs(np.sin(psi))
        m = np.maximum(p, q)
        with np.errstate(divide="ignore", invalid="ignore"):
            rest = np.where(m > 0, np.minimum(p, q) / m, 0.0)
        return rho * m * (1.0 + rest**self.n) ** (1.0 / self.n)

    def gauge(self, x, y):
        u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
        return self._unit_gauge(u / self.a, v / self.b)

    def contains_full(self, x, y):
        return self.gauge(x, y) <= 1.0 + 1e-12

    def _unit_outline(self, n: int) -> np.ndarray:
        """Boundary in the scaled local frame, sampled per side so that the
        vertex and edge-midpoint directions are always included."""
        alpha = self.half_angle
        k = max(8, math.ceil(n / self.sides))
        k += k % 2
        psi = np.linspace(-alpha, alpha, k, endpoint=False)
        phi = (2 * alpha * np.arange(self.sides)[:, None] + psi[None, :]).ravel()
        c, s = np.cos(phi), np.sin(phi)
        r = 1.0 / self._unit_gauge(c, s)
        pts = np.column_stack([r * c, r * s])
        return np.roll(pts, -(k // 2), axis=0)  # start at the east edge midpoint (phi = 0)

    def outline(self, n: int = 360):
        p = self._unit_outline(n)
        x, y = local_to_world(self.a * p[:, 0], self.b * p[:, 1], self.cx, self.cy, self.rotation)
        return np.column_stack([x, y])

    def bounds(self):
        o = self.outline(64 * self.sides)
        pad = 2e-3 * max(self.a, self.b) / math.cos(self.half_angle)  # covers sampling between points
        return (o[:, 0].min() - pad, o[:, 1].min() - pad, o[:, 0].max() + pad, o[:, 1].max() + pad)

    def _north_reach(self) -> float:
        """Unit-frame boundary distance along local +y (not 1 unless an
        edge faces north)."""
        return float(1.0 / self._unit_gauge(np.array(0.0), np.array(1.0)))

    def control_points(self):
        # Same grips as other axis shapes, but the "b" and rotation grips sit
        # on the actual boundary along local +y.
        pts = CenteredShape.control_points(self)
        reach = self.b * self._north_reach()
        ax, ay = local_to_world(self.a, 0.0, self.cx, self.cy, self.rotation)
        bx, by = local_to_world(0.0, reach, self.cx, self.cy, self.rotation)
        return pts + [
            ControlPoint("a", float(ax), float(ay)),
            ControlPoint("b", float(bx), float(by)),
            self._rotation_grip(reach, max(self.a, self.b)),
        ]

    def drag_control_point(self, name, x, y):
        if name == "b":
            _, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
            self.update(b=max(abs(float(v)) / self._north_reach(), 1e-3))
        else:
            super().drag_control_point(name, x, y)

    @classmethod
    def from_bbox(cls, xmin, ymin, xmax, ymax, **kw):
        unit = cls(a=1.0, b=1.0, **kw)
        p = unit._unit_outline(64 * unit.sides)
        (ux0, uy0), (ux1, uy1) = p.min(axis=0), p.max(axis=0)
        a = max((xmax - xmin) / (ux1 - ux0), 1e-3)
        b = max((ymax - ymin) / (uy1 - uy0), 1e-3)
        return cls(cx=xmin - a * ux0, cy=ymin - b * uy0, a=a, b=b, **kw)


@register_shape("rectangle", "Rectangle")
@dataclass(kw_only=True)
class Rectangle(CenteredShape):
    """Rectangle of ``width`` x ``height`` centered on ``(cx, cy)``, rotated by
    ``rotation``. Its sector is taken about the rectangle center (plus the
    apex offset)."""

    width: float = param(300.0, unit="m", minimum=_EPS, doc="Size along the local x axis (m)")
    height: float = param(200.0, unit="m", minimum=_EPS, doc="Size along the local y axis (m)")
    rotation: float = param(0.0, kind="angle", step=5.0, doc="Rotation, CCW (deg)")

    def contains_full(self, x, y):
        u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
        tol = 1e-9 * max(self.width, self.height)
        return (np.abs(u) <= self.width / 2 + tol) & (np.abs(v) <= self.height / 2 + tol)

    def gauge(self, x, y):
        u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
        return np.maximum(np.abs(u) / (self.width / 2), np.abs(v) / (self.height / 2))

    def _corners(self):
        hw, hh = self.width / 2, self.height / 2
        u = np.array([-hw, hw, hw, -hw])
        v = np.array([-hh, -hh, hh, hh])
        x, y = local_to_world(u, v, self.cx, self.cy, self.rotation)
        return np.column_stack([x, y])

    def bounds(self):
        c = self._corners()
        return (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())

    def outline(self, n: int = 360):
        return self._corners()

    @classmethod
    def from_bbox(cls, xmin, ymin, xmax, ymax):
        return cls(cx=(xmin + xmax) / 2, cy=(ymin + ymax) / 2,
                   width=max(xmax - xmin, 1e-3), height=max(ymax - ymin, 1e-3))

    def control_points(self):
        x, y = local_to_world(self.width / 2, self.height / 2, self.cx, self.cy, self.rotation)
        return super().control_points() + [
            ControlPoint("corner", float(x), float(y)),
            self._rotation_grip(self.height / 2, max(self.width, self.height) / 2),
        ]

    def drag_control_point(self, name, x, y):
        if name == "corner":
            u, v = rotate_to_local(x, y, self.cx, self.cy, self.rotation)
            self.update(width=max(2 * abs(float(u)), 1e-3), height=max(2 * abs(float(v)), 1e-3))
        elif name == "rotation":
            self._drag_rotation(x, y)
        else:
            super().drag_control_point(name, x, y)


@register_shape("triangle", "Triangle")
@dataclass(kw_only=True)
class Triangle(Shape):
    """Triangle given by three vertices. Use :meth:`from_center` to build an
    equilateral triangle from a center, size and rotation. Its center (and
    sector apex) is the centroid."""

    x1: float = param(-150.0, unit="m", doc="Vertex 1 x (m)")
    y1: float = param(-100.0, unit="m", doc="Vertex 1 y (m)")
    x2: float = param(150.0, unit="m", doc="Vertex 2 x (m)")
    y2: float = param(-100.0, unit="m", doc="Vertex 2 y (m)")
    x3: float = param(0.0, unit="m", doc="Vertex 3 x (m)")
    y3: float = param(150.0, unit="m", doc="Vertex 3 y (m)")

    @classmethod
    def from_center(cls, cx: float, cy: float, size: float, rotation: float = 0.0, **kw) -> "Triangle":
        """Equilateral triangle with circumradius ``size``; with ``rotation = 0``
        the first vertex points north."""
        verts = {}
        for i in range(3):
            a = math.radians(rotation + 90.0 + 120.0 * i)
            verts[f"x{i + 1}"] = cx + size * math.cos(a)
            verts[f"y{i + 1}"] = cy + size * math.sin(a)
        return cls(**verts, **kw)

    @property
    def vertices(self) -> np.ndarray:
        return np.array([[self.x1, self.y1], [self.x2, self.y2], [self.x3, self.y3]], dtype=float)

    @property
    def center(self):
        v = self.vertices.mean(axis=0)
        return (float(v[0]), float(v[1]))

    def contains_full(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        (x1, y1), (x2, y2), (x3, y3) = self.vertices
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        if abs(area2) < 1e-12:
            return np.zeros(np.broadcast(x, y).shape, dtype=bool)
        tol = -1e-12 * abs(area2)
        d1 = ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) * np.sign(area2)
        d2 = ((x3 - x2) * (y - y2) - (y3 - y2) * (x - x2)) * np.sign(area2)
        d3 = ((x1 - x3) * (y - y3) - (y1 - y3) * (x - x3)) * np.sign(area2)
        return (d1 >= tol) & (d2 >= tol) & (d3 >= tol)

    def bounds(self):
        v = self.vertices
        return (v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max())

    def outline(self, n: int = 360):
        return self.vertices

    def translate(self, dx, dy):
        self.update(x1=self.x1 + dx, y1=self.y1 + dy, x2=self.x2 + dx, y2=self.y2 + dy,
                    x3=self.x3 + dx, y3=self.y3 + dy)

    @classmethod
    def from_bbox(cls, xmin, ymin, xmax, ymax):
        return cls(x1=xmin, y1=ymin, x2=xmax, y2=ymin, x3=(xmin + xmax) / 2, y3=ymax)

    def control_points(self):
        return super().control_points() + [
            ControlPoint(f"v{i + 1}", float(px), float(py)) for i, (px, py) in enumerate(self.vertices)
        ]

    def drag_control_point(self, name, x, y):
        if name in ("v1", "v2", "v3"):
            i = name[1]
            self.update(**{f"x{i}": float(x), f"y{i}": float(y)})
        else:
            super().drag_control_point(name, x, y)


@register_shape("polygon", "Polygon")
@dataclass(kw_only=True)
class Polygon(Shape):
    """Closed polygon through ``vertices`` (list of ``[x, y]``), the escape
    hatch for arbitrary outlines. Self-intersecting input is repaired with
    :func:`shapely.make_valid`. Its center is the area centroid."""

    vertices: list = param(
        [[-150.0, -100.0], [150.0, -100.0], [200.0, 100.0], [-100.0, 150.0]],
        kind="points", unit="m", doc="Vertex coordinates (m), in drawing order",
    )

    def validate(self):
        super().validate()
        if len(self.vertices) < 3:
            raise ValueError("A polygon needs at least 3 vertices")

    def _geom(self):
        geom = shapely.make_valid(ShapelyPolygon(self.vertices))
        shapely.prepare(geom)
        return geom

    @property
    def center(self):
        c = self._geom().centroid
        if c.is_empty:
            v = np.asarray(self.vertices).mean(axis=0)
            return (float(v[0]), float(v[1]))
        return (c.x, c.y)

    def contains_full(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return shapely.intersects_xy(self._geom(), x, y)

    def bounds(self):
        v = np.asarray(self.vertices)
        return (v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max())

    def outline(self, n: int = 360):
        return np.asarray(self.vertices, dtype=float)

    def full_geometry(self, n: int = 360):
        return self._geom()

    def translate(self, dx, dy):
        self.update(vertices=[[x + dx, y + dy] for x, y in self.vertices])

    @classmethod
    def from_bbox(cls, xmin, ymin, xmax, ymax):
        return cls(vertices=[[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])

    def control_points(self):
        return super().control_points() + [
            ControlPoint(f"v{i}", float(px), float(py)) for i, (px, py) in enumerate(self.vertices)
        ]

    def drag_control_point(self, name, x, y):
        if name.startswith("v") and name[1:].isdigit():
            verts = [list(p) for p in self.vertices]
            verts[int(name[1:])] = [float(x), float(y)]
            self.update(vertices=verts)
        else:
            super().drag_control_point(name, x, y)
