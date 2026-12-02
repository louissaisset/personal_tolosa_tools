"""Abstract shape base class, angular-sector support and the shape registry.

Conventions (all shapes):

* Lengths are meters in the local plane (x east, y north).
* Angles are degrees, counterclockwise from the +x axis of the local plane.
  ``rotation`` turns a shape about its center; sector angles are absolute
  (they do not follow ``rotation``).
* Containment is closed: points exactly on the boundary are inside.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Polygon as ShapelyPolygon

from ..registry import Parametric, Registry, param

__all__ = ["Shape", "SectorMixin", "ControlPoint", "SHAPES", "register_shape", "rotate_to_local"]

SHAPES = Registry("shape")
"""Registry of every shape class, keyed by ``type_name``."""


def register_shape(name: str, label: str | None = None):
    """Class decorator: register a :class:`Shape` subclass under ``name``."""
    return SHAPES.register(name, label)


def rotate_to_local(x, y, cx: float, cy: float, rotation_deg: float):
    """Coordinates of ``(x, y)`` in a frame centered on ``(cx, cy)`` and
    rotated by ``rotation_deg`` (counterclockwise)."""
    th = math.radians(rotation_deg)
    c, s = math.cos(th), math.sin(th)
    dx = np.asarray(x, dtype=float) - cx
    dy = np.asarray(y, dtype=float) - cy
    return dx * c + dy * s, -dx * s + dy * c


def local_to_world(u, v, cx: float, cy: float, rotation_deg: float):
    """Inverse of :func:`rotate_to_local`."""
    th = math.radians(rotation_deg)
    c, s = math.cos(th), math.sin(th)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return cx + u * c - v * s, cy + u * s + v * c


@dataclass
class ControlPoint:
    """A draggable grip on a shape (what CAD programs call a grip).

    ``kind`` tells the editor how to snap it: ``"move"`` (translates the whole
    shape), ``"point"`` (a position, snapped to grid and features) or
    ``"angle"`` (a direction about ``pivot``, snapped to angle steps).
    """

    name: str
    x: float
    y: float
    kind: str = "point"
    pivot: tuple[float, float] | None = None


@dataclass(kw_only=True)
class SectorMixin:
    """Restriction of a shape to an angular sector.

    The sector apex is the shape center offset by ``(sector_dx, sector_dy)``,
    so it moves with the shape. A point is kept when its polar angle about
    the apex lies in ``[sector_start, sector_stop]`` going counterclockwise.
    ``stop - start >= 360`` (the default 0..360) means the full shape.
    """

    sector_start: float = param(0.0, kind="angle", label="sector start", step=5.0, group="Sector",
                                doc="Start angle of the sector, CCW from +x (deg)")
    sector_stop: float = param(360.0, kind="angle", label="sector stop", step=5.0, group="Sector",
                               doc="Stop angle of the sector, CCW from +x (deg)")
    sector_dx: float = param(0.0, unit="m", label="apex dx", group="Sector",
                             doc="Sector apex offset from the shape center, east (m)")
    sector_dy: float = param(0.0, unit="m", label="apex dy", group="Sector",
                             doc="Sector apex offset from the shape center, north (m)")

    @property
    def is_full(self) -> bool:
        """True when the sector covers the whole shape."""
        return (self.sector_stop - self.sector_start) >= 360.0 - 1e-9

    @property
    def sector_span(self) -> float:
        """Sector width in degrees, in ``[0, 360]``."""
        if self.is_full:
            return 360.0
        span = (self.sector_stop - self.sector_start) % 360.0
        return span

    def sector_apex(self) -> tuple[float, float]:
        cx, cy = self.center
        return cx + self.sector_dx, cy + self.sector_dy

    def sector_mask(self, x, y) -> np.ndarray:
        """Boolean array, True where ``(x, y)`` is inside the sector."""
        x = np.asarray(x, dtype=float)
        if self.is_full:
            return np.ones(np.broadcast(x, np.asarray(y)).shape, dtype=bool)
        ax, ay = self.sector_apex()
        theta = np.degrees(np.arctan2(np.asarray(y, dtype=float) - ay, x - ax))
        rel = (theta - self.sector_start) % 360.0
        # tolerance so that points exactly on the stop ray are included
        return rel <= self.sector_span + 1e-9

    def sector_polygon(self, radius: float, step_deg: float = 1.0) -> ShapelyPolygon:
        """Wedge polygon with the given radius, used to clip outlines."""
        ax, ay = self.sector_apex()
        n = max(2, int(math.ceil(self.sector_span / step_deg)) + 1)
        angles = np.radians(np.linspace(self.sector_start, self.sector_start + self.sector_span, n))
        pts = [(ax, ay)] + [(ax + radius * math.cos(a), ay + radius * math.sin(a)) for a in angles]
        return ShapelyPolygon(pts)


RING_MODES = ("off", "width", "ratio")


@dataclass(kw_only=True)
class RingMixin:
    """Turns a shape into a ring by removing an inner region.

    * ``ring_mode = "width"``: constant-width band. A point belongs to the
      ring when it is inside the shape and within ``ring_width`` of its
      outline (the inner edge is the outline offset inwards; concave corners
      of the inner edge are rounded, as for a true distance).
    * ``ring_mode = "ratio"``: the inner edge is the outline scaled by
      ``ring_ratio`` about the shape center (a homothetic copy).
    * ``ring_mode = "off"``: solid shape.

    Combined with a sector this gives ring portions.
    """

    ring_mode: str = param("off", kind="choice", choices=RING_MODES, label="ring", group="Ring",
                           doc="off: solid; width: constant-width band; ratio: inner edge is a scaled copy")
    ring_width: float = param(30.0, unit="m", minimum=0.0, label="ring width", group="Ring",
                              doc="Width of the band in 'width' mode (m)")
    ring_ratio: float = param(0.5, minimum=0.0, maximum=0.999, step=0.05, label="ring ratio", group="Ring",
                              doc="Inner size / outer size in 'ratio' mode")

    @property
    def is_ring(self) -> bool:
        """True when an inner region is removed."""
        if self.ring_mode == "width":
            return self.ring_width > 0
        if self.ring_mode == "ratio":
            return self.ring_ratio > 0
        return False


def ray_boundary_distances(geom, cx: float, cy: float, n_angles: int = 2048):
    """Distance from ``(cx, cy)`` to the farthest crossing of ``geom``'s
    boundary along ``n_angles`` evenly spaced rays.

    Returns ``(angles, distances)``; rays that miss the boundary get NaN.
    Used to normalize radial coordinates for shapes without an analytic
    gauge, for off-center origins and for ring inner edges.
    """
    segs = []
    for poly in getattr(geom, "geoms", [geom]):
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        for ring in [poly.exterior, *poly.interiors]:
            c = np.asarray(ring.coords)
            segs.append(np.stack([c[:-1], c[1:]], axis=1))
    angles = np.linspace(-np.pi, np.pi, n_angles, endpoint=False)
    out = np.full(n_angles, np.nan)
    if not segs:
        return angles, out
    s = np.concatenate(segs)  # (M, 2, 2)
    ax, ay = s[:, 0, 0] - cx, s[:, 0, 1] - cy
    ex, ey = s[:, 1, 0] - s[:, 0, 0], s[:, 1, 1] - s[:, 0, 1]
    for start in range(0, n_angles, 256):
        a = angles[start:start + 256, None]
        dx, dy = np.cos(a), np.sin(a)
        denom = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            dist = (ax * ey - ay * ex) / denom  # along the ray
            u = (ax * dy - ay * dx) / denom  # along the segment
        ok = (np.abs(denom) > 1e-15) & (dist >= 0) & (u >= -1e-12) & (u <= 1 + 1e-12)
        far = np.where(ok, dist, -np.inf).max(axis=1)
        out[start:start + 256] = np.where(np.isfinite(far), far, np.nan)
    return angles, out


@dataclass(kw_only=True)
class Shape(SectorMixin, RingMixin, Parametric, ABC):
    """Abstract 2D footprint.

    Subclasses implement :meth:`contains_full`, :meth:`bounds`,
    :meth:`outline`, :meth:`translate`, :attr:`center` and
    :meth:`from_bbox`, and should override :meth:`control_points` /
    :meth:`drag_control_point` to offer resize and rotate grips.
    Overriding :meth:`gauge` makes center-to-boundary heights exact and
    fast; otherwise they use ray casting on the outline.

    Rings and sectors are handled here, for every shape.
    """

    registry: ClassVar[Registry] = SHAPES

    # -- required geometry --------------------------------------------
    @property
    @abstractmethod
    def center(self) -> tuple[float, float]:
        """Reference point of the shape (moved by the ``center`` grip)."""

    @abstractmethod
    def contains_full(self, x, y) -> np.ndarray:
        """Vectorized containment of the full shape, ignoring sector and ring."""

    @abstractmethod
    def bounds(self) -> tuple[float, float, float, float]:
        """Axis-aligned ``(xmin, ymin, xmax, ymax)`` enclosing the full shape."""

    @abstractmethod
    def outline(self, n: int = 360) -> np.ndarray:
        """Closed boundary of the full shape as an ``(N, 2)`` array (not repeated)."""

    @abstractmethod
    def translate(self, dx: float, dy: float) -> None:
        """Move the shape by ``(dx, dy)`` meters."""

    @classmethod
    @abstractmethod
    def from_bbox(cls, xmin: float, ymin: float, xmax: float, ymax: float) -> "Shape":
        """Create a shape filling the given box (used when dragging to place)."""

    # -- derived behaviour ----------------------------------------------
    def contains(self, x, y) -> np.ndarray:
        """Vectorized containment, including ring and angular sector."""
        inside = np.asarray(self.contains_full(x, y), dtype=bool)
        if self.is_ring:
            inside = inside & ~self.ring_inner_mask(x, y)
        if not self.is_full:
            inside = inside & self.sector_mask(x, y)
        return inside

    def move_to(self, x: float, y: float) -> None:
        """Move so that :attr:`center` lands on ``(x, y)``."""
        cx, cy = self.center
        self.translate(x - cx, y - cy)

    # -- rings ---------------------------------------------------------
    def full_geometry(self, n: int = 360):
        """Full shape (no ring, no sector) as a shapely geometry."""
        return shapely.make_valid(ShapelyPolygon(self.outline(n)))

    def ring_inner_geometry(self, n: int = 720):
        """The region removed by the ring (empty geometry when not a ring)."""
        if not self.is_ring:
            return ShapelyPolygon()
        full = self.full_geometry(n)
        if self.ring_mode == "width":
            return full.buffer(-self.ring_width, quad_segs=16)
        cx, cy = self.center
        return shapely.affinity.scale(full, self.ring_ratio, self.ring_ratio, origin=(cx, cy))

    def ring_inner_mask(self, x, y) -> np.ndarray:
        """True where ``(x, y)`` falls in the removed inner region."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if not self.is_ring:
            return np.zeros(x.shape, dtype=bool)
        if self.ring_mode == "ratio":
            # exact: p is inside the scaled copy iff c + (p - c) / k is inside the shape
            cx, cy = self.center
            k = self.ring_ratio
            return np.asarray(self.contains_full(cx + (x - cx) / k, cy + (y - cy) / k), dtype=bool)
        inner = self.ring_inner_geometry()
        if inner.is_empty:
            return np.zeros(x.shape, dtype=bool)
        shapely.prepare(inner)
        # interior only, so the inner edge itself belongs to the ring
        return shapely.contains_xy(inner, x, y)

    def footprint(self, n: int = 360):
        """Footprint as a shapely geometry (outline minus the ring's inner
        region, clipped to the sector)."""
        poly = self.full_geometry(n)
        if self.is_ring:
            inner = self.ring_inner_geometry(max(n, 720))
            if not inner.is_empty:
                poly = poly.difference(inner)
        if self.is_full:
            return poly
        xmin, ymin, xmax, ymax = self.bounds()
        ax, ay = self.sector_apex()
        reach = math.hypot(xmax - xmin, ymax - ymin) + math.hypot(
            ax - (xmin + xmax) / 2, ay - (ymin + ymax) / 2
        )
        return poly.intersection(self.sector_polygon(2.0 * reach + 1.0))

    def raster_bounds(self) -> tuple[float, float, float, float]:
        """Box that encloses the footprint, used to limit rasterization.

        It is :meth:`bounds` for a full shape. For a shape cut to a sector it
        is the bounding box of the sector's :meth:`footprint` polygon, padded
        by 0.2 % of the shape's size (far more than the polygon's error, about
        1e-5 of the size for curved outlines) and kept within :meth:`bounds`.
        A thin ring portion is then not evaluated over the whole shape.
        """
        b = self.bounds()
        if self.is_full:
            return b
        geom = self.footprint(720)
        if geom.is_empty:
            return b
        xmin, ymin, xmax, ymax = b
        pad = 2e-3 * max(xmax - xmin, ymax - ymin)
        fx0, fy0, fx1, fy1 = geom.bounds
        return (max(xmin, fx0 - pad), max(ymin, fy0 - pad), min(xmax, fx1 + pad), min(ymax, fy1 + pad))

    def extent_along(self, angle_deg: float) -> tuple[float, float]:
        """Min and max of ``x cos(a) + y sin(a)`` over the footprint."""
        geom = self.footprint()
        if geom.is_empty:
            c = self.center
            s = c[0] * math.cos(math.radians(angle_deg)) + c[1] * math.sin(math.radians(angle_deg))
            return s, s
        coords = shapely.get_coordinates(geom)
        s = coords[:, 0] * math.cos(math.radians(angle_deg)) + coords[:, 1] * math.sin(math.radians(angle_deg))
        return float(s.min()), float(s.max())

    def max_distance_from(self, x: float, y: float) -> float:
        """Largest distance from ``(x, y)`` to a point of the footprint."""
        geom = self.footprint()
        if geom.is_empty:
            return 0.0
        coords = shapely.get_coordinates(geom)
        return float(np.hypot(coords[:, 0] - x, coords[:, 1] - y).max())

    # -- radial coordinate --------------------------------------------
    def gauge(self, x, y) -> np.ndarray | None:
        """Analytic normalized radius about :attr:`center`: 0 at the center,
        1 on the full shape's outline, along each ray. ``None`` when the shape
        has no closed form (ray casting is used instead)."""
        return None

    def _ray_gauge(self, geom, x, y, cx, cy) -> tuple[np.ndarray, np.ndarray]:
        """``(r, R)``: distance of each point from ``(cx, cy)`` and distance
        to ``geom``'s farthest boundary crossing along the same ray."""
        angles, dist = ray_boundary_distances(geom, cx, cy)
        dx, dy = np.asarray(x, dtype=float) - cx, np.asarray(y, dtype=float) - cy
        r = np.hypot(dx, dy)
        R = np.interp(np.arctan2(dy, dx), angles, dist, period=2 * np.pi)
        return r, R

    def radial_coordinate(self, x, y, center: tuple[float, float] | None = None) -> np.ndarray:
        """Normalized radial coordinate ``t`` in [0, 1].

        Along the ray from ``center`` (the shape center by default) through
        each point, ``t`` is 0 at the center and 1 where the ray leaves the
        full outline (its farthest crossing, for concave shapes). For rings,
        ``t`` is 0 on the inner edge and 1 on the outer edge. Sectors do not
        change ``t``. Points the ray method cannot place get ``t = 1``.
        """
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        own = self.center
        cx, cy = center if center is not None else own
        at_own = math.isclose(cx, own[0], abs_tol=1e-9) and math.isclose(cy, own[1], abs_tol=1e-9)
        r = np.hypot(x - cx, y - cy)
        g = self.gauge(x, y) if at_own else None
        if g is not None:
            g = np.asarray(g, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                R_out = np.where(g > 0, r / g, np.inf)
        else:
            r, R_out = self._ray_gauge(self.full_geometry(720), x, y, cx, cy)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = r / R_out
        if not self.is_ring:
            t = g
        elif self.ring_mode == "ratio" and at_own:
            k = self.ring_ratio
            t = (g - k) / (1.0 - k)
        else:
            inner = self.ring_inner_geometry()
            if inner.is_empty:
                t = g
            else:
                _, R_in = self._ray_gauge(inner, x, y, cx, cy)
                R_in = np.nan_to_num(R_in, nan=0.0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (r - R_in) / (R_out - R_in)
        t = np.where(np.isfinite(t), t, 1.0)
        return np.clip(t, 0.0, 1.0)

    def size_hint(self) -> float:
        """A characteristic size (half the bbox diagonal), for placing grips."""
        xmin, ymin, xmax, ymax = self.bounds()
        return 0.5 * math.hypot(xmax - xmin, ymax - ymin)

    # -- grips ---------------------------------------------------------
    def control_points(self) -> list[ControlPoint]:
        """Grips offered to an interactive editor. Subclasses extend this."""
        cx, cy = self.center
        pts = [ControlPoint("center", cx, cy, "move")]
        if not self.is_full:
            ax, ay = self.sector_apex()
            r = 0.6 * self.size_hint()
            for name, ang in (("sector_start", self.sector_start), ("sector_stop", self.sector_stop)):
                a = math.radians(ang)
                pts.append(ControlPoint(name, ax + r * math.cos(a), ay + r * math.sin(a), "angle", (ax, ay)))
        if self.is_ring or self.ring_mode != "off":
            ref = self._ring_reference()
            if ref is not None:
                (cx, cy), (dx, dy), length = ref
                d = (length - self.ring_width) if self.ring_mode == "width" else self.ring_ratio * length
                d = max(d, 0.0)
                pts.append(ControlPoint("ring", float(cx + d * dx), float(cy + d * dy)))
        return pts

    def _ring_reference(self):
        """Center, unit direction and length of the ray from the center to
        the first outline point; the ring grip slides along it."""
        cx, cy = self.center
        px, py = self.outline(360)[0]
        length = math.hypot(px - cx, py - cy)
        if length <= 0:
            return None
        return (cx, cy), ((px - cx) / length, (py - cy) / length), length

    def drag_control_point(self, name: str, x: float, y: float) -> None:
        """Apply a grip drag to the parameters. Subclasses extend this."""
        if name == "center":
            self.move_to(x, y)
        elif name in ("sector_start", "sector_stop"):
            ax, ay = self.sector_apex()
            ang = math.degrees(math.atan2(y - ay, x - ax)) % 360.0
            # Each grip moves only its own edge; the span is kept in
            # [1, 359] deg so that the grips never vanish mid-drag.
            if name == "sector_start":
                span = (self.sector_stop - ang) % 360.0
                span = min(max(span, 1.0), 359.0)
                self.update(sector_start=ang, sector_stop=ang + span)
            else:
                start = self.sector_start % 360.0
                span = (ang - start) % 360.0
                span = min(max(span, 1.0), 359.0)
                self.update(sector_start=start, sector_stop=start + span)
        elif name == "ring":
            ref = self._ring_reference()
            if ref is None:
                return
            (cx, cy), (dx, dy), length = ref
            along = (x - cx) * dx + (y - cy) * dy  # distance from the center along the grip's ray
            if self.ring_mode == "width":
                self.update(ring_width=min(max(length - along, 0.0), length))
            else:
                self.update(ring_ratio=min(max(along / length, 0.0), 0.999))
        else:
            raise KeyError(f"{type(self).__name__} has no control point {name!r}")

    # Small helper for subclasses: angle of a grip relative to a center.
    @staticmethod
    def _angle_deg(x, y, cx, cy) -> float:
        return math.degrees(math.atan2(y - cy, x - cx))
