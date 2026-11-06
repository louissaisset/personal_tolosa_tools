"""Coastal structures: a cross-section swept along a polyline.

The three families follow EurOtop (2018, 2nd ed.), section 1.3:

* :class:`SeaDike` -- sloping sea dikes and embankment seawalls (chapter 5);
* :class:`RubbleMound` -- armoured rubble slopes and mounds (chapter 6);
* :class:`VerticalWall` -- vertical, battered or steep walls (chapter 7).

Only the geometry matters here: materials, porosity and roughness belong to
the wave model, not to the bathymetry.

Geometry
--------
``vertices`` is the structure's reference line: the **seaward edge of the
crest** (where the seaward slope or face meets the crest), digitised in plan.
The sea is on the ``seaward`` side of the line ("left" or "right" walking from
the first vertex to the last). Across the line, ``s`` is the signed horizontal
distance from it, positive seaward. Each point takes the cross-section of its
nearest point on the line, so the section is swept along the polyline and
turns round convex corners.

The cross-section (:meth:`CrossSectionStructure.section`) is piecewise
linear, in absolute elevations (m, same datum as the bed). Every slope runs
down to ``base_z``. The structure is combined with the bed by per-pixel
maximum, so each slope stops where it meets a bed higher than ``base_z``:
keep ``base_z`` below the local bed. Vertical faces are steps of 1e-6 m.

``ends``: ``"flat"`` cuts the structure square at the end vertices;
``"round"`` adds round heads, the seaward half of the section revolved about
the middle of the crest (a breakwater roundhead).

Pair a structure with :class:`~heightmap_cad.heights.StructureHeight` (the
editor does it automatically) to give it its section's elevations.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.geometry import Point as ShapelyPoint
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union

from ..registry import param
from .base import ControlPoint, Shape, register_shape

__all__ = ["CrossSectionStructure", "SeaDike", "RubbleMound", "VerticalWall", "SectionPoint"]

_EPS = 1e-6          # horizontal width of a "vertical" face (m)
_CHUNK = 200_000     # points per block in the distance computation
SIDES = ("left", "right")
ENDS = ("flat", "round")

SectionPoint = tuple  # (s, z, label)


def _normalise(points: list) -> list[SectionPoint]:
    """Drop repeated points and make ``s`` strictly increasing (vertical
    faces become 1e-6 m wide). Raises if the points go backwards."""
    out: list[list] = []
    for s, z, label in points:
        if out and abs(s - out[-1][0]) < 1e-9 and abs(z - out[-1][1]) < 1e-9:
            if label and not out[-1][2]:
                out[-1][2] = label
            continue
        if out and s < out[-1][0] - 1e-9:
            raise ValueError(f"inconsistent cross-section: the point '{label or 'at z=%g' % z}' "
                             f"falls landward of the previous one")
        out.append([float(s), float(z), label])
    for i in range(1, len(out)):
        if out[i][0] <= out[i - 1][0]:
            out[i][0] = out[i - 1][0] + _EPS
    return [tuple(p) for p in out]


def sloping_front(top_s: float, top_z: float, *, upper_cot: float, berm_width: float, berm_z: float,
                  berm_slope: float, lower_cot: float, toe_width: float, toe_z: float, toe_cot: float,
                  base_z: float) -> list[SectionPoint]:
    """Seaward points of a sloping front, from ``(top_s, top_z)`` down to
    ``base_z``: upper slope, berm (level ``berm_z`` at its middle, sloping
    ``berm_slope`` m/m seaward), lower slope, optional toe berm, toe slope.

    With ``berm_width = 0`` the slope changes from ``upper_cot`` to
    ``lower_cot`` at ``berm_z`` (a composite slope); give both the same value
    for a single slope.
    """
    zb_in = berm_z + berm_slope * berm_width / 2
    zb_out = berm_z - berm_slope * berm_width / 2
    if not zb_in < top_z:
        raise ValueError(f"the berm (level {berm_z:g} m) must be below the crest ({top_z:g} m)")
    low = toe_z if toe_width > 0 else base_z
    if not zb_out > low:
        what = "toe level" if toe_width > 0 else "base level"
        raise ValueError(f"the berm (level {berm_z:g} m) must be above the {what} ({low:g} m)")
    if toe_width > 0 and not toe_z > base_z:
        raise ValueError(f"the toe level ({toe_z:g} m) must be above the base level ({base_z:g} m)")
    pts = []
    s = top_s + (top_z - zb_in) * upper_cot
    if berm_width > 0:
        pts.append((s, zb_in, "berm"))
        s += berm_width
        pts.append((s, zb_out, "berm end"))
    else:
        pts.append((s, zb_in, "slope change"))
    if toe_width > 0:
        s += (zb_out - toe_z) * lower_cot
        pts.append((s, toe_z, "toe"))
        s += toe_width
        pts.append((s, toe_z, "toe end"))
        s += (toe_z - base_z) * toe_cot
    else:
        s += (zb_out - base_z) * lower_cot
    pts.append((s, base_z, "base"))
    return pts


@dataclass(kw_only=True)
class CrossSectionStructure(Shape):
    """A cross-section swept along a polyline (see the module docstring).

    Subclasses implement :meth:`section` and :attr:`crest_center`. Rings and
    sectors do not apply and are hidden from the editor.
    """

    draw_mode: ClassVar[str] = "polyline"

    vertices: list = param(
        [[-150.0, 0.0], [150.0, 0.0]], kind="points", unit="m", label="crest line",
        doc="Seaward edge of the crest, digitised in plan (m), in drawing order",
    )
    seaward: str = param("left", kind="choice", choices=SIDES, label="seaward side",
                         doc="Side of the crest line where the sea is, walking from the first vertex to the last")
    ends: str = param("flat", kind="choice", choices=ENDS, label="ends",
                      doc="flat: square cut at the end vertices; round: round heads (seaward half of the "
                          "section revolved about the crest middle)")
    base_z: float = param(-10.0, unit="m", label="base level",
                          doc="Level down to which every slope runs. Keep it below the bed: the bed hides the "
                              "rest (maximum rule)")

    # -- parameters -----------------------------------------------------------
    @classmethod
    def param_specs(cls):
        return [s for s in super().param_specs() if s.group not in ("Sector", "Ring")]

    def validate(self) -> None:
        super().validate()
        if len(self.vertices) < 2:
            raise ValueError("the crest line needs at least 2 vertices")
        p = np.asarray(self.vertices, dtype=float)
        if (np.hypot(*np.diff(p, axis=0).T) <= 1e-6).any():
            raise ValueError("the crest line has two identical consecutive vertices")
        self.section()  # raises on inconsistent section parameters

    # -- cross-section ----------------------------------------------------------
    @abstractmethod
    def section(self) -> list[SectionPoint]:
        """Cross-section breakpoints ``(s, z, label)`` from landward to
        seaward: ``s`` (m) from the crest line, positive seaward, strictly
        increasing; ``z`` absolute elevation (m). Starts and ends at
        ``base_z``."""

    @property
    @abstractmethod
    def crest_center(self) -> float:
        """``s`` of the middle of the crest (axis of the round heads)."""

    def section_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        pts = self.section()
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    def section_extent(self) -> tuple[float, float]:
        """``(s_min, s_max)``: landward and seaward limits of the section."""
        s, _ = self.section_arrays()
        return float(s[0]), float(s[-1])

    def section_at(self, s) -> np.ndarray:
        """Section elevation at offsets ``s`` (NaN outside the section)."""
        ss, zz = self.section_arrays()
        s = np.asarray(s, dtype=float)
        z = np.interp(s, ss, zz)
        return np.where((s >= ss[0]) & (s <= ss[-1]), z, np.nan)

    # -- polyline frame ---------------------------------------------------------
    @property
    def _sea_sign(self) -> float:
        """+1 when the sea is on the left of the line, -1 on the right."""
        return 1.0 if self.seaward == "left" else -1.0

    @property
    def length(self) -> float:
        p = np.asarray(self.vertices, dtype=float)
        return float(np.hypot(*np.diff(p, axis=0).T).sum())

    def frame_at(self, chainage: float) -> tuple[float, float, float, float]:
        """``(x, y, nx, ny)``: the crest-line point at ``chainage`` m from the
        first vertex and the unit normal pointing seaward there."""
        p = np.asarray(self.vertices, dtype=float)
        d = np.diff(p, axis=0)
        lengths = np.hypot(d[:, 0], d[:, 1])
        c = min(max(float(chainage), 0.0), float(lengths.sum()))
        cum = np.concatenate([[0.0], np.cumsum(lengths)])
        k = int(min(np.searchsorted(cum, c, side="right") - 1, len(lengths) - 1))
        t = (c - cum[k]) / lengths[k]
        x, y = p[k] + t * d[k]
        ux, uy = d[k] / lengths[k]
        sg = self._sea_sign
        return float(x), float(y), float(-uy * sg), float(ux * sg)

    def _end_frames(self):
        """For each end: the vertex, the outward unit tangent and the seaward normal."""
        p = np.asarray(self.vertices, dtype=float)
        out = []
        for i, (vertex, d) in enumerate(((p[0], p[0] - p[1]), (p[-1], p[-1] - p[-2]))):
            t = d / np.hypot(*d)
            seg = -t if i == 0 else t  # direction of travel along the line
            sg = self._sea_sign
            n = np.array([-seg[1] * sg, seg[0] * sg])
            out.append((vertex, t, n))
        return out

    def local_coordinates(self, x, y):
        """Signed offset ``s`` (positive seaward), chainage and position class
        (0 along the line, -1 before the first vertex, +1 after the last) of
        each point, from its nearest point on the crest line."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        shape = x.shape
        xf, yf = x.ravel(), y.ravel()
        p = np.asarray(self.vertices, dtype=float)
        a, d = p[:-1], np.diff(p, axis=0)
        l2 = (d ** 2).sum(axis=1)
        lengths = np.sqrt(l2)
        cum = np.concatenate([[0.0], np.cumsum(lengths)])
        nseg = len(d)
        s = np.empty(xf.size)
        along = np.empty(xf.size)
        where = np.zeros(xf.size, dtype=np.int8)
        for i0 in range(0, xf.size, _CHUNK):
            px = xf[i0:i0 + _CHUNK, None]
            py = yf[i0:i0 + _CHUNK, None]
            t = ((px - a[:, 0]) * d[:, 0] + (py - a[:, 1]) * d[:, 1]) / l2
            tc = np.clip(t, 0.0, 1.0)
            qx = a[:, 0] + tc * d[:, 0]
            qy = a[:, 1] + tc * d[:, 1]
            d2 = (px - qx) ** 2 + (py - qy) ** 2
            k = d2.argmin(axis=1)
            r = np.arange(k.size)
            dist = np.sqrt(d2[r, k])
            cross = d[k, 0] * (py[:, 0] - qy[r, k]) - d[k, 1] * (px[:, 0] - qx[r, k])
            s[i0:i0 + _CHUNK] = dist * np.where(cross >= 0, 1.0, -1.0) * self._sea_sign
            along[i0:i0 + _CHUNK] = cum[k] + tc[r, k] * lengths[k]
            tk = t[r, k]
            w = np.zeros(k.size, dtype=np.int8)
            w[(k == 0) & (tk < 0)] = -1
            w[(k == nseg - 1) & (tk > 1)] = 1
            where[i0:i0 + _CHUNK] = w
        return s.reshape(shape), along.reshape(shape), where.reshape(shape)

    def section_height(self, x, y) -> np.ndarray:
        """Elevation of the structure at plane points (NaN outside it)."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        ss, zz = self.section_arrays()
        s, _, where = self.local_coordinates(x, y)
        z = np.full(x.shape, np.nan)
        body = (where == 0) & (s >= ss[0]) & (s <= ss[-1])
        z[body] = np.interp(s[body], ss, zz)
        if self.ends == "round":
            sc = self.crest_center
            radius = ss[-1] - sc
            for code, (vertex, _t, n) in zip((-1, 1), self._end_frames()):
                cap = where == code
                if not cap.any():
                    continue
                cx, cy = vertex + sc * n
                rr = np.hypot(x[cap] - cx, y[cap] - cy)
                zc = np.where(rr <= radius, np.interp(sc + rr, ss, zz), np.nan)
                z[cap] = zc
        return z

    # -- Shape interface ---------------------------------------------------------
    def contains_full(self, x, y):
        return np.isfinite(self.section_height(x, y))

    def full_geometry(self, n: int = 360):
        line = LineString(self.vertices)
        s_min, s_max = self.section_extent()
        sg = self._sea_sign
        parts = []
        # shapely: a positive single-sided buffer lies on the left of the line
        if s_max > 1e-3:
            parts.append(line.buffer(sg * s_max, single_sided=True, join_style="round", quad_segs=16))
        if s_min < -1e-3:
            parts.append(line.buffer(sg * s_min, single_sided=True, join_style="round", quad_segs=16))
        if self.ends == "round":
            sc = self.crest_center
            radius = s_max - sc
            if radius > 1e-3:
                big = 4.0 * (radius + abs(sc)) + 1.0
                for vertex, t, nrm in self._end_frames():
                    c = vertex + sc * nrm
                    disk = ShapelyPoint(*c).buffer(radius, quad_segs=32)
                    half = ShapelyPolygon([vertex + big * nrm, vertex + big * nrm + big * t,
                                           vertex - big * nrm + big * t, vertex - big * nrm])
                    parts.append(disk.intersection(half))
        if not parts:  # a section with no width: a hairline around the crest line
            parts.append(line.buffer(1e-3, cap_style="flat"))
        geom = shapely.make_valid(unary_union(parts))
        polys = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon" and not g.is_empty]
        return polys[0] if len(polys) == 1 else unary_union(polys)

    def outline(self, n: int = 360):
        geom = self.full_geometry(n)
        polys = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type == "Polygon"]
        best = max(polys, key=lambda g: g.area)
        return np.asarray(best.exterior.coords)[:-1]

    def bounds(self):
        return tuple(float(v) for v in self.full_geometry().bounds)

    @property
    def center(self) -> tuple[float, float]:
        x, y, _, _ = self.frame_at(self.length / 2)
        return (x, y)

    def translate(self, dx: float, dy: float) -> None:
        self.update(vertices=[[x + dx, y + dy] for x, y in self.vertices])

    @classmethod
    def from_bbox(cls, xmin, ymin, xmax, ymax):
        """A straight crest line along the longer side of the box, through its middle."""
        xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
        if xmax - xmin >= ymax - ymin:
            verts = [[xmin, yc], [max(xmax, xmin + 1e-3), yc]]
        else:
            verts = [[xc, ymin], [xc, max(ymax, ymin + 1e-3)]]
        return cls(vertices=verts)

    def control_points(self):
        cx, cy = self.center
        return [ControlPoint("center", cx, cy, "move")] + [
            ControlPoint(f"v{i}", float(px), float(py)) for i, (px, py) in enumerate(self.vertices)
        ]

    def drag_control_point(self, name, x, y):
        if name.startswith("v") and name[1:].isdigit():
            verts = [list(p) for p in self.vertices]
            verts[int(name[1:])] = [float(x), float(y)]
            self.update(vertices=verts)
        else:
            super().drag_control_point(name, x, y)


# ---------------------------------------------------------------------------
# Sloping sea dikes and embankment seawalls
# ---------------------------------------------------------------------------
@register_shape("sea_dike", "Sea dike")
@dataclass(kw_only=True)
class SeaDike(CrossSectionStructure):
    """Sloping sea dike or embankment seawall (EurOtop chapter 5).

    From the sea: toe berm (optional), lower slope, berm (optional; with no
    width the slope simply changes at the berm level), upper slope, crest
    (``Ac`` = ``crest_z``, width ``crest_width``) with an optional crest
    (storm) wall, landward slope. With a crest wall the freeboard level is
    ``Rc = crest_z + wall_height``.
    """

    base_z: float = param(-5.0, unit="m", label="base level",
                          doc="Level down to which every slope runs. Keep it below the bed (maximum rule)")
    crest_z: float = param(6.0, unit="m", label="crest level Ac", group="Crest",
                           doc="Crest level (m). Without a crest wall Rc = Ac")
    crest_width: float = param(4.0, unit="m", minimum=0.0, label="crest width", group="Crest",
                               doc="Horizontal crest width (m), landward of the crest line")
    wall_height: float = param(0.0, unit="m", minimum=0.0, label="wall height", group="Crest wall",
                               doc="Height of a crest (storm) wall above the crest (0 = none)")
    wall_width: float = param(0.5, unit="m", minimum=0.0, label="wall thickness", group="Crest wall",
                              doc="Thickness of the crest wall (m)")
    wall_setback: float = param(0.0, unit="m", minimum=0.0, label="wall setback", group="Crest wall",
                                doc="Distance from the crest line to the wall's seaward face (m)")
    upper_cot: float = param(3.0, minimum=0.0, step=0.5, label="upper slope cot α", group="Seaward slope",
                             doc="cot of the seaward slope above the berm (3 = 1:3)")
    berm_width: float = param(0.0, unit="m", minimum=0.0, label="berm width B", group="Seaward slope",
                              doc="Berm width (0 = no berm: the slope only changes at the berm level)")
    berm_z: float = param(2.0, unit="m", label="berm level", group="Seaward slope",
                          doc="Level of the middle of the berm, or of the slope change (m)")
    berm_slope: float = param(0.0, minimum=0.0, maximum=1 / 15, step=0.01, decimals=4, label="berm slope",
                              group="Seaward slope", doc="Seaward fall of the berm (m/m, 0 to 1/15)")
    lower_cot: float = param(3.0, minimum=0.0, step=0.5, label="lower slope cot α", group="Seaward slope",
                             doc="cot of the seaward slope below the berm")
    toe_width: float = param(0.0, unit="m", minimum=0.0, label="toe width", group="Toe",
                             doc="Width of a toe berm at the foot of the slope (0 = none)")
    toe_z: float = param(-1.0, unit="m", label="toe level", group="Toe", doc="Level of the top of the toe berm (m)")
    toe_cot: float = param(2.0, minimum=0.0, step=0.5, label="toe slope cot", group="Toe",
                           doc="cot of the toe berm's seaward face")
    land_cot: float = param(2.5, minimum=0.0, step=0.5, label="landward slope cot", group="Landward side",
                            doc="cot of the landward (inner) slope")

    @property
    def crest_center(self) -> float:
        return -self.crest_width / 2

    def section(self):
        cz, cw, base = self.crest_z, self.crest_width, self.base_z
        if not cz > base:
            raise ValueError("the crest must be above the base level")
        pts = [(-cw - (cz - base) * self.land_cot, base, "base"), (-cw, cz, "crest rear")]
        if self.wall_height > 0:
            front = -self.wall_setback
            back = front - self.wall_width
            if back < -cw - 1e-9:
                raise ValueError("the crest wall must fit on the crest: wall setback + thickness <= crest width")
            top = cz + self.wall_height
            pts += [(back, cz, ""), (back, top, "wall top Rc"), (front, top, ""), (front, cz, "")]
        pts.append((0.0, cz, "crest Ac"))
        pts += sloping_front(0.0, cz, upper_cot=self.upper_cot, berm_width=self.berm_width, berm_z=self.berm_z,
                             berm_slope=self.berm_slope, lower_cot=self.lower_cot, toe_width=self.toe_width,
                             toe_z=self.toe_z, toe_cot=self.toe_cot, base_z=base)
        return _normalise(pts)


# ---------------------------------------------------------------------------
# Armoured rubble slopes and mounds
# ---------------------------------------------------------------------------
@register_shape("rubble_mound", "Rubble mound")
@dataclass(kw_only=True)
class RubbleMound(CrossSectionStructure):
    """Armoured rubble slope or mound breakwater (EurOtop chapter 6).

    From the sea: toe berm (optional), lower armour slope, berm (optional),
    upper armour slope, armour crest (``Ac`` = ``crest_z``, width ``Gc`` =
    ``crest_width``), optional crown wall (top ``Rc`` = ``wall_z``) landward
    of the armour crest, then the lee (or landward) slope from the crest
    level. For a revetment against land, the land in the bed hides the lee
    side (maximum rule).
    """

    base_z: float = param(-15.0, unit="m", label="base level",
                          doc="Level down to which every slope runs. Keep it below the bed (maximum rule)")
    crest_z: float = param(5.0, unit="m", label="armour crest level Ac", group="Crest",
                           doc="Level of the armour crest (m)")
    crest_width: float = param(6.0, unit="m", minimum=0.0, label="armour crest width Gc", group="Crest",
                               doc="Width of the armour crest in front of the crown wall (m)")
    wall_width: float = param(0.0, unit="m", minimum=0.0, label="crown wall width", group="Crown wall",
                              doc="Width of a crown wall behind the armour crest (0 = none)")
    wall_z: float = param(7.0, unit="m", label="crown wall level Rc", group="Crown wall",
                          doc="Level of the top of the crown wall (m)")
    upper_cot: float = param(1.5, minimum=0.0, step=0.25, label="armour slope cot α", group="Seaward slope",
                             doc="cot of the seaward armour slope above the berm (1.5 = 1:1.5)")
    berm_width: float = param(0.0, unit="m", minimum=0.0, label="berm width B", group="Seaward slope",
                              doc="Berm width (0 = none: the slope only changes at the berm level)")
    berm_z: float = param(0.0, unit="m", label="berm level", group="Seaward slope",
                          doc="Level of the middle of the berm, or of the slope change (m)")
    berm_slope: float = param(0.0, minimum=0.0, maximum=1 / 15, step=0.01, decimals=4, label="berm slope",
                              group="Seaward slope", doc="Seaward fall of the berm (m/m, 0 to 1/15)")
    lower_cot: float = param(1.5, minimum=0.0, step=0.25, label="lower slope cot α", group="Seaward slope",
                             doc="cot of the seaward slope below the berm")
    toe_width: float = param(0.0, unit="m", minimum=0.0, label="toe berm width", group="Toe",
                             doc="Width of the toe berm (0 = none)")
    toe_z: float = param(-6.0, unit="m", label="toe berm level", group="Toe", doc="Level of the toe berm top (m)")
    toe_cot: float = param(1.5, minimum=0.0, step=0.25, label="toe slope cot", group="Toe",
                           doc="cot of the toe berm's seaward face")
    lee_cot: float = param(1.5, minimum=0.0, step=0.25, label="lee slope cot", group="Lee side",
                           doc="cot of the lee (landward) slope, from the crest level")

    @property
    def crest_center(self) -> float:
        return -(self.crest_width + self.wall_width) / 2

    def section(self):
        cz, cw, base = self.crest_z, self.crest_width, self.base_z
        if not cz > base:
            raise ValueError("the armour crest must be above the base level")
        back = -cw - self.wall_width
        pts = [(back - (cz - base) * self.lee_cot, base, "base")]
        if self.wall_width > 0:
            if not self.wall_z > base:
                raise ValueError("the crown wall top must be above the base level")
            pts += [(back, cz, ""), (back, self.wall_z, "crown wall Rc"), (-cw, self.wall_z, ""), (-cw, cz, "")]
        else:
            pts.append((back, cz, "crest rear"))
        pts.append((0.0, cz, "crest Ac"))
        pts += sloping_front(0.0, cz, upper_cot=self.upper_cot, berm_width=self.berm_width, berm_z=self.berm_z,
                             berm_slope=self.berm_slope, lower_cot=self.lower_cot, toe_width=self.toe_width,
                             toe_z=self.toe_z, toe_cot=self.toe_cot, base_z=base)
        return _normalise(pts)


# ---------------------------------------------------------------------------
# Vertical, battered or steep walls
# ---------------------------------------------------------------------------
@register_shape("vertical_wall", "Vertical wall")
@dataclass(kw_only=True)
class VerticalWall(CrossSectionStructure):
    """Vertical, battered or steep wall (EurOtop chapter 7), alone or on a
    rubble foundation mound (composite vertical breakwater, caisson).

    The crest line is the top of the seaward face. The face falls from
    ``crest_z`` (``Rc``) to ``foot_z`` with ``face_cot`` horizontal metres
    per vertical metre (0 = vertical, 0.1 = 10:1 batter, 0.2 = 5:1, up to 1
    for a steep wall). With a mound the wall stands on a berm at ``foot_z``,
    ``mound_width`` wide, whose slope runs down to the base; without one
    the face continues down to the base. Behind the wall, an optional fill
    (``back_width`` > 0) at ``back_z``, else a vertical rear face.
    """

    base_z: float = param(-15.0, unit="m", label="base level",
                          doc="Level down to which the face and slopes run. Keep it below the bed (maximum rule)")
    crest_z: float = param(6.0, unit="m", label="crest level Rc", group="Wall", doc="Level of the wall top (m)")
    crest_width: float = param(2.0, unit="m", minimum=0.0, label="crest width", group="Wall",
                               doc="Width of the wall top (m)")
    face_cot: float = param(0.0, minimum=0.0, maximum=1.0, step=0.05, label="face batter (H/V)", group="Wall",
                            doc="Horizontal per vertical of the seaward face: 0 vertical, 0.1 = 10:1, 0.2 = 5:1")
    foot_z: float = param(-6.0, unit="m", label="wall foot level", group="Wall",
                          doc="Level of the foot of the face: top of the mound, or where the batter is measured")
    mound_width: float = param(0.0, unit="m", minimum=0.0, label="mound berm width B", group="Foundation mound",
                               doc="Width of the mound berm in front of the wall foot (0 = no mound)")
    mound_cot: float = param(2.0, minimum=0.0, step=0.25, label="mound slope cot", group="Foundation mound",
                             doc="cot of the mound's seaward slope")
    back_width: float = param(0.0, unit="m", minimum=0.0, label="fill width", group="Rear side",
                              doc="Width of a fill or promenade behind the wall (0 = vertical rear face)")
    back_z: float = param(4.0, unit="m", label="fill level", group="Rear side", doc="Level of the fill (m)")
    back_cot: float = param(0.0, minimum=0.0, step=0.5, label="fill slope cot", group="Rear side",
                            doc="cot of the landward slope of the fill (0 = vertical)")

    @property
    def crest_center(self) -> float:
        return -self.crest_width / 2

    def section(self):
        cz, cw, base = self.crest_z, self.crest_width, self.base_z
        if not base < self.foot_z < cz:
            raise ValueError("need base level < wall foot level < crest level")
        pts = []
        if self.back_width > 0:
            if not base < self.back_z <= cz:
                raise ValueError("the fill level must be above the base and not above the crest")
            edge = -cw - self.back_width
            pts += [(edge - (self.back_z - base) * self.back_cot, base, "base"),
                    (edge, self.back_z, "fill"), (-cw, self.back_z, "")]
        else:
            pts.append((-cw, base, "base"))
        pts += [(-cw, cz, "crest rear"), (0.0, cz, "crest Rc")]
        s_foot = self.face_cot * (cz - self.foot_z)
        pts.append((s_foot, self.foot_z, "wall foot"))
        if self.mound_width > 0:
            s = s_foot + self.mound_width
            pts += [(s, self.foot_z, "berm end"), (s + (self.foot_z - base) * self.mound_cot, base, "base")]
        else:
            pts.append((s_foot + self.face_cot * (self.foot_z - base), base, "base"))
        return _normalise(pts)
