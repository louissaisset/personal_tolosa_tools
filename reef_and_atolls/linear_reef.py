"""Synthetic linear (fringing or barrier) reefs built with heightmap_cad.

The deep ocean is on the left (west) and the land on the right (east). From
west to east: ocean floor, outer slope, forereef, reef flat, lagoon, land.
Describe a reef with :class:`LinearReefParams`; :func:`build_linear_reef`
turns it into a heightmap_cad :class:`~heightmap_cad.Project`.

Positions across the shore are distances ``s`` from the outer (ocean-side)
edge of the reef flat, positive toward the land. Positions along the shore
are northings ``y`` (m). Values are elevations in meters, positive up.

The layering rules are those of the atoll builder: every band is a strip
whose edges are shared exactly with its neighbours; a channel is a gap left
in the reef flat and forereef, over a hidden slope that shows only in the
gaps; motu and ridges are shallower features on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from heightmap_cad import (
    CenterToBoundary,
    ConstantHeight,
    CosineRamp,
    Ellipse,
    Feature,
    GaussianBump,
    GaussianHill,
    Grid,
    LinearProfile,
    LinearSlope,
    Profile,
    Project,
    Projection,
    Rectangle,
    SumHeight,
)

from common import cli, sample_points, write_project

__all__ = [
    "LinearReefParams", "Channel", "Motu", "Ridge", "Spurs",
    "build_linear_reef", "write_linear_reef", "run", "sample_points",
]


COASTS = ("straight", "convex", "concave")


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class Channel:
    """A pass through the reef flat and forereef, centered on northing ``y``,
    ``width`` wide. Its floor runs from the lagoon to the top of the slope."""

    y: float
    width: float = 120.0


@dataclass
class Motu:
    """An emerged island on the reef flat, from northing ``y0`` to ``y1``.

    It starts ``inset`` m inside the reef flat's outer edge and is ``width``
    wide across the shore. With ``profile=None`` its height is the constant
    ``z``; otherwise it is ``shore_z + (z - shore_z) * profile(t)`` with ``t``
    going from 0 on the lagoon side to 1 on the ocean side.
    """

    y0: float
    y1: float
    inset: float = 40.0
    width: float = 150.0
    z: float = 3.0
    shore_z: float = 0.5
    profile: Profile | None = field(default_factory=lambda: GaussianBump(mu=0.5, sigma=0.2))


@dataclass
class Ridge:
    """A horizontal stretch at ``z``, shallower than the reef flat, along the
    reef flat's outer edge from northing ``y0`` to ``y1``, ``width`` wide."""

    y0: float
    y1: float
    width: float = 25.0
    z: float = -0.5


@dataclass
class Spurs:
    """Spurs and grooves on the forereef: many elongated Gaussian ridges
    across the forereef, riding on its surface; the grooves are the forereef
    surface left between them.

    Spur axes are ``spacing`` m apart along the shore, each moved by a random
    ``±jitter/2 * spacing``. A spur is ``height`` m high (randomly scaled by
    ``1 ± height_jitter``), with Gaussian standard deviations ``sigma_across``
    (alongshore) and ``sigma_along`` (across the shore, randomly scaled by
    ``1 ± length_jitter``), centered at ``position`` across the forereef
    (0 = reef flat edge, 1 = slope top). Each is cut ``cutoff`` standard
    deviations from its axis along the shore. Across the shore it spans the
    forereef and stops at its edges, so keep ``sigma_along`` small enough
    for the Gaussian to fade there (the defaults leave about 1 % of the
    height at the edges). Spurs that would touch a channel are left out.
    ``y0``/``y1`` limit them to part of the shore (default: all of it).
    """

    spacing: float = 40.0
    jitter: float = 0.4
    sigma_across: float = 6.0
    sigma_along: float = 25.0
    position: float = 0.5
    height: float = 2.0
    height_jitter: float = 0.3
    length_jitter: float = 0.3
    cutoff: float = 3.0
    y0: float | None = None
    y1: float | None = None
    seed: int = 0


@dataclass
class LinearReefParams:
    """Every parameter of one linear reef. Elevations in meters, positive up.

    From west to east: ocean floor at ``ocean_z``; outer slope
    (``slope_width``, or ``slope_gradient`` m/m) up to ``slope_top_z``;
    forereef (``forereef_width``) up to ``reef_z`` with ``forereef_profile``
    (``t`` = 0 at the reef flat, 1 at the slope top); reef flat
    (``reef_width``) at ``reef_z``, its outer edge at easting ``reef_x``;
    lagoon (``lagoon_width``) at ``lagoon_z`` on the reef side, rising to
    ``lagoon_shore_z`` at the shore with ``lagoon_profile`` if that is set;
    land rising from ``beach_z`` at the shore to ``land_z`` at the east edge
    of the grid, ``land_width`` further, with ``land_profile``.

    ``coast`` sets the shape of every band edge:

    * ``"straight"``: north-south lines; every band is a rectangle.
    * ``"convex"``: a headland bulging toward the ocean; ``"concave"``: a
      bay. Every band edge is an ellipse with semi-axes ``radius_x`` (across
      the shore) and ``radius_y`` (along the shore) at the reef flat's outer
      edge, scaled about a common center: east of the coast for ``"convex"``,
      west of it for ``"concave"``. Widths are measured at y = 0, where the
      ellipse axis points across the shore; along the coast each band keeps
      the same fraction of the distance to the center. The arc must span the
      whole grid alongshore.

    The grid covers ``length`` m alongshore (centered on y = 0) and
    ``ocean_margin`` m of ocean floor west of the slope foot.
    """

    reef_x: float = 0.0
    length: float = 8000.0
    coast: str = "straight"
    radius_x: float = 8000.0
    radius_y: float = 12000.0

    ocean_z: float = -300.0
    slope_top_z: float = -50.0
    reef_z: float = -1.5
    lagoon_z: float = -15.0
    lagoon_shore_z: float | None = -2.0
    beach_z: float = 0.5
    land_z: float = 15.0

    slope_width: float = 500.0
    slope_gradient: float | None = None
    forereef_width: float = 150.0
    forereef_profile: Profile = field(default_factory=CosineRamp)
    forereef_reverse: bool = False
    reef_width: float = 300.0
    lagoon_width: float = 1200.0
    lagoon_profile: Profile = field(default_factory=LinearProfile)
    land_width: float = 1000.0
    land_profile: Profile = field(default_factory=LinearProfile)

    channels: list[Channel] = field(default_factory=list)
    motu: list[Motu] = field(default_factory=list)
    ridges: list[Ridge] = field(default_factory=list)
    spurs: Spurs | None = None

    ocean_margin: float = 1000.0
    resolution: float = 10.0
    lon_0: float = -149.5
    lat_0: float = -17.5

    def __post_init__(self):
        if not self.ocean_z < self.slope_top_z < self.reef_z:
            raise ValueError("need ocean_z < slope_top_z < reef_z")
        if not self.lagoon_z < self.reef_z:
            raise ValueError("the lagoon must be deeper than the reef flat (lagoon_z < reef_z)")
        if self.lagoon_shore_z is not None and not self.lagoon_shore_z < self.beach_z:
            raise ValueError("lagoon_shore_z must be below beach_z")
        if not 0 < self.beach_z <= self.land_z:
            raise ValueError("need 0 < beach_z <= land_z")
        if self.slope_gradient is not None and self.slope_gradient <= 0:
            raise ValueError("slope_gradient must be > 0")
        for name in ("length", "slope_width", "forereef_width", "reef_width", "lagoon_width",
                     "land_width", "resolution"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.ocean_margin < 0:
            raise ValueError("ocean_margin must be >= 0")
        if self.coast not in COASTS:
            raise ValueError(f"coast must be one of {COASTS}")
        if self.radius_x <= 0 or self.radius_y <= 0:
            raise ValueError("radius_x and radius_y must be > 0")

    @property
    def outer_slope_width(self) -> float:
        """Horizontal width of the outer slope (m)."""
        if self.slope_gradient is not None:
            return (self.slope_top_z - self.ocean_z) / self.slope_gradient
        return self.slope_width

    # cross-shore positions s of the band edges (0 = reef flat outer edge)
    @property
    def s_slope_foot(self) -> float:
        return -(self.forereef_width + self.outer_slope_width)

    @property
    def s_shore(self) -> float:
        return self.reef_width + self.lagoon_width


# ---------------------------------------------------------------------------
# Geometry: bands across the shore
# ---------------------------------------------------------------------------
class _Straight:
    """Straight coast: every band is a rectangle between two eastings.

    ``band(s0, s1, y0, y1)`` is the strip between cross-shore positions
    ``s0 < s1``, cut to northings ``[y0, y1]`` (the whole grid by default).
    ``ramp(z0, z1, side, ...)`` is a height going from ``z0`` on ``side``
    ("ocean" or "land") of the band to ``z1`` on the other side, with
    ``profile(t)`` (``t`` = 0 on ``side``) or ``1 - profile(1 - t)`` with
    ``reverse``.
    """

    def __init__(self, p: LinearReefParams):
        self.p = p
        self.grid = self._grid()
        _, self.ymin, _, self.ymax = self.grid.bounds

    def x(self, s: float) -> float:
        return self.p.reef_x + s

    def point(self, s: float, y: float) -> tuple[float, float]:
        """Plane coordinates of cross-shore position ``s`` at northing ``y``."""
        return self.x(s), y

    def across_angle(self, y: float) -> float:
        """Direction across the shore (toward the land) at northing ``y`` (deg)."""
        return 0.0

    def along_interval(self, y_center: float, half: float) -> tuple[float, float]:
        """Alongshore interval of half-width ``half`` (m) around ``y_center``."""
        return y_center - half, y_center + half

    def _grid(self) -> Grid:
        p = self.p
        xmin = math.floor((self.x(p.s_slope_foot) - p.ocean_margin) / 100.0) * 100.0
        xmax = math.ceil((self.x(p.s_shore) + p.land_width) / 100.0) * 100.0
        h = math.ceil(p.length / 2 / 100.0) * 100.0
        return Grid(width=xmax - xmin, height=2 * h, res_x=p.resolution, res_y=p.resolution,
                    center_x=(xmin + xmax) / 2, center_y=0.0)

    def interior(self, s: float) -> list:
        """Shapes covering everything landward of cross-shore position ``s``."""
        s_east = self.grid.bounds[2] - self.p.reef_x
        return [self.band(s, s_east)] if s_east > s + 1e-6 else []

    def band(self, s0: float, s1: float, y0: float | None = None, y1: float | None = None) -> Rectangle:
        y0 = self.ymin if y0 is None else y0
        y1 = self.ymax if y1 is None else y1
        x0, x1 = self.x(s0), self.x(s1)
        return Rectangle(cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, width=x1 - x0, height=y1 - y0)

    def ramp(self, z0: float, z1: float, side: str, profile: Profile | None = None, reverse: bool = False):
        profile = LinearProfile() if profile is None else profile.copy()
        # LinearSlope: t = 0 on the back edge of `direction` (0 = t grows eastward)
        if reverse:  # z0 + (z1 - z0)(1 - f(1 - t)) = z1 + (z0 - z1) f(t'), t' from the other side
            z0, z1, side = z1, z0, "land" if side == "ocean" else "ocean"
        direction = 0.0 if side == "ocean" else 180.0
        return LinearSlope(direction=direction, base=z0, amplitude=z1 - z0, profile=profile)


class _Curved:
    """Convex or concave coast: every band is a portion of an elliptical
    ring, the ellipses being scaled copies about a common center.

    The cross-shore position ``s`` maps to the ellipse scaled by
    ``k(s) = 1 - sign * s / radius_x`` (``sign`` = +1 when the center is on
    the land side, convex; -1 when it is in the ocean, concave). Bands are
    ``ratio`` rings, so neighbouring bands share their edge exactly, cut to
    the half facing the ocean (convex) or the land (concave). Alongshore
    northings are turned into sector angles through the reef-flat mid-line,
    so every piece that shares a gap edge has the same angle.
    """

    def __init__(self, p: LinearReefParams):
        self.p = p
        self.a, self.b = p.radius_x, p.radius_y
        self.sign = 1.0 if p.coast == "convex" else -1.0
        self.cx, self.cy = p.reef_x + self.sign * self.a, 0.0
        self.half_plane = (90.0, 270.0) if p.coast == "convex" else (-90.0, 90.0)
        self.inner_side = "land" if p.coast == "convex" else "ocean"
        self.h = math.ceil(p.length / 2 / 100.0) * 100.0
        s_span = p.s_shore + p.land_width if p.coast == "convex" else p.s_slope_foot
        if self.k(s_span) <= 0:
            raise ValueError("radius_x is too small: a band reaches the ellipse center")
        s_min = p.s_shore if p.coast == "convex" else p.s_slope_foot   # smallest band edge
        if self.b * self.k(s_min) < self.h:
            raise ValueError(f"radius_y is too small: the coast arc must span the grid alongshore "
                             f"(need radius_y * k >= {self.h:g} m; got {self.b * self.k(s_min):.0f} m)")
        self.grid = self._grid()
        _, self.ymin, _, self.ymax = self.grid.bounds
        self.s_ref = p.reef_width / 2  # alongshore positions are read on the reef-flat mid-line

    def k(self, s: float) -> float:
        return 1.0 - self.sign * s / self.a

    def point(self, s: float, y: float) -> tuple[float, float]:
        k = self.k(s)
        r = 1.0 - (y / (self.b * k)) ** 2
        if r < 0:
            raise ValueError(f"northing {y} is beyond the band at s = {s}")
        return self.cx - self.sign * self.a * k * math.sqrt(r), y

    def across_angle(self, y: float) -> float:
        px, py = self.point(0.0, y)
        return math.degrees(math.atan2(py - self.cy, px - self.cx))

    def along_interval(self, y_center: float, half: float) -> tuple[float, float]:
        return y_center - half, y_center + half

    def _angle(self, y: float) -> float:
        px, py = self.point(self.s_ref, y)
        a = math.degrees(math.atan2(py - self.cy, px - self.cx))
        return a % 360.0 if self.p.coast == "convex" else a

    def _sector(self, y0, y1) -> tuple[float, float]:
        lo = None if y0 is None or y0 <= self.ymin else y0
        hi = None if y1 is None or y1 >= self.ymax else y1
        if self.p.coast == "convex":  # west side: the angle grows southward
            return (self.half_plane[0] if hi is None else self._angle(hi),
                    self.half_plane[1] if lo is None else self._angle(lo))
        return (self.half_plane[0] if lo is None else self._angle(lo),
                self.half_plane[1] if hi is None else self._angle(hi))

    def _ellipse(self, k: float) -> Ellipse:
        return Ellipse(cx=self.cx, cy=self.cy, a=self.a * k, b=self.b * k)

    def _grid(self) -> Grid:
        p, h = self.p, self.h
        foot = [self.point(p.s_slope_foot, y)[0] for y in (0.0, h)]
        shore = [self.point(p.s_shore, y)[0] for y in (0.0, h)]
        xmin = math.floor((min(foot) - p.ocean_margin) / 100.0) * 100.0
        xmax = math.ceil((max(shore) + p.land_width) / 100.0) * 100.0
        return Grid(width=xmax - xmin, height=2 * h, res_x=p.resolution, res_y=p.resolution,
                    center_x=(xmin + xmax) / 2, center_y=0.0)

    def band(self, s0: float, s1: float, y0: float | None = None, y1: float | None = None) -> Ellipse:
        k0, k1 = self.k(s0), self.k(s1)
        k_out, k_in = max(k0, k1), min(k0, k1)
        shape = self._ellipse(k_out)
        start, stop = self._sector(y0, y1)
        shape.update(ring_mode="ratio", ring_ratio=k_in / k_out, sector_start=start, sector_stop=stop)
        return shape

    def ramp(self, z0: float, z1: float, side: str, profile: Profile | None = None, reverse: bool = False):
        profile = LinearProfile() if profile is None else profile.copy()
        # center-to-boundary on a ratio ring: t = 0 on the inner edge
        if side == self.inner_side:
            return CenterToBoundary(h_center=z0, h_boundary=z1, profile=profile, reverse=reverse)
        # t measured from the outer edge: z0 + (z1 - z0) f(1 - t) = z1 + (z0 - z1)(1 - f(1 - t))
        return CenterToBoundary(h_center=z1, h_boundary=z0, profile=profile, reverse=not reverse)

    def interior(self, s: float) -> list:
        g = self.grid
        xmin, ymin, xmax, ymax = g.bounds
        if self.p.coast == "convex":
            shapes = [self._ellipse(self.k(s))]          # inside the coast ellipse
            if xmax > self.cx:                           # and east of its center
                shapes.append(Rectangle(cx=(self.cx + xmax) / 2, cy=g.center_y, width=xmax - self.cx,
                                        height=ymax - ymin))
            return shapes
        # concave: outside the coast ellipse, up to one that holds the whole grid
        corners_x, corners_y = np.array([xmin, xmax, xmin, xmax]), np.array([ymin, ymin, ymax, ymax])
        k_far = 1.01 * float(self._ellipse(1.0).gauge(corners_x, corners_y).max())
        k = self.k(s)
        if k_far <= k:
            return []
        shape = self._ellipse(k_far)
        shape.update(ring_mode="ratio", ring_ratio=k / k_far, sector_start=self.half_plane[0],
                     sector_stop=self.half_plane[1])
        return [shape]


# ---------------------------------------------------------------------------
# Alongshore intervals
# ---------------------------------------------------------------------------
def _overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _channel_gaps(p: LinearReefParams, geo) -> list[tuple[float, float]]:
    gaps = sorted((c.y - c.width / 2, c.y + c.width / 2) for c in p.channels)
    for c in p.channels:
        if c.width <= 0:
            raise ValueError("channel width must be > 0")
    for g in gaps:
        if g[0] <= geo.ymin or g[1] >= geo.ymax:
            raise ValueError(f"channel {g} must lie inside the grid (y in {geo.ymin}..{geo.ymax})")
    for a, b in zip(gaps, gaps[1:]):
        if _overlap(a, b):
            raise ValueError(f"channels overlap: {a} and {b}")
    return gaps


def _portions(gaps, ymin: float, ymax: float) -> list[tuple[float, float]]:
    """Alongshore pieces of the reef left between the gaps."""
    edges = [ymin] + [v for g in gaps for v in g] + [ymax]
    return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]


def _check_clear_of_channels(what: str, y0: float, y1: float, gaps) -> None:
    if not y0 < y1:
        raise ValueError(f"{what}: need y0 < y1")
    for g in gaps:
        if _overlap((y0, y1), g):
            raise ValueError(f"{what} ({y0}, {y1}) overlaps the channel {g}: it would fill the channel")


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
def build_linear_reef(params: LinearReefParams) -> Project:
    """Build the heightmap_cad project of one linear reef."""
    p = params
    geo = _Straight(p) if p.coast == "straight" else _Curved(p)
    gaps = _channel_gaps(p, geo)
    project = Project(grid=geo.grid, projection=Projection(lon_0=p.lon_0, lat_0=p.lat_0))
    add = project.add
    g = project.grid
    s_fore, s_lagoon, s_shore = -p.forereef_width, p.reef_width, p.s_shore

    # 1. ocean floor over the whole grid
    xmin, ymin, xmax, ymax = g.bounds
    add(Feature(Rectangle(cx=g.center_x, cy=g.center_y, width=xmax - xmin, height=ymax - ymin),
                ConstantHeight(h=p.ocean_z), name="ocean floor"))

    # 2. outer slope
    add(Feature(geo.band(p.s_slope_foot, s_fore), geo.ramp(p.ocean_z, p.slope_top_z, "ocean"),
                name="outer slope"))

    # Forereef and reef flat heights
    fore_profile = dict(profile=p.forereef_profile, reverse=p.forereef_reverse)
    fore_height = geo.ramp(p.reef_z, p.slope_top_z, "land", **fore_profile)
    reef_height = ConstantHeight(h=p.reef_z)

    if not gaps:
        add(Feature(geo.band(s_fore, 0.0), fore_height, name="forereef"))       # 3. forereef
        add(Feature(geo.band(0.0, s_lagoon), reef_height, name="reef flat"))    # 4. reef flat
    else:
        # Hidden slope under the reef band, shown only in the gaps (see atoll.py):
        # forereef - hidden = (reef_z - z_mid) * (1 - profile(t)) >= 0.
        z_mid = p.lagoon_z + (p.slope_top_z - p.lagoon_z) * p.reef_width / (p.reef_width + p.forereef_width)
        add(Feature(geo.band(0.0, s_lagoon), geo.ramp(p.lagoon_z, z_mid, "land"),
                    name="channel floor (under reef flat)"))
        add(Feature(geo.band(s_fore, 0.0), geo.ramp(z_mid, p.slope_top_z, "land", **fore_profile),
                    name="channel floor (under forereef)"))
        parts = _portions(gaps, geo.ymin, geo.ymax)
        for i, (y0, y1) in enumerate(parts, 1):
            add(Feature(geo.band(s_fore, 0.0, y0, y1), fore_height.copy(), name=f"forereef {i}/{len(parts)}"))
        for i, (y0, y1) in enumerate(parts, 1):
            add(Feature(geo.band(0.0, s_lagoon, y0, y1), reef_height.copy(), name=f"reef flat {i}/{len(parts)}"))

    # 5. lagoon, from the reef flat to the shore
    if p.lagoon_shore_z is None:
        lagoon_height = ConstantHeight(h=p.lagoon_z)
    else:
        lagoon_height = geo.ramp(p.lagoon_z, p.lagoon_shore_z, "ocean", p.lagoon_profile)
    add(Feature(geo.band(s_lagoon, s_shore), lagoon_height, name="lagoon"))

    # 6. land: rising over land_width from the shore, then flat inland
    s_inland = s_shore + p.land_width
    add(Feature(geo.band(s_shore, s_inland), geo.ramp(p.beach_z, p.land_z, "ocean", p.land_profile),
                name="land"))
    for shape in geo.interior(s_inland):
        add(Feature(shape, ConstantHeight(h=p.land_z), name="inland"))

    # Spurs and grooves on the forereef
    if p.spurs is not None:
        for f in _spurs(p, geo, gaps, fore_height):
            add(f)

    # Optional elements on the reef flat
    for i, r in enumerate(p.ridges, 1):
        if not 0 < r.width <= p.reef_width:
            raise ValueError(f"ridge {i}: width must be in (0, reef_width]")
        if not r.z > p.reef_z:
            raise ValueError(f"ridge {i}: z must be shallower than the reef flat (z > reef_z)")
        _check_clear_of_channels(f"ridge {i}", r.y0, r.y1, gaps)
        add(Feature(geo.band(0.0, r.width, r.y0, r.y1), ConstantHeight(h=r.z), name=f"ridge {i}"))
    for i, m in enumerate(p.motu, 1):
        if m.inset < 0 or m.width <= 0 or m.inset + m.width > p.reef_width:
            raise ValueError(f"motu {i}: need inset >= 0, width > 0 and inset + width <= reef_width")
        if not m.z > 0 or (m.profile is not None and not m.shore_z > 0):
            raise ValueError(f"motu {i}: z and shore_z must be above sea level (> 0)")
        _check_clear_of_channels(f"motu {i}", m.y0, m.y1, gaps)
        height = (ConstantHeight(h=m.z) if m.profile is None
                  else geo.ramp(m.shore_z, m.z, "land", m.profile))
        add(Feature(geo.band(m.inset, m.inset + m.width, m.y0, m.y1), height, name=f"motu {i}"))
    return project


def _spurs(p: LinearReefParams, geo, gaps, fore_height) -> list[Feature]:
    """One feature per spur: a piece of the forereef band, cut along the
    shore, whose height is the forereef's own ramp plus a Gaussian. Being a
    piece of the same band, the ramp term equals the forereef surface."""
    sp = p.spurs
    for name in ("spacing", "sigma_across", "sigma_along", "cutoff"):
        if getattr(sp, name) <= 0:
            raise ValueError(f"spurs.{name} must be > 0")
    if not 0 <= sp.position <= 1:
        raise ValueError("spurs.position must be in [0, 1]")
    if not (0 <= sp.jitter < 1 and 0 <= sp.height_jitter < 1 and 0 <= sp.length_jitter < 1):
        raise ValueError("spurs jitters must be in [0, 1)")
    rng = np.random.default_rng(sp.seed)
    y0 = geo.ymin if sp.y0 is None else sp.y0
    y1 = geo.ymax if sp.y1 is None else sp.y1
    n = int((y1 - y0) // sp.spacing)
    s_axis = -p.forereef_width * sp.position
    half = sp.cutoff * sp.sigma_across
    out = []
    for k in range(n):
        y = y0 + sp.spacing * (k + 0.5 + sp.jitter * rng.uniform(-0.5, 0.5))
        amp = sp.height * (1 + sp.height_jitter * rng.uniform(-1, 1))
        length = sp.sigma_along * (1 + sp.length_jitter * rng.uniform(-1, 1))
        a0, a1 = geo.along_interval(y, half)
        if a0 < geo.ymin or a1 > geo.ymax or any(_overlap((a0, a1), g) for g in gaps):
            continue
        shape = geo.band(-p.forereef_width, 0.0, a0, a1)
        px, py = geo.point(s_axis, y)
        cx, cy = shape.center
        bump = GaussianHill(base=0.0, amplitude=amp, sigma_u=length, sigma_v=sp.sigma_across,
                            rotation=geo.across_angle(y), center_dx=px - cx, center_dy=py - cy)
        out.append(Feature(shape, SumHeight(first=fore_height.copy(), second=bump), name=f"spur {len(out) + 1}"))
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_linear_reef(params: LinearReefParams, json_path, tif_path=None, depth: bool = False) -> Project:
    """Build the reef, save the project JSON and, optionally, a GeoTIFF."""
    return write_project(build_linear_reef(params), json_path, tif_path, depth)


def run(params: LinearReefParams, name: str, argv=None) -> Project:
    """Command line for a generation script: ``[--out DIR] [--tif] [--depth]``."""
    return cli(build_linear_reef, params, name, argv)
