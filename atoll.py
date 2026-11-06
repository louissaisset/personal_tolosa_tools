"""Synthetic atoll bathymetries built with heightmap_cad.

Describe an atoll with :class:`AtollParams`, then :func:`build_atoll` turns it
into a heightmap_cad :class:`~heightmap_cad.Project` and :func:`write_atoll`
saves the project JSON and, optionally, a GeoTIFF.

Values are elevations in meters, positive up: sea level is 0 and a depth of
300 m is -300. Features are combined by a per-pixel maximum, so the
shallowest value wins. A feature can never dig into another one, so the
builder follows these rules:

* The building shape is the outer edge of the reef flat. Every band, the
  lagoon, the motu and the ridge are the same native shape scaled about its
  center (only the semi-axes change), so the project stays small and editable.
* The reef flat, forereef and outer slope are rings in ``ratio`` mode, not
  solid shapes, so the lagoon inside them stays deep. A ratio ring's inner
  edge is the scaled copy of its outline, which is exactly the outline of the
  next band inwards: neighbouring bands share their edge, and no pixel center
  can fall between them and show the ocean floor.
* A channel is a gap left in the reef flat and forereef rings. A hidden
  slope runs under the whole reef band, deeper than the reef everywhere, and
  shows only in the gaps.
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
    GeneralizedSquircle,
    Grid,
    LinearProfile,
    Profile,
    Project,
    Projection,
    Rectangle,
    Shape,
    Spherical,
    Squircle,
)

from common import cli, sample_points, write_project

__all__ = [
    "AtollParams", "Channel", "Motu", "Island", "Ridge",
    "build_atoll", "write_atoll", "sample_points", "run",
]

BUILDING_SHAPES = (Ellipse, Squircle, GeneralizedSquircle)
"""Shapes with semi-axes ``a`` and ``b`` that can be scaled about their center."""


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class Channel:
    """A pass through the reef, from the lagoon to the top of the outer slope.

    ``angle`` is the polar angle of the channel axis about the building center,
    in degrees counterclockwise from east (absolute, like heightmap_cad
    sectors). ``width`` is measured across the ray at the middle of the reef
    flat; the channel sides are rays from the building center.
    """

    angle: float
    width: float = 150.0


@dataclass
class Motu:
    """An emerged island on the reef flat: a ring portion inside the reef band.

    ``start``/``stop`` give its angular extent (deg, CCW from east, about the
    building center). ``inset`` is its distance from the outer edge of the
    reef flat and ``width`` its width across the band, both measured along
    the semi-axis ``a`` like every band width. With ``profile=None`` its
    height is the constant ``z``. Otherwise the height across the band is
    ``shore_z + (z - shore_z) * profile(t)``, where ``t`` runs from 0 on the
    lagoon side to 1 on the ocean side (a center-to-boundary height on the
    ring). The default Gaussian bump makes a dome whose crest is mid-band.
    """

    start: float
    stop: float
    inset: float = 50.0
    width: float = 200.0
    z: float = 3.0
    shore_z: float = 0.5
    profile: Profile | None = field(default_factory=lambda: GaussianBump(mu=0.5, sigma=0.2))


@dataclass
class Island:
    """An island inside the lagoon.

    ``shape`` is any heightmap_cad shape in absolute plane coordinates (m).
    Its outline is the shoreline at ``shore_z``. The height reaches ``peak_z``
    at the shape center, with ``profile`` read from the boundary inwards when
    ``reverse`` is set (spherical + reverse gives a half-ellipsoid dome).
    """

    shape: Shape
    peak_z: float = 15.0
    shore_z: float = 0.5
    profile: Profile = field(default_factory=Spherical)
    reverse: bool = True


@dataclass
class Ridge:
    """A short, narrow, horizontal stretch of reef along the outer edge of
    the reef flat, shallower than the reef flat. Angles and width as for
    :class:`Motu`."""

    start: float
    stop: float
    width: float = 30.0
    z: float = -0.5


@dataclass
class AtollParams:
    """Every parameter of one atoll. Elevations are in meters, positive up.

    The building ``shape`` (an :class:`~heightmap_cad.Ellipse`,
    :class:`~heightmap_cad.Squircle` or
    :class:`~heightmap_cad.GeneralizedSquircle`; its position, size and
    rotation are used, ring and sector settings are ignored) is the outer
    edge of the reef flat. From the open ocean inwards:

    * ocean floor at ``ocean_z`` over the whole grid;
    * outer slope, ``slope_width`` wide, from ``ocean_z`` up to
      ``slope_top_z`` (``slope_gradient``, if set, gives the width instead);
    * forereef, ``forereef_width`` wide, from ``slope_top_z`` up to
      ``reef_z`` with ``forereef_profile``; ``t`` is 0 at the reef flat and 1
      at the slope top (``forereef_reverse`` uses ``1 - profile(1 - t)``);
    * reef flat, ``reef_width`` wide, at ``reef_z``;
    * lagoon at ``lagoon_z`` (``lagoon_center_z``, if set, deepens it toward
      the center with ``lagoon_profile``).

    Every band is the building shape scaled about its center, so the widths
    are measured along the semi-axis ``a`` (the shape's local x axis). Along
    any other ray a band keeps the same fraction of the distance to the
    center: along ``b`` an ellipse's bands are ``b / a`` times as wide.
    """

    shape: Shape = field(default_factory=lambda: Ellipse(a=6000.0, b=4000.0))

    ocean_z: float = -300.0
    slope_top_z: float = -50.0
    reef_z: float = -1.5
    lagoon_z: float = -30.0

    slope_width: float = 500.0
    slope_gradient: float | None = None
    forereef_width: float = 150.0
    forereef_profile: Profile = field(default_factory=CosineRamp)
    forereef_reverse: bool = False
    reef_width: float = 400.0
    lagoon_center_z: float | None = None
    lagoon_profile: Profile = field(default_factory=LinearProfile)

    channels: list[Channel] = field(default_factory=list)
    motu: list[Motu] = field(default_factory=list)
    islands: list[Island] = field(default_factory=list)
    ridges: list[Ridge] = field(default_factory=list)

    resolution: float = 10.0
    margin: float = 1000.0
    lon_0: float = -148.0
    lat_0: float = -15.0

    def __post_init__(self):
        if not isinstance(self.shape, BUILDING_SHAPES):
            raise TypeError("shape must be an Ellipse, a Squircle or a GeneralizedSquircle")
        if not self.ocean_z < self.slope_top_z < self.reef_z:
            raise ValueError("need ocean_z < slope_top_z < reef_z")
        if not self.lagoon_z < self.reef_z:
            raise ValueError("the lagoon must be deeper than the reef flat (lagoon_z < reef_z)")
        if self.lagoon_center_z is not None and not self.lagoon_center_z < self.reef_z:
            raise ValueError("lagoon_center_z must be deeper than the reef flat")
        if self.slope_gradient is not None and self.slope_gradient <= 0:
            raise ValueError("slope_gradient must be > 0")
        for name in ("slope_width", "forereef_width", "reef_width", "resolution"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.reef_width >= self.shape.a:
            raise ValueError("the reef flat leaves no lagoon: reef_width must be < the semi-axis a")
        if self.margin < 0:
            raise ValueError("margin must be >= 0")

    @property
    def center(self) -> tuple[float, float]:
        return self.shape.center

    @property
    def outer_slope_width(self) -> float:
        """Horizontal width of the outer slope (m) along the semi-axis ``a``,
        from ``slope_gradient`` when it is set, else ``slope_width``."""
        if self.slope_gradient is not None:
            return (self.slope_top_z - self.ocean_z) / self.slope_gradient
        return self.slope_width


# ---------------------------------------------------------------------------
# Geometry: scaled copies of the building shape
# ---------------------------------------------------------------------------
class _Scaler:
    """Builds copies of the building shape scaled about its center.

    A copy is described by its distance ``d`` (m) outside the building
    outline along the semi-axis ``a`` (negative inside): its semi-axes are
    ``a * s`` and ``b * s`` with ``s = 1 + d / a``.
    """

    def __init__(self, shape: Shape):
        self.base = shape.copy()
        self.base.update(ring_mode="off", sector_start=0.0, sector_stop=360.0, sector_dx=0.0, sector_dy=0.0)
        self.a = self.base.a

    def scale(self, d: float) -> float:
        s = 1.0 + d / self.a
        if s <= 0:
            raise ValueError(f"a band reaches the center ({-d:g} m inside the reef edge, semi-axis a = {self.a:g} m)")
        return s

    def solid(self, d: float) -> Shape:
        s = self.scale(d)
        out = self.base.copy()
        out.update(a=self.base.a * s, b=self.base.b * s)
        return out

    def ring(self, d_outer: float, d_inner: float, start: float | None = None, stop: float | None = None) -> Shape:
        """Ring between the copies at ``d_outer`` and ``d_inner``, optionally
        cut to the sector ``start -> stop``."""
        out = self.solid(d_outer)
        out.update(ring_mode="ratio", ring_ratio=self.scale(d_inner) / self.scale(d_outer))
        if start is not None:
            out.update(sector_start=float(start), sector_stop=float(stop))
        return out

    def boundary_distance(self, angle_deg: float, d: float = 0.0) -> float:
        """Distance from the center to the copy at ``d`` along ``angle_deg``."""
        cx, cy = self.base.center
        a = math.radians(angle_deg)
        g = float(self.base.gauge(np.array(cx + math.cos(a)), np.array(cy + math.sin(a))))
        return self.scale(d) / g


# ---------------------------------------------------------------------------
# Angular intervals (degrees, CCW from east, about the building center)
# ---------------------------------------------------------------------------
def _span(start: float, stop: float) -> float:
    """Width of the sector ``start -> stop`` going counterclockwise."""
    span = (stop - start) % 360.0
    if span <= 0:
        raise ValueError(f"empty or full angular extent {start} -> {stop}")
    return span


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    (a0, a1), (b0, b1) = a, b
    return (b0 - a0) % 360.0 < _span(a0, a1) or (a0 - b0) % 360.0 < _span(b0, b1)


def _channel_gaps(p: AtollParams, sc: _Scaler) -> list[tuple[float, float]]:
    """Angular gap ``(start, stop)`` of each channel, sorted by start.

    The width is measured across the ray at the middle of the reef flat:
    half-angle = atan(width / 2 / r), with r the distance from the center to
    the reef mid-line along the channel axis.
    """
    gaps = []
    for ch in p.channels:
        if ch.width <= 0:
            raise ValueError("channel width must be > 0")
        r = sc.boundary_distance(ch.angle, -p.reef_width / 2)
        half = math.degrees(math.atan2(ch.width / 2, r))
        gaps.append(((ch.angle - half) % 360.0, (ch.angle + half) % 360.0))
    gaps.sort()
    for i, g in enumerate(gaps):
        for h in gaps[i + 1:]:
            if _overlap(g, h):
                raise ValueError(f"channels overlap: gaps {g} and {h} (deg)")
    return gaps


def _portions(gaps: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sectors of the ring left between consecutive gaps (``stop > start``)."""
    out = []
    for i, (_, stop) in enumerate(gaps):
        nxt = gaps[(i + 1) % len(gaps)][0]
        out.append((stop, stop + (nxt - stop) % 360.0))
    return out


def _check_clear_of_channels(what: str, extent: tuple[float, float], gaps) -> None:
    for g in gaps:
        if _overlap(extent, g):
            raise ValueError(f"{what} {extent} overlaps a channel gap {g}: it would fill the channel")


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
def build_atoll(params: AtollParams) -> Project:
    """Build the heightmap_cad project of one atoll."""
    p = params
    sc = _Scaler(p.shape)
    # band edges, as distances outside the reef edge along the semi-axis a
    d_slope = p.forereef_width + p.outer_slope_width   # outer edge of the outer slope
    d_fore = p.forereef_width                          # top of the slope
    d_lagoon = -p.reef_width                           # inner edge of the reef flat
    gaps = _channel_gaps(p, sc)

    project = Project(grid=_grid(p, sc.solid(d_slope)), projection=Projection(lon_0=p.lon_0, lat_0=p.lat_0))
    add = project.add
    g = project.grid

    # 1. ocean floor over the whole grid
    xmin, ymin, xmax, ymax = g.bounds
    add(Feature(Rectangle(cx=g.center_x, cy=g.center_y, width=xmax - xmin, height=ymax - ymin),
                ConstantHeight(h=p.ocean_z), name="ocean floor"))

    # 2. outer slope: from the slope top (inner edge) down to the ocean floor
    add(Feature(sc.ring(d_slope, d_fore), CenterToBoundary(h_center=p.slope_top_z, h_boundary=p.ocean_z),
                name="outer slope"))

    # Forereef and reef flat heights
    fore_profile = dict(profile=p.forereef_profile.copy(), reverse=p.forereef_reverse)
    fore_height = CenterToBoundary(h_center=p.reef_z, h_boundary=p.slope_top_z, **fore_profile)
    reef_height = ConstantHeight(h=p.reef_z)

    if not gaps:
        add(Feature(sc.ring(d_fore, 0.0), fore_height, name="forereef"))         # 3. forereef
        add(Feature(sc.ring(0.0, d_lagoon), reef_height, name="reef flat"))      # 4. reef flat
    else:
        # Hidden slope under the whole reef band, from the lagoon floor to the
        # slope top; it shows only in the channel gaps. It is two features
        # meeting at depth z_mid on the reef edge. The outer one uses the
        # forereef's own profile, so it stays below the forereef everywhere:
        # forereef - hidden = (reef_z - z_mid) * (1 - profile(t)) >= 0.
        z_mid = p.lagoon_z + (p.slope_top_z - p.lagoon_z) * p.reef_width / (p.reef_width + p.forereef_width)
        add(Feature(sc.ring(0.0, d_lagoon), CenterToBoundary(h_center=p.lagoon_z, h_boundary=z_mid),
                    name="channel floor (under reef flat)"))
        add(Feature(sc.ring(d_fore, 0.0),
                    CenterToBoundary(h_center=z_mid, h_boundary=p.slope_top_z, **fore_profile),
                    name="channel floor (under forereef)"))
        # 3-4. forereef and reef flat, split into the portions between gaps
        parts = _portions(gaps)
        for i, (a0, a1) in enumerate(parts, 1):
            add(Feature(sc.ring(d_fore, 0.0, a0, a1), fore_height.copy(), name=f"forereef {i}/{len(parts)}"))
        for i, (a0, a1) in enumerate(parts, 1):
            add(Feature(sc.ring(0.0, d_lagoon, a0, a1), reef_height.copy(), name=f"reef flat {i}/{len(parts)}"))

    # 5. lagoon: solid, inside the reef flat
    if p.lagoon_center_z is None:
        lagoon_height = ConstantHeight(h=p.lagoon_z)
    else:
        lagoon_height = CenterToBoundary(h_center=p.lagoon_center_z, h_boundary=p.lagoon_z,
                                         profile=p.lagoon_profile.copy())
    lagoon = sc.solid(d_lagoon)
    add(Feature(lagoon, lagoon_height, name="lagoon"))

    # Optional elements, all shallower than what they sit on
    for i, r in enumerate(p.ridges, 1):
        add(_ridge(p, sc, r, gaps, f"ridge {i}"))
    for i, m in enumerate(p.motu, 1):
        add(_motu(p, sc, m, gaps, f"motu {i}"))
    for i, isl in enumerate(p.islands, 1):
        add(_island(lagoon, isl, f"island {i}"))
    return project


def _ridge(p: AtollParams, sc: _Scaler, r: Ridge, gaps, name: str) -> Feature:
    """Ring portion along the outer edge of the reef flat."""
    span = _span(r.start, r.stop)
    if not 0 < r.width <= p.reef_width:
        raise ValueError(f"{name}: width must be in (0, reef_width]")
    if not r.z > p.reef_z:
        raise ValueError(f"{name}: z must be shallower than the reef flat (z > reef_z)")
    _check_clear_of_channels(name, (r.start, r.stop), gaps)
    shape = sc.ring(0.0, -r.width, r.start, r.start + span)
    return Feature(shape, ConstantHeight(h=r.z), name=name)


def _motu(p: AtollParams, sc: _Scaler, m: Motu, gaps, name: str) -> Feature:
    """Ring portion inside the reef band, ``inset`` from its outer edge."""
    span = _span(m.start, m.stop)
    if m.inset < 0 or m.width <= 0 or m.inset + m.width > p.reef_width:
        raise ValueError(f"{name}: need inset >= 0, width > 0 and inset + width <= reef_width")
    if not m.z > 0 or (m.profile is not None and not m.shore_z > 0):
        raise ValueError(f"{name}: z and shore_z must be above sea level (> 0)")
    _check_clear_of_channels(name, (m.start, m.stop), gaps)
    shape = sc.ring(-m.inset, -(m.inset + m.width), m.start, m.start + span)
    if m.profile is None:
        height = ConstantHeight(h=m.z)
    else:  # t = 0 on the lagoon side, 1 on the ocean side
        height = CenterToBoundary(h_center=m.shore_z, h_boundary=m.z, profile=m.profile.copy())
    return Feature(shape, height, name=name)


def _island(lagoon: Shape, isl: Island, name: str) -> Feature:
    """Island in the lagoon: shoreline at ``shore_z``, ``peak_z`` at its center."""
    if not 0 < isl.shore_z <= isl.peak_z:
        raise ValueError(f"{name}: need 0 < shore_z <= peak_z")
    shape = isl.shape.copy()
    if not lagoon.footprint().contains(shape.footprint()):
        raise ValueError(f"{name}: the island must lie inside the lagoon")
    height = CenterToBoundary(h_center=isl.peak_z, h_boundary=isl.shore_z,
                              profile=isl.profile.copy(), reverse=isl.reverse)
    return Feature(shape, height, name=name)


def _grid(p: AtollParams, outer: Shape) -> Grid:
    """Grid centered on the building center, covering the outer slope plus
    ``margin``, with a half-extent rounded up to 100 m."""
    cx, cy = p.center
    xmin, ymin, xmax, ymax = outer.bounds()
    hx = math.ceil((max(xmax - cx, cx - xmin) + p.margin) / 100.0) * 100.0
    hy = math.ceil((max(ymax - cy, cy - ymin) + p.margin) / 100.0) * 100.0
    return Grid(width=2 * hx, height=2 * hy, res_x=p.resolution, res_y=p.resolution,
                center_x=cx, center_y=cy)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_atoll(params: AtollParams, json_path, tif_path=None, depth: bool = False) -> Project:
    """Build the atoll, save the project JSON and, optionally, a GeoTIFF
    (elevations, or positive depths with ``depth``)."""
    return write_project(build_atoll(params), json_path, tif_path, depth)


def run(params: AtollParams, name: str, argv=None) -> Project:
    """Command line for a generation script: ``[--out DIR] [--tif] [--depth]``."""
    return cli(build_atoll, params, name, argv)
