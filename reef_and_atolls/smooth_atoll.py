"""Smooth synthetic atoll: sloping reef, power-law forereef, spurs and grooves,
N equally spaced channels with smooth banks, optional ridge, smooth lagoon edge.

Built on atoll_tool (scaled-copy ring bands with shared edges, see atoll.py)
and the plugin types of ``reef_extras``. Same conventions as atoll_tool:
elevations in metres, positive up; angles in degrees CCW from east, absolute
about the building center; band widths measured along the semi-axis ``a``.

From the open ocean inwards (every band is the building shape scaled about
its center, a ``ratio`` ring whose inner edge is the next band's outer edge):

    ocean floor            ocean_z, over the whole grid
    outer slope            slope_gradient (45 deg = 1.0): ocean_z -> slope_top_z
    forereef               slope_top_z -> reef_z_outer, PowerCurve(forereef_power),
                           with regularly spaced spurs and grooves
    reef flat              reef_z_outer (ocean side) -> reef_z_inner (lagoon side),
                           linear, with an optional ridge
    lagoon slope           reef_z_inner -> lagoon_z, smooth profile (no vertical edge)
    lagoon                 lagoon_z, uniform

Channels (``n_channels``, equally spaced along the reef outline) cross the
forereef, reef flat and lagoon slope. The channel floor is flat at ``lagoon_z``
through the reef and lagoon slope and deepens over the forereef to
``slope_top_z`` with the forereef's own profile. Reef and channel are joined by
smooth banks (a ``channel_blend`` height, see reef_extras), so the walls have
no vertical edge; spurs and the ridge fade out in the banks too.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

from heightmap_cad import (
    CenterToBoundary,
    ConstantHeight,
    Feature,
    GaussianBump,
    GeneralizedSquircle,
    Grid,
    PowerCurve,
    Profile,
    Project,
    Projection,
    Rectangle,
    Shape,
    Smoothstep,
)

import reef_extras  # registers channel_blend, spur_pattern, supergaussian (and sum if missing)
from reef_extras import ChannelBlend, SpurPattern, SuperGaussian, SumHeight, perimeter

from atoll import BUILDING_SHAPES, _Scaler, _grid
from common import cli, sample_points, write_project

__all__ = ["SmoothAtollParams", "RidgeParams", "SpurParams", "build_smooth_atoll", "write_smooth_atoll",
           "run", "sample_points"]


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class RidgeParams:
    """A continuous ridge along the reef flat (interrupted by the channels).

    Its height is added to the reef flat surface, so it rides on the reef
    slope. ``kind="gaussian"`` is a Gaussian bump; ``kind="flat"`` a
    flatter-topped super-Gaussian of order ``flat_order`` (a plateau of about
    ``2 * sigma`` with smooth sides). ``position`` is across the reef flat
    (0 lagoon side, 1 ocean side), ``sigma`` in metres along ``a``.
    """

    kind: str = "gaussian"
    height: float = 1.0
    position: float = 0.8
    sigma: float = 25.0
    flat_order: float = 3.0


@dataclass
class SpurParams:
    """Regularly spaced spurs and grooves on the forereef.

    Spurs are Gaussian ridges across the forereef, ``spacing`` m apart along
    the outline (rounded so that the count is a whole number, and a multiple
    of the number of channels so that every channel sees the same pattern).
    The grooves are the forereef surface between them. They need a fine grid
    (resolution 1 to 2 m for 6 m wide spurs).
    """

    spacing: float = 40.0
    height: float = 2.0
    sigma_across: float = 6.0
    sigma_along: float = 22.0
    position: float = 0.5


@dataclass
class SmoothAtollParams:
    """Every parameter of one smooth atoll. Elevations in metres, positive up."""

    shape: Shape = field(default_factory=lambda: GeneralizedSquircle(a=3000.0, b=3000.0, sides=5, n=5.0))

    # elevations
    ocean_z: float = -100.0
    slope_top_z: float = -50.0
    reef_z_outer: float = -1.0
    reef_z_inner: float = -3.0
    lagoon_z: float = -30.0

    # outer slope: 45 deg = gradient 1.0 (width = (slope_top_z - ocean_z) / gradient)
    slope_gradient: float | None = 1.0
    slope_width: float = 50.0            # used when slope_gradient is None

    # forereef: slope_top_z -> reef_z_outer with t ** forereef_power (t = 0 at the reef flat)
    forereef_width: float = 150.0
    forereef_power: float = 3.0

    # reef flat, and the smooth edge towards the lagoon
    reef_width: float = 400.0
    lagoon_slope_width: float = 200.0
    lagoon_profile: Profile = field(default_factory=Smoothstep)

    # channels: n equally spaced along the reef outline, smooth banks
    n_channels: int = 5
    channel_width: float = 150.0         # flat floor, at the reef mid-line (m)
    channel_bank_width: float = 100.0    # each smooth bank (m)
    channel_phase: float | None = None   # polar angle of the first channel; None = shape rotation
    channel_profile: Profile = field(default_factory=Smoothstep)

    ridge: RidgeParams | None = field(default_factory=RidgeParams)
    spurs: SpurParams | None = field(default_factory=SpurParams)

    resolution: float = 2.0
    margin: float = 1000.0
    lon_0: float = -148.0
    lat_0: float = -15.0

    def __post_init__(self):
        if not isinstance(self.shape, BUILDING_SHAPES):
            raise TypeError("shape must be an Ellipse, a Squircle or a GeneralizedSquircle")
        if not self.ocean_z < self.slope_top_z < self.reef_z_outer < 0:
            raise ValueError("need ocean_z < slope_top_z < reef_z_outer < 0")
        if not self.reef_z_inner <= self.reef_z_outer:
            raise ValueError("the reef must not rise towards the lagoon (reef_z_inner <= reef_z_outer)")
        if not self.lagoon_z < self.reef_z_inner:
            raise ValueError("the lagoon must be deeper than the reef flat (lagoon_z < reef_z_inner)")
        if self.slope_gradient is not None and self.slope_gradient <= 0:
            raise ValueError("slope_gradient must be > 0")
        for name in ("slope_width", "forereef_width", "reef_width", "lagoon_slope_width", "resolution"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.forereef_power <= 0:
            raise ValueError("forereef_power must be > 0")
        if self.reef_width + self.lagoon_slope_width >= 0.9 * self.shape.a:
            raise ValueError("reef_width + lagoon_slope_width must be well below the semi-axis a (lagoon too small)")
        if self.margin < 0:
            raise ValueError("margin must be >= 0")
        if not isinstance(self.n_channels, int) or self.n_channels < 0:
            raise ValueError("n_channels must be an integer >= 0")
        if self.n_channels:
            if self.channel_width <= 0 or self.channel_bank_width <= 0:
                raise ValueError("channel_width and channel_bank_width must be > 0")
            if not self.slope_top_z < self.lagoon_z:
                raise ValueError("with channels, lagoon_z must be shallower than slope_top_z "
                                 "(the channel floor deepens over the forereef)")
        if self.ridge is not None:
            r = self.ridge
            if r.kind not in ("gaussian", "flat"):
                raise ValueError("ridge.kind must be 'gaussian' or 'flat'")
            if r.height <= 0 or r.sigma <= 0 or not 0 < r.position < 1 or r.flat_order < 1:
                raise ValueError("ridge: need height > 0, sigma > 0, 0 < position < 1, flat_order >= 1")
            if self.reef_z_outer + r.height > 0:
                raise ValueError("ridge: the crest would rise above sea level (reef_z_outer + height > 0)")
            if (self.ridge_edge_tail() > 0.03):
                raise ValueError("ridge: its tail at the reef flat edges exceeds 3 % of its height and would leave a "
                                 "step; reduce sigma or move it towards the middle of the reef flat")
        if self.spurs is not None:
            s = self.spurs
            if min(s.spacing, s.sigma_across, s.sigma_along) <= 0 or s.height <= 0 or not 0 <= s.position <= 1:
                raise ValueError("spurs: need spacing, sigmas and height > 0, 0 <= position <= 1")
            if s.sigma_across * 2.5 > s.spacing / 2:
                raise ValueError("spurs: sigma_across is too large for the spacing (grooves would vanish)")
            if self.resolution > 2.5:
                warnings.warn(f"spurs are {s.sigma_across:g} m wide (sigma): use a resolution of 1 to 2 m "
                              f"(now {self.resolution:g} m)", stacklevel=2)

    # -- derived -------------------------------------------------------------
    @property
    def center(self) -> tuple[float, float]:
        return self.shape.center

    @property
    def outer_slope_width(self) -> float:
        if self.slope_gradient is not None:
            return (self.slope_top_z - self.ocean_z) / self.slope_gradient
        return self.slope_width

    @property
    def phase(self) -> float:
        """Polar angle of the first channel (deg)."""
        return float(self.shape.rotation) if self.channel_phase is None else float(self.channel_phase)

    @property
    def forereef_profile(self) -> PowerCurve:
        return PowerCurve(p=self.forereef_power)

    def ridge_profile(self) -> Profile:
        r = self.ridge
        sigma_t = r.sigma / self.reef_width
        if r.kind == "gaussian":
            return GaussianBump(mu=r.position, sigma=sigma_t)
        return SuperGaussian(mu=r.position, sigma=sigma_t, order=r.flat_order)

    def ridge_edge_tail(self) -> float:
        """Largest value of the ridge profile at the two edges of the reef flat."""
        prof = self.ridge_profile()
        return float(max(prof(0.0), prof(1.0)))


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
def build_smooth_atoll(params: SmoothAtollParams) -> Project:
    """Build the heightmap_cad project of one smooth atoll."""
    p = params
    sc = _Scaler(p.shape)
    # band edges: distances outside the reef edge along the semi-axis a
    d_slope = p.forereef_width + p.outer_slope_width
    d_fore = p.forereef_width
    d_reef_in = -p.reef_width
    d_lagoon = -(p.reef_width + p.lagoon_slope_width)

    project = Project(grid=_grid(p, sc.solid(d_slope)), projection=Projection(lon_0=p.lon_0, lat_0=p.lat_0))
    add = project.add
    g = project.grid

    # reference lengths (m): outline perimeters at the middle of each band
    L_reef = perimeter(sc.solid(-p.reef_width / 2))
    L_fore = perimeter(sc.solid(p.forereef_width * (p.spurs.position if p.spurs else 0.5)))

    def with_channels(first, second):
        if not p.n_channels:
            return first
        return ChannelBlend(first=first, second=second, n_channels=p.n_channels, phase=p.phase,
                            core_width=p.channel_width, bank_width=p.channel_bank_width, ref_length=L_reef,
                            profile=p.channel_profile.copy())

    # 1. ocean floor over the whole grid
    xmin, ymin, xmax, ymax = g.bounds
    add(Feature(Rectangle(cx=g.center_x, cy=g.center_y, width=xmax - xmin, height=ymax - ymin),
                ConstantHeight(h=p.ocean_z), name="ocean floor"))

    # 2. outer slope: linear, ocean_z (outer edge) -> slope_top_z (inner edge)
    add(Feature(sc.ring(d_slope, d_fore), CenterToBoundary(h_center=p.slope_top_z, h_boundary=p.ocean_z),
                name="outer slope"))

    # 3. forereef: reef_z_outer (inner edge) -> slope_top_z, power profile, spurs on top
    fore = CenterToBoundary(h_center=p.reef_z_outer, h_boundary=p.slope_top_z, profile=p.forereef_profile)
    if p.spurs is not None:
        s = p.spurs
        n_spurs = max(3, round(L_fore / s.spacing))
        if p.n_channels:   # same pattern in every channel sector, spurs symmetric about each channel axis
            n_spurs = max(p.n_channels, round(n_spurs / p.n_channels) * p.n_channels)
        pattern = SpurPattern(amplitude=s.height, n_spurs=n_spurs, phase=p.phase, phase_shift=0.5,
                              sigma_across=s.sigma_across, sigma_along=s.sigma_along, position=s.position,
                              ref_length=L_fore, band_width=p.forereef_width)
        fore = SumHeight(first=fore, second=pattern)
    fore_floor = CenterToBoundary(h_center=p.lagoon_z, h_boundary=p.slope_top_z, profile=p.forereef_profile)
    add(Feature(sc.ring(d_fore, 0.0), with_channels(fore, fore_floor), name="forereef (spurs, channels)"))

    # 4. reef flat: reef_z_inner (lagoon side) -> reef_z_outer, plus the optional ridge
    reef = CenterToBoundary(h_center=p.reef_z_inner, h_boundary=p.reef_z_outer)
    if p.ridge is not None:
        bump = CenterToBoundary(h_center=0.0, h_boundary=p.ridge.height, profile=p.ridge_profile())
        reef = SumHeight(first=reef, second=bump)
    add(Feature(sc.ring(0.0, d_reef_in), with_channels(reef, ConstantHeight(h=p.lagoon_z)),
                name="reef flat (ridge, channels)"))

    # 5. lagoon slope: smooth edge from the reef flat down to the lagoon floor
    lag_slope = CenterToBoundary(h_center=p.lagoon_z, h_boundary=p.reef_z_inner, profile=p.lagoon_profile.copy())
    add(Feature(sc.ring(d_reef_in, d_lagoon), with_channels(lag_slope, ConstantHeight(h=p.lagoon_z)),
                name="lagoon slope (channels)"))

    # 6. lagoon: uniform depth
    add(Feature(sc.solid(d_lagoon), ConstantHeight(h=p.lagoon_z), name="lagoon"))
    return project


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_smooth_atoll(params: SmoothAtollParams, json_path, tif_path=None, depth: bool = False) -> Project:
    """Build the atoll, save the project JSON and, optionally, a GeoTIFF."""
    return write_project(build_smooth_atoll(params), json_path, tif_path, depth)


def run(params: SmoothAtollParams, name: str, argv=None) -> Project:
    """Command line for a generation script: ``[--out DIR] [--tif] [--depth]``."""
    return cli(build_smooth_atoll, params, name, argv)
