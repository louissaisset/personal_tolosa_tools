"""Extra heightmap_cad types for smooth reef bathymetries (a plugin).

Importing this module registers, in the heightmap_cad registries:

``channel_blend`` (height)
    ``first + w * (second - first)``: N equally spaced channels cut through a
    band. ``first`` is the band surface, ``second`` the channel floor, and the
    weight ``w`` goes smoothly from 0 (reef) to 1 (channel floor) across a
    bank, so channel walls are never vertical cuts. ``w`` depends only on the
    position along the outline, so one feature covers a whole ring.

``spur_pattern`` (height)
    Regularly spaced spurs: Gaussian ridges across a band, equally spaced
    along the outline. Meant to be added to the band surface with ``sum``.

``supergaussian`` (profile)
    ``exp(-0.5 |(t - mu) / sigma|^(2 order))``: a Gaussian for ``order = 1``,
    a flatter-topped bump for larger orders.

``sum`` (height)
    ``first + second``. Only registered when the toolbox does not already
    provide a ``sum`` type (the atoll_tool README says newer toolbox versions
    do; this one then takes over, with the same ``first``/``second`` fields).

Along-the-outline positions are measured as a fraction of the perimeter of the
band's outline (arc length), so channels and spurs are equally spaced in
metres along the reef, not in angle. Because every band of an atoll is a
scaled copy of the same outline, that fraction is the same for every band,
and a width given in metres at the reference length ``ref_length`` scales with
the distance from the atoll center, like the channel gaps of atoll_tool.

To open a project that uses these types in the editor, install atoll_tool
(``pip install -e atoll_tool``): its ``heightmap_cad.plugins`` entry point
(declared in pyproject.toml) then loads this module at startup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from heightmap_cad.heights import (
    HEIGHTS,
    PROFILES,
    ConstantHeight,
    HeightDefinition,
    Profile,
    Smoothstep,
    register_height,
    register_profile,
)
from heightmap_cad.registry import param

__all__ = ["ChannelBlend", "SpurPattern", "SuperGaussian", "SumHeight", "arc_fraction", "perimeter"]

_TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Arc length along a shape outline
# ---------------------------------------------------------------------------
def _arc_table(shape, n: int = 7200):
    """Polar angle -> cumulative arc-length fraction of the shape outline.

    Returns ``(theta, frac, length)``: ``theta`` ascending in
    ``[theta0, theta0 + 2 pi]`` and ``frac`` going from 0 to 1 over it. The
    outline must be star-shaped about the shape center (true for ellipses,
    squircles and N-sided squircles).
    """
    pts = np.asarray(shape.outline(n), dtype=float)
    cx, cy = shape.center
    th = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    order = np.argsort(th)
    pts, th = pts[order], th[order]
    seg = np.hypot(*(np.roll(pts, -1, axis=0) - pts).T)  # point i -> i + 1 (closing segment last)
    length = float(seg.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg[:-1])])
    theta = np.concatenate([th, [th[0] + _TWO_PI]])
    frac = np.concatenate([cum / length, [1.0]])
    return theta, frac, length


def arc_fraction(shape, theta_rad):
    """Arc-length fraction (in [0, 1]) of the outline point at polar angle
    ``theta_rad`` (radians, about the shape center). Only differences between
    fractions are meaningful, the origin is arbitrary."""
    theta, frac, _ = _arc_table(shape)
    t = (np.asarray(theta_rad, dtype=float) - theta[0]) % _TWO_PI + theta[0]
    return np.interp(t, theta, frac)


def perimeter(shape) -> float:
    """Perimeter (m) of the shape's outline (ring and sector are ignored)."""
    return _arc_table(shape)[2]


def _fraction_field(shape, x, y):
    cx, cy = shape.center
    return arc_fraction(shape, np.arctan2(np.asarray(y, dtype=float) - cy, np.asarray(x, dtype=float) - cx))


def _offset_to_nearest(f, f0, period):
    """Signed distance (fraction) from ``f`` to the nearest of the points
    ``f0 + k * period``."""
    return (f - f0 + 0.5 * period) % period - 0.5 * period


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------
@register_profile("supergaussian", "Super-Gaussian")
@dataclass(kw_only=True)
class SuperGaussian(Profile):
    """``exp(-0.5 |(t - mu) / sigma|^(2 order))``: Gaussian at ``order = 1``,
    flatter top and steeper (but smooth) sides as ``order`` grows."""

    mu: float = param(0.5, step=0.05, doc="Center of the bump in t")
    sigma: float = param(0.15, minimum=1e-6, step=0.01, doc="Half-width scale of the bump in t")
    order: float = param(3.0, minimum=1.0, maximum=20.0, step=0.5, label="order",
                         doc="1 = Gaussian; larger = flatter top")

    def f(self, t):
        return np.exp(-0.5 * np.abs((t - self.mu) / self.sigma) ** (2.0 * self.order))


# ---------------------------------------------------------------------------
# Heights
# ---------------------------------------------------------------------------
if "sum" in HEIGHTS:
    SumHeight = HEIGHTS.get("sum")
else:

    @register_height("sum", "Sum of two heights")
    @dataclass(kw_only=True)
    class SumHeight(HeightDefinition):
        """``first + second``, both evaluated on the same feature footprint."""

        first: HeightDefinition = param(ConstantHeight(h=0.0), kind="nested", family=HEIGHTS,
                                        doc="First term")
        second: HeightDefinition = param(ConstantHeight(h=0.0), kind="nested", family=HEIGHTS,
                                         doc="Second term")

        def evaluate(self, x, y, shape):
            return self.first.evaluate(x, y, shape) + self.second.evaluate(x, y, shape)


@register_height("channel_blend", "Channels (smooth banks)")
@dataclass(kw_only=True)
class ChannelBlend(HeightDefinition):
    """N equally spaced channels through a band, with smooth banks.

    ``height = first + w * (second - first)`` where ``w`` is 1 on the channel
    floor (within ``core_width / 2`` of the channel axis), 0 farther than
    ``core_width / 2 + bank_width`` and follows ``profile`` in between.

    Distances are measured along the outline, in metres at the reference
    length ``ref_length`` (the outline perimeter at the reef mid-line), and
    scale with the distance from the shape center. ``phase`` is the polar
    angle of the first channel axis (deg, CCW from east, absolute).
    """

    first: HeightDefinition = param(ConstantHeight(h=0.0), kind="nested", family=HEIGHTS,
                                    doc="Band surface (outside the channels)")
    second: HeightDefinition = param(ConstantHeight(h=-30.0), kind="nested", family=HEIGHTS,
                                     doc="Channel floor")
    n_channels: int = param(5, minimum=1, maximum=360, label="channels N", doc="Number of equally spaced channels")
    phase: float = param(0.0, kind="angle", step=5.0, doc="Polar angle of the first channel axis (deg)")
    core_width: float = param(150.0, unit="m", minimum=0.0, doc="Width of the channel floor at ref_length (m)")
    bank_width: float = param(100.0, unit="m", minimum=1e-6, doc="Width of each smooth bank at ref_length (m)")
    ref_length: float = param(10000.0, unit="m", minimum=1e-6, doc="Reference outline perimeter (m)")
    profile: Profile = param(Smoothstep(), kind="nested", family=PROFILES,
                             doc="Bank profile: 0 on the reef side, 1 on the channel side")

    def validate(self):
        super().validate()
        if (0.5 * self.core_width + self.bank_width) / self.ref_length > 0.5 / self.n_channels + 1e-12:
            raise ValueError("channels overlap: core_width / 2 + bank_width is more than half the channel spacing")

    def weight(self, x, y, shape) -> np.ndarray:
        """Channel weight ``w`` in [0, 1] at points ``(x, y)``."""
        f = _fraction_field(shape, x, y)
        f0 = float(arc_fraction(shape, math.radians(self.phase)))
        dist = np.abs(_offset_to_nearest(f, f0, 1.0 / self.n_channels))
        core = 0.5 * self.core_width / self.ref_length
        bank = self.bank_width / self.ref_length
        return self.profile(np.clip((core + bank - dist) / bank, 0.0, 1.0))

    def evaluate(self, x, y, shape):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        w = self.weight(x, y, shape)
        out = np.zeros(w.shape)
        reef = w < 1.0
        chan = w > 0.0
        if reef.any():
            out[reef] = (1.0 - w[reef]) * self.first.evaluate(x[reef], y[reef], shape)
        if chan.any():
            out[chan] += w[chan] * self.second.evaluate(x[chan], y[chan], shape)
        return out


@register_height("spur_pattern", "Spurs and grooves")
@dataclass(kw_only=True)
class SpurPattern(HeightDefinition):
    """Regularly spaced spurs across a band (to be added to its surface).

    Spur ``k`` has its axis along the ray at arc-length fraction
    ``f0 + (phase_shift + k) / n_spurs``, so the spurs are equally spaced
    along the outline. Alongshore the height is a Gaussian of standard
    deviation ``sigma_across``; across the band it is a Gaussian in the ring
    coordinate ``t`` centered at ``position`` with standard deviation
    ``sigma_along`` (both in metres, at ``ref_length`` and ``band_width``).
    Between spurs the pattern is 0 (the grooves are the band surface).
    """

    amplitude: float = param(2.0, unit="m", doc="Spur height above the groove (m)")
    n_spurs: int = param(400, minimum=1, label="spurs N", doc="Number of spurs around the outline")
    phase: float = param(0.0, kind="angle", step=5.0, doc="Reference polar angle (deg)")
    phase_shift: float = param(0.0, minimum=0.0, maximum=1.0, step=0.1,
                               doc="Shift of the first spur from the reference angle, in spur spacings")
    sigma_across: float = param(6.0, unit="m", minimum=1e-6, doc="Alongshore standard deviation (m)")
    sigma_along: float = param(22.0, unit="m", minimum=1e-6, doc="Cross-shore standard deviation (m)")
    position: float = param(0.5, minimum=0.0, maximum=1.0, step=0.05,
                            doc="Spur axis across the band (t: 0 inner edge, 1 outer edge)")
    ref_length: float = param(10000.0, unit="m", minimum=1e-6, doc="Reference outline perimeter (m)")
    band_width: float = param(150.0, unit="m", minimum=1e-6, doc="Band width along the semi-axis a (m)")

    def evaluate(self, x, y, shape):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        period = 1.0 / self.n_spurs
        f = _fraction_field(shape, x, y)
        f0 = float(arc_fraction(shape, math.radians(self.phase))) + self.phase_shift * period
        d = _offset_to_nearest(f, f0, period)
        sf = self.sigma_across / self.ref_length
        # nearest axis plus its two neighbours: the pattern is continuous between spurs
        along = sum(np.exp(-0.5 * ((d + j * period) / sf) ** 2) for j in (-1, 0, 1))
        t = shape.radial_coordinate(x, y)
        across = np.exp(-0.5 * ((t - self.position) / (self.sigma_along / self.band_width)) ** 2)
        return self.amplitude * along * across
