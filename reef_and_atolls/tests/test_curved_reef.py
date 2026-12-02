"""Tests for convex and concave linear reefs (portions of scaled ellipses).

Along y = 0 the ellipse axis points across the shore, so the band edges sit
at the same eastings as on a straight coast. Every band is a scaled copy of
one ellipse, so along any ray from the common center the elevation, as a
function of the cross-shore position s, is the same as along y = 0.
"""

import math

import numpy as np
import pytest

from linear_reef import Motu, Ridge, Spurs, _Curved, build_linear_reef, sample_points
from test_linear_reef import CHANNELS, W_FORE, W_LAG, W_REEF, check_section, small

COASTS = ["convex", "concave"]


def curved(coast, **kw):
    return small(coast=coast, radius_x=5000, radius_y=8000, **kw)


def on_ray(project, geo, angle, s):
    """Elevations at cross-shore positions s along the ray at ``angle`` from the center."""
    a = math.radians(angle)
    r0 = 1.0 / float(geo._ellipse(1.0).gauge(np.array(geo.cx + math.cos(a)), np.array(geo.cy + math.sin(a))))
    r = r0 * np.array([geo.k(v) for v in s])
    return sample_points(project, geo.cx + r * math.cos(a), geo.cy + r * math.sin(a))


def axis_angle(coast):
    return 180.0 if coast == "convex" else 0.0


@pytest.mark.parametrize("coast", COASTS)
def test_grid_invariants(coast):
    p = curved(coast)
    project = build_linear_reef(p)
    z = project.compose()
    assert not np.any(z == project.nodata)
    assert z.min() == pytest.approx(p.ocean_z)
    assert z.max() == pytest.approx(p.land_z)
    assert {f.shape.type_name for f in project.features} <= {"rectangle", "ellipse"}
    # no pixel falls between the bands: classify every pixel by its cross-shore position
    geo = _Curved(p)
    X, Y = project.grid.pixel_centers()
    g = geo._ellipse(1.0).gauge(X, Y)
    s = geo.sign * p.radius_x * (1 - g)
    facing = (X <= geo.cx) if coast == "convex" else (X >= geo.cx)
    assert np.all(z[(s >= -W_FORE) & facing] >= p.slope_top_z - 1e-6)
    assert np.all(z[(s >= 0) & (s <= W_REEF) & facing] == pytest.approx(p.reef_z))
    assert np.all(z[(s >= W_REEF + W_LAG) | ~facing] >= p.beach_z - 1e-6)


@pytest.mark.parametrize("coast", COASTS)
def test_section_on_axis_is_exact(coast):
    p = curved(coast)
    check_section(build_linear_reef(p), p, 0.0)


@pytest.mark.parametrize("coast", COASTS)
@pytest.mark.parametrize("dy", [-3000.0, -1234.0, 2000.0, 3900.0])
def test_bands_are_scaled_copies_along_rays(coast, dy):
    p = curved(coast)
    project = build_linear_reef(p)
    geo = _Curved(p)
    s = np.linspace(p.s_slope_foot - 100, p.s_shore + p.land_width - 1, 400)
    px, py = geo.point(0.0, dy)
    angle = math.degrees(math.atan2(py - geo.cy, px - geo.cx))
    z, z_axis = on_ray(project, geo, angle, s), on_ray(project, geo, axis_angle(coast), s)
    inside = (z != project.nodata) & (z_axis != project.nodata)   # oblique rays leave the grid
    assert inside.sum() > 300
    assert z[inside] == pytest.approx(z_axis[inside], abs=1e-6)


@pytest.mark.parametrize("coast", COASTS)
def test_channels_continuous_along_rays(coast):
    p = curved(coast, channels=CHANNELS)
    project = build_linear_reef(p)
    geo = _Curved(p)
    for c in CHANNELS:
        a0, a1 = sorted((geo._angle(c.y - c.width / 2), geo._angle(c.y + c.width / 2)))
        for f in (0.5, 0.05, 0.95):
            angle = a0 + f * (a1 - a0)
            s = np.linspace(-W_FORE, W_REEF, 901)
            z = on_ray(project, geo, angle, s)
            assert np.all(z < p.reef_z - 10)
            assert np.all(np.diff(z) >= -1e-9)          # from the slope top up to the lagoon floor
            assert z[0] == pytest.approx(p.slope_top_z, abs=1e-3)
            assert z[-1] == pytest.approx(p.lagoon_z, abs=1e-3)
        # just outside the gap: the reef flat
        s = np.linspace(1, W_REEF - 1, 20)
        assert np.allclose(on_ray(project, geo, a0 - 0.2, s), p.reef_z)
        assert np.allclose(on_ray(project, geo, a1 + 0.2, s), p.reef_z)


@pytest.mark.parametrize("coast", COASTS)
def test_channels_connect_lagoon_to_ocean(coast):
    ndimage = pytest.importorskip("scipy.ndimage")
    for channels, n_deep in [([], 2), (CHANNELS, 1)]:
        p = curved(coast, channels=channels, lagoon_shore_z=None)
        z = build_linear_reef(p).compose()
        _, n = ndimage.label(z < p.reef_z - 1)
        assert n == n_deep


@pytest.mark.parametrize("coast", COASTS)
def test_motu_ridge_and_spurs(coast):
    p0 = curved(coast, channels=CHANNELS)
    p = curved(coast, channels=CHANNELS, spurs=Spurs(spacing=40),
               motu=[Motu(y0=-700, y1=-100), Motu(y0=300, y1=700, profile=None, z=2.0)],
               ridges=[Ridge(y0=-1400, y1=-1000), Ridge(y0=1200, y1=1450)])
    project = build_linear_reef(p)
    z, z0 = project.compose(), build_linear_reef(p0).compose()
    assert not np.any(z == project.nodata)
    X, Y = project.grid.pixel_centers()
    spurs = np.zeros(z.shape, dtype=bool)
    for f in project.features:
        m = f.shape.contains(X, Y)
        if f.name.startswith("motu"):
            assert m.sum() > 20 and np.all(z[m] > 0)
        elif f.name.startswith("ridge"):
            assert m.sum() > 10 and np.all(z[m] == pytest.approx(-0.5))
        elif f.name.startswith("spur"):
            spurs |= m
    # spurs only raise the forereef, never touch a channel, change nothing else
    assert spurs.any()
    assert np.all(z[spurs] >= z0[spurs] - 1e-6)
    geo = _Curved(p)
    s = geo.sign * p.radius_x * (1 - geo._ellipse(1.0).gauge(X, Y))
    assert np.all((s[spurs] >= -W_FORE - 1e-6) & (s[spurs] <= 1e-6))
    theta = np.degrees(np.arctan2(Y - geo.cy, X - geo.cx))
    if coast == "convex":
        theta %= 360.0
    for c in CHANNELS:
        a0, a1 = sorted((geo._angle(c.y - c.width / 2), geo._angle(c.y + c.width / 2)))
        assert not np.any(spurs & (theta > a0 + 1e-9) & (theta < a1 - 1e-9))
    other = ~spurs & ~np.any([f.shape.contains(X, Y) for f in project.features
                              if f.name.startswith(("motu", "ridge"))], axis=0)
    assert np.array_equal(z[other], z0[other])


@pytest.mark.parametrize("coast", COASTS)
def test_spurs_point_across_the_shore(coast):
    p = curved(coast, spurs=Spurs(spacing=200, jitter=0))
    project = build_linear_reef(p)
    geo = _Curved(p)
    for f in (f for f in project.features if f.name.startswith("spur")):
        g = f.height.second
        bx, by = f.shape.center[0] + g.center_dx, f.shape.center[1] + g.center_dy
        radial = math.degrees(math.atan2(by - geo.cy, bx - geo.cx))
        assert (g.rotation - radial) % 180 == pytest.approx(0, abs=0.5) or \
            (g.rotation - radial) % 180 == pytest.approx(180, abs=0.5)


@pytest.mark.parametrize("coast", COASTS)
def test_coast_curves_the_right_way(coast):
    p = curved(coast)
    geo = _Curved(p)
    x_mid, x_end = geo.point(0.0, 0.0)[0], geo.point(0.0, 3500.0)[0]
    assert x_mid == pytest.approx(p.reef_x)
    assert (x_end > x_mid) if coast == "convex" else (x_end < x_mid)


@pytest.mark.parametrize("kw", [dict(coast="convex", radius_y=1000), dict(coast="concave", radius_y=1000),
                                dict(coast="convex", radius_x=1000), dict(coast="concave", radius_x=500),
                                dict(coast="wavy")])
def test_bad_curves_rejected(kw):
    with pytest.raises(ValueError):
        build_linear_reef(small(**kw))
