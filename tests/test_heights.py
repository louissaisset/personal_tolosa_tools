"""Profiles against analytic values and height definitions on simple shapes."""

import math

import numpy as np
import pytest

from heightmap_cad.geometry import Circle, Rectangle
from heightmap_cad.heights import (
    HEIGHTS,
    PROFILES,
    ConstantHeight,
    CosineRamp,
    GaussianBump,
    LinearProfile,
    LinearSlope,
    Logarithmic,
    PlaneGradient,
    PowerCurve,
    RadialSlope,
    Smoothstep,
    Spherical,
)

T = np.array([0.0, 0.5, 1.0])


@pytest.mark.parametrize("profile, expected", [
    (LinearProfile(), [0.0, 0.5, 1.0]),
    (Smoothstep(), [0.0, 0.5, 1.0]),
    (CosineRamp(), [0.0, 0.5, 1.0]),
    (GaussianBump(mu=0.5, sigma=0.2), [math.exp(-0.5 * 2.5**2), 1.0, math.exp(-0.5 * 2.5**2)]),
    (GaussianBump(mu=0.0, sigma=0.5), [1.0, math.exp(-0.5), math.exp(-2.0)]),
    (PowerCurve(p=2.0), [0.0, 0.25, 1.0]),
    (PowerCurve(p=0.5), [0.0, math.sqrt(0.5), 1.0]),
    (Logarithmic(k=10.0), [0.0, math.log(6.0) / math.log(11.0), 1.0]),
    (Spherical(), [0.0, math.sqrt(0.75), 1.0]),
], ids=lambda v: getattr(v, "type_name", None) or "")
def test_profile_values(profile, expected):
    np.testing.assert_allclose(profile(T), expected, rtol=1e-12, atol=1e-15)


def test_smoothstep_and_cosine_at_quarter():
    assert Smoothstep()(0.25) == pytest.approx(3 * 0.0625 - 2 * 0.015625)
    assert CosineRamp()(0.25) == pytest.approx((1 - math.cos(math.pi / 4)) / 2)


def test_profiles_clip_t():
    for cls in PROFILES:
        p = cls()
        np.testing.assert_allclose(p([-1.0, 2.0]), p([0.0, 1.0]))


def test_log_requires_positive_k():
    with pytest.raises(ValueError):
        Logarithmic(k=0.0)


def test_constant():
    h = ConstantHeight(h=42).evaluate(np.zeros((3, 2)), np.zeros((3, 2)), Circle())
    assert h.shape == (3, 2) and np.all(h == 42)


def test_plane_gradient_relative_to_shape_center():
    shape = Rectangle(cx=100, cy=50, width=40, height=40)
    h = PlaneGradient(h0=10, gradient=0.5, direction=90)
    np.testing.assert_allclose(h.evaluate([100, 100, 120], [50, 60, 50], shape), [10, 15, 10])


def test_linear_slope_spans_footprint():
    shape = Rectangle(cx=0, cy=0, width=100, height=20)
    h = LinearSlope(direction=0, base=10, amplitude=50)
    np.testing.assert_allclose(h.evaluate([-50, 0, 50], [0, 0, 0], shape), [10, 35, 60])
    h.update(direction=180)
    np.testing.assert_allclose(h.evaluate([-50, 0, 50], [0, 0, 0], shape), [60, 35, 10])


def test_linear_slope_follows_profile_and_sector():
    shape = Circle(radius=10, sector_start=0, sector_stop=180)  # upper half disk
    h = LinearSlope(direction=90, base=0, amplitude=1, profile=Smoothstep())
    np.testing.assert_allclose(h.evaluate([0, 0, 0], [0, 5, 10], shape), [0, 0.5, 1], atol=1e-4)


def test_radial_cone_and_dome():
    disk = Circle(radius=100)
    cone = RadialSlope(base=0, amplitude=50, invert=True)
    np.testing.assert_allclose(cone.evaluate([0, 50, 100], [0, 0, 0], disk), [50, 25, 0], atol=1e-3)
    dome = RadialSlope(base=0, amplitude=100, invert=True, profile=Spherical())
    np.testing.assert_allclose(dome.evaluate([0, 60], [0, 0], disk), [100, 80], atol=1e-2)


def test_radial_explicit_radius_and_offset():
    h = RadialSlope(base=0, amplitude=10, radius=20, center_dx=5)
    vals = h.evaluate([5, 15, 25, 100], [0, 0, 0, 0], Circle(radius=1000))
    np.testing.assert_allclose(vals, [0, 5, 10, 10])


def test_radial_angle_mode():
    h = RadialSlope(mode="angle", base=0, amplitude=360, angle_start=0, angle_span=360)
    vals = h.evaluate([1, 0, -1, 0], [0, 1, 0, -1], Circle())
    np.testing.assert_allclose(vals, [0, 90, 180, 270])
    half = RadialSlope(mode="angle", amplitude=1, angle_start=90, angle_span=180)
    np.testing.assert_allclose(half.evaluate([0, -1, 0], [1, 0, -1], Circle()), [0, 0.5, 1])


def test_radial_mode_choice_validated():
    with pytest.raises(ValueError):
        RadialSlope(mode="spiral")


@pytest.mark.parametrize("cls", list(HEIGHTS), ids=lambda c: c.type_name)
def test_height_round_trip(cls):
    h = cls()
    assert HEIGHTS.create(h.to_dict()) == h


def test_nested_profile_round_trip():
    h = RadialSlope(profile=GaussianBump(mu=0.8, sigma=0.05), invert=True)
    back = HEIGHTS.create(h.to_dict())
    assert isinstance(back.profile, GaussianBump) and back.profile.mu == 0.8


# -- center -> boundary heights -------------------------------------------------------

from heightmap_cad.geometry import Ellipse, GeneralizedSquircle, Polygon, Squircle, Triangle  # noqa: E402
from heightmap_cad.geometry.base import rotate_to_local  # noqa: E402
from heightmap_cad.heights import CenterToBoundary  # noqa: E402


def test_center_boundary_values_on_circle():
    h = CenterToBoundary(h_center=300, h_boundary=100)
    np.testing.assert_allclose(h.evaluate([0, 25, 50, 50], [0, 0, 0, 0], Circle(radius=50)), [300, 200, 100, 100])


def test_center_boundary_slope_varies_with_direction():
    rect = Rectangle(width=200, height=100)
    h = CenterToBoundary(h_center=100, h_boundary=0)
    along_x = h.evaluate([0, 50, 100], [0, 0, 0], rect)
    along_y = h.evaluate([0, 0, 0], [0, 25, 50], rect)
    np.testing.assert_allclose(along_x, [100, 50, 0])
    np.testing.assert_allclose(along_y, [100, 50, 0])  # same drop over half the distance: twice as steep


@pytest.mark.parametrize("shape", [
    Rectangle(cx=3, cy=-2, width=80, height=30, rotation=20),
    Ellipse(cx=1, a=50, b=20, rotation=-35),
    Squircle(a=40, b=25, n=5, rotation=10),
    GeneralizedSquircle(sides=5, a=40, b=30, n=7, rotation=12),
    Triangle.from_center(5, 5, 40, rotation=7),
    Polygon(vertices=[[-30, -20], [40, -25], [35, 30], [-25, 25]]),
], ids=lambda s: s.type_name)
def test_boundary_is_at_boundary_height(shape):
    h = CenterToBoundary(h_center=50, h_boundary=-10, profile=Smoothstep())
    o = shape.outline(720)
    np.testing.assert_allclose(h.evaluate(o[:, 0], o[:, 1], shape), -10, atol=1e-3)
    cx, cy = shape.center
    assert h.evaluate(cx, cy, shape) == pytest.approx(50)


@pytest.mark.parametrize("shape", [
    Circle(cx=4, cy=-3, radius=30),
    Ellipse(a=50, b=20, rotation=-35),
    Squircle(a=40, b=25, n=5, rotation=10),
    Rectangle(width=80, height=30, rotation=20),
    GeneralizedSquircle(sides=7, a=40, b=30, n=4, rotation=12),
], ids=lambda s: s.type_name)
def test_analytic_gauge_matches_ray_casting(shape):
    xmin, ymin, xmax, ymax = shape.bounds()
    X, Y = np.meshgrid(np.linspace(xmin, xmax, 61), np.linspace(ymin, ymax, 61))
    m = shape.contains(X, Y)
    cx, cy = shape.center
    r, R = shape._ray_gauge(shape.full_geometry(720), X[m], Y[m], cx, cy)
    np.testing.assert_allclose(shape.gauge(X[m], Y[m]), r / R, atol=2e-3)


def test_spherical_reverse_gives_half_ellipsoid():
    e = Ellipse(a=100, b=50, rotation=30)
    dome = CenterToBoundary(h_center=100, h_boundary=0, profile=Spherical(), reverse=True)
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-100, 100, (2, 5000))
    m = e.contains(x, y)
    u, v = rotate_to_local(x[m], y[m], 0, 0, 30)
    expected = 100 * np.sqrt(np.clip(1 - (u / 100) ** 2 - (v / 50) ** 2, 0, None))
    np.testing.assert_allclose(dome.evaluate(x[m], y[m], e), expected, atol=1e-9)


def test_center_offset():
    c = Circle(radius=100)
    h = CenterToBoundary(h_center=100, h_boundary=0, center_dx=40, center_dy=-20)
    assert h.evaluate(40, -20, c) == pytest.approx(100)
    ang = np.linspace(0, 2 * np.pi, 25)
    np.testing.assert_allclose(h.evaluate(100 * np.cos(ang), 100 * np.sin(ang), c), 0, atol=1e-3)
    # half-way along the ray towards (100, -20): the boundary point at x = sqrt(100^2 - 20^2)
    xb = math.sqrt(100**2 - 20**2)
    assert h.evaluate((40 + xb) / 2, -20, c) == pytest.approx(50, abs=0.05)


@pytest.mark.parametrize("mode, kw", [("width", {"ring_width": 40}), ("ratio", {"ring_ratio": 0.6})])
def test_ring_runs_from_inner_to_outer_edge(mode, kw):
    ring = Circle(radius=100, ring_mode=mode, **kw)
    h = CenterToBoundary(h_center=200, h_boundary=0)
    np.testing.assert_allclose(h.evaluate([60, 80, 100, 0], [0, 0, 0, -70], ring), [200, 100, 0, 150], atol=0.05)


# -- 2D Gaussian hill and sum ---------------------------------------------------
from heightmap_cad.heights import GaussianHill, SumHeight  # noqa: E402


def test_gaussian_hill_values_rotation_and_offset():
    shape = Rectangle(cx=100, cy=50, width=2000, height=2000)
    h = GaussianHill(base=-5, amplitude=3, sigma_u=40, sigma_v=10, rotation=30, center_dx=20, center_dy=-10)
    c = np.array([120.0, 40.0])
    a = math.radians(30)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    pts = np.array([c, c + 40 * u, c + 10 * v, c + 80 * u + 20 * v, c - 40 * u])
    z = h.evaluate(pts[:, 0], pts[:, 1], shape)
    e = math.exp
    assert z == pytest.approx([-2, -5 + 3 * e(-0.5), -5 + 3 * e(-0.5), -5 + 3 * e(-4), -5 + 3 * e(-0.5)])
    # far away: the base
    assert h.evaluate(np.array([5000.0]), np.array([0.0]), shape)[0] == pytest.approx(-5)


def test_gaussian_hill_follows_the_shape_center():
    h = GaussianHill(amplitude=1, sigma_u=10, sigma_v=10, center_dx=5)
    for cx in (0.0, 300.0):
        shape = Circle(cx=cx, cy=0, radius=100)
        assert h.evaluate(np.array([cx + 5]), np.array([0.0]), shape)[0] == pytest.approx(1.0)


def test_gaussian_hill_validates_sigma():
    with pytest.raises(ValueError):
        GaussianHill(sigma_u=0.0)


def test_sum_adds_terms_on_the_same_shape():
    shape = Rectangle(cx=0, cy=0, width=200, height=100)
    slope = LinearSlope(direction=0, base=-50, amplitude=40, profile=CosineRamp())
    bump = GaussianHill(amplitude=2, sigma_u=30, sigma_v=5, center_dx=10)
    h = SumHeight(first=slope, second=bump)
    x = np.linspace(-100, 100, 41)
    y = np.full_like(x, 3.0)
    assert h.evaluate(x, y, shape) == pytest.approx(slope.evaluate(x, y, shape) + bump.evaluate(x, y, shape))


def test_sum_nested_round_trip_and_defaults_are_independent():
    h = SumHeight(first=SumHeight(first=LinearSlope(profile=GaussianBump(mu=0.3)), second=ConstantHeight(h=2)),
                  second=GaussianHill(rotation=45))
    back = HEIGHTS.create(h.to_dict())
    assert back == h
    assert back.first.first.profile.mu == pytest.approx(0.3)
    a, b = SumHeight(), SumHeight()
    a.second.update(amplitude=99)
    assert b.second.amplitude == 10.0
