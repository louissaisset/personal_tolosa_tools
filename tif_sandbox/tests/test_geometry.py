"""Containment, sectors, rotation, bounds and grips for every shape."""

import math

import numpy as np
import pytest

from heightmap_cad.geometry import (
    SHAPES,
    Circle,
    Ellipse,
    Polygon,
    Rectangle,
    Shape,
    Squircle,
    Triangle,
)


def pts(*xy):
    a = np.asarray(xy, dtype=float)
    return a[:, 0], a[:, 1]


# -- basic containment ------------------------------------------------------


def test_circle_contains():
    c = Circle(cx=10, cy=-5, radius=3)
    x, y = pts((10, -5), (13, -5), (13.01, -5), (12.2, -2.8), (10, -2), (10, -1.99))
    assert c.contains(x, y).tolist() == [True, True, False, False, True, False]


def test_contains_is_vectorized_and_keeps_shape():
    c = Circle(radius=1)
    X, Y = np.meshgrid(np.linspace(-2, 2, 7), np.linspace(-2, 2, 5))
    m = c.contains(X, Y)
    assert m.shape == X.shape and m.dtype == bool


def test_ellipse_axes_and_rotation():
    e = Ellipse(cx=0, cy=0, a=10, b=2)
    assert e.contains(*pts((9.9, 0), (0, 1.9))).all()
    assert not e.contains(*pts((0, 3), (10.1, 0))).any()
    r = Ellipse(cx=0, cy=0, a=10, b=2, rotation=90)
    assert r.contains(*pts((0, 9.9), (1.9, 0))).all()
    assert not r.contains(*pts((9.9, 0), (0, 10.1))).any()


def test_rectangle_rotation():
    r = Rectangle(cx=0, cy=0, width=10, height=2, rotation=45)
    d = 4.9 / math.sqrt(2)
    assert r.contains(*pts((d, d), (-d, -d), (0, 0))).all()
    assert not r.contains(*pts((d, -d), (4.0, 0.0))).any()
    # boundary is inside
    assert Rectangle(width=2, height=2).contains(*pts((1, 1), (-1, 0))).all()


def test_rectangle_bounds_rotated():
    r = Rectangle(width=2, height=2, rotation=45)
    xmin, ymin, xmax, ymax = r.bounds()
    assert xmax == pytest.approx(math.sqrt(2))
    assert ymin == pytest.approx(-math.sqrt(2))


def test_triangle_contains_both_orientations():
    ccw = Triangle(x1=0, y1=0, x2=10, y2=0, x3=0, y3=10)
    cw = Triangle(x1=0, y1=0, x2=0, y2=10, x3=10, y3=0)
    x, y = pts((1, 1), (5, 5), (5.1, 5), (-0.1, 1), (0, 0))
    expected = [True, True, False, False, True]
    assert ccw.contains(x, y).tolist() == expected
    assert cw.contains(x, y).tolist() == expected


def test_degenerate_triangle_contains_nothing():
    t = Triangle(x1=0, y1=0, x2=1, y2=1, x3=2, y3=2)
    assert not t.contains(*pts((1, 1), (0.5, 0.5))).any()


def test_triangle_from_center():
    t = Triangle.from_center(5, 5, 10, rotation=0)
    assert t.center == pytest.approx((5, 5))
    assert (t.x1, t.y1) == pytest.approx((5, 15))  # first vertex points north
    assert t.contains(*pts((5, 5))).all()


def test_polygon_concave():
    # an "L" shape
    p = Polygon(vertices=[[0, 0], [10, 0], [10, 2], [2, 2], [2, 10], [0, 10]])
    assert p.contains(*pts((1, 1), (1, 9), (9, 1), (0, 0))).all()
    assert not p.contains(*pts((5, 5), (11, 1))).any()


def test_polygon_needs_three_vertices():
    with pytest.raises(ValueError):
        Polygon(vertices=[[0, 0], [1, 1]])


# -- squircle ---------------------------------------------------------------


def test_squircle_n2_matches_ellipse():
    rng = np.random.default_rng(0)
    x = rng.uniform(-20, 20, 20000)
    y = rng.uniform(-20, 20, 20000)
    kw = dict(cx=1.5, cy=-2.0, a=12.0, b=5.0, rotation=33.0)
    sq = Squircle(n=2.0, **kw).contains(x, y)
    el = Ellipse(**kw).contains(x, y)
    assert np.array_equal(sq, el)


def test_squircle_exponent_behaviour():
    corner = pts((0.9, 0.9))
    edge_mid = pts((0.99, 0.0))
    diag = pts((0.6, 0.6))
    big = Squircle(a=1, b=1, n=20)
    assert big.contains(*corner).all()  # high n fills the square's corners
    assert not Squircle(a=1, b=1, n=2).contains(*corner).any()
    assert not Squircle(a=1, b=1, n=1).contains(*diag).any()  # rhombus: |x|+|y|<=1
    assert Squircle(a=1, b=1, n=1).contains(*pts((0.45, 0.45))).all()
    for n in (0.5, 1, 2, 4, 20):
        assert Squircle(a=1, b=1, n=n).contains(*edge_mid).all()


def test_squircle_area_monotonic_in_n():
    areas = [Squircle(a=1, b=1, n=n).footprint().area for n in (0.5, 1, 2, 4, 10)]
    assert areas == sorted(areas)
    assert areas[1] == pytest.approx(2.0, rel=1e-3)  # rhombus
    assert areas[2] == pytest.approx(math.pi, rel=1e-3)  # circle


# -- sectors ----------------------------------------------------------------


def test_full_sector_is_default():
    for cls in SHAPES:
        assert cls().is_full


def test_disk_quarter_sector():
    c = Circle(radius=10, sector_start=0, sector_stop=90)
    x, y = pts((5, 5), (-5, 5), (-5, -5), (5, -5), (5, 0), (0, 5))
    assert c.contains(x, y).tolist() == [True, False, False, False, True, True]


def test_sector_wraps_through_zero():
    c = Circle(radius=10, sector_start=315, sector_stop=405)  # -45..45
    x, y = pts((5, 0), (5, 4), (5, -4), (-5, 0), (0, 5))
    assert c.contains(x, y).tolist() == [True, True, True, False, False]
    c2 = Circle(radius=10, sector_start=-45, sector_stop=45)
    assert np.array_equal(c2.contains(x, y), c.contains(x, y))


def test_sector_angles_are_absolute_not_rotated():
    e = Ellipse(a=10, b=5, rotation=90, sector_start=0, sector_stop=180)
    assert e.contains(*pts((0, 5))).all()
    assert not e.contains(*pts((0, -5))).any()


def test_rectangle_sector_from_center():
    r = Rectangle(width=10, height=10, sector_start=90, sector_stop=180)
    x, y = pts((-2, 2), (2, 2), (-2, -2), (-4.9, 4.9))
    assert r.contains(x, y).tolist() == [True, False, False, True]


def test_squircle_and_ellipse_half_sector():
    for shape in (Squircle(a=10, b=5, n=4, sector_start=180, sector_stop=360),
                  Ellipse(a=10, b=5, sector_start=180, sector_stop=360)):
        assert shape.contains(*pts((0, -2), (3, -1))).all()
        assert not shape.contains(*pts((0, 2), (3, 1))).any()


def test_sector_apex_offset():
    c = Circle(radius=10, sector_start=0, sector_stop=90, sector_dx=-5, sector_dy=-5)
    # apex at (-5,-5): point (-1,-1) is up-right of the apex
    assert c.contains(*pts((-1, -1))).all()
    assert not c.contains(*pts((-6, -1))).any()


def test_triangle_sector_about_centroid():
    t = Triangle.from_center(0, 0, 10, sector_start=0, sector_stop=180)
    assert t.contains(*pts((0, 3))).all()
    assert not t.contains(*pts((0, -3))).any()


def test_sector_footprint_area():
    c = Circle(radius=10, sector_start=30, sector_stop=120)
    assert c.footprint().area == pytest.approx(math.pi * 100 / 4, rel=1e-3)


# -- bounds -----------------------------------------------------------------


@pytest.mark.parametrize("shape", [
    Circle(cx=3, cy=4, radius=7),
    Ellipse(cx=-2, cy=1, a=9, b=3, rotation=27),
    Rectangle(cx=1, cy=1, width=8, height=3, rotation=-60),
    Squircle(cx=0, cy=5, a=6, b=2, n=0.7, rotation=15),
    Squircle(cx=0, cy=5, a=6, b=2, n=8, rotation=15),
    Triangle(x1=0, y1=0, x2=5, y2=1, x3=2, y3=7),
    Polygon(vertices=[[0, 0], [4, 0], [5, 5], [-1, 3]]),
], ids=lambda s: s.type_name)
def test_bounds_enclose_shape(shape):
    xmin, ymin, xmax, ymax = shape.bounds()
    X, Y = np.meshgrid(np.linspace(xmin - 5, xmax + 5, 301), np.linspace(ymin - 5, ymax + 5, 301))
    m = shape.contains(X, Y)
    assert m.any()
    assert X[m].min() >= xmin - 1e-9 and X[m].max() <= xmax + 1e-9
    assert Y[m].min() >= ymin - 1e-9 and Y[m].max() <= ymax + 1e-9


# -- moving, resizing, grips --------------------------------------------------


@pytest.mark.parametrize("cls", list(SHAPES), ids=lambda c: c.type_name)
def test_translate_and_move_to(cls):
    s = cls()
    cx, cy = s.center
    s.translate(10, -20)
    assert s.center == pytest.approx((cx + 10, cy - 20))
    s.move_to(0, 0)
    assert s.center == pytest.approx((0, 0), abs=1e-9)


# Coastal structures are swept cross-sections drawn as polylines: they have no
# rings and their footprint width comes from their section, not from a box.
AREA_SHAPES = [c for c in SHAPES if getattr(c, "draw_mode", "place") != "polyline"]


@pytest.mark.parametrize("cls", AREA_SHAPES, ids=lambda c: c.type_name)
def test_from_bbox_fits_box(cls):
    s = cls.from_bbox(0, 0, 40, 20)
    assert isinstance(s, Shape)
    # bounds() may be conservative; the footprint itself must fill the box
    xmin, ymin, xmax, ymax = s.footprint().bounds
    assert xmin >= -1e-6 and ymin >= -1e-6 and xmax <= 40 + 1e-6 and ymax <= 20 + 1e-6
    assert xmax - xmin > 39 or ymax - ymin > 19  # a disk fills only the short side


def test_update_validates_and_rolls_back():
    c = Circle(radius=5)
    with pytest.raises(ValueError):
        c.update(radius=-1)
    assert c.radius == 5
    with pytest.raises(KeyError):
        c.update(nonsense=1)


def test_circle_radius_grip():
    c = Circle(cx=1, cy=1, radius=5)
    c.drag_control_point("radius", 1, 9)
    assert c.radius == pytest.approx(8)


def test_rectangle_corner_and_rotation_grips():
    r = Rectangle(width=4, height=2)
    r.drag_control_point("corner", 5, 3)
    assert (r.width, r.height) == pytest.approx((10, 6))
    r.drag_control_point("rotation", -1, 0)  # grip points along local +y
    assert r.rotation == pytest.approx(90)


def test_ellipse_axis_grips_in_rotated_frame():
    e = Ellipse(a=4, b=2, rotation=90)
    e.drag_control_point("a", 0, 7)
    assert e.a == pytest.approx(7)
    e.drag_control_point("b", -3, 0)
    assert e.b == pytest.approx(3)


def test_sector_grips_appear_and_drag():
    c = Circle(radius=10)
    assert {p.name for p in c.control_points()} == {"center", "radius"}
    c.update(sector_start=0, sector_stop=90)
    names = {p.name for p in c.control_points()}
    assert {"sector_start", "sector_stop"} <= names
    c.drag_control_point("sector_stop", -1, 0)  # 180 deg
    assert (c.sector_start, c.sector_stop) == pytest.approx((0, 180))
    c.drag_control_point("sector_start", 0, -1)  # 270 deg, stop stays at 180
    assert c.sector_start == pytest.approx(270)
    assert c.sector_stop % 360 == pytest.approx(180)


def test_polygon_vertex_grip():
    p = Polygon(vertices=[[0, 0], [1, 0], [0, 1]])
    p.drag_control_point("v1", 5, 0)
    assert p.vertices[1] == [5.0, 0.0]


# -- generalized (N-sided) squircle ------------------------------------------------

from heightmap_cad.geometry import GeneralizedSquircle  # noqa: E402


@pytest.mark.parametrize("n", [0.7, 1.0, 2.0, 3.5, 8.0, 50.0])
def test_gsquircle_four_sides_is_the_squircle(n):
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-3, 3, (2, 50000))
    kw = dict(cx=0.2, cy=-0.1, a=2.0, b=1.3, n=n, rotation=20.0)
    assert np.array_equal(GeneralizedSquircle(sides=4, **kw).contains(x, y), Squircle(**kw).contains(x, y))


@pytest.mark.parametrize("sides", [3, 5, 6, 8, 12])
def test_gsquircle_n2_is_a_circle_for_any_sides(sides):
    g = GeneralizedSquircle(sides=sides, a=10, b=10, n=2, rotation=13)
    ang = np.linspace(0, 2 * np.pi, 97)
    np.testing.assert_allclose(g.gauge(10 * np.cos(ang), 10 * np.sin(ang)), 1.0, atol=1e-12)


@pytest.mark.parametrize("sides", [3, 5, 6])
def test_gsquircle_large_n_tends_to_regular_polygon(sides):
    g = GeneralizedSquircle(sides=sides, a=1, b=1, n=200)
    alpha = math.pi / sides
    ngon = Polygon(vertices=[[math.cos(alpha * (2 * k + 1)) / math.cos(alpha),
                              math.sin(alpha * (2 * k + 1)) / math.cos(alpha)] for k in range(sides)])
    rng = np.random.default_rng(4)
    x, y = rng.uniform(-2.1, 2.1, (2, 50000))
    agree = (g.contains(x, y) == ngon.contains(x, y)).mean()
    assert agree > 0.995
    assert g.footprint().area == pytest.approx(ngon.footprint().area, rel=2e-3)


def test_gsquircle_orientation_and_vertices():
    hexa = GeneralizedSquircle(sides=6, a=1, b=1, n=200)
    # edge faces east at distance 1, vertex at 30 deg at distance 1/cos(30)
    assert hexa.contains(*pts((0.99, 0))).all() and not hexa.contains(*pts((1.01, 0))).any()
    r = 1 / math.cos(math.radians(30))
    assert hexa.contains(*pts((0.98 * r * math.cos(math.pi / 6), 0.98 * r * math.sin(math.pi / 6)))).all()


def test_gsquircle_exponent_rounds_corners_monotonically():
    areas = [GeneralizedSquircle(sides=5, a=1, b=1, n=n).footprint().area for n in (1, 2, 4, 10, 100)]
    assert areas == sorted(areas)


def test_gsquircle_b_grip_on_boundary():
    g = GeneralizedSquircle(sides=6, a=100, b=100, n=8)
    bgrip = next(p for p in g.control_points() if p.name == "b")
    assert g.gauge(bgrip.x, bgrip.y) == pytest.approx(1.0)
    g.drag_control_point("b", bgrip.x, bgrip.y * 1.5)
    assert g.b == pytest.approx(150)


def test_int_parameter_validation():
    assert GeneralizedSquircle(sides=7.0).sides == 7  # integral float from JSON is accepted
    with pytest.raises(ValueError):
        GeneralizedSquircle(sides=6.5)
    with pytest.raises(ValueError):
        GeneralizedSquircle(sides=2)


# -- rings and ring portions ------------------------------------------------------------


def test_disk_ring_width_is_an_annulus():
    c = Circle(radius=10, ring_mode="width", ring_width=4)
    x, y = pts((0, 0), (5, 0), (6.05, 0), (9.9, 0), (10.1, 0), (0, -8))
    assert c.contains(x, y).tolist() == [False, False, True, True, False, True]
    assert c.footprint().area == pytest.approx(math.pi * (100 - 36), rel=1e-3)


def test_rectangle_ring_has_constant_width():
    r = Rectangle(width=30, height=20, ring_mode="width", ring_width=3, rotation=30)
    from heightmap_cad.geometry.base import local_to_world
    u = np.array([0, 13.5, 0, 11, 13.5, 0, 11.9])
    v = np.array([0, 0, 8.5, 6, 8.5, 6.9, 0])
    x, y = local_to_world(u, v, 0, 0, 30)
    assert r.contains(x, y).tolist() == [False, True, True, False, True, False, False]
    assert r.footprint().area == pytest.approx(30 * 20 - 24 * 14, rel=1e-6)


def test_ratio_ring_is_scaled_copy():
    e = Ellipse(cx=5, cy=5, a=10, b=4, rotation=45, ring_mode="ratio", ring_ratio=0.6)
    assert e.footprint().area == pytest.approx(math.pi * 40 * (1 - 0.36), rel=1e-3)
    assert not e.contains(*pts((5, 5))).any()


def test_ring_portion_combines_ring_and_sector():
    c = Circle(radius=10, ring_mode="width", ring_width=4, sector_start=0, sector_stop=90)
    x, y = pts((5, 5), (-5, 5), (2, 2), (8, 0.1))
    assert c.contains(x, y).tolist() == [True, False, False, True]
    assert c.footprint().area == pytest.approx(math.pi * 64 / 4, rel=1e-3)


@pytest.mark.parametrize("cls", AREA_SHAPES, ids=lambda c: c.type_name)
def test_every_shape_supports_rings(cls):
    s = cls()
    solid = s.footprint().area
    s.update(ring_mode="width", ring_width=0.2 * s.size_hint() / 2)
    band = s.footprint().area
    assert 0 < band < solid
    s.update(ring_mode="ratio", ring_ratio=0.5)
    assert s.footprint().area == pytest.approx(0.75 * solid, rel=2e-2)
    cx, cy = s.center
    assert not s.contains(*pts((cx, cy))).any()
    assert SHAPES.create(s.to_dict()) == s


def test_ring_wider_than_shape_is_solid():
    c = Circle(radius=10, ring_mode="width", ring_width=50)
    assert c.contains(*pts((0, 0))).all()


def test_concave_polygon_ring():
    p = Polygon(vertices=[[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]], ring_mode="width", ring_width=1)
    assert p.contains(*pts((0.5, 5), (5, 3.5), (9.5, 2))).all()
    assert not p.contains(*pts((2, 2), (2, 8), (7, 2))).any()


def test_ring_grip():
    c = Circle(radius=10)
    assert "ring" not in {p.name for p in c.control_points()}
    c.update(ring_mode="width", ring_width=4)
    grip = next(p for p in c.control_points() if p.name == "ring")
    assert (grip.x, grip.y) == pytest.approx((6, 0))
    c.drag_control_point("ring", 3, 0)
    assert c.ring_width == pytest.approx(7)
    c.update(ring_mode="ratio")
    c.drag_control_point("ring", 2.5, 0)
    assert c.ring_ratio == pytest.approx(0.25)
