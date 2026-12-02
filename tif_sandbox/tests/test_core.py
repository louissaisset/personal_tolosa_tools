"""Grid, projection, composition, history, snapping and shading."""

import math

import numpy as np
import pytest

from heightmap_cad.core import (
    Feature,
    Grid,
    History,
    Project,
    Projection,
    SnapSettings,
    compose,
    hillshade,
    snap_angle,
    snap_point,
)
from heightmap_cad.geometry import Circle, Rectangle
from heightmap_cad.heights import ConstantHeight, LinearSlope, PlaneGradient

# -- grid -------------------------------------------------------------------


def test_grid_is_centered_with_pixel_center_sampling():
    g = Grid(width=100, height=60, res_x=10, res_y=20)
    assert g.shape == (3, 10)
    assert g.bounds == (-50, -30, 50, 30)
    np.testing.assert_allclose(g.x_centers(), np.arange(-45, 50, 10))
    np.testing.assert_allclose(g.y_centers(), [20, 0, -20])  # north to south
    t = g.transform
    assert (t.a, t.e, t.c, t.f) == (10, -20, -50, 30)
    # the transform maps pixel (col+0.5, row+0.5) to the pixel center
    assert t @ (0.5, 0.5) == pytest.approx((-45, 20))


def test_grid_explicit_center_and_rounding_up():
    g = Grid(width=95, height=10, res_x=10, res_y=10, center_x=1000, center_y=-500)
    assert g.ncols == 10  # 95 m -> 10 whole pixels, extent grows symmetrically
    assert g.bounds[0] == pytest.approx(950) and g.bounds[2] == pytest.approx(1050)


def test_grid_rejects_bad_values():
    with pytest.raises(ValueError):
        Grid(res_x=0)
    with pytest.raises(ValueError):
        Grid(width=-1)


def test_window_for_bounds_selects_pixel_centers():
    g = Grid(width=100, height=100, res_x=10, res_y=10)
    rows, cols = g.window_for_bounds((-12, -12, 12, 12))  # centers at -5, 5 only
    np.testing.assert_allclose(g.x_centers(cols), [-5, 5])
    np.testing.assert_allclose(g.y_centers(rows), [5, -5])
    assert g.window_for_bounds((200, 200, 300, 300)) is None
    assert g.window_for_bounds((-1, -1, 1, 1)) is None  # no center inside


def test_coarsened_keeps_extent():
    g = Grid(width=10000, height=5000, res_x=1, res_y=1)
    c = g.coarsened(500)
    assert max(c.shape) <= 500
    assert c.bounds == pytest.approx(g.bounds)


# -- projection -----------------------------------------------------------------


def test_projection_origin_is_center():
    p = Projection(lon_0=6.86, lat_0=45.83)
    x, y = p.from_lonlat(6.86, 45.83)
    assert (x, y) == pytest.approx((0, 0), abs=1e-6)
    lon, lat = p.to_lonlat(1000.0, 0.0)
    assert lat == pytest.approx(45.83, abs=1e-3) and lon > 6.86
    assert "+proj=stere" in p.proj4 and "+lat_0=45.83" in p.proj4


def test_projection_scale_near_center_is_one():
    p = Projection(lon_0=0, lat_0=60)
    _, lat = p.to_lonlat(0.0, 1000.0)
    # ~1000 m north; 1 deg of latitude at 60N is about 111.4 km
    assert (lat - 60) * 111_412 == pytest.approx(1000, rel=2e-3)


def test_projection_validates():
    with pytest.raises(ValueError):
        Projection(lat_0=91)


# -- composition --------------------------------------------------------------


def test_max_combination_and_nodata():
    g = Grid(width=100, height=100, res_x=10, res_y=10)
    low = Feature(Rectangle(cx=-10, cy=0, width=60, height=20), ConstantHeight(h=5))
    high = Feature(Rectangle(cx=10, cy=0, width=60, height=20), ConstantHeight(h=7))
    z = compose([high, low], g, nodata=-1.0)
    assert z.dtype == np.float32
    X, Y = g.pixel_centers()
    in_low = low.shape.contains(X, Y)
    in_high = high.shape.contains(X, Y)
    assert np.all(z[in_high] == 7)
    assert np.all(z[in_low & ~in_high] == 5)
    assert np.all(z[~(in_low | in_high)] == -1.0)
    # order does not matter
    np.testing.assert_array_equal(z, compose([low, high], g, nodata=-1.0))


def test_max_combination_with_slopes_is_pointwise_max():
    g = Grid(width=200, height=200, res_x=5, res_y=5)
    a = Feature(Circle(radius=90), PlaneGradient(h0=0, gradient=1, direction=0))
    b = Feature(Circle(radius=90), PlaneGradient(h0=0, gradient=1, direction=180))
    z = compose([a, b], g)
    X, Y = g.pixel_centers()
    inside = a.shape.contains(X, Y)
    np.testing.assert_allclose(z[inside], np.abs(X[inside]), atol=1e-4)


def test_background_feature_fills_and_hidden_ignored():
    g = Grid(width=50, height=50, res_x=5, res_y=5)
    bg = Feature(Rectangle(width=1000, height=1000), ConstantHeight(h=0))
    hidden = Feature(Circle(radius=10), ConstantHeight(h=100), visible=False)
    z = compose([bg, hidden], g)
    assert np.all(z == 0)


def test_no_features_gives_all_nodata():
    z = compose([], Grid(width=10, height=10, res_x=1, res_y=1), nodata=-9999)
    assert np.all(z == -9999)


def test_feature_partially_outside_grid():
    g = Grid(width=100, height=100, res_x=10, res_y=10)
    f = Feature(Circle(cx=50, cy=50, radius=30), ConstantHeight(h=1))
    z = compose([f], g)
    assert (z == 1).sum() > 0 and z[-1, 0] == -9999


def test_sharp_edges_pixel_center_rule():
    g = Grid(width=10, height=10, res_x=1, res_y=1)
    # covers x in [-2, 2]: pixel centers -1.5..1.5 -> 4 columns
    f = Feature(Rectangle(width=4, height=100), ConstantHeight(h=1))
    z = compose([f], g)
    assert ((z == 1).sum(axis=1) == 4).all()


def test_linear_slope_on_grid_spans_values():
    g = Grid(width=100, height=10, res_x=1, res_y=1)
    f = Feature(Rectangle(width=100, height=10), LinearSlope(direction=0, base=0, amplitude=100))
    z = compose([f], g)
    np.testing.assert_allclose(z[0], np.arange(0.5, 100, 1.0), atol=1e-4)


# -- history --------------------------------------------------------------------


def test_history_undo_redo():
    p = Project()
    h = History(p)
    p.add(Feature(Circle(), ConstantHeight(h=1)))
    assert h.commit(p, "add")
    p.features[0].shape.update(radius=50)
    h.commit(p, "resize")
    assert not h.commit(p, "noop")  # unchanged state ignored
    assert h.undo_label == "resize"
    back = h.undo()
    assert back.features[0].shape.radius == 100
    back = h.undo()
    assert back.features == []
    assert not h.can_undo
    assert h.redo().features[0].shape.radius == 100
    assert h.redo().features[0].shape.radius == 50
    assert not h.can_redo


def test_history_commit_truncates_redo():
    p = Project()
    h = History(p)
    p.nodata = -1
    h.commit(p)
    h.undo()
    p2 = Project(nodata=-2)
    h.commit(p2)
    assert not h.can_redo and h.current().nodata == -2


# -- snapping ---------------------------------------------------------------------


def test_snap_to_grid():
    s = SnapSettings(grid_step=10, to_centers=False)
    assert snap_point(14, -26, s) == (10, -30, "grid")
    assert snap_point(14, -26, SnapSettings(to_grid=False, to_centers=False)) == (14, -26, "")


def test_snap_to_center_and_edge_beats_grid():
    other = Circle(cx=103, cy=7, radius=50)
    s = SnapSettings(grid_step=10, tolerance=5, to_edges=True)
    assert snap_point(101, 8, s, [other]) == (103, 7, "center")
    x, y, how = snap_point(155, 5, s, [other])
    assert how == "edge" and math.hypot(x - 103, y - 7) == pytest.approx(50, rel=1e-3)
    assert snap_point(80, 80, s, [other])[2] == "grid"


def test_snap_angle():
    s = SnapSettings(angle_step=15)
    assert snap_angle(37, s) == 30
    assert snap_angle(37, SnapSettings(angle_step=0)) == 37


# -- shading ------------------------------------------------------------------------


def test_hillshade_flat_and_facing_light():
    flat = hillshade(np.zeros((5, 5)), 1, 1, altitude=45)
    np.testing.assert_allclose(flat, math.sin(math.radians(45)))
    # a surface rising to the east faces west: lit from the west, dark from the east
    east_up = np.tile(np.arange(5.0), (5, 1))
    lit_w = hillshade(east_up, 1, 1, azimuth=270)
    lit_e = hillshade(east_up, 1, 1, azimuth=90)
    assert lit_w.mean() > lit_e.mean()
    assert np.isnan(hillshade(np.full((3, 3), -9999.0), 1, 1, nodata=-9999)).all()


# -- raster window of sector shapes ---------------------------------------------

from heightmap_cad import Ellipse, GeneralizedSquircle  # noqa: E402


@pytest.mark.parametrize("shape", [
    Ellipse(cx=300, cy=-200, a=4000, b=2500, rotation=20, ring_mode="ratio", ring_ratio=0.95,
            sector_start=170, sector_stop=171.5),
    Ellipse(a=3000, b=3000, sector_start=-10, sector_stop=10, sector_dx=500),
    GeneralizedSquircle(a=2000, b=1500, sides=5, n=4, ring_mode="width", ring_width=200,
                        sector_start=300, sector_stop=420),
    Ellipse(a=3000, b=2000, sector_start=0, sector_stop=180),
])
def test_sector_raster_window_is_smaller_and_loses_nothing(shape):
    from heightmap_cad import Feature
    grid = Grid(width=10000, height=8000, res_x=20, res_y=20)
    X, Y = grid.pixel_centers()
    full = shape.contains(X, Y)
    r = Feature(shape, ConstantHeight(h=1.0)).rasterize(grid)
    rows, cols = r.window
    assert r.mask.sum() == full.sum() > 0           # every covered pixel is in the window
    assert np.array_equal(full[rows, cols], r.mask)
    xmin, ymin, xmax, ymax = shape.raster_bounds()
    bx0, by0, bx1, by1 = shape.bounds()
    assert bx0 <= xmin and by0 <= ymin and xmax <= bx1 and ymax <= by1
    if shape.sector_span < 90:
        assert (xmax - xmin) * (ymax - ymin) < 0.5 * (bx1 - bx0) * (by1 - by0)


def test_full_shape_raster_bounds_are_its_bounds():
    e = Ellipse(a=300, b=200, rotation=10)
    assert e.raster_bounds() == e.bounds()
