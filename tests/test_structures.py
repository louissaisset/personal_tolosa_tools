"""Coastal structures: sections, swept geometry, ends, corners, validation,
serialization and the maximum rule with a bed."""

import json

import numpy as np
import pytest

from heightmap_cad import (SHAPES, Circle, ConstantHeight, Feature, Grid, LinearSlope, Project, Rectangle,
                           RubbleMound, SeaDike, StructureHeight, VerticalWall, compose, compose_points,
                           load_project, save_project)
from heightmap_cad.geometry import CrossSectionStructure

FAMILIES = [SeaDike, RubbleMound, VerticalWall]

VARIANTS = [
    SeaDike(),
    SeaDike(berm_width=8, berm_z=3, berm_slope=0.05, toe_width=5, toe_z=-1, wall_height=1.2, wall_setback=1),
    SeaDike(crest_width=0.5, wall_height=1, wall_width=0.5, wall_setback=0),  # wall on the whole crest
    RubbleMound(),
    RubbleMound(wall_width=4, wall_z=6.5, berm_width=10, berm_z=-1, toe_width=6, toe_z=-5, lower_cot=2),
    RubbleMound(wall_width=3, wall_z=3.0),  # crown wall lower than the armour crest
    VerticalWall(),
    VerticalWall(face_cot=0.2, mound_width=8, back_width=20, back_z=3, back_cot=2),
    VerticalWall(crest_width=0.0, face_cot=1.0),
]


def dense(xmin, xmax, ymin, ymax, step=0.5):
    x, y = np.meshgrid(np.arange(xmin, xmax, step) + step / 2, np.arange(ymin, ymax, step) + step / 2)
    return x, y


# -- sections ----------------------------------------------------------------
@pytest.mark.parametrize("shape", VARIANTS, ids=lambda s: f"{s.type_name}")
def test_section_is_well_formed(shape):
    s, z = shape.section_arrays()
    assert np.all(np.diff(s) > 0)
    assert z[0] == pytest.approx(shape.base_z) and z[-1] == pytest.approx(shape.base_z)
    assert z.max() == pytest.approx(max(z[1:-1]))
    assert s[0] <= 0 <= s[-1]


def test_sea_dike_breakpoints_follow_the_slopes():
    d = SeaDike(crest_z=6, crest_width=4, upper_cot=4, berm_width=8, berm_z=3, lower_cot=3,
                toe_width=5, toe_z=-1, toe_cot=2, land_cot=2.5, base_z=-6)
    pts = {label: (s, z) for s, z, label in d.section() if label}
    assert pts["crest Ac"] == pytest.approx((0, 6))
    assert pts["crest rear"] == pytest.approx((-4, 6))
    assert pts["berm"] == pytest.approx((4 * 3, 3))                 # (6 - 3) * 4
    assert pts["berm end"] == pytest.approx((12 + 8, 3))
    assert pts["toe"] == pytest.approx((20 + 3 * 4, -1))            # (3 - -1) * 3
    assert pts["toe end"] == pytest.approx((32 + 5, -1))
    s, z = d.section_arrays()
    assert (s[-1], z[-1]) == pytest.approx((37 + 2 * 5, -6))         # (-1 - -6) * 2
    assert (s[0], z[0]) == pytest.approx((-4 - 2.5 * 12, -6))        # landward slope


def test_crest_wall_sets_rc():
    d = SeaDike(crest_z=5, wall_height=1.5, wall_width=0.6, wall_setback=1.0)
    s = np.array([-0.5, -1.3, -1.7, -2.5, 0.6])  # crest, wall, crest behind it, crest, upper slope
    np.testing.assert_allclose(d.section_at(s), [5, 6.5, 5, 5, 5 - 0.6 / 3], atol=1e-4)


def test_berm_slope_is_centred_on_berm_level():
    d = SeaDike(berm_width=10, berm_z=2, berm_slope=1 / 20)
    pts = {label: (s, z) for s, z, label in d.section() if label}
    assert pts["berm"][1] == pytest.approx(2.25) and pts["berm end"][1] == pytest.approx(1.75)


def test_rubble_mound_crown_wall_behind_armour_crest():
    m = RubbleMound(crest_z=4, crest_width=5, wall_width=4, wall_z=5.5, lee_cot=1.5, base_z=-12)
    np.testing.assert_allclose(m.section_at([-2.5, -7, -9.5]), [4, 5.5, 4 - 0.5 / 1.5], atol=1e-4)
    assert m.section_extent()[0] == pytest.approx(-9 - 16 * 1.5)


def test_vertical_wall_batter_and_mound():
    w = VerticalWall(crest_z=5, crest_width=10, face_cot=0.1, foot_z=-4, mound_width=8, mound_cot=2, base_z=-15)
    pts = {label: (s, z) for s, z, label in w.section() if label}
    assert pts["wall foot"] == pytest.approx((0.9, -4))              # 0.1 * 9 m
    assert pts["berm end"] == pytest.approx((8.9, -4))
    assert w.section_extent()[1] == pytest.approx(8.9 + 2 * 11)
    # a vertical rear face down to the base
    assert w.section_at([-9.999])[0] == pytest.approx(5)


@pytest.mark.parametrize("kwargs, message", [
    (dict(berm_z=7), "below the crest"),
    (dict(toe_width=3, toe_z=2.5), "above the toe"),
    (dict(toe_width=3, toe_z=-9, base_z=-8), "toe level"),
    (dict(wall_height=1, wall_width=3, wall_setback=2), "fit on the crest"),
    (dict(crest_z=-6, berm_z=-7), "above the base"),
])
def test_sea_dike_rejects_inconsistent_sections(kwargs, message):
    with pytest.raises(ValueError, match=message):
        SeaDike(**kwargs)


def test_vertical_wall_rejects_foot_above_crest():
    with pytest.raises(ValueError, match="foot"):
        VerticalWall(foot_z=7)


def test_crest_line_needs_two_distinct_vertices():
    with pytest.raises(ValueError):
        SeaDike(vertices=[[0, 0]])
    with pytest.raises(ValueError):
        SeaDike(vertices=[[0, 0], [0, 0], [10, 0]])


def test_update_rolls_back_on_bad_section():
    d = SeaDike()
    with pytest.raises(ValueError):
        d.update(berm_z=100)
    assert d.berm_z == 2.0


def test_rings_and_sectors_do_not_apply():
    names = {s.name for s in SeaDike.param_specs()}
    assert not names & {"ring_mode", "ring_width", "ring_ratio", "sector_start", "sector_stop"}
    with pytest.raises(KeyError):
        SeaDike().update(ring_mode="width")


# -- swept geometry ------------------------------------------------------------
@pytest.mark.parametrize("shape", VARIANTS, ids=lambda s: f"{s.type_name}")
def test_straight_line_reproduces_section_on_both_sides(shape):
    s = np.linspace(-120, 120, 2401)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        sh = shape.copy()
        sh.update(vertices=[[-200, 0], [200, 0]], seaward=side)
        z = sh.section_height(np.full_like(s, 37.0), sign * s)  # sea to +y for "left"
        np.testing.assert_allclose(z, sh.section_at(s), atol=1e-9, equal_nan=True)


def test_polyline_corner_is_continuous_and_matches_footprint():
    d = SeaDike(vertices=[[0, 0], [200, 0], [200, 200], [80, 260]], upper_cot=3, lower_cot=3, land_cot=2.5)
    x, y = dense(-80, 320, -80, 340, step=1.0)
    z = d.section_height(x, y)
    inside = np.isfinite(z)
    assert inside.sum() == pytest.approx(d.footprint().area, rel=0.02)
    gy, gx = np.gradient(np.where(inside, z, np.nan), 1.0)
    # no step anywhere, convex corners included (2 %: central differences across slope breaks)
    assert np.nanmax(np.hypot(gx, gy)) <= 1.02 / 2.5
    assert np.nanmax(z) == pytest.approx(d.crest_z)


def test_flat_ends_cut_square_round_ends_add_heads():
    flat = RubbleMound(vertices=[[0, 0], [300, 0]], ends="flat")
    s_min, s_max = flat.section_extent()
    assert np.isnan(flat.section_height(np.array([-0.5, 300.5]), np.array([5.0, 5.0]))).all()
    round_ = flat.copy()
    round_.update(ends="round")
    x, y = dense(-80, 380, -60, 60, step=0.5)
    z = round_.section_height(x, y)
    inside = np.isfinite(z)
    assert inside.sum() * 0.25 == pytest.approx(round_.footprint().area, rel=0.01)
    # the head is the seaward half-section revolved about the crest middle
    sc = round_.crest_center
    r = 10.0
    np.testing.assert_allclose(round_.section_height(np.array([-r]), np.array([sc])),
                               round_.section_at([sc + r]), atol=1e-9)
    gy, gx = np.gradient(np.where(inside, z, np.nan), 0.5)
    assert np.nanmax(np.hypot(gx, gy)) <= 1.02 / round_.upper_cot


def test_frame_and_length():
    d = SeaDike(vertices=[[0, 0], [100, 0], [100, 50]], seaward="right")
    assert d.length == pytest.approx(150)
    x, y, nx, ny = d.frame_at(125)
    assert (x, y) == pytest.approx((100, 25)) and (nx, ny) == pytest.approx((1, 0))  # right of north = east
    assert d.center == pytest.approx((75, 0))


def test_translate_drag_and_from_bbox():
    d = SeaDike.from_bbox(0, 0, 400, 50)
    assert d.vertices == [[0, 25], [400, 25]]
    d.translate(10, -5)
    assert d.vertices[0] == [10, 20]
    d.drag_control_point("v1", 500, 100)
    assert d.vertices[1] == [500, 100]
    assert {cp.name for cp in d.control_points()} == {"center", "v0", "v1"}


# -- heights, composition, serialization -----------------------------------------
def test_maximum_rule_with_bed():
    project = Project(grid=Grid(width=400, height=200, res_x=1, res_y=1))
    project.add(Feature(Rectangle(width=400, height=200), LinearSlope(direction=90, base=-8, amplitude=12),
                        name="beach"))
    dike = SeaDike(vertices=[[-150, 10], [150, 10]], seaward="right", base_z=-10)  # sea to the south
    project.add(Feature(dike, StructureHeight()))
    y = np.linspace(-90, 90, 361)
    x = np.zeros_like(y)
    bed = compose_points(project.features[:1], x, y)
    both = compose_points(project.features, x, y)
    expected = np.fmax(bed, dike.section_at(10 - y))
    np.testing.assert_allclose(both, expected, atol=1e-9)
    # the raster composition agrees with the point composition at pixel centres
    z = project.compose().astype(float)
    g = project.grid
    col = int((0.5 - g.west) // g.res_x)
    yc = g.y_centers()
    np.testing.assert_allclose(z[:, col], compose_points(project.features, np.full_like(yc, 0.5), yc), atol=1e-4)


def test_structure_height_on_other_shapes_gives_no_value():
    f = Feature(Circle(radius=10), StructureHeight())
    assert np.isnan(f.height.evaluate(np.zeros(3), np.zeros(3), f.shape)).all()


@pytest.mark.parametrize("shape", VARIANTS, ids=lambda s: f"{s.type_name}")
def test_json_round_trip(shape, tmp_path):
    sh = shape.copy()
    sh.update(vertices=[[-100, 0], [0, 40], [120, 30]], seaward="right", ends="round")
    project = Project(grid=Grid(width=400, height=300, res_x=2, res_y=2))
    project.add(Feature(Rectangle(width=400, height=300), ConstantHeight(h=-4)))
    project.add(Feature(sh, StructureHeight()))
    path = save_project(project, tmp_path / "s.json")
    data = json.loads(path.read_text())
    assert data["features"][1]["height"]["type"] == "structure"
    loaded = load_project(path)
    assert loaded.features[1].shape == sh
    assert np.array_equal(loaded.compose(), project.compose())


def test_families_are_registered_for_polyline_drawing():
    for cls in FAMILIES:
        assert SHAPES.get(cls.type_name) is cls
        assert issubclass(cls, CrossSectionStructure) and cls.draw_mode == "polyline"


def test_compose_points_matches_compose():
    project = Project(grid=Grid(width=100, height=80, res_x=5, res_y=5))
    project.add(Feature(Circle(radius=30), ConstantHeight(h=3)))
    project.add(Feature(Rectangle(cx=20, width=40, height=20), ConstantHeight(h=7)))
    X, Y = project.grid.pixel_centers()
    np.testing.assert_allclose(compose_points(project.features, X, Y), compose(project.features, project.grid))
