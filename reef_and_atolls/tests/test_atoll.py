"""Tests for the atoll builder.

Cross-sections are sampled at exact positions with ``sample_points`` (same
max rule as ``compose``). Every band is the building shape scaled about its
center, so along any ray whose reef edge is at distance ``r_edge`` a band
edge given at ``d`` m outside the reef edge (along the semi-axis ``a``) sits
at ``r_edge * (1 + d / a)``.
"""

import math

import numpy as np
import pytest
import rasterio

from atoll import AtollParams, build_atoll, sample_points, write_atoll
from heightmap_cad import Ellipse, GeneralizedSquircle, LinearProfile, Smoothstep, load_project

R, W_REEF, W_FORE, W_SLOPE = 2000.0, 300.0, 150.0, 500.0


def small(**kw) -> AtollParams:
    base = dict(shape=Ellipse(a=R, b=R), reef_width=W_REEF, forereef_width=W_FORE,
                slope_width=W_SLOPE, resolution=20.0, margin=300.0)
    base.update(kw)
    return AtollParams(**base)


def ray(project, cx, cy, angle, r):
    a = math.radians(angle)
    r = np.asarray(r, dtype=float)
    return sample_points(project, cx + r * math.cos(a), cy + r * math.sin(a))


def reef_edge(p, angle):
    """Distance from the center to the reef's outer edge (the building outline)."""
    cx, cy = p.center
    a = math.radians(angle)
    return 1.0 / float(p.shape.gauge(np.array(cx + math.cos(a)), np.array(cy + math.sin(a))))


def check_profile(project, p, angle, r_edge=None):
    """Elevations along the ray at ``angle``; the reef outer edge is at r_edge."""
    cx, cy = p.center
    r_edge = reef_edge(p, angle) if r_edge is None else r_edge
    f = r_edge / p.shape.a  # band widths along this ray
    W_REEF, W_FORE, W_SLOPE = p.reef_width * f, p.forereef_width * f, p.outer_slope_width * f
    eps = 1.0  # stay clear of the band edges
    # lagoon: not filled by any shallower feature
    lag = ray(project, cx, cy, angle, np.linspace(0, r_edge - W_REEF - eps, 200))
    assert np.allclose(lag, p.lagoon_z)
    # reef flat holds its depth
    reef = ray(project, cx, cy, angle, np.linspace(r_edge - W_REEF + eps, r_edge - eps, 50))
    assert np.allclose(reef, p.reef_z)
    # forereef: reef depth at the reef edge, slope top at its outer edge, monotonic
    fr = ray(project, cx, cy, angle, np.linspace(r_edge, r_edge + W_FORE, 60))
    assert fr[0] == pytest.approx(p.reef_z, abs=0.02)
    assert fr[-1] == pytest.approx(p.slope_top_z, abs=0.05)
    assert np.all(np.diff(fr) <= 1e-9)
    # outer slope: linear from the slope top to the ocean floor
    rs = np.linspace(r_edge + W_FORE + eps, r_edge + W_FORE + W_SLOPE - eps, 40)
    expected = p.slope_top_z + (p.ocean_z - p.slope_top_z) * (rs - r_edge - W_FORE) / W_SLOPE
    assert np.allclose(ray(project, cx, cy, angle, rs), expected, atol=0.1)
    # ocean floor beyond
    assert np.allclose(ray(project, cx, cy, angle, [r_edge + W_FORE + W_SLOPE + 5, r_edge + W_FORE + W_SLOPE + 150]), p.ocean_z)


# -- plain atoll ---------------------------------------------------------------
def test_plain_grid_invariants():
    p = small()
    project = build_atoll(p)
    z = project.compose()
    assert not np.any(z == project.nodata)
    assert z.min() == pytest.approx(-300.0)
    assert z.max() == pytest.approx(p.reef_z)
    assert [f.name for f in project.features] == ["ocean floor", "outer slope", "forereef", "reef flat", "lagoon"]
    # no pixel between the bands falls through to a deeper value
    X, Y = project.grid.pixel_centers()
    r = np.hypot(X, Y)
    assert np.all(z[r <= R + W_FORE] >= p.slope_top_z - 1e-4)
    assert np.all(z[r <= R] >= p.lagoon_z)


@pytest.mark.parametrize("angle", [0, 37, 90, 211, 333])
def test_plain_circle_cross_sections(angle):
    p = small()
    check_profile(build_atoll(p), p, angle, R)


@pytest.mark.parametrize("angle,r_edge", [(30, 3000.0), (120, 2000.0), (210, 3000.0), (300, 2000.0),
                                          (75, None), (163, None), (341, None)])
def test_ellipse_cross_sections(angle, r_edge):
    """Rotated, off-center ellipse; sections along its axes and oblique rays."""
    p = small(shape=Ellipse(cx=500, cy=-700, a=3000, b=2000, rotation=30))
    check_profile(build_atoll(p), p, angle, r_edge)


@pytest.mark.parametrize("k", range(6))
def test_gsquircle_edge_normal_cross_sections(k):
    p = small(shape=GeneralizedSquircle(a=R, b=R, sides=6, n=4, rotation=10))
    check_profile(build_atoll(p), p, 10 + 60 * k, R)


@pytest.mark.parametrize("angle", [0, 17, 36, 101, 250])
def test_gsquircle_any_ray(angle):
    """Elongated 5-sided squircle, rays through edges and corners."""
    p = small(shape=GeneralizedSquircle(cx=-300, cy=400, a=2600, b=1900, sides=5, n=5, rotation=12))
    check_profile(build_atoll(p), p, angle)


def test_bands_scale_with_radius_on_elongated_ellipse():
    """Bands are scaled copies: along b they are b / a times as wide as along a."""
    p = small(shape=Ellipse(a=4000, b=1500))
    project = build_atoll(p)
    mid = W_FORE + W_SLOPE / 2
    expected = (p.slope_top_z + p.ocean_z) / 2
    for angle, r_edge in [(0, 4000.0), (90, 1500.0)]:
        assert ray(project, 0, 0, angle, r_edge * (1 + mid / 4000))[()] == pytest.approx(expected, abs=1e-6)


def test_every_feature_is_a_native_shape(tmp_path):
    from atoll import Channel, Island, Motu, Ridge
    p = small(shape=GeneralizedSquircle(a=R, b=R, sides=5, n=5), channels=[Channel(angle=0), Channel(angle=150)],
              motu=[Motu(start=30, stop=90)], ridges=[Ridge(start=200, stop=260)],
              islands=[Island(shape=Ellipse(a=300, b=200))])
    project = write_atoll(p, tmp_path / "a.json")
    kinds = {f.shape.type_name for f in project.features}
    assert kinds == {"rectangle", "gsquircle", "ellipse"}
    assert (tmp_path / "a.json").stat().st_size < 60_000


def test_slope_gradient_gives_width():
    p = small(slope_gradient=0.25)
    assert p.outer_slope_width == pytest.approx(1000.0)
    project = build_atoll(p)
    # -50 at the forereef edge, -300 1000 m further out
    assert ray(project, 0, 0, 0, R + W_FORE + 1000 - 1)[()] == pytest.approx(-300 + 0.25, abs=0.05)


def test_forereef_profile_is_used():
    p = small(forereef_profile=Smoothstep())
    project = build_atoll(p)
    t = 0.25
    z = ray(project, 0, 0, 45, R + t * W_FORE)[()]
    s = t * t * (3 - 2 * t)
    assert z == pytest.approx(p.reef_z + (p.slope_top_z - p.reef_z) * s, abs=0.1)


def test_lagoon_center_profile():
    p = small(lagoon_center_z=-45.0)
    project = build_atoll(p)
    assert ray(project, 0, 0, 0, 0.0)[()] == pytest.approx(-45.0)
    edge = R - W_REEF
    assert ray(project, 0, 0, 0, edge - 1)[()] == pytest.approx(-30.0, abs=0.05)
    assert ray(project, 0, 0, 0, edge / 2)[()] == pytest.approx(-37.5, abs=0.05)


# -- validation ----------------------------------------------------------------
@pytest.mark.parametrize("angle", [0, 36, 90])
def test_concave_shape_works(angle):
    """Scaled copies fit exactly for any shape that is star-shaped about its center."""
    p = small(shape=GeneralizedSquircle(a=R, b=R, sides=5, n=1.2))
    project = build_atoll(p)
    z = project.compose()
    assert not np.any(z == project.nodata)
    check_profile(project, p, angle)


def test_no_pixel_falls_between_bands_on_full_grid():
    p = small(shape=GeneralizedSquircle(cx=100, cy=-50, a=2600, b=1900, sides=5, n=5, rotation=12),
              resolution=5.0)
    project = build_atoll(p)
    z = project.compose()
    X, Y = project.grid.pixel_centers()
    g = p.shape.gauge(X, Y)  # 1 on the reef edge
    assert np.all(z[g <= 1 + W_FORE / p.shape.a] >= p.slope_top_z - 1e-6)
    assert np.all(z[g <= 1] >= p.lagoon_z)
    assert np.all(z[(g <= 1) & (g >= 1 - W_REEF / p.shape.a)] == pytest.approx(p.reef_z))


def test_reef_wider_than_atoll_rejected():
    with pytest.raises(ValueError, match="lagoon"):
        small(shape=Ellipse(a=250, b=1000))


@pytest.mark.parametrize("kw", [dict(lagoon_z=-1.0), dict(slope_top_z=-400.0), dict(reef_z=-60.0),
                                dict(slope_gradient=0.0), dict(reef_width=0.0)])
def test_bad_parameters_rejected(kw):
    with pytest.raises(ValueError):
        small(**kw)


# -- output --------------------------------------------------------------------
def test_write_json_and_geotiff(tmp_path):
    p = small()
    project = write_atoll(p, tmp_path / "a.json", tmp_path / "a.tif")
    loaded = load_project(tmp_path / "a.json")
    z = project.compose()
    assert np.array_equal(loaded.compose(), z)
    with rasterio.open(tmp_path / "a.tif") as src:
        assert np.array_equal(src.read(1), z)
        assert src.res == (p.resolution, p.resolution)


def test_geotiff_positive_depth(tmp_path):
    p = small()
    project = write_atoll(p, tmp_path / "a.json", tmp_path / "d.tif", depth=True)
    with rasterio.open(tmp_path / "d.tif") as src:
        d = src.read(1)
        assert src.descriptions[0].startswith("depth")
    assert np.array_equal(d, -project.compose())
    assert d.max() == pytest.approx(300.0)


# -- channels ------------------------------------------------------------------
from atoll import Channel  # noqa: E402
from heightmap_cad import CosineRamp, PowerCurve  # noqa: E402

CHANNELS = [Channel(angle=30, width=150), Channel(angle=200, width=300)]


def half_angle(width, r_mid=R - W_REEF / 2):
    return math.degrees(math.atan2(width / 2, r_mid))


def check_channel(project, p, angle, r_reef_edge, r_fore_edge):
    """Along a ray inside the channel: lagoon depth at the lagoon edge, the
    slope top at the forereef edge, deeper than the reef all the way, and
    no step."""
    cx, cy = p.center
    r = np.linspace(r_reef_edge - p.reef_width - 50, r_fore_edge + 50, 1301)
    z = ray(project, cx, cy, angle, r)
    band = (r >= r_reef_edge - p.reef_width) & (r <= r_fore_edge)
    assert np.all(z[band] < p.reef_z - 10)          # no reef in the way
    assert np.all(np.diff(z) <= 1e-9)               # lagoon -30 down to slope top -50
    assert np.max(np.abs(np.diff(z))) < 1.5         # continuous (steepest part is the slope, 0.5 m/m)
    # on the lagoon edge (a polygon chord lies a hair inside the true outline)
    assert ray(project, cx, cy, angle, r_reef_edge - p.reef_width)[()] == pytest.approx(p.lagoon_z, abs=0.01)
    assert ray(project, cx, cy, angle, r_fore_edge)[()] == pytest.approx(p.slope_top_z, abs=0.02)


@pytest.mark.parametrize("profile", [CosineRamp(), PowerCurve(p=0.3), LinearProfile()])
def test_channels_continuous(profile):
    p = small(channels=CHANNELS, forereef_profile=profile)
    project = build_atoll(p)
    for ch in p.channels:
        h = half_angle(ch.width)
        for off in (0.0, -0.9 * h, 0.9 * h):
            check_channel(project, p, ch.angle + off, R, R + W_FORE)


def test_channel_width_at_reef_midline():
    p = small(channels=CHANNELS)
    project = build_atoll(p)
    r_mid = R - W_REEF / 2
    for ch in p.channels:
        a = np.radians(np.linspace(ch.angle - 10, ch.angle + 10, 20001))
        z = sample_points(project, r_mid * np.cos(a), r_mid * np.sin(a))
        open_arc = (z < p.reef_z - 1).sum() * (a[1] - a[0]) * r_mid
        # the chord is `width`; the arc is a hair longer
        assert open_arc == pytest.approx(ch.width, abs=1.0)


def test_channels_connect_lagoon_to_ocean():
    ndimage = pytest.importorskip("scipy.ndimage")
    for channels, n_deep in [([], 2), (CHANNELS, 1)]:
        p = small(channels=channels)
        z = build_atoll(p).compose()
        _, n = ndimage.label(z < p.reef_z - 1)
        assert n == n_deep


def test_hidden_slope_only_shows_in_gaps():
    p = small(channels=CHANNELS, forereef_profile=CosineRamp())
    project = build_atoll(p)
    z = project.compose()
    names = [f.name for f in project.features]
    assert names[2:4] == ["channel floor (under reef flat)", "channel floor (under forereef)"]
    for f in project.features[2:4]:
        f.visible = False
    z_without = project.compose()
    X, Y = project.grid.pixel_centers()
    theta = np.degrees(np.arctan2(Y, X)) % 360
    changed = z != z_without
    in_gap = np.zeros_like(changed)
    for ch in p.channels:
        h = half_angle(ch.width)
        in_gap |= ((theta - (ch.angle - h)) % 360) <= 2 * h + 1e-6
    assert changed.any()
    assert not np.any(changed & ~in_gap)
    assert np.array_equal(z[~in_gap], z_without[~in_gap])


@pytest.mark.parametrize("k", [0, 2])
def test_gsquircle_channel_on_edge_normal(k):
    shape = GeneralizedSquircle(a=R, b=R, sides=6, n=4, rotation=10)
    angle = 10 + 60 * k
    p = small(shape=shape, channels=[Channel(angle=angle, width=200), Channel(angle=angle + 150, width=120)])
    project = build_atoll(p)
    z = project.compose()
    assert not np.any(z == project.nodata) and z.min() == pytest.approx(-300.0)
    check_channel(project, p, angle, R, R + W_FORE)
    # the next edge normal has its full cross-section
    check_profile(project, p, angle + 60, R)


def test_single_channel_and_wraparound():
    p = small(channels=[Channel(angle=359, width=200)])
    project = build_atoll(p)
    check_channel(project, p, 359.5, R, R + W_FORE)
    check_channel(project, p, 0.5, R, R + W_FORE)
    assert [f.name for f in project.features].count("reef flat 1/1") == 1


def test_overlapping_channels_rejected():
    with pytest.raises(ValueError, match="overlap"):
        build_atoll(small(channels=[Channel(angle=10, width=300), Channel(angle=15, width=300)]))


# -- motu, islands, ridges -------------------------------------------------------
from atoll import Island, Motu, Ridge  # noqa: E402


def decorated(**kw):
    base = dict(
        channels=[Channel(angle=270, width=150)],
        motu=[Motu(start=10, stop=60, inset=50, width=150, z=3.0, shore_z=0.5),           # gaussian dome
              Motu(start=100, stop=130, inset=0, width=100, z=2.0, profile=None)],        # flat
        islands=[Island(shape=Ellipse(cx=-300, cy=200, a=400, b=250, rotation=20), peak_z=10.0)],
        ridges=[Ridge(start=150, stop=200, width=30, z=-0.5)],
    )
    base.update(kw)
    return small(**base)


def feature(project, name):
    return next(f for f in project.features if f.name == name)


def test_decorated_invariants():
    p = decorated()
    project = build_atoll(p)
    z = project.compose()
    assert not np.any(z == project.nodata)
    assert z.min() == pytest.approx(-300.0)
    X, Y = project.grid.pixel_centers()
    for name in ("motu 1", "motu 2", "island 1"):
        m = feature(project, name).shape.contains(X, Y)
        assert m.sum() > 20
        assert np.all(z[m] > 0), name
    ridge = feature(project, "ridge 1").shape.contains(X, Y)
    assert ridge.sum() > 10
    assert np.all(z[ridge] == pytest.approx(-0.5)) and np.all(z[ridge] > p.reef_z)
    # the lagoon away from the island keeps its depth
    lagoon = feature(project, "lagoon").shape.contains(X, Y)
    island_zone = np.hypot(X + 300, Y - 200) < 450
    assert np.all(z[lagoon & ~island_zone] == pytest.approx(p.lagoon_z))
    # the channel still runs from the lagoon to the slope
    check_channel(project, p, 270, R, R + W_FORE)


def test_motu_cross_section():
    p = decorated()
    project = build_atoll(p)
    m = p.motu[0]
    outer, inner = R - m.inset, R - m.inset - m.width
    edge = m.shore_z + (m.z - m.shore_z) * math.exp(-0.5 * (0.5 / 0.2) ** 2)
    assert ray(project, 0, 0, 35, (inner + outer) / 2)[()] == pytest.approx(m.z, abs=1e-3)
    assert ray(project, 0, 0, 35, inner + 0.1)[()] == pytest.approx(edge, abs=1e-2)
    assert ray(project, 0, 0, 35, outer - 0.1)[()] == pytest.approx(edge, abs=1e-2)
    # reef flat on both sides of the motu, inside the angular extent
    assert np.allclose(ray(project, 0, 0, 35, [inner - 5, outer + 5]), p.reef_z)
    # outside the angular extent: plain reef flat
    assert np.allclose(ray(project, 0, 0, 65, np.linspace(R - W_REEF + 1, R - 1, 30)), p.reef_z)
    # flat motu on the outer edge of the reef
    m2 = p.motu[1]
    assert np.allclose(ray(project, 0, 0, 115, np.linspace(R - m2.width + 0.5, R - 0.5, 30)), m2.z)


def test_ridge_cross_section():
    p = decorated()
    project = build_atoll(p)
    r = p.ridges[0]
    assert np.allclose(ray(project, 0, 0, 175, np.linspace(R - r.width + 0.1, R - 0.1, 20)), r.z)
    assert np.allclose(ray(project, 0, 0, 175, np.linspace(R - W_REEF + 1, R - r.width - 0.5, 20)), p.reef_z)
    assert np.allclose(ray(project, 0, 0, 205, np.linspace(R - W_REEF + 1, R - 1, 20)), p.reef_z)


def test_island_dome():
    p = decorated()
    project = build_atoll(p)
    isl = p.islands[0]
    assert sample_points(project, -300, 200)[()] == pytest.approx(isl.peak_z)
    a = math.radians(20)
    on_axis = sample_points(project, -300 + 399.9 * math.cos(a), 200 + 399.9 * math.sin(a))[()]
    assert isl.shore_z < on_axis < 2.0
    # spherical + reverse: half-ellipsoid, z = shore + (peak - shore) * sqrt(1 - t^2)
    t = 0.6
    z = sample_points(project, -300 + t * 400 * math.cos(a), 200 + t * 400 * math.sin(a))[()]
    assert z == pytest.approx(isl.shore_z + (isl.peak_z - isl.shore_z) * math.sqrt(1 - t * t), abs=1e-3)


@pytest.mark.parametrize("kw,match", [
    (dict(motu=[Motu(start=250, stop=290)]), "channel"),
    (dict(ridges=[Ridge(start=260, stop=280)]), "channel"),
    (dict(motu=[Motu(start=0, stop=40, inset=200, width=200)]), "inset"),
    (dict(motu=[Motu(start=0, stop=40, z=-1.0)]), "sea level"),
    (dict(ridges=[Ridge(start=0, stop=40, z=-2.0)]), "shallower"),
    (dict(islands=[Island(shape=Ellipse(cx=1600, cy=0, a=300, b=200))]), "inside the lagoon"),
    (dict(islands=[Island(shape=Ellipse(a=300, b=200), shore_z=-1.0)]), "shore_z"),
])
def test_decorations_validated(kw, match):
    with pytest.raises(ValueError, match=match):
        build_atoll(decorated(**kw))
