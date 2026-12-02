"""Tests for the linear-reef builder (straight coast, rectangles).

Every band edge sits at a known easting, so cross-shore sections at a fixed
northing are checked against exact values.
"""

import numpy as np
import pytest

from heightmap_cad import CosineRamp, LinearProfile, PowerCurve, Smoothstep
from linear_reef import (Channel, LinearReefParams, Motu, Ridge, build_linear_reef, sample_points,
                         write_linear_reef)

W_SLOPE, W_FORE, W_REEF, W_LAG = 500.0, 150.0, 300.0, 1000.0
CHANNELS = [Channel(y=-900, width=150), Channel(y=100, width=100), Channel(y=1000, width=200)]


def small(**kw) -> LinearReefParams:
    base = dict(length=3000, slope_width=W_SLOPE, forereef_width=W_FORE, reef_width=W_REEF,
                lagoon_width=W_LAG, land_width=500, ocean_margin=300, resolution=10.0)
    base.update(kw)
    return LinearReefParams(**base)


def section(project, y, x):
    x = np.asarray(x, dtype=float)
    return sample_points(project, x, np.full_like(x, y))


def check_section(project, p, y):
    eps = 0.5
    foot, top = -(W_FORE + W_SLOPE), -W_FORE
    # ocean floor west of the slope foot
    assert np.allclose(section(project, y, [foot - 200, foot - eps]), p.ocean_z)
    # outer slope: linear from the ocean floor to the slope top
    x = np.linspace(foot, top, 101)
    assert np.allclose(section(project, y, x), p.ocean_z + (p.slope_top_z - p.ocean_z) * (x - foot) / W_SLOPE,
                       atol=1e-6)
    # forereef: profile from the reef flat (t = 0) to the slope top (t = 1)
    x = np.linspace(top, 0.0, 61)
    t = -x / W_FORE
    expected = p.reef_z + (p.slope_top_z - p.reef_z) * p.forereef_profile(t)
    assert np.allclose(section(project, y, x), expected, atol=1e-6)
    # reef flat holds its depth
    assert np.allclose(section(project, y, np.linspace(eps, W_REEF - eps, 50)), p.reef_z)
    # lagoon: from lagoon_z on the reef side to lagoon_shore_z at the shore, not filled
    x = np.linspace(W_REEF + eps, W_REEF + W_LAG - eps, 80)
    expected = p.lagoon_z + (p.lagoon_shore_z - p.lagoon_z) * (x - W_REEF) / W_LAG
    assert np.allclose(section(project, y, x), expected, atol=1e-3)
    # land above sea level
    assert np.all(section(project, y, np.linspace(W_REEF + W_LAG + 1e-6, W_REEF + W_LAG + 400, 40)) >= p.beach_z - 1e-9)


def check_channel(project, p, y):
    x = np.linspace(-W_FORE - 30, W_REEF + 30, 1001)
    z = section(project, y, x)
    band = (x >= -W_FORE) & (x <= W_REEF)
    assert np.all(z[band] < p.reef_z - 10)            # no reef in the way
    assert np.all(np.diff(z) >= -1e-9)               # from the slope top up to the lagoon floor
    # no step at the band edges: lagoon / reef band / forereef band / slope
    for x_edge, z_edge in [(W_REEF, p.lagoon_z), (0.0, None), (-W_FORE, p.slope_top_z)]:
        left, right = section(project, y, [x_edge - 1e-6, x_edge + 1e-6])
        assert left == pytest.approx(right, abs=1e-3)
        if z_edge is not None:
            assert left == pytest.approx(z_edge, abs=1e-3)


# -- plain reef ----------------------------------------------------------------
def test_grid_invariants():
    p = small()
    project = build_linear_reef(p)
    z = project.compose()
    assert not np.any(z == project.nodata)
    assert z.min() == pytest.approx(p.ocean_z)
    assert z.max() == pytest.approx(p.land_z, abs=0.2)
    assert [f.name for f in project.features] == ["ocean floor", "outer slope", "forereef", "reef flat",
                                                  "lagoon", "land"]
    assert {f.shape.type_name for f in project.features} == {"rectangle"}
    # whole columns: no pixel falls between the bands
    X, _ = project.grid.pixel_centers()
    assert np.all(z[X >= -W_FORE] >= p.slope_top_z)
    assert np.all(z[(X >= 0) & (X <= W_REEF)] == pytest.approx(p.reef_z))
    assert np.all(z[(X > W_REEF) & (X < W_REEF + W_LAG)] <= p.lagoon_shore_z + 1e-6)


@pytest.mark.parametrize("y", [-1400.0, -333.0, 0.0, 1234.0])
@pytest.mark.parametrize("profile", [CosineRamp(), Smoothstep(), PowerCurve(p=0.4), LinearProfile()])
def test_cross_sections(y, profile):
    p = small(forereef_profile=profile)
    check_section(build_linear_reef(p), p, y)


def test_reef_position_and_gradient():
    p = small(reef_x=2500.0, slope_gradient=0.25)
    project = build_linear_reef(p)
    assert section(project, 0, [2500 - W_FORE - 500])[0] == pytest.approx(-50 - 0.25 * 500)
    assert section(project, 0, [2500 + 1])[0] == pytest.approx(p.reef_z)


# -- channels ------------------------------------------------------------------
@pytest.mark.parametrize("profile", [CosineRamp(), PowerCurve(p=0.3)])
def test_channels_continuous(profile):
    p = small(channels=CHANNELS, forereef_profile=profile)
    project = build_linear_reef(p)
    for c in CHANNELS:
        for dy in (0.0, -0.45 * c.width, 0.45 * c.width):
            check_channel(project, p, c.y + dy)
    # between the channels the reef is intact
    check_section(project, p, -400.0)


def test_channel_widths():
    p = small(channels=CHANNELS)
    project = build_linear_reef(p)
    y = np.linspace(-1500, 1500, 300001)
    for x in (-W_FORE / 2, W_REEF / 2):          # across the forereef and the reef flat
        z = sample_points(project, np.full_like(y, x), y)
        reef_level = p.reef_z if x > 0 else p.reef_z + (p.slope_top_z - p.reef_z) * p.forereef_profile(0.5)
        open_ = z < reef_level - 1
        for c in CHANNELS:
            inside = np.abs(y - c.y) <= c.width / 2 + 1
            assert (open_ & inside).sum() * (y[1] - y[0]) == pytest.approx(c.width, abs=0.05)
        assert open_.sum() * (y[1] - y[0]) == pytest.approx(sum(c.width for c in CHANNELS), abs=0.2)


def test_channels_connect_lagoon_to_ocean():
    ndimage = pytest.importorskip("scipy.ndimage")
    for channels, n_deep in [([], 2), (CHANNELS, 1)]:
        p = small(channels=channels, lagoon_shore_z=None)
        z = build_linear_reef(p).compose()
        _, n = ndimage.label(z < p.reef_z - 1)
        assert n == n_deep


def test_hidden_slope_only_shows_in_gaps():
    p = small(channels=CHANNELS)
    project = build_linear_reef(p)
    z = project.compose()
    hidden = [f for f in project.features if f.name.startswith("channel floor")]
    assert len(hidden) == 2
    for f in hidden:
        f.visible = False
    changed = z != project.compose()
    _, Y = project.grid.pixel_centers()
    in_gap = np.zeros_like(changed)
    for c in CHANNELS:
        in_gap |= np.abs(Y - c.y) <= c.width / 2
    assert changed.any() and not np.any(changed & ~in_gap)


@pytest.mark.parametrize("channels", [[Channel(y=0, width=200), Channel(y=150, width=200)],
                                      [Channel(y=1490, width=100)], [Channel(y=0, width=0)]])
def test_bad_channels_rejected(channels):
    with pytest.raises(ValueError):
        build_linear_reef(small(channels=channels))


# -- motu and ridges -------------------------------------------------------------
def decorated(**kw):
    base = dict(channels=CHANNELS,
                motu=[Motu(y0=-700, y1=-100, inset=40, width=150, z=3.0, shore_z=0.5),
                      Motu(y0=300, y1=700, inset=0, width=100, z=2.0, profile=None)],
                ridges=[Ridge(y0=-1400, y1=-1000, width=25, z=-0.5), Ridge(y0=1200, y1=1450)])
    base.update(kw)
    return small(**base)


def test_motu_and_ridges():
    p = decorated()
    project = build_linear_reef(p)
    z = project.compose()
    assert not np.any(z == project.nodata)
    X, Y = project.grid.pixel_centers()
    for f in project.features:
        m = f.shape.contains(X, Y)
        if f.name.startswith("motu"):
            assert m.sum() > 20 and np.all(z[m] > 0)
        if f.name.startswith("ridge"):
            assert m.sum() > 10 and np.all(z[m] == pytest.approx(-0.5)) and np.all(z[m] > p.reef_z)
    # domed motu: crest mid-band, Gaussian edges, reef flat around it
    m = p.motu[0]
    edge = m.shore_z + (m.z - m.shore_z) * np.exp(-0.5 * (0.5 / 0.2) ** 2)
    assert section(project, -400, [m.inset + m.width / 2])[0] == pytest.approx(m.z)
    assert section(project, -400, [m.inset + 1e-6, m.inset + m.width - 1e-6]) == pytest.approx([edge, edge], abs=1e-3)
    assert np.allclose(section(project, -400, [m.inset - 1, m.inset + m.width + 1]), p.reef_z)
    # flat motu on the outer edge; ridge along the outer edge
    assert np.allclose(section(project, 500, np.linspace(0, 100, 11)), 2.0)
    assert np.allclose(section(project, -1200, np.linspace(0, 25, 6)), -0.5)
    assert np.allclose(section(project, -1200, [26, 200]), p.reef_z)
    # the channels still work
    for c in CHANNELS:
        check_channel(project, p, c.y)


@pytest.mark.parametrize("kw", [dict(motu=[Motu(y0=0, y1=300)]), dict(ridges=[Ridge(y0=-1000, y1=-800)]),
                                dict(motu=[Motu(y0=-600, y1=-200, inset=200, width=150)]),
                                dict(motu=[Motu(y0=-600, y1=-200, z=-1)]),
                                dict(ridges=[Ridge(y0=-600, y1=-200, z=-3)])])
def test_bad_decorations_rejected(kw):
    with pytest.raises(ValueError):
        build_linear_reef(decorated(**kw))


@pytest.mark.parametrize("kw", [dict(lagoon_z=0.0), dict(beach_z=-1.0), dict(lagoon_shore_z=1.0),
                                dict(reef_width=0.0), dict(slope_gradient=-1.0)])
def test_bad_parameters_rejected(kw):
    with pytest.raises(ValueError):
        small(**kw)


def test_write(tmp_path):
    project = write_linear_reef(small(channels=CHANNELS), tmp_path / "r.json", tmp_path / "r.tif", depth=True)
    import rasterio
    with rasterio.open(tmp_path / "r.tif") as src:
        assert np.array_equal(src.read(1), -project.compose())


# -- spurs and grooves ---------------------------------------------------------
from linear_reef import Spurs  # noqa: E402


def forereef_surface(p, x):
    t = -np.asarray(x) / W_FORE
    return p.reef_z + (p.slope_top_z - p.reef_z) * p.forereef_profile(t)


def spur_axes(project):
    return [(f.shape.center[0] + f.height.second.center_dx, f.shape.center[1] + f.height.second.center_dy,
             f.height.second) for f in project.features if f.name.startswith("spur")]


def test_spurs_ride_on_the_forereef():
    sp = Spurs(spacing=40, seed=3)
    p = small(channels=CHANNELS, spurs=sp)
    project = build_linear_reef(p)
    axes = spur_axes(project)
    # about one spur per spacing, minus those near channels and the grid ends
    assert 0.8 * 3000 / 40 - 3 * 4 < len(axes) <= 3000 / 40
    for x, y, g in axes:
        assert x == pytest.approx(-W_FORE * sp.position)
        assert g.amplitude == pytest.approx(sp.height, rel=sp.height_jitter + 1e-9)
        # at the spur top: forereef surface + its amplitude (neighbours may only add)
        assert section(project, y, [x])[0] >= forereef_surface(p, x) + g.amplitude - 1e-6
    # everywhere on the forereef: never below the forereef, at most the highest spur above it
    xs = np.linspace(-W_FORE, 0, 61)
    for y in np.linspace(-1490, 1490, 997):
        if any(abs(y - c.y) <= c.width / 2 for c in CHANNELS):
            continue
        dz = section(project, y, xs) - forereef_surface(p, xs)
        assert np.all(dz >= -1e-9) and np.all(dz <= sp.height * (1 + sp.height_jitter) + 1e-9)


def test_spurs_change_only_the_forereef_and_keep_channels_open():
    p0 = small(channels=CHANNELS)
    p1 = small(channels=CHANNELS, spurs=Spurs())
    z0, pr1 = build_linear_reef(p0).compose(), build_linear_reef(p1)
    z1 = pr1.compose()
    X, Y = pr1.grid.pixel_centers()
    changed = z1 != z0
    assert changed.any()
    assert np.all((X[changed] >= -W_FORE) & (X[changed] <= 0))
    for c in CHANNELS:
        assert not np.any(changed & (np.abs(Y - c.y) <= c.width / 2))
        check_channel(pr1, p1, c.y)


def test_spurs_are_reproducible_and_limited():
    a = spur_axes(build_linear_reef(small(spurs=Spurs(seed=1))))
    b = spur_axes(build_linear_reef(small(spurs=Spurs(seed=1))))
    c = spur_axes(build_linear_reef(small(spurs=Spurs(seed=2))))
    assert [(x, y) for x, y, _ in a] == [(x, y) for x, y, _ in b] != [(x, y) for x, y, _ in c]
    d = spur_axes(build_linear_reef(small(spurs=Spurs(y0=-500, y1=500, spacing=50, jitter=0))))
    assert [y for _, y, _ in d] == pytest.approx(np.arange(-475, 500, 50))


def test_spurs_open_in_editor_and_round_trip(tmp_path):
    from heightmap_cad import load_project
    p = small(spurs=Spurs(spacing=100))
    project = write_linear_reef(p, tmp_path / "s.json")
    assert np.array_equal(load_project(tmp_path / "s.json").compose(), project.compose())


@pytest.mark.parametrize("kw", [dict(spacing=0), dict(position=1.5), dict(jitter=1.0), dict(sigma_across=0)])
def test_bad_spurs_rejected(kw):
    with pytest.raises(ValueError):
        build_linear_reef(small(spurs=Spurs(**kw)))
