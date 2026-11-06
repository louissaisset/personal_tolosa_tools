"""Smooth atoll: levels, slopes, profiles, channels with smooth banks, ridge,
spurs and grooves, validation and the plugin types."""

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

from atoll import _Scaler
from common import sample_points
from heightmap_cad import GeneralizedSquircle, load_project, save_project
from heightmap_cad.heights import HEIGHTS, PROFILES
from smooth_atoll import RidgeParams, SmoothAtollParams, SpurParams, build_smooth_atoll

A = 1500.0


def small(**kw) -> SmoothAtollParams:
    """A 1.5 km atoll on a coarse grid: ridge and channels, no spurs unless asked."""
    base = dict(shape=GeneralizedSquircle(a=A, b=A, sides=5, n=5.0), reef_width=300, lagoon_slope_width=150,
                ridge=RidgeParams(position=0.7, sigma=25.0),   # the default ridge is sized for a 400 m reef flat
                resolution=5.0, spurs=None)
    base.update(kw)
    return SmoothAtollParams(**base)


def on_ray(p, project, angle, d):
    """Elevation at the scaled copy ``d`` m (along a) outside the reef edge, on ray ``angle`` (deg)."""
    sc = _Scaler(p.shape)
    cx, cy = p.center
    d = np.atleast_1d(np.asarray(d, dtype=float))
    r = np.array([sc.boundary_distance(angle, v) for v in d])
    return sample_points(project, cx + r * np.cos(np.radians(angle)), cy + r * np.sin(np.radians(angle)))


def outline_samples(p, d, n=40000):
    o = _Scaler(p.shape).solid(d).outline(n)
    seg = np.hypot(*(np.roll(o, -1, axis=0) - o).T)
    return o, np.concatenate([[0.0], np.cumsum(seg[:-1])]), seg


def runs(mask):
    """(start, stop) index ranges of consecutive True values, circular."""
    if mask.all() or not mask.any():
        return []
    k = int(np.argmin(mask))
    m = np.roll(mask, -k)
    e = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return [((a + k) % len(mask), (b - 1 + k) % len(mask)) for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0])]


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------
def test_levels_no_nodata_and_uniform_lagoon():
    p = small()
    project = build_smooth_atoll(p)
    z = project.compose()
    assert not np.any(z == project.nodata)
    assert z.min() == pytest.approx(-100.0)
    cx, cy = p.center
    assert float(sample_points(project, cx, cy)) == -30.0
    X, Y = project.grid.pixel_centers()
    lagoon = p.shape.gauge(X, Y) < 1 - (p.reef_width + p.lagoon_slope_width) / A
    assert lagoon.any() and np.all(z[lagoon] == -30.0)
    assert on_ray(p, project, 10, p.forereef_width + 50 + 500)[0] == -100.0


def test_outer_slope_is_45_degrees_on_edge_normals():
    p = small()
    project = build_smooth_atoll(p)
    sc = _Scaler(p.shape)
    for angle in (72, 144):                      # edge normals of the 5-sided squircle
        z = on_ray(p, project, angle, [160, 190])
        r = [sc.boundary_distance(angle, d) for d in (160, 190)]
        assert (z[1] - z[0]) / (r[1] - r[0]) == pytest.approx(-1.0, abs=1e-3)
    assert on_ray(p, project, 72, 150.0)[0] == pytest.approx(-50.0, abs=0.02)
    assert on_ray(p, project, 72, 199.99)[0] == pytest.approx(-100.0, abs=0.02)


def test_outer_slope_width_from_gradient_or_width():
    assert small(slope_gradient=0.5).outer_slope_width == pytest.approx(100.0)
    assert small(slope_gradient=None, slope_width=80.0).outer_slope_width == 80.0


def test_forereef_follows_the_power_function():
    p = small(ridge=None, n_channels=0)
    project = build_smooth_atoll(p)
    for power in (3.0, 2.0):
        project = build_smooth_atoll(replace(p, forereef_power=power))
        for t in (0.25, 0.5, 0.75):
            expected = -1.0 - 49.0 * t ** power
            assert on_ray(p, project, 36, t * p.forereef_width)[0] == pytest.approx(expected, abs=1e-6)


def test_reef_slopes_towards_the_lagoon_and_lagoon_edge_is_smoothstep():
    p = small(ridge=None, n_channels=0)
    project = build_smooth_atoll(p)
    for t in (0.0, 0.3, 0.7, 1.0):
        assert on_ray(p, project, 36, -p.reef_width + t * p.reef_width)[0] == pytest.approx(-3.0 + 2.0 * t, abs=1e-6)
    for t in (0.0, 0.25, 0.5, 1.0):
        d = -(p.reef_width + p.lagoon_slope_width) + t * p.lagoon_slope_width
        assert on_ray(p, project, 36, d)[0] == pytest.approx(-30.0 + 27.0 * t * t * (3 - 2 * t), abs=1e-6)


# ---------------------------------------------------------------------------
# Ridge
# ---------------------------------------------------------------------------
def test_ridge_rides_on_the_reef_and_flat_is_wider_than_gaussian():
    widths = {}
    for kind in ("gaussian", "flat"):
        p = small(n_channels=0, ridge=RidgeParams(kind=kind, height=1.0, position=0.7, sigma=30))
        project = build_smooth_atoll(p)
        t = np.linspace(0, 1, 201)
        z = on_ray(p, project, 36, -p.reef_width + t * p.reef_width)
        bump = z - (-3.0 + 2.0 * t)
        assert bump.max() == pytest.approx(1.0, abs=1e-3)
        assert abs(bump[0]) < 1e-9 and abs(bump[-1]) < 0.03       # no step at the reef edges
        assert z.max() < 0.0
        widths[kind] = (bump > 0.9).sum()              # width of the crest: the flat one is flatter-topped
    assert widths["flat"] > 1.4 * widths["gaussian"]
    none = build_smooth_atoll(small(n_channels=0, ridge=None))
    assert none.compose().max() == pytest.approx(-1.0, abs=0.03)


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 3, 4, 5, 7])
def test_n_equally_spaced_channels_with_smooth_banks(n):
    p = small(n_channels=n)
    project = build_smooth_atoll(p)
    o, s, seg = outline_samples(p, -p.reef_width / 2)
    total = seg.sum()
    z = sample_points(project, o[:, 0], o[:, 1])
    found = runs(z < -29.99)
    assert len(found) == n
    centers, widths = [], []
    for a_, b_ in found:
        ss = s[a_:b_ + 1] if a_ <= b_ else np.concatenate([s[a_:], s[:b_ + 1] + total])
        centers.append(((ss[0] + ss[-1]) / 2) % total)
        widths.append(ss[-1] - ss[0])
    assert np.mean(widths) == pytest.approx(p.channel_width, abs=4.0)
    centers = np.sort(centers)
    gaps = np.diff(np.concatenate([centers, [centers[0] + total]]))
    assert np.allclose(gaps, total / n, rtol=2e-3)                 # equally spaced along the reef
    wall = np.abs(np.diff(np.concatenate([z, z[:1]]))) / seg
    assert wall.max() < 0.5                                        # smooth banks, not vertical cuts


def test_channel_floor_connects_the_lagoon_to_the_slope():
    p = small()
    project = build_smooth_atoll(p)
    d = np.linspace(-(p.reef_width + p.lagoon_slope_width), p.forereef_width, 600)
    z = on_ray(p, project, p.phase, d)             # the first channel axis
    inside = d <= 0
    assert np.allclose(z[inside], -30.0, atol=1e-9)
    fore = z[~inside]
    assert np.all(np.diff(fore) <= 1e-9) and fore[-1] == pytest.approx(-50.0, abs=0.02)
    # the channel opens onto the outer slope with no step
    assert on_ray(p, project, p.phase, 150.01)[0] == pytest.approx(on_ray(p, project, p.phase, 149.99)[0], abs=0.03)


def test_channels_follow_a_given_phase():
    # equally spaced along the outline: on a 5-sided squircle with 5 channels that is every 72 deg
    p = small(channel_phase=20.0, n_channels=5)
    project = build_smooth_atoll(p)
    for angle in (20.0, 92.0, 164.0, 236.0, 308.0):
        assert on_ray(p, project, angle, -200.0)[0] == pytest.approx(-30.0, abs=1e-9)
    assert on_ray(p, project, 56.0, -200.0)[0] > -4.0              # between channels: reef flat


def test_no_vertical_edges_anywhere():
    p = small()
    project = build_smooth_atoll(p)
    z = project.compose().astype(float)
    gy, gx = np.gradient(z, p.resolution)
    grad = np.hypot(gx, gy)
    X, Y = project.grid.pixel_centers()
    g = p.shape.gauge(X, Y)
    assert grad.max() < 1.05                                       # the 45 deg outer slope is the steepest part
    reef_and_lagoon = (g >= 1 - (p.reef_width + p.lagoon_slope_width) / A) & (g < 1)
    assert grad[reef_and_lagoon].max() < 0.5


# ---------------------------------------------------------------------------
# Spurs and grooves
# ---------------------------------------------------------------------------
def test_spurs_only_raise_the_forereef_and_are_regular():
    shape = GeneralizedSquircle(a=900.0, b=900.0, sides=5, n=5.0)
    p = small(shape=shape, reef_width=250, lagoon_slope_width=100, resolution=2.0,
              spurs=SpurParams(spacing=40, height=2.0, sigma_across=6, sigma_along=22, position=0.5))
    plain = replace(p, spurs=None)
    project, base = build_smooth_atoll(p), build_smooth_atoll(plain)
    fore = next(f for f in project.features if f.name.startswith("forereef"))
    n_spurs = fore.height.first.second.n_spurs
    assert n_spurs % p.n_channels == 0                              # same pattern in every channel sector

    rng = np.random.default_rng(1)
    ang = np.radians(rng.uniform(0, 360, 4000))
    d = rng.uniform(0, p.forereef_width, ang.size)
    sc = _Scaler(p.shape)
    r = np.array([sc.boundary_distance(math.degrees(a_), d_) for a_, d_ in zip(ang, d)])
    x, y = p.center[0] + r * np.cos(ang), p.center[1] + r * np.sin(ang)
    diff = sample_points(project, x, y) - sample_points(base, x, y)
    assert diff.min() >= -1e-9 and diff.max() <= p.spurs.height + 1e-9

    o, s, seg = outline_samples(p, 0.5 * p.forereef_width, n=60000)
    total = seg.sum()
    assert total / n_spurs == pytest.approx(40.0, rel=0.05)
    rel = sample_points(project, o[:, 0], o[:, 1]) - sample_points(base, o[:, 0], o[:, 1])
    pk = np.where((rel[1:-1] > rel[:-2]) & (rel[1:-1] >= rel[2:]) & (rel[1:-1] > 1.0))[0] + 1
    assert 0.5 * n_spurs <= len(pk) <= n_spurs                      # the rest fade out inside the channels
    gap = np.diff(s[pk])
    gap = gap[gap < 1.5 * total / n_spurs]
    assert np.median(gap) == pytest.approx(total / n_spurs, rel=0.01)
    assert gap.min() > 0.85 * total / n_spurs
    assert rel[pk].max() == pytest.approx(p.spurs.height, abs=0.02)
    mid = [rel[(pk[i] + pk[i + 1]) // 2] for i in range(len(pk) - 1) if s[pk[i + 1]] - s[pk[i]] < 1.5 * total / n_spurs]
    assert max(mid) < 0.05                                          # grooves are the forereef surface


def test_coarse_grid_warns_when_spurs_are_requested():
    with pytest.warns(UserWarning, match="resolution"):
        small(spurs=SpurParams(), resolution=10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        small(spurs=SpurParams(), resolution=2.0)


# ---------------------------------------------------------------------------
# Validation, output, plugin
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [
    dict(ocean_z=-40.0),
    dict(lagoon_z=-2.0),
    dict(reef_z_inner=-0.5),
    dict(lagoon_z=-60.0),                                           # shallower than slope_top_z is required with channels
    dict(reef_width=1200, lagoon_slope_width=300),
    dict(n_channels=-1),
    dict(ridge=RidgeParams(height=2.0)),
    dict(ridge=RidgeParams(sigma=60, position=0.9)),
    dict(ridge=RidgeParams(kind="triangle")),
    dict(spurs=SpurParams(spacing=20, sigma_across=6)),
    dict(slope_gradient=0.0),
])
def test_invalid_parameters_are_rejected(kw):
    with pytest.raises(ValueError):
        small(**kw)


def test_building_shape_must_be_supported():
    from heightmap_cad import Circle
    with pytest.raises(TypeError):
        small(shape=Circle(radius=1500.0))


def test_overlapping_channels_are_rejected():
    with pytest.raises(ValueError, match="overlap"):
        build_smooth_atoll(small(n_channels=40, channel_bank_width=200))


def test_json_round_trip(tmp_path):
    project = build_smooth_atoll(small(spurs=SpurParams(), resolution=2.5))
    path = save_project(project, tmp_path / "a.json")
    assert np.array_equal(load_project(path).compose(), project.compose())
    assert len(project.features) == 6 and path.stat().st_size < 20_000


def test_plugin_types_are_registered_and_loadable_by_the_editor():
    from heightmap_cad import load_plugins
    for name in ("channel_blend", "spur_pattern", "sum"):
        assert name in HEIGHTS
    assert "supergaussian" in PROFILES
    if "reef_extras" not in load_plugins():
        pytest.skip("atoll_tool is not installed, so its plugin entry point is not registered")
