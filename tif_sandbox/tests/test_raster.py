"""Background rasters: CRS gate, projected copy, RasterHeight and maximum rule."""

import json
import warnings

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from heightmap_cad import (ConstantHeight, Feature, Polygon, RasterCRSWarning, RasterHeight,
                           Rectangle, background_project, compose, load_project, make_projected_copy,
                           save_project, stereo_projection_for)
from heightmap_cad.heights import HEIGHTS


@pytest.fixture
def stereo_tif(geo_tif):
    """The projected copy of ``geo_tif`` (the usual input after the warning)."""
    return make_projected_copy(geo_tif)


@pytest.fixture
def geo_tif(tmp_path):
    """A geographic (WGS84) 60 x 40 pixel raster near Brest, with nodata and a ramp."""
    path = tmp_path / "geo.tif"
    data = np.tile(np.linspace(-20, 40, 60, dtype=np.float32), (40, 1))
    data[:5, :5] = 1e6  # nodata corner
    transform = from_origin(-4.50, 48.00, 0.001, 0.001)
    with rasterio.open(path, "w", driver="GTiff", width=60, height=40, count=1, dtype="float32",
                       crs="EPSG:4326", transform=transform, nodata=1e6) as dst:
        dst.write(data, 1)
    return path


def test_geographic_raster_warns_and_refuses_without_reproject(geo_tif):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="reproject=True"):
            background_project(geo_tif)
    assert any(issubclass(w.category, RasterCRSWarning) for w in caught)
    assert any("geo.tif" in str(w.message) and "geo_stereo.tif" in str(w.message) for w in caught)


def test_projected_copy_is_accepted_without_warning(geo_tif):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        project = background_project(geo_tif, reproject=True)
    assert [w for w in caught if issubclass(w.category, RasterCRSWarning)]  # first pass warns
    copy = geo_tif.with_name("geo_stereo.tif")
    assert copy.exists()
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        again = background_project(copy)
    assert not [w for w in caught2 if issubclass(w.category, RasterCRSWarning)]
    # the copy is centred on the original's centre
    orig = stereo_projection_for(rasterio.open(geo_tif))
    assert project.projection.lon_0 == pytest.approx(orig.lon_0)
    assert again.projection.lat_0 == pytest.approx(orig.lat_0, abs=1e-9)


def test_projected_copy_keeps_nodata_and_range(geo_tif, tmp_path):
    out = make_projected_copy(geo_tif, out=tmp_path / "copy.tif")
    with rasterio.open(geo_tif) as src, rasterio.open(out) as dst:
        assert dst.nodata == 1e6
        d = dst.read(1)
        valid = d != dst.nodata
        assert valid.any() and not valid.all()  # nodata kept, data kept
        assert d[valid].min() >= -20.5 and d[valid].max() <= 40.5  # bilinear stays in range
        assert src.crs != dst.crs


def test_background_matches_raster_pixels(stereo_tif):
    project = background_project(stereo_tif)
    z = project.compose()
    with rasterio.open(stereo_tif) as dst:
        d = dst.read(1)
    assert z.shape == d.shape
    valid = d != dst.nodata
    # nearest sampling on the raster's own grid returns the raster values
    assert np.allclose(z[valid], d[valid], atol=1e-3)
    assert (z[~valid] == project.nodata).all()


def test_raster_height_outside_and_nodata_are_nan(stereo_tif):
    project = background_project(stereo_tif)
    feat = project.features[0]
    far = feat.height.evaluate(np.array([1e7]), np.array([0.0]), feat.shape)
    assert np.isnan(far).all()
    empty = RasterHeight(lon_0=0.0, lat_0=0.0)  # no source
    assert np.isnan(empty.evaluate(np.array([0.0]), np.array([0.0]), feat.shape)).all()


def _expected(bg, project, feature):
    """max(background, feature) inside the feature; nodata has no value, so a
    feature fills it; outside the feature the background is unchanged."""
    g = project.grid
    r = feature.rasterize(g)
    inside = np.zeros(g.shape, dtype=bool)
    inside[r.window] = r.mask
    value = np.full(g.shape, -np.inf)
    value[r.window] = np.where(r.mask, r.heights, -np.inf)
    base = np.where(bg == project.nodata, -np.inf, bg)
    out = np.where(inside, np.fmax(base, value), base)
    out[~np.isfinite(out)] = project.nodata
    return out.astype(np.float32)


def test_maximum_rule_with_structures(stereo_tif):
    project = background_project(stereo_tif)
    g = project.grid
    bg = compose(project.features, g, project.nodata).astype(float)
    xmin, ymin, xmax, ymax = g.bounds
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    everywhere = dict(cx=cx, cy=cy, width=2 * (xmax - xmin), height=2 * (ymax - ymin))

    # lower than the background everywhere: the raster is kept, nodata included
    low = Feature(Rectangle(**everywhere), ConstantHeight(h=-1000.0))
    project.add(low)
    np.testing.assert_array_equal(project.compose(), _expected(bg, project, low))
    project.remove(low.id)

    # higher than the background on a window: max inside, unchanged outside
    part = Feature(Rectangle(cx=xmin + (xmax - xmin) / 4, cy=cy, width=(xmax - xmin) / 2, height=ymax - ymin),
                   ConstantHeight(h=30.0))
    project.add(part)
    z = project.compose()
    np.testing.assert_allclose(z, _expected(bg, project, part), atol=1e-4)
    # the nodata area of the raster inside the window now holds the structure
    r = part.rasterize(g)
    inside = np.zeros(g.shape, dtype=bool)
    inside[r.window] = r.mask
    nodata_inside = inside & (bg == project.nodata)
    assert nodata_inside.any()
    assert np.all(z[nodata_inside] == 30.0)
    # and the background is never lowered where it is higher than the structure
    higher = bg > 30.0  # inside or outside the structure
    assert higher.any() and np.all(z[higher] == bg[higher].astype(np.float32))


def test_json_round_trip_keeps_source(stereo_tif, tmp_path):
    project = background_project(stereo_tif)
    project.add(Feature(Polygon(vertices=[[0, 0], [100, 0], [100, 50]]), ConstantHeight(h=7.0)))
    before = project.compose()
    path = save_project(project, tmp_path / "bg.json")
    data = json.loads(path.read_text())
    raster_entry = data["features"][0]["height"]
    assert raster_entry["type"] == "raster"
    assert raster_entry["params"]["source"].endswith("geo_stereo.tif")
    loaded = load_project(path)
    assert isinstance(loaded.features[0].height, RasterHeight)
    assert np.array_equal(loaded.compose(), before)


def test_raster_registered():
    assert "raster" in HEIGHTS


def test_first_format_with_top_level_source_still_loads(stereo_tif, tmp_path):
    """Projects saved before ``source`` became a parameter keep loading."""
    project = background_project(stereo_tif)
    data = project.to_dict()
    h = data["features"][0]["height"]
    h["source"] = h["params"].pop("source")
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data))
    loaded = load_project(path)
    assert loaded.features[0].height.source == project.features[0].height.source
    assert np.array_equal(loaded.compose(), project.compose())


def test_source_is_an_editable_path_parameter():
    spec = {s.name: s for s in RasterHeight.param_specs()}["source"]
    assert spec.kind == "path" and "tif" in spec.file_filter
    h = RasterHeight()
    with pytest.raises(ValueError):
        h.update(source=3)


@pytest.fixture
def stereo_steps(tmp_path):
    """A 4 x 4 raster in a centred stereographic projection: columns 0, 10,
    20, 30 m high, 100 m pixels, one nodata pixel."""
    from heightmap_cad import Grid, Projection, write_geotiff
    proj = Projection(lon_0=-4.0, lat_0=48.0)
    data = np.tile(np.array([0, 10, 20, 30], dtype=np.float32), (4, 1))
    data[3, 3] = -9999
    grid = Grid(width=400, height=400, res_x=100, res_y=100)
    return write_geotiff(tmp_path / "steps.tif", data, grid, proj, nodata=-9999)


def test_bilinear_between_pixel_centres_and_nearest_blocks(stereo_steps):
    project = background_project(stereo_steps)
    h = project.features[0].height
    shape = project.features[0].shape
    x = np.array([-150.0, -100.0, -10.0, 50.0])  # centre of col 0, halfway 0-1, 40 % of 1-2, centre of col 2
    y = np.full_like(x, 150.0)                     # centre of row 0
    np.testing.assert_allclose(h.evaluate(x, y, shape), [0, 5, 14, 20], atol=1e-6)
    h.update(interpolation="nearest")
    np.testing.assert_allclose(h.evaluate(x, y, shape), [0, 10, 10, 20], atol=1e-6)


def test_bilinear_falls_back_to_nearest_next_to_nodata(stereo_steps):
    project = background_project(stereo_steps)
    h = project.features[0].height
    # between the centres of (row 2, col 3) = 30 m and the nodata pixel (row 3, col 3)
    z = h.evaluate(np.array([150.0, 190.0]), np.array([-60.0, -190.0]), project.features[0].shape)
    assert z[0] == pytest.approx(30.0)  # still in pixel (2, 3)
    assert np.isnan(z[1])               # inside the nodata pixel itself


def test_sync_raster_heights_follows_projection(stereo_tif):
    from heightmap_cad import Projection
    from heightmap_cad.io.raster import sync_raster_heights
    project = background_project(stereo_tif)
    project.projection = Projection(lon_0=-4.4, lat_0=47.9)
    assert sync_raster_heights(project) == 1
    h = project.features[0].height
    assert (h.lon_0, h.lat_0) == (-4.4, 47.9)


def test_missing_raster_is_found_next_to_the_json(stereo_tif, tmp_path):
    import shutil
    project = background_project(stereo_tif)
    moved = tmp_path / "moved"
    moved.mkdir()
    save_project(project, moved / "p.json")
    shutil.copy(stereo_tif, moved / stereo_tif.name)
    data = json.loads((moved / "p.json").read_text())
    data["features"][0]["height"]["params"]["source"] = "/elsewhere/on/another/machine/" + stereo_tif.name
    (moved / "p.json").write_text(json.dumps(data))
    loaded = load_project(moved / "p.json")
    assert loaded.features[0].height.source == str((moved / stereo_tif.name).resolve())
    assert np.array_equal(loaded.compose(), project.compose())
