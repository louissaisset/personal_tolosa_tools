"""GeoTIFF output and JSON project round trip."""

import json
import warnings

import numpy as np
import pytest
import rasterio
from pyproj import CRS

from heightmap_cad import (
    Circle,
    ConstantHeight,
    Ellipse,
    Feature,
    GaussianBump,
    Grid,
    LinearSlope,
    Polygon,
    Project,
    Projection,
    RadialSlope,
    Rectangle,
    Squircle,
    Triangle,
    load_project,
    save_project,
    write_geotiff,
)


@pytest.fixture
def project():
    p = Project(
        grid=Grid(width=1200, height=800, res_x=10, res_y=20, center_x=100, center_y=-50),
        projection=Projection(lon_0=6.86, lat_0=45.83),
        nodata=-32768.0,
    )
    p.add(Feature(Rectangle(width=1000, height=600), ConstantHeight(h=10), name="background"))
    p.add(Feature(Circle(cx=-200, radius=150), RadialSlope(amplitude=300, invert=True)))
    p.add(Feature(Ellipse(cx=250, cy=100, a=200, b=80, rotation=30, sector_start=0, sector_stop=180),
                  LinearSlope(direction=45, base=20, amplitude=80)))
    p.add(Feature(Squircle(cy=-200, a=100, b=60, n=5), RadialSlope(profile=GaussianBump(mu=0.8, sigma=0.1))))
    p.add(Feature(Triangle.from_center(400, -250, 100, rotation=10), ConstantHeight(h=60), visible=False))
    p.add(Feature(Polygon(vertices=[[-500, 300], [-300, 350], [-350, 200]]), ConstantHeight(h=40)))
    return p


def test_geotiff_metadata_and_round_trip(project, tmp_path):
    path = project.export_geotiff(tmp_path / "out" / "scene.tif")
    expected = project.compose()
    with rasterio.open(path) as ds:
        assert ds.count == 1
        assert ds.dtypes == ("float32",)
        assert ds.nodata == -32768.0
        assert (ds.height, ds.width) == project.grid.shape == (40, 120)
        assert ds.transform == project.grid.transform
        assert (ds.transform.a, ds.transform.e) == (10, -20)
        assert (ds.transform.c, ds.transform.f) == (100 - 600, -50 + 400)
        crs = CRS.from_wkt(ds.crs.to_wkt())
        assert crs.equals(project.projection.crs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            params = crs.to_dict()
        assert params["proj"] == "stere" and params["lat_0"] == 45.83 and params["lon_0"] == 6.86
        assert params["k"] == 1 and params["x_0"] == 0 and params["y_0"] == 0
        data = ds.read(1)
    np.testing.assert_array_equal(data, expected)
    assert (data == -32768).any() and (data > 0).any()
    assert data.max() <= 310


def test_geotiff_georeference_matches_projection(project, tmp_path):
    path = project.export_geotiff(tmp_path / "scene.tif")
    with rasterio.open(path) as ds:
        # pixel center of (row, col) -> plane coordinates -> lon/lat
        x, y = ds.xy(0, 0)  # rasterio returns the pixel center by default
        assert (x, y) == pytest.approx((project.grid.x_centers()[0], project.grid.y_centers()[0]))
        lon, lat = project.projection.to_lonlat(x, y)
        assert 6.7 < lon < 6.9 and 45.8 < lat < 45.9


def test_write_geotiff_shape_check(tmp_path):
    g = Grid(width=10, height=10, res_x=1, res_y=1)
    with pytest.raises(ValueError):
        write_geotiff(tmp_path / "bad.tif", np.zeros((3, 3)), g, Projection())


def test_default_nodata_is_minus_9999(tmp_path):
    p = Project(grid=Grid(width=10, height=10, res_x=1, res_y=1))
    with rasterio.open(p.export_geotiff(tmp_path / "empty.tif")) as ds:
        assert ds.nodata == -9999
        assert (ds.read(1) == -9999).all()


def test_project_json_round_trip(project, tmp_path):
    path = save_project(project, tmp_path / "scene.json")
    raw = json.loads(path.read_text())
    assert raw["format"] == "heightmap_cad.project" and raw["version"] == 1
    loaded = load_project(path)
    assert loaded.to_dict() == project.to_dict()
    assert loaded.grid == project.grid and loaded.projection == project.projection
    assert [f.id for f in loaded.features] == [f.id for f in project.features]
    assert loaded.features[4].visible is False
    assert isinstance(loaded.features[3].height.profile, GaussianBump)
    np.testing.assert_array_equal(loaded.compose(), project.compose())


def test_project_rejects_foreign_json():
    with pytest.raises(ValueError):
        Project.from_dict({"format": "something-else"})


def test_projects_without_ring_fields_still_load(project):
    data = project.to_dict()
    for f in data["features"]:
        for key in ("ring_mode", "ring_width", "ring_ratio"):
            f["shape"]["params"].pop(key)
    loaded = Project.from_dict(data)
    assert all(f.shape.ring_mode == "off" for f in loaded.features)
    np.testing.assert_array_equal(loaded.compose(), project.compose())
