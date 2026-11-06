"""The example script runs and its output is consistent."""

import runpy
from pathlib import Path

import numpy as np
import rasterio

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "demo_scene.py"


def test_demo_scene_runs(tmp_path):
    ns = runpy.run_path(str(EXAMPLE))
    ns["main"](str(tmp_path))
    with rasterio.open(tmp_path / "demo.tif") as ds:
        z = ds.read(1)
        assert ds.shape == (600, 800)
    assert (z != -9999).all()  # the background covers the grid
    assert 150 < z.min() and z.max() < 820
    assert np.isclose(z.max(), 800, atol=2)  # top of the round hill
    assert (tmp_path / "demo.json").exists()


def test_meshtool_case_example(tmp_path):
    import pytest

    pytest.importorskip("contourpy")
    pytest.importorskip("shapefile")
    example = Path(__file__).resolve().parents[1] / "examples" / "meshtool_case.py"
    case = runpy.run_path(str(example))["main"](str(tmp_path))
    tags = set(case.boundary.tag_lengths())
    assert {"structure", "land"} <= tags and any(t.startswith("obc_") for t in tags)
    for f in (case.tif, case.shp, case.yaml):
        assert f.exists()
