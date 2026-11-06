"""Every example script builds valid projects, runs from the command line and
opens in the editor."""

import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

from atoll import AtollParams, build_atoll
from heightmap_cad import load_project, save_project
from linear_reef import LinearReefParams, build_linear_reef
from smooth_atoll import SmoothAtollParams, build_smooth_atoll

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.py"))


def variants_of(path) -> dict:
    """``{name: params}`` defined by an example (``params`` or ``variants``)."""
    ns = runpy.run_path(str(path))
    return ns["variants"] if "variants" in ns else {path.stem: ns["params"]}


def build(p):
    if isinstance(p, AtollParams):
        return build_atoll(p)
    if isinstance(p, LinearReefParams):
        return build_linear_reef(p)
    if isinstance(p, SmoothAtollParams):
        return build_smooth_atoll(p)
    raise TypeError(type(p))


def expected_max(p):
    if isinstance(p, SmoothAtollParams):   # highest point of the sloping reef flat, plus the ridge if any
        t = np.linspace(0.0, 1.0, 1001)
        z = p.reef_z_inner + (p.reef_z_outer - p.reef_z_inner) * t
        return float((z + (p.ridge.height * p.ridge_profile()(t) if p.ridge else 0.0)).max())
    if isinstance(p, AtollParams):
        return max([p.reef_z] + [r.z for r in p.ridges] + [m.z for m in p.motu] + [i.peak_z for i in p.islands])
    return p.land_z


ALL = [(f"{path.stem}:{name}", p) for path in EXAMPLES for name, p in variants_of(path).items()]


@pytest.mark.parametrize("name,p", ALL, ids=[n for n, _ in ALL])
def test_example_invariants(name, p):
    project = build(p)
    z = project.compose()
    assert not np.any(z == project.nodata)
    assert z.min() == pytest.approx(p.ocean_z)
    assert z.max() == pytest.approx(expected_max(p), abs=0.25)


def test_examples_cover_the_requested_cases():
    names = {name: p for name, p in ALL}
    assert len(names["squircle_two_channels:squircle_two_channels"].channels) == 2
    m = names["motu_island_ridge:motu_island_ridge"]
    assert m.motu and m.islands and m.ridges
    linear = {n.split(":")[1]: p for n, p in ALL if n.startswith("linear_reef_variants:")}
    assert all(len(p.channels) == 3 for p in linear.values())
    assert {(bool(p.ridges), bool(p.motu)) for p in linear.values()} == {(False, False), (True, False),
                                                                          (False, True), (True, True)}
    assert {p.coast for n, p in ALL if n.startswith("curved_reefs:")} == {"convex", "concave"}
    assert all(p.spurs and len(p.channels) == 3 for n, p in ALL if n.startswith(("curved_reefs:", "linear_reef_spurs:")))
    assert all(p.coast == "straight" and p.spurs is None for p in linear.values())


@pytest.mark.parametrize("stem,name", [("plain_ellipse", "plain_ellipse"), ("linear_reef_variants", "linear_reef_motu")])
def test_example_command_line(tmp_path, stem, name):
    path = next(p for p in EXAMPLES if p.stem == stem)
    subprocess.run([sys.executable, str(path), "--out", str(tmp_path), "--tif", "--depth"], check=True,
                   cwd=tmp_path, capture_output=True)
    project = load_project(tmp_path / f"{name}.json")
    with rasterio.open(tmp_path / f"{name}.tif") as src:
        assert np.array_equal(src.read(1), -project.compose())


@pytest.mark.parametrize("name,p", ALL, ids=[n for n, _ in ALL])
def test_example_opens_in_editor(name, p, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from heightmap_cad.gui import MainWindow

    app = QApplication.instance() or QApplication([])
    json_path = save_project(build(p), tmp_path / "a.json")
    w = MainWindow()
    w.controller.open(json_path)
    w.show()
    app.processEvents()
    w.canvas.update_preview()
    app.processEvents()
    assert len(w.controller.project.features) == len(load_project(json_path).features)
    w.controller.dirty = False
    w.close()
