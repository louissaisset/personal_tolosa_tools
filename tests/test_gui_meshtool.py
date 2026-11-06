"""Editor: the 'Export for mesh-tool' dialog and action (offscreen Qt). Skipped without PySide6."""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
pytest.importorskip("contourpy")
pytest.importorskip("shapefile")

import yaml  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from heightmap_cad import (ConstantHeight, Feature, Grid, PlaneGradient, Project, Projection, Rectangle,  # noqa: E402
                           save_project)
from heightmap_cad.gui import MainWindow  # noqa: E402
from heightmap_cad.gui.meshtool_dialog import MeshtoolExportDialog  # noqa: E402
from heightmap_cad.io.meshtool import read_boundary_shapefile  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def project():
    p = Project(grid=Grid(width=1000, height=800, res_x=10, res_y=10), projection=Projection(lon_0=-149.5, lat_0=-17.5))
    p.add(Feature(Rectangle(width=1000, height=800), PlaneGradient(h0=0.0, gradient=0.02, direction=0), name="beach"))
    return p


def test_dialog_defaults_and_settings(app, project, tmp_path):
    dlg = MeshtoolExportDialog(project, default_folder=str(tmp_path / "my_case"))
    s = dlg.settings()
    assert s["name"] == "my_case" and s["folder"] == tmp_path / "my_case"
    assert s["mesh"].min_size == 20.0                       # two pixels
    assert s["mesh"].constraints == ("distance", "wave_length", "bathy_grad")
    assert s["boundary"].open_tag == "obc" and s["boundary"].structure_tag == "structure"
    assert s["boundary"].min_area is None and s["boundary"].simplify is None  # "auto"
    dlg.c_wave.setChecked(False)
    dlg.c_dt.setChecked(True)
    dlg.split_sides.setChecked(True)
    dlg.structure_tag.setText("")
    dlg.depth.setChecked(True)
    dlg.min_area.setValue(500.0)
    s = dlg.settings()
    assert s["mesh"].constraints == ("distance", "bathy_grad", "min_dt")
    assert s["boundary"].split_open_sides and s["boundary"].structure_tag is None and s["boundary"].min_area == 500.0
    assert s["depth"] is True


def test_dialog_refuses_bad_input(app, project):
    dlg = MeshtoolExportDialog(project)
    dlg._accept()
    assert "folder" in dlg.error.text()
    dlg.folder.setText("x")
    dlg.open_tag.setText("a,b")
    dlg._accept()
    assert "comma" in dlg.error.text()
    assert dlg.result() != dlg.DialogCode.Accepted


def test_window_exports_the_current_project(app, project, tmp_path):
    w = MainWindow(project)
    try:
        case = w.do_export_meshtool(tmp_path / "gui_case", "gc", save_project_json=False)
        assert {t for t, _ in read_boundary_shapefile(case.shp)} == {"obc", "land"}
        assert yaml.safe_load(case.yaml.read_text())["create_mesh"]["shp_file"] == "gc.shp"
        assert "Mesh-tool inputs written" in w.statusBar().currentMessage()
        assert w.meshtool_action.text().startswith("Export for")
    finally:
        w.controller.dirty = False
        w.close()


def test_export_action_reports_errors(app, tmp_path, monkeypatch):
    p = Project(grid=Grid(width=500, height=500, res_x=10, res_y=10))
    p.add(Feature(Rectangle(width=500, height=500), ConstantHeight(h=5.0), name="land everywhere"))
    w = MainWindow(p)
    shown = []
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "critical", lambda *a: shown.append(a[2]))
    monkeypatch.setattr(MeshtoolExportDialog, "exec", lambda self: True)
    monkeypatch.setattr(MeshtoolExportDialog, "settings",
                        lambda self: dict(folder=tmp_path / "e", name="e", ssh=0.0, depth=False,
                                          boundary=None, mesh=None))
    try:
        w.export_meshtool()
        assert shown and "no water" in shown[0]
    finally:
        w.controller.dirty = False
        w.close()
