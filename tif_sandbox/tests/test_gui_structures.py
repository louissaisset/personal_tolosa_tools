"""Editor: drawing coastal structures, the profile dock and the background
raster workflow (offscreen Qt). Skipped without PySide6."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import rasterio  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from heightmap_cad import (ConstantHeight, Feature, Grid, Project, Projection, RasterHeight, Rectangle,  # noqa: E402
                           SeaDike, StructureHeight, VerticalWall)
from heightmap_cad.gui import MainWindow, raster_dialogs  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    project = Project(grid=Grid(width=1000, height=1000, res_x=5, res_y=5))
    project.add(Feature(Rectangle(width=1000, height=1000), ConstantHeight(h=-3), name="bed"))
    w = MainWindow(project)
    w.controller.history.reset(w.controller.project)
    w.resize(1600, 1000)
    w.show()
    app.processEvents()
    w.canvas.zoom_to_grid()
    app.processEvents()
    yield w
    w.controller.dirty = False
    w.close()


def _mouse(canvas, kind, x, y, buttons=Qt.MouseButton.LeftButton):
    p = QPointF(canvas.mapFromScene(canvas.vb.mapViewToScene(QPointF(x, y))))
    g = QPointF(canvas.viewport().mapToGlobal(p.toPoint()))
    button = Qt.MouseButton.LeftButton
    QApplication.sendEvent(canvas.viewport(), QMouseEvent(kind, p, g, button, buttons, Qt.KeyboardModifier.NoModifier))
    QApplication.processEvents()


def _click(canvas, x, y):
    _mouse(canvas, QEvent.Type.MouseButtonPress, x, y)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, x, y, buttons=Qt.MouseButton.NoButton)


def _key(widget, key):
    from PySide6.QtGui import QKeyEvent
    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        QApplication.sendEvent(widget, QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier))
    QApplication.processEvents()


def test_palette_structure_buttons_start_polyline_mode(window):
    for name in ("sea_dike", "rubble_mound", "vertical_wall"):
        window.palette.buttons[name].click()
        QApplication.processEvents()
        assert window.canvas.mode == "polyline" and window.canvas.place_type == name
    _key(window.canvas, Qt.Key.Key_Escape)
    assert window.canvas.mode == "select"


def test_draw_dike_with_clicks_then_profile(window):
    c = window.controller
    window.palette.buttons["sea_dike"].click()
    for x, y in [(-300, 0), (0, 100), (300, 0)]:
        _click(window.canvas, x, y)
    _key(window.canvas, Qt.Key.Key_Return)
    f = c.selected
    assert isinstance(f.shape, SeaDike) and isinstance(f.height, StructureHeight)
    assert f.shape.vertices == [[-300, 0], [0, 100], [300, 0]]
    window.profile.refresh()
    s, z = window.profile.section_curve.getData()
    assert z.max() == pytest.approx(f.shape.crest_z)
    _, bed = window.profile.bed_curve.getData()
    assert np.nanmax(bed) == pytest.approx(-3)
    _, result = window.profile.result_curve.getData()
    assert np.nanmax(result) == pytest.approx(f.shape.crest_z, abs=0.05)
    tx, ty = window.canvas.transect.getData()
    assert len(tx) == 2  # the transect is drawn on the canvas


def test_backspace_and_single_point_do_not_create(window):
    c = window.controller
    n = len(c.project.features)
    window.canvas.set_mode("polyline", "vertical_wall")
    _click(window.canvas, 0, 0)
    _click(window.canvas, 100, 0)
    _key(window.canvas, Qt.Key.Key_Backspace)
    _key(window.canvas, Qt.Key.Key_Return)  # one point left: refused
    assert len(c.project.features) == n and window.canvas.mode == "polyline"


def test_editing_a_parameter_updates_the_profile_and_undo(window):
    c = window.controller
    c.add_shape(VerticalWall(vertices=[[-200, 0], [200, 0]]))
    form = window.properties.shape_form
    form.widgets["crest_z"].setValue(8.5)
    QApplication.processEvents()
    window.profile.refresh()
    assert window.profile.section_curve.getData()[1].max() == pytest.approx(8.5)
    c.undo()
    window.profile.refresh()
    assert window.profile.section_curve.getData()[1].max() == pytest.approx(6.0)


def test_chainage_moves_the_transect(window):
    c = window.controller
    c.add_shape(SeaDike(vertices=[[-400, -100], [400, -100]]))
    window.profile.refresh()
    window.profile.chainage.setValue(100.0)
    tx, _ = window.canvas.transect.getData()
    assert tx[0] == pytest.approx(-300)
    window.profile.slider.setValue(1000)
    tx, _ = window.canvas.transect.getData()
    assert tx[0] == pytest.approx(400)


def test_profile_placeholder_for_other_shapes(window):
    window.controller.select(window.controller.project.features[0].id)
    window.profile.refresh()
    assert "Select a coastal structure" in window.profile.title.text()
    assert len(window.canvas.transect.getData()[0] or []) == 0


# -- background raster --------------------------------------------------------
@pytest.fixture
def geo_tif(tmp_path):
    path = tmp_path / "geo.tif"
    data = np.tile(np.linspace(-20, 40, 60, dtype=np.float32), (40, 1))
    with rasterio.open(path, "w", driver="GTiff", width=60, height=40, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(-4.50, 48.00, 0.001, 0.001), nodata=-9999) as dst:
        dst.write(data, 1)
    return path


def test_background_menu_warns_creates_copy_and_fits_grid(window, geo_tif, monkeypatch):
    questions = []
    monkeypatch.setattr(raster_dialogs, "ask", lambda parent, title, text, *a: questions.append(text) or True)
    window.choose_background(str(geo_tif))
    assert "EPSG:4326" in questions[0] and "geo_stereo.tif" in questions[0]  # the CRS warning and proposal
    assert "Fit the grid" in questions[1]                                    # other features exist
    c = window.controller
    bg = c.background_features()
    assert len(bg) == 1 and bg[0].height.source.endswith("geo_stereo.tif")
    with rasterio.open(bg[0].height.source) as src:
        assert c.project.grid.shape == (src.height, src.width)
    p = c.project.projection
    assert (bg[0].height.lon_0, bg[0].height.lat_0) == (p.lon_0, p.lat_0)
    assert np.isfinite(window.canvas.preview_value_at(*c.project.grid.bounds[:2]) or 0.0)


def test_cancelling_the_crs_question_changes_nothing(window, geo_tif, monkeypatch):
    monkeypatch.setattr(raster_dialogs, "ask", lambda *a: False)
    n = len(window.controller.project.features)
    window.choose_background(str(geo_tif))
    assert len(window.controller.project.features) == n
    assert not geo_tif.with_name("geo_stereo.tif").exists()


def test_raster_file_editable_in_properties(window, geo_tif, monkeypatch, tmp_path):
    monkeypatch.setattr(raster_dialogs, "ask", lambda *a: True)
    window.choose_background(str(geo_tif))
    c = window.controller
    feature = c.background_features()[0]
    c.select(feature.id)
    QApplication.processEvents()
    # a second geographic file, typed into the path editor
    other = tmp_path / "other.tif"
    with rasterio.open(geo_tif) as src:
        profile, data = src.profile, src.read(1) + 100
    with rasterio.open(other, "w", **profile) as dst:
        dst.write(data, 1)
    editor = window.properties.height_editor.form.widgets["source"]
    editor.line.setText(str(other))
    editor.line.editingFinished.emit()
    QApplication.processEvents()
    h = c.project.get(feature.id).height
    assert isinstance(h, RasterHeight) and h.source.endswith("other_stereo.tif")
    assert c.project.compose().max() > 100  # the new file is in use
    c.undo()
    assert c.project.get(feature.id).height.source.endswith("geo_stereo.tif")


def test_projection_change_keeps_rasters_in_step(window, geo_tif, monkeypatch):
    monkeypatch.setattr(raster_dialogs, "ask", lambda *a: True)
    window.choose_background(str(geo_tif))
    c = window.controller
    c.set_project_settings(projection=Projection(lon_0=-4.47, lat_0=47.99))
    h = c.background_features()[0].height
    assert (h.lon_0, h.lat_0) == (-4.47, 47.99)


def test_add_vertex_extends_the_crest_line(window):
    c = window.controller
    c.add_shape(SeaDike(vertices=[[0, 0], [100, 0]]))
    table = window.properties.shape_form.widgets["vertices"]
    table._add_row()
    QApplication.processEvents()
    assert c.selected.shape.vertices == [[0, 0], [100, 0], [150, 0]]
