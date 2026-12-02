"""Headless GUI tests (offscreen Qt platform). Skipped without PySide6."""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import rasterio  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from heightmap_cad import (  # noqa: E402
    SHAPES,
    Circle,
    ConstantHeight,
    Feature,
    Grid,
    Project,
    Projection,
    Rectangle,
)
from heightmap_cad.gui import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    project = Project(grid=Grid(width=1000, height=1000, res_x=10, res_y=10))
    project.add(Feature(Rectangle(width=1000, height=1000), ConstantHeight(h=0), name="bg"))
    project.add(Feature(Circle(cx=100, cy=100, radius=100), ConstantHeight(h=50), name="disk"))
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


def _widget_pos(canvas, x, y) -> QPoint:
    scene = canvas.vb.mapViewToScene(QPointF(x, y))
    return canvas.mapFromScene(scene)


def _mouse(canvas, kind, x, y, buttons=Qt.MouseButton.LeftButton):
    p = QPointF(_widget_pos(canvas, x, y))
    g = QPointF(canvas.viewport().mapToGlobal(p.toPoint()))
    button = Qt.MouseButton.LeftButton if kind != QEvent.Type.MouseMove else Qt.MouseButton.NoButton
    ev = QMouseEvent(kind, p, g, button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(canvas.viewport(), ev)
    QApplication.processEvents()


def _drag(canvas, path):
    (x0, y0), *rest = path
    _mouse(canvas, QEvent.Type.MouseButtonPress, x0, y0)
    for x, y in rest:
        _mouse(canvas, QEvent.Type.MouseMove, x, y)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, *path[-1], buttons=Qt.MouseButton.NoButton)


def _click(canvas, x, y):
    _mouse(canvas, QEvent.Type.MouseButtonPress, x, y)
    _mouse(canvas, QEvent.Type.MouseButtonRelease, x, y, buttons=Qt.MouseButton.NoButton)


def test_palette_lists_every_registered_shape(window):
    for name in SHAPES.names():
        if name != "polygon":
            assert name in window.palette.buttons


def test_insert_numeric_every_shape_builds_forms(window):
    n0 = len(window.controller.project.features)
    for name in SHAPES.names():
        window.insert_numeric(name)
        assert window.properties.shape_form is not None
        assert set(window.properties.shape_form.widgets) == {s.name for s in SHAPES.get(name).param_specs()}
    assert len(window.controller.project.features) == n0 + len(SHAPES)


def test_numeric_edit_updates_model_and_undo(window):
    c = window.controller
    disk = c.project.features[1]
    c.select(disk.id)
    window.properties.shape_form.widgets["radius"].setValue(250.0)
    assert c.project.get(disk.id).shape.radius == 250
    c.undo()
    assert c.project.get(disk.id).shape.radius == 100
    c.redo()
    assert c.project.get(disk.id).shape.radius == 250


def test_height_type_and_profile_switch(window):
    c = window.controller
    disk = c.project.features[1]
    c.select(disk.id)
    editor = window.properties.height_editor
    editor.combo.setCurrentIndex(c.project.get(disk.id).height.registry.names().index("radial"))
    assert c.project.get(disk.id).height.type_name == "radial"
    profile_editor = editor.form.widgets["profile"]
    profile_editor.combo.setCurrentIndex(profile_editor.registry.names().index("gaussian"))
    h = c.project.get(disk.id).height
    assert h.profile.type_name == "gaussian"
    editor.form.widgets["profile"].form.widgets["sigma"].setValue(0.3)
    assert c.project.get(disk.id).height.profile.sigma == pytest.approx(0.3)


def test_grip_drag_resizes_with_snap(window):
    c = window.controller
    disk = c.project.features[1]
    c.select(disk.id)
    c.snap.to_centers = False
    grip = window.canvas.grips["radius"]
    grip.setPos(100 + 153.4, 100)  # what a drag does; snapped to 10 m grid -> (250, 100)
    grip.sigPositionChangeFinished.emit(grip)
    assert c.project.get(disk.id).shape.radius == pytest.approx(150)
    assert c.history.undo_label == "edit radius"
    c.undo()
    assert c.project.get(disk.id).shape.radius == pytest.approx(100)


def test_mouse_drag_moves_selected_feature(window):
    c = window.controller
    disk = c.project.features[1]
    c.select(disk.id)
    c.snap.to_centers = False
    _drag(window.canvas, [(150, 100), (200, 50), (263, -43)])  # +113, -143 -> center snaps to (210, -40)
    assert c.project.get(disk.id).shape.center == pytest.approx((210, -40))
    assert c.history.undo_label == "move feature"


def test_click_selects_and_empty_click_deselects(window, app):
    c = window.controller
    _click(window.canvas, 100, 100)
    assert c.selected_id == c.project.features[1].id
    _click(window.canvas, -480, 480)  # inside only the background
    assert c.selected_id == c.project.features[0].id


def test_place_shape_by_dragging_box(window):
    c = window.controller
    window.canvas.set_mode("place", "ellipse")
    n = len(c.project.features)
    _drag(window.canvas, [(-300, -300), (-200, -250), (-101, -199)])
    assert len(c.project.features) == n + 1
    e = c.project.features[-1].shape
    assert e.type_name == "ellipse"
    assert (e.cx, e.cy, e.a, e.b) == pytest.approx((-200, -250, 100, 50))
    assert window.canvas.mode == "select" and c.selected_id == c.project.features[-1].id


def test_draw_polygon_with_clicks(window):
    c = window.controller
    window.canvas.set_mode("polygon")
    for x, y in [(-400, 200), (-200, 200), (-300, 400)]:
        _click(window.canvas, x, y)
    _click(window.canvas, -401, 202)  # click on the first vertex closes it
    poly = c.project.features[-1].shape
    assert poly.type_name == "polygon"
    assert poly.vertices == [[-400, 200], [-200, 200], [-300, 400]]


def test_preview_and_export(window, tmp_path):
    canvas = window.canvas
    canvas.update_preview()
    assert canvas.preview_value_at(100, 100) == pytest.approx(50)
    assert canvas.preview_value_at(400, -400) == pytest.approx(0)
    out = window.do_export(Grid(width=600, height=400, res_x=20, res_y=20),
                           Projection(lon_0=10, lat_0=50), -1234.0, tmp_path / "gui.tif")
    with rasterio.open(out) as ds:
        assert ds.shape == (20, 30) and ds.nodata == -1234 and ds.dtypes == ("float32",)
        assert ds.read(1).max() == 50


def test_save_and_open_round_trip(window, tmp_path):
    c = window.controller
    path = c.save(tmp_path / "p.json")
    before = c.project.to_dict()
    c.new_project()
    assert c.project.features == []
    window.open_project(str(path))
    assert c.project.to_dict() == before


def test_new_shape_ring_and_height_in_gui(window):
    c = window.controller
    assert "gsquircle" in window.palette.buttons
    window.insert_numeric("gsquircle")
    fid = c.selected_id
    form = window.properties.shape_form
    form.widgets["sides"].setValue(5)
    assert c.project.get(fid).shape.sides == 5
    # turn the shape into a ring from the form: the ring grip appears
    assert "ring" not in window.canvas.grips
    form.widgets["ring_mode"].setCurrentIndex(form.specs["ring_mode"].choices.index("width"))
    assert c.project.get(fid).shape.ring_mode == "width"
    assert "ring" in window.canvas.grips
    grip = window.canvas.grips["ring"]
    c.snap.to_grid = False
    c.snap.to_centers = False
    shape = c.project.get(fid).shape
    width0 = shape.ring_width
    grip.setPos(grip.pos().x() - 10, grip.pos().y())  # grip ray points east: 10 m further in
    grip.sigPositionChangeFinished.emit(grip)
    assert c.project.get(fid).shape.ring_width == pytest.approx(width0 + 10)
    # center -> boundary height from the dropdown
    editor = window.properties.height_editor
    editor.combo.setCurrentIndex(c.project.get(fid).height.registry.names().index("center_boundary"))
    assert c.project.get(fid).height.type_name == "center_boundary"
    window.canvas.update_preview()
    c.undo()
    assert c.project.get(fid).height.type_name == "constant"


def test_sum_height_with_nested_terms(window):
    c = window.controller
    disk = c.project.features[1]
    c.select(disk.id)
    editor = window.properties.height_editor
    editor.combo.setCurrentIndex(c.project.get(disk.id).height.registry.names().index("sum"))
    assert c.project.get(disk.id).height.type_name == "sum"
    # second term is a gaussian2d by default; edit it through its nested form
    second = editor.form.widgets["second"]
    second.form.widgets["amplitude"].setValue(4.0)
    assert c.project.get(disk.id).height.second.amplitude == pytest.approx(4.0)
    # switch the first term to a linear slope
    first = editor.form.widgets["first"]
    first.combo.setCurrentIndex(first.registry.names().index("linear"))
    h = c.project.get(disk.id).height
    assert h.first.type_name == "linear" and h.second.amplitude == pytest.approx(4.0)
    window.canvas.update_preview()
