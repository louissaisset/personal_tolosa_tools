"""Main window: assembles canvas, panels, menus and toolbar."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QToolBar,
)

from ..core import Project
from ..geometry import SHAPES
from ..io import export_meshtool_case, export_project
from .canvas import Canvas
from .controller import ProjectController
from . import raster_dialogs
from .dialogs import GridExportDialog, SnapDialog
from .meshtool_dialog import MeshtoolExportDialog
from .panels import FeatureList, Palette, PropertyPanel
from .profile import ProfilePanel

__all__ = ["MainWindow"]


class MainWindow(QMainWindow):
    """heightmap_cad main window."""

    def __init__(self, project: Project | None = None, parent=None):
        super().__init__(parent)
        self.controller = ProjectController(project)
        self.canvas = Canvas(self.controller)
        self.setCentralWidget(self.canvas)
        self.resize(1400, 900)

        self.palette = Palette()
        self.feature_list = FeatureList(self.controller)
        self.properties = PropertyPanel(self.controller)
        left = self._dock("Shapes", self.palette, Qt.DockWidgetArea.LeftDockWidgetArea)
        self._dock("Features", self.feature_list, Qt.DockWidgetArea.LeftDockWidgetArea)
        right = self._dock("Properties", self.properties, Qt.DockWidgetArea.RightDockWidgetArea)
        right.setMinimumWidth(300)
        self.resizeDocks([left, right], [230, 330], Qt.Orientation.Horizontal)
        self.profile = ProfilePanel(self.controller)
        self.profile_dock = self._dock("Profile", self.profile, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.resizeDocks([self.profile_dock], [260], Qt.Orientation.Vertical)
        self.profile.transect_changed.connect(self.canvas.set_transect)

        self.palette.place_requested.connect(lambda n: self.canvas.set_mode("place", n))
        self.palette.polygon_requested.connect(lambda: self.canvas.set_mode("polygon"))
        self.palette.polyline_requested.connect(lambda n: self.canvas.set_mode("polyline", n))
        self.palette.select_requested.connect(lambda: self.canvas.set_mode("select"))
        self.canvas.mode_changed.connect(self._mode_changed)
        self.canvas.cursor_moved.connect(self._cursor_moved)

        self.cursor_label = QLabel()
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.controller.message.connect(lambda m: self.statusBar().showMessage(m, 5000))
        self.controller.history_changed.connect(self._update_actions)
        self.controller.selection_changed.connect(lambda _: self._update_actions())

        self._build_actions()
        self._build_toolbar()
        self._update_actions()

    # -- construction --------------------------------------------------------------
    def _dock(self, title, widget, area) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(area, dock)
        return dock

    def _action(self, text, slot, shortcut=None, tip=None, checkable=False, checked=False) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if tip:
            a.setStatusTip(tip)
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
            a.toggled.connect(slot)
        else:
            a.triggered.connect(slot)
        return a

    def _build_actions(self):
        c = self.controller
        mb = self.menuBar()
        f = mb.addMenu("&File")
        f.addAction(self._action("&New", self.new_project, QKeySequence.StandardKey.New))
        f.addAction(self._action("&Open…", self.open_project, QKeySequence.StandardKey.Open))
        f.addAction(self._action("&Save", self.save_project, QKeySequence.StandardKey.Save))
        f.addAction(self._action("Save &As…", lambda: self.save_project(ask=True), QKeySequence.StandardKey.SaveAs))
        f.addSeparator()
        f.addAction(self._action("&Background GeoTIFF…", self.choose_background, "Ctrl+B",
                                 tip="Use a GeoTIFF (real bathymetry) as the background of the project"))
        f.addSeparator()
        self.export_action = self._action("&Export GeoTIFF…", self.export_geotiff, "Ctrl+E")
        f.addAction(self.export_action)
        self.meshtool_action = self._action("Export for &mesh-tool…", self.export_meshtool, "Ctrl+Shift+M",
                                            tip="Write the GeoTIFF, the boundary shapefile and input.yaml "
                                                "for the mesh-tool meshing library, in one folder")
        f.addAction(self.meshtool_action)
        f.addSeparator()
        f.addAction(self._action("&Quit", self.close, QKeySequence.StandardKey.Quit))

        e = mb.addMenu("&Edit")
        self.undo_action = self._action("&Undo", c.undo, QKeySequence.StandardKey.Undo)
        self.redo_action = self._action("&Redo", c.redo, QKeySequence.StandardKey.Redo)
        self.delete_action = self._action("&Delete feature", lambda: c.selected_id and c.remove_feature(c.selected_id),
                                          QKeySequence.StandardKey.Delete)
        self.dup_action = self._action("D&uplicate feature",
                                       lambda: c.selected_id and c.duplicate_feature(c.selected_id), "Ctrl+D")
        for a in (self.undo_action, self.redo_action, None, self.delete_action, self.dup_action):
            e.addSeparator() if a is None else e.addAction(a)
        e.addSeparator()
        e.addAction(self._action("Snapping…", self.edit_snapping))
        e.addAction(self._action("Grid and projection…", self.edit_grid))

        ins = mb.addMenu("&Insert")
        for name, cls in SHAPES.items():
            ins.addAction(self._action(f"{cls.type_label} (numeric)", lambda _=False, n=name: self.insert_numeric(n),
                                       tip="Add at the grid center with default parameters, then edit them"))

        v = mb.addMenu("&View")
        self.preview_action = self._action("Height preview", self._toggle_preview, "Ctrl+P",
                                           checkable=True, checked=True)
        self.shade_action = self._action("Hillshade", self._toggle_shade, "Ctrl+H", checkable=True, checked=True)
        v.addAction(self.preview_action)
        v.addAction(self.shade_action)
        v.addAction(self._action("Zoom to grid", self.canvas.zoom_to_grid, "Ctrl+0"))
        v.addSeparator()
        profile_toggle = self.profile_dock.toggleViewAction()
        profile_toggle.setText("Structure profile")
        v.addAction(profile_toggle)

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setObjectName("main toolbar")
        self.addToolBar(tb)
        tb.addAction(self.undo_action)
        tb.addAction(self.redo_action)
        tb.addSeparator()
        tb.addAction(self.export_action)
        tb.addSeparator()
        s = self.controller.snap
        self.snap_grid = QCheckBox("Snap grid")
        self.snap_grid.setChecked(s.to_grid)
        self.snap_step = QDoubleSpinBox()
        self.snap_step.setRange(1e-3, 1e7)
        self.snap_step.setDecimals(3)
        self.snap_step.setValue(s.grid_step)
        self.snap_step.setSuffix(" m")
        self.snap_step.setKeyboardTracking(False)
        self.snap_centers = QCheckBox("centers")
        self.snap_centers.setChecked(s.to_centers)
        self.snap_edges = QCheckBox("edges")
        self.snap_edges.setChecked(s.to_edges)
        for w in (self.snap_grid, self.snap_step, self.snap_centers, self.snap_edges):
            tb.addWidget(w)
        self.snap_grid.toggled.connect(lambda v: setattr(self.controller.snap, "to_grid", v))
        self.snap_step.valueChanged.connect(lambda v: setattr(self.controller.snap, "grid_step", v))
        self.snap_centers.toggled.connect(lambda v: setattr(self.controller.snap, "to_centers", v))
        self.snap_edges.toggled.connect(lambda v: setattr(self.controller.snap, "to_edges", v))
        tb.addSeparator()
        tb.addAction(self.preview_action)
        tb.addAction(self.shade_action)

    # -- state ------------------------------------------------------------------------
    def _update_actions(self):
        h = self.controller.history
        self.undo_action.setEnabled(h.can_undo)
        self.redo_action.setEnabled(h.can_redo)
        self.undo_action.setText(f"&Undo {h.undo_label}".rstrip())
        self.redo_action.setText(f"&Redo {h.redo_label}".rstrip())
        has_sel = self.controller.selected_id is not None
        self.delete_action.setEnabled(has_sel)
        self.dup_action.setEnabled(has_sel)
        name = self.controller.path.name if self.controller.path else "untitled"
        self.setWindowTitle(f"{name}{' *' if self.controller.dirty else ''} — heightmap_cad")

    def _mode_changed(self, mode: str):
        self.palette.set_mode(mode)
        msgs = {
            "select": "",
            "polygon": "Polygon: click vertices; double-click, Enter or click the first vertex to close; "
                       "Backspace removes the last point; Esc cancels",
        }
        if mode.startswith("place:"):
            label = SHAPES.get(mode.split(":", 1)[1]).type_label
            msg = f"Place {label.lower()}: click for a default size or drag a box; Esc cancels"
        elif mode.startswith("polyline:"):
            label = SHAPES.get(mode.split(":", 1)[1]).type_label
            msg = (f"{label}: click the vertices of the crest line (seaward crest edge), sea on the left; "
                   "double-click or Enter to finish; Backspace removes the last point; Esc cancels")
        else:
            msg = msgs.get(mode, "")
        self.statusBar().showMessage(msg)

    def _cursor_moved(self, x: float, y: float):
        lon, lat = self.controller.project.projection.to_lonlat(x, y)
        z = self.canvas.preview_value_at(x, y)
        ztxt = f"   z {z:,.2f} m" if z is not None else ""
        self.cursor_label.setText(f"x {x:,.2f}  y {y:,.2f} m   lon {lon:.6f}  lat {lat:.6f}{ztxt}")

    def _toggle_preview(self, on: bool):
        self.canvas.show_preview = on
        self.canvas.update_preview()

    def _toggle_shade(self, on: bool):
        self.canvas.hillshade = on
        self.canvas.update_preview()

    # -- commands ----------------------------------------------------------------------
    def insert_numeric(self, type_name: str):
        cls = SHAPES.get(type_name)
        g = self.controller.project.grid
        s = 0.08 * min(g.ncols * g.res_x, g.nrows * g.res_y)
        shape = cls.from_bbox(g.center_x - 1.5 * s, g.center_y - s, g.center_x + 1.5 * s, g.center_y + s)
        self.controller.add_shape(shape)
        self.canvas.set_mode("select")

    def choose_background(self, path: str | None = None):
        """Pick a GeoTIFF, check its coordinate system (offering a projected
        copy), then use it as the background, optionally fitting the grid."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Background GeoTIFF", "",
                                                  "GeoTIFF (*.tif *.tiff);;All files (*)")
            if not path:
                return
        path = raster_dialogs.usable_raster(self, path)
        if path is None:
            return
        others = [f for f in self.controller.project.features
                  if f not in self.controller.background_features()]
        fit = True
        if others:
            fit = raster_dialogs.ask(
                self, "Background GeoTIFF",
                "Fit the grid and projection to the raster?\n\nOther features keep their plane "
                "coordinates (x, y), so they move with the new projection centre.",
                "Fit grid and projection", "Keep the current grid")
        try:
            self.controller.set_background(path, fit_grid=fit)
        except Exception as exc:
            QMessageBox.critical(self, "Background GeoTIFF", str(exc))
            return
        self.canvas.zoom_to_grid()

    def edit_snapping(self):
        dlg = SnapDialog(self.controller.snap, self)
        if dlg.exec():
            self.controller.snap = dlg.settings(self.controller.snap.tolerance)
            s = self.controller.snap
            for w, v in ((self.snap_grid, s.to_grid), (self.snap_centers, s.to_centers), (self.snap_edges, s.to_edges)):
                w.setChecked(v)
            self.snap_step.setValue(s.grid_step)

    def edit_grid(self):
        dlg = GridExportDialog(self.controller.project, export=False, parent=self)
        if dlg.exec():
            self.controller.set_project_settings(dlg.grid(), dlg.projection(), dlg.nodata.value())
            self.canvas.zoom_to_grid()

    def export_geotiff(self):
        default = ""
        if self.controller.path:
            default = str(self.controller.path.with_suffix(".tif"))
        dlg = GridExportDialog(self.controller.project, export=True, default_path=default, parent=self)
        if not dlg.exec():
            return
        try:
            self.do_export(dlg.grid(), dlg.projection(), dlg.nodata.value(), dlg.output_path())
        except Exception as exc:  # report I/O or GDAL errors to the user
            QMessageBox.critical(self, "Export failed", str(exc))

    def do_export(self, grid, projection, nodata: float, path) -> Path:
        """Apply the export settings to the project and write the GeoTIFF."""
        self.controller.set_project_settings(grid, projection, nodata)
        out = export_project(self.controller.project, path)
        z = self.controller.project.compose()
        valid = z != self.controller.project.nodata
        rng = f"{z[valid].min():.2f} to {z[valid].max():.2f} m" if valid.any() else "no data"
        self.statusBar().showMessage(f"Exported {out} ({z.shape[1]} x {z.shape[0]} px, {rng})", 10000)
        return out

    def export_meshtool(self):
        """Ask for the settings, then write the mesh-tool inputs of the project."""
        default = ""
        if self.controller.path:
            default = str(self.controller.path.with_name(self.controller.path.stem + "_meshtool"))
        dlg = MeshtoolExportDialog(self.controller.project, default_folder=default, parent=self)
        if not dlg.exec():
            return
        try:
            case = self.do_export_meshtool(**dlg.settings())
        except Exception as exc:  # I/O errors, empty domain, missing optional packages
            QMessageBox.critical(self, "Export for mesh-tool failed", str(exc))
            return
        QMessageBox.information(self, "Export for mesh-tool", case.summary())

    def do_export_meshtool(self, folder, name=None, **kwargs):
        """Write the mesh-tool inputs of the current project (see :func:`heightmap_cad.io.export_meshtool_case`)."""
        case = export_meshtool_case(self.controller.project, folder, name, **kwargs)
        self.statusBar().showMessage(f"Mesh-tool inputs written to {case.folder} ({len(case.boundary.arcs)} arcs)", 10000)
        return case

    def _confirm_discard(self) -> bool:
        if not self.controller.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved changes", "Discard unsaved changes?",
                                 QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        return r == QMessageBox.StandardButton.Discard

    def new_project(self):
        if self._confirm_discard():
            self.controller.new_project()
            self.canvas.zoom_to_grid()

    def open_project(self, path: str | None = None):
        if not path:
            if not self._confirm_discard():
                return
            path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "Projects (*.json)")
            if not path:
                return
        try:
            self.controller.open(path)
        except Exception as exc:
            QMessageBox.critical(self, "Open failed", str(exc))
            return
        self.canvas.zoom_to_grid()

    def save_project(self, ask: bool = False):
        path = self.controller.path
        if ask or path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Save project", str(path or "landscape.json"),
                                                  "Projects (*.json)")
            if not path:
                return
            if not path.lower().endswith(".json"):
                path += ".json"
        try:
            self.controller.save(Path(path))
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def closeEvent(self, ev):
        if self._confirm_discard():
            ev.accept()
        else:
            ev.ignore()
