"""Grid / projection / export dialog and snapping settings."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core import Grid, Project, Projection, SnapSettings

__all__ = ["GridExportDialog", "SnapDialog"]


def _spin(value, lo, hi, decimals=3, step=1.0, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    return s


class GridExportDialog(QDialog):
    """Grid extent and resolution, projection center, nodata and (when
    ``export=True``) the output GeoTIFF path."""

    def __init__(self, project: Project, export: bool = True, default_path: str = "", parent=None):
        super().__init__(parent)
        self.export = export
        self.setWindowTitle("Export GeoTIFF" if export else "Grid and projection")
        g, p = project.grid, project.projection

        grid_box = QGroupBox("Grid (local plane, meters; centered on the given point)")
        gf = QFormLayout(grid_box)
        self.width = _spin(g.width, 1e-3, 1e8, step=100, suffix=" m")
        self.height = _spin(g.height, 1e-3, 1e8, step=100, suffix=" m")
        self.res_x = _spin(g.res_x, 1e-4, 1e6, decimals=4, suffix=" m/px")
        self.res_y = _spin(g.res_y, 1e-4, 1e6, decimals=4, suffix=" m/px")
        self.cx = _spin(g.center_x, -1e8, 1e8, step=100, suffix=" m")
        self.cy = _spin(g.center_y, -1e8, 1e8, step=100, suffix=" m")
        for label, w in (("Width", self.width), ("Height", self.height), ("Resolution x", self.res_x),
                         ("Resolution y", self.res_y), ("Center x", self.cx), ("Center y", self.cy)):
            gf.addRow(label, w)
            w.valueChanged.connect(self._update_info)
        self.info = QLabel()
        gf.addRow(self.info)

        proj_box = QGroupBox("Projection center (oblique stereographic, WGS84)")
        pf = QFormLayout(proj_box)
        self.lon = _spin(p.lon_0, -180, 180, decimals=7, step=0.01, suffix=" °")
        self.lat = _spin(p.lat_0, -90, 90, decimals=7, step=0.01, suffix=" °")
        pf.addRow("Longitude", self.lon)
        pf.addRow("Latitude", self.lat)

        out_box = QGroupBox("Output")
        of = QFormLayout(out_box)
        self.nodata = _spin(project.nodata, -1e30, 1e30, decimals=3)
        of.addRow("Nodata value", self.nodata)
        self.path = QLineEdit(default_path)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path)
        row.addWidget(browse)
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        if export:
            of.addRow("GeoTIFF file", holder)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export" if export else "Apply")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self.error = QLabel()
        self.error.setStyleSheet("color: #d33;")

        lay = QVBoxLayout(self)
        lay.addWidget(grid_box)
        lay.addWidget(proj_box)
        lay.addWidget(out_box)
        lay.addWidget(self.error)
        lay.addWidget(buttons)
        self._update_info()

    def grid(self) -> Grid:
        return Grid(width=self.width.value(), height=self.height.value(), res_x=self.res_x.value(),
                    res_y=self.res_y.value(), center_x=self.cx.value(), center_y=self.cy.value())

    def projection(self) -> Projection:
        return Projection(lon_0=self.lon.value(), lat_0=self.lat.value())

    def output_path(self) -> Path:
        return Path(self.path.text()).expanduser()

    def _update_info(self):
        try:
            g = self.grid()
        except ValueError as exc:
            self.info.setText(str(exc))
            return
        rows, cols = g.shape
        mb = rows * cols * 4 / 1e6
        self.info.setText(f"{cols} x {rows} pixels (~{mb:.1f} MB float32)")

    def _browse(self):
        path, _ = QFileDialog.getSaveFileName(self, "GeoTIFF file", self.path.text(), "GeoTIFF (*.tif *.tiff)")
        if path:
            if not path.lower().endswith((".tif", ".tiff")):
                path += ".tif"
            self.path.setText(path)

    def _accept(self):
        try:
            self.grid()
            self.projection()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        if self.export and not self.path.text().strip():
            self.error.setText("Choose an output file")
            return
        self.accept()


class SnapDialog(QDialog):
    """Snapping options."""

    def __init__(self, settings: SnapSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Snapping")
        f = QFormLayout(self)
        self.grid_step = _spin(settings.grid_step, 1e-4, 1e7, decimals=3, suffix=" m")
        self.to_grid = QCheckBox("Snap to grid")
        self.to_grid.setChecked(settings.to_grid)
        self.to_centers = QCheckBox("Snap to other shapes' centers")
        self.to_centers.setChecked(settings.to_centers)
        self.to_edges = QCheckBox("Snap to other shapes' edges")
        self.to_edges.setChecked(settings.to_edges)
        self.angle_step = _spin(settings.angle_step, 0, 180, decimals=2, suffix=" °")
        f.addRow("Grid step", self.grid_step)
        f.addRow(self.to_grid)
        f.addRow(self.to_centers)
        f.addRow(self.to_edges)
        f.addRow("Angle step (0 = off)", self.angle_step)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        f.addRow(buttons)

    def settings(self, tolerance: float) -> SnapSettings:
        return SnapSettings(grid_step=self.grid_step.value(), to_grid=self.to_grid.isChecked(),
                            to_centers=self.to_centers.isChecked(), to_edges=self.to_edges.isChecked(),
                            tolerance=tolerance, angle_step=self.angle_step.value())
