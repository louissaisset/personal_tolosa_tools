"""Dialog of the mesh-tool export: output folder, sea level, boundary names and the main input.yaml values."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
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
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core import Project
from ..io.meshtool import KEEP_MODES, BoundaryOptions, MeshOptions

__all__ = ["MeshtoolExportDialog"]


def _spin(value, lo, hi, decimals=3, step=1.0, suffix="", special=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    if special:
        s.setSpecialValueText(special)
    return s


class MeshtoolExportDialog(QDialog):
    """Collects the settings of :func:`heightmap_cad.io.export_meshtool_case`.

    The grid and projection are those of the project (change them in *Edit > Grid and projection*).
    After :meth:`exec`, :meth:`settings` returns the keyword arguments of the export.
    """

    def __init__(self, project: Project, default_folder: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export for mesh-tool")
        g = project.grid
        self._pix = max(g.res_x, g.res_y)

        out_box = QGroupBox("Output (one folder: .tif, .shp, input.yaml)")
        of = QFormLayout(out_box)
        self.folder = QLineEdit(default_folder)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.folder)
        row.addWidget(browse)
        holder = QWidget()
        holder.setLayout(row)
        of.addRow("Folder", holder)
        self.name = QLineEdit(Path(default_folder).name if default_folder else "")
        self.name.setPlaceholderText("file name, e.g. my_atoll")
        of.addRow("Case name", self.name)
        self.ssh = _spin(0.0, -1000, 1000, step=0.1, suffix=" m")
        of.addRow("Sea level", self.ssh)
        self.depth = QCheckBox("write the GeoTIFF as positive depths (bathy_z_direction: down)")
        of.addRow(self.depth)

        b_box = QGroupBox("Boundary arcs (names used in the shapefile and in the size laws)")
        bf = QFormLayout(b_box)
        self.open_tag = QLineEdit("obc")
        self.coast_tag = QLineEdit("land")
        self.island_tag = QLineEdit("island")
        self.structure_tag = QLineEdit("structure")
        self.structure_tag.setToolTip("Coast arcs on a sea dike, rubble mound or vertical wall. Empty: same name as the coast")
        for label, w in (("Open boundary", self.open_tag), ("Coast", self.coast_tag),
                         ("Islands", self.island_tag), ("Coastal structures", self.structure_tag)):
            bf.addRow(label, w)
        self.split_sides = QCheckBox("one open boundary per side (obc_west, obc_east, …)")
        self.number_islands = QCheckBox("number the islands (island1, island2, …)")
        bf.addRow(self.split_sides)
        bf.addRow(self.number_islands)
        self.keep = QComboBox()
        self.keep.addItems(KEEP_MODES)
        self.keep.setToolTip("edge: water bodies that touch the raster edge (inland ponds are dropped); "
                             "largest: only the largest; all: everything")
        bf.addRow("Water bodies kept", self.keep)
        self.min_area = _spin(0.0, 0.0, 1e12, decimals=1, step=100, suffix=" m²", special="auto (min size²)")
        self.simplify = _spin(0.0, 0.0, 1e6, decimals=2, step=0.5, suffix=" m", special="auto (half a pixel)")
        self.inset = _spin(0.0, 0.0, 1e8, decimals=1, step=10, suffix=" m")
        bf.addRow("Drop islands smaller than", self.min_area)
        bf.addRow("Simplify the coast within", self.simplify)
        bf.addRow("Inset from the raster edge", self.inset)

        m_box = QGroupBox("input.yaml values (starting points, editable in the file)")
        mf = QFormLayout(m_box)
        self.min_size = _spin(2.0 * self._pix, 1e-3, 1e6, decimals=2, step=1, suffix=" m")
        mf.addRow("Smallest mesh cell", self.min_size)
        self.c_wave = QCheckBox("wave_length")
        self.c_wave.setChecked(True)
        self.c_grad = QCheckBox("bathy_grad")
        self.c_grad.setChecked(True)
        self.c_dt = QCheckBox("min_dt")
        mf.addRow(QLabel("Constraints: distance (always) and"))
        crow = QHBoxLayout()
        crow.setContentsMargins(0, 0, 0, 0)
        for c in (self.c_wave, self.c_grad, self.c_dt):
            crow.addWidget(c)
        cholder = QWidget()
        cholder.setLayout(crow)
        mf.addRow(cholder)
        self.period = _spin(10.0, 0.1, 1e4, decimals=1, suffix=" s")
        self.nb_pts = QSpinBox()
        self.nb_pts.setRange(2, 200)
        self.nb_pts.setValue(10)
        mf.addRow("Shortest wave period", self.period)
        mf.addRow("Points per wavelength", self.nb_pts)

        self.info = QLabel()
        self.info.setWordWrap(True)
        self.error = QLabel()
        self.error.setStyleSheet("color: #d33;")
        self.error.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(out_box)
        lay.addWidget(b_box)
        lay.addWidget(m_box)
        lay.addWidget(self.info)
        lay.addWidget(self.error)
        lay.addWidget(buttons)
        self.min_size.valueChanged.connect(self._update_info)
        self._update_info()

    def _update_info(self):
        g_px = self._pix
        msg = f"Grid and projection are the project's (pixel {g_px:g} m)."
        if self.min_size.value() < 2.0 * g_px - 1e-9:
            msg += f" The smallest cell is below two pixels ({2 * g_px:g} m): the bathymetry cannot support it."
        self.info.setText(msg)

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "Output folder", self.folder.text())
        if path:
            self.folder.setText(path)
            if not self.name.text().strip():
                self.name.setText(Path(path).name)

    def settings(self) -> dict:
        """Keyword arguments for :func:`heightmap_cad.io.export_meshtool_case` (plus ``folder`` and ``name``)."""
        constraints = ["distance"]
        if self.c_wave.isChecked():
            constraints.append("wave_length")
        if self.c_grad.isChecked():
            constraints.append("bathy_grad")
        if self.c_dt.isChecked():
            constraints.append("min_dt")
        boundary = BoundaryOptions(
            open_tag=self.open_tag.text().strip(), coast_tag=self.coast_tag.text().strip(),
            island_tag=self.island_tag.text().strip(), structure_tag=self.structure_tag.text().strip() or None,
            split_open_sides=self.split_sides.isChecked(), number_islands=self.number_islands.isChecked(),
            keep=self.keep.currentText(), min_area=self.min_area.value() or None,
            simplify=self.simplify.value() or None, inset=self.inset.value())
        mesh = MeshOptions(min_size=self.min_size.value(), constraints=tuple(constraints),
                           period_min=self.period.value(), nb_pts=self.nb_pts.value())
        return dict(folder=Path(self.folder.text()).expanduser(), name=self.name.text().strip() or None,
                    ssh=self.ssh.value(), depth=self.depth.isChecked(), boundary=boundary, mesh=mesh)

    def _accept(self):
        if not self.folder.text().strip():
            self.error.setText("Choose an output folder")
            return
        try:
            s = self.settings()
            s["boundary"].validate()
            s["mesh"].validate()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.accept()
