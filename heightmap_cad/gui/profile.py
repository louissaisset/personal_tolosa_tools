"""Cross-section view of the selected coastal structure.

Shows, along a transect normal to the crest line at a chosen chainage:

* the structure's own section (filled down to its base level), with its
  labelled breakpoints;
* the bed: every other visible feature, combined by maximum;
* the result: what the composed map holds (bed and structure, maximum);
* still water level (z = 0).

The transect is also drawn on the canvas (``transect_changed``). Parameters
are edited in the Properties panel; the view follows every change.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ..core import compose_points
from ..geometry import CrossSectionStructure
from .controller import ProjectController

__all__ = ["ProfilePanel"]

_SLIDER_STEPS = 1000


class ProfilePanel(QWidget):
    """Profile dock. Signal ``transect_changed(object)``: the transect
    ``((x0, y0), (x1, y1))`` in plane coordinates, or ``None``."""

    transect_changed = Signal(object)
    n_samples = 801

    def __init__(self, controller: ProjectController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self._chainage: dict[str, float] = {}  # remembered per feature
        self.feature_id: str | None = None

        self.title = QLabel()
        self.title.setStyleSheet("font-weight: bold;")
        self.chainage = QDoubleSpinBox()
        self.chainage.setDecimals(1)
        self.chainage.setSuffix(" m")
        self.chainage.setKeyboardTracking(False)
        self.chainage.setToolTip("Distance along the crest line from its first vertex")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, _SLIDER_STEPS)
        self.slider.setToolTip("Move the transect along the crest line")
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(QLabel("Chainage"))
        top.addWidget(self.chainage)
        top.addWidget(self.slider, 1)

        self.plot = pg.PlotWidget()
        self.plot.setBackground("#1e1f22")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setLabel("bottom", "offset from the crest line s (m), seaward →")
        self.plot.setLabel("left", "elevation (m)")
        self.plot.addLegend(offset=(-10, 10))  # top right
        self.fill = pg.PlotDataItem(pen=None, brush=pg.mkBrush(230, 150, 60, 70))
        self.section_curve = pg.PlotDataItem(pen=pg.mkPen("#f0a040", width=2), name="structure section",
                                             symbol="o", symbolSize=5, symbolBrush="#f0a040", symbolPen=None)
        self.bed_curve = pg.PlotDataItem(pen=pg.mkPen("#b08060", width=2, style=Qt.PenStyle.DashLine),
                                         name="bed (other features)", connect="finite")
        self.result_curve = pg.PlotDataItem(pen=pg.mkPen("#ffffff", width=1.5), name="result (maximum)",
                                            connect="finite")
        for item in (self.fill, self.section_curve, self.bed_curve, self.result_curve):
            self.plot.addItem(item)
        self.swl = pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("#4aa3ff", width=1, style=Qt.PenStyle.DotLine),
                                   label="SWL 0 m", labelOpts={"position": 0.02, "color": "#4aa3ff"})
        self.plot.addItem(self.swl)
        self.crest_line = pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#888888", width=1,
                                                                          style=Qt.PenStyle.DotLine))
        self.plot.addItem(self.crest_line)
        self.labels: list[pg.TextItem] = []
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: gray;")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(top)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.info)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self.refresh)
        self.chainage.valueChanged.connect(self._chainage_edited)
        self.slider.valueChanged.connect(self._slider_moved)
        controller.selection_changed.connect(lambda _: self.schedule())
        controller.feature_changed.connect(lambda _: self.schedule())
        controller.structure_changed.connect(self.schedule)
        self.refresh()

    # -- state -------------------------------------------------------------------
    def schedule(self) -> None:
        self._timer.start()

    def structure(self):
        f = self.controller.selected
        if f is not None and isinstance(f.shape, CrossSectionStructure):
            return f
        return None

    def set_chainage(self, value: float) -> None:
        f = self.structure()
        if f is None:
            return
        self._chainage[f.id] = float(value)
        self.refresh()

    def _chainage_edited(self, value: float) -> None:
        self.set_chainage(value)

    def _slider_moved(self, step: int) -> None:
        f = self.structure()
        if f is not None:
            self.set_chainage(f.shape.length * step / _SLIDER_STEPS)

    # -- drawing -----------------------------------------------------------------
    def _clear(self, message: str) -> None:
        for item in (self.fill, self.section_curve, self.bed_curve, self.result_curve):
            item.setData([], [])
        for t in self.labels:
            self.plot.removeItem(t)
        self.labels.clear()
        self.title.setText(message)
        self.info.setText("")
        for w in (self.chainage, self.slider):
            w.setEnabled(False)
        self.transect_changed.emit(None)

    def refresh(self) -> None:
        f = self.structure()
        if f is None:
            self.feature_id = None
            self._clear("Select a coastal structure (sea dike, rubble mound or vertical wall) to see its "
                        "cross-section.")
            return
        sh = f.shape
        length = sh.length
        c = min(max(self._chainage.get(f.id, length / 2), 0.0), length)
        self._chainage[f.id] = c
        self.feature_id = f.id
        for w in (self.chainage, self.slider):
            w.setEnabled(True)
            w.blockSignals(True)
        self.chainage.setRange(0.0, length)
        self.chainage.setValue(c)
        self.slider.setValue(int(round(_SLIDER_STEPS * c / length)) if length > 0 else 0)
        for w in (self.chainage, self.slider):
            w.blockSignals(False)

        x0, y0, nx, ny = sh.frame_at(c)
        ss, zz = sh.section_arrays()
        span = ss[-1] - ss[0]
        margin = max(0.3 * span, 10.0)
        s = np.linspace(ss[0] - margin, ss[-1] + margin, self.n_samples)
        px, py = x0 + s * nx, y0 + s * ny
        features = self.controller.project.features
        others = [g for g in features if g.id != f.id]
        bed = compose_points(others, px, py, nodata=np.nan)
        result = compose_points(features, px, py, nodata=np.nan)

        self.fill.setData(ss, zz, fillLevel=float(sh.base_z))
        self.section_curve.setData(ss, zz)
        self.bed_curve.setData(s, bed)
        self.result_curve.setData(s, result)
        for t in self.labels:
            self.plot.removeItem(t)
        self.labels.clear()
        zs = [zz.min(), zz.max(), 0.0] + [float(np.nanmin(a)) for a in (bed, result) if np.isfinite(a).any()] \
            + [float(np.nanmax(a)) for a in (bed, result) if np.isfinite(a).any()]
        zlo, zhi = min(zs), max(zs)
        zr = max(zhi - zlo, 1.0)
        self.plot.setXRange(float(s[0]), float(s[-1]), padding=0.0)
        self.plot.setYRange(zlo - 0.45 * zr, zhi + 0.5 * zr, padding=0.0)
        self._place_labels(sh.section(), float(s[-1] - s[0]), zr, 0.5 * (zz.min() + zz.max()))

        self.title.setText(f"{f.name} — {sh.type_label}, transect at {c:.1f} of {length:.1f} m")
        self.transect_changed.emit(((float(px[0]), float(py[0])), (float(px[-1]), float(py[-1]))))
        self.info.setText(self._resolution_note(sh))

    def _place_labels(self, section, xspan: float, zspan: float, zmid: float) -> None:
        """Labelled breakpoints: above high points, below low ones; a label too
        close to one already placed is left out (its point keeps its marker)."""
        placed: list[tuple[float, float, bool]] = []

        def rank(item):  # freeboard levels first, then crest, berm and toe, bases last
            label = item[2]
            return (0 if ("Rc" in label or "Ac" in label) else 2 if label == "base" else 1)

        for si, zi, label in sorted((p for p in section if p[2]), key=rank):
            def free(side):
                return not any(a == side and abs(si - x) < 0.07 * xspan and abs(zi - z) < 0.3 * zspan
                               for x, z, a in placed)

            above = zi >= zmid
            if not free(above):
                above = not above  # try the other side of the point
                if not free(above):
                    continue
            t = pg.TextItem(f"{label}\n{zi:.2f} m", color="#f0d0a0", anchor=(0.5, 1.05 if above else -0.05))
            t.setPos(si, zi)
            self.plot.addItem(t)
            self.labels.append(t)
            placed.append((si, zi, above))

    def _resolution_note(self, sh) -> str:
        g = self.controller.project.grid
        res = max(g.res_x, g.res_y)
        width = getattr(sh, "crest_width", None)
        text = (f"Sea on the {sh.seaward} of the crest line. Grid {res:g} m/px: pixels are sampled at their "
                f"centres, so parts narrower than about one pixel may not appear in the map.")
        if width is not None and width < 2 * res:
            text += f" The crest ({width:g} m) is narrower than two pixels: refine the grid to resolve it."
        return text
