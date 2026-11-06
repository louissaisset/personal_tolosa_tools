"""Property forms generated from :class:`~heightmap_cad.registry.ParamSpec`.

No widget here knows about a particular shape or height type: forms are
built from the parameter specs, so registered plugins get editors for free.
"""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..registry import Parametric, ParamSpec, Registry

__all__ = ["ParamForm", "TypedEditor", "PointsTable", "PathEdit"]

_BIG = 1e9


class PointsTable(QWidget):
    """Editable ``x, y`` table for vertex lists. ``closed`` (a polygon) adds
    vertices on the closing edge; an open line (a structure's crest line) is
    extended beyond its last vertex."""

    edited = Signal(list)

    def __init__(self, parent=None, closed: bool = True):
        super().__init__(parent)
        self.closed = closed
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["x (m)", "y (m)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(140)
        self.table.itemChanged.connect(self._on_item_changed)
        add = QPushButton("Add vertex")
        rem = QPushButton("Remove selected")
        add.clicked.connect(self._add_row)
        rem.clicked.connect(self._remove_rows)
        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(rem)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table)
        lay.addLayout(buttons)
        self._loading = False

    def set_points(self, points: list) -> None:
        self._loading = True
        self.table.setRowCount(len(points))
        for i, (x, y) in enumerate(points):
            self.table.setItem(i, 0, QTableWidgetItem(f"{x:.3f}"))
            self.table.setItem(i, 1, QTableWidgetItem(f"{y:.3f}"))
        self._loading = False

    def points(self) -> list:
        pts = []
        for i in range(self.table.rowCount()):
            pts.append([float(self.table.item(i, 0).text()), float(self.table.item(i, 1).text())])
        return pts

    def _emit(self):
        try:
            self.edited.emit(self.points())
        except (ValueError, AttributeError):
            pass  # incomplete or non-numeric cell; wait for a valid edit

    def _on_item_changed(self, _item):
        if not self._loading:
            self._emit()

    def _add_row(self):
        pts = self.points()
        if len(pts) >= 2 and not self.closed:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            new = [x1 + 0.5 * (x1 - x0), y1 + 0.5 * (y1 - y0)]  # extend the line by half its last segment
        elif len(pts) >= 2:
            (x0, y0), (x1, y1) = pts[-1], pts[0]
            new = [(x0 + x1) / 2, (y0 + y1) / 2]  # midpoint of the closing edge
        else:
            new = [0.0, 0.0]
        self.set_points(pts + [new])
        self._emit()

    def _remove_rows(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        pts = self.points()
        for r in rows:
            del pts[r]
        self.set_points(pts)
        self._emit()


class PathEdit(QWidget):
    """File path: a line edit plus a Browse button. Emits ``edited(str)``
    when the text is committed (Enter or focus change) or a file is chosen."""

    edited = Signal(str)

    def __init__(self, file_filter: str = "", parent=None):
        super().__init__(parent)
        self.file_filter = file_filter or "All files (*)"
        self.line = QLineEdit()
        self.line.setPlaceholderText("no file")
        self.button = QPushButton("Browse…")
        self.button.clicked.connect(self._browse)
        self.line.editingFinished.connect(self._commit)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.line, 1)
        lay.addWidget(self.button)
        self._value = ""

    def text(self) -> str:
        return self.line.text()

    def set_text(self, value: str) -> None:
        self._value = value
        self.line.setText(value)
        self.line.setCursorPosition(len(value))

    def _commit(self):
        text = self.line.text().strip()
        if text != self._value:
            self._value = text
            self.edited.emit(text)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a file", self.line.text(), self.file_filter)
        if path:
            self.line.setText(path)
            self._commit()


class ParamForm(QWidget):
    """Form with one editor per parameter of a :class:`Parametric` object.

    Emits ``edited(name, value)`` when the user commits a value (Enter, focus
    change, arrows, checkbox, combo). Call :meth:`refresh` to show new values
    without emitting.
    """

    edited = Signal(str, object)

    def __init__(self, obj: Parametric, parent=None):
        super().__init__(parent)
        self.obj_type = type(obj)
        self.widgets: dict[str, QWidget] = {}
        self.specs: dict[str, ParamSpec] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        layouts: dict[str, QFormLayout] = {}
        for spec in obj.param_specs():
            self.specs[spec.name] = spec
            if spec.group not in layouts:
                if spec.group:
                    box = QGroupBox(spec.group)
                    layouts[spec.group] = QFormLayout(box)
                    outer.addWidget(box)
                else:
                    layouts[""] = QFormLayout()
                    outer.addLayout(layouts[""])
            w = self._make_widget(spec, getattr(obj, spec.name))
            if spec.doc:
                w.setToolTip(spec.doc)
            self.widgets[spec.name] = w
            label = spec.label + (f" ({spec.unit})" if spec.unit and spec.kind == "points" else "")
            if spec.kind in ("points", "nested"):
                layouts[spec.group].addRow(QLabel(label))
                layouts[spec.group].addRow(w)
            else:
                layouts[spec.group].addRow(label, w)
        self.refresh(obj)

    def _make_widget(self, spec: ParamSpec, value: Any) -> QWidget:
        kind = spec.kind
        if kind in ("float", "angle"):
            w = QDoubleSpinBox()
            w.setDecimals(spec.decimals)
            w.setRange(spec.minimum if spec.minimum is not None else -_BIG,
                       spec.maximum if spec.maximum is not None else _BIG)
            w.setSingleStep(spec.step or (5.0 if kind == "angle" else 1.0))
            if spec.unit:
                w.setSuffix(" °" if spec.unit == "deg" else f" {spec.unit}")
            w.setKeyboardTracking(False)
            w.setStepType(QAbstractSpinBox.StepType.DefaultStepType)
            w.valueChanged.connect(lambda v, n=spec.name: self.edited.emit(n, float(v)))
            return w
        if kind == "int":
            w = QSpinBox()
            w.setRange(int(spec.minimum) if spec.minimum is not None else -2**31,
                       int(spec.maximum) if spec.maximum is not None else 2**31 - 1)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda v, n=spec.name: self.edited.emit(n, int(v)))
            return w
        if kind == "bool":
            w = QCheckBox()
            w.toggled.connect(lambda v, n=spec.name: self.edited.emit(n, bool(v)))
            return w
        if kind == "choice":
            w = QComboBox()
            w.addItems([str(c) for c in spec.choices])
            w.currentIndexChanged.connect(lambda i, n=spec.name, c=spec.choices: self.edited.emit(n, c[i]))
            return w
        if kind == "points":
            w = PointsTable(closed=getattr(self.obj_type, "draw_mode", "place") != "polyline")
            w.edited.connect(lambda pts, n=spec.name: self.edited.emit(n, pts))
            return w
        if kind == "nested":
            w = TypedEditor(spec.family, value)
            w.changed.connect(lambda obj, n=spec.name: self.edited.emit(n, obj))
            return w
        if kind == "path":
            w = PathEdit(spec.file_filter)
            w.edited.connect(lambda text, n=spec.name: self.edited.emit(n, text))
            return w
        raise ValueError(f"No editor for parameter kind {kind!r}")

    def refresh(self, obj: Parametric) -> None:
        """Show ``obj``'s values without emitting ``edited``."""
        for name, w in self.widgets.items():
            value = getattr(obj, name)
            w.blockSignals(True)
            try:
                kind = self.specs[name].kind
                if kind in ("float", "angle"):
                    if math.isfinite(value) and abs(w.value() - value) > 10 ** -(w.decimals() + 1):
                        w.setValue(value)
                elif kind == "int":
                    w.setValue(int(value))
                elif kind == "bool":
                    w.setChecked(bool(value))
                elif kind == "choice":
                    w.setCurrentIndex(list(self.specs[name].choices).index(value))
                elif kind == "points":
                    if w.points() != value:
                        w.set_points(value)
                elif kind == "nested":
                    w.set_object(value)
                elif kind == "path":
                    if w.text() != value:
                        w.set_text(value)
            finally:
                w.blockSignals(False)


class TypedEditor(QWidget):
    """Type selector (combo of a registry) plus the :class:`ParamForm` of the
    current object. Emits ``changed(new_object)``; the object passed in is
    never mutated."""

    changed = Signal(object)

    def __init__(self, registry: Registry, obj: Parametric, parent=None):
        super().__init__(parent)
        self.registry = registry
        self.obj = obj.copy()
        self.combo = QComboBox()
        for name, cls in registry.items():
            self.combo.addItem(cls.type_label or name, name)
        self.combo.currentIndexChanged.connect(self._type_changed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.combo)
        self.form: ParamForm | None = None
        self._build_form()

    def _build_form(self):
        if self.form is not None:
            self.layout().removeWidget(self.form)
            self.form.deleteLater()
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(self.registry.names().index(self.obj.type_name))
        self.combo.blockSignals(False)
        self.form = ParamForm(self.obj)
        self.form.edited.connect(self._param_edited)
        self.layout().addWidget(self.form)

    def set_object(self, obj: Parametric) -> None:
        """Show ``obj`` (rebuilding the form only if its type changed)."""
        same_type = type(obj) is type(self.obj)
        self.obj = obj.copy()
        if same_type:
            self.form.refresh(self.obj)
        else:
            self._build_form()

    def _type_changed(self, index: int):
        name = self.combo.itemData(index)
        cls = self.registry.get(name)
        # keep parameters the two types share (e.g. base/amplitude/profile)
        shared = {k: v for k, v in self.obj.params().items() if k in {s.name for s in cls.param_specs()}}
        try:
            new = cls(**shared)
        except (ValueError, TypeError):
            new = cls()
        self.obj = new
        self._build_form()
        self.changed.emit(self.obj.copy())

    def _param_edited(self, name: str, value):
        candidate = self.obj.copy()
        try:
            candidate.update(**{name: value})
        except (ValueError, KeyError):
            self.form.refresh(self.obj)
            return
        self.obj = candidate
        self.changed.emit(self.obj.copy())
