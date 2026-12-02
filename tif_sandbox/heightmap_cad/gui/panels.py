"""Dock panels: shape palette, feature list, property editor."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..geometry import SHAPES
from ..heights import HEIGHTS, RasterHeight
from .controller import ProjectController
from .forms import ParamForm, TypedEditor
from . import raster_dialogs

__all__ = ["Palette", "FeatureList", "PropertyPanel"]


class Palette(QWidget):
    """One checkable button per registered shape (place with the mouse) plus
    polygon drawing. Emits ``place_requested(type_name)`` or
    ``polygon_requested()``."""

    place_requested = Signal(str)
    polygon_requested = Signal()
    polyline_requested = Signal(str)
    select_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QGridLayout(self)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QToolButton] = {}

        def add(key, text, tip, row, col):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b, row, col)
            return b

        sel = add("select", "Select", "Select and edit (Esc)", 0, 0)
        sel.setChecked(True)
        sel.clicked.connect(self.select_requested)
        poly = add("polygon", "Draw polygon", "Click vertices; double-click, Enter or click the first point to close; "
                   "Backspace removes the last point", 0, 1)
        poly.clicked.connect(self.polygon_requested)
        i = 2
        structures = []
        for name, cls in SHAPES.items():
            if name == "polygon":
                continue
            if getattr(cls, "draw_mode", "place") == "polyline":
                structures.append((name, cls))
                continue
            b = add(name, cls.type_label, f"Place a {cls.type_label.lower()}: click, or drag a box", i // 2, i % 2)
            b.clicked.connect(lambda _=False, n=name: self.place_requested.emit(n))
            i += 1
        row = (i + 1) // 2
        if structures:
            title = QLabel("Coastal structures")
            title.setStyleSheet("font-weight: bold; margin-top: 8px;")
            lay.addWidget(title, row, 0, 1, 2)
            hint = QLabel("Draw the crest line (seaward crest edge); the sea is on the left of the drawing "
                          "direction (see 'seaward side').")
            hint.setWordWrap(True)
            hint.setStyleSheet("color: gray;")
            lay.addWidget(hint, row + 1, 0, 1, 2)
            row += 2
            for j, (name, cls) in enumerate(structures):
                doc = (cls.__doc__ or "").strip().splitlines()[0]
                b = add(name, cls.type_label, f"{doc}\nClick the crest line's vertices; double-click or Enter "
                        "to finish", row + j // 2, j % 2)
                b.clicked.connect(lambda _=False, n=name: self.polyline_requested.emit(n))
            row += (len(structures) + 1) // 2
        lay.setRowStretch(row + 1, 1)  # keep buttons packed at the top

    def set_mode(self, mode: str) -> None:
        key = mode.split(":", 1)[1] if ":" in mode else mode
        if key in self.buttons:
            self.buttons[key].setChecked(True)


class FeatureList(QWidget):
    """Feature list with visibility checkboxes and list actions."""

    def __init__(self, controller: ProjectController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._current_changed)
        self.list.itemChanged.connect(self._item_changed)
        buttons = QHBoxLayout()
        for text, tip, slot in (
            ("Duplicate", "Duplicate the selected feature (Ctrl+D)", self._duplicate),
            ("Delete", "Delete the selected feature (Del)", self._delete),
            ("▲", "Move up in the list", lambda: self._move(-1)),
            ("▼", "Move down in the list", lambda: self._move(1)),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        lay = QVBoxLayout(self)
        lay.addWidget(self.list)
        lay.addLayout(buttons)
        hint = QLabel("Overlaps keep the highest value; list order does not matter.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray;")
        lay.addWidget(hint)
        self._loading = False
        controller.structure_changed.connect(self.rebuild)
        controller.feature_changed.connect(self._refresh_item)
        controller.selection_changed.connect(self._select)
        self.rebuild()

    def rebuild(self):
        self._loading = True
        self.list.clear()
        for f in self.controller.project.features:
            item = QListWidgetItem(f.name)
            item.setData(Qt.ItemDataRole.UserRole, f.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if f.visible else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self._loading = False
        self._select(self.controller.selected_id)

    def _find(self, feature_id):
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == feature_id:
                return self.list.item(i)
        return None

    def _refresh_item(self, feature_id):
        item = self._find(feature_id)
        if item is None:
            return
        f = self.controller.project.get(feature_id)
        self._loading = True
        item.setText(f.name)
        item.setCheckState(Qt.CheckState.Checked if f.visible else Qt.CheckState.Unchecked)
        self._loading = False

    def _select(self, feature_id):
        self._loading = True
        item = self._find(feature_id)
        self.list.setCurrentItem(item) if item else self.list.clearSelection()
        if item is None:
            self.list.setCurrentRow(-1)
        self._loading = False

    def _current_changed(self, current, _previous):
        if not self._loading:
            self.controller.select(current.data(Qt.ItemDataRole.UserRole) if current else None)

    def _item_changed(self, item):
        if self._loading:
            return
        visible = item.checkState() == Qt.CheckState.Checked
        fid = item.data(Qt.ItemDataRole.UserRole)
        self.controller.edit_feature(fid, lambda f: setattr(f, "visible", visible),
                                     "show feature" if visible else "hide feature")

    def _duplicate(self):
        if self.controller.selected_id:
            self.controller.duplicate_feature(self.controller.selected_id)

    def _delete(self):
        if self.controller.selected_id:
            self.controller.remove_feature(self.controller.selected_id)

    def _move(self, delta):
        if self.controller.selected_id:
            self.controller.move_feature(self.controller.selected_id, delta)


class PropertyPanel(QScrollArea):
    """Name, shape parameters and height definition of the selected feature."""

    def __init__(self, controller: ProjectController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setWidgetResizable(True)
        self.feature_id: str | None = None
        self.shape_form: ParamForm | None = None
        self.height_editor: TypedEditor | None = None
        self._empty()
        controller.selection_changed.connect(self._rebuild)
        controller.structure_changed.connect(lambda: self._rebuild(controller.selected_id, force=True))
        controller.feature_changed.connect(self._refresh)

    def _empty(self):
        w = QLabel("No feature selected.\n\nPick a shape in the palette and click or drag on the canvas, "
                   "use Insert to add one numerically, or draw a polygon.")
        w.setWordWrap(True)
        w.setAlignment(Qt.AlignmentFlag.AlignTop)
        w.setContentsMargins(8, 8, 8, 8)
        self.setWidget(w)
        self.shape_form = None
        self.height_editor = None

    def _rebuild(self, feature_id, force: bool = False):
        if feature_id == self.feature_id and not force and self.shape_form is not None:
            return
        self.feature_id = feature_id
        feature = self.controller.selected
        if feature is None:
            self.feature_id = None
            self._empty()
            return
        root = QWidget()
        lay = QVBoxLayout(root)

        head = QFormLayout()
        self.name_edit = QLineEdit(feature.name)
        self.name_edit.editingFinished.connect(self._rename)
        head.addRow("Name", self.name_edit)
        self.visible_box = QCheckBox("Visible (included in preview and export)")
        self.visible_box.setChecked(feature.visible)
        self.visible_box.toggled.connect(self._set_visible)
        head.addRow(self.visible_box)
        lay.addLayout(head)

        shape_box = QGroupBox(f"Shape: {feature.shape.type_label}")
        sl = QVBoxLayout(shape_box)
        self.shape_form = ParamForm(feature.shape)
        self.shape_form.edited.connect(self._shape_edited)
        sl.addWidget(self.shape_form)
        lay.addWidget(shape_box)

        height_box = QGroupBox("Height")
        hl = QVBoxLayout(height_box)
        self.height_editor = TypedEditor(HEIGHTS, feature.height)
        self.height_editor.changed.connect(self._height_changed)
        hl.addWidget(self.height_editor)
        lay.addWidget(height_box)
        lay.addStretch(1)
        self.setWidget(root)

    def _refresh(self, feature_id):
        if feature_id != self.feature_id or self.shape_form is None:
            return
        f = self.controller.project.get(feature_id)
        self.shape_form.refresh(f.shape)
        self.height_editor.set_object(f.height)
        if self.name_edit.text() != f.name:
            self.name_edit.setText(f.name)
        self.visible_box.blockSignals(True)
        self.visible_box.setChecked(f.visible)
        self.visible_box.blockSignals(False)

    def _shape_edited(self, name, value):
        self.controller.edit_feature(self.feature_id, lambda f: f.shape.update(**{name: value}),
                                     f"set {name.replace('_', ' ')}")

    def _height_changed(self, height):
        if isinstance(height, RasterHeight):
            old = self.controller.project.get(self.feature_id).height
            if height.source and height.source != getattr(old, "source", None):
                path = raster_dialogs.usable_raster(self, height.source)
                if path is None:  # cancelled: show the previous file again
                    self.height_editor.set_object(old)
                    return
                height.update(source=path)
                self.controller.message.emit("Background file changed. Use File > Background GeoTIFF… "
                                             "to fit the grid and projection to it.")
            p = self.controller.project.projection
            height.update(lon_0=p.lon_0, lat_0=p.lat_0)
        self.controller.edit_feature(self.feature_id, lambda f: setattr(f, "height", height), "edit height")

    def _rename(self):
        text = self.name_edit.text().strip()
        if self.feature_id and text:
            self.controller.edit_feature(self.feature_id, lambda f: setattr(f, "name", text), "rename feature")

    def _set_visible(self, visible):
        self.controller.edit_feature(self.feature_id, lambda f: setattr(f, "visible", visible),
                                     "show feature" if visible else "hide feature")
