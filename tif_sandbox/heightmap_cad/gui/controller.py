"""Qt-side owner of the project: edits, selection, undo/redo, file paths.

Views never mutate the project directly; they call the controller, which
applies the change, records it in :class:`~heightmap_cad.core.History` and
emits signals the views listen to.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Signal

from ..core import Feature, History, Project, SnapSettings
from ..geometry import CrossSectionStructure, Shape
from ..heights import ConstantHeight, RasterHeight, StructureHeight
from ..io import load_project, save_project
from ..io.raster import background_feature, raster_grid_projection, sync_raster_heights

__all__ = ["ProjectController"]


class ProjectController(QObject):
    """Holds the :class:`Project`, the selection and the edit history.

    Signals:
        structure_changed: features added/removed/reordered, project replaced,
            or grid/projection changed. Views rebuild.
        feature_changed(str): parameters of one feature changed.
        selection_changed(object): new selected feature id or ``None``.
        history_changed: undo/redo availability or labels changed.
        message(str): short status text.
    """

    structure_changed = Signal()
    feature_changed = Signal(str)
    selection_changed = Signal(object)
    history_changed = Signal()
    message = Signal(str)

    def __init__(self, project: Project | None = None, parent=None):
        super().__init__(parent)
        self.project = project or Project()
        self.history = History(self.project)
        self.selected_id: str | None = None
        self.snap = SnapSettings()
        self.path: Path | None = None
        self.dirty = False

    # -- selection ---------------------------------------------------------
    @property
    def selected(self) -> Feature | None:
        if self.selected_id is None:
            return None
        try:
            return self.project.get(self.selected_id)
        except KeyError:
            return None

    def select(self, feature_id: str | None) -> None:
        if feature_id == self.selected_id:
            return
        self.selected_id = feature_id
        self.selection_changed.emit(feature_id)

    # -- history ---------------------------------------------------------------
    def commit(self, label: str) -> None:
        """Record the current state (no-op when nothing changed)."""
        if self.history.commit(self.project, label):
            self.dirty = True
            self.history_changed.emit()

    def _restore(self, project: Project) -> None:
        self.project = project
        if self.selected_id is not None and not any(f.id == self.selected_id for f in project.features):
            self.selected_id = None
        self.dirty = True
        self.structure_changed.emit()
        self.selection_changed.emit(self.selected_id)
        self.history_changed.emit()

    def undo(self) -> None:
        if self.history.can_undo:
            label = self.history.undo_label
            self._restore(self.history.undo())
            self.message.emit(f"Undo: {label}")

    def redo(self) -> None:
        if self.history.can_redo:
            label = self.history.redo_label
            self._restore(self.history.redo())
            self.message.emit(f"Redo: {label}")

    # -- feature edits -----------------------------------------------------------
    def add_feature(self, feature: Feature, select: bool = True) -> Feature:
        self.project.add(feature)
        self.commit(f"add {feature.shape.type_label.lower()}")
        self.structure_changed.emit()
        if select:
            self.select(feature.id)
        return feature

    def add_shape(self, shape: Shape, select: bool = True) -> Feature:
        """Add ``shape`` with a default height: its own cross-section for a
        coastal structure, a constant height otherwise."""
        height = StructureHeight() if isinstance(shape, CrossSectionStructure) else ConstantHeight()
        return self.add_feature(Feature(shape, height), select)

    def remove_feature(self, feature_id: str) -> None:
        self.project.remove(feature_id)
        if self.selected_id == feature_id:
            self.selected_id = None
            self.selection_changed.emit(None)
        self.commit("delete feature")
        self.structure_changed.emit()

    def duplicate_feature(self, feature_id: str, offset: float | None = None) -> Feature:
        src = self.project.get(feature_id)
        new = src.copy()
        new.name = f"{src.name} copy"
        step = offset if offset is not None else max(self.snap.grid_step, 1.0)
        new.shape.translate(step, -step)
        idx = self.project.index_of(feature_id)
        self.project.features.insert(idx + 1, new)
        self.commit("duplicate feature")
        self.structure_changed.emit()
        self.select(new.id)
        return new

    def move_feature(self, feature_id: str, delta: int) -> None:
        """Move a feature up/down in the list (the list order only affects display)."""
        feats = self.project.features
        i = self.project.index_of(feature_id)
        j = max(0, min(len(feats) - 1, i + delta))
        if i != j:
            feats.insert(j, feats.pop(i))
            self.commit("reorder features")
            self.structure_changed.emit()

    def edit_feature(self, feature_id: str, fn: Callable[[Feature], None], label: str,
                     commit: bool = True) -> bool:
        """Apply ``fn(feature)``; on a ``ValueError`` restore the previous
        state and report the error. Returns True on success."""
        feature = self.project.get(feature_id)
        backup = feature.copy(new_id=False)
        try:
            fn(feature)
        except (ValueError, KeyError) as exc:
            feature.shape, feature.height = backup.shape, backup.height
            feature.name, feature.visible = backup.name, backup.visible
            self.message.emit(f"Invalid value: {exc}")
            self.feature_changed.emit(feature_id)
            return False
        if commit:
            self.commit(label)
        self.feature_changed.emit(feature_id)
        return True

    def set_project_settings(self, grid=None, projection=None, nodata=None) -> None:
        if grid is not None:
            self.project.grid = grid
        if projection is not None:
            self.project.projection = projection
        if nodata is not None:
            self.project.nodata = float(nodata)
        sync_raster_heights(self.project)  # rasters stay where they are on the Earth
        self.commit("project settings")
        self.structure_changed.emit()

    def background_features(self) -> list[Feature]:
        return [f for f in self.project.features if isinstance(f.height, RasterHeight)]

    def set_background(self, path: str | Path, fit_grid: bool = True) -> Feature:
        """Use the GeoTIFF ``path`` (already checked: stereographic, centred on
        itself) as the background.

        With ``fit_grid`` the project takes the raster's grid and projection
        (other features keep their plane coordinates). The first raster
        feature gets the new file and covers the grid; if there is none, one
        is added at the top of the list.
        """
        grid, projection = raster_grid_projection(path)
        if fit_grid:
            self.project.grid = grid
            self.project.projection = projection
        new = background_feature(path, self.project.grid, self.project.projection)
        existing = self.background_features()
        if existing:
            feature = existing[0]
            feature.height = new.height
            if fit_grid:
                feature.shape = new.shape
            feature.name = new.name
        else:
            feature = new
            self.project.features.insert(0, feature)
        sync_raster_heights(self.project)
        self.commit("background raster")
        self.structure_changed.emit()
        self.select(feature.id)
        self.message.emit(f"Background: {Path(path).name}")
        return feature

    # -- files -----------------------------------------------------------------------
    def new_project(self, project: Project | None = None) -> None:
        self.project = project or Project()
        self.history.reset(self.project)
        self.path = None
        self.dirty = False
        self.selected_id = None
        self.structure_changed.emit()
        self.selection_changed.emit(None)
        self.history_changed.emit()

    def open(self, path: str | Path) -> None:
        project = load_project(path)
        self.new_project(project)
        self.path = Path(path)
        self.message.emit(f"Opened {self.path.name}")

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("No file name given")
        save_project(self.project, target)
        self.path = target
        self.dirty = False
        self.history_changed.emit()
        self.message.emit(f"Saved {target.name}")
        return target
