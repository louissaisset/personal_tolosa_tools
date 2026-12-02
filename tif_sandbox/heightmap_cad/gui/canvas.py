"""2D CAD canvas built on pyqtgraph.

* Footprints are drawn as :class:`OutlineItem` (dragging the selected one
  moves it).
* Grips come from :meth:`Shape.control_points` and are pyqtgraph
  ``TargetItem`` handles, so any registered shape is editable with the mouse
  without canvas code specific to it.
* The height preview is an ``ImageItem`` computed by the core composer on a
  coarsened copy of the project grid.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
import shapely
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsRectItem

from ..core import Feature, compose, hillshade, snap_angle, snap_point
from ..geometry import SHAPES, CrossSectionStructure, Polygon
from .controller import ProjectController

__all__ = ["Canvas", "OutlineItem", "TERRAIN_CMAP"]

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

TERRAIN_CMAP = pg.ColorMap(
    [0.0, 0.15, 0.35, 0.6, 0.8, 1.0],
    [(32, 72, 140), (60, 140, 90), (150, 190, 100), (205, 180, 110), (140, 100, 70), (250, 250, 250)],
)
"""Blue-green-tan-brown-white height colormap."""

FEATURE_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
                  "#42d4f4", "#f032e6", "#bfef45", "#469990", "#9a6324"]


def _geometry_path(geom) -> QPainterPath:
    """QPainterPath of a shapely (Multi)Polygon, holes included."""
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    polys = getattr(geom, "geoms", [geom])
    for poly in polys:
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        for ring in [poly.exterior, *poly.interiors]:
            coords = np.asarray(ring.coords)
            path.moveTo(QPointF(*coords[0]))
            for x, y in coords[1:]:
                path.lineTo(QPointF(x, y))
            path.closeSubpath()
    return path


def _crest_path(shape) -> QPainterPath:
    """Crest line of a coastal structure plus short ticks on its seaward side
    (empty for other shapes)."""
    path = QPainterPath()
    if not isinstance(shape, CrossSectionStructure):
        return path
    pts = np.asarray(shape.vertices, dtype=float)
    path.moveTo(QPointF(*pts[0]))
    for x, y in pts[1:]:
        path.lineTo(QPointF(x, y))
    s_min, s_max = shape.section_extent()
    tick = 0.5 * max(s_max, 0.25 * (s_max - s_min), 1e-3)
    n = max(2, min(40, int(shape.length / max(4 * tick, 1e-9))))
    for c in np.linspace(0, shape.length, n + 2)[1:-1]:
        x, y, nx, ny = shape.frame_at(c)
        path.moveTo(QPointF(x, y))
        path.lineTo(QPointF(x + tick * nx, y + tick * ny))
    return path


class OutlineItem(pg.GraphicsObject):
    """Footprint of one feature. Click selects; dragging the selected
    feature moves it (with snapping of its center)."""

    def __init__(self, canvas: "Canvas", feature: Feature, color: str):
        super().__init__()
        self.canvas = canvas
        self.feature_id = feature.id
        self.color = QColor(color)
        self.path = QPainterPath()
        self.crest = QPainterPath()
        self.selected = False
        self.visible_feature = True
        self._drag = None
        self.set_feature(feature)

    def set_feature(self, feature: Feature) -> None:
        self.prepareGeometryChange()
        self.path = _geometry_path(feature.shape.footprint())
        self.crest = _crest_path(feature.shape)
        self.visible_feature = feature.visible
        self.update()

    def set_selected(self, selected: bool) -> None:
        self.selected = selected
        self.setZValue(10 if selected else 0)
        self.update()

    def boundingRect(self) -> QRectF:
        r = self.path.boundingRect()
        m = 0.01 * max(r.width(), r.height(), 1e-6)
        return r.adjusted(-m, -m, m, m)

    def shape(self) -> QPainterPath:
        return self.path

    def paint(self, painter, *args):
        pen = QPen(self.color if not self.selected else QColor("#ffd400"))
        pen.setCosmetic(True)
        pen.setWidthF(3.0 if self.selected else 1.6)
        if not self.visible_feature:
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setColor(QColor("#888888"))
        fill = QColor(self.color)
        fill.setAlpha(45 if self.selected else 18)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill) if self.visible_feature else Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path)
        if not self.crest.isEmpty():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(self.crest)

    # -- mouse -------------------------------------------------------------
    def mouseClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self.canvas.mode == "select":
            ev.accept()
            self.canvas.controller.select(self.feature_id)
        else:
            ev.ignore()

    def mouseDragEvent(self, ev):
        ctl = self.canvas.controller
        if (ev.button() != Qt.MouseButton.LeftButton or self.canvas.mode != "select"
                or ctl.selected_id != self.feature_id):
            ev.ignore()  # lets the view pan
            return
        ev.accept()
        vb = self.canvas.vb
        if ev.isStart():
            start = vb.mapSceneToView(ev.buttonDownScenePos())
            self._drag = (start.x(), start.y(), *ctl.project.get(self.feature_id).shape.center)
            self.canvas.begin_interaction()
        if self._drag is None:
            return
        sx, sy, cx, cy = self._drag
        p = vb.mapSceneToView(ev.scenePos())
        nx, ny = self.canvas.snap_xy(cx + p.x() - sx, cy + p.y() - sy, exclude_id=self.feature_id)
        ctl.edit_feature(self.feature_id, lambda f: f.shape.move_to(nx, ny), "move", commit=False)
        if ev.isFinish():
            self._drag = None
            self.canvas.end_interaction("move feature")


class CanvasViewBox(pg.ViewBox):
    """ViewBox that lets the canvas consume clicks and drags in its modes."""

    def __init__(self, canvas: "Canvas"):
        super().__init__(lockAspect=True)
        self.canvas = canvas

    def mouseClickEvent(self, ev):
        if not self.canvas.on_view_click(ev):
            super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):
        if not self.canvas.on_view_drag(ev):
            super().mouseDragEvent(ev, axis)


class Canvas(pg.PlotWidget):
    """The drawing area.

    Modes: ``"select"``, ``"place"`` (with :attr:`place_type`),
    ``"polygon"`` and ``"polyline"`` (a coastal structure's crest line, with
    :attr:`place_type`).

    Signals:
        cursor_moved(float, float): plane coordinates under the mouse.
        mode_changed(str)
    """

    cursor_moved = Signal(float, float)
    mode_changed = Signal(str)

    snap_tolerance_px = 12
    preview_max_pixels = 700

    def __init__(self, controller: ProjectController, parent=None):
        self.vb = None
        vb = CanvasViewBox(self)
        super().__init__(parent=parent, viewBox=vb)
        self.vb = vb
        self.controller = controller
        self.setBackground("#1e1f22")
        self.showGrid(x=True, y=True, alpha=0.15)
        self.setLabel("bottom", "x (east)", units="m")
        self.setLabel("left", "y (north)", units="m")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.mode = "select"
        self.place_type: str | None = None
        self.show_preview = True
        self.hillshade = True
        self.last_preview: tuple[np.ndarray, object] | None = None

        self.image = pg.ImageItem()
        self.image.setZValue(-100)
        self.addItem(self.image)
        self.colorbar = pg.ColorBarItem(values=(0, 1), colorMap=TERRAIN_CMAP, interactive=False,
                                        colorMapMenu=False, label="height (m)", width=15)
        self.plotItem.layout.addItem(self.colorbar, 2, 5)

        self.extent = QGraphicsRectItem()
        pen = QPen(QColor("#cccccc"))
        pen.setCosmetic(True)
        pen.setStyle(Qt.PenStyle.DashLine)
        self.extent.setPen(pen)
        self.extent.setZValue(-50)
        self.addItem(self.extent)

        self.snap_marker = pg.ScatterPlotItem(size=14, symbol="o", pen=pg.mkPen("#ffd400", width=2),
                                              brush=None)
        self.snap_marker.setZValue(50)
        self.addItem(self.snap_marker)

        self.rubber = QGraphicsRectItem()
        rpen = QPen(QColor("#ffd400"))
        rpen.setCosmetic(True)
        rpen.setStyle(Qt.PenStyle.DashLine)
        self.rubber.setPen(rpen)
        self.rubber.setZValue(40)
        self.rubber.hide()
        self.addItem(self.rubber)
        self._place_start = None

        self.draft = pg.PlotDataItem(pen=pg.mkPen("#ffd400", width=2, style=Qt.PenStyle.DashLine),
                                     symbol="o", symbolSize=7, symbolBrush="#ffd400")
        self.draft.setZValue(45)
        self.addItem(self.draft)
        # Overlays must not swallow clicks meant for the view (e.g. clicking the
        # first vertex to close a polygon). pyqtgraph dispatches clicks to any
        # item with a mouseClickEvent, so ignore them explicitly.
        self.transect = pg.PlotDataItem(pen=pg.mkPen("#00e5ff", width=2, style=Qt.PenStyle.DashLine),
                                        symbol="t1", symbolSize=9, symbolBrush="#00e5ff")
        self.transect.setZValue(55)
        self.addItem(self.transect)
        for item in (self.draft, self.draft.scatter, self.draft.curve, self.snap_marker,
                     self.transect, self.transect.scatter, self.transect.curve):
            item.mouseClickEvent = lambda ev: ev.ignore()
        self.draft_points: list[tuple[float, float]] = []

        self.outlines: dict[str, OutlineItem] = {}
        self.grips: dict[str, pg.TargetItem] = {}
        self._grip_specs = {}
        self._updating_grips = False
        self._dragging_grip: str | None = None
        self._interacting = False

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(60)
        self._preview_timer.timeout.connect(self.update_preview)

        controller.structure_changed.connect(self.rebuild)
        controller.feature_changed.connect(self.on_feature_changed)
        controller.selection_changed.connect(self.on_selection_changed)
        self.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.rebuild()
        self.zoom_to_grid()

    # -- view helpers ------------------------------------------------------------
    def zoom_to_grid(self) -> None:
        xmin, ymin, xmax, ymax = self.controller.project.grid.bounds
        self.vb.setRange(xRange=(xmin, xmax), yRange=(ymin, ymax), padding=0.05)

    def pixel_size(self) -> float:
        px = self.vb.viewPixelSize()
        return max(px[0], px[1]) if px[0] > 0 else 1.0

    def snap_xy(self, x: float, y: float, exclude_id: str | None = None) -> tuple[float, float]:
        """Snap a position using the controller's snap settings; feature
        snapping uses a tolerance of a few screen pixels."""
        ctl = self.controller
        others = [f.shape for f in ctl.project.features if f.id != exclude_id and f.visible]
        settings = replace(ctl.snap, tolerance=self.snap_tolerance_px * self.pixel_size())
        sx, sy, how = snap_point(x, y, settings, others)
        if how in ("center", "edge"):
            self.snap_marker.setData([sx], [sy])
        else:
            self.snap_marker.setData([], [])
        return sx, sy

    # -- rebuild from model --------------------------------------------------------
    def rebuild(self) -> None:
        for item in self.outlines.values():
            self.removeItem(item)
        self.outlines.clear()
        for i, f in enumerate(self.controller.project.features):
            item = OutlineItem(self, f, FEATURE_COLORS[i % len(FEATURE_COLORS)])
            self.addItem(item)
            self.outlines[f.id] = item
        xmin, ymin, xmax, ymax = self.controller.project.grid.bounds
        self.extent.setRect(QRectF(xmin, ymin, xmax - xmin, ymax - ymin))
        self.on_selection_changed(self.controller.selected_id)
        self.schedule_preview()

    def on_feature_changed(self, feature_id: str) -> None:
        item = self.outlines.get(feature_id)
        if item is None:
            return
        feature = self.controller.project.get(feature_id)
        item.set_feature(feature)
        if feature_id == self.controller.selected_id:
            self._sync_grips(feature)
        self.schedule_preview()

    def on_selection_changed(self, feature_id) -> None:
        for fid, item in self.outlines.items():
            item.set_selected(fid == feature_id)
        self._clear_grips()
        feature = self.controller.selected
        if feature is not None:
            self._sync_grips(feature)

    # -- grips -------------------------------------------------------------------------
    def _clear_grips(self) -> None:
        for g in self.grips.values():
            self.removeItem(g)
        self.grips.clear()
        self._grip_specs.clear()

    def _sync_grips(self, feature: Feature) -> None:
        cps = {cp.name: cp for cp in feature.shape.control_points()}
        if set(cps) != set(self.grips) and self._dragging_grip is None:
            self._clear_grips()
            for cp in cps.values():
                style = {"move": ("s", "#ffd400"), "angle": ("o", "#ff7f50")}.get(cp.kind, ("s", "#ffffff"))
                g = pg.TargetItem(pos=(cp.x, cp.y), size=11, symbol=style[0],
                                  pen=pg.mkPen("#000000", width=1), brush=pg.mkBrush(style[1]),
                                  hoverBrush=pg.mkBrush("#00e5ff"), movable=True)
                g.setZValue(60)
                g.setToolTip(cp.name)
                g.sigPositionChanged.connect(lambda item, n=cp.name: self._on_grip_moved(n, item))
                g.sigPositionChangeFinished.connect(lambda item, n=cp.name: self._on_grip_finished(n))
                self.addItem(g)
                self.grips[cp.name] = g
        self._grip_specs = cps
        self._updating_grips = True
        try:
            for name, g in self.grips.items():
                if name != self._dragging_grip and name in cps:
                    g.setPos(cps[name].x, cps[name].y)
        finally:
            self._updating_grips = False

    def _on_grip_moved(self, name: str, item) -> None:
        if self._updating_grips:
            return
        feature = self.controller.selected
        spec = self._grip_specs.get(name)
        if feature is None or spec is None:
            return
        if self._dragging_grip is None:
            self._dragging_grip = name
            self.begin_interaction()
        pos = item.pos()
        x, y = pos.x(), pos.y()
        if spec.kind == "angle" and spec.pivot is not None:
            px, py = spec.pivot
            r = math.hypot(x - px, y - py)
            a = math.radians(snap_angle(math.degrees(math.atan2(y - py, x - px)), self.controller.snap))
            x, y = px + r * math.cos(a), py + r * math.sin(a)
        else:
            x, y = self.snap_xy(x, y, exclude_id=feature.id)
        self.controller.edit_feature(feature.id, lambda f: f.shape.drag_control_point(name, x, y),
                                     f"drag {name}", commit=False)

    def _on_grip_finished(self, name: str) -> None:
        self._dragging_grip = None
        self.end_interaction(f"edit {name.replace('_', ' ')}")
        feature = self.controller.selected
        if feature is not None:
            self._sync_grips(feature)

    def begin_interaction(self) -> None:
        self._interacting = True

    def end_interaction(self, label: str) -> None:
        self._interacting = False
        self.snap_marker.setData([], [])
        self.controller.commit(label)
        self.schedule_preview()

    # -- modes ---------------------------------------------------------------------------
    def set_mode(self, mode: str, place_type: str | None = None) -> None:
        self.mode = mode
        self.place_type = place_type
        self.draft_points.clear()
        self.draft.setData([], [])
        self.rubber.hide()
        self._place_start = None
        self.setCursor(Qt.CursorShape.ArrowCursor if mode == "select" else Qt.CursorShape.CrossCursor)
        self.mode_changed.emit(f"{mode}:{place_type}" if mode in ("place", "polyline") else mode)

    def set_transect(self, segment) -> None:
        """Show the profile transect ``((x0, y0), (x1, y1))``, or hide it (None)."""
        if segment is None:
            self.transect.setData([], [])
        else:
            (x0, y0), (x1, y1) = segment
            self.transect.setData([x0, x1], [y0, y1])

    def _event_xy(self, scene_pos) -> tuple[float, float]:
        p = self.vb.mapSceneToView(scene_pos)
        return p.x(), p.y()

    def _default_place_size(self) -> float:
        g = self.controller.project.grid
        return 0.08 * min(g.ncols * g.res_x, g.nrows * g.res_y)

    def on_view_click(self, ev) -> bool:
        if ev.button() != Qt.MouseButton.LeftButton:
            return False
        if self.mode == "select":
            self.controller.select(None)
            ev.accept()
            return True
        x, y = self.snap_xy(*self._event_xy(ev.scenePos()))
        if self.mode == "place":
            s = self._default_place_size()
            shape = SHAPES.get(self.place_type).from_bbox(x - 1.5 * s, y - s, x + 1.5 * s, y + s)
            shape.move_to(x, y)
            self.controller.add_shape(shape)
            self.set_mode("select")
        elif self.mode == "polyline":
            if ev.double():
                self.finish_polyline()
            else:
                if not self.draft_points or self.draft_points[-1] != (x, y):
                    self.draft_points.append((x, y))
                self._update_draft()
        elif self.mode == "polygon":
            if ev.double():
                self.finish_polygon()
            elif len(self.draft_points) >= 3 and math.hypot(
                    x - self.draft_points[0][0], y - self.draft_points[0][1]) <= self.snap_tolerance_px * self.pixel_size():
                self.finish_polygon()
            else:
                if not self.draft_points or self.draft_points[-1] != (x, y):
                    self.draft_points.append((x, y))
                self._update_draft()
        ev.accept()
        return True

    def on_view_drag(self, ev) -> bool:
        if self.mode != "place" or ev.button() != Qt.MouseButton.LeftButton:
            return False
        ev.accept()
        x, y = self.snap_xy(*self._event_xy(ev.scenePos()))
        if ev.isStart():
            self._place_start = self.snap_xy(*self._event_xy(ev.buttonDownScenePos()))
        if self._place_start is None:
            return True
        x0, y0 = self._place_start
        xmin, xmax = sorted((x0, x))
        ymin, ymax = sorted((y0, y))
        self.rubber.setRect(QRectF(xmin, ymin, xmax - xmin, ymax - ymin))
        self.rubber.show()
        if ev.isFinish():
            self.rubber.hide()
            self._place_start = None
            if (xmax - xmin) > 2 * self.pixel_size() and (ymax - ymin) > 2 * self.pixel_size():
                shape = SHAPES.get(self.place_type).from_bbox(xmin, ymin, xmax, ymax)
                self.controller.add_shape(shape)
            self.set_mode("select")
        return True

    def _update_draft(self, cursor: tuple[float, float] | None = None) -> None:
        pts = list(self.draft_points)
        if cursor is not None and pts:
            pts.append(cursor)
        if pts:
            arr = np.asarray(pts)
            self.draft.setData(arr[:, 0], arr[:, 1])
        else:
            self.draft.setData([], [])

    def finish_polygon(self) -> bool:
        """Close the polygon being drawn and add it as a feature."""
        pts = self.draft_points
        if len(pts) >= 3 and shapely.Polygon(pts).area > 0:
            self.controller.add_shape(Polygon(vertices=[list(p) for p in pts]))
            self.set_mode("select")
            return True
        self.controller.message.emit("A polygon needs at least 3 distinct, non-collinear points")
        return False

    def finish_polyline(self) -> bool:
        """End the crest line being drawn and add the coastal structure."""
        pts = []
        for p in self.draft_points:  # drop repeated clicks (a double-click adds the last point twice)
            if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-9:
                pts.append(p)
        if len(pts) >= 2:
            cls = SHAPES.get(self.place_type)
            self.controller.add_shape(cls(vertices=[list(p) for p in pts]))
            self.set_mode("select")
            return True
        self.controller.message.emit("A crest line needs at least 2 distinct points")
        return False

    def keyPressEvent(self, ev):
        key = ev.key()
        if self.mode == "polygon" and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_polygon()
        elif self.mode == "polyline" and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_polyline()
        elif self.mode in ("polygon", "polyline") and key == Qt.Key.Key_Backspace and self.draft_points:
            self.draft_points.pop()
            self._update_draft()
        elif key == Qt.Key.Key_Escape:
            self.set_mode("select")
        else:
            super().keyPressEvent(ev)
            return
        ev.accept()

    def _on_mouse_moved(self, scene_pos) -> None:
        if not self.plotItem.sceneBoundingRect().contains(scene_pos):
            return
        x, y = self._event_xy(scene_pos)
        self.cursor_moved.emit(x, y)
        if self.mode in ("polygon", "polyline") and self.draft_points:
            self._update_draft(self.snap_xy(x, y))

    # -- preview -------------------------------------------------------------------------
    def schedule_preview(self) -> None:
        self._preview_timer.start()

    def preview_value_at(self, x: float, y: float) -> float | None:
        """Height of the last preview at plane coordinates, or None."""
        if self.last_preview is None:
            return None
        z, grid = self.last_preview
        col = math.floor((x - grid.west) / grid.res_x)
        row = math.floor((grid.north - y) / grid.res_y)
        if 0 <= row < z.shape[0] and 0 <= col < z.shape[1] and np.isfinite(z[row, col]):
            return float(z[row, col])
        return None

    def update_preview(self) -> None:
        project = self.controller.project
        if not self.show_preview:
            self.image.clear()
            self.last_preview = None
            return
        grid = project.grid.coarsened(self.preview_max_pixels)
        z = compose(project.features, grid, nodata=np.nan, dtype=np.float64)
        self.last_preview = (z, grid)
        finite = np.isfinite(z)
        if not finite.any():
            self.image.clear()
            return
        zmin, zmax = float(z[finite].min()), float(z[finite].max())
        if zmax - zmin < 1e-9:
            zmin, zmax = zmin - 1.0, zmax + 1.0
        norm = np.where(finite, (z - zmin) / (zmax - zmin), 0.0)
        rgba = TERRAIN_CMAP.map(norm.ravel(), mode="byte").reshape(z.shape + (4,)).astype(np.float32)
        if self.hillshade:
            shade = hillshade(z, grid.res_x, grid.res_y, z_factor=1.0)
            shade = np.nan_to_num(shade, nan=1.0)
            rgba[..., :3] *= (0.45 + 0.75 * shade)[..., None]
        rgba = np.clip(rgba, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.where(finite, 255, 0)
        self.image.setImage(rgba[::-1], autoLevels=False)  # row 0 is north
        xmin, ymin, xmax, ymax = grid.bounds
        self.image.setRect(QRectF(xmin, ymin, xmax - xmin, ymax - ymin))
        self.colorbar.setLevels((zmin, zmax))
