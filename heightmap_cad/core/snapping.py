"""Snapping of points and angles, independent of any GUI."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from shapely import Point
from shapely.ops import nearest_points

from ..geometry import Shape

__all__ = ["SnapSettings", "snap_point", "snap_angle"]


@dataclass
class SnapSettings:
    """Snapping options.

    Attributes:
        grid_step: Grid spacing (m); positions snap to multiples of it.
        to_grid: Enable grid snapping.
        to_centers: Snap to other shapes' centers when within ``tolerance``.
        to_edges: Snap to other shapes' outlines when within ``tolerance``.
        tolerance: Feature-snap capture distance (m).
        angle_step: Angle snapping step (deg); 0 disables it.
    """

    grid_step: float = 10.0
    to_grid: bool = True
    to_centers: bool = True
    to_edges: bool = False
    tolerance: float = 10.0
    angle_step: float = 5.0


def snap_point(x: float, y: float, settings: SnapSettings,
               others: Iterable[Shape] = ()) -> tuple[float, float, str]:
    """Snap ``(x, y)``. Returns ``(x, y, how)`` with ``how`` one of
    ``"center"``, ``"edge"``, ``"grid"`` or ``""``.

    Feature snaps win over the grid when within tolerance; centers win over
    edges.
    """
    best = None  # (distance, x, y, how)
    if settings.to_centers or settings.to_edges:
        p = Point(x, y)
        for shape in others:
            if settings.to_centers:
                cx, cy = shape.center
                d = math.hypot(cx - x, cy - y)
                if d <= settings.tolerance and (best is None or best[3] != "center" or d < best[0]):
                    best = (d, cx, cy, "center")
            if settings.to_edges and (best is None or best[3] != "center"):
                fp = shape.footprint()
                if fp.is_empty:
                    continue
                q = nearest_points(fp.boundary, p)[0]
                d = q.distance(p)
                if d <= settings.tolerance and (best is None or d < best[0]):
                    best = (d, q.x, q.y, "edge")
    if best is not None:
        return best[1], best[2], best[3]
    if settings.to_grid and settings.grid_step > 0:
        s = settings.grid_step
        return round(x / s) * s, round(y / s) * s, "grid"
    return x, y, ""


def snap_angle(angle_deg: float, settings: SnapSettings) -> float:
    """Round an angle to ``settings.angle_step`` (no-op when the step is 0)."""
    if settings.angle_step > 0:
        return round(angle_deg / settings.angle_step) * settings.angle_step
    return angle_deg
