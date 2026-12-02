"""Project save/load as JSON."""

from __future__ import annotations

import json
from pathlib import Path

from ..core.project import Project

__all__ = ["save_project", "load_project"]


def save_project(project: Project, path: str | Path) -> Path:
    """Write ``project`` (shapes, heights, grid, projection, nodata) as JSON.

    The file is written to a temporary sibling first and then renamed, so a
    failed save never leaves a truncated project behind.
    """
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(project.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_project(path: str | Path) -> Project:
    """Read a project written by :func:`save_project`.

    A file parameter (a background GeoTIFF, say) whose stored path does not
    exist is looked for under the same name next to the JSON file, so a
    project and its rasters can be moved together.
    """
    path = Path(path)
    project = Project.from_dict(json.loads(path.read_text(encoding="utf-8")))
    for feature in project.features:
        for obj in (feature.shape, feature.height):
            _relocate_paths(obj, path.parent)
    return project


def _relocate_paths(obj, folder: Path) -> None:
    for spec in obj.param_specs():
        value = getattr(obj, spec.name)
        if spec.kind == "nested":
            _relocate_paths(value, folder)
        elif spec.kind == "path" and value and not Path(value).exists():
            candidate = folder / Path(value.replace("\\", "/")).name
            if candidate.is_file():
                obj.update(**{spec.name: str(candidate.resolve())})
