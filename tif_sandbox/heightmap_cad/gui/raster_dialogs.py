"""Editor side of background rasters: the coordinate-system check with its
proposal of a projected copy, shared by the property form and the File menu."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QMessageBox

from ..io.raster import make_projected_copy, raster_crs_status

__all__ = ["usable_raster", "ask"]


def ask(parent, title: str, text: str, accept: str, reject: str = "Cancel") -> bool:
    """Modal question with two buttons; True when ``accept`` is chosen.
    (Module-level so tests can replace it.)"""
    box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=parent)
    yes = box.addButton(accept, QMessageBox.ButtonRole.AcceptRole)
    box.addButton(reject, QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(yes)
    box.exec()
    return box.clickedButton() is yes


def usable_raster(parent, path: str | Path) -> str | None:
    """The path to use for a background raster, or ``None`` if cancelled.

    A raster that is not in the stereographic projection centred on itself
    triggers the warning with the proposal of a projected copy. A copy that
    already exists and is centred is reused; otherwise it is created.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        QMessageBox.critical(parent, "Background raster", f"File not found:\n{path}")
        return None
    try:
        ok, msg, proposed = raster_crs_status(path)
    except Exception as exc:  # not a raster, unreadable CRS...
        QMessageBox.critical(parent, "Background raster", f"Cannot read {path.name}:\n{exc}")
        return None
    if ok:
        return str(path.resolve())
    reuse = proposed.is_file() and raster_crs_status(proposed)[0]
    question = (f"{msg}\n\nThe editor combines heights on that metric plane only. "
                + ("The projected copy already exists: use it?" if reuse else "Create the projected copy and use it?"))
    if not ask(parent, "Raster coordinate system", question,
               "Use the existing copy" if reuse else "Create projected copy"):
        return None
    if not reuse:
        try:
            make_projected_copy(path, out=proposed)
        except Exception as exc:
            QMessageBox.critical(parent, "Projected copy failed", str(exc))
            return None
    return str(proposed.resolve())
