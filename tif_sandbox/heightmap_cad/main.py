"""Entry point: ``heightmap-cad [project.json]`` or ``python -m heightmap_cad``."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    """Start the GUI, optionally opening a project file."""
    parser = argparse.ArgumentParser(prog="heightmap-cad", description="Parametric landscape height-map editor")
    parser.add_argument("project", nargs="?", help="project JSON file to open")
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication

    from .gui import MainWindow
    from .registry import load_plugins

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("heightmap_cad")
    load_plugins()
    window = MainWindow()
    if args.project:
        window.open_project(args.project)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
