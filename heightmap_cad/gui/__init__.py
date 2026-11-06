"""PySide6 / pyqtgraph user interface. A thin layer over the core package:
all geometry, height and export logic lives outside ``gui``."""

from .canvas import Canvas
from .controller import ProjectController
from .main_window import MainWindow

__all__ = ["Canvas", "ProjectController", "MainWindow"]
