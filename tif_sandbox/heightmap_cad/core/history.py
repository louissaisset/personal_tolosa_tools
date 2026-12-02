"""Snapshot-based undo/redo for projects.

Every committed state is the project's JSON dictionary, so undo/redo is
exact, independent of which edit produced the change, and works for any
shape or height type without per-command code.
"""

from __future__ import annotations

import copy
import json

from .project import Project

__all__ = ["History"]


class History:
    """Linear undo/redo stack of project snapshots.

    Typical use: build the project, ``commit()`` it, then ``commit()`` after
    every user edit. ``undo()`` / ``redo()`` return a fresh :class:`Project`.
    """

    def __init__(self, project: Project | None = None, limit: int = 200):
        self.limit = limit
        self._states: list[tuple[str, str]] = []  # (label, json)
        self._index = -1
        if project is not None:
            self.commit(project, "initial")

    def commit(self, project: Project, label: str = "edit") -> bool:
        """Record the project's current state. Identical states are ignored.

        Returns True when a new state was recorded.
        """
        state = json.dumps(project.to_dict(), sort_keys=True)
        if self._index >= 0 and self._states[self._index][1] == state:
            return False
        del self._states[self._index + 1:]
        self._states.append((label, state))
        if len(self._states) > self.limit:
            del self._states[0]
        self._index = len(self._states) - 1
        return True

    def reset(self, project: Project) -> None:
        """Forget all history and start from ``project``."""
        self._states.clear()
        self._index = -1
        self.commit(project, "initial")

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._states) - 1

    @property
    def undo_label(self) -> str:
        return self._states[self._index][0] if self.can_undo else ""

    @property
    def redo_label(self) -> str:
        return self._states[self._index + 1][0] if self.can_redo else ""

    def current(self) -> Project:
        return Project.from_dict(copy.deepcopy(json.loads(self._states[self._index][1])))

    def undo(self) -> Project:
        if not self.can_undo:
            raise IndexError("Nothing to undo")
        self._index -= 1
        return self.current()

    def redo(self) -> Project:
        if not self.can_redo:
            raise IndexError("Nothing to redo")
        self._index += 1
        return self.current()
