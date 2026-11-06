"""Registries and the parametric base class shared by shapes, heights and profiles.

Everything the GUI and the JSON serializer know about shapes, height
definitions and profiles comes from two things defined here:

* :class:`Registry` -- a name -> class mapping filled by a class decorator.
  Decorating a class with ``@SHAPES.register("my_shape")`` is all it takes for
  the serializer to round-trip it and for the GUI palette to offer it.
* :class:`Parametric` -- a dataclass mixin whose fields, declared with
  :func:`param`, carry editor metadata (label, unit, bounds, step, kind).
  The GUI builds its property forms from :meth:`Parametric.param_specs`, so a
  new class gets a numeric editor without any GUI code.

Third-party packages can add classes through the ``heightmap_cad.plugins``
entry-point group; see :func:`load_plugins`.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, ClassVar, Iterator

__all__ = [
    "Registry",
    "Parametric",
    "ParamSpec",
    "param",
    "load_plugins",
]

_MISSING = dataclasses.MISSING


@dataclass(frozen=True)
class ParamSpec:
    """Editor description of one parameter, derived from a dataclass field.

    Attributes:
        name: Attribute name on the object.
        label: Human-readable label.
        kind: ``"float"``, ``"angle"``, ``"int"``, ``"bool"``, ``"choice"``,
            ``"points"`` (list of ``[x, y]``), ``"nested"`` (another
            :class:`Parametric` from ``family``) or ``"path"`` (a file
            path string; give the kind explicitly).
        unit: Unit shown next to the value (``"m"``, ``"deg"`` ...).
        minimum, maximum: Inclusive bounds, or ``None``.
        step: Suggested spin-box step.
        decimals: Suggested number of decimals.
        choices: Allowed values for ``"choice"``.
        family: Registry of the nested object for ``"nested"``.
        group: Optional group name (the GUI shows groups as sub-sections).
        doc: Tooltip text.
        file_filter: File dialog filter for ``"path"`` parameters.
    """

    name: str
    label: str
    kind: str
    unit: str = ""
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    decimals: int = 3
    choices: tuple = ()
    family: "Registry | None" = None
    group: str = ""
    doc: str = ""
    file_filter: str = ""


def param(
    default: Any,
    *,
    label: str | None = None,
    kind: str | None = None,
    unit: str = "",
    minimum: float | None = None,
    maximum: float | None = None,
    step: float | None = None,
    decimals: int = 3,
    choices: tuple = (),
    family: "Registry | None" = None,
    group: str = "",
    doc: str = "",
    file_filter: str = "",
) -> Any:
    """Declare a dataclass field that is an editable, serializable parameter.

    Mutable defaults (lists, nested parametric objects) are deep-copied per
    instance. ``kind`` is inferred from the default when omitted.
    """
    if kind is None:
        if isinstance(default, bool):
            kind = "bool"
        elif isinstance(default, int):
            kind = "int"
        elif isinstance(default, float):
            kind = "float"
        elif isinstance(default, list):
            kind = "points"
        elif isinstance(default, Parametric):
            kind = "nested"
        elif choices:
            kind = "choice"
        else:
            raise TypeError(f"Cannot infer parameter kind for default {default!r}")
    if kind == "angle" and not unit:
        unit = "deg"
    metadata = {
        "param": dict(
            label=label,
            kind=kind,
            unit=unit,
            minimum=minimum,
            maximum=maximum,
            step=step,
            decimals=decimals,
            choices=tuple(choices),
            family=family,
            group=group,
            doc=doc,
            file_filter=file_filter,
        )
    }
    if isinstance(default, (list, dict, Parametric)):
        return field(default_factory=lambda d=default: copy.deepcopy(d), metadata=metadata)
    return field(default=default, metadata=metadata)


class Registry:
    """Name -> class mapping populated by a class decorator.

    Example::

        SHAPES = Registry("shape")

        @SHAPES.register("disk")
        @dataclass(kw_only=True)
        class Circle(Shape):
            ...
    """

    def __init__(self, family: str):
        self.family = family
        self._classes: dict[str, type] = {}

    def register(self, name: str, label: str | None = None):
        """Return a class decorator registering the class under ``name``."""

        def decorator(cls: type) -> type:
            if name in self._classes and self._classes[name] is not cls:
                raise ValueError(f"{self.family} type {name!r} is already registered")
            cls.type_name = name
            cls.type_label = label or getattr(cls, "__name__", name)
            self._classes[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type:
        """Return the class registered under ``name``."""
        try:
            return self._classes[name]
        except KeyError:
            known = ", ".join(sorted(self._classes)) or "none"
            raise KeyError(f"Unknown {self.family} type {name!r} (known: {known})") from None

    def create(self, data: dict) -> "Parametric":
        """Build an instance from a ``{"type": ..., "params": {...}}`` dict."""
        return self.get(data["type"]).from_dict(data)

    def names(self) -> list[str]:
        """Registered type names in registration order."""
        return list(self._classes)

    def items(self) -> list[tuple[str, type]]:
        return list(self._classes.items())

    def __contains__(self, name: object) -> bool:
        return name in self._classes

    def __iter__(self) -> Iterator[type]:
        return iter(self._classes.values())

    def __len__(self) -> int:
        return len(self._classes)

    def __repr__(self) -> str:
        return f"Registry({self.family!r}, {self.names()})"


class Parametric:
    """Mixin for dataclasses whose fields are editable, serializable parameters.

    Subclasses must be dataclasses (``@dataclass(kw_only=True)``) and be
    registered in a :class:`Registry`. Only fields declared with :func:`param`
    are treated as parameters.
    """

    type_name: ClassVar[str] = ""
    type_label: ClassVar[str] = ""

    # -- introspection -------------------------------------------------
    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        """Editor specs for every parameter, own fields first, groups last."""
        specs = []
        for f in dataclasses.fields(cls):
            meta = f.metadata.get("param")
            if meta is None:
                continue
            specs.append(
                ParamSpec(
                    name=f.name,
                    label=meta["label"] or f.name.replace("_", " "),
                    kind=meta["kind"],
                    unit=meta["unit"],
                    minimum=meta["minimum"],
                    maximum=meta["maximum"],
                    step=meta["step"],
                    decimals=meta["decimals"],
                    choices=meta["choices"],
                    family=meta["family"],
                    group=meta["group"],
                    doc=meta["doc"],
                    file_filter=meta.get("file_filter", ""),
                )
            )
        # stable sort: ungrouped (class-specific) parameters before grouped ones
        return sorted(specs, key=lambda s: s.group != "")

    def params(self) -> dict[str, Any]:
        """Current parameter values (nested objects are returned as objects)."""
        return {s.name: getattr(self, s.name) for s in self.param_specs()}

    # -- validation and updates ---------------------------------------
    def validate(self) -> None:
        """Check numeric bounds; subclasses may add their own checks."""
        for s in self.param_specs():
            value = getattr(self, s.name)
            if s.kind in ("float", "angle", "int"):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{type(self).__name__}.{s.name} must be a finite number")
                if s.kind == "int" and not isinstance(value, int):
                    raise ValueError(f"{type(self).__name__}.{s.name} must be an integer")
                if s.minimum is not None and value < s.minimum:
                    raise ValueError(f"{type(self).__name__}.{s.name}={value} < {s.minimum}")
                if s.maximum is not None and value > s.maximum:
                    raise ValueError(f"{type(self).__name__}.{s.name}={value} > {s.maximum}")
            elif s.kind == "choice" and value not in s.choices:
                raise ValueError(f"{type(self).__name__}.{s.name} must be one of {s.choices}")
            elif s.kind == "path" and not isinstance(value, str):
                raise ValueError(f"{type(self).__name__}.{s.name} must be a file path (text)")

    def __post_init__(self) -> None:
        for s in self.param_specs():
            value = getattr(self, s.name)
            if s.kind in ("float", "angle") and isinstance(value, int) and not isinstance(value, bool):
                setattr(self, s.name, float(value))
            elif s.kind == "int" and isinstance(value, float) and value.is_integer():
                setattr(self, s.name, int(value))
            elif s.kind == "points":
                setattr(self, s.name, [[float(x), float(y)] for x, y in value])
        self.validate()

    def update(self, **values: Any) -> None:
        """Set several parameters at once, validating the result.

        On a validation error the object is left unchanged.
        """
        names = {s.name for s in self.param_specs()}
        unknown = set(values) - names
        if unknown:
            raise KeyError(f"{type(self).__name__} has no parameter(s) {sorted(unknown)}")
        old = {k: getattr(self, k) for k in values}
        for k, v in values.items():
            setattr(self, k, v)
        try:
            self.__post_init__()
        except Exception:
            for k, v in old.items():
                setattr(self, k, v)
            raise

    def copy(self):
        """Deep copy."""
        return copy.deepcopy(self)

    # -- serialization -------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-compatible ``{"type": name, "params": {...}}``."""
        out: dict[str, Any] = {}
        for s in self.param_specs():
            value = getattr(self, s.name)
            if s.kind == "nested":
                value = value.to_dict()
            elif s.kind == "points":
                value = [[float(x), float(y)] for x, y in value]
            out[s.name] = value
        return {"type": self.type_name, "params": out}

    @classmethod
    def from_dict(cls, data: dict):
        """Inverse of :meth:`to_dict`. Missing parameters take defaults."""
        target = cls
        if data.get("type") and data["type"] != cls.type_name:
            registry = getattr(cls, "registry", None)
            if registry is None:
                raise ValueError(f"Type mismatch: {data['type']!r} vs {cls.type_name!r}")
            target = registry.get(data["type"])
        specs = {s.name: s for s in target.param_specs()}
        kwargs = {}
        for name, value in data.get("params", {}).items():
            if name not in specs:
                raise KeyError(f"{target.__name__} has no parameter {name!r}")
            spec = specs[name]
            if spec.kind == "nested":
                value = spec.family.create(value)
            kwargs[name] = value
        return target(**kwargs)


def load_plugins(group: str = "heightmap_cad.plugins") -> list[str]:
    """Import every module advertised under the entry-point ``group``.

    A plugin package declares, in its own ``pyproject.toml``::

        [project.entry-points."heightmap_cad.plugins"]
        my_shapes = "my_package.shapes"

    Importing the module runs its ``@SHAPES.register`` decorators, which is
    enough for the GUI and serializer to pick the new classes up.
    Returns the names of the loaded entry points.
    """
    loaded = []
    for ep in entry_points(group=group):
        ep.load()
        loaded.append(ep.name)
    return loaded
