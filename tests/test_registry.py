"""Registries discover new classes and the serializer handles them."""

from dataclasses import dataclass

import numpy as np
import pytest

from heightmap_cad.geometry import SHAPES, CenteredShape, Circle, register_shape
from heightmap_cad.heights import HEIGHTS, PROFILES, HeightDefinition, register_height
from heightmap_cad.registry import Registry, param


@pytest.fixture
def plus_shape():
    """Register a throw-away shape for the duration of one test."""

    @register_shape("test_plus", "Plus sign")
    @dataclass(kw_only=True)
    class Plus(CenteredShape):
        arm: float = param(10.0, unit="m", minimum=0.0)
        thickness: float = param(2.0, unit="m", minimum=0.0)

        def contains_full(self, x, y):
            dx, dy = np.abs(np.asarray(x) - self.cx), np.abs(np.asarray(y) - self.cy)
            t, a = self.thickness / 2, self.arm
            return ((dx <= a) & (dy <= t)) | ((dx <= t) & (dy <= a))

        def bounds(self):
            return (self.cx - self.arm, self.cy - self.arm, self.cx + self.arm, self.cy + self.arm)

        def outline(self, n=360):
            a, t = self.arm, self.thickness / 2
            pts = [(a, t), (t, t), (t, a), (-t, a), (-t, t), (-a, t), (-a, -t), (-t, -t),
                   (-t, -a), (t, -a), (t, -t), (a, -t)]
            return np.array([(self.cx + px, self.cy + py) for px, py in pts])

        @classmethod
        def from_bbox(cls, xmin, ymin, xmax, ymax):
            return cls(cx=(xmin + xmax) / 2, cy=(ymin + ymax) / 2, arm=min(xmax - xmin, ymax - ymin) / 2)

    yield Plus
    SHAPES._classes.pop("test_plus")


def test_new_shape_is_discovered(plus_shape):
    assert "test_plus" in SHAPES
    s = plus_shape(arm=5, sector_start=0, sector_stop=90)
    back = SHAPES.create(s.to_dict())
    assert back == s
    assert back.contains(np.array([3.0, -3.0]), np.array([0.5, 0.5])).tolist() == [True, False]
    assert [p.name for p in plus_shape.param_specs()][:4] == ["cx", "cy", "arm", "thickness"]


def test_new_height_is_discovered():
    @register_height("test_wave", "Wave")
    @dataclass(kw_only=True)
    class Wave(HeightDefinition):
        amplitude: float = param(1.0)

        def evaluate(self, x, y, shape):
            return self.amplitude * np.sin(np.asarray(x, dtype=float))

    try:
        assert HEIGHTS.create({"type": "test_wave", "params": {"amplitude": 2}}).amplitude == 2
    finally:
        HEIGHTS._classes.pop("test_wave")


def test_duplicate_name_rejected():
    reg = Registry("thing")

    @reg.register("a")
    class A:
        pass

    with pytest.raises(ValueError):
        @reg.register("a")
        class B:
            pass


def test_unknown_type_message():
    with pytest.raises(KeyError, match="Unknown shape type"):
        SHAPES.create({"type": "nope", "params": {}})


def test_param_specs_drive_editors():
    specs = {s.name: s for s in Circle.param_specs()}
    assert specs["radius"].kind == "float" and specs["radius"].unit == "m"
    assert specs["sector_start"].kind == "angle" and specs["sector_start"].group == "Sector"
    radial = {s.name: s for s in HEIGHTS.get("radial").param_specs()}
    assert radial["profile"].kind == "nested" and radial["profile"].family is PROFILES
    assert radial["mode"].choices == ("distance", "angle")


def test_builtin_registries_complete():
    assert set(SHAPES.names()) >= {"disk", "ellipse", "rectangle", "triangle", "squircle", "polygon"}
    assert set(HEIGHTS.names()) >= {"constant", "plane", "linear", "radial"}
    assert set(PROFILES.names()) >= {"linear", "smoothstep", "cosine", "gaussian", "power", "log"}
