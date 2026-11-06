"""Profiles: functions mapping a normalized coordinate ``t`` in [0, 1] to [0, 1].

A slope type (linear, radial, ...) computes ``t`` for every point; the
profile shapes it; the height is ``base + amplitude * profile(t)``.
Inputs outside [0, 1] are clipped first.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..registry import Parametric, Registry, param

__all__ = [
    "PROFILES",
    "register_profile",
    "Profile",
    "LinearProfile",
    "Smoothstep",
    "CosineRamp",
    "GaussianBump",
    "PowerCurve",
    "Logarithmic",
    "Spherical",
]

PROFILES = Registry("profile")
"""Registry of every profile class, keyed by ``type_name``."""


def register_profile(name: str, label: str | None = None):
    """Class decorator: register a :class:`Profile` subclass under ``name``."""
    return PROFILES.register(name, label)


@dataclass(kw_only=True)
class Profile(Parametric, ABC):
    """Abstract profile ``f(t)``. Subclasses implement :meth:`f` on clipped ``t``."""

    registry: ClassVar[Registry] = PROFILES

    @abstractmethod
    def f(self, t: np.ndarray) -> np.ndarray:
        """Profile value for ``t`` already clipped to [0, 1]."""

    def __call__(self, t) -> np.ndarray:
        return self.f(np.clip(np.asarray(t, dtype=float), 0.0, 1.0))


@register_profile("linear", "Linear")
@dataclass(kw_only=True)
class LinearProfile(Profile):
    """``t``."""

    def f(self, t):
        return t


@register_profile("smoothstep", "Smoothstep")
@dataclass(kw_only=True)
class Smoothstep(Profile):
    """``3 t^2 - 2 t^3``."""

    def f(self, t):
        return t * t * (3.0 - 2.0 * t)


@register_profile("cosine", "Cosine ramp")
@dataclass(kw_only=True)
class CosineRamp(Profile):
    """``(1 - cos(pi t)) / 2``."""

    def f(self, t):
        return (1.0 - np.cos(np.pi * t)) / 2.0


@register_profile("gaussian", "Gaussian bump")
@dataclass(kw_only=True)
class GaussianBump(Profile):
    """``exp(-((t - mu) / sigma)^2 / 2)``."""

    mu: float = param(0.5, step=0.05, doc="Center of the bump in t")
    sigma: float = param(0.15, minimum=1e-6, step=0.01, doc="Width of the bump in t")

    def f(self, t):
        return np.exp(-0.5 * ((t - self.mu) / self.sigma) ** 2)


@register_profile("power", "Power curve")
@dataclass(kw_only=True)
class PowerCurve(Profile):
    """``t^p``."""

    p: float = param(2.0, minimum=1e-6, step=0.1, label="exponent p", doc="Exponent")

    def f(self, t):
        return t**self.p


@register_profile("log", "Logarithmic")
@dataclass(kw_only=True)
class Logarithmic(Profile):
    """``log(1 + k t) / log(1 + k)`` with ``k > 0``."""

    k: float = param(10.0, minimum=1e-6, step=1.0, doc="Curvature (k > 0)")

    def validate(self):
        super().validate()
        if self.k <= 0:
            raise ValueError("Logarithmic profile needs k > 0")

    def f(self, t):
        return np.log1p(self.k * t) / math.log1p(self.k)


@register_profile("spherical", "Spherical")
@dataclass(kw_only=True)
class Spherical(Profile):
    """Quarter circle ``sqrt(1 - (1 - t)^2)``. With an inverted radial slope
    it gives a hemispherical dome."""

    def f(self, t):
        return np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 0.0, None))
