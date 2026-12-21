"""Quadrature rules that turn a Lagrangian into a discrete Lagrangian."""
from jax import Array

from .protocols import Lagrangian, Quadrature
from .tree import model


@model
class LeftRectangle:
    """h L(q0, (q1 - q0) / h)."""

    def __call__(self, lagrangian: Lagrangian, q0: Array, q1: Array,
                 h: float) -> Array:
        return h * lagrangian(q0, (q1 - q0) / h)


@model
class RightRectangle:
    """h L(q1, (q1 - q0) / h)."""

    def __call__(self, lagrangian: Lagrangian, q0: Array, q1: Array,
                 h: float) -> Array:
        return h * lagrangian(q1, (q1 - q0) / h)


@model
class Midpoint:
    """h L((q0 + q1) / 2, (q1 - q0) / h)."""

    def __call__(self, lagrangian: Lagrangian, q0: Array, q1: Array,
                 h: float) -> Array:
        return h * lagrangian(0.5 * (q0 + q1), (q1 - q0) / h)


@model
class Trapezoid:
    """(h / 2) (L(q0, v) + L(q1, v)) with v = (q1 - q0) / h."""

    def __call__(self, lagrangian: Lagrangian, q0: Array, q1: Array,
                 h: float) -> Array:
        v = (q1 - q0) / h
        return 0.5 * h * (lagrangian(q0, v) + lagrangian(q1, v))


@model
class Discretized:
    """The discrete Lagrangian of a Lagrangian under a quadrature rule."""
    lagrangian: Lagrangian
    quadrature: Quadrature

    def __call__(self, q0: Array, q1: Array, h: float) -> Array:
        return self.quadrature(self.lagrangian, q0, q1, h)
