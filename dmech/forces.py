"""Generalized forces and their discretization."""
import jax.numpy as jnp
from jax import Array

from .protocols import Force
from .tree import model


@model
class NoForce:
    """The discrete force of a conservative system."""

    def left(self, q0: Array, q1: Array, h: float, u: Array) -> Array:
        return jnp.zeros_like(q0)

    def right(self, q0: Array, q1: Array, h: float, u: Array) -> Array:
        return jnp.zeros_like(q0)


@model
class JointDamping:
    """f = -c v, one damping coefficient for all coordinates."""
    c: float = 0.1

    def __call__(self, q: Array, v: Array, u: Array) -> Array:
        return -self.c * v


@model
class JointTorque:
    """f = u: the control input acts directly on the coordinates."""

    def __call__(self, q: Array, v: Array, u: Array) -> Array:
        return u * jnp.ones_like(q)


@model
class SumOfForces:
    """The sum of two forces."""
    first: Force
    second: Force

    def __call__(self, q: Array, v: Array, u: Array) -> Array:
        return self.first(q, v, u) + self.second(q, v, u)


@model
class MidpointForce:
    """Both discrete forces equal (h / 2) f at the midpoint of the step."""
    force: Force

    def _half(self, q0: Array, q1: Array, h: float, u: Array) -> Array:
        return 0.5 * h * self.force(0.5 * (q0 + q1), (q1 - q0) / h, u)

    def left(self, q0: Array, q1: Array, h: float, u: Array) -> Array:
        return self._half(q0, q1, h, u)

    def right(self, q0: Array, q1: Array, h: float, u: Array) -> Array:
        return self._half(q0, q1, h, u)
