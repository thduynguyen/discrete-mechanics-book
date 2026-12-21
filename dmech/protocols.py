"""The protocols of Part I: one per mathematical object.

A protocol lists the operations that an algorithm may use. A class satisfies
a protocol by defining those operations; it does not inherit from it.
"""
from typing import Protocol, runtime_checkable

from jax import Array


@runtime_checkable
class Lagrangian(Protocol):
    """A Lagrangian L(q, v): configuration and velocity to a scalar."""

    def __call__(self, q: Array, v: Array) -> Array: ...


@runtime_checkable
class Quadrature(Protocol):
    """A rule that approximates the action of L over one step of size h."""

    def __call__(self, lagrangian: Lagrangian, q0: Array, q1: Array,
                 h: float) -> Array: ...


@runtime_checkable
class DiscreteLagrangian(Protocol):
    """A discrete Lagrangian L_d(q0, q1, h): two configurations to a scalar."""

    def __call__(self, q0: Array, q1: Array, h: float) -> Array: ...


@runtime_checkable
class Force(Protocol):
    """A generalized force f(q, v, u) with control input u."""

    def __call__(self, q: Array, v: Array, u: Array) -> Array: ...


@runtime_checkable
class DiscreteForce(Protocol):
    """The left and right discrete forces of one step."""

    def left(self, q0: Array, q1: Array, h: float, u: Array) -> Array: ...

    def right(self, q0: Array, q1: Array, h: float, u: Array) -> Array: ...
