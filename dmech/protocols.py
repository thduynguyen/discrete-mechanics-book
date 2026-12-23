"""The protocols of the book: one per mathematical object.

A protocol lists the operations that an algorithm may use. A class satisfies
a protocol by defining those operations; it does not inherit from it.
"""
from typing import Any, Protocol, runtime_checkable

from jax import Array

# An element of a Lie group: an array, or a tuple of arrays.
Element = Any


# Part I: the variational principle in flat coordinates (Chapter 5).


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


# Part II: symmetry and Lie groups (Chapter 11).

@runtime_checkable
class LieGroup(Protocol):
    """A configuration space whose elements multiply."""

    @property
    def dim(self) -> int: ...

    def identity(self) -> Element: ...

    def compose(self, a: Element, b: Element) -> Element: ...

    def inverse(self, a: Element) -> Element: ...

    def exp(self, w: Array) -> Element: ...

    def log(self, a: Element) -> Array: ...

    def Ad(self, a: Element) -> Array: ...


@runtime_checkable
class Retraction(Protocol):
    """A map from the Lie algebra to the group, and its local inverse."""

    @property
    def group(self) -> LieGroup: ...

    def __call__(self, w: Array) -> Element: ...

    def inverse(self, a: Element) -> Array: ...


# Part III: constraints (Chapter 16).

@runtime_checkable
class Constraint(Protocol):
    """A holonomic constraint phi(q) = 0 with `dim` equations."""

    @property
    def dim(self) -> int: ...

    def __call__(self, q: Element) -> Array: ...


@runtime_checkable
class Joint(Protocol):
    """A constraint between the poses of a parent and a child body."""

    @property
    def dim(self) -> int: ...

    def __call__(self, parent: Element, child: Element) -> Array: ...


# Part IV: contact (Chapter 22).

@runtime_checkable
class Cone(Protocol):
    """A cone of admissible contact impulses with friction coefficient mu."""

    def project(self, x: Array, mu: Array) -> Array: ...

    def slip(self, w: Array) -> Array: ...


@runtime_checkable
class ContactGeometry(Protocol):
    """The gaps and the contact frames of a configuration."""

    def __call__(self, q: Element): ...


@runtime_checkable
class ContactLaw(Protocol):
    """The compliance G, the offset b, the switch beta and the cone."""
    beta: float
    cone: Cone

    def terms(self, contacts, h: float) -> tuple[Array, Array]: ...


@runtime_checkable
class ContactSolver(Protocol):
    """A function from a contact problem to impulses of shape (m, 3)."""

    def __call__(self, problem) -> Array: ...


# Part VI: constraints on velocities (Chapter 27).

@runtime_checkable
class VelocityConstraint(Protocol):
    """A constraint A(q) v - c(q) = 0 with `dim` equations, linear in v."""

    @property
    def dim(self) -> int: ...

    def __call__(self, q: Element, v: Array) -> Array: ...
