"""Lagrangians in flat coordinates, and the quantities derived from one."""
import jax
import jax.numpy as jnp
from jax import Array

from .protocols import Lagrangian
from .tree import model


@model
class HarmonicOscillator:
    """L = m v^2 / 2 - k q^2 / 2, one degree of freedom."""
    m: float = 1.0
    k: float = 1.0

    def __call__(self, q: Array, v: Array) -> Array:
        return 0.5 * self.m * jnp.sum(v ** 2) - 0.5 * self.k * jnp.sum(q ** 2)


@model
class Pendulum:
    """L = m l^2 v^2 / 2 + m g l cos(q), with q the angle from the vertical."""
    m: float = 1.0
    l: float = 1.0
    g: float = 9.81

    def __call__(self, q: Array, v: Array) -> Array:
        kinetic = 0.5 * self.m * self.l ** 2 * jnp.sum(v ** 2)
        return kinetic + self.m * self.g * self.l * jnp.sum(jnp.cos(q))


@model
class DoublePendulum:
    """Planar double pendulum of two point masses, in joint angles.

    q[0] is the angle of the first rod from the downward vertical and q[1]
    the angle of the second rod relative to the first. The Lagrangian is
    built from the Cartesian positions of the masses; no rod force appears.
    """
    m1: float = 1.0
    m2: float = 1.0
    l1: float = 1.0
    l2: float = 1.0
    g: float = 9.81

    def positions(self, q: Array) -> Array:
        """Cartesian positions of the two masses, one per row."""
        a, b = q[0], q[0] + q[1]
        x1 = self.l1 * jnp.array([jnp.sin(a), -jnp.cos(a)])
        x2 = x1 + self.l2 * jnp.array([jnp.sin(b), -jnp.cos(b)])
        return jnp.stack([x1, x2])

    def __call__(self, q: Array, v: Array) -> Array:
        x, xdot = jax.jvp(self.positions, (q,), (v,))
        masses = jnp.array([self.m1, self.m2])
        kinetic = 0.5 * jnp.sum(masses * jnp.sum(xdot ** 2, axis=1))
        potential = self.g * jnp.sum(masses * x[:, 1])
        return kinetic - potential


def momentum(lagrangian: Lagrangian, q: Array, v: Array) -> Array:
    """The conjugate momentum p = dL/dv."""
    return jax.grad(lagrangian, argnums=1)(q, v)


def mass_matrix(lagrangian: Lagrangian, q: Array, v: Array) -> Array:
    """The matrix M = d^2 L / dv^2."""
    return jax.hessian(lagrangian, argnums=1)(q, v)


def velocity(lagrangian: Lagrangian, q: Array, p: Array) -> Array:
    """The velocity with momentum p, for a Lagrangian quadratic in v."""
    zero = jnp.zeros_like(p)
    offset = momentum(lagrangian, q, zero)
    return jnp.linalg.solve(mass_matrix(lagrangian, q, zero), p - offset)


def energy(lagrangian: Lagrangian, q: Array, v: Array) -> Array:
    """The energy E = p . v - L."""
    return jnp.dot(momentum(lagrangian, q, v), v) - lagrangian(q, v)


def acceleration(lagrangian: Lagrangian, q: Array, v: Array,
                 f: Array) -> Array:
    """The acceleration that solves the forced Euler-Lagrange equations."""
    dL_dq = jax.grad(lagrangian, argnums=0)(q, v)
    # d/dt (dL/dv) = M a + (d^2 L / dv dq) v
    mixed = jax.jacfwd(jax.grad(lagrangian, argnums=1), argnums=0)(q, v)
    return jnp.linalg.solve(mass_matrix(lagrangian, q, v),
                            dL_dq - mixed @ v + f)
