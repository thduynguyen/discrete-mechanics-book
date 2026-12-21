"""Integrators that discretize the Euler-Lagrange equations, for comparison."""
import jax.numpy as jnp
from jax import Array

from .lagrangians import acceleration
from .protocols import Lagrangian


def explicit_euler_step(lagrangian: Lagrangian, q: Array, v: Array,
                        h: float) -> tuple[Array, Array]:
    """One step of the explicit Euler method on (q, v)."""
    a = acceleration(lagrangian, q, v, jnp.zeros_like(q))
    return q + h * v, v + h * a


def rk4_step(lagrangian: Lagrangian, q: Array, v: Array,
             h: float) -> tuple[Array, Array]:
    """One step of the classical fourth-order Runge-Kutta method on (q, v)."""
    def rate(q, v):
        return v, acceleration(lagrangian, q, v, jnp.zeros_like(q))

    k1q, k1v = rate(q, v)
    k2q, k2v = rate(q + 0.5 * h * k1q, v + 0.5 * h * k1v)
    k3q, k3v = rate(q + 0.5 * h * k2q, v + 0.5 * h * k2v)
    k4q, k4v = rate(q + h * k3q, v + h * k3v)
    return (q + h * (k1q + 2 * k2q + 2 * k3q + k4q) / 6,
            v + h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6)
