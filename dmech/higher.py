"""Time steps of higher order (Chapter 26).

A Galerkin discrete Lagrangian bends the path within a step, and a
composition calls an existing symmetric step several times. Both work on any
Lie group.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .integrator import NEWTON_ITERATIONS
from .lie import between, group_D2
from .protocols import Element, Lagrangian, Retraction
from .tree import model, static


def gauss(n: int) -> tuple:
    """The nodes and weights of Gauss quadrature on [0, 1], exact to 2n - 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    return tuple((x + 1.0) / 2.0), tuple(w / 2.0)


def lobatto(n: int) -> tuple:
    """Quadrature with both ends of [0, 1] among the n nodes."""
    P = np.polynomial.legendre.Legendre.basis(n - 1)
    x = np.concatenate([[-1.0], np.sort(P.deriv().roots().real), [1.0]])
    w = 2.0 / (n * (n - 1) * P(x) ** 2)
    return tuple((x + 1.0) / 2.0), tuple(w / 2.0)


def lagrange(nodes: tuple, points: tuple) -> tuple[Array, Array]:
    """Values and slopes of the polynomials l_j at the points.

    l_j has the value one at node j and zero at the other nodes. Rows belong
    to points, columns to nodes.
    """
    powers = np.arange(len(nodes))
    coefficients = np.linalg.inv(np.vander(nodes, increasing=True))
    c = np.array(points)[:, None]
    slopes = powers * c ** np.maximum(powers - 1, 0)
    return (jnp.array(c ** powers @ coefficients),
            jnp.array(slopes @ coefficients))


def newton_update(function, x: Array) -> Array:
    """One step of Newton's method toward a stationary point of a function."""
    return x - jnp.linalg.solve(jax.hessian(function)(x),
                                jax.grad(function)(x))


@model
class Galerkin:
    """The discrete Lagrangian of paths q0 psi(xi) with xi of degree s.

    The path is stationary with respect to its inner points. The default is
    of order four.
    """
    lagrangian: Lagrangian
    psi: Retraction = static()
    degree: int = static(2)
    rule: tuple = static(gauss(2))
    iterations: int = static(4)

    @property
    def nodes(self) -> tuple:
        return lobatto(self.degree + 1)[0]

    def action(self, q0: Element, end: Array, h: float, inner: Array) -> Array:
        """The rule applied to L along the path through the inner points."""
        group, (c, b) = self.psi.group, self.rule
        xi = jnp.concatenate([jnp.zeros(group.dim), inner, end]).reshape(
            self.degree + 1, group.dim)
        values, slopes = lagrange(self.nodes, c)

        def term(value, slope, weight):
            w, u = value @ xi, slope @ xi
            base = self.psi(w)
            v = jax.jvp(lambda s: group.log(between(
                group, base, self.psi(w + s * u))), (0.0,), (1.0,))[1] / h
            return weight * self.lagrangian(group.compose(q0, base), v)

        return h * jnp.sum(jax.vmap(term)(values, slopes, jnp.array(b)))

    def straight(self, end: Array) -> Array:
        """The inner points of the straight path."""
        return jnp.outer(jnp.array(self.nodes[1:-1]), end).reshape(-1)

    def __call__(self, q0: Element, q1: Element, h: float) -> Array:
        end = self.psi.inverse(between(self.psi.group, q0, q1))
        action = partial(self.action, q0, end, h)
        if self.degree == 1:
            return action(self.straight(end))
        fixed = partial(self.action, *jax.lax.stop_gradient((q0, end)), h)
        x, _ = jax.lax.scan(lambda x, _: (newton_update(fixed, x), None),
                            self.straight(jax.lax.stop_gradient(end)), None,
                            length=self.iterations)
        return action(newton_update(action, x))


def galerkin_step(Ld: Galerkin, q0: Element, p0: Array, h: float,
                  iterations: int = NEWTON_ITERATIONS
                  ) -> tuple[Element, Array]:
    """The step of `group_step` with a `Galerkin` discrete Lagrangian.

    Newton's method solves for the end point and the inner points together,
    whereas `group_step` finds the inner points anew in each iteration.
    """
    group = Ld.psi.group
    d = group.dim
    zero = jnp.zeros(d)

    def total(e, q1, x):
        q = group.compose(q0, group.exp(e))
        return Ld.action(q, Ld.psi.inverse(between(group, q, q1)), h, x)

    def residual(q1, x):
        start, inner = jax.grad(total, argnums=(0, 2))(zero, q1, x)
        return jnp.concatenate([p0 + start, inner])

    def newton(state, _):
        q1, x = state

        def shifted(e):
            return residual(group.compose(q1, group.exp(e[:d])), x + e[d:])

        origin = jnp.zeros(d * Ld.degree)
        e = jnp.linalg.solve(jax.jacfwd(shifted)(origin), -residual(q1, x))
        return (group.compose(q1, group.exp(e[:d])), x + e[d:]), None

    start = (q0, jnp.zeros(d * (Ld.degree - 1)))
    (q1, x), _ = jax.lax.scan(newton, start, None, length=iterations)
    p1 = group_D2(group, lambda a, b, h: Ld.action(
        a, Ld.psi.inverse(between(group, a, b)), h, x), q0, q1, h)
    return q1, p1


def symmetric_lengths(pairs: int) -> tuple:
    """Lengths of 2 * pairs equal steps around one step backward in time."""
    outer = 1.0 / (2 * pairs - (2 * pairs) ** (1.0 / 3.0))
    return (outer,) * pairs + (1.0 - 2 * pairs * outer,) + (outer,) * pairs


TRIPLE_JUMP = symmetric_lengths(1)        # Suzuki and Yoshida
FIVE_STEPS = symmetric_lengths(2)         # Suzuki


def composed(step, lengths: tuple = TRIPLE_JUMP):
    """A step of length h that consists of steps of the lengths w h.

    `step(q, p, h)` must be symmetric. The result then has order four.
    """
    def long_step(q, p, h):
        for w in lengths:
            q, p = step(q, p, w * h)
        return q, p

    return long_step
