"""The time step of the discrete variational principle on a Lie group.

Every derivative with respect to a configuration q is taken along the curves
q exp(s eta), so it is an array of shape (dim,) in the body frame
(Chapters 9 and 11).
"""
import jax
import jax.numpy as jnp
from jax import Array

from .forces import NoForce
from .integrator import NEWTON_ITERATIONS
from .protocols import (
    DiscreteForce, DiscreteLagrangian, Element, Force, Lagrangian, LieGroup,
    Retraction)
from .tree import model, static


def between(group: LieGroup, a: Element, b: Element) -> Element:
    """The relative element a^{-1} b."""
    return group.compose(group.inverse(a), b)


def ad(group: LieGroup, v: Array) -> Array:
    """The matrix ad_v: the derivative of Ad(exp(s v)) at s = 0."""
    return jax.jvp(lambda s: group.Ad(group.exp(s * v)), (0.0,), (1.0,))[1]


def tangent(psi: Retraction, w: Array) -> Array:
    """The matrix dpsi_w with psi(w + e) = psi(w) exp(dpsi_w e + ...)."""
    group, base = psi.group, psi(w)
    return jax.jacfwd(lambda e: group.log(between(group, base, psi(w + e))))(
        jnp.zeros_like(w))


def group_grad(group: LieGroup, function, q: Element) -> Array:
    """The derivative of a scalar function of q along q exp(s eta)."""
    return jax.grad(lambda e: function(group.compose(q, group.exp(e))))(
        jnp.zeros(group.dim))


def group_D1(group: LieGroup, Ld: DiscreteLagrangian, q0: Element,
             q1: Element, h: float) -> Array:
    """The derivative of L_d with respect to its first argument."""
    return group_grad(group, lambda q: Ld(q, q1, h), q0)


def group_D2(group: LieGroup, Ld: DiscreteLagrangian, q0: Element,
             q1: Element, h: float) -> Array:
    """The derivative of L_d with respect to its second argument."""
    return group_grad(group, lambda q: Ld(q0, q, h), q1)


@model
class GroupDiscretized:
    """The discrete Lagrangian of L(q, v) along the path q0 psi(s h v).

    The rule evaluates L at the times c h with weights b; the default is the
    trapezoidal rule.
    """
    lagrangian: Lagrangian
    psi: Retraction = static()
    nodes: tuple = static((0.0, 1.0))
    weights: tuple = static((0.5, 0.5))

    def __call__(self, q0: Element, q1: Element, h: float) -> Array:
        group = self.psi.group
        v = self.psi.inverse(between(group, q0, q1)) / h
        return h * sum(
            b * self.lagrangian(group.compose(q0, self.psi(c * h * v)), v)
            for c, b in zip(self.nodes, self.weights))


@model
class EndpointForce:
    """The discrete forces (h / 2) f, evaluated at the two ends of a step."""
    force: Force
    psi: Retraction = static()

    def _velocity(self, q0, q1, h):
        return self.psi.inverse(between(self.psi.group, q0, q1)) / h

    def left(self, q0, q1, h, u) -> Array:
        return 0.5 * h * self.force(q0, self._velocity(q0, q1, h), u)

    def right(self, q0, q1, h, u) -> Array:
        return 0.5 * h * self.force(q1, self._velocity(q0, q1, h), u)


def group_step(group: LieGroup, Ld: DiscreteLagrangian, q0: Element,
               p0: Array, h: float, force: DiscreteForce = NoForce(),
               u: Array = 0.0,
               iterations: int = NEWTON_ITERATIONS) -> tuple[Element, Array]:
    """One time step in position-momentum form on a Lie group."""
    zero = jnp.zeros(group.dim)

    def residual(q1):
        return (p0 + group_D1(group, Ld, q0, q1, h)
                + force.left(q0, q1, h, u))

    def newton(q1, _):
        def shifted(e):
            return residual(group.compose(q1, group.exp(e)))
        e = jnp.linalg.solve(jax.jacfwd(shifted)(zero), -residual(q1))
        return group.compose(q1, group.exp(e)), None

    q1, _ = jax.lax.scan(newton, q0, None, length=iterations)
    p1 = group_D2(group, Ld, q0, q1, h) + force.right(q0, q1, h, u)
    return q1, p1


def group_rollout(group: LieGroup, Ld: DiscreteLagrangian, q0: Element,
                  p0: Array, h: float, steps: int,
                  force: DiscreteForce = NoForce(),
                  controls: Array | None = None,
                  iterations: int = NEWTON_ITERATIONS):
    """The trajectory (q_0 .. q_N, p_0 .. p_N) of `steps` time steps."""
    if controls is None:
        controls = jnp.zeros(steps)

    def advance(state, u):
        state = group_step(group, Ld, *state, h, force, u, iterations)
        return state, state

    _, (qs, ps) = jax.lax.scan(advance, (q0, p0), controls)
    prepend = lambda first, rest: jnp.concatenate([first[None], rest])
    return jax.tree.map(prepend, q0, qs), prepend(p0, ps)


def world_momentum(group: LieGroup, q: Element, p: Array) -> Array:
    """The momentum Ad_{q^{-1}}^T p, seen from the fixed frame."""
    return group.Ad(group.inverse(q)).T @ p


def euler_poincare(group: LieGroup, lagrangian: Lagrangian, q: Element,
                   v: Array, f: Array) -> Array:
    """The rate dv/dt from dp/dt = ad_v^T p + dL/dq + f, for constant mass."""
    p = jax.grad(lagrangian, argnums=1)(q, v)
    mass = jax.hessian(lagrangian, argnums=1)(q, v)
    dL_dq = group_grad(group, lambda x: lagrangian(x, v), q)
    return jnp.linalg.solve(mass, ad(group, v).T @ p + dL_dq + f)
