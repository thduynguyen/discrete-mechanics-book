"""The time step with constraints on velocities (Chapter 27)."""
import jax
import jax.numpy as jnp
from jax import Array

from .constraints import constraint_jacobian
from .forces import NoForce
from .geometry import Unconstrained
from .integrator import NEWTON_ITERATIONS
from .lie import between, group_D1, group_D2
from .protocols import (
    Constraint, DiscreteForce, DiscreteLagrangian, Element, LieGroup,
    VelocityConstraint)


def rolling_step(group: LieGroup, Ld: DiscreteLagrangian,
                 rolling: VelocityConstraint, q0: Element, p0: Array,
                 h: float, phi: Constraint = Unconstrained(),
                 force: DiscreteForce = NoForce(), u: Array = 0.0,
                 at: float = 0.5, iterations: int = NEWTON_ITERATIONS
                 ) -> tuple[Element, Array, Array]:
    """One time step with A(q) v = c(q) and, optionally, phi(q) = 0.

    The velocity constraint holds at the fraction `at` of the step. The middle
    keeps the step symmetric, and any other place reduces the order to one.
    Returns (q1, p1, lam) with the impulses of the velocity constraint, which
    act at q0 as those of phi do.
    """
    psi, d, m = Ld.psi, group.dim, rolling.dim
    zero = jnp.zeros(d)
    rows = jnp.concatenate([jax.jacfwd(lambda v: rolling(q0, v))(zero),
                            constraint_jacobian(group, phi, q0)])

    def residual(q1, lam):
        v = psi.inverse(between(group, q0, q1)) / h
        middle = group.compose(q0, psi(at * h * v))
        balance = (p0 + group_D1(group, Ld, q0, q1, h)
                   + force.left(q0, q1, h, u) + rows.T @ lam)
        return jnp.concatenate([balance, rolling(middle, v), phi(q1)])

    def newton(state, _):
        q1, lam = state

        def shifted(e):
            return residual(group.compose(q1, group.exp(e[:d])), lam + e[d:])

        origin = jnp.zeros(d + rows.shape[0])
        e = jnp.linalg.solve(jax.jacfwd(shifted)(origin), -residual(q1, lam))
        return (group.compose(q1, group.exp(e[:d])), lam + e[d:]), None

    start = (q0, jnp.zeros(rows.shape[0]))
    (q1, lam), _ = jax.lax.scan(newton, start, None, length=iterations)
    p1 = group_D2(group, Ld, q0, q1, h) + force.right(q0, q1, h, u)
    return q1, p1, lam[:m]
