"""The time step of the discrete variational principle in flat coordinates."""
import jax
import jax.numpy as jnp
from jax import Array

from .forces import NoForce
from .protocols import DiscreteForce, DiscreteLagrangian

NEWTON_ITERATIONS = 12


def D1(Ld: DiscreteLagrangian, q0: Array, q1: Array, h: float) -> Array:
    """The derivative of L_d with respect to its first argument."""
    return jax.grad(Ld, argnums=0)(q0, q1, h)


def D2(Ld: DiscreteLagrangian, q0: Array, q1: Array, h: float) -> Array:
    """The derivative of L_d with respect to its second argument."""
    return jax.grad(Ld, argnums=1)(q0, q1, h)


def discrete_momenta(Ld: DiscreteLagrangian, force: DiscreteForce, q0: Array,
                     q1: Array, h: float, u: Array) -> tuple[Array, Array]:
    """The momenta (p0, p1) at the two ends of the step from q0 to q1."""
    p0 = -D1(Ld, q0, q1, h) - force.left(q0, q1, h, u)
    p1 = D2(Ld, q0, q1, h) + force.right(q0, q1, h, u)
    return p0, p1


def step(Ld: DiscreteLagrangian, q0: Array, p0: Array, h: float,
         force: DiscreteForce = NoForce(), u: Array = 0.0,
         iterations: int = NEWTON_ITERATIONS) -> tuple[Array, Array]:
    """One time step in position-momentum form.

    Solves p0 + D1 L_d(q0, q1) + f^-(q0, q1) = 0 for q1 by Newton's method,
    then returns (q1, p1) with p1 = D2 L_d(q0, q1) + f^+(q0, q1).
    """
    def residual(q1):
        return p0 + D1(Ld, q0, q1, h) + force.left(q0, q1, h, u)

    def newton(q1, _):
        jacobian = jax.jacfwd(residual)(q1)
        return q1 - jnp.linalg.solve(jacobian, residual(q1)), None

    # A first Newton iteration from q0 would divide by h = 0 in (q1 - q0) / h
    # only if h were zero; it gives q1 = q0 + h M^{-1} p0 to leading order.
    q1, _ = jax.lax.scan(newton, q0, None, length=iterations)
    p1 = D2(Ld, q0, q1, h) + force.right(q0, q1, h, u)
    return q1, p1


def rollout(Ld: DiscreteLagrangian, q0: Array, p0: Array, h: float,
            steps: int, force: DiscreteForce = NoForce(),
            controls: Array | None = None) -> tuple[Array, Array]:
    """The trajectory (q_0 .. q_N, p_0 .. p_N) of `steps` time steps."""
    if controls is None:
        controls = jnp.zeros(steps)

    def advance(state, u):
        state = step(Ld, state[0], state[1], h, force, u)
        return state, state

    _, (qs, ps) = jax.lax.scan(advance, (q0, p0), controls)
    return (jnp.concatenate([q0[None], qs]), jnp.concatenate([p0[None], ps]))


def action(Ld: DiscreteLagrangian, qs: Array, h: float) -> Array:
    """The discrete action: the sum of L_d over the steps of a path."""
    return jnp.sum(jax.vmap(lambda a, b: Ld(a, b, h))(qs[:-1], qs[1:]))


def del_residual(Ld: DiscreteLagrangian, q_prev: Array, q: Array,
                 q_next: Array, h: float, force: DiscreteForce = NoForce(),
                 u_prev: Array = 0.0, u: Array = 0.0) -> Array:
    """The left-hand side of the forced discrete Euler-Lagrange equations."""
    return (D2(Ld, q_prev, q, h) + D1(Ld, q, q_next, h)
            + force.right(q_prev, q, h, u_prev) + force.left(q, q_next, h, u))
