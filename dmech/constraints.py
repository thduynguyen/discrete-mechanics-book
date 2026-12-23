"""Holonomic constraints: joints between bodies and the constrained step
(Chapters 13 to 16).

A constraint is a function phi of a group element with phi(q) = 0 on the
allowed configurations. Its Jacobian is taken along the group, and the
multiplier lam is an impulse that acts in the directions J^T.
"""
import jax
import jax.numpy as jnp
from jax import Array

from .forces import NoForce
from .integrator import NEWTON_ITERATIONS
from .lie import group_D1, group_D2
from .protocols import (
    Constraint, DiscreteForce, DiscreteLagrangian, Element, Lagrangian,
    LieGroup)
from .tree import model, static


def constraint_jacobian(group: LieGroup, phi, q: Element) -> Array:
    """The matrix J with phi(q exp(eta)) = phi(q) + J eta + ..."""
    return jax.jacfwd(lambda e: phi(group.compose(q, group.exp(e))))(
        jnp.zeros(group.dim))


def constrained_step(group: LieGroup, Ld: DiscreteLagrangian, phi: Constraint,
                     q0: Element, p0: Array, h: float,
                     force: DiscreteForce = NoForce(), u: Array = 0.0,
                     compliance: float = 0.0,
                     iterations: int = NEWTON_ITERATIONS):
    """One time step with impulses lam at q0 and phi(q1) + G lam = 0 at q1.

    Returns (q1, p1, lam). With zero compliance G, the constraint holds
    exactly; a positive G turns it into a spring.
    """
    d = group.dim
    J0 = constraint_jacobian(group, phi, q0)

    def residual(q1, lam):
        balance = (p0 + group_D1(group, Ld, q0, q1, h)
                   + force.left(q0, q1, h, u) + J0.T @ lam)
        return jnp.concatenate([balance, phi(q1) + compliance * lam])

    def newton(state, _):
        q1, lam = state

        def shifted(z):
            return residual(group.compose(q1, group.exp(z[:d])), lam + z[d:])

        z = jnp.linalg.solve(jax.jacfwd(shifted)(jnp.zeros(d + phi.dim)),
                             -residual(q1, lam))
        return (group.compose(q1, group.exp(z[:d])), lam + z[d:]), None

    start = (q0, jnp.zeros(phi.dim))
    (q1, lam), _ = jax.lax.scan(newton, start, None, length=iterations)
    p1 = group_D2(group, Ld, q0, q1, h) + force.right(q0, q1, h, u)
    return q1, p1, lam


def step_error(group: LieGroup, Ld: DiscreteLagrangian, phi: Constraint,
               q0: Element, p0: Array, q1: Element, lam: Array, h: float,
               force: DiscreteForce = NoForce(), u: Array = 0.0,
               compliance: float = 0.0) -> Array:
    """The largest violation of the equations of the step from q0 to q1.

    A value far above the rounding error says that Newton's method failed.
    """
    balance = (p0 + group_D1(group, Ld, q0, q1, h)
               + force.left(q0, q1, h, u)
               + constraint_jacobian(group, phi, q0).T @ lam)
    return jnp.max(jnp.abs(jnp.concatenate(
        [balance, phi(q1) + compliance * lam])))


def project_momentum(group: LieGroup, lagrangian: Lagrangian,
                     phi: Constraint, q: Element, p: Array) -> Array:
    """Add impulses J^T mu so that the velocity M^{-1} p satisfies J v = 0."""
    J = constraint_jacobian(group, phi, q)
    M = jax.hessian(lagrangian, argnums=1)(q, jnp.zeros(group.dim))
    mu = jnp.linalg.solve(J @ jnp.linalg.solve(M, J.T),
                          -J @ jnp.linalg.solve(M, p))
    return p + J.T @ mu


def constrained_rollout(group: LieGroup, Ld: DiscreteLagrangian,
                        phi: Constraint, q0: Element, p0: Array, h: float,
                        steps: int, force: DiscreteForce = NoForce(),
                        controls: Array | None = None,
                        compliance: float = 0.0,
                        iterations: int = NEWTON_ITERATIONS):
    """The trajectory (q_0 .. q_N, p_0 .. p_N) and the impulses lam_k."""
    if controls is None:
        controls = jnp.zeros(steps)

    def advance(state, u):
        q, p, lam = constrained_step(group, Ld, phi, *state, h, force, u,
                                     compliance, iterations)
        return (q, p), (q, p, lam)

    _, (qs, ps, lams) = jax.lax.scan(advance, (q0, p0), controls)
    prepend = lambda first, rest: jnp.concatenate([first[None], rest])
    return jax.tree.map(prepend, q0, qs), prepend(p0, ps), lams


# Joints: functions of the poses (R, x) of a parent and a child body.

def anchor(pose, a: Array) -> Array:
    """The world position of the point `a` of a body."""
    return pose[1] + pose[0] @ a


@model
class Free:
    """No constraint: the child moves freely."""
    dim: int = static(0)

    def __call__(self, parent, child) -> Array:
        return jnp.zeros(0)


@model
class Rod:
    """Keeps two points at a fixed distance."""
    a: Array
    b: Array
    length: float = 1.0
    dim: int = static(1)

    def __call__(self, parent, child) -> Array:
        d = anchor(child, self.b) - anchor(parent, self.a)
        return jnp.array([jnp.linalg.norm(d) - self.length])


@model
class BallJoint:
    """Joins the point `a` of the parent to the point `b` of the child."""
    a: Array
    b: Array
    dim: int = static(3)

    def __call__(self, parent, child) -> Array:
        return anchor(child, self.b) - anchor(parent, self.a)


def normals(axis: Array) -> Array:
    """Two unit vectors perpendicular to `axis`, one per row."""
    helper = jnp.where(jnp.abs(axis[0]) < 0.9, jnp.array([1.0, 0.0, 0.0]),
                       jnp.array([0.0, 1.0, 0.0]))
    first = jnp.cross(axis, helper)
    first /= jnp.linalg.norm(first)
    return jnp.stack([first, jnp.cross(axis, first) / jnp.linalg.norm(axis)])


@model
class Hinge:
    """A ball joint whose bodies share one axis.

    `axis` has the same coordinates in the parent and in the child when the
    joint angle is zero.
    """
    a: Array
    b: Array
    axis: Array
    dim: int = static(5)

    def __call__(self, parent, child) -> Array:
        point = anchor(child, self.b) - anchor(parent, self.a)
        tilt = normals(self.axis) @ parent[0].T @ child[0] @ self.axis
        return jnp.concatenate([point, tilt])


@model
class Slider:
    """The child translates along `axis` of the parent and does not turn."""
    a: Array
    b: Array
    axis: Array
    dim: int = static(5)

    def __call__(self, parent, child) -> Array:
        relative = parent[0].T @ child[0]
        offset = parent[0].T @ (anchor(child, self.b)
                                - anchor(parent, self.a))
        twist = 0.5 * jnp.array([relative[2, 1] - relative[1, 2],
                                 relative[0, 2] - relative[2, 0],
                                 relative[1, 0] - relative[0, 1]])
        return jnp.concatenate([normals(self.axis) @ offset, twist])


@model
class Weld:
    """The child is fixed to the parent."""
    a: Array
    b: Array
    dim: int = static(6)

    def __call__(self, parent, child) -> Array:
        relative = parent[0].T @ child[0]
        twist = 0.5 * jnp.array([relative[2, 1] - relative[1, 2],
                                 relative[0, 2] - relative[2, 0],
                                 relative[1, 0] - relative[0, 1]])
        return jnp.concatenate([
            anchor(child, self.b) - anchor(parent, self.a), twist])
