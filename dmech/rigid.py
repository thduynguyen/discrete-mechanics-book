"""Rigid bodies: Lagrangians on SO(3), SE(3) and SO(3) x R^3 (Chapter 10)."""
import jax
import jax.numpy as jnp
from jax import Array

from .groups import hat
from .tree import model


def box_inertia(m: float, sides: Array) -> Array:
    """The inertia matrix of a uniform box about its centre of mass."""
    s = jnp.asarray(sides) ** 2
    return m / 12.0 * jnp.diag(jnp.sum(s) - s)


@model
class FreeRotation:
    """L(R, w) = w . I w / 2 on SO(3)."""
    inertia: Array

    def __call__(self, q: Array, v: Array) -> Array:
        return 0.5 * jnp.dot(v, self.inertia @ v)


@model
class HeavyTop:
    """A rigid body that turns about a fixed point under gravity.

    `inertia` is taken about the fixed point, and `lever` is the vector from
    the fixed point to the centre of mass in the body frame.
    """
    inertia: Array
    lever: Array
    m: float = 1.0
    g: float = 9.81

    def __call__(self, q: Array, v: Array) -> Array:
        height = (q @ self.lever)[2]
        return 0.5 * jnp.dot(v, self.inertia @ v) - self.m * self.g * height


@model
class RigidBody:
    """L(q, v) for a pose q = (R, x) and a velocity v = (omega, nu).

    The kinetic energy has the same form whether nu is the velocity of the
    centre of mass in the body frame, on SE(3), or in the fixed frame, on
    SO(3) x R^3.
    """
    m: float
    inertia: Array
    g: float = 9.81

    def __call__(self, q, v: Array) -> Array:
        omega, nu = v[:3], v[3:]
        kinetic = 0.5 * (jnp.dot(omega, self.inertia @ omega)
                         + self.m * jnp.dot(nu, nu))
        return kinetic - self.m * self.g * q[1][2]


@model
class MoserVeselov:
    """L_d(R0, R1) = tr((I - R0^T R1) I_d) / h, with I_d = tr(I)/2 - I."""
    inertia: Array

    def __call__(self, q0: Array, q1: Array, h: float) -> Array:
        dual = 0.5 * jnp.trace(self.inertia) * jnp.eye(3) - self.inertia
        return jnp.trace((jnp.eye(3) - q0.T @ q1) @ dual) / h


def cayley_momentum(inertia: Array, w: Array, h: float) -> Array:
    """The momentum at the start of a step with angular velocity w."""
    p = inertia @ w
    return p + 0.5 * h * jnp.cross(w, p) + 0.25 * h ** 2 * jnp.dot(w, p) * w


def inverse3(A: Array) -> Array:
    """The inverse of a 3 x 3 matrix by Cramer's rule.

    For many small matrices, it is faster than a general routine.
    """
    a, b, c = A[:, 0], A[:, 1], A[:, 2]
    rows = jnp.stack([jnp.cross(b, c), jnp.cross(c, a), jnp.cross(a, b)])
    return rows / jnp.dot(a, rows[0])


def cayley_velocity(inertia: Array, p: Array, h: float,
                    iterations: int = 6) -> Array:
    """The angular velocity whose Cayley step starts with momentum p."""
    def newton(w, _):
        m = inertia @ w
        jacobian = (inertia + 0.5 * h * (hat(w) @ inertia - hat(m))
                    + 0.25 * h ** 2 * (jnp.dot(w, m) * jnp.eye(3)
                                       + 2.0 * jnp.outer(w, m)))
        residual = cayley_momentum(inertia, w, h) - p
        return w - inverse3(jacobian) @ residual, None

    start = inverse3(inertia) @ p
    return jax.lax.scan(newton, start, None, length=iterations)[0]
