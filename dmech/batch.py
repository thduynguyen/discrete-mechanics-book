"""The time step in closed form, for many simulations at once (Chapter 24).

`batch_step` equals `contact_step` for bodies without joints, with the Cayley
map and the trapezoidal rule. It differentiates nothing, and outside the
contact solver it solves no system larger than 3 x 3.
"""
from dataclasses import replace

import jax
import jax.numpy as jnp
from jax import Array

from .contact import NORMAL, ContactProblem, Contacts
from .groups import hat, sinc
from .protocols import ContactGeometry, ContactLaw, ContactSolver, LieGroup
from .rigid import cayley_momentum, cayley_velocity, inverse3
from .tree import model, static


@model
class UnitQuaternion:
    """Rotations as unit vectors (w, x, y, z) of R^4.

    q and -q are the same rotation. Four numbers replace the nine of a
    rotation matrix, and one division restores the length.
    """
    dim: int = static(3)

    def identity(self) -> Array:
        return jnp.array([1.0, 0.0, 0.0, 0.0])

    def compose(self, a: Array, b: Array) -> Array:
        real = a[0] * b[0] - jnp.dot(a[1:], b[1:])
        return jnp.concatenate([
            real[None], a[0] * b[1:] + b[0] * a[1:] + jnp.cross(a[1:], b[1:])])

    def inverse(self, a: Array) -> Array:
        return jnp.concatenate([a[:1], -a[1:]])

    def exp(self, w: Array) -> Array:
        s = 0.25 * jnp.dot(w, w)                    # half the angle, squared
        half = jnp.sqrt(jnp.where(s > 0.0, s, 1.0))
        cosine = jnp.where(s > 0.0, jnp.cos(half), 1.0)
        return jnp.concatenate([cosine[None], 0.5 * sinc(s) * w])

    def log(self, a: Array) -> Array:
        a = jnp.where(a[0] < 0.0, -a, a)            # the shorter rotation
        s = jnp.dot(a[1:], a[1:])
        sine = jnp.sqrt(jnp.where(s > 0.0, s, 1.0))
        ratio = jnp.where(s > 1e-16, jnp.arctan2(sine, a[0]) / sine, 1.0)
        return 2.0 * ratio * a[1:]

    def Ad(self, a: Array) -> Array:
        return rotation(a)


def rotation(a: Array) -> Array:
    """The rotation matrix of a unit quaternion."""
    v = a[1:]
    return ((a[0] ** 2 - jnp.dot(v, v)) * jnp.eye(3, dtype=a.dtype)
            + 2.0 * jnp.outer(v, v) + 2.0 * a[0] * hat(v))


@model
class QuaternionCayley:
    """The Cayley map of SO(3): the vector (1, w / 2) divided by its length."""
    group: LieGroup = static(UnitQuaternion())

    def __call__(self, w: Array) -> Array:
        a = jnp.concatenate([jnp.ones(1, w.dtype), 0.5 * w])
        return a / jnp.sqrt(jnp.dot(a, a))

    def inverse(self, a: Array) -> Array:
        return 2.0 * a[1:] / a[0]


@model
class State:
    """n bodies in 13 n numbers. A batch adds leading axes."""
    quat: Array                                # shape (n, 4)
    x: Array                                   # shape (n, 3)
    spin: Array                                # body angular momentum, (n, 3)
    push: Array                                # linear momentum, (n, 3)


@model
class DrivenBodies:
    """n rigid bodies in principal axes, some of them driven by servos.

    A servo pulls the centre of its body to a target with the force
    k (target - x) - d (velocity). A body that must not turn, such as a
    fingertip, gets a large moment of inertia.
    """
    m: Array                                   # shape (n,)
    inertia: Array                             # shape (n, 3)
    k: Array                                   # shape (n,)
    d: Array                                   # shape (n,)
    g: Array                                   # shape (n,)

    def pull(self, x: Array, target: Array) -> Array:
        """The forces on the centres that depend on the position only."""
        weight = (self.m * self.g)[:, None] * jnp.array([0.0, 0.0, 1.0],
                                                        x.dtype)
        return self.k[:, None] * (target - x) - weight


@model
class Closest:
    """The m contacts of a geometry that have the smallest gaps.

    The solver then works on m contacts, however many pairs could touch.
    """
    geometry: ContactGeometry
    m: int = static()

    def __call__(self, q) -> Contacts:
        contacts = self.geometry(q)
        _, keep = jax.lax.top_k(-contacts.gap, self.m)
        return jax.tree.map(lambda leaf: leaf[keep], contacts)


def matrix_gauss_seidel(problem: ContactProblem,
                        iterations: int = 20) -> Array:
    """The sweeps of `gauss_seidel`, written with the matrix W.

    An update costs 9 m products instead of 6 d. For a few contacts between
    several bodies, this is less.
    """
    m, mu = problem.m, problem.mu
    W = (problem.W + jnp.diag(jnp.tile(problem.G, m))).reshape(m, 3, m, 3)
    offset = problem.J @ problem.v_free + problem.b
    step = 1.0 / problem.scale()

    def contact(lam, i):
        w = jnp.einsum("anb,nb->a", W[i], lam) + offset[i]
        w = w + problem.beta * mu[i] * problem.cone.slip(w) * NORMAL
        new = problem.cone.project(lam[i] - step[i] * w, mu[i])
        return lam.at[i].set(new), None

    def sweep(lam, _):
        return jax.lax.scan(contact, lam, jnp.arange(m))[0], None

    return jax.lax.scan(sweep, jnp.zeros((m, 3)), None,
                        length=iterations)[0]


def step_velocity(bodies: DrivenBodies, s: State, target: Array, h: float,
                  iterations: int) -> tuple[Array, Array]:
    """The angular and linear velocity of the step without contact."""
    omega = jax.vmap(lambda I, p: cayley_velocity(jnp.diag(I), p, h,
                                                  iterations))(
        bodies.inertia, s.spin)
    nu = (s.push + 0.5 * h * bodies.pull(s.x, target)) / (
        bodies.m + 0.5 * h * bodies.d)[:, None]
    return omega, nu


def body_response(bodies: DrivenBodies, omega: Array, h: float) -> Array:
    """The change of the step velocity per unit impulse, (6 n, 6 n)."""
    def one(m, d, I, w):
        p, eye = I * w, jnp.eye(3, dtype=w.dtype)
        turning = (jnp.diag(I) + 0.25 * h * hat(w) * (I[None, :] - I[:, None])
                   + 0.25 * h * h * (jnp.dot(w, p) * eye + jnp.outer(w, p)
                                     + jnp.outer(p, w)))
        zero = jnp.zeros((3, 3), w.dtype)
        return jnp.block([[inverse3(turning), zero],
                          [zero, eye / (m + 0.5 * h * d)]])

    blocks = jax.vmap(one)(bodies.m, bodies.d, bodies.inertia, omega)
    return jax.scipy.linalg.block_diag(*blocks)


def batch_step(bodies: DrivenBodies, geometry: ContactGeometry,
               law: ContactLaw, solver: ContactSolver, s: State,
               target: Array, h: float, iterations: int = 3):
    """One time step. Returns the new state, the impulses and the error."""
    n = bodies.m.shape[0]
    omega, nu = step_velocity(bodies, s, target, h, iterations)
    v = jnp.concatenate([omega, nu], axis=1).reshape(-1)
    response = body_response(bodies, omega, h)
    contacts = geometry((jax.vmap(rotation)(s.quat), s.x))
    before = jnp.concatenate([s.spin, s.push], axis=1).reshape(-1)
    contacts = replace(contacts,
                       approach=contacts.J[:, 0] @ (response @ before))
    G, b = law.terms(contacts, h)
    problem = ContactProblem(response, v, contacts.J, G, b, contacts.mu,
                             law.beta, law.cone)
    lam = solver(problem)
    kick = (problem.rows.T @ lam.reshape(-1)).reshape(n, 6)
    s = State(s.quat, s.x, s.spin + kick[:, :3], s.push + kick[:, 3:])
    omega, nu = step_velocity(bodies, s, target, h, iterations)
    x = s.x + h * nu
    turn = jax.vmap(QuaternionCayley())(h * omega)
    quat = jax.vmap(UnitQuaternion().compose)(s.quat, turn)
    quat = quat / jnp.linalg.norm(quat, axis=1, keepdims=True)
    spin = jax.vmap(lambda I, w: cayley_momentum(jnp.diag(I), w, -h))(
        bodies.inertia, omega)
    push = bodies.m[:, None] * nu + 0.5 * h * (
        bodies.pull(x, target) - bodies.d[:, None] * nu)
    return State(quat, x, spin, push), lam, problem.error(lam)


def batch_rollout(bodies: DrivenBodies, geometry: ContactGeometry,
                  law: ContactLaw, solver: ContactSolver, s: State,
                  targets: Array, h: float, iterations: int = 3):
    """The states after every step, the impulses and the errors."""
    def advance(s, target):
        s, lam, error = batch_step(bodies, geometry, law, solver, s, target,
                                   h, iterations)
        return s, (s, lam, error)

    return jax.lax.scan(advance, s, targets)[1]
