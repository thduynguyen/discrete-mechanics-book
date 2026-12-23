"""Contact geometry and the time step with joints and contacts
(Chapters 22 and 23)."""
from dataclasses import replace

import jax
import jax.numpy as jnp
from jax import Array

from .constraints import constrained_step, constraint_jacobian
from .contact import ContactProblem, Contacts, _norm
from .forces import NoForce
from .groups import hat
from .integrator import NEWTON_ITERATIONS
from .lie import between, group_D1, tangent
from .mechanism import WORLD, pose_of
from .protocols import (
    ContactGeometry, ContactLaw, ContactSolver, DiscreteForce)
from .tree import model, static


def contact_frame(normal: Array) -> Array:
    """A rotation whose rows are the normal and two tangents."""
    helper = jnp.where(jnp.abs(normal[0]) < 0.9, jnp.array([1.0, 0.0, 0.0]),
                       jnp.array([0.0, 1.0, 0.0]))
    first = helper - jnp.dot(helper, normal) * normal
    first = first / _norm(first)
    return jnp.stack([normal, first, jnp.cross(normal, first)])


def contact_jacobian(q, first: int, second: int, point: Array,
                     normal: Array) -> Array:
    """The velocity of `second` relative to `first` at a point, (3, 6 n).

    It is the Jacobian of a ball joint at the point, in the contact frame.
    """
    J = jnp.zeros((3, q[0].shape[0], 6))
    for body, sign in ((first, -1.0), (second, 1.0)):
        if body != WORLD:
            R, x = pose_of(q, body)
            J = J.at[:, body].set(sign * jnp.hstack(
                [-hat(point - x) @ R, jnp.eye(3)]))
    return contact_frame(normal) @ J.reshape(3, -1)


@model
class BoxOnFloor:
    """The eight corners of a box against the plane z = 0."""
    half: Array                                # half of the three sides
    mu: float = 0.5
    body: int = static(0)

    def __call__(self, q) -> Contacts:
        R, x = pose_of(q, self.body)
        signs = jnp.array([[i, j, k] for i in (-1.0, 1.0)
                           for j in (-1.0, 1.0) for k in (-1.0, 1.0)])
        corners = x + (signs * self.half) @ R.T
        up = jnp.array([0.0, 0.0, 1.0])
        J = jax.vmap(lambda c: contact_jacobian(q, WORLD, self.body, c, up))(
            corners)
        return Contacts(corners[:, 2], J, self.mu * jnp.ones(8))


@model
class SpheresOnBox:
    """One contact between a box and each of several spheres."""
    half: Array
    radius: float = 0.01
    mu: float = 0.5
    box: int = static(0)
    spheres: tuple = static((1,))

    def __call__(self, q) -> Contacts:
        R, x = pose_of(q, self.box)
        gaps, rows = [], []
        for sphere in self.spheres:
            center = R.T @ (pose_of(q, sphere)[1] - x)
            nearest = jnp.clip(center, -self.half, self.half)
            apart = _norm(center - nearest)
            # A centre inside the box is pushed out through the closest face.
            depth = jnp.abs(center) - self.half
            face = jnp.argmax(depth)
            outward = jnp.sign(center[face]) * jnp.eye(3)[face]
            outside = apart > 0.0
            normal = jnp.where(outside, (center - nearest)
                               / jnp.where(outside, apart, 1.0), outward)
            gap = jnp.where(outside, apart, depth[face]) - self.radius
            point = jnp.where(outside, nearest,
                              center - depth[face] * outward)
            gaps.append(gap)
            rows.append(contact_jacobian(q, self.box, sphere, x + R @ point,
                                         R @ normal))
        return Contacts(jnp.stack(gaps), jnp.stack(rows),
                        self.mu * jnp.ones(len(gaps)))


@model
class Together:
    """The contacts of several geometries, one after the other."""
    parts: tuple

    def __call__(self, q) -> Contacts:
        contacts = [part(q) for part in self.parts]
        return jax.tree.map(lambda *leaves: jnp.concatenate(leaves),
                            *[replace(c, approach=jnp.zeros_like(c.gap))
                              for c in contacts])


@model
class Unconstrained:
    """A system without joints."""
    dim: int = static(0)

    def __call__(self, q) -> Array:
        return jnp.zeros(0)


def step_response(group, Ld, phi, q0, q1, h: float, force: DiscreteForce,
                  u: Array, v: Array) -> Array:
    """The change of the step velocity v per unit impulse at q0, (d, d).

    Without joints, it is M^{-1} up to a term of order h. The matrix is
    symmetric and positive semidefinite by construction, as the contact
    problem requires. Motions that the joints forbid have no response.
    """
    d = group.dim

    def momentum(e):
        moved = group.compose(q1, group.exp(e))
        return -group_D1(group, Ld, q0, moved, h) - force.left(q0, moved, h, u)

    # A change dv of the velocity displaces q1 by e = h T dv and needs the
    # impulse S dv with S = M + O(h), of which the symmetric part is kept.
    S = h * jax.jacfwd(momentum)(jnp.zeros(d)) @ tangent(Ld.psi, h * v)
    J = constraint_jacobian(group, phi, q0)
    system = jnp.block([[0.5 * (S + S.T), J.T],
                        [J, jnp.zeros((phi.dim, phi.dim))]])
    return jnp.linalg.inv(system)[:d, :d]


def contact_problem(group, Ld, phi, geometry: ContactGeometry,
                    law: ContactLaw, q0, p0: Array, h: float,
                    force: DiscreteForce, u: Array, iterations: int,
                    centred: bool = False) -> ContactProblem:
    """The contact problem of the step that starts at (q0, p0).

    The contact velocity is J(q0) v. With `centred`, its tangential part is
    J(q) v at the middle q of the step, and a sticking contact does not slip
    (Chapter 27).
    """
    free, _, _ = constrained_step(group, Ld, phi, q0, p0, h, force, u,
                                  iterations=iterations)
    v = Ld.psi.inverse(between(group, q0, free)) / h
    response = step_response(group, Ld, phi, q0, free, h, force, u, v)
    contacts = geometry(q0)
    contacts = replace(contacts, approach=contacts.J[:, 0] @ (response @ p0))
    G, b = law.terms(contacts, h)
    if centred:
        # M^{-1} p0 is the mean of the velocities before and after q0, and
        # the velocity before q0 obeyed the contact law.
        before = 2.0 * response @ p0 - v
        middle = group.compose(q0, Ld.psi(0.5 * h * before))
        change = (geometry(middle).J - contacts.J) @ before
        b = b + change.at[:, 0].set(0.0)
    return ContactProblem(response, v, contacts.J, G, b, contacts.mu,
                          law.beta, law.cone)


def contact_step(group, Ld, geometry: ContactGeometry, law: ContactLaw,
                 solver: ContactSolver, q0, p0: Array, h: float,
                 phi=Unconstrained(), force: DiscreteForce = NoForce(),
                 u: Array = 0.0, iterations: int = NEWTON_ITERATIONS,
                 centred: bool = False):
    """One time step with joints phi and contacts.

    Returns (q1, p1, lam, error) with the violation of the contact law in
    m/s. The impulses of the contact problem act at q0. The step that follows
    treats them as known, so its momentum balance is exact for any lam.
    """
    problem = contact_problem(group, Ld, phi, geometry, law, q0, p0, h,
                              force, u, iterations, centred)
    lam = solver(problem)
    q1, p1, _ = constrained_step(
        group, Ld, phi, q0, p0 + problem.rows.T @ lam.reshape(-1), h, force,
        u, iterations=iterations)
    return q1, p1, lam, problem.error(lam)


def contact_rollout(group, Ld, geometry, law, solver, q0, p0: Array,
                    h: float, steps: int, phi=Unconstrained(),
                    force: DiscreteForce = NoForce(),
                    controls: Array | None = None, iterations: int = 6,
                    centred: bool = False):
    """The trajectory (q_0 .. q_N, p_0 .. p_N), the impulses lam_k and the
    error of the contact law in every step."""
    if controls is None:
        controls = jnp.zeros(steps)

    def advance(state, u):
        q, p, lam, error = contact_step(group, Ld, geometry, law, solver,
                                        *state, h, phi, force, u, iterations,
                                        centred)
        return (q, p), (q, p, lam, error)

    _, (qs, ps, lams, errors) = jax.lax.scan(advance, (q0, p0), controls)
    prepend = lambda first, rest: jnp.concatenate([first[None], rest])
    return (jax.tree.map(prepend, q0, qs), prepend(p0, ps), lams, errors)
