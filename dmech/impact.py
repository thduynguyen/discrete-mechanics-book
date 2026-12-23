"""The time step with impact nodes (Chapter 28)."""
from dataclasses import replace

import jax
import jax.numpy as jnp
from jax import Array

from .constraints import constrained_step, constraint_jacobian
from .contact import NORMAL, ContactProblem, RigidContact
from .forces import NoForce
from .geometry import Unconstrained, contact_problem, contact_step
from .integrator import NEWTON_ITERATIONS
from .protocols import (
    Constraint, ContactGeometry, ContactLaw, ContactSolver, DiscreteForce,
    Element, LieGroup)

FAST = 1e3                 # an offset (m/s) that switches a contact off


def only(problem: ContactProblem, chosen: Array) -> ContactProblem:
    """The contact problem in which only the chosen contacts act."""
    return replace(problem, b=jnp.where(chosen[:, None], problem.b,
                                        FAST * NORMAL))


def first_zero(function, start: Array, end: Array, length: float,
               tolerance: float = 1e-12,
               limit: int = 40) -> tuple[Array, Array]:
    """A zero of a function on [0, length] with the end values start > 0 > end.

    A secant method that keeps the zero between two points (Illinois method).
    Returns the zero and the number of evaluations.
    """
    def unfinished(state):
        return (jnp.abs(state[5]) > tolerance) & (state[6] < limit)

    def improve(state):
        a, fa, b, fb, _, _, count, last = state
        s = (a * fb - b * fa) / (fb - fa)
        fs = function(s)
        left = fs > 0.0
        # A point that stays twice counts half, so both points move.
        fb = jnp.where(left, jnp.where(last == 1, 0.5 * fb, fb), fs)
        fa = jnp.where(left, fs, jnp.where(last == -1, 0.5 * fa, fa))
        a, b = jnp.where(left, s, a), jnp.where(left, b, s)
        return a, fa, b, fb, s, fs, count + 1, jnp.where(left, 1, -1)

    b = jnp.asarray(length)
    state = (jnp.zeros(()), start, b, end, b, end, 0, 0)
    state = jax.lax.while_loop(unfinished, improve, state)
    return state[4], state[6]


def impulse(group: LieGroup, Ld, phi: Constraint, geometry: ContactGeometry,
            law: ContactLaw, solver: ContactSolver, q: Element, p: Array,
            chosen: Array) -> tuple[Array, Array]:
    """The contact law at one instant. Returns p + J^T lam and who presses."""
    d = group.dim
    mass = jax.hessian(Ld.lagrangian, argnums=1)(q, jnp.zeros(d))
    J = constraint_jacobian(group, phi, q)
    system = jnp.block([[mass, J.T], [J, jnp.zeros((phi.dim, phi.dim))]])
    response = jnp.linalg.inv(system)[:d, :d]
    contacts = geometry(q)
    v = response @ p
    contacts = replace(contacts, gap=jnp.zeros_like(contacts.gap),
                       approach=contacts.J[:, 0] @ v)
    G, b = law.terms(contacts, 1.0)
    problem = only(ContactProblem(response, v, contacts.J, G, b, contacts.mu,
                                  law.beta, law.cone), chosen)
    lam = solver(problem)
    p = p + problem.rows.T @ lam.reshape(-1)
    # A contact that bounces presses during the impact and is open after it.
    leaves = contacts.J[:, 0] @ (response @ p) > 1e-9
    return p, chosen & problem.active(lam) & ~leaves


def impact_step(group: LieGroup, Ld, geometry: ContactGeometry,
                law: ContactLaw, solver: ContactSolver, q0: Element,
                p0: Array, closed: Array, h: float,
                phi: Constraint = Unconstrained(),
                force: DiscreteForce = NoForce(), u: Array = 0.0,
                iterations: int = NEWTON_ITERATIONS, events: int = 4,
                touching: float = 1e-9):
    """One time step that is divided at the impacts.

    `closed` marks the contacts that press at the start. Returns
    (q1, p1, closed, times) with the times of the impacts after the start of
    the step, which are infinite if fewer than `events` impacts occur. The
    ordinary contact step covers the time after the last event that fits.
    """
    rigid = RigidContact(law.beta, law.cone)

    def advance(q, p, duration, closed):
        problem = only(contact_problem(
            group, Ld, phi, geometry, rigid, q, p, duration, force, u,
            iterations, centred=True), closed)
        lam = solver(problem)
        q, p, _ = constrained_step(
            group, Ld, phi, q, p + problem.rows.T @ lam.reshape(-1), duration,
            force, u, iterations=iterations)
        return q, p, closed & problem.active(lam)

    def open_gap(q, closed):
        return jnp.min(jnp.where(closed, jnp.inf, geometry(q).gap))

    def event(state):
        q, p, closed, left, times, count, _ = state
        whole = advance(q, p, left, closed)
        gap = open_gap(whole[0], closed)

        def finish():
            return (*whole, 0.0, times, count, True)

        def divide():
            part, _ = first_zero(
                lambda s: open_gap(advance(q, p, s, closed)[0], closed),
                open_gap(q, closed), gap, left)
            at, arriving, _ = advance(q, p, part, closed)
            hit = ~closed & (geometry(at).gap < touching)
            arriving, _ = impulse(group, Ld, phi, geometry, rigid, solver, at,
                                  arriving, closed)
            after, new = impulse(group, Ld, phi, geometry, law, solver, at,
                                 arriving, closed | hit)
            time = h - left + part
            return (at, after, new, left - part, times.at[count].set(time),
                    count + 1, False)

        return jax.lax.cond(gap > -touching, finish, divide)

    def unfinished(state):
        return ~state[6] & (state[5] < events)

    state = (q0, p0, closed, jnp.asarray(h), jnp.full(events, jnp.inf), 0,
             False)
    q, p, closed, left, times, count, done = jax.lax.while_loop(
        unfinished, event, state)

    def rest():
        q1, p1, lam, _ = contact_step(
            group, Ld, geometry, law, solver, q, p, left, phi, force, u,
            iterations, centred=True)
        return q1, p1, geometry(q1).gap < touching

    q, p, closed = jax.lax.cond(done, lambda: (q, p, closed), rest)
    return q, p, closed, times
