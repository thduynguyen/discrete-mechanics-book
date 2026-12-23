"""Contact: cones, contact laws and the contact problem of one time step
(Chapters 18 to 20 and 22).

A contact is described in its own frame: component 0 is the normal, and
components 1 and 2 are tangential. An impulse lam pushes the second body away
from the first, and w is the velocity of the second body relative to the
first at the contact. The contact problem of a step is to find the impulses
with

    w = J v + G lam + b,        M (v - v_free) = J^T lam,
    lam in K,   w + beta mu |w_t| e_n in K*,   lam . (w + ...) = 0.
"""
import jax.numpy as jnp
import numpy as np
from jax import Array

from .protocols import Cone
from .tree import model

NORMAL = np.array([1.0, 0.0, 0.0])


def _norm(x: Array) -> Array:
    """The Euclidean norm of the last axis, with derivative 0 at 0."""
    s = jnp.sum(x * x, axis=-1)
    safe = jnp.where(s > 0.0, s, 1.0)
    return jnp.where(s > 0.0, jnp.sqrt(safe), 0.0)


# Cones of admissible impulses. Every array has shape (..., 3).

@model
class FrictionCone:
    """lam_n >= 0 and |lam_t| <= mu lam_n: Coulomb's friction cone."""

    def project(self, x: Array, mu: Array) -> Array:
        """The point of the cone nearest to x."""
        n, t = x[..., 0], x[..., 1:]
        s = _norm(t)
        # The nearest point of the boundary has the normal component a.
        a = (n + mu * s) / (1.0 + mu ** 2)
        ratio = jnp.where(s > 0.0, mu * a / jnp.where(s > 0.0, s, 1.0), 0.0)
        edge = jnp.concatenate([a[..., None], ratio[..., None] * t], axis=-1)
        inside, behind = (n >= 0.0) & (s <= mu * n), mu * s <= -n
        return jnp.where(inside[..., None], x,
                         jnp.where(behind[..., None], 0.0, edge))

    def slip(self, w: Array) -> Array:
        """The norm of w_t whose multiple mu |w_t| bounds the dual cone."""
        return _norm(w[..., 1:])


@model
class FrictionPyramid:
    """lam_n >= 0 and |lam_1| + |lam_2| <= mu lam_n: a cone with four
    edges."""

    def project(self, x: Array, mu: Array) -> Array:
        n, t = x[..., 0], x[..., 1:]
        a = jnp.abs(t)
        big, small = jnp.max(a, axis=-1), jnp.min(a, axis=-1)
        # Nearest point of the face |t1| + |t2| = mu n, of an edge, and of
        # the tip, in the coordinates (big, small).
        d = (big + small - mu * n) / (2.0 + mu ** 2)
        face = jnp.stack([n + mu * d, big - d, small - d], axis=-1)
        c = (n + mu * big) / (1.0 + mu ** 2)
        edge = jnp.stack([c, mu * c, jnp.zeros_like(c)], axis=-1)
        inside, behind = (n >= 0.0) & (big + small <= mu * n), mu * big <= -n
        y = jnp.where((small - d >= 0.0)[..., None], face, edge)
        y = jnp.where(behind[..., None], 0.0, y)
        y = jnp.where(inside[..., None],
                      jnp.stack([n, big, small], axis=-1), y)
        first = a[..., 0] >= a[..., 1]
        t1 = jnp.where(first, y[..., 1], y[..., 2]) * jnp.sign(t[..., 0])
        t2 = jnp.where(first, y[..., 2], y[..., 1]) * jnp.sign(t[..., 1])
        return jnp.stack([y[..., 0], t1, t2], axis=-1)

    def slip(self, w: Array) -> Array:
        return jnp.max(jnp.abs(w[..., 1:]), axis=-1)


@model
class Frictionless:
    """lam_n >= 0 and lam_t = 0."""

    def project(self, x: Array, mu: Array) -> Array:
        return jnp.maximum(x[..., :1], 0.0) * NORMAL

    def slip(self, w: Array) -> Array:
        return jnp.zeros_like(w[..., 0])


@model
class Contacts:
    """The contacts of one configuration, in a fixed number m.

    J maps the body velocities to the relative velocities in the contact
    frames, and `approach` is the normal velocity before the step.
    """
    gap: Array                                 # shape (m,)
    J: Array                                   # shape (m, 3, d)
    mu: Array                                  # shape (m,)
    approach: Array | float = 0.0


# Contact laws: the compliance G, the offset b and the switch beta.

@model
class RigidContact:
    """No compliance: the gap at the end of the step is not negative.

    beta = 1 gives Coulomb's law, beta = 0 its convex relaxation.
    """
    beta: float = 1.0
    cone: Cone = FrictionCone()

    def terms(self, contacts: Contacts, h: float) -> tuple[Array, Array]:
        zero = jnp.zeros_like(contacts.gap)
        return jnp.zeros(3), jnp.stack([contacts.gap / h, zero, zero], axis=-1)


@model
class BouncingContact:
    """Newton's impact law with the coefficient of restitution e.

    A contact acts in the step after its gap has closed (Moreau).
    """
    e: float = 0.5
    beta: float = 1.0
    cone: Cone = FrictionCone()

    def terms(self, contacts: Contacts, h: float) -> tuple[Array, Array]:
        zero = jnp.zeros_like(contacts.gap)
        normal = jnp.where(contacts.gap <= 0.0, self.e * contacts.approach,
                           1e6)
        return jnp.zeros(3), jnp.stack([normal, zero, zero], axis=-1)


@model
class CompliantContact:
    """A spring k and a damper d along the normal, a damper dt along the
    tangent, all evaluated at the end of the step."""
    k: float = 1e5
    d: float = 1e2
    dt: float = 1e4
    beta: float = 0.0
    cone: Cone = FrictionCone()

    def terms(self, contacts: Contacts, h: float) -> tuple[Array, Array]:
        G = jnp.array([1.0 / (h * (h * self.k + self.d)),
                       1.0 / (h * self.dt), 1.0 / (h * self.dt)])
        zero = jnp.zeros_like(contacts.gap)
        return G, jnp.stack([contacts.gap / (h + self.d / self.k), zero,
                             zero], axis=-1)


@model
class ContactProblem:
    """The data of the contact problem: w = J v + G lam + b."""
    response: Array                            # M^{-1}, shape (d, d)
    v_free: Array                              # shape (d,)
    J: Array                                   # shape (m, 3, d)
    G: Array                                   # shape (3,)
    b: Array                                   # shape (m, 3)
    mu: Array                                  # shape (m,)
    beta: float = 1.0
    cone: Cone = FrictionCone()

    @property
    def m(self) -> int:
        return self.J.shape[0]

    @property
    def rows(self) -> Array:
        """J as one matrix of shape (3 m, d)."""
        return self.J.reshape(-1, self.J.shape[-1])

    @property
    def W(self) -> Array:
        """The Delassus matrix J M^{-1} J^T, shape (3 m, 3 m)."""
        return self.rows @ self.response @ self.rows.T

    def velocity(self, lam: Array) -> Array:
        """v = v_free + M^{-1} J^T lam."""
        return self.v_free + self.response @ (self.rows.T @ lam.reshape(-1))

    def slack(self, lam: Array) -> Array:
        """w + beta mu |w_t| e_n, the quantity that must lie in K*."""
        w = self.J @ self.velocity(lam) + self.G * lam + self.b
        return w + (self.beta * self.mu * self.cone.slip(w))[:, None] * NORMAL

    def active(self, lam: Array) -> Array:
        """The contacts that press, those with an impulse and no slack."""
        return self.scale() * lam[:, 0] > self.slack(lam)[:, 0]

    def scale(self) -> Array:
        """A bound for the largest eigenvalue of each contact's 3 x 3 block.

        It is the largest absolute row sum, which is exact when the block is
        diagonal.
        """
        blocks = jnp.einsum("mia,ab,mjb->mij", self.J, self.response, self.J)
        return jnp.max(jnp.sum(jnp.abs(blocks + jnp.diag(self.G)), axis=-1),
                       axis=-1)

    def error(self, lam: Array) -> Array:
        """The largest violation of the contact law, in m/s."""
        s = self.scale()[:, None]
        nearest = self.cone.project(lam - self.slack(lam) / s, self.mu)
        return jnp.max(jnp.abs(s * (lam - nearest)))
