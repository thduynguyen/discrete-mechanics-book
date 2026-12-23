"""Lie groups: configuration spaces whose elements multiply (Chapter 11).

An element of a group is an array or a tuple of arrays. Velocities,
variations and momenta are arrays of shape (dim,) in the body frame, with
the rotational part first, as in GTSAM.
"""
import jax
import jax.numpy as jnp
from jax import Array

from .protocols import LieGroup
from .tree import model, static


def hat(w: Array) -> Array:
    """The skew-symmetric matrix with hat(w) @ x = cross(w, x)."""
    return jnp.array([[0.0, -w[2], w[1]],
                      [w[2], 0.0, -w[0]],
                      [-w[1], w[0], 0.0]])


def vee(W: Array) -> Array:
    """The inverse of `hat`."""
    return jnp.array([W[2, 1], W[0, 2], W[1, 0]])


def _even(s, series, closed):
    """An even function of an angle, given its square s.

    The closed form divides by the angle, so small angles use the Taylor
    series; the inner `where` keeps derivatives finite at zero.
    """
    small = s < 1e-2
    value = 0.0
    for coefficient in reversed(series):
        value = value * s + coefficient
    safe = jnp.where(small, 1.0, s)
    return jnp.where(small, value, closed(jnp.sqrt(safe)))


def sinc(s):
    """sin(a) / a with s = a^2."""
    return _even(s, (1.0, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880),
                 lambda a: jnp.sin(a) / a)


def cosc(s):
    """(1 - cos(a)) / a^2 with s = a^2."""
    return _even(s, (1 / 2, -1 / 24, 1 / 720, -1 / 40320, 1 / 3628800),
                 lambda a: (1 - jnp.cos(a)) / a ** 2)


def tanc(s):
    """(a - sin(a)) / a^3 with s = a^2."""
    return _even(s, (1 / 6, -1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800),
                 lambda a: (a - jnp.sin(a)) / a ** 3)


@model
class Euclidean:
    """The vectors of R^n under addition: the flat coordinates of Part I."""
    dim: int = static(3)

    def identity(self) -> Array:
        return jnp.zeros(self.dim)

    def compose(self, a: Array, b: Array) -> Array:
        return a + b

    def inverse(self, a: Array) -> Array:
        return -a

    def exp(self, w: Array) -> Array:
        return w

    def log(self, a: Array) -> Array:
        return a

    def Ad(self, a: Array) -> Array:
        return jnp.eye(self.dim)


@model
class SO3:
    """Rotation matrices. The body velocity is the angular velocity."""
    dim: int = static(3)

    def identity(self) -> Array:
        return jnp.eye(3)

    def compose(self, a: Array, b: Array) -> Array:
        return a @ b

    def inverse(self, a: Array) -> Array:
        return a.T

    def exp(self, w: Array) -> Array:
        W, s = hat(w), jnp.dot(w, w)
        return jnp.eye(3) + sinc(s) * W + cosc(s) * W @ W

    def log(self, a: Array) -> Array:
        w = 0.5 * vee(a - a.T)                      # sin(angle) times axis
        s, cosine = jnp.dot(w, w), 0.5 * (jnp.trace(a) - 1.0)
        small = (s < 1e-2) & (cosine > 0)
        series = 1 + s * (1 / 6 + s * (3 / 40 + s * (5 / 112 + s * (
            35 / 1152 + s * 63 / 2816))))
        sine = jnp.sqrt(jnp.where(small, 1.0, s))
        return w * jnp.where(small, series, jnp.arctan2(sine, cosine) / sine)

    def Ad(self, a: Array) -> Array:
        return a


@model
class SE3:
    """Rigid transformations (R, x). The body velocity is (omega, nu)."""
    dim: int = static(6)

    def identity(self):
        return jnp.eye(3), jnp.zeros(3)

    def compose(self, a, b):
        return a[0] @ b[0], a[0] @ b[1] + a[1]

    def inverse(self, a):
        return a[0].T, -a[0].T @ a[1]

    def exp(self, w: Array):
        W, s = hat(w[:3]), jnp.dot(w[:3], w[:3])
        V = jnp.eye(3) + cosc(s) * W + tanc(s) * W @ W
        return SO3().exp(w[:3]), V @ w[3:]

    def log(self, a) -> Array:
        w = SO3().log(a[0])
        W, s = hat(w), jnp.dot(w, w)
        V = jnp.eye(3) + cosc(s) * W + tanc(s) * W @ W
        return jnp.concatenate([w, jnp.linalg.solve(V, a[1])])

    def Ad(self, a) -> Array:
        R, x = a
        return jnp.block([[R, jnp.zeros((3, 3))], [hat(x) @ R, R]])


@model
class Product:
    """Pairs (a, b) that multiply independently of each other."""
    first: LieGroup = static()
    second: LieGroup = static()

    @property
    def dim(self) -> int:
        return self.first.dim + self.second.dim

    def _split(self, w: Array):
        return w[:self.first.dim], w[self.first.dim:]

    def identity(self):
        return self.first.identity(), self.second.identity()

    def compose(self, a, b):
        return self.first.compose(a[0], b[0]), self.second.compose(a[1], b[1])

    def inverse(self, a):
        return self.first.inverse(a[0]), self.second.inverse(a[1])

    def exp(self, w: Array):
        u, v = self._split(w)
        return self.first.exp(u), self.second.exp(v)

    def log(self, a) -> Array:
        return jnp.concatenate([self.first.log(a[0]), self.second.log(a[1])])

    def Ad(self, a) -> Array:
        return jax.scipy.linalg.block_diag(self.first.Ad(a[0]),
                                           self.second.Ad(a[1]))


@model
class Power:
    """n elements of one group, stored with a leading axis of length n."""
    base: LieGroup = static()
    n: int = static()

    @property
    def dim(self) -> int:
        return self.n * self.base.dim

    def _rows(self, w: Array) -> Array:
        return w.reshape(self.n, self.base.dim)

    def identity(self):
        return jax.tree.map(lambda leaf: jnp.stack([leaf] * self.n),
                            self.base.identity())

    def compose(self, a, b):
        return jax.vmap(self.base.compose)(a, b)

    def inverse(self, a):
        return jax.vmap(self.base.inverse)(a)

    def exp(self, w: Array):
        return jax.vmap(self.base.exp)(self._rows(w))

    def log(self, a) -> Array:
        return jax.vmap(self.base.log)(a).reshape(-1)

    def Ad(self, a) -> Array:
        return jax.scipy.linalg.block_diag(*jax.vmap(self.base.Ad)(a))


def body_group() -> Product:
    """The group of one rigid body in Parts III to V: SO(3) x R^3."""
    return Product(SO3(), Euclidean(3))


# Retractions: maps from the Lie algebra to the group.

@model
class Exponential:
    """The exponential map of a group: constant velocity for unit time."""
    group: LieGroup = static()

    def __call__(self, w: Array):
        return self.group.exp(w)

    def inverse(self, a) -> Array:
        return self.group.log(a)


@model
class Cayley:
    """cay(w) = (I - W/2)^{-1} (I + W/2) on SO(3), with W = hat(w)."""
    group: LieGroup = static(SO3())

    def __call__(self, w: Array) -> Array:
        W = hat(w)
        scale = 1.0 / (1.0 + 0.25 * jnp.dot(w, w))
        return jnp.eye(3) + scale * (W + 0.5 * W @ W)

    def inverse(self, a: Array) -> Array:
        return 2.0 * vee(a - a.T) / (1.0 + jnp.trace(a))


@model
class PairRetraction:
    """A retraction on each factor of a product group."""
    first: object = static()
    second: object = static()

    @property
    def group(self) -> Product:
        return Product(self.first.group, self.second.group)

    def __call__(self, w: Array):
        d = self.first.group.dim
        return self.first(w[:d]), self.second(w[d:])

    def inverse(self, a) -> Array:
        return jnp.concatenate([self.first.inverse(a[0]),
                                self.second.inverse(a[1])])


@model
class PowerRetraction:
    """One retraction applied to each of the n elements of a power group."""
    base: object = static()
    n: int = static()

    @property
    def group(self) -> Power:
        return Power(self.base.group, self.n)

    def __call__(self, w: Array):
        return jax.vmap(self.base)(w.reshape(self.n, -1))

    def inverse(self, a) -> Array:
        return jax.vmap(self.base.inverse)(a).reshape(-1)
