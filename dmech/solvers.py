"""Solvers for the contact problem of one time step (Chapter 21).

Each function takes a ContactProblem and returns impulses of shape (m, 3).
"""
import jax
import jax.numpy as jnp
from jax import Array

from .contact import NORMAL, ContactProblem, FrictionCone, _norm


def gauss_seidel(problem: ContactProblem, iterations: int = 100,
                 start: Array | None = None) -> Array:
    """Projected Gauss-Seidel: correct one contact after the other."""
    J, G, mu = problem.J, problem.G, problem.mu
    step = 1.0 / problem.scale()
    spread = jnp.einsum("ab,mib->mai", problem.response, J)   # M^{-1} J_i^T
    lam = jnp.zeros((problem.m, 3)) if start is None else start

    def contact(state, i):
        lam, v = state
        w = J[i] @ v + G * lam[i] + problem.b[i]
        w = w + problem.beta * mu[i] * problem.cone.slip(w) * NORMAL
        new = problem.cone.project(lam[i] - step[i] * w, mu[i])
        return (lam.at[i].set(new), v + spread[i] @ (new - lam[i])), None

    def sweep(state, _):
        return jax.lax.scan(contact, state, jnp.arange(problem.m))

    state = lam, problem.velocity(lam)
    (lam, _), _ = jax.lax.scan(sweep, state, None, length=iterations)
    return lam


def admm(problem: ContactProblem, iterations: int = 300,
         every: int = 25) -> Array:
    """Operator splitting: a linear solve and a projection per iteration.

    One eigendecomposition of W + G gives the solve for every penalty rho,
    so rho can be balanced again after `every` iterations.
    """
    n = 3 * problem.m
    L, Q = jnp.linalg.eigh(problem.W + jnp.diag(jnp.tile(problem.G,
                                                         problem.m)))
    offset = problem.J @ problem.v_free + problem.b

    def size(x):
        return jnp.linalg.norm(x) + 1e-12

    def iterate(state, i):
        z, y, rho = state               # y approaches the slack of z
        slip = problem.beta * problem.mu * problem.cone.slip(y)
        right = rho * z + y - offset - slip[:, None] * NORMAL
        lam = (Q @ (Q.T @ right.reshape(-1) / (L + rho))).reshape(-1, 3)
        z_new = problem.cone.project(lam - y / rho, problem.mu)
        y_new = y + rho * (z_new - lam)
        # Relative to the impulses and to the velocities they cause,
        # (W + G) lam = right - rho lam.
        apart = size(z_new - lam) / size(z_new)
        change = rho * size(z_new - z) / size(right - rho * lam)
        better = rho * jnp.clip(jnp.sqrt(apart / change), 0.2, 5.0)
        better = jnp.clip(better, 1e-5 * L[-1], 1e3 * L[-1])
        return (z_new, y_new,
                jnp.where(i % every == every - 1, better, rho)), None

    zero = jnp.zeros((problem.m, 3))
    (z, _, _), _ = jax.lax.scan(iterate, (zero, zero, jnp.sum(L) / n),
                                jnp.arange(iterations))
    return z


def impulse_of(problem: ContactProblem, v: Array) -> Array:
    """The impulses of a compliant convex contact as a function of v."""
    root = jnp.sqrt(problem.G)
    w = problem.J @ v + problem.b
    # In the variable root * lam, the weighted projection is a projection.
    return problem.cone.project(-w / root, problem.mu * root[1] / root[0]
                                ) / root


def newton(problem: ContactProblem, iterations: int = 20,
           bisections: int = 25) -> Array:
    """Newton's method with a line search for beta = 0 and G > 0.

    The unknown is the generalized impulse z = J^T lam, which determines the
    velocity v = v_free + M^{-1} z. The equation z = J^T lam(v) says that the
    gradient of a convex function vanishes.
    """
    def error(z):
        v = problem.v_free + problem.response @ z
        return z - problem.rows.T @ impulse_of(problem, v).reshape(-1)

    def iterate(z, _):
        step = -jnp.linalg.solve(jax.jacfwd(error)(z), error(z))

        def slope(a):
            """The derivative of the convex function along the step."""
            return error(z + a * step) @ problem.response @ step

        def halve(interval, _):
            low, high = interval
            middle = 0.5 * (low + high)
            past = slope(middle) > 0.0
            return (jnp.where(past, low, middle),
                    jnp.where(past, middle, high)), None

        (low, _), _ = jax.lax.scan(halve, (0.0, 1.0), None, length=bisections)
        return z + jnp.where(slope(1.0) <= 0.0, 1.0, low) * step, None

    z, _ = jax.lax.scan(iterate, jnp.zeros_like(problem.v_free), None,
                        length=iterations)
    return impulse_of(problem, problem.v_free + problem.response @ z)


FLIP = jnp.array([1.0, -1.0, -1.0])


def _det(x: Array) -> Array:
    """x_0^2 - |x_t|^2, which is positive inside the cone x_0 > |x_t|."""
    return x[:, 0] ** 2 - jnp.sum(x[:, 1:] ** 2, axis=-1)


def _arrow(x: Array) -> Array:
    """The matrices of the Jordan product with the rows of x."""
    def one(a):
        cross = jnp.outer(a, NORMAL)
        return a[0] * jnp.eye(3) + cross + cross.T - 2.0 * a[0] * jnp.outer(
            NORMAL, NORMAL)
    return jax.vmap(one)(x)


def _reach(x: Array, d: Array) -> Array:
    """The largest a <= 1 for which x + a d stays in every cone."""
    root = jnp.sqrt(_det(x))
    u = x / root[:, None]
    along = jnp.sum(u * FLIP * d, axis=-1)
    across = d[:, 1:] - ((along + d[:, 0]) / (u[:, 0] + 1.0)
                         )[:, None] * u[:, 1:]
    speed = jnp.maximum(_norm(across) - along, 1e-300)
    return jnp.minimum(1.0, jnp.min(root / speed))


def interior_point(problem: ContactProblem, iterations: int = 40,
                   barrier: float = 0.0, start: float = 10.0,
                   fraction: float = 0.9) -> Array:
    """A primal-dual interior-point method for friction cones.

    The scaled variables x = (mu lam_n, lam_t) and y = (s_n / mu, s_t) lie in
    the cone x_0 >= |x_t|. The iterates follow the curve on which their Jordan
    product is t e_n, and t decreases to `barrier`. A positive value, in
    joules, gives the smooth contact law of a barrier function.
    """
    if not isinstance(problem.cone, FrictionCone):
        raise TypeError("interior_point needs the round cone FrictionCone")
    m = problem.m
    stretch = jnp.ones((m, 3)).at[:, 0].set(jnp.maximum(problem.mu, 1e-6))
    D = stretch.reshape(-1)
    A = (problem.W + jnp.diag(jnp.tile(problem.G, m))) / jnp.outer(D, D)
    r = (problem.J @ problem.v_free + problem.b) / stretch

    def residual(x, y):
        """y = A x + r + beta |y_t| e_n, written as an error."""
        slip = problem.beta * _norm(y[:, 1:])
        return (A @ x.reshape(-1)).reshape(m, 3) + r - y + (
            slip[:, None] * NORMAL)

    def direction(x, y, t):
        """Newton's step for the residual and for x o y = t e_n."""
        H = jnp.linalg.solve(_arrow(y), _arrow(x))
        c = t * y * FLIP / _det(y)[:, None] - x        # dx = c - H dy
        AH = jnp.einsum("nmi,mij->nmj", A.reshape(-1, m, 3), H)
        K = AH.reshape(3 * m, 3 * m) - jax.jacfwd(residual, argnums=1)(
            x, y).reshape(3 * m, 3 * m)
        dy = jnp.linalg.solve(K, residual(x, y).reshape(-1)
                              + A @ c.reshape(-1)).reshape(m, 3)
        return c - jnp.einsum("mij,mj->mi", H, dy), dy

    def reach(state, change):
        return jnp.minimum(_reach(state[0], change[0]),
                           _reach(state[1], change[1]))

    def iterate(state, _):
        x, y = state
        # A trial step with t = 0 shows how much t can decrease.
        free = reach(state, direction(x, y, 0.0))
        t = jnp.clip((1.0 - free) ** 3, 1e-4, 0.8) * jnp.sum(x * y) / m
        change = direction(x, y, jnp.maximum(t, barrier))
        # At most 0.9 of the step: full steps stall in some sliding contacts.
        a = fraction * reach(state, change)
        new = jax.tree.map(lambda s, d: s + a * d, state, change)
        # At the limit of the arithmetic, the last good iterate is kept.
        good = (jnp.min(_det(new[0])) > 0.0) & (jnp.min(_det(new[1])) > 0.0)
        return jax.tree.map(lambda n, s: jnp.where(good, n, s), new,
                            state), None

    unit = start * (jnp.linalg.norm(r) / jnp.sqrt(m) + 1e-9)
    y = unit * jnp.ones((m, 1)) * NORMAL
    x = y * 3 * m / jnp.trace(A)
    (x, _), _ = jax.lax.scan(iterate, (x, y), None, length=iterations)
    return x / stretch
