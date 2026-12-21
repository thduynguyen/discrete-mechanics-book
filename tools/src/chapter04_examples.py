# %% [markdown]
# # Chapter 4 examples: integrators as choices of discrete Lagrangian
#
# This notebook checks the claims of
# [Chapter 4](https://thduynguyen.github.io/discrete-mechanics-book/chapter04):
# each quadrature rule, applied to the pendulum, reproduces a classical
# integrator step for step, and has the order of accuracy stated in the
# chapter.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

# %% [markdown]
# ## 1. The pendulum and its potential (Section 1)
#
# The pendulum has $M = m\ell^2$ and $V(q) = -mg\ell\cos q$, with
# $m = \ell = 1$ and $g = 9.81$.

# %%
pendulum = dm.Pendulum()
M = pendulum.m * pendulum.l ** 2


def grad_V(q):
    return pendulum.m * pendulum.g * pendulum.l * jnp.sin(q)


h = 0.05
q0, p0 = jnp.array([2.0]), jnp.array([0.3])

# %% [markdown]
# ## 2. Rectangle rules give the two symplectic Euler methods (Section 2)

# %%
def symplectic_euler_a(q, p):
    """Momentum first, with the force at the old position."""
    p1 = p - h * grad_V(q)
    return q + h * p1 / M, p1


def symplectic_euler_b(q, p):
    """Position first, with the force at the new position."""
    q1 = q + h * p / M
    return q1, p - h * grad_V(q1)


left = dm.Discretized(pendulum, dm.LeftRectangle())
right = dm.Discretized(pendulum, dm.RightRectangle())
assert np.allclose(dm.step(left, q0, p0, h), symplectic_euler_a(q0, p0),
                   atol=1e-13)
assert np.allclose(dm.step(right, q0, p0, h), symplectic_euler_b(q0, p0),
                   atol=1e-13)
print("left rectangle  = symplectic Euler, momentum first")
print("right rectangle = symplectic Euler, position first")

# %% [markdown]
# ## 3. The trapezoidal rule gives the Störmer-Verlet method (Section 3)

# %%
def stormer_verlet(q, p):
    p_half = p - 0.5 * h * grad_V(q)
    q1 = q + h * p_half / M
    return q1, p_half - 0.5 * h * grad_V(q1)


trapezoid = dm.Discretized(pendulum, dm.Trapezoid())
assert np.allclose(dm.step(trapezoid, q0, p0, h), stormer_verlet(q0, p0),
                   atol=1e-13)
print("trapezoid       = Störmer-Verlet")

# %% [markdown]
# ## 4. The midpoint rule gives the implicit midpoint rule (Section 4)
#
# The implicit midpoint rule is solved here by fixed-point iteration, which
# is independent of the Newton iteration inside `dm.step`.

# %%
def implicit_midpoint(q, p):
    q1, p1 = q, p
    for _ in range(200):
        q1 = q + h * 0.5 * (p + p1) / M
        p1 = p - h * grad_V(0.5 * (q + q1))
    return q1, p1


midpoint = dm.Discretized(pendulum, dm.Midpoint())
assert np.allclose(dm.step(midpoint, q0, p0, h), implicit_midpoint(q0, p0),
                   atol=1e-12)
print("midpoint        = implicit midpoint rule")

# %% [markdown]
# ## 5. Order of accuracy (Section 5)
#
# The error of the angle at time $t = 1$ is measured against a Richardson
# extrapolation of the midpoint method at very small steps. Halving $h$
# halves the error of a first-order method and quarters the error of a
# second-order method.

# %%
start_q, start_p = jnp.array([2.0]), jnp.array([0.0])


def angle_at_one(quadrature, steps):
    Ld = dm.Discretized(pendulum, quadrature)
    qs, _ = dm.rollout(Ld, start_q, start_p, 1.0 / steps, steps)
    return float(qs[-1, 0])


reference = (4 * angle_at_one(dm.Midpoint(), 51200)
             - angle_at_one(dm.Midpoint(), 25600)) / 3
orders = {}
for quadrature in [dm.LeftRectangle(), dm.RightRectangle(), dm.Midpoint(),
                   dm.Trapezoid()]:
    errors = [abs(angle_at_one(quadrature, n) - reference)
              for n in (50, 100, 200, 400)]
    slopes = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    orders[type(quadrature).__name__] = slopes[-1]
    print(f"{type(quadrature).__name__:15s} errors "
          + " ".join(f"{e:.2e}" for e in errors)
          + f"   observed order {slopes[-1]:.3f}")

assert abs(orders["LeftRectangle"] - 1) < 0.01
assert abs(orders["RightRectangle"] - 1) < 0.01
assert abs(orders["Midpoint"] - 2) < 0.01
assert abs(orders["Trapezoid"] - 2) < 0.01
