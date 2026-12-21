# %% [markdown]
# # Chapter 5 examples: the action as a factor graph
#
# This notebook runs the code of
# [Chapter 5](https://thduynguyen.github.io/discrete-mechanics-book/chapter05):
# the protocols of Part I, the classes that satisfy them, the automatic
# derivatives of a discrete Lagrangian, and the time step.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

# %% [markdown]
# ## 1. Protocols and the classes that satisfy them (Sections 2 and 3)
#
# A class satisfies a protocol by defining its operations. The check below
# is structural: none of the classes inherits from a protocol.

# %%
pendulum = dm.Pendulum()
double_pendulum = dm.DoublePendulum()
for lagrangian in (dm.HarmonicOscillator(), pendulum, double_pendulum):
    assert isinstance(lagrangian, dm.Lagrangian)
for quadrature in (dm.LeftRectangle(), dm.RightRectangle(), dm.Midpoint(),
                   dm.Trapezoid()):
    assert isinstance(quadrature, dm.Quadrature)
Ld = dm.Discretized(pendulum, dm.Midpoint())
assert isinstance(Ld, dm.DiscreteLagrangian)
assert isinstance(dm.MidpointForce(dm.JointDamping()), dm.DiscreteForce)
assert isinstance(dm.NoForce(), dm.DiscreteForce)
print("every class satisfies its protocol")

# %% [markdown]
# ## 2. Automatic derivatives equal the hand-derived ones (Section 4)
#
# For the midpoint rule and the pendulum, Chapter 4 derives
# $D_1 L_d = -M v - \tfrac{h}{2}\nabla V(\bar q)$ and
# $D_2 L_d = M v - \tfrac{h}{2}\nabla V(\bar q)$.

# %%
h = 0.05
q0, q1 = jnp.array([2.0]), jnp.array([1.97])
M = pendulum.m * pendulum.l ** 2
v = (q1 - q0) / h
grad_V = pendulum.m * pendulum.g * pendulum.l * jnp.sin(0.5 * (q0 + q1))
assert np.allclose(dm.D1(Ld, q0, q1, h), -M * v - 0.5 * h * grad_V)
assert np.allclose(dm.D2(Ld, q0, q1, h), M * v - 0.5 * h * grad_V)
print("D1 L_d =", dm.D1(Ld, q0, q1, h), "  D2 L_d =", dm.D2(Ld, q0, q1, h))

# %% [markdown]
# ## 3. One step function for every system (Section 5)
#
# `dm.step` is compiled once per combination of classes. The same function
# advances the pendulum and the double pendulum.

# %%
step = jax.jit(dm.step)
q, p = step(Ld, jnp.array([2.0]), jnp.array([0.0]), h)
print("pendulum        ", q, p)
Ld2 = dm.Discretized(double_pendulum, dm.Midpoint())
q, p = step(Ld2, jnp.array([2.0, 1.0]), jnp.zeros(2), 0.01)
print("double pendulum ", q, p)

# %% [markdown]
# The Newton iteration converges to round-off within the fixed iteration
# count: the residual of the momentum equation after the step is zero.

# %%
qa, pa = jnp.array([2.0, 1.0]), jnp.zeros(2)
qb, pb = step(Ld2, qa, pa, 0.01)
residual = pa + dm.D1(Ld2, qa, qb, 0.01)
assert float(jnp.max(jnp.abs(residual))) < 1e-11
print("residual after the step:", np.array(residual))

# %% [markdown]
# ## 4. The trajectory is a stationary point of the action (Section 6)
#
# The gradient of the discrete action with respect to the interior
# configurations of a simulated trajectory is zero. Its components at the
# two ends are $-p_0$ and $p_N$.

# %%
qs, ps = dm.rollout(Ld2, qa, pa, 0.01, 200)
gradient = jax.grad(lambda path: dm.action(Ld2, path, 0.01))(qs)
interior = float(jnp.max(jnp.abs(gradient[1:-1])))
print(f"largest interior gradient: {interior:.2e}")
print("gradient at the last node:", np.array(gradient[-1]),
      " p_N:", np.array(ps[-1]))
assert interior < 1e-10
assert np.allclose(gradient[0], -ps[0], atol=1e-10)
assert np.allclose(gradient[-1], ps[-1], atol=1e-10)

# %% [markdown]
# The Hessian of the action is indefinite, so the trajectory is a saddle
# point and **not** a minimum.

# %%
hessian = jax.hessian(
    lambda inner: dm.action(
        Ld2, jnp.concatenate([qs[:1], inner.reshape(-1, 2), qs[-1:]]), 0.01)
)(qs[1:-1].reshape(-1))
eigenvalues = np.linalg.eigvalsh(np.array(hessian))
print(f"{(eigenvalues < 0).sum()} negative and "
      f"{(eigenvalues > 0).sum()} positive eigenvalues")
assert (eigenvalues < 0).any() and (eigenvalues > 0).any()

# %% [markdown]
# ## 5. A batch of rollouts (Section 5)
#
# `jax.vmap` maps the rollout over 1,000 initial angles without a change to
# the step.

# %%
angles = jnp.linspace(0.1, 3.0, 1000)
final = jax.jit(jax.vmap(
    lambda a: dm.rollout(Ld, jnp.array([a]), jnp.zeros(1), h, 400)[0][-1, 0]
))(angles)
assert final.shape == (1000,) and bool(jnp.all(jnp.isfinite(final)))
print("final angles of the first three rollouts:", np.array(final[:3]))
