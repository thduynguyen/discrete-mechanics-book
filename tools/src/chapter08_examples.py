# %% [markdown]
# # Chapter 8 examples: the free block and the heavy top in the body frame
#
# This notebook checks the statements of
# [Chapter 8](https://thduynguyen.github.io/discrete-mechanics-book/chapter08)
# on accurate solutions of the Euler-Poincaré equations: the block that
# turns over without a torque, the variation of the body velocity, and the
# momentum and energy balances with and without gravity.

# %%
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

# %% [markdown]
# ## 1. An accurate solver for the continuous equations
#
# The equations $\dot{p} = \mathrm{ad}_v^\top p + \partial L/\partial q + f$
# and $\dot{q} = q v$ are integrated with fourth-order Runge-Kutta steps of
# at most 0.5 ms. This solver serves as the exact solution; it is **not** a
# variational integrator.

# %%
SO3 = dm.SO3()
inertia = dm.box_inertia(1.2, jnp.array([0.3, 0.2, 0.1]))


def solve(lagrangian, R0, w0, T, dt=5e-4, every=20):
    """Samples of (R, omega) every `every` steps of size dt."""
    def rate(state):
        R, w = state
        return R @ dm.hat(w), dm.euler_poincare(
            SO3, lagrangian, R, w, jnp.zeros(3))

    def shift(state, k, c):
        return jax.tree.map(lambda x, y: x + c * y, state, k)

    def rk4(state, _):
        k1 = rate(state)
        k2 = rate(shift(state, k1, dt / 2))
        k3 = rate(shift(state, k2, dt / 2))
        k4 = rate(shift(state, k3, dt))
        return jax.tree.map(
            lambda x, a, b, c, d: x + dt * (a + 2 * b + 2 * c + d) / 6,
            state, k1, k2, k3, k4), None

    def sample(state, _):
        state, _ = jax.lax.scan(rk4, state, None, length=every)
        return state, state

    n = int(round(T / (dt * every)))
    _, (Rs, ws) = jax.lax.scan(sample, (R0, w0), None, length=n)
    return (jnp.concatenate([R0[None], Rs]), jnp.concatenate([w0[None], ws]))

# %% [markdown]
# ## 2. The block turns over without a torque (Section 1)
#
# The block starts with a spin of 10 rad/s about its middle axis and 0.1
# rad/s about each of the other two.

# %%
free = dm.FreeRotation(inertia)
R0, w0 = jnp.eye(3), jnp.array([0.1, 10.0, 0.1])
Rs, ws = jax.jit(lambda: solve(free, R0, w0, T=10.0))()
time = 0.01 * np.arange(ws.shape[0])
middle = np.array(ws[:, 1])
k = np.flatnonzero(np.diff(np.sign(middle)))       # last sample before a flip
flips = time[k] + 0.01 * middle[k] / (middle[k] - middle[k + 1])
print("the spin about the middle axis changes sign at t =", flips.round(3))
print("time between flips:", np.diff(flips).round(4))
assert np.allclose(flips, [1.507, 4.062, 6.617, 9.172], rtol=0, atol=6e-4)
assert np.allclose(np.diff(flips), 2.555, atol=1e-3)

ps = ws @ inertia
world = jnp.einsum("kij,kj->ki", Rs, ps)
E = 0.5 * jnp.sum(ws * ps, axis=1)
length = jnp.linalg.norm(ps, axis=1)
print(f"world momentum: largest change {float(jnp.abs(world - world[0]).max()):.1e}")
print(f"energy: largest relative change {float(jnp.abs(E / E[0] - 1).max()):.1e}")
assert float(jnp.abs(world - world[0]).max()) < 1e-10
assert float(jnp.abs(E / E[0] - 1).max()) < 1e-10
assert float(jnp.abs(length / length[0] - 1).max()) < 1e-10
# The body components change by the full length of the momentum.
print("range of the middle component of p:",
      float(ps[:, 1].min()), float(ps[:, 1].max()))
assert float(ps[:, 1].min()) < -0.0999
print("middle component of p after 3 s:", float(ps[300, 1]))
assert float(ps[300, 1]) < -0.099

# %%
figure = go.Figure()
for i, name in enumerate(("long axis", "middle axis", "short axis")):
    figure.add_scatter(x=time, y=np.array(ws[:, i]), name=name)
figure.update_layout(xaxis_title="time (s)",
                     yaxis_title="angular velocity (rad/s)",
                     title="A free block spinning about its middle axis")
figure.show()

# %% [markdown]
# ## 3. The variation of the body velocity (Section 2)
#
# A path $q(t)$ on SE(3) is varied to $q(t) \exp(s\, \eta(t))$. The
# derivative of its body velocity with respect to $s$ equals
# $\dot{\eta} + \mathrm{ad}_v \eta$.

# %%
SE3 = dm.SE3()
a, b, c = jax.random.normal(jax.random.key(0), (3, 6))


def path(t, s):
    q = SE3.compose(SE3.exp(t * a), SE3.exp(jnp.sin(2 * t) * b))
    return SE3.compose(q, SE3.exp(s * eta(t)))


def eta(t):
    return jnp.cos(3 * t) * c


def velocity(t, s):
    return jax.jvp(lambda u: SE3.log(dm.between(SE3, path(t, s), path(u, s))),
                   (t,), (1.0,))[1]


t = 0.4
delta_v = jax.jvp(lambda s: velocity(t, s), (0.0,), (1.0,))[1]
eta_dot = jax.jvp(eta, (t,), (1.0,))[1]
formula = eta_dot + dm.ad(SE3, velocity(t, 0.0)) @ eta(t)
assert np.allclose(delta_v, formula, rtol=0, atol=1e-10)
print("delta v           ", np.array(delta_v).round(6))
print("eta_dot + ad_v eta", np.array(formula).round(6))
# Dropping the second term gives a wrong variation.
assert not np.allclose(delta_v, eta_dot, atol=1e-2)

# %% [markdown]
# ## 4. Gravity breaks part of the symmetry (Section 4)
#
# A heavy top turns about a fixed point. Gravity changes its momentum, but
# rotations about the vertical remain a symmetry, so the vertical component
# of the world momentum is constant.

# %%
top = dm.HeavyTop(inertia=jnp.diag(jnp.array([1.7e-4, 1.7e-4, 4.0e-5])),
                  lever=jnp.array([0.0, 0.0, 0.04]), m=0.1)
R0 = SO3.exp(jnp.array([0.5, 0.0, 0.0]))
w0 = jnp.array([0.0, 0.0, 200.0])
Rs, ws = jax.jit(lambda: solve(top, R0, w0, T=2.0, dt=1e-4, every=50))()
ps = ws @ top.inertia
world = np.array(jnp.einsum("kij,kj->ki", Rs, ps))
E = np.array(jax.vmap(lambda R, w: dm.energy(top, R, w))(Rs, ws))
print(f"world momentum about x ranges over [{world[:, 0].min():.5f}, "
      f"{world[:, 0].max():.5f}]")
print(f"world momentum about z ranges over [{world[:, 2].min():.8f}, "
      f"{world[:, 2].max():.8f}]")
print(f"energy: largest change {np.abs(E - E[0]).max():.1e} J")
assert np.ptp(world[:, 0]) > 5e-3
assert np.ptp(world[:, 2]) < 1e-9
assert np.abs(world[:, 0]).max() > 0.0038
assert np.abs(E - E[0]).max() < 1e-10

# %% [markdown]
# ## 5. Data of the momentum sphere (Section 5)
#
# Each curve is the path of the body momentum for one initial spin.

# %%
directions = jnp.array([[0.98, 0.0, 0.2], [0.9, 0.0, 0.43], [0.0, 0.2, 0.98],
                        [0.0, 0.45, 0.9], [0.02, 0.9996, 0.02],
                        [0.7, 0.0, 0.71]])
directions = jnp.concatenate([directions, -directions])
directions /= jnp.linalg.norm(directions, axis=1, keepdims=True)
spins = 0.1 * directions @ jnp.linalg.inv(inertia)
_, ws = jax.jit(jax.vmap(lambda w: solve(free, jnp.eye(3), w, T=8.0,
                                         dt=1e-3, every=20)))(spins)
curves = np.array(ws @ inertia) / 0.1
assert np.allclose(np.linalg.norm(curves, axis=2), 1.0, atol=1e-8)
np.savez("tools/src/fig_chapter08.npz", curves=curves)
print("curves on the unit sphere:", curves.shape)
