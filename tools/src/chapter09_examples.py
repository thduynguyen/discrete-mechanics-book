# %% [markdown]
# # Chapter 9 examples: a tumbling block, on the group and off it
#
# This notebook runs the experiments of
# [Chapter 9](https://thduynguyen.github.io/discrete-mechanics-book/chapter09):
# two standard updates of a rotating body that each break one invariant, and
# the variational integrator on the group, which keeps both.

# %%
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

# %% [markdown]
# ## 1. The block and two standard updates (Section 1)
#
# The free block of Chapters 7 and 8 spins at 10 rad/s about its middle
# axis. The semi-implicit update evaluates the gyroscopic term
# $\mathcal{I}\omega \times \omega$ with the old velocity, then turns the
# block with the new one. The Runge-Kutta update adds increments to the
# entries of the rotation matrix.

# %%
SO3 = dm.SO3()
inertia = dm.box_inertia(1.2, jnp.array([0.3, 0.2, 0.1]))
inverse = jnp.linalg.inv(inertia)
R0, w0 = jnp.eye(3), jnp.array([0.1, 10.0, 0.1])
p0 = inertia @ w0
E0 = float(0.5 * w0 @ p0)


def semi_implicit(state, h):
    R, w = state
    w = w + h * inverse @ jnp.cross(inertia @ w, w)
    return R @ SO3.exp(h * w), w


def rate(state):
    R, w = state
    return R @ dm.hat(w), inverse @ jnp.cross(inertia @ w, w)


def runge_kutta(state, h):
    def shift(k, c):
        return jax.tree.map(lambda x, y: x + c * y, state, k)
    k1 = rate(state)
    k2 = rate(shift(k1, h / 2))
    k3 = rate(shift(k2, h / 2))
    k4 = rate(shift(k3, h))
    return jax.tree.map(
        lambda x, a, b, c, d: x + h * (a + 2 * b + 2 * c + d) / 6,
        state, k1, k2, k3, k4)


def simulate(method, h, steps):
    def advance(state, _):
        state = method(state, h)
        return state, state
    _, (Rs, ws) = jax.jit(lambda: jax.lax.scan(
        advance, (R0, w0), None, length=steps))()
    return Rs, ws @ inertia


def diagnostics(Rs, ps):
    """Relative energy, momentum error and distance from the group."""
    E = 0.5 * jnp.einsum("ki,ij,kj->k", ps, inverse, ps) / E0
    world = jnp.einsum("kij,kj->ki", Rs, ps)
    momentum = jnp.linalg.norm(world - p0, axis=1) / jnp.linalg.norm(p0)
    gram = jnp.einsum("kji,kjl->kil", Rs, Rs) - jnp.eye(3)
    return (np.array(E), np.array(momentum),
            np.array(jnp.linalg.norm(gram, axis=(1, 2))))

# %%
h = 0.01
semi_E, semi_p, semi_R = diagnostics(*simulate(semi_implicit, h, 2000))
doubling = h * (int(np.argmax(semi_E > 2)) + 1)
print(f"semi-implicit Euler: energy after 20 s is {semi_E[-1]:.2f} times "
      f"the initial one; it doubles after {doubling:.1f} s")
print(f"                     momentum error after 10 s {semi_p[999]:.2f}")
assert np.isclose(semi_E[-1], 2.64, atol=0.01)
assert np.isclose(doubling, 16.8, atol=0.1)
assert np.isclose(semi_p[999], 0.24, atol=0.01)
assert semi_R.max() < 1e-12      # it stays on the group

Rs, ws = simulate(runge_kutta, 0.02, 50000)
rk_E, rk_p, rk_R = diagnostics(Rs, ws)
stretch = np.linalg.svd(np.array(Rs[-1]))[1]
print(f"Runge-Kutta, h = 0.02, 50,000 steps: |R^T R - I| = {rk_R[-1]:.4f}, "
      f"after half the steps {rk_R[24999]:.4f}")
print("                     the block is stretched by the factors",
      stretch.round(4))
assert np.allclose(stretch, [1.0, 0.974, 0.974], rtol=0, atol=6e-4)
assert np.isclose(rk_E[-1] - 1, -1.1e-4, rtol=0.05)
print(f"                     energy {rk_E[-1] - 1:.1e}, "
      f"momentum error {rk_p[-1]:.1e}")
assert np.isclose(rk_R[-1], 0.072, atol=1e-3)
assert np.isclose(rk_R[24999], 0.036, atol=1e-3)
assert np.isclose(rk_p[-1], 1.1e-4, rtol=0.05)

# %% [markdown]
# ## 2. The variational integrator on the group (Section 5)
#
# The discrete Lagrangian evaluates $L$ at the discrete velocity
# $v_k = \psi^{-1}(R_k^{-1} R_{k+1}) / h$, for the exponential map and for
# the Cayley map.

# %%
free = dm.FreeRotation(inertia)
results = {}
for name, psi in (("exponential", dm.Exponential(SO3)),
                  ("Cayley", dm.Cayley())):
    Ld = dm.GroupDiscretized(free, psi)
    for step_size, steps in ((0.01, 2000), (0.02, 50000)):
        Rs, ps = jax.jit(lambda: dm.group_rollout(
            SO3, Ld, R0, p0, step_size, steps, iterations=6))()
        E, momentum, distance = diagnostics(Rs, ps)
        half = steps // 2
        results[name, step_size] = (E, momentum, distance)
        print(f"{name:11s} h = {step_size}: energy error, first half "
              f"{np.abs(E[:half] - 1).max():.2e}, second half "
              f"{np.abs(E[half:] - 1).max():.2e}; momentum "
              f"{momentum.max():.1e}; distance {distance.max():.1e}")

E, momentum, distance = results["Cayley", 0.01]
assert np.isclose(np.abs(E - 1).max(), 5.7e-4, atol=1e-5)
for name in ("exponential", "Cayley"):
    E, momentum, distance = results[name, 0.02]
    half = len(E) // 2
    assert np.isclose(np.abs(E[:half] - 1).max(), np.abs(E[half:] - 1).max(),
                      rtol=1e-3)
    assert momentum.max() < 1e-9 and distance.max() < 1e-11
assert np.isclose(np.abs(results["Cayley", 0.02][0] - 1).max(), 2.2e-3,
                  atol=1e-4)
assert np.isclose(np.abs(results["exponential", 0.02][0] - 1).max(), 7.7e-4,
                  atol=1e-5)

# %%
time = h * np.arange(1, 2001)
figure = go.Figure()
figure.add_scatter(x=time, y=semi_E, name="semi-implicit Euler")
figure.add_scatter(x=time, y=results["Cayley", 0.01][0][1:],
                   name="variational, Cayley map")
figure.update_layout(xaxis_title="time (s)", yaxis_title="energy / initial",
                     title="Energy of a free tumbling block")
figure.show()
np.savez("tools/src/fig_chapter09.npz", time=time[::10], semi=semi_E[::10],
         group=results["Cayley", 0.01][0][1:][::10])

# %% [markdown]
# ## 3. The step is a coadjoint transport (Section 4)
#
# For one step, $p_{k+1} = \mathrm{Ad}_{\Delta_k}^\top p_k$ with
# $\Delta_k = q_k^{-1} q_{k+1}$, and the momentum at the end of the step is
# $\mathrm{d}\psi_{hv}^{-\top}\, \partial L/\partial v$.

# %%
for psi in (dm.Exponential(SO3), dm.Cayley()):
    Ld = dm.GroupDiscretized(free, psi)
    R1, p1 = dm.group_step(SO3, Ld, R0, p0, h)
    Delta = dm.between(SO3, R0, R1)
    v = psi.inverse(Delta) / h
    assert np.allclose(p1, SO3.Ad(Delta).T @ p0, atol=1e-15)
    assert np.allclose(
        p1, jnp.linalg.solve(dm.tangent(psi, h * v).T, inertia @ v),
        atol=1e-15)
print("p1 = Ad(Delta)^T p0 for both maps")

# %% [markdown]
# ## 4. With a potential, the step is kick, drift, kick (Section 4)
#
# A heavy top under the trapezoidal rule. Each step applies half of the
# impulse of gravity at $q_k$, a free step, and half at $q_{k+1}$.

# %%
top = dm.HeavyTop(inertia=jnp.diag(jnp.array([1.7e-4, 1.7e-4, 4.0e-5])),
                  lever=jnp.array([0.0, 0.0, 0.04]), m=0.1)
psi = dm.Cayley()
full = dm.GroupDiscretized(top, psi)
drift = dm.GroupDiscretized(dm.FreeRotation(top.inertia), psi)
q0, start = SO3.exp(jnp.array([0.5, 0.0, 0.0])), jnp.array([0.0, 0.0, 0.008])
h_top = 1e-3


def torque(R):
    return dm.group_grad(SO3, lambda x: top(x, jnp.zeros(3)), R)


q1, p1 = dm.group_step(SO3, full, q0, start, h_top)
kicked = start + 0.5 * h_top * torque(q0)
q1_split, drifted = dm.group_step(SO3, drift, q0, kicked, h_top)
p1_split = drifted + 0.5 * h_top * torque(q1_split)
assert np.allclose(q1, q1_split, atol=1e-13)
assert np.allclose(p1, p1_split, atol=1e-15)

Rs, ps = jax.jit(lambda: dm.group_rollout(SO3, full, q0, start, h_top,
                                          20000, iterations=6))()
vertical = np.array(jnp.einsum("kij,kj->ki", Rs, ps)[:, 2])
print(f"vertical momentum over 20,000 steps changes by "
      f"{np.ptp(vertical) / vertical[0]:.1e} of its value")
assert np.ptp(vertical) / vertical[0] < 1e-10

# %% [markdown]
# ## 5. Order of accuracy and the angle of one step (Section 5)

# %%
def orientation(psi, steps, T=1.0):
    Ld = dm.GroupDiscretized(free, psi)
    Rs, _ = jax.jit(lambda: dm.group_rollout(
        SO3, Ld, R0, p0, T / steps, steps, iterations=8))()
    return Rs[-1]


reference = orientation(dm.Exponential(SO3), 25600)
for psi in (dm.Exponential(SO3), dm.Cayley()):
    errors = [float(jnp.linalg.norm(SO3.log(reference.T
                                            @ orientation(psi, n))))
              for n in (100, 200, 400)]
    order = np.log2(errors[-2] / errors[-1])
    print(f"{type(psi).__name__:12s} angle errors "
          + " ".join(f"{e:.2e}" for e in errors) + f"   order {order:.3f}")
    assert np.isclose(order, 2.0, atol=0.02)

# %% [markdown]
# Newton's method starts from $q_{k+1} = q_k$. The residual after 12
# iterations shows how large a rotation one step can take.

# %%
def residual_after_step(psi, angle):
    Ld = dm.GroupDiscretized(free, psi)
    p = inertia @ jnp.array([0.3, 1.0, 0.3]) * angle / h
    R1, _ = dm.group_step(SO3, Ld, R0, p, h)
    left = p + dm.group_D1(SO3, Ld, R0, R1, h)
    return float(jnp.linalg.norm(left) / jnp.linalg.norm(p))


for angle in (0.1, 0.5, 1.0, 1.5, 2.0, 3.0):
    print(f"angle per step {angle:.1f} rad: relative residual "
          f"exponential {residual_after_step(dm.Exponential(SO3), angle):.1e}, "
          f"Cayley {residual_after_step(dm.Cayley(), angle):.1e}")
assert residual_after_step(dm.Exponential(SO3), 0.5) < 1e-12
assert residual_after_step(dm.Cayley(), 0.5) < 1e-12
