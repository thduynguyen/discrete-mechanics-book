# %% [markdown]
# # Chapter 6 examples: pendulum and double pendulum
#
# This notebook runs the experiments of
# [Chapter 6](https://thduynguyen.github.io/discrete-mechanics-book/chapter06):
# energy, phase-space area, momentum and forced motion of the pendulum and
# the double pendulum, under variational integrators and under the explicit
# Euler and Runge-Kutta methods. Every number quoted in the chapter is
# checked by an assertion.

# %%
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

# %% [markdown]
# ## 1. Systems and helpers (Section 1)

# %%
pendulum = dm.Pendulum()            # m = 1, l = 1, g = 9.81
double_pendulum = dm.DoublePendulum()   # m1 = m2 = 1, l1 = l2 = 1, g = 9.81


def energies(lagrangian, qs, ps):
    """Energy along a trajectory given in positions and momenta."""
    return jax.vmap(lambda q, p: dm.energy(
        lagrangian, q, dm.velocity(lagrangian, q, p)))(qs, ps)


def baseline(method, lagrangian, q0, v0, h, steps):
    """Trajectory (qs, vs) of a method that steps positions and velocities."""
    def advance(state, _):
        state = method(lagrangian, state[0], state[1], h)
        return state, state

    _, (qs, vs) = jax.lax.scan(advance, (q0, v0), None, length=steps)
    return jnp.concatenate([q0[None], qs]), jnp.concatenate([v0[None], vs])


def baseline_energies(lagrangian, qs, vs):
    return jax.vmap(lambda q, v: dm.energy(lagrangian, q, v))(qs, vs)

# %% [markdown]
# ## 2. Energy of the pendulum over 20,000 steps (Section 2)
#
# The pendulum starts at rest at $\theta_0 = 2$ with $h = 0.05$.

# %%
h, steps = 0.05, 20000
q0, p0 = jnp.array([2.0]), jnp.array([0.0])
v0 = dm.velocity(pendulum, q0, p0)
E0 = float(dm.energy(pendulum, q0, v0))
print(f"initial energy {E0:.4f}")
assert np.isclose(E0, 4.0824, atol=1e-4)

half = steps // 2
variational = {}
for quadrature in (dm.Midpoint(), dm.Trapezoid(), dm.LeftRectangle()):
    Ld = dm.Discretized(pendulum, quadrature)
    qs, ps = jax.jit(lambda: dm.rollout(Ld, q0, p0, h, steps))()
    error = np.abs(np.array(energies(pendulum, qs, ps)) - E0)
    variational[type(quadrature).__name__] = error
    print(f"{type(quadrature).__name__:14s} largest energy error: "
          f"first half {error[:half].max():.4f}, "
          f"second half {error[half:].max():.4f}")

# The energy error of each variational integrator is the same in both halves.
assert np.isclose(variational["Midpoint"][:half].max(), 0.0201, atol=1e-4)
assert np.isclose(variational["Midpoint"][half:].max(), 0.0201, atol=1e-4)
assert np.isclose(variational["Trapezoid"].max(), 0.0651, atol=1e-4)
assert np.isclose(variational["LeftRectangle"].max(), 0.938, atol=1e-3)

qs, vs = jax.jit(lambda: baseline(dm.explicit_euler_step, pendulum, q0, v0,
                                  h, 200))()
euler = np.array(baseline_energies(pendulum, qs, vs))
print(f"explicit Euler energy after 200 steps: {euler[-1]:.2f} "
      f"({euler[-1] / E0:.2f} times the initial energy)")
assert np.isclose(euler[-1], 26.87, atol=1e-2)
assert np.isclose(euler[-1] / E0, 6.58, atol=1e-2)

qs, vs = jax.jit(lambda: baseline(dm.rk4_step, pendulum, q0, v0, h, steps))()
rk4 = np.array(baseline_energies(pendulum, qs, vs)) - E0
print(f"Runge-Kutta energy error: {rk4[half]:.4f} at step {half}, "
      f"{rk4[-1]:.4f} at step {steps}")
assert np.isclose(rk4[half], -0.0147, atol=1e-4)
assert np.isclose(rk4[-1], -0.0295, atol=1e-4)
assert np.isclose(np.abs(rk4[:half]).max(), 0.0147, atol=1e-4)
assert np.isclose(np.abs(rk4[half:]).max(), 0.0295, atol=1e-4)

# The Runge-Kutta error first exceeds the bound of the midpoint rule here.
crossing = int(np.argmax(np.abs(rk4) > variational["Midpoint"].max()))
print(f"Runge-Kutta error exceeds the midpoint bound after {crossing} steps")
assert 13000 < crossing < 14500

# Number of periods in the run, from the upward zero crossings of the angle.
angle = np.array(qs[:, 0])
periods = int(np.sum((angle[:-1] < 0) & (angle[1:] >= 0)))
print(f"the run covers {periods} periods")
assert 370 <= periods <= 380

# %%
time = h * np.arange(steps + 1)
figure = go.Figure()
figure.add_scatter(x=time[::20], y=variational["Midpoint"][::20],
                   name="midpoint (variational)")
figure.add_scatter(x=time[::20], y=np.abs(rk4)[::20], name="Runge-Kutta")
figure.update_layout(xaxis_title="time", yaxis_title="|energy error|",
                     title="Pendulum: energy error")
figure.show()

# %% [markdown]
# ## 3. Phase-space area (Section 3)
#
# The Jacobian determinant of one step, as a map of $(q, p)$ or $(q, v)$,
# equals 1 for a map that preserves area.

# %%
state = jnp.array([2.0, 0.3])


def determinant(one_step):
    jacobian = jax.jacfwd(lambda x: jnp.concatenate(
        one_step(x[:1], x[1:])))(state)
    return float(jnp.linalg.det(jacobian))


for quadrature in (dm.LeftRectangle(), dm.Midpoint(), dm.Trapezoid()):
    Ld = dm.Discretized(pendulum, quadrature)
    det = determinant(lambda q, p: dm.step(Ld, q, p, h))
    print(f"{type(quadrature).__name__:14s} determinant - 1 = {det - 1:.1e}")
    assert abs(det - 1) < 1e-13

det_euler = determinant(lambda q, v: dm.explicit_euler_step(pendulum, q, v, h))
det_rk4 = determinant(lambda q, v: dm.rk4_step(pendulum, q, v, h))
print(f"explicit Euler determinant - 1 = {det_euler - 1:.4f}")
print(f"Runge-Kutta    determinant - 1 = {det_rk4 - 1:.2e}")
assert np.isclose(det_euler - 1, -0.0102, atol=1e-4)
assert np.isclose(det_rk4 - 1, -2.76e-9, rtol=1e-2)

# %% [markdown]
# ## 4. Momentum of the double pendulum without gravity (Section 4)
#
# Without gravity, the Lagrangian does not depend on the first joint angle,
# so its conjugate momentum, the angular momentum about the pivot, is
# conserved.

# %%
free = dm.DoublePendulum(g=0.0)
h4, steps4 = 0.05, 4000
q0, p0 = jnp.array([0.5, 1.0]), jnp.array([4.0, 2.0])
v0 = dm.velocity(free, q0, p0)

Ld = dm.Discretized(free, dm.Midpoint())
qs, ps = jax.jit(lambda: dm.rollout(Ld, q0, p0, h4, steps4))()
drift = float(jnp.max(jnp.abs(ps[:, 0] - p0[0])))
print(f"midpoint       drift of the angular momentum: {drift:.1e}")
print(f"               the second momentum ranges over "
      f"[{float(ps[:, 1].min()):.2f}, {float(ps[:, 1].max()):.2f}]")
assert drift < 1e-9
assert np.isclose(float(ps[:, 1].min()), 1.00, atol=1e-2)
assert np.isclose(float(ps[:, 1].max()), 2.12, atol=1e-2)

drifts = {}
for name, method in (("Runge-Kutta", dm.rk4_step),
                     ("explicit Euler", dm.explicit_euler_step)):
    qs, vs = jax.jit(lambda: baseline(method, free, q0, v0, h4, steps4))()
    momenta = jax.vmap(lambda q, v: dm.momentum(free, q, v))(qs, vs)
    drifts[name] = float(jnp.max(jnp.abs(momenta[:, 0] - p0[0])))
    print(f"{name:14s} drift of the angular momentum: {drifts[name]:.1e}")
assert np.isclose(drifts["Runge-Kutta"], 1.6e-5, rtol=0.05)
assert np.isclose(drifts["explicit Euler"], 4.8, rtol=0.05)

# %% [markdown]
# ## 5. Energy of the double pendulum over 100,000 steps (Section 5)
#
# The double pendulum starts at rest at $q_0 = (2, 1)$ with $h = 0.01$, a
# chaotic trajectory.

# %%
h5, steps5 = 0.01, 100000
q0, p0 = jnp.array([2.0, 1.0]), jnp.zeros(2)
v0 = dm.velocity(double_pendulum, q0, p0)
fifth = steps5 // 5

Ld = dm.Discretized(double_pendulum, dm.Midpoint())
qs, ps = jax.jit(lambda: dm.rollout(Ld, q0, p0, h5, steps5))()
E = np.array(energies(double_pendulum, qs, ps))
midpoint_error = np.abs(E - E[0])
per_fifth = [midpoint_error[i * fifth:(i + 1) * fifth].max() for i in range(5)]
print(f"initial energy {E[0]:.3f}")
print("midpoint    largest energy error in each fifth:",
      " ".join(f"{e:.3f}" for e in per_fifth))
assert np.isclose(E[0], 17.877, atol=1e-3)
assert max(per_fifth) < 0.2135 and min(per_fifth) > 0.2055
turns = (float(qs[:, 1].max()) - float(qs[:, 1].min())) / (2 * np.pi)
print(f"the second joint angle spans {turns:.1f} full turns")
assert turns > 2

qs, vs = jax.jit(lambda: baseline(dm.rk4_step, double_pendulum, q0, v0, h5,
                                  steps5))()
rk4_error = np.array(baseline_energies(double_pendulum, qs, vs)) - E[0]
at_fifths = [rk4_error[(i + 1) * fifth] for i in range(5)]
print("Runge-Kutta energy error at the end of each fifth:  ",
      " ".join(f"{e:.3f}" for e in at_fifths))
assert np.allclose(at_fifths, [-0.058, -0.111, -0.169, -0.227, -0.276],
                   atol=1e-3)
crossing = int(np.argmax(np.abs(rk4_error) > midpoint_error.max()))
print(f"Runge-Kutta error exceeds the midpoint bound after {crossing} steps")
assert 75500 < crossing < 76500   # Chapter 0 quotes 76,000

# %%
time = h5 * np.arange(steps5 + 1)
figure = go.Figure()
figure.add_scatter(x=time[::100], y=midpoint_error[::100],
                   name="midpoint (variational)")
figure.add_scatter(x=time[::100], y=np.abs(rk4_error)[::100],
                   name="Runge-Kutta")
figure.update_layout(xaxis_title="time", yaxis_title="|energy error|",
                     title="Double pendulum: energy error")
figure.show()

# Data of Figure 6.1, read by tools/src/fig_chapter06.py: the largest
# energy error in each window of 10 time units.
window = 1000   # 10 time units
np.savez("tools/src/fig_chapter06.npz",
         time=h5 * window * (np.arange(steps5 // window) + 1),
         midpoint=midpoint_error[1:].reshape(-1, window).max(axis=1),
         rk4=np.abs(rk4_error)[1:].reshape(-1, window).max(axis=1))

# %% [markdown]
# ## 6. Damping and a motor torque (Section 6)
#
# With a force, the energy changes by the work of the force. The discrete
# work of a damping coefficient $c$ and a torque $u$ over one step is
# $u\,(q_{k+1} - q_k) - c\,(q_{k+1} - q_k)^2 / h$.

# %%
def energy_balance(c, u, h, time_span=100.0):
    steps = int(round(time_span / h))
    Ld = dm.Discretized(pendulum, dm.Midpoint())
    force = dm.MidpointForce(dm.SumOfForces(dm.JointDamping(c),
                                            dm.JointTorque()))
    qs, ps = jax.jit(lambda: dm.rollout(
        Ld, jnp.array([2.0]), jnp.array([0.0]), h, steps, force,
        u * jnp.ones(steps)))()
    E = np.array(energies(pendulum, qs, ps))
    dq = np.diff(np.array(qs[:, 0]))
    work = np.concatenate([[0.0], np.cumsum(u * dq - c * dq ** 2 / h)])
    return E, work, float(qs[-1, 0])


E, work, _ = energy_balance(c=0.2, u=0.0, h=0.05)
print(f"damping: energy falls from {E[0]:.3f} to {E[-1]:.3f}; "
      f"largest mismatch with the work {np.abs(E - E[0] - work).max():.4f}")
assert np.all(np.diff(E) <= 0)
assert np.isclose(E[-1], -9.810, atol=1e-3)
mismatch = np.abs(E - E[0] - work).max()
assert np.isclose(mismatch, 0.0187, atol=1e-4)

E2, work2, _ = energy_balance(c=0.2, u=0.0, h=0.025)
mismatch2 = np.abs(E2 - E2[0] - work2).max()
print(f"         at half the step the mismatch is {mismatch2:.4f}, "
      f"a factor {mismatch / mismatch2:.2f} smaller")
assert np.isclose(mismatch / mismatch2, 4.0, atol=0.05)

E, work, angle = energy_balance(c=0.2, u=1.0, h=0.05)
rest = float(np.arcsin(1.0 / 9.81))
print(f"damping and torque: the pendulum settles at angle {angle:.4f}; "
      f"the static balance sin(q) = u / (m g l) gives {rest:.4f}")
assert np.isclose(angle, rest, atol=1e-3)
