# %% [markdown]
# # Chapter 18 examples: impacts, friction and cones
#
# This notebook runs the experiments of
# [Chapter 18](https://thduynguyen.github.io/discrete-mechanics-book/chapter18):
# a ball that bounces infinitely often in four seconds, a friction force that
# is computed from the velocity, and the equivalence of Coulomb's law with one
# statement about cones.

# %%
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

g = 9.81

# %% [markdown]
# ## 1. Infinitely many impacts (Section 1)
#
# A ball falls from 1 m, and every impact returns 0.8 of its speed. The event
# times follow from the formula for free fall.

# %%
height, e = 1.0, 0.8
first = np.sqrt(2 * height / g)
last = first * (1 + e) / (1 - e)
times = first + np.concatenate(
    [[0.0], np.cumsum(2 * first * e ** np.arange(1, 200))])
print(f"first impact after {first:.3f} s, last impact after {last:.3f} s")
print("impacts before 2, 3, 4 and 4.06 s:",
      [int(np.sum(times < t)) for t in (2.0, 3.0, 4.0, 4.06)])
assert np.isclose(last, 4.064, atol=5e-4)
assert [int(np.sum(times < t)) for t in (2.0, 4.0, 4.06)] == [3, 19, 31]

# %% [markdown]
# A simulator that advances from impact to impact with a minimum time between
# impacts of $10^{-6}$ s handles 62 events and cannot continue. A step of fixed
# length passes the accumulation point: the impulse of all impacts within a
# step is one number.

# %%
print("events until the time between impacts is below 1e-6 s:",
      int(np.sum(np.diff(times) > 1e-6)) + 1)
assert int(np.sum(np.diff(times) > 1e-6)) + 1 == 62

R3 = dm.Euclidean(3)


@dm.model
class Point:
    """A mass of 1 kg under gravity."""
    def __call__(self, q, v):
        return 0.5 * jnp.dot(v, v) - g * q[2]


@dm.model
class PointOnFloor:
    """One contact between the point and the plane z = 0."""
    mu: float = 0.5

    def __call__(self, q):
        J = dm.contact_frame(jnp.array([0.0, 0.0, 1.0]))[None]
        return dm.Contacts(q[2:], J, self.mu * jnp.ones(1))


solver = partial(dm.gauss_seidel, iterations=20)
Ld = dm.GroupDiscretized(Point(), dm.Exponential(R3))
h = 0.002
qs, ps, lams, errors = jax.jit(lambda: dm.contact_rollout(
    R3, Ld, PointOnFloor(), dm.BouncingContact(e), solver,
    jnp.array([0.0, 0.0, height]), jnp.zeros(3), h, 2500))()
z = np.array(qs[:, 2])
time = h * np.arange(len(z))
impulse = np.array(lams[:, 0, 0])
hits = np.nonzero(impulse > 1e-9)[0]
before, after = np.array(ps[hits[:6], 2]), np.array(ps[hits[:6] + 1, 2])
ratio = -(after + h * g / 2) / before
print("rebound speed over approach speed of six impacts:", np.round(ratio, 4))
for t in (3.5, 3.9, 4.1, 4.5):
    print(f"largest height after {t} s: {1e3 * z[time >= t].max():.3f} mm")
print(f"deepest penetration {1e3 * -z.min():.1f} mm, at most h times the "
      f"impact speed {1e3 * h * np.sqrt(2 * g * height):.1f} mm")
mean_force = impulse[-200:].mean() / h
print(f"mean contact force in the last 0.4 s: {mean_force:.4f} N")
print(f"height at rest between {1e3 * z[-200:].min():+.3f} and "
      f"{1e3 * z[-200:].max():+.3f} mm")
assert np.isclose(1e3 * z[-200:].min(), -0.027, atol=1e-3)
assert np.isclose(1e3 * z[-200:].max(), 0.091, atol=1e-3)
assert np.allclose(ratio, e, atol=1e-3)
assert z[time >= 3.9].max() > 3e-3 and z[time >= 4.1].max() < 1e-3
assert -z.min() < h * np.sqrt(2 * g * height)
assert np.isclose(mean_force, g, atol=1e-6)

# %% [markdown]
# The solver must have converged before a number of this section means
# anything. The residual of the contact law is checked at every step.

# %%
worst = float(errors.max())
print(f"largest residual of the contact law: {worst:.1e} m/s")
assert worst < 1e-9

# %% [markdown]
# All impacts together transfer a finite impulse, the weight times the time.

# %%
total = (1 + e) / (1 - e) * np.sqrt(2 * g * height)
print(f"impulse of all impacts of 1 kg: {total:.2f} N s, "
      f"weight times time {g * last:.2f} N s")
print(f"simulated impulse in {h * len(impulse):.0f} s: "
      f"{impulse.sum():.3f} N s, weight times time "
      f"{g * h * len(impulse):.3f} N s")
speed = np.sqrt(2 * g * height)
print(f"first impact: {-speed:.2f} m/s before, {e * speed:.2f} m/s after")
assert np.isclose(total, 39.87, atol=5e-3) and np.isclose(total, g * last)
assert np.isclose(impulse.sum(), g * h * len(impulse), atol=0.05)
assert np.isclose(speed, 4.43, atol=5e-3) and np.isclose(e * speed, 3.54,
                                                         atol=5e-3)

# %% [markdown]
# ## 2. Friction as a function of the velocity (Section 1)
#
# A block slides at 1 m/s on a floor with friction coefficient 0.5. The force
# $-\mu m g\, \mathrm{sign}(v)$ makes the velocity oscillate after the stop.

# %%
mu, h = 0.5, 0.01
v, speeds = 1.0, [1.0]
for _ in range(40):
    v = v - h * mu * g * np.sign(v)
    speeds.append(v)
speeds = np.array(speeds)
print("velocity after 0.36 to 0.40 s:", np.round(speeds[-5:], 4), "m/s")
print(f"stopping time {1 / (mu * g):.3f} s, h mu g = {h * mu * g:.3f} m/s")
assert np.isclose(np.ptp(speeds[-5:]), h * mu * g)

qs, ps, lams, errors = jax.jit(lambda: dm.contact_rollout(
    R3, Ld, PointOnFloor(mu), dm.RigidContact(), solver, jnp.zeros(3),
    jnp.array([1.0, 0.0, 0.0]), h, 40))()
steps = np.diff(np.array(qs[:, 0])) / h
print("contact step, velocity in the last five steps:",
      np.abs(steps[-5:]).max())
print(f"distance {float(qs[-1, 0]):.4f} m, exact {1 / (2 * mu * g):.4f} m")
assert np.abs(steps[-5:]).max() < 1e-12 and float(errors.max()) < 1e-9
assert np.isclose(float(qs[-1, 0]), 1 / (2 * mu * g), atol=1e-4)

# %% [markdown]
# ## 3. Coulomb's law as a statement about cones (Section 5)
#
# For random relative velocities, the impulses of Coulomb's law satisfy the
# conic form, and random solutions of the conic form satisfy Coulomb's law.

# %%
rng = np.random.default_rng(0)
cone = dm.FrictionCone()


def in_cone(lam):
    return mu * lam[0] - np.linalg.norm(lam[1:])


def in_dual(w):
    return w[0] - mu * np.linalg.norm(w[1:])


def corrected(w):
    return w + np.array([mu * np.linalg.norm(w[1:]), 0.0, 0.0])


for _ in range(1000):
    # Coulomb's law, case by case, implies the conic form.
    case = rng.integers(3)
    normal, slide = abs(rng.normal()), rng.normal(size=2)
    if case == 0:                                  # separation
        w, lam = np.array([abs(rng.normal()), *slide]), np.zeros(3)
    elif case == 1:                                # sticking
        inside = rng.uniform() * mu * normal
        angle = rng.uniform(0, 2 * np.pi)
        w = np.zeros(3)
        lam = np.array([normal, inside * np.cos(angle),
                        inside * np.sin(angle)])
    else:                                          # sliding
        w = np.array([0.0, *slide])
        lam = np.array([normal, *(-mu * normal * slide
                                  / np.linalg.norm(slide))])
    s = corrected(w)
    assert in_cone(lam) > -1e-14 and in_dual(s) > -1e-14
    assert abs(lam @ s) < 1e-14
    # The power of the contact is minus mu lam_n |w_t|.
    assert np.isclose(lam @ w, -mu * lam[0] * np.linalg.norm(w[1:]))

    # The conic form implies the law: split a random vector into lam in K
    # and s in K*, with lam . s = 0, and undo the correction.
    x = rng.normal(size=3)
    lam = np.array(cone.project(jnp.array(x), mu))
    s = lam - x
    w = s - np.array([mu * np.linalg.norm(s[1:]), 0.0, 0.0])
    slip = np.linalg.norm(w[1:])
    assert w[0] > -1e-12 and lam[0] * w[0] < 1e-12
    if lam[0] > 1e-9 and slip > 1e-9:
        assert np.allclose(lam[1:], -mu * lam[0] * w[1:] / slip, atol=1e-9)
print("Coulomb's law and its conic form agree on 2,000 random samples")

# %% [markdown]
# Without the correction, a sliding contact separates: the velocity on the
# boundary of the dual cone has the normal component $\mu \|w_t\|$.

# %%
lift = mu * 1.0
print(f"half angle of the friction cone: {np.degrees(np.arctan(mu)):.1f} deg")
print(f"sliding at 1 m/s without the correction: lift {lift:.1f} m/s")
w = np.array([lift, 1.0, 0.0])
lam = np.array([1.0, -mu, 0.0])
assert np.isclose(np.degrees(np.arctan(mu)), 26.6, atol=0.05)
assert np.isclose(in_dual(w), 0.0) and np.isclose(lam @ w, 0.0)

# %% [markdown]
# ## 4. Momentum and energy of an impulse (Section 5)
#
# An impulse changes the kinetic energy by its product with the mean of the
# relative velocities before and after. Contacts between two bodies leave the
# total momentum unchanged.

# %%
for _ in range(100):
    A = rng.normal(size=(6, 6))
    M, J = A @ A.T + np.eye(6), rng.normal(size=(3, 6))
    before, lam = rng.normal(size=6), rng.normal(size=3)
    after = before + np.linalg.solve(M, J.T @ lam)
    gain = 0.5 * after @ M @ after - 0.5 * before @ M @ before
    assert np.isclose(gain, lam @ J @ (before + after) / 2)

    # A frictionless impact with restitution e.
    n = J[0]
    W = n @ np.linalg.solve(M, n)
    approach = n @ before
    impulse_n = -(1 + e) * approach / W
    after = before + np.linalg.solve(M, n) * impulse_n
    gain = 0.5 * after @ M @ after - 0.5 * before @ M @ before
    assert np.isclose(n @ after, -e * approach)
    assert np.isclose(gain, -(1 - e ** 2) * approach ** 2 / (2 * W))
print(f"energy lost at an impact of the ball: {1 - e ** 2:.2f} of its "
      "kinetic energy")
assert np.isclose(1 - e ** 2, 0.36)

two = dm.Power(dm.body_group(), 2)
key = jax.random.key(1)
q = two.exp(jax.random.normal(key, (two.dim,)))
normal = jnp.array([0.48, 0.6, 0.64])
J = dm.contact_jacobian(q, 0, 1, jnp.array([0.3, -0.2, 0.5]), normal)
# The displacement xi of the two bodies when the world moves by zeta.
worst = 0.0
for zeta in np.eye(6):
    turn, shift = jnp.array(zeta[:3]), jnp.array(zeta[3:])
    R, x = q
    xi = jnp.concatenate([jnp.concatenate(
        [R[i].T @ turn, shift + jnp.cross(turn, x[i])]) for i in range(2)])
    worst = max(worst, float(jnp.abs(J @ xi).max()))
print(f"largest relative velocity for a common motion: {worst:.1e}")
assert worst < 1e-14

distance = 1 / (2 * mu * g)
print(f"work of friction until the block stops: {mu * g * distance:.3f} J, "
      "kinetic energy 0.5 J")
assert np.isclose(mu * g * distance, 0.5)

# %%
figure = go.Figure()
figure.add_scatter(x=time, y=z, name="height (m)")
figure.update_layout(xaxis_title="time (s)", yaxis_title="height (m)",
                     title="A ball that bounces infinitely often")
figure.show()
np.savez("tools/src/fig_chapter18.npz", time=time, z=z, speeds=speeds,
         steps=steps)
