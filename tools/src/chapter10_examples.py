# %% [markdown]
# # Chapter 10 examples: equations and integrators of a rigid body
#
# This notebook checks every identification of
# [Chapter 10](https://thduynguyen.github.io/discrete-mechanics-book/chapter10):
# the general equation and the general step on a Lie group reproduce the
# methods of Part I, the equations of Euler and Newton-Euler, the heavy top,
# the Cayley step and the Moser-Veselov integrator.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

# %% [markdown]
# ## 1. The body (Section 1)

# %%
SO3, SE3, pair = dm.SO3(), dm.SE3(), dm.body_group()
m = 1.2
inertia = dm.box_inertia(m, jnp.array([0.3, 0.2, 0.1]))
inverse = jnp.linalg.inv(inertia)
g = 9.81
e3 = jnp.array([0.0, 0.0, 1.0])
key = jax.random.key(0)
k1, k2, k3 = jax.random.split(key, 3)

# %% [markdown]
# ## 2. Flat coordinates give the methods of Part I (Section 2)
#
# On the group $\mathbb{R}^2$ with the identity map as retraction, the group
# step of the double pendulum takes the same step as the flat code.

# %%
flat = dm.Euclidean(2)
double_pendulum = dm.DoublePendulum()
q, p = jnp.array([0.5, 1.0]), jnp.array([1.0, 2.0])
for rule, nodes, weights in ((dm.LeftRectangle(), (0.0,), (1.0,)),
                             (dm.Midpoint(), (0.5,), (1.0,)),
                             (dm.Trapezoid(), (0.0, 1.0), (0.5, 0.5))):
    a = dm.step(dm.Discretized(double_pendulum, rule), q, p, 0.01)
    b = dm.group_step(flat, dm.GroupDiscretized(
        double_pendulum, dm.Exponential(flat), nodes, weights), q, p, 0.01)
    assert np.allclose(a[0], b[0], rtol=0, atol=1e-14)
    assert np.allclose(a[1], b[1], rtol=0, atol=1e-14)
    print(f"{type(rule).__name__:14s} same step on the group R^2")

# %% [markdown]
# ## 3. Euler's equations (Section 3)

# %%
w = jax.random.normal(k1, (3,))
R = SO3.exp(jax.random.normal(k2, (3,)))
f = 0.01 * jax.random.normal(k3, (3,))
general = dm.euler_poincare(SO3, dm.FreeRotation(inertia), R, w, f)
euler = inverse @ (jnp.cross(inertia @ w, w) + f)
assert np.allclose(general, euler, atol=1e-12)
print("SO(3): I dw/dt = I w x w + torque")

# %% [markdown]
# ## 4. The Newton-Euler equations on two groups (Section 4)
#
# The same Lagrangian class gives the equations in the body frame on SE(3)
# and in mixed frames on SO(3) x R^3.

# %%
body = dm.RigidBody(m, inertia)
v = jax.random.normal(k2, (6,))
f = jax.random.normal(k3, (6,))
pose = (R, jnp.array([0.3, -0.2, 1.0]))
omega, nu = v[:3], v[3:]
rotation = inverse @ (jnp.cross(inertia @ omega, omega) + f[:3])

on_se3 = dm.euler_poincare(SE3, body, pose, v, f)
by_hand = (jnp.cross(m * nu, omega) - m * g * R.T @ e3 + f[3:]) / m
assert np.allclose(on_se3, jnp.concatenate([rotation, by_hand]), atol=1e-11)
print("SE(3): m dnu/dt = m nu x omega - m g R^T e3 + force")

on_pair = dm.euler_poincare(pair, body, pose, v, f)
by_hand = (-m * g * e3 + f[3:]) / m
assert np.allclose(on_pair, jnp.concatenate([rotation, by_hand]), atol=1e-11)
print("SO(3) x R^3: m d^2x/dt^2 = - m g e3 + force")

# %% [markdown]
# The two groups differ in one discrete step. A block without gravity spins
# at 10 rad/s about the vertical and moves at 1 m/s along x. Its centre of
# mass should cover 1 m in 1 s.

# %%
weightless = dm.RigidBody(m, inertia, g=0.0)
start = (jnp.eye(3), jnp.zeros(3))
spin = jnp.array([0.0, 0.0, 10.0])
velocity = jnp.array([1.0, 0.0, 0.0])
p0 = jnp.concatenate([inertia @ spin, m * velocity])
h, steps = 0.02, 50
ends = {}
for name, group in (("SE(3)", SE3), ("SO(3) x R^3", pair)):
    Ld = dm.GroupDiscretized(weightless, dm.Exponential(group))
    (Rs, xs), _ = jax.jit(lambda: dm.group_rollout(
        group, Ld, start, p0, h, steps, iterations=8))()
    ends[name] = np.array(xs[-1])
    print(f"{name:12s} centre of mass after 1 s: {ends[name].round(6)}")
assert np.allclose(ends["SO(3) x R^3"], [1.0, 0.0, 0.0], atol=1e-12)
angle = h * 10.0
predicted = 2 * (1 - np.cos(angle)) / angle ** 2
assert np.isclose(ends["SE(3)"][0], predicted, atol=1e-4)
assert np.isclose(1 - ends["SE(3)"][0], 0.0033, atol=1e-4)
print(f"error on SE(3): {1 - ends['SE(3)'][0]:.5f} m, "
      f"about (h |omega|)^2 / 12 = {angle ** 2 / 12:.5f}")

# %% [markdown]
# ## 5. The heavy top (Section 5)

# %%
top = dm.HeavyTop(inertia=jnp.diag(jnp.array([1.7e-4, 1.7e-4, 4.0e-5])),
                  lever=jnp.array([0.0, 0.0, 0.04]), m=0.1)
general = dm.euler_poincare(SO3, top, R, w, jnp.zeros(3))
by_hand = jnp.linalg.solve(top.inertia, jnp.cross(top.inertia @ w, w)
                           + top.m * g * jnp.cross(R.T @ e3, top.lever))
assert np.allclose(general, by_hand, atol=1e-10)

# Steady precession: the axis keeps the tilt theta and turns about the
# vertical at the rate Omega that solves
#   I_1 cos(theta) Omega^2 - I_3 omega_3 Omega + m g l = 0.
theta, spin, I1, I3, mgl = 0.5, 200.0, 1.7e-4, 4.0e-5, 0.1 * g * 0.04
a = I1 * np.cos(theta)
Omega = (I3 * spin - np.sqrt((I3 * spin) ** 2 - 4 * a * mgl)) / (2 * a)
R0 = SO3.exp(jnp.array([theta, 0.0, 0.0]))
p0 = top.inertia @ jnp.array([0.0, Omega * np.sin(theta), spin])
Ld = dm.GroupDiscretized(top, dm.Cayley())
Rs, ps = jax.jit(lambda: dm.group_rollout(SO3, Ld, R0, p0, 1e-4, 10000,
                                          iterations=5))()
axis = np.array(Rs[:, :, 2])
azimuth = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
rate = azimuth[-1] - azimuth[0]                     # the run lasts 1 s
tilt = np.arccos(axis[:, 2])
print(f"precession rate {rate:.4f} rad/s, steady solution {Omega:.4f} rad/s")
print(f"tilt between {tilt.min():.5f} and {tilt.max():.5f} rad")
assert np.isclose(Omega, 5.461, atol=1e-3)
assert np.isclose(rate, Omega, rtol=1e-3)
assert np.ptp(tilt) < 3e-5

# %% [markdown]
# ## 6. The Cayley step in closed form (Section 6)

# %%
h = 0.01
w0 = jnp.array([0.1, 10.0, 0.1])
p0 = inertia @ w0
R0 = jnp.eye(3)
free = dm.FreeRotation(inertia)
R1, p1 = dm.group_step(SO3, dm.GroupDiscretized(free, dm.Cayley()), R0, p0, h)
w = dm.cayley_velocity(inertia, p0, h)
assert np.allclose(R1, R0 @ dm.Cayley()(h * w), atol=1e-14)
assert np.allclose(p1, p0 - h * jnp.cross(w, inertia @ w), atol=1e-15)
assert np.allclose(dm.cayley_momentum(inertia, w, h), p0, atol=1e-16)

# The residual of the cubic equation at every step of a 10 s run.
_, ps = jax.jit(lambda: dm.group_rollout(
    SO3, dm.GroupDiscretized(free, dm.Cayley()), R0, p0, h, 1000,
    iterations=7))()


def largest_residual(n):
    def relative(p):
        w = dm.cayley_velocity(inertia, p, h, n)
        return (jnp.linalg.norm(dm.cayley_momentum(inertia, w, h) - p)
                / jnp.linalg.norm(p))
    return float(jax.vmap(relative)(ps).max())


for n, quoted in ((1, 6e-6), (2, 6e-13), (3, 3e-16)):
    print(f"{n} Newton iterations: largest relative residual "
          f"{largest_residual(n):.1e}")
    assert largest_residual(n) < 1.2 * quoted

# %% [markdown]
# ## 7. The Moser-Veselov integrator (Section 7)

# %%
moser_veselov = dm.MoserVeselov(inertia)
R1, p1 = dm.group_step(SO3, moser_veselov, R0, p0, h)
Delta = R0.T @ R1
dual = 0.5 * jnp.trace(inertia) * jnp.eye(3) - inertia
assert np.allclose(h * dm.hat(p0), Delta @ dual - dual @ Delta.T, atol=1e-16)
assert np.allclose(p1, Delta.T @ p0, atol=1e-15)
print("h hat(p0) = Delta I_d - I_d Delta^T and p1 = Delta^T p0")


# The same Lagrangian is h L(v) for the retraction that turns about w by the
# angle 2 arcsin(|w| / 2).
def chord_velocity(Delta):
    w = SO3.log(Delta)
    angle = jnp.linalg.norm(w)
    return 2 * jnp.sin(angle / 2) / angle * w / h


for a, b in jax.random.normal(jax.random.key(4), (20, 2, 3)):
    Ra, Rb = SO3.exp(a), SO3.exp(a) @ SO3.exp(b)
    v = chord_velocity(Ra.T @ Rb)
    assert np.isclose(moser_veselov(Ra, Rb, h), h * 0.5 * v @ inertia @ v,
                      rtol=1e-12)
print("L_d = h L(v) for the retraction by the angle 2 arcsin(|w| / 2)")


def run(Ld, h, steps):
    return jax.jit(lambda: dm.group_rollout(SO3, Ld, R0, p0, h, steps,
                                            iterations=7))()


reference = run(dm.GroupDiscretized(free, dm.Exponential(SO3)),
                1.0 / 25600, 25600)[0][-1]
E0 = float(0.5 * p0 @ inverse @ p0)
table = {}
for name, Ld in (
        ("exponential", dm.GroupDiscretized(free, dm.Exponential(SO3))),
        ("Cayley", dm.GroupDiscretized(free, dm.Cayley())),
        ("Moser-Veselov", moser_veselov)):
    errors = [float(jnp.linalg.norm(SO3.log(
        reference.T @ run(Ld, 1.0 / n, n)[0][-1]))) for n in (100, 200, 400)]
    _, ps = run(Ld, 0.01, 10000)
    ps = np.array(ps)
    E = 0.5 * np.einsum("ki,ij,kj->k", ps, np.array(inverse), ps)
    table[name] = (np.abs(E / E0 - 1).max(), errors[0],
                   np.log2(errors[1] / errors[2]))
    print(f"{name:14s} energy error {table[name][0]:.2e}   angle error at "
          f"t = 1 s {errors[0]:.2e} rad   order {table[name][2]:.3f}")
assert np.isclose(table["exponential"][0], 1.9e-4, atol=1e-5)
assert np.isclose(table["Cayley"][0], 5.7e-4, atol=1e-5)
assert np.isclose(table["exponential"][1], 2.7e-4, atol=1e-5)
assert np.isclose(table["Cayley"][1], 3.3e-2, atol=1e-3)
assert table["Moser-Veselov"][0] < 1e-11
assert np.isclose(table["Moser-Veselov"][1], 1.7e-2, atol=1e-3)
assert all(np.isclose(row[2], 2.0, atol=0.03) for row in table.values())

# %% [markdown]
# ## 8. The rate of a steady spin (Section 7)
#
# A spin about a principal axis is a steady rotation. With
# $\theta = h |\omega|$, one step should turn the body by $\theta$. The
# exponential map does; the Cayley step turns by $\theta (1 - \theta^2/3)$
# and the Moser-Veselov step by $\theta (1 + \theta^2/6)$, to leading order.

# %%
theta = 0.1
p_steady = inertia @ jnp.array([0.0, 0.0, theta / h])
for name, Ld, factor in (
        ("exponential", dm.GroupDiscretized(free, dm.Exponential(SO3)), 0.0),
        ("Cayley", dm.GroupDiscretized(free, dm.Cayley()), -1 / 3),
        ("Moser-Veselov", moser_veselov, 1 / 6)):
    R1, _ = dm.group_step(SO3, Ld, R0, p_steady, h)
    turned = float(jnp.linalg.norm(SO3.log(R1)))
    print(f"{name:14s} turns by {turned:.6f} rad; relative error "
          f"{turned / theta - 1:+.2e}, predicted {factor * theta ** 2:+.2e}")
    assert np.isclose(turned / theta - 1, factor * theta ** 2, atol=3e-5)

# %% [markdown]
# ## 9. The inertia matrix (Section 3)
#
# The inertia matrix of a box is the sum over its mass points of
# $m_i (|r_i|^2 I - r_i r_i^\top)$.

# %%
n = 40
axes = [side * ((np.arange(n) + 0.5) / n - 0.5) for side in (0.3, 0.2, 0.1)]
r = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
mass = m / len(r)
summed = mass * (np.sum(r ** 2) * np.eye(3) - r.T @ r)
print("sum over mass points:", np.diag(summed).round(5))
print("closed formula:      ", np.diag(np.array(inertia)).round(5))
assert np.allclose(summed, inertia, atol=1e-5)
assert np.allclose(np.diag(np.array(inertia)), [0.005, 0.010, 0.013])
assert np.allclose(mass * r.T @ r, dual, atol=1e-5)
