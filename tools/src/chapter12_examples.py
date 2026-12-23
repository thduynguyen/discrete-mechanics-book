# %% [markdown]
# # Chapter 12 examples: a tumbling block and a body with thrust
#
# This notebook runs the experiments of
# [Chapter 12](https://thduynguyen.github.io/discrete-mechanics-book/chapter12):
# a free block on SO(3) for 100,000 steps under five integrators, and a body
# with gravity and thrust on SE(3) and on SO(3) x R^3.

# %%
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from scipy.special import ellipk

import dmech as dm

# %% [markdown]
# ## 1. Systems and integrators (Section 1)

# %%
SO3, SE3, pair = dm.SO3(), dm.SE3(), dm.body_group()
m = 1.2
inertia = dm.box_inertia(m, jnp.array([0.3, 0.2, 0.1]))
inverse = jnp.linalg.inv(inertia)
I1, I2, I3 = np.diag(np.array(inertia))
R0, w0 = jnp.eye(3), jnp.array([0.1, 10.0, 0.1])
p0 = inertia @ w0
E0 = float(0.5 * w0 @ p0)
free = dm.FreeRotation(inertia)


def variational(Ld):
    return lambda state, h: dm.group_step(SO3, Ld, *state, h, iterations=6)


def semi_implicit(state, h):
    R, p = state
    w = inverse @ p
    p = p + h * jnp.cross(p, w)
    return R @ SO3.exp(h * inverse @ p), p


def runge_kutta(state, h):
    def rate(state):
        R, p = state
        w = inverse @ p
        return R @ dm.hat(w), jnp.cross(p, w)

    def shift(k, c):
        return jax.tree.map(lambda x, y: x + c * y, state, k)

    k1 = rate(state)
    k2 = rate(shift(k1, h / 2))
    k3 = rate(shift(k2, h / 2))
    k4 = rate(shift(k3, h))
    return jax.tree.map(
        lambda x, a, b, c, d: x + h * (a + 2 * b + 2 * c + d) / 6,
        state, k1, k2, k3, k4)


methods = {
    "exponential": variational(
        dm.GroupDiscretized(free, dm.Exponential(SO3))),
    "Cayley": variational(dm.GroupDiscretized(free, dm.Cayley())),
    "Moser-Veselov": variational(dm.MoserVeselov(inertia)),
    "Runge-Kutta": runge_kutta,
    "semi-implicit": semi_implicit,
}


def simulate(method, h, steps, every=1):
    def advance(state, _):
        for _ in range(every):
            state = method(state, h)
        return state, state
    _, (Rs, ps) = jax.lax.scan(advance, (R0, p0), None,
                               length=steps // every)
    return Rs, ps

# %% [markdown]
# ## 2. Energy, momentum and orthogonality over 100,000 steps (Section 2)

# %%
def diagnostics(Rs, ps):
    E = 0.5 * jnp.einsum("ki,ij,kj->k", ps, inverse, ps) / E0 - 1
    world = jnp.einsum("kij,kj->ki", Rs, ps) - p0
    gram = jnp.einsum("kji,kjl->kil", Rs, Rs) - jnp.eye(3)
    return (np.abs(np.array(E)),
            np.array(jnp.linalg.norm(world, axis=1) / jnp.linalg.norm(p0)),
            np.array(jnp.linalg.norm(gram, axis=(1, 2))))


h, steps = 0.02, 100000
runs = {}
for name in ("exponential", "Cayley", "Moser-Veselov", "Runge-Kutta"):
    runs[name] = diagnostics(*jax.jit(
        lambda: simulate(methods[name], h, steps))())
    E, L, O = runs[name]
    half = steps // 2
    print(f"{name:14s} energy {E[:half].max():.2e} {E[half:].max():.2e}   "
          f"momentum {L[:half].max():.1e} {L[half:].max():.1e}   "
          f"R^T R - I {O[-1]:.1e}")
for name in ("exponential", "Cayley", "Moser-Veselov"):
    E, L, O = runs[name]
    assert L.max() < 1e-9 and O.max() < 1e-11
for name in ("exponential", "Cayley"):
    E = runs[name][0]
    assert np.isclose(E[:half].max(), E[half:].max(), rtol=1e-3)
# The Moser-Veselov integrator conserves the energy of a free body as well.
assert runs["Moser-Veselov"][0].max() < 1e-11
E, L, O = runs["Runge-Kutta"]
assert np.isclose(E[:half].max(), 1.1e-4, rtol=0.05)
assert np.isclose(E[half:].max(), 2.1e-4, rtol=0.05)
assert np.isclose(E[half:].max() / E[:half].max(), 2.0, atol=0.05)
assert np.isclose(L[-1], 2.1e-4, rtol=0.05)
assert np.isclose(O[-1], 0.138, atol=2e-3)
assert np.isclose(runs["exponential"][0].max(), 7.7e-4, atol=1e-5)
assert np.isclose(runs["Cayley"][0].max(), 2.2e-3, atol=1e-4)

Rs, ps = jax.jit(lambda: simulate(methods["semi-implicit"], h, 2000))()
E = np.array(0.5 * jnp.einsum("ki,ij,kj->k", ps, inverse, ps)) / E0
assert not np.isfinite(E[1999])
print(f"semi-implicit  energy after 1,000 steps {E[999]:.2f} E_0, "
      f"after 2,000 steps {E[1999]:.3g} E_0")
assert np.isclose(E[999], 17.9, atol=0.1)

# %% [markdown]
# ## 3. The time between two flips (Section 3)
#
# The exact time between two flips is $2 K(k) / a$, where $K$ is the
# complete elliptic integral of the first kind.

# %%
E_exact, L2 = E0, float(p0 @ p0)
# The middle component of omega oscillates between its two turning points.
A = (2 * E_exact * I3 - L2) * I2 / ((I3 - I2) * L2)
B = (L2 - 2 * E_exact * I1) * I2 / ((I2 - I1) * L2)
# With L^2 fixed, w2 = w_max sn(a t, k); both turning points scale as below.
small = np.sqrt((2 * E_exact * I3 - L2) / (I2 * (I3 - I2)))
large = np.sqrt((L2 - 2 * E_exact * I1) / (I2 * (I2 - I1)))
top, other = min(small, large), max(small, large)
k2 = (top / other) ** 2
rate = np.sqrt((I2 - I1) * (I3 - I2) / (I1 * I3)) * other
half_period = 2 * ellipk(k2) / rate
print(f"exact time between flips: {half_period:.4f} s")
assert np.isclose(half_period, 2.5551, atol=1e-4)


def time_between_flips(name, h, T=60.0):
    _, ps = jax.jit(lambda: simulate(methods[name], h, int(round(T / h))))()
    p2 = np.concatenate([[float(p0[1])], np.array(ps[:, 1])])
    k = np.flatnonzero(np.diff(np.sign(p2)))
    times = h * (k + p2[k] / (p2[k] - p2[k + 1]))
    return np.diff(times).mean()


quoted = {"exponential": (-0.05, -0.01), "Cayley": (54.1, 13.7),
          "Moser-Veselov": (-27.8, -6.9)}
for name in ("exponential", "Cayley", "Moser-Veselov"):
    errors = [1e3 * (time_between_flips(name, step) - half_period)
              for step in (0.02, 0.01)]
    print(f"{name:14s} error {errors[0]:+.3f} ms at h = 0.02, "
          f"{errors[1]:+.3f} ms at h = 0.01")
    assert np.allclose(errors, quoted[name], rtol=0,
                       atol=0.005 if name == "exponential" else 0.05)

# %%
Rs, ps = jax.jit(lambda: simulate(methods["exponential"], 0.01, 1000))()
time = 0.01 * np.arange(1, 1001)
figure = go.Figure()
for i, label in enumerate(("long axis", "middle axis", "short axis")):
    figure.add_scatter(x=time, y=np.array(ps @ inverse)[:, i], name=label)
figure.update_layout(xaxis_title="time (s)",
                     yaxis_title="angular velocity (rad/s)",
                     title="The free block flips about its middle axis")
figure.show()

# %% [markdown]
# ## 4. A body with gravity and thrust (Section 4)
#
# The block carries a thruster along its body z axis and a small constant
# torque about its body y axis, so that it flies a loop. The wrench is
# constant in the body frame: on SE(3) it is the generalized force itself,
# and on SO(3) x R^3 its force part is turned into the fixed frame.

# %%
@dm.model
class BodyWrench:
    """A torque and a force fixed in the body frame."""
    turned: bool = dm.static(False)

    def __call__(self, q, v, u):
        return jnp.concatenate([u[:3], q[0] @ u[3:] if self.turned
                                else u[3:]])


body = dm.RigidBody(m, inertia)
wrench = jnp.array([0.0, 0.02, 0.0, 0.0, 0.0, 1.5 * m * 9.81])
q0 = (jnp.eye(3), jnp.zeros(3))
T = 1.0


def fly(group, h, steps):
    psi = dm.Exponential(group)
    force = dm.EndpointForce(BodyWrench(group is not SE3), psi)
    return jax.jit(lambda: dm.group_rollout(
        group, dm.GroupDiscretized(body, psi), q0, jnp.zeros(6), h, steps,
        force, jnp.tile(wrench, (steps, 1)), iterations=6))()


(Rf, xf), _ = fly(pair, T / 6400, 6400)
final = {}
for name, group in (("SE(3)", SE3), ("SO(3) x R^3", pair)):
    errors = []
    for n in (50, 100, 200):
        (Rs, xs), _ = fly(group, T / n, n)
        errors.append((float(jnp.linalg.norm(xs[-1] - xf[-1])),
                       float(jnp.linalg.norm(SO3.log(Rf[-1].T @ Rs[-1])))))
    order = np.log2(errors[1][0] / errors[2][0])
    final[name] = errors
    print(f"{name:12s} position error "
          + " ".join(f"{e[0]:.2e}" for e in errors)
          + f"   order {order:.2f};  angle error {errors[-1][1]:.1e}")
    assert np.isclose(order, 2.0, atol=0.05)
assert np.allclose([e[0] for e in final["SE(3)"]],
                   [2.41e-2, 6.20e-3, 1.56e-3], rtol=0.01)
assert np.allclose([e[0] for e in final["SO(3) x R^3"]],
                   [4.70e-4, 1.18e-4, 2.94e-5], rtol=0.01)
assert np.isclose(final["SE(3)"][-1][1], 3.6e-3, atol=5e-5)
assert final["SO(3) x R^3"][-1][1] < 1e-11
turned = float(jnp.linalg.norm(jnp.array([0.0, 0.02, 0.0]))) / I2 / 2
distance = float(jnp.linalg.norm(xf[-1]))
print(f"the body has turned by {turned:.2f} rad and is {distance:.2f} m from "
      "its start")
assert np.isclose(turned, 1.0, atol=0.01)
assert np.isclose(distance, 2.5, atol=0.05)

# %% [markdown]
# The world momentum changes exactly by the discrete impulses. On
# SO(3) x R^3 the linear part of $p$ is the world momentum itself.

# %%
h, steps = 0.02, 50
(Rs, xs), ps = fly(pair, h, steps)
gravity = jnp.array([0.0, 0.0, -m * 9.81])
thrust = jnp.einsum("kij,j->ki", Rs, wrench[3:])
impulse = 0.5 * h * (thrust[:-1] + thrust[1:]) + h * gravity
mismatch = float(jnp.abs(jnp.diff(ps[:, 3:], axis=0) - impulse).max())
print(f"largest mismatch between momentum change and impulse {mismatch:.1e}")
assert mismatch < 1e-13


def work_mismatch(h, steps):
    (Rs, xs), ps = fly(pair, h, steps)
    omega = ps[:, :3] @ inverse
    E = (0.5 * jnp.sum(omega * ps[:, :3], axis=1)
         + 0.5 * jnp.sum(ps[:, 3:] ** 2, axis=1) / m + m * 9.81 * xs[:, 2])
    thrust = jnp.einsum("kij,j->ki", Rs, wrench[3:])
    turn = jax.vmap(lambda a, b: SO3.log(a.T @ b))(Rs[:-1], Rs[1:])
    work = (jnp.sum(0.5 * (thrust[:-1] + thrust[1:]) * jnp.diff(xs, axis=0),
                    axis=1) + turn @ wrench[:3])
    return (float(jnp.abs(E[1:] - E[0] - jnp.cumsum(work)).max()),
            float(E[-1] - E[0]))


coarse, gained = work_mismatch(0.02, 50)
fine, _ = work_mismatch(0.01, 100)
print(f"the thruster adds {gained:.2f} J; energy and work differ by "
      f"{coarse:.4f} J at h = 0.02 and {fine:.4f} J at h = 0.01")
assert np.isclose(gained, 45.94, atol=0.01)
assert np.isclose(coarse, 0.0080, atol=1e-4)
assert np.isclose(fine, 0.0020, atol=1e-4)

# %% [markdown]
# ## 5. Failure modes (Section 5)
#
# The angle that a body turns in one step bounds the step size. The spin
# here is about the long axis, with a small tilt.

# %%
def step_residual(psi, angle, h=0.01):
    Ld = dm.GroupDiscretized(free, psi)
    p = inertia @ (angle / h * jnp.array([1.0, 0.1, 0.1]))
    R1, _ = dm.group_step(SO3, Ld, R0, p, h)
    left = p + dm.group_D1(SO3, Ld, R0, R1, h)
    return float(jnp.linalg.norm(left) / jnp.linalg.norm(p))


for name, angle in (("exponential", 3.0), ("Cayley", 2.0)):
    psi = dm.Cayley() if name == "Cayley" else dm.Exponential(SO3)
    assert step_residual(psi, angle) < 1e-13
assert np.isclose(step_residual(dm.Cayley(), 3.0), 0.04, atol=0.005)
assert step_residual(dm.Exponential(SO3), 4.0) > 1e-2
for angle in (0.5, 1.0, 2.0, 3.0, 4.0):
    print(f"{angle:.1f} rad per step: residual "
          f"exponential {step_residual(dm.Exponential(SO3), angle):.1e}, "
          f"Cayley {step_residual(dm.Cayley(), angle):.1e}")

# Runge-Kutta is more accurate than the second-order methods for a while.
at_10s = {name: simulate(methods[name], 0.01, 1000)[0][-1]
          for name in ("exponential", "Runge-Kutta")}
exact = simulate(methods["Runge-Kutta"], 0.001, 10000, every=10)[0][-1]
for name, R in at_10s.items():
    print(f"{name:12s} orientation error after 10 s at h = 0.01: "
          f"{float(jnp.linalg.norm(R - exact)):.1e}")
errors = {name: float(jnp.linalg.norm(R - exact)) for name, R in at_10s.items()}
assert np.isclose(errors["Runge-Kutta"], 1.3e-4, rtol=0.05)
assert np.isclose(errors["exponential"], 6.8e-3, rtol=0.05)

# %% [markdown]
# ## 6. Data of the figures

# %%
steps = 100000
index = np.unique(np.logspace(1, np.log10(steps), 120).astype(int)) - 1
largest = {name.replace("-", "_"): np.maximum.accumulate(runs[name][0])[index]
           for name in ("exponential", "Cayley", "Runge-Kutta")}
(Rs, xs), _ = fly(pair, 0.02, 50)
np.savez("tools/src/fig_chapter12.npz", time=0.02 * (index + 1),
         R=np.array(Rs)[::10], x=np.array(xs), **largest)
