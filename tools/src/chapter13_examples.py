# %% [markdown]
# # Chapter 13 examples: a pendulum on a rod that keeps its length
#
# This notebook runs the experiments of
# [Chapter 13](https://thduynguyen.github.io/discrete-mechanics-book/chapter13):
# the drift of the rod length when the constraint is imposed on the
# acceleration, and the constrained variational step, which imposes it on
# the configuration.

# %%
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

# %% [markdown]
# ## 1. The rod length drifts (Section 1)
#
# A mass of 1 kg hangs on a rod of 1 m and starts at rest at 1 radian. The
# constraint is $\phi(x) = \|x\| - \ell$. The tension is chosen so that
# $\ddot{\phi} = 0$ at the current state.

# %%
g = 9.81
gravity = jnp.array([0.0, -g])
x0 = jnp.array([jnp.sin(1.0), -jnp.cos(1.0)])
v0 = jnp.zeros(2)


def acceleration(x, v, alpha=0.0):
    """Newton's law with the multiplier of phi'' + 2 a phi' + a^2 phi = 0."""
    r = jnp.linalg.norm(x)
    J = x / r
    phi, phi_dot = r - 1.0, J @ v
    lam = -(J @ gravity + (v @ v - phi_dot ** 2) / r
            + 2 * alpha * phi_dot + alpha ** 2 * phi)
    return gravity + lam * J


def semi_implicit(state, h, alpha=0.0):
    x, v = state
    v = v + h * acceleration(x, v, alpha)
    return x + h * v, v


def runge_kutta(state, h):
    rate = lambda s: (s[1], acceleration(*s))
    shift = lambda k, c: jax.tree.map(lambda a, b: a + c * b, state, k)
    k1 = rate(state)
    k2 = rate(shift(k1, h / 2))
    k3 = rate(shift(k2, h / 2))
    k4 = rate(shift(k3, h))
    return jax.tree.map(
        lambda s, a, b, c, d: s + h * (a + 2 * b + 2 * c + d) / 6,
        state, k1, k2, k3, k4)


def simulate(method, h, T):
    def advance(state, _):
        state = method(state, h)
        return state, state
    _, (xs, vs) = jax.lax.scan(advance, (x0, v0), None,
                               length=int(round(T / h)))
    return np.array(xs)


drift = simulate(semi_implicit, 0.01, 20.0)
length = np.linalg.norm(drift, axis=1)
for t in (5, 10, 20):
    print(f"semi-implicit Euler, h = 0.01: rod length {length[100 * t - 1]:.2f}"
          f" m after {t} s")
assert np.allclose(length[[499, 999, 1999]], [1.13, 1.30, 1.68], atol=5e-3)

rk = np.linalg.norm(simulate(runge_kutta, 0.01, 1000.0), axis=1)
for t in (250, 500, 1000):
    print(f"Runge-Kutta, h = 0.01: rod length {rk[100 * t - 1]:.3f} m "
          f"after {t} s")
assert np.allclose(rk[[24999, 49999, 99999]], [0.995, 0.981, 0.922],
                   atol=1e-3)

for alpha in (5.0, 20.0, 100.0):
    stabilized = np.linalg.norm(simulate(
        lambda s, h: semi_implicit(s, h, alpha), 0.01, 20.0), axis=1)
    print(f"feedback with rate {alpha:.0f} 1/s: largest length error "
          f"{np.abs(stabilized - 1).max():.4f} m")
    if alpha == 5.0:
        assert np.isclose(np.abs(stabilized - 1).max(), 0.019, atol=1e-4)
    if alpha == 20.0:
        assert np.isclose(np.abs(stabilized - 1).max(), 0.005, atol=1e-4)
    if alpha == 100.0:
        assert not np.isfinite(stabilized[-1])

# %% [markdown]
# Many engines impose the constraint on the velocity at the end of the step,
# $J v_{k+1} = 0$, or with a feedback term $J v_{k+1} = -\beta \phi / h$.


# %%
def velocity_level(state, h, beta=0.0):
    x, v = state
    v = v + h * gravity
    normal = x / jnp.linalg.norm(x)
    v = v - normal * (normal @ v
                      + beta * (jnp.linalg.norm(x) - 1.0) / h)
    return x + h * v, v


for beta, expected in ((0.0, 0.32), (0.2, 0.0022)):
    lengths = np.linalg.norm(simulate(
        lambda s, h: velocity_level(s, h, beta), 0.01, 20.0), axis=1)
    error = np.abs(lengths - 1).max()
    print(f"constraint on the velocity, feedback {beta}: rod length "
          f"{lengths[-1]:.4f} m after 20 s, largest error {error:.4f} m")
    assert np.isclose(error, expected, rtol=0.02)

# %% [markdown]
# ## 2. The constrained variational step (Section 3)
#
# The same pendulum in Cartesian coordinates, with $\phi(x) = \|x\| - \ell$
# imposed at the end of every step.

# %%
R2 = dm.Euclidean(2)


@dm.model
class Particle:
    """A mass in a vertical plane under gravity."""
    m: float = 1.0
    g: float = 9.81

    def __call__(self, q, v):
        return 0.5 * self.m * jnp.dot(v, v) - self.m * self.g * q[1]


@dm.model
class OnCircle:
    """phi(q) = |q| - length: a rod from the origin."""
    length: float = 1.0
    dim: int = dm.static(1)

    def __call__(self, q):
        return jnp.array([jnp.linalg.norm(q) - self.length])


rod = OnCircle()
assert isinstance(rod, dm.Constraint)
Ld = dm.GroupDiscretized(Particle(), dm.Exponential(R2))
run = jax.jit(lambda h, steps: dm.constrained_rollout(
    R2, Ld, rod, x0, v0, h, steps, iterations=6), static_argnums=1)

qs, ps, lams = run(0.01, 100000)
constraint = np.abs(np.linalg.norm(qs, axis=1) - 1.0)
print(f"constrained step, 100,000 steps: largest length error "
      f"{constraint.max():.1e} m")
assert constraint.max() < 1e-14

# %% [markdown]
# The impulse of the rod, divided by $h$, is its tension. At the lowest point
# the exact tension is $m g (3 - 2 \cos\theta_0)$. The first impulse covers
# half an interval, so the tension at the start is $2 \lambda_0 / h$.

# %%
exact = g * (3 - 2 * np.cos(1.0))
for h in (0.02, 0.01):
    _, _, lams_h = run(h, int(round(20.0 / h)))
    tension = float(-lams_h.min()) / h
    print(f"h = {h}: largest tension {tension:.3f} N, exact {exact:.3f} N")
    assert np.isclose(tension, exact, atol=0.003)
    release = float(-2.0 * lams_h[0, 0]) / h
    print(f"h = {h}: tension at release {release:.3f} N, exact "
          f"{g * np.cos(1.0):.3f} N")
    assert np.isclose(release, g * np.cos(1.0), atol=0.01)
assert np.isclose(exact, 18.83, atol=5e-3)

# %% [markdown]
# ## 3. Redundant constraints (Section 4)
#
# A door of 20 kg hangs on two ball joints. The joints give six equations,
# but the door keeps one degree of freedom, so the Jacobian has rank 5. A
# compliance of the joints makes the forces unique.

# %%
door = dm.Bodies(jnp.array([20.0]),
                 20.0 * jnp.diag(jnp.array([2.0 ** 2 + 0.04 ** 2,
                                            0.8 ** 2 + 2.0 ** 2,
                                            0.8 ** 2 + 0.04 ** 2]))[None] / 12)
top, bottom = jnp.array([-0.4, 0.0, 0.8]), jnp.array([-0.4, 0.0, -0.8])
frame = jnp.array([0.4, 0.0, 0.0])
hinges = dm.Joints(
    (dm.BallJoint(top + frame, top), dm.BallJoint(bottom + frame, bottom)),
    ((dm.WORLD, 0), (dm.WORLD, 0)))
closed = (jnp.eye(3)[None], jnp.array([[0.4, 0.0, 0.0]]))
assert float(jnp.abs(hinges(closed)).max()) == 0.0

J = dm.constraint_jacobian(door.group, hinges, closed)
M = jax.hessian(door, argnums=1)(closed, jnp.zeros(6))
W = J @ jnp.linalg.solve(M, J.T)
values = np.linalg.eigvalsh(np.array(W))
print("eigenvalues of W for the door:", np.round(values, 6))
assert np.linalg.matrix_rank(np.array(J)) == 5
assert abs(values[0]) < 1e-15 and values[1] > 0.01

h, stiffness = 0.01, 1e8
_, _, lams_door = jax.jit(lambda: dm.constrained_rollout(
    door.group, dm.GroupDiscretized(door, dm.Exponential(door.group)),
    hinges, closed, jnp.zeros(6), h, 100,
    compliance=1.0 / (h * stiffness)))()
forces = np.array(lams_door[-1]).reshape(2, 3) / h
print("forces on the door at the upper and the lower joint (N):")
print(np.round(forces, 2))
assert np.allclose(forces, [[-49.05, 0.0, 98.1], [49.05, 0.0, 98.1]],
                   atol=0.01)

# %% [markdown]
# ## 4. Energy and order (Section 5)
#
# The momentum is projected so that the velocity is tangent to the circle
# before the energy is evaluated.

# %%
def energies(h, steps):
    qs, ps, _ = run(h, steps)
    ps = jax.vmap(lambda q, p: dm.project_momentum(
        R2, Particle(), rod, q, p))(qs, ps)
    return np.array(0.5 * jnp.sum(ps ** 2, axis=1) + g * qs[:, 1])


for h in (0.02, 0.01):
    E = energies(h, 100000)
    first, second = np.abs(E[:50000] - E[0]).max(), np.abs(E - E[0]).max()
    print(f"h = {h}: energy error {first:.2e} J in the first half, "
          f"{second:.2e} J overall")
    assert np.isclose(first, second, rtol=1e-3)
    assert np.isclose(second, {0.02: 5.44e-3, 0.01: 1.36e-3}[h], rtol=5e-3)

reference = run(1.0 / 25600, 25600)[0][-1]
errors = [float(jnp.linalg.norm(run(1.0 / n, n)[0][-1] - reference))
          for n in (100, 200, 400)]
print("position errors at t = 1 s:", " ".join(f"{e:.2e}" for e in errors),
      f"  order {np.log2(errors[1] / errors[2]):.3f}")
assert np.isclose(np.log2(errors[1] / errors[2]), 2.0, atol=0.02)

# %% [markdown]
# A simulation that carries on with the projected momentum visits the same
# points. Its impulses no longer measure the load, and a joint with compliance
# yields to about half of its load.

# %%
def follow(projected, compliance=0.0, h=0.01, steps=2000):
    """Positions and impulses, with or without a projection in every step."""
    def advance(state, _):
        q, p, lam = dm.constrained_step(R2, Ld, rod, *state, h,
                                        compliance=compliance, iterations=8)
        if projected:
            p = dm.project_momentum(R2, Particle(), rod, q, p)
        return (q, p), (q, lam)
    xs, lams = jax.jit(lambda: jax.lax.scan(
        advance, (x0, v0), None, length=steps)[1])()
    return np.array(xs), np.array(lams)


(plain, load), (again, rest) = follow(False), follow(True)
print(f"with a projection in every step: positions differ by "
      f"{np.abs(plain - again).max():.0e} m, largest tension "
      f"{-rest.min() / 0.01:.2f} N instead of {-load.min() / 0.01:.2f} N")
assert np.abs(plain - again).max() < 1e-10
assert np.isclose(-rest.min() / 0.01, 9.41, atol=0.01)

soft = 1.0 / (0.01 * 1e4)                          # a rod of 10^4 N/m
stretch = [1e3 * np.abs(np.linalg.norm(follow(projected, soft)[0], axis=1)
                        - 1.0).max() for projected in (False, True)]
print(f"largest stretch of a rod of 1e4 N/m: {stretch[0]:.2f} mm, with a "
      f"projection in every step {stretch[1]:.2f} mm")
assert np.isclose(stretch[1] / stretch[0], 0.5, atol=0.02)

# %% [markdown]
# ## 5. Internal impulses keep the total momentum (Section 5)
#
# Two masses of 1 kg and 3 kg, joined by a rod of 1 m, fly without gravity.

# %%
R6 = dm.Euclidean(6)
masses = jnp.array([1.0, 3.0])


@dm.model
class TwoParticles:
    def __call__(self, q, v):
        return 0.5 * jnp.sum(masses[:, None] * v.reshape(2, 3) ** 2)


@dm.model
class Between:
    dim: int = dm.static(1)

    def __call__(self, q):
        return jnp.array([jnp.linalg.norm(q[3:] - q[:3]) - 1.0])


q0 = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
p0 = jnp.array([0.2, 2.0, 0.5, 0.6, -1.0, 0.3])
p0 = dm.project_momentum(R6, TwoParticles(), Between(), q0, p0)
qs, ps, lams = jax.jit(lambda: dm.constrained_rollout(
    R6, dm.GroupDiscretized(TwoParticles(), dm.Exponential(R6)), Between(),
    q0, p0, 0.01, 1000, iterations=6))()
ps, xs = np.array(ps).reshape(-1, 2, 3), np.array(qs).reshape(-1, 2, 3)
linear = ps.sum(axis=1)
angular = np.cross(xs, ps).sum(axis=1)
print(f"rod force {float(-lams[5, 0]) / 0.01:.2f} N")
print(f"total linear momentum changes by {np.abs(linear - linear[0]).max():.1e}")
print(f"total angular momentum changes by "
      f"{np.abs(angular - angular[0]).max():.1e}")
assert np.isclose(float(-lams[5, 0]) / 0.01, 4.2, atol=0.01)
assert np.abs(linear - linear[0]).max() < 1e-11
assert np.abs(angular - angular[0]).max() < 1e-11

# %%
figure = go.Figure()
time = 0.01 * np.arange(1, len(length) + 1)
figure.add_scatter(x=time, y=length, name="constraint on the acceleration")
figure.add_scatter(x=time, y=np.linalg.norm(run(0.01, 2000)[0], axis=1)[1:],
                   name="constraint on the configuration")
figure.update_layout(xaxis_title="time (s)", yaxis_title="rod length (m)",
                     title="Length of the rod of a simulated pendulum")
figure.show()
np.savez("tools/src/fig_chapter13.npz", drift=drift, length=length)
