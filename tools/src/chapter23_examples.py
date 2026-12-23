# %% [markdown]
# # Chapter 23 examples: a falling block, a rocking block and a two-finger grasp
#
# This notebook runs the contact code of Chapter 22 on the four experiments of
# [Chapter 23](https://thduynguyen.github.io/discrete-mechanics-book/chapter23)
# and compares each with an exact solution or an energy balance. It takes about
# two minutes. The batches of falling blocks are distributed over
# eight CPU devices, which have to be requested before JAX starts.

# %%
import os

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

g, mu, h = 9.81, 0.5, 0.01
exact, convex = dm.RigidContact(), dm.RigidContact(beta=0.0)
x_axis, y_axis = jnp.eye(3)[0], jnp.eye(3)[1]

# %% [markdown]
# ## 1. A block on a floor (Section 1)

# %%
class Block:
    """A box of mass m on a floor, with its group and discrete Lagrangian."""

    def __init__(self, m, sides):
        self.m, self.sides = m, jnp.array(sides)
        self.body = dm.Bodies(jnp.array([m]),
                              dm.box_inertia(m, self.sides)[None], g)
        self.inertia, self.group = self.body.inertia[0], self.body.group
        self.Ld = dm.GroupDiscretized(self.body, dm.Exponential(self.group))
        self.floor = dm.BoxOnFloor(self.sides / 2, mu)

    def momentum(self, omega, velocity):
        return jnp.concatenate([self.inertia @ jnp.array(omega),
                                self.m * jnp.array(velocity)])

    def energy(self, qs, ps):
        """Kinetic and potential energy at every node."""
        spin = jnp.linalg.solve(self.inertia, ps[:, :3].T).T
        return (0.5 * jnp.sum(ps[:, :3] * spin, axis=1)
                + 0.5 * jnp.sum(ps[:, 3:] ** 2, axis=1) / self.m
                + self.m * g * qs[1][:, 0, 2])


def roll(block, q0, p0, h, T, law=exact, solver=dm.interior_point):
    """A trajectory of the block. The error of the solver must be small."""
    steps = int(round(T / h))
    qs, ps, lams, errors = jax.jit(lambda: dm.contact_rollout(
        block.group, block.Ld, block.floor, law, solver, q0, p0, h, steps))()
    assert errors.max() < 1e-7
    return qs, ps, lams


# %% [markdown]
# ## 2. A block that falls and comes to rest (Section 2)

# %%
brick = Block(1.0, [0.2, 0.2, 0.1])
turned = dm.SO3().exp(jnp.array([0.3, 0.5, 0.2]))
q0 = turned[None], jnp.array([[0.0, 0.0, 0.6]])
p0 = brick.momentum([1.0, 2.0, 0.5], [0.5, 0.2, 0.0])
falls = {}
for step in (0.01, 0.005):
    qs, ps, lams = roll(brick, q0, p0, step, 1.5, exact)
    t = step * np.arange(len(ps))
    E = np.array(brick.energy(qs, ps))
    gaps = jax.vmap(lambda R, x: brick.floor((R, x)).gap.min())(*qs)
    hits = np.array(lams[:, :, 0].sum(1)) > 1e-9
    speed = np.linalg.norm(np.diff(np.array(qs[1][:, 0]), axis=0), axis=1)
    rest = t[np.nonzero(speed / step > 1e-3)[0].max() + 1]
    falls[step] = dict(t=t, E=E, R=np.array(qs[0][:, 0]),
                       x=np.array(qs[1][:, 0]))
    print(f"h = {1e3 * step:.0f} ms: first contact {t[np.argmax(hits)]:.2f} s,"
          f" rest after {rest:.2f} s, final height "
          f"{float(qs[1][-1, 0, 2]):.4f} m, deepest gap "
          f"{1e3 * float(gaps.min()):.0e} mm, energy {E[0]:.2f} -> {E[-1]:.2f}"
          f" J, largest gain in one step {np.diff(E).max():.1e} J")
    assert gaps.min() > -1e-12 and np.diff(E).max() < 1.3e-4
    assert abs(t[np.argmax(hits)] - 0.30) < 1e-9
    assert np.abs(E[t <= 0.3] - E[0]).max() < 1e-9 and rest < 1.2
assert np.isclose(E[0], 6.04, atol=5e-3)
# On an edge, the block needs this energy to pass over to the other side.
upright = brick.m * g * np.hypot(0.1, 0.05)
halfway = [np.interp(0.6, f["t"], f["E"]) for f in falls.values()]
print(f"energy to pass over an edge {upright:.3f} J; energy after 0.6 s "
      f"{halfway[0]:.3f} J (10 ms) and {halfway[1]:.3f} J (5 ms)")
assert np.allclose([upright, *halfway], [1.097, 1.089, 1.105], atol=6e-4)
assert abs(falls[0.01]["x"][-1, 2] - 0.10) < 1e-6      # on a narrow side
assert abs(falls[0.005]["x"][-1, 2] - 0.05) < 1e-6     # on a square face

# %% [markdown]
# ## 3. A block that slides to rest (Section 3)

# %%
flat = jnp.eye(3)[None], jnp.array([[0.0, 0.0, 0.05]])
stop = 1.0 / (2 * mu * g)
slides = {}
for spin in (0.0, 5.0, 10.0, 20.0):
    qs, ps, lams = roll(brick, flat, brick.momentum([0, 0, spin], [1, 0, 0]),
                        h, 0.6)
    v = np.linalg.norm(np.diff(np.array(qs[1][:, 0]), axis=0), axis=1) / h
    w = np.array(jax.vmap(lambda A, B: dm.SO3().log(A.T @ B)[2])(
        qs[0][:-1, 0], qs[0][1:, 0])) / h
    ends = [h * (np.nonzero(np.abs(s) > 1e-6)[0].max() + 1) if
            np.abs(s).max() > 1e-6 else 0.0 for s in (v, w)]
    slides[spin] = float(jnp.linalg.norm(qs[1][-1, 0, :2])), ends
    print(f"spin {spin:4.0f} rad/s: slides {slides[spin][0]:.4f} m, sliding "
          f"stops at {ends[0]:.2f} s, spinning at {ends[1]:.2f} s")
print(f"exact distance without spin: {stop:.4f} m")
assert abs(slides[0.0][0] - stop) < 4e-5
assert np.allclose([slides[s][0] for s in (5.0, 10.0, 20.0)],
                   [0.111, 0.138, 0.210], atol=5e-4)
assert all(abs(slides[s][1][0] - slides[s][1][1]) < 1e-9
           for s in (5.0, 10.0, 20.0))
assert np.isclose(slides[20.0][1][0], 0.33, atol=1e-9)

# %% [markdown]
# ## 4. A block that rocks (Section 4)
#
# Between two impacts, the block turns about one edge like an inverted
# pendulum. At an impact, the edge changes, and the angular momentum about the
# new edge is conserved, which reduces the angular velocity by the factor r.

# %%
tower = Block(1.0, [0.1, 0.1, 0.3])
half_width, half_height, tilt = 0.05, 0.15, 0.2
radius = np.hypot(half_width, half_height)
alpha = np.arctan2(half_width, half_height)
rate = np.sqrt(3 * g / (4 * radius))
ratio = 1 - 1.5 * np.sin(alpha) ** 2
print(f"alpha = {alpha:.3f} rad, p = {rate:.2f} 1/s, r = {ratio:.3f}")
assert np.isclose(ratio, 0.85) and np.isclose(alpha, 0.322, atol=5e-4)
assert np.isclose(rate, 6.82, atol=5e-3)


def fall_time(start, dt=2e-5):
    """Time and speed with which a tilt decays to zero (Runge-Kutta)."""
    f = lambda y: np.array([y[1], -rate ** 2 * np.sin(alpha - y[0])])
    y, t = np.array([start, 0.0]), 0.0
    while True:
        a = f(y)
        b = f(y + dt / 2 * a)
        c = f(y + dt / 2 * b)
        d = f(y + dt * c)
        new = y + dt / 6 * (a + 2 * b + 2 * c + d)
        if new[0] <= 0:
            s = y[0] / (y[0] - new[0])
            return t + s * dt, abs(y[1] + s * (new[1] - y[1]))
        y, t = new, t + dt


def highest(speed):
    """The tilt that a block reaches when it leaves zero with this speed."""
    return alpha - np.arccos(np.cos(alpha) + speed ** 2 / (2 * rate ** 2))


quarter, speed = fall_time(tilt)
linear = np.arccosh(1 / (1 - tilt / alpha)) / rate
impacts, tilts = [quarter], [tilt]
for _ in range(5):
    speed = ratio * speed
    tilts.append(highest(speed))
    impacts.append(impacts[-1] + 2 * fall_time(tilts[-1])[0])
print("exact impacts (s):", np.round(impacts, 3), " tilts (rad):",
      np.round(tilts, 3), f" linearized quarter period {linear:.4f} s")
assert np.allclose(impacts[:3], [0.239, 0.553, 0.791], atol=6e-4)
assert np.allclose(tilts[:3], [0.200, 0.123, 0.083], atol=6e-4)
assert np.isclose(linear, 0.2385, atol=5e-5)


def lean(angle):
    """The block leans over its edge at x = half_width by this angle."""
    R = dm.SO3().exp(angle * y_axis)
    edge = jnp.array([half_width, 0.0, -half_height])
    return R[None], (jnp.array([half_width, 0.0, 0.0]) - R @ edge)[None]


rocking = {}
for step in (0.01, 0.005, 0.0025, 0.00125):
    qs, ps, lams = roll(tower, lean(tilt), jnp.zeros(6), step, 1.5)
    angle = np.array(jnp.arcsin(qs[0][:, 0, 0, 2]))
    t = step * np.arange(len(angle))
    cross = [t[i] + step * angle[i] / (angle[i] - angle[i + 1])
             for i in range(len(angle) - 1) if angle[i] * angle[i + 1] < 0]
    peak = np.abs(angle[(t > cross[0]) & (t < cross[1])]).max()
    rocking[step] = dict(t=t, angle=angle, first=cross[0], second=cross[1],
                         peak=peak)
    print(f"h = {1e3 * step:5.2f} ms: impacts at {cross[0]:.3f} and "
          f"{cross[1]:.3f} s, tilt between them {peak:.3f} rad")
assert np.allclose([r["first"] for r in rocking.values()], impacts[0],
                   atol=1.1e-3)
assert np.allclose([r["second"] for r in rocking.values()],
                   [0.477, 0.500, 0.529, 0.545], atol=6e-4)
assert np.allclose([r["peak"] for r in rocking.values()],
                   [0.081, 0.095, 0.111, 0.119], atol=6e-4)


def speed_for(highest_tilt):
    """The angular velocity at zero tilt that leads to this tilt."""
    return rate * np.sqrt(2 * (np.cos(alpha - highest_tilt) - np.cos(alpha)))


after = speed_for(rocking[0.01]["peak"]), speed_for(tilts[1])
print(f"angular velocity after the first impact: {after[0]:.2f} rad/s with "
      f"h = 10 ms, exact {after[1]:.2f} rad/s")
assert np.allclose(after, [1.45, 1.72], atol=6e-3)

# %% [markdown]
# The error depends on where the impact falls within a step. Its mean over many
# initial tilts is proportional to the step.

# %%
several = np.linspace(0.19, 0.21, 21)
wanted = np.array([highest(ratio * speed_for(s)) for s in several])
means = []
for step in (0.01, 0.005, 0.0025):
    def one(angle):
        qs, _, _, errors = dm.contact_rollout(
            tower.group, tower.Ld, tower.floor, exact, dm.interior_point,
            lean(angle), jnp.zeros(6), step, int(round(0.5 / step)))
        return jnp.min(jnp.arcsin(qs[0][:, 0, 0, 2])), errors.max()

    lowest, errors = jax.jit(jax.vmap(one))(jnp.array(several))
    assert errors.max() < 1e-7
    means.append(float(np.mean(wanted + np.array(lowest))))
print("mean error of the tilt after the first impact (rad):",
      np.round(means, 4))
assert np.allclose(means, [0.038, 0.021, 0.011], atol=8e-4)

# %% [markdown]
# ## 5. A cube between two fingers (Section 5)
#
# Each finger is a ball on a slider. A force N pushes it toward the cube.

# %%
m, side, ball = 0.2, 0.06, 0.01
reach = side / 2 + ball


@dm.model
class Squeeze:
    """The force u on every finger, toward the cube."""
    signs: jnp.ndarray

    def __call__(self, q, v, u):
        rows = 6 * jnp.arange(1, self.signs.shape[0] + 1) + 3
        return jnp.zeros(v.shape[0]).at[rows].set(self.signs * u)


class Grasp:
    """A cube held by balls at the given centres."""

    def __init__(self, centers, g=g):
        self.centers, count = jnp.array(centers), len(centers)
        self.bodies = dm.Bodies(
            jnp.array([m] + [0.05] * count),
            jnp.stack([dm.box_inertia(m, side * jnp.ones(3))]
                      + [0.4 * 0.05 * ball ** 2 * jnp.eye(3)] * count), g)
        self.group = self.bodies.group
        psi = dm.Exponential(self.group)
        self.Ld = dm.GroupDiscretized(self.bodies, psi)
        self.rails = dm.Joints(
            tuple(dm.Slider(c, jnp.zeros(3), x_axis) for c in self.centers),
            tuple((dm.WORLD, i + 1) for i in range(count)))
        self.pads = dm.SpheresOnBox(side / 2 * jnp.ones(3), ball, mu, 0,
                                    tuple(range(1, count + 1)))
        self.push = dm.EndpointForce(
            Squeeze(-jnp.sign(self.centers[:, 0])), psi)

    def hold(self, N, h, T, law=exact, solver=dm.interior_point, depth=0.0,
             angle=0.0, tolerance=1e-7, spin=0.0):
        """The centre of the cube starts `depth` below the fingers and is
        turned by `angle` about the line through them. The cube turns about
        this line with the angular velocity `spin`."""
        R = dm.SO3().exp(angle * x_axis)
        I = self.bodies.inertia[0]
        velocity = jnp.cross(spin * x_axis, R @ jnp.array([0, 0, -depth]))
        p0 = jnp.zeros(self.group.dim).at[:6].set(
            jnp.concatenate([I @ (spin * x_axis), m * velocity]))
        q0 = (jnp.concatenate([R[None], jnp.stack(
                  [jnp.eye(3)] * len(self.centers))]),
              jnp.concatenate([(R @ jnp.array([0, 0, -depth]))[None],
                               self.centers]))
        steps = int(round(T / h))
        qs, ps, lams, errors = jax.jit(lambda: dm.contact_rollout(
            self.group, self.Ld, self.pads, law, solver, q0,
            p0, h, steps, self.rails, self.push,
            jnp.full(steps, N)))()
        assert errors.max() < tolerance
        self.error = float(errors.max())
        self.kinetic = np.array(
            0.5 * jnp.sum(ps[:, :3] ** 2, axis=1) / I[0, 0]
            + 0.5 * jnp.sum(ps[:, 3:6] ** 2, axis=1) / m)
        turn = np.unwrap(np.array(
            jnp.arctan2(qs[0][:, 0, 2, 1], qs[0][:, 0, 1, 1])))
        return np.array(qs[1][:, 0]), turn, np.array(lams) / h


two = Grasp([[-reach, 0, 0], [reach, 0, 0]])
least = m * g / (2 * mu)
print(f"weight {m * g:.3f} N, smallest force that holds the cube "
      f"{least:.3f} N")
assert np.isclose(least, 1.962)
for N in (1.90, 1.95, 1.97, 3.00):
    x, _, forces = two.hold(N, h, 0.4)
    slip = max(0.0, 0.5 * (g - 2 * mu * N / m) * 0.4 ** 2)
    print(f"N = {N:.2f} N: falls {-1e3 * x[-1, 2]:8.4f} mm in 0.4 s, "
          f"exact {1e3 * slip:7.4f} mm")
    assert abs(-x[-1, 2] - slip) < 1e-9
assert np.allclose(forces[-1, :, 0], 3.0)
assert np.allclose(np.linalg.norm(forces[-1, :, 1:], axis=1), m * g / 2)

# %% [markdown]
# The cube is held for 10 s with N = 3 N under every contact model.

# %%
load = m * g / 2
creep = {}
models = {
    "exact": (exact, dm.interior_point),
    "convex": (convex, dm.interior_point),
    "damper 1e4": (dm.CompliantContact(), dm.newton),
    "damper 1e6": (dm.CompliantContact(dt=1e6), dm.newton),
    "barrier 1e-6": (exact, partial(dm.interior_point, barrier=1e-6)),
}
for name, (law, solver) in models.items():
    for step in (0.01, 0.005):
        x, _, _ = two.hold(3.0, step, 10.0, law, solver, tolerance=1e-3)
        creep[name, step] = -1e3 * x[-1, 2]
        assert two.error < (1e-3 if "barrier" in name else 1e-11)
        print(f"{name:12s} h = {1e3 * step:2.0f} ms: sinks "
              f"{creep[name, step]:.2e} mm in 10 s")
for step in (0.01, 0.005):
    assert abs(creep["exact", step]) < 1e-9
    assert abs(creep["convex", step]) < 1e-9
    assert np.isclose(creep["damper 1e4", step], 1e4 * load / 1e4, rtol=2e-3)
    assert np.isclose(creep["damper 1e6", step], 1e4 * load / 1e6, rtol=2e-3)
    barrier = 1e4 * (1e-6 / step) * load / ((mu * 3.0) ** 2 - load ** 2)
    assert np.isclose(creep["barrier 1e-6", step], barrier, rtol=5e-3)
assert np.allclose([creep["damper 1e4", h], creep["damper 1e6", h],
                    creep["barrier 1e-6", h], creep["barrier 1e-6", 0.005]],
                   [0.98, 0.0098, 0.76, 1.52], rtol=1e-2)

# %% [markdown]
# ## 6. Limits of the method (Section 6)
#
# A cube that hangs 2 cm below the fingers swings like a pendulum. The contact
# law constrains the velocity of the contact points, so the distance from the
# fingers to the centre grows by the factor exp(h/2 * integral of omega^2).

# %%
hang = 0.02
natural = np.sqrt(g * hang / (side ** 2 / 6 + hang ** 2))
drift = {}
for angle in (0.3, 1.0):
    for step in (0.01, 0.005, 0.0025):
        x, turn, _ = two.hold(6.0, step, 2.0, depth=hang, angle=angle)
        apart = 1e3 * np.linalg.norm(x[:, 1:], axis=1)
        omega = np.diff(turn) / step
        predicted = 1e3 * hang * np.exp(
            0.5 * step ** 2 * np.concatenate([[0], np.cumsum(omega ** 2)]))
        drift[angle, step] = apart, predicted
        middle = int(round(1.0 / step))
        print(f"start {angle} rad, h = {1e3 * step:4.1f} ms: distance "
              f"{apart[middle]:.2f} mm after 1 s (predicted "
              f"{predicted[middle]:.2f}), {apart[-1]:.2f} mm after 2 s")
        assert abs(apart[middle] - predicted[middle]) < 0.06
assert np.isclose(natural, 14.0, atol=0.05)
assert np.allclose([drift[0.3, s][0][-1] for s in (0.01, 0.005, 0.0025)],
                   [21.75, 20.88, 20.44], atol=6e-3)
assert np.allclose([drift[1.0, s][0][int(round(1 / s))]
                    for s in (0.01, 0.005, 0.0025)],
                   [27.98, 24.12, 22.08], atol=6e-3)
assert drift[1.0, 0.01][0][-1] > 100.0          # the cube has left the grasp
assert drift[1.0, 0.005][0][-1] < 30.0
late = 0.01 * np.argmax(drift[1.0, 0.01][0] > 1e3 * side / 2)
print(f"with h = 10 ms, the fingers reach the edge of the cube after "
      f"{late:.2f} s")
assert np.isclose(late, 1.26, atol=0.015)

# %% [markdown]
# The slip also removes energy. Without gravity, a cube that turns about the
# line through the fingers should keep its kinetic energy.

# %%
weightless = Grasp([[-reach, 0, 0], [reach, 0, 0]], g=0.0)
kept = []
for step in (0.01, 0.005, 0.0025):
    weightless.hold(6.0, step, 0.5, depth=hang, spin=6.0)
    kept.append(weightless.kinetic[-1] / weightless.kinetic[1])
print("share of the kinetic energy after 0.5 s for h = 10, 5, 2.5 ms:",
      np.round(kept, 4))
assert np.allclose(kept, [0.933, 0.965, 0.982], atol=6e-4)

# %% [markdown]
# The slip disappears if the code remembers the point of the cube that each
# finger touched first. The displacement from this point enters the offset b.

# %%
from dataclasses import replace


def swing_with_memory(grasp, N, step, T, angle):
    R = dm.SO3().exp(angle * x_axis)
    start = (jnp.concatenate([R[None], jnp.stack([jnp.eye(3)] * 2)]),
             jnp.concatenate([(R @ jnp.array([0, 0, -hang]))[None],
                              grasp.centers]))

    def touched(q):
        """The points that the balls touch, in the frame of the cube."""
        return jnp.clip((q[1][1:] - q[1][0]) @ q[0][0], -side / 2, side / 2)

    first = touched(start)

    def advance(state, _):
        q, p = state
        problem = dm.contact_problem(grasp.group, grasp.Ld, grasp.rails,
                                     grasp.pads, exact, q, p, step,
                                     grasp.push, N, 6)
        now, R = q[1][0] + touched(q) @ q[0][0].T, q[0][0]
        moved = now - (q[1][0] + first @ R.T)
        normals = (q[1][1:] - now) / ball
        slip = jax.vmap(lambda n, d: dm.contact_frame(n) @ d)(normals, moved)
        problem = replace(problem, b=problem.b
                          + slip.at[:, 0].set(0.0) / step)
        lam = dm.interior_point(problem)
        q, p, _ = dm.constrained_step(
            grasp.group, grasp.Ld, grasp.rails, q,
            p + problem.rows.T @ lam.reshape(-1), step, grasp.push, N,
            iterations=6)
        return (q, p), (q[1][0, 1:], problem.error(lam))

    _, (centre, errors) = jax.jit(lambda: jax.lax.scan(
        advance, (start, jnp.zeros(grasp.group.dim)), None,
        length=int(round(T / step))))()
    assert errors.max() < 1e-7
    return 1e3 * np.linalg.norm(np.array(centre), axis=1)


apart = swing_with_memory(two, 6.0, h, 2.0, 1.0)
print(f"with memory and h = 10 ms: distance between {apart.min():.2f} and "
      f"{apart.max():.2f} mm during 2 s")
assert np.abs(apart - 20.0).max() < 0.2

# %% [markdown]
# Two point contacts give no torque about the line through them. Held 2 cm
# below its centre, the cube turns over. Four fingers hold it.

# %%
x, turn, _ = two.hold(6.0, h, 0.5, depth=-hang, angle=0.01)
print(f"tilt 0.01 rad grows to {turn[20]:.3f} rad after 0.2 s (exact "
      f"{0.01 * np.cosh(natural * 0.2):.3f}) and {turn[40]:.1f} rad after "
      f"0.4 s")
assert np.isclose(turn[20], 0.082, atol=1e-3) and turn[40] > 1.2
assert np.isclose(0.01 * np.cosh(natural * 0.2), 0.082, atol=1e-3)
four = Grasp([[s * reach, y, 0] for s in (-1, 1) for y in (-0.015, 0.015)])
loads = []
for solver in (dm.interior_point, partial(dm.admm, iterations=1000)):
    x, turn, forces = four.hold(3.0, h, 2.0, solver=solver, depth=-hang)
    loads.append(forces[-1])
    print(f"four fingers: turn {np.abs(turn).max():.0e} rad, sinks "
          f"{1e3 * (hang - x[-1, 2]):.0e} mm; tangential forces (N)\n",
          np.round(forces[-1, :, 1:], 2))
    assert np.abs(turn).max() < 1e-9 and abs(hang - x[-1, 2]) < 1e-9
print("largest difference of a force between the two solvers: "
      f"{np.abs(loads[0] - loads[1]).max():.2f} N")
assert np.allclose(np.sort(np.abs(loads[0][:, 2])), [0.45, 0.45, 1.43, 1.43],
                   atol=0.01)
assert np.allclose(np.abs(loads[0][:, 1]), 0.46, atol=0.01)
assert np.allclose(np.abs(loads[1][:, 1:]), [0.0, m * g / 4], atol=1e-3)

# %% [markdown]
# The outcome of one fall depends on details far below the accuracy of any
# measurement. The distribution of many falls does not.

# %%
count = 480
rng = np.random.default_rng(0)
quats = rng.normal(size=(count, 4))
quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
shares = jax.sharding.NamedSharding(
    jax.sharding.Mesh(np.array(jax.devices()), ("falls",)),
    jax.sharding.PartitionSpec("falls"))
starts = jax.device_put((quats, 3.0 * rng.normal(size=(count, 3))), shares)


def attitude(quat):
    w, v = quat[0], quat[1:]
    return (w ** 2 - v @ v) * jnp.eye(3) + 2 * jnp.outer(v, v) \
        + 2 * w * dm.hat(v)


def outcome(law, solver, step, T, quat, spin):
    """The height of the centre at time T after a fall from 0.4 m."""
    def advance(state, _):
        q, p, _, error = dm.contact_step(brick.group, brick.Ld, brick.floor,
                                         law, solver, *state, step,
                                         iterations=6)
        return (q, p), error

    start = ((attitude(quat)[None], jnp.array([[0.0, 0.0, 0.4]])),
             jnp.concatenate([brick.inertia @ spin, jnp.zeros(3)]))
    (q, _), errors = jax.lax.scan(advance, start, None,
                                  length=int(round(T / step)))
    return q[1][0, 2], errors.max()


damped, springy = dm.CompliantContact(d=1e3), dm.CompliantContact()
square = {}
for name, law, solver, T, steps in (
        ("exact", exact, dm.admm, 1.5, (0.01, 0.005, 0.0025, 0.00125)),
        ("damped", damped, dm.newton, 1.5, (0.01, 0.0025)),
        ("default", springy, dm.newton, 2.0, (0.01, 0.005, 0.0025))):
    for step in steps:
        height, errors = jax.jit(jax.vmap(partial(
            outcome, law, solver, step, T)))(*starts)
        height, errors = np.array(height), np.array(errors)
        square[name, step] = np.abs(height - 0.05) < 2e-3
        print(f"{name:8s} h = {1e3 * step:5.2f} ms: "
              f"{100 * square[name, step].mean():.1f}% of the falls end on a "
              f"square face; residual above 1e-6 m/s in "
              f"{100 * (errors > 1e-6).mean():.0f}% of the falls, at most "
              f"{errors.max():.0e}")
        assert (square[name, step] | (np.abs(height - 0.1) < 2e-3)).all()
        assert errors.max() < (2e-2 if name == "exact" else 1e-9)
changed = 100 * (square["exact", 0.01] != square["exact", 0.005]).mean()
print(f"halving the step from 10 ms changes {changed:.1f}% of the outcomes; "
      f"standard error of a fraction "
      f"{100 * np.sqrt(0.6 * 0.4 / count):.1f}%")
share = {key: 100 * f.mean() for key, f in square.items()}
assert np.allclose([share["exact", s] for s in (0.01, 0.005, 0.0025, 0.00125)],
                   [57.7, 59.6, 61.3, 61.0], atol=1.0)
assert np.allclose([share["damped", s] for s in (0.01, 0.0025)], 55.1,
                   atol=1.0)
assert np.allclose([share["default", s] for s in (0.01, 0.005, 0.0025)],
                   [56.7, 58.3, 63.7], atol=1.0)
assert 1.0 < changed < 5.0

# %% [markdown]
# The spring of a compliant contact bounces when the step resolves it. A block
# lands flat with 1 m/s:

# %%
flat_drop = brick.momentum([0, 0, 0], [0, 0, -1.0])
rebounds = {}
for name, law in (("default", springy), ("damped", damped)):
    for step in (0.01, 0.005, 0.0025, 0.00125, 0.0001):
        _, ps, _ = roll(brick, flat, flat_drop, step, 0.06, law, dm.newton)
        rebounds[name, step] = max(0.0, float(ps[:, 5].max()))
    print(f"{name:8s} rebound speed (m/s) for h = 10, 5, 2.5, 1.25, 0.1 ms:",
          [round(v, 2) for (n, _), v in rebounds.items() if n == name])
assert np.allclose([rebounds["default", s] for s in
                    (0.01, 0.005, 0.0025, 0.00125, 0.0001)],
                   [0.0, 0.03, 0.08, 0.17, 0.40], atol=6e-3)
assert max(v for (n, _), v in rebounds.items() if n == "damped") < 0.02

# %% [markdown]
# The data of the figures.

# %%
import pathlib

if pathlib.Path("tools/src").is_dir():
    np.savez("tools/src/fig_chapter23.npz",
             fall_t=falls[0.005]["t"], fall_E=falls[0.005]["E"],
             fall_R=falls[0.005]["R"], fall_x=falls[0.005]["x"],
             other_t=falls[0.01]["t"], other_E=falls[0.01]["E"],
             other_R=falls[0.01]["R"], other_x=falls[0.01]["x"],
             impacts=impacts, tilts=tilts, alpha=alpha, rate=rate,
             ratio=ratio,
             **{f"rock{i}": np.stack([r["t"], r["angle"]])
                for i, r in enumerate(rocking.values())},
             **{f"drift{i}": np.stack(drift[1.0, s]) for i, s in
                enumerate((0.01, 0.005, 0.0025))})
