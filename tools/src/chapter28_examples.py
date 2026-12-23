# %% [markdown]
# # Chapter 28 examples: variations of time
#
# This notebook tests the impact nodes of
# [Chapter 28](https://thduynguyen.github.io/discrete-mechanics-book/chapter28).
# A pendulum and a particle hit a wall elastically thousands of times, and the
# rocking block of Chapter 23 falls back to its impact times. The last section
# varies all node times.

# %%
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

import dmech as dm
from dmech.impact import only

g = 9.81

# %% [markdown]
# ## 1. Two laws for an elastic impact (Section 2)
#
# The Störmer-Verlet step moves a unit mass in a potential. A step that crosses
# the wall is divided at the wall. The two laws differ in the energy that they
# keep: the discrete energy of the two parts, or the energy at the node.


# %%
def divided_step(potential, normal, wall, law):
    """A step for a particle with an elastic wall normal . q >= wall."""
    force = jax.grad(potential)

    def flow(q, p, h):
        v = p - 0.5 * h * force(q)
        q = q + h * v
        return q, v - 0.5 * h * force(q), v

    def discrete_energy(v, q0, q1):
        return 0.5 * v @ v + 0.5 * (potential(q0) + potential(q1))

    def step(q, p, h):
        whole = flow(q, p, h)
        gap = normal @ q - wall
        crosses = normal @ whole[0] < wall
        speed, a = normal @ p, -0.5 * normal @ force(q)
        root = jnp.sqrt(jnp.maximum(speed ** 2 - 4 * a * gap, 0.0))
        part = jnp.where(crosses, 2 * gap / jnp.where(
            crosses, root - speed, 1.0), 0.5 * h)
        node, arriving, v = flow(q, p, part)
        change = -2 * normal @ arriving
        if law == "discrete energy":
            before = discrete_energy(v, q, node)

            def excess(change):
                q1, _, v = flow(node, arriving + change * normal, h - part)
                return discrete_energy(v, node, q1) - before

            for _ in range(8):
                change = change - excess(change) / jax.grad(excess)(change)
        after = flow(node, arriving + change * normal, h - part)
        pick = lambda x, y: jnp.where(crosses, x, y)
        return pick(after[0], whole[0]), pick(after[1], whole[1]), crosses

    return step


def energy_history(step, potential, lowest, q, p, h, seconds, blocks):
    """The largest energy error in each block of the run, and the impacts."""
    count = int(round(seconds / h)) // blocks
    energy = lambda q, p: 0.5 * p @ p + potential(q) - lowest
    first = energy(q, p)

    def advance(state, _):
        q, p, impacts, worst = state
        q, p, hit = step(q, p, h)
        error = energy(q, p) / first - 1.0
        return (q, p, impacts + hit, jnp.maximum(worst, jnp.abs(error))), None

    def block(state, _):
        state, _ = jax.lax.scan(advance, (*state, 0.0), None, length=count)
        return state[:3], (state[3], energy(*state[:2]) / first - 1.0)

    (_, _, impacts), (worst, last) = jax.lax.scan(
        block, (q, p, 0), None, length=blocks)
    return impacts, worst, last


swing = lambda q: -g * jnp.cos(q[0])
one = jnp.array([1.0])
worst = {}
for law in ("energy at the node", "discrete energy"):
    step = divided_step(swing, one, -0.3, law)
    for h in (0.02, 0.01):
        impacts, errors, _ = jax.jit(lambda: energy_history(
            step, swing, -g, jnp.array([1.5]), jnp.zeros(1), h, 20000.0,
            10))()
        worst[law, h] = np.array(errors)
        print(f"pendulum, {law:18s} h = {1e3 * h:.0f} ms: {impacts} impacts, "
              f"largest energy error {errors.max():.1e}, by tenths of the run "
              + " ".join(f"{e:.1e}" for e in errors))
        assert impacts > 15000
node, discrete = "energy at the node", "discrete energy"
assert np.isclose(worst[node, 0.02].max(), 8.3e-4, rtol=0.03)
assert np.isclose(worst[node, 0.01].max(), 2.1e-4, rtol=0.03)
assert np.isclose(worst[node, 0.02][0], worst[node, 0.02].max(), rtol=0.02)

# %% [markdown]
# With the discrete energy, the error behaves like a random walk and depends on
# the smallest details of a run. The root mean square over 32 starting angles
# is a reliable number. It doubles when the time grows by a factor of four.

# %%
starts = jnp.linspace(1.45, 1.55, 32)[:, None]
spread = {}
for law in (node, discrete):
    step = divided_step(swing, one, -0.3, law)
    for h in (0.02, 0.01):
        impacts, _, last = jax.jit(jax.vmap(lambda q: energy_history(
            step, swing, -g, q, jnp.zeros(1), h, 8000.0, 16)))(starts)
        r = np.sqrt(np.mean(np.array(last) ** 2, axis=0))
        spread[law, h] = r
        print(f"{law:18s} h = {1e3 * h:.0f} ms: root mean square of the energy "
              f"error after 500, 2,000 and 8,000 s: {r[0]:.1e}, {r[3]:.1e}, "
              f"{r[15]:.1e} ({int(np.mean(impacts))} impacts)")
growth = np.log(spread[discrete, 0.02][15] / spread[discrete, 0.02][0]
                ) / np.log(16)
print(f"growth with the power {growth:.2f} of the time")
assert 0.35 < growth < 0.65
assert spread[discrete, 0.02][15] > 50 * spread[node, 0.02][15]
assert 0.02 < spread[discrete, 0.02][15] < 0.05
assert 0.003 < spread[discrete, 0.01][15] < 0.008
assert np.isclose(spread[node, 0.02][15], 4.8e-4, rtol=0.03)
assert np.isclose(spread[node, 0.01][15], 1.2e-4, rtol=0.03)

# %% [markdown]
# A particle in a plane with a nonlinear potential and a slanted wall.

# %%
bowl = lambda q: (0.5 * q[0] ** 2 + q[1] ** 2 + 0.3 * q[0] * q[1] ** 2
                  + 0.25 * q[0] ** 4)
slanted = jnp.array([np.cos(0.3), np.sin(0.3)])
for law in (node, discrete):
    step = divided_step(bowl, slanted, -0.4, law)
    impacts, errors, _ = jax.jit(lambda: energy_history(
        step, bowl, 0.0, jnp.array([1.0, 0.3]), jnp.array([0.0, 0.5]), 0.05,
        20000.0, 10))()
    worst[law, "plane"] = float(errors.max())
    print(f"particle in a plane, {law:18s}: {impacts} impacts, largest energy "
          f"error {errors.max():.1e}")
assert worst[discrete, "plane"] > 10 * worst[node, "plane"]

# %% [markdown]
# ## 2. The same pendulum with the function `impact_step` (Section 4)


# %%
@dm.model
class Wall:
    """A pendulum may not swing beyond an angle."""
    angle: float

    def __call__(self, q):
        return dm.Contacts(gap=q - self.angle,
                           J=jnp.array([[[1.0], [0.0], [0.0]]]),
                           mu=jnp.zeros(1))


line = dm.Euclidean(1)
pendulum = dm.GroupDiscretized(dm.Pendulum(), dm.Exponential(line))
elastic = dm.BouncingContact(e=1.0, cone=dm.Frictionless())


def advance(state, _):
    q, p, closed = state
    q, p, closed, times = dm.impact_step(
        line, pendulum, Wall(-0.3), elastic, dm.gauss_seidel, q, p, closed,
        0.02)
    return (q, p, closed), (q, p, times)


q, p, times = jax.jit(lambda: jax.lax.scan(
    advance, (jnp.array([1.5]), jnp.zeros(1), jnp.array([False])), None,
    length=500)[1])()
step = divided_step(swing, one, -0.3, node)
same = jax.jit(lambda: jax.lax.scan(
    lambda s, _: (step(*s, 0.02)[:2],) * 2,
    (jnp.array([1.5]), jnp.zeros(1)), None, length=500)[1])()[0]
print(f"{int(np.isfinite(times).sum())} impacts in 10 s, the two "
      f"implementations differ by {float(jnp.abs(q - same).max()):.0e} rad")
assert np.isfinite(times).sum() == 8 and jnp.abs(q - same).max() < 1e-9

# %% [markdown]
# ## 3. The rocking block (Sections 3 and 5)
#
# The block of Chapter 23 leans by 0.2 rad and falls back. Its exact impact
# times follow from the pendulum equation about the edge and from the ratio of
# the angular velocities at an impact.

# %%
half = jnp.array([0.05, 0.05, 0.15])
block = dm.Bodies(jnp.array([1.0]), dm.box_inertia(1.0, 2 * half)[None], g)
group = block.group
motion = dm.GroupDiscretized(block, dm.Exponential(group))
floor = dm.BoxOnFloor(half, 0.5)
rigid = dm.RigidContact()
rate = np.sqrt(3 * g / (4 * np.hypot(0.05, 0.15)))
slender = np.arctan2(0.05, 0.15)
ratio = 1 - 1.5 * np.sin(slender) ** 2


def fall(tilt, dt=1e-5):
    """The time and the speed at which a block that starts at rest lands."""
    f = lambda y: np.array([y[1], -rate ** 2 * np.sin(slender - y[0])])
    y, t = np.array([tilt, 0.0]), 0.0
    while True:
        k1 = f(y)
        k2 = f(y + 0.5 * dt * k1)
        k3 = f(y + 0.5 * dt * k2)
        k4 = f(y + dt * k3)
        new = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if new[0] <= 0:
            s = y[0] / (y[0] - new[0])
            return t + s * dt, abs(y[1] + s * (new[1] - y[1]))
        y, t = new, t + dt


landing, speed = fall(0.2)
instants, tilts = [landing], []
for _ in range(4):
    speed *= ratio
    tilts.append(slender - np.arccos(np.cos(slender)
                                     + speed ** 2 / (2 * rate ** 2)))
    instants.append(instants[-1] + 2 * fall(tilts[-1])[0])
print("exact: impacts at", np.round(instants, 4), "s, highest tilts",
      np.round(tilts, 4), "rad")

R = dm.SO3().exp(jnp.array([0.0, 0.2, 0.0]))
edge = jnp.array([0.05, 0.0, -0.15])
lean = (R[None], (jnp.array([0.05, 0.0, 0.0]) - R @ edge)[None])
tilt_of = lambda q: jnp.arcsin(q[0][0, 0, 2])


def rock(h, seconds=1.2):
    def advance(state, _):
        q, p, closed, times = dm.impact_step(
            group, motion, floor, rigid, dm.interior_point, *state, h,
            iterations=6)
        return (q, p, closed), ((q, p, closed), tilt_of(q), times)

    closed = floor(lean).gap < 1e-9
    count = int(round(seconds / h))
    states, tilt, times = jax.jit(lambda: jax.lax.scan(
        advance, (lean, jnp.zeros(6), closed), None, length=count)[1])()
    times = np.array(times) + h * np.arange(count)[:, None]
    return states, np.array(tilt), np.sort(times[np.isfinite(times)])


found = {}
for h in (0.02, 0.01, 0.005):
    states, tilt, times = rock(h)
    t = h * np.arange(1, len(tilt) + 1)
    peaks = [np.abs(tilt[(t > a) & (t < b)]).max()
             for a, b in zip(times[:3], times[1:4])]
    found[h] = states, tilt, times, peaks
    print(f"h = {1e3 * h:.0f} ms: impacts at", np.round(times[:5], 4),
          "s, errors", np.round(1e3 * (times[:5] - instants[:len(times)][:5]),
                                2), "ms, tilts", np.round(peaks, 4))
errors = [found[h][2][1] - instants[1] for h in (0.02, 0.01, 0.005)]
print("errors of the second impact", np.round(1e3 * np.array(errors), 2),
      "ms, orders", np.round(np.log2(np.array(errors[:-1]) / errors[1:]), 2))
assert np.allclose(1e3 * np.array(errors), [5.7, 1.3, 0.27], rtol=0.03)
assert np.allclose([instants[1], *(found[h][2][1] for h in found)],
                   [0.553, 0.558, 0.554, 0.553], atol=6e-4)
assert np.allclose([tilts[0], *(found[h][3][0] for h in found)],
                   [0.123, 0.126, 0.124, 0.124], atol=6e-4)

# %% [markdown]
# The first impact without the impulse that completes the old motion. The block
# then loses too much speed.

# %%
def missing_impulse(h):
    states, _, times, _ = found[h]
    k = int(times[0] // h)
    q, p, closed = jax.tree.map(lambda leaf: leaf[k - 1], states)
    part = times[0] - k * h
    q, p, _, _ = dm.impact_step(group, motion, floor, rigid,
                                dm.interior_point, q, p, closed, part - 1e-9,
                                iterations=6)
    p, closed = dm.impulse(group, motion, dm.Unconstrained(), floor, rigid,
                           dm.interior_point, q, p, floor(q).gap < 1e-6)

    def advance(state, _):
        q, p, closed, _ = dm.impact_step(
            group, motion, floor, rigid, dm.interior_point, *state, h,
            iterations=6)
        return (q, p, closed), jnp.abs(tilt_of(q))

    return float(jax.jit(lambda: jax.lax.scan(
        advance, (q, p, closed), None, length=int(0.2 / h))[1])().max())


without = [missing_impulse(h) for h in (0.01, 0.005)]
print("tilt after the first impact without the completing impulse:",
      np.round(without, 4), "rad, errors", np.round(without - tilts[0], 4))
assert np.isclose(without[0], 0.104, atol=2e-3)
order = np.log2((without[0] - tilts[0]) / (without[1] - tilts[0]))
print(f"order {order:.2f}")
assert abs(order - 1.0) < 0.3

# %% [markdown]
# The search for the time of the first impact.

# %%
states, _, times, _ = found[0.01]
k = int(times[0] // 0.01)
q, p, closed = jax.tree.map(lambda leaf: leaf[k - 1], states)


def alone(duration):
    """The smallest open gap after a step with the closed contacts only."""
    problem = dm.contact_problem(
        group, motion, dm.Unconstrained(), floor, rigid, q, p, duration,
        dm.NoForce(), 0.0, 6, centred=True)
    lam = dm.interior_point(only(problem, closed))
    q1, _, _ = dm.constrained_step(
        group, motion, dm.Unconstrained(), q,
        p + problem.rows.T @ lam.reshape(-1), duration, iterations=6)
    return jnp.min(jnp.where(closed, jnp.inf, floor(q1).gap))


zero, evaluations = jax.jit(lambda: dm.first_zero(
    alone, jnp.min(jnp.where(closed, jnp.inf, floor(q).gap)), alone(0.01),
    0.01))()
print(f"impact {1e3 * float(zero):.4f} ms after the start of the step, found "
      f"with {int(evaluations)} evaluations")
assert np.isclose(k * 0.01 + zero, times[0], atol=1e-9)
assert evaluations <= 10

# %% [markdown]
# ## 4. Variable steps that keep the discrete energy (Section 6)

# %%
V, dV = lambda q: -g * np.cos(q), lambda q: g * np.sin(q)


def one_step(q, p, h):
    """Störmer-Verlet with the discrete energy of the step."""
    v = p - 0.5 * h * dV(q)
    q1 = q + h * v
    return q1, v - 0.5 * h * dV(q1), 0.5 * v * v + 0.5 * (V(q) + V(q1))


q, p, energy = one_step(2.0, 0.0, 0.02)
lengths = [0.02]
while len(lengths) < 1000:
    excess = lambda h: one_step(q, p, h)[2] - energy
    grid = lengths[-1] * np.linspace(0.5, 2.0, 301)
    values = np.array([excess(h) for h in grid])
    change = np.nonzero(values[:-1] * values[1:] <= 0)[0]
    if len(change) == 0:
        break
    i = change[np.argmin(np.abs(grid[change] - lengths[-1]))]
    lengths.append(brentq(excess, grid[i], grid[i + 1], xtol=1e-15))
    q, p, _ = one_step(q, p, lengths[-1])
print(f"{len(lengths)} steps between {1e3 * min(lengths):.1f} and "
      f"{1e3 * max(lengths):.1f} ms, then no length conserves the discrete "
      f"energy (t = {sum(lengths):.3f} s)")
assert len(lengths) == 20
assert np.allclose([min(lengths), max(lengths)], [0.018, 0.025], atol=1e-4)

# %% [markdown]
# The data of the figure.

# %%
import pathlib

if pathlib.Path("tools/src").is_dir():
    curves = {}
    for law, name in ((node, "node"), (discrete, "discrete")):
        step = divided_step(swing, one, -0.3, law)
        _, _, last = jax.jit(jax.vmap(lambda q: energy_history(
            step, swing, -g, q, jnp.zeros(1), 0.02, 8000.0, 200)))(starts[::4])
        curves[name] = np.array(last)
    np.savez("tools/src/fig_chapter28.npz", tilt20=found[0.02][1],
             tilt10=found[0.01][1], times20=found[0.02][2],
             instants=instants, tilts=tilts, **curves)
