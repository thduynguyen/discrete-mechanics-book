# %% [markdown]
# # Chapter 26 examples: integrators of higher order
#
# This notebook measures the order, the momentum, the energy error and the
# work of the methods of
# [Chapter 26](https://thduynguyen.github.io/discrete-mechanics-book/chapter26)
# on the pendulum and on the tumbling block. The times depend on the machine,
# so the notebook asserts only their ratios.

# %%
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

import dmech as dm

line, SO3 = dm.Euclidean(1), dm.SO3()
straight, exponential, cayley = (
    dm.Exponential(line), dm.Exponential(SO3), dm.Cayley())
pendulum = dm.Pendulum()
block = dm.FreeRotation(dm.box_inertia(1.0, jnp.array([0.3, 0.2, 0.1])))


def order_two(Ld, iterations=6):
    """The step of Parts I and II with one discrete Lagrangian."""
    return lambda q, p, h: dm.group_step(Ld.psi.group, Ld, q, p, h,
                                         iterations=iterations)


def bent(Ld, iterations=6):
    """The step with a polynomial path."""
    return lambda q, p, h: dm.galerkin_step(Ld, q, p, h, iterations)


def after_one_second(step, start, n):
    """The state after n steps of length 1 / n, as a compiled function."""
    return jax.jit(lambda: jax.lax.scan(
        lambda s, _: (step(*s, 1.0 / n), None), start, None, length=n)[0])


def orders(errors):
    errors = np.array(errors)
    return np.log2(errors[:-1] / errors[1:])


# %% [markdown]
# ## 1. The order of the discrete Lagrangian (Sections 1 and 2)
#
# The pendulum swings from rest at 2 rad. The reference solution comes from a
# Runge-Kutta method of order eight with a tolerance of 1e-13.

# %%
swing = (jnp.array([2.0]), jnp.array([0.0]))
solution = solve_ivp(lambda t, y: [y[1], -9.81 * np.sin(y[0])], (0, 1),
                     [2.0, 0.0], method="DOP853", rtol=1e-13, atol=1e-14)
exact = solution.y[0, -1]


def pendulum_error(step, n):
    return abs(float(after_one_second(step, swing, n)()[0][0]) - exact)


table = {
    "one Gauss point": (1, dm.gauss(1), 2, 2.3e-4),
    "both ends": (1, dm.lobatto(2), 2, 5.6e-4),
    "straight, two Gauss points": (1, dm.gauss(2), 2, 3.4e-5),
    "quadratic, two Gauss points": (2, dm.gauss(2), 4, 3.0e-8),
    "quadratic, Simpson": (2, dm.lobatto(3), 4, 2.5e-8),
    "cubic, three Gauss points": (3, dm.gauss(3), 6, 1.6e-11)}
for label, (degree, rule, order, expected) in table.items():
    step = bent(dm.Galerkin(pendulum, straight, degree, rule), 8)
    errors = [pendulum_error(step, n) for n in (10, 20, 40)]
    print(f"{label:28s} errors", " ".join(f"{e:.1e}" for e in errors),
          "order", np.round(orders(errors), 2))
    assert np.isclose(errors[-1], expected, rtol=0.05)
    assert np.allclose(orders(errors), order, atol=0.1)

midpoint = pendulum_error(bent(dm.Galerkin(
    pendulum, straight, 1, dm.gauss(1)), 8), 160)
print(f"midpoint rule with 160 steps: {midpoint:.2e} rad, an error of 1e-10 "
      f"rad needs {160 * np.sqrt(midpoint / 1e-10):.0f} steps")
assert np.isclose(midpoint, 1.4e-5, rtol=0.03)
assert np.isclose(160 * np.sqrt(midpoint / 1e-10), 61_000, rtol=0.01)

# %% [markdown]
# A ball in free flight follows a parabola. The methods of order two compute
# it without an error.

# %%
g = jnp.array([0.0, -9.81])


@dm.model
class Ball:
    """A point mass of 1 kg in the plane, with the height as second entry."""

    def __call__(self, q, v):
        return 0.5 * v @ v + g @ q


flight = (jnp.array([0.0, 1.0]), jnp.array([1.0, 3.0]))
landing = flight[0] + 0.5 * flight[1] + 0.125 * g
for rule in (dm.Midpoint(), dm.Trapezoid()):
    state = flight
    for _ in range(5):
        state = dm.step(dm.Discretized(Ball(), rule), *state, 0.1)
    miss = float(jnp.abs(state[0] - landing).max())
    print(f"{type(rule).__name__}: the ball misses the parabola by "
          f"{miss:.0e} m")
    assert miss < 1e-13

# %% [markdown]
# Two comparisons with known methods: the midpoint rule of Chapter 4, and the
# Runge-Kutta form of Gauss collocation with two stages.

# %%
q, p, h = jnp.array([2.0]), jnp.array([0.3]), 0.1
Ld = dm.Galerkin(pendulum, straight, 1, dm.gauss(1))
ours = dm.galerkin_step(Ld, q, p, h)
known = dm.step(dm.Discretized(pendulum, dm.Midpoint()), q, p, h)
gap = max(float(jnp.abs(a - b).max()) for a, b in zip(ours, known))
print(f"degree 1 and the midpoint rule differ by {gap:.0e}")
assert gap < 1e-14


def rate(y):
    return jnp.array([y[1], -9.81 * jnp.sin(y[0])])


root = np.sqrt(3.0) / 6.0
A = jnp.array([[0.25, 0.25 - root], [0.25 + root, 0.25]])
y = jnp.concatenate([q, p])
stages = jnp.zeros((2, 2))
for _ in range(100):
    stages = jax.vmap(rate)(y + h * A @ stages)
collocation = y + 0.5 * h * stages.sum(axis=0)
Ld = dm.Galerkin(pendulum, straight)
ours = jnp.concatenate(dm.galerkin_step(Ld, q, p, h))
nested = jnp.concatenate(dm.group_step(line, Ld, q, p, h))
print(f"degree 2 and Gauss collocation differ by "
      f"{float(jnp.abs(ours - collocation).max()):.0e}, the two ways to solve "
      f"for the inner point by {float(jnp.abs(ours - nested).max()):.0e}")
assert jnp.abs(ours - collocation).max() < 1e-13
assert jnp.abs(ours - nested).max() < 1e-13
assert isinstance(Ld, dm.DiscreteLagrangian)

# %% [markdown]
# ## 2. Compositions (Section 3)

# %%
verlet = order_two(dm.GroupDiscretized(pendulum, straight), 8)
triple = dm.composed(verlet)
five = dm.composed(verlet, dm.FIVE_STEPS)
print("lengths:", np.round(dm.TRIPLE_JUMP, 4), np.round(dm.FIVE_STEPS, 4))
for label, step, expected in (("three steps", triple, 2.1e-6),
                              ("five steps", five, 8.7e-8)):
    errors = [pendulum_error(step, n) for n in (20, 40, 80, 160)]
    print(f"{label}: errors", " ".join(f"{e:.1e}" for e in errors), "order",
          np.round(orders(errors), 2))
    assert np.isclose(errors[1], expected, rtol=0.05)
    assert abs(orders(errors)[-1] - 4.0) < 0.1
for lengths in (dm.TRIPLE_JUMP, dm.FIVE_STEPS):
    assert np.isclose(sum(lengths), 1.0)
    assert np.isclose(sum(w ** 3 for w in lengths), 0.0, atol=1e-14)

# %% [markdown]
# ## 3. The tumbling block (Section 4)
#
# The reference uses the composition of five steps with 4,000 long steps.

# %%
spin = block.inertia @ jnp.array([1.0, 8.0, 1.0])
start = (SO3.identity(), spin)
reference = after_one_second(dm.composed(order_two(
    dm.GroupDiscretized(block, exponential)), dm.FIVE_STEPS), start, 4000)()[0]


def block_result(step, n):
    """The angle to the reference and the change of the world momentum."""
    R, p = after_one_second(step, start, n)()
    return (float(jnp.linalg.norm(SO3.log(reference.T @ R))),
            float(jnp.abs(R @ p - spin).max()))


for label, step, sizes, order in (
        ("quadratic", bent(dm.Galerkin(block, exponential)),
         (25, 50, 100, 200), 4),
        ("quadratic, Cayley", bent(dm.Galerkin(block, cayley)),
         (25, 50, 100, 200), 4),
        ("cubic", bent(dm.Galerkin(block, exponential, 3, dm.gauss(3)), 8),
         (10, 20, 40), 6),
        ("three steps", dm.composed(order_two(
            dm.GroupDiscretized(block, exponential))), (25, 50, 100, 200), 4),
        ("three steps, Cayley", dm.composed(order_two(
            dm.GroupDiscretized(block, cayley))), (50, 100, 200, 400), 4)):
    errors, changes = zip(*(block_result(step, n) for n in sizes))
    print(f"{label:20s} errors", " ".join(f"{e:.1e}" for e in errors),
          "order", np.round(orders(errors), 2),
          f"world momentum changes by {max(changes):.0e}")
    assert abs(orders(errors)[-1] - order) < 0.2 and max(changes) < 1e-13

# %% [markdown]
# ## 4. Work and accuracy (Section 6)
#
# The time for one second of motion against the error at its end, for the
# methods of order two, four and six.


# %%
def clock(function, repeat=7):
    """The shortest time of several calls after compilation, in seconds."""
    jax.block_until_ready(function())
    times = []
    for _ in range(repeat):
        begin = time.perf_counter()
        jax.block_until_ready(function())
        times.append(time.perf_counter() - begin)
    return min(times)


second = order_two(dm.GroupDiscretized(block, exponential))
methods = {
    "order 2": second, "three steps": dm.composed(second),
    "five steps": dm.composed(second, dm.FIVE_STEPS),
    "quadratic path": bent(dm.Galerkin(block, exponential)),
    "cubic path": bent(dm.Galerkin(block, exponential, 3, dm.gauss(3)))}
work = {}
for label, step in methods.items():
    rows = []
    for n in ((25, 50, 100, 200, 400, 800, 1600) if label == "order 2" else
              (10, 20, 40, 80, 160)):
        function = after_one_second(step, start, n)
        error = float(jnp.linalg.norm(SO3.log(reference.T @ function()[0])))
        rows.append((n, clock(function), error))
    work[label] = np.array(rows)
    print(f"{label:15s}", ", ".join(
        f"{int(n)} steps: {1e3 * t:.2f} ms, {e:.1e} rad" for n, t, e in rows))


def time_for(label, error):
    """The time that a method needs for an error, between measured points."""
    _, t, e = work[label].T
    return float(np.exp(np.interp(-np.log(error), -np.log(e), np.log(t))))


for error in (1e-2, 1e-3, 1e-4, 1e-5):
    print(f"error {error:.0e} rad:", ", ".join(
        f"{label} {1e3 * time_for(label, error):.2f} ms" for label in methods))


def crossing(label, other):
    """The largest error at which the first method needs less time."""
    for error in np.geomspace(1e-2, 1e-9, 200):
        if time_for(label, error) < time_for(other, error):
            return error


overtakes = {label: crossing(label, "order 2") for label in methods
             if label != "order 2"}
print("faster than order 2 below", ", ".join(
    f"{e:.0e} rad ({label})" for label, e in overtakes.items()))
print(f"the cubic path is faster than five steps below "
      f"{crossing('cubic path', 'five steps'):.0e} rad")
assert 3e-4 < overtakes["five steps"] < 1e-2
assert 1e-5 < overtakes["quadratic path"] < 1e-3
assert 1e-8 < crossing("cubic path", "five steps") < 1e-4
assert time_for("order 2", 1e-5) > 4.0 * time_for("five steps", 1e-5)
ratio = work["quadratic path"][:, 2] / work["five steps"][:, 2]
print("error of the quadratic path over the error of five steps:",
      np.round(ratio, 2))
assert np.allclose(ratio, 3.5, atol=0.2)
for error in (1e-4, 1e-5):
    assert time_for("five steps", error) < time_for("three steps", error)
    assert time_for("five steps", error) < time_for("quadratic path", error)

# %% [markdown]
# The function `galerkin_step` solves for the end of the step and for the
# inner points together. The function `group_step` accepts the same discrete
# Lagrangian and solves for the inner points inside each evaluation.

# %%
per_step = {label: 1e6 * work[label][3, 1] / work[label][3, 0]
            for label in methods}
print("microseconds per step:",
      {label: round(float(t)) for label, t in per_step.items()})
nested = 1e6 / 80 * clock(after_one_second(lambda q, p, h: dm.group_step(
    SO3, dm.Galerkin(block, exponential), q, p, h, iterations=6), start, 80),
    2)
print(f"nested solution of the quadratic path: {nested:.0f} microseconds per "
      f"step, {nested / per_step['quadratic path']:.0f} times as much")
assert nested > 10.0 * per_step["quadratic path"]

# %% [markdown]
# ## 5. The energy of the block over 1,000 seconds (Section 6)
#
# The step is 20 ms. The Runge-Kutta method of order four integrates Euler's
# equations for the body momentum, which determine the energy.

# %%
inverse = jnp.linalg.inv(block.inertia)


def energy(p):
    return 0.5 * p @ inverse @ p


def runge_kutta(q, p, h):
    def rate(p):
        return jnp.cross(p, inverse @ p)

    k1 = rate(p)
    k2 = rate(p + 0.5 * h * k1)
    k3 = rate(p + 0.5 * h * k2)
    k4 = rate(p + h * k3)
    return q, p + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def largest_errors(step, h, n, parts=100):
    """The largest relative energy error in each of the parts of n steps."""
    def advance(state, _):
        q, p, largest = state
        q, p = step(q, p, h)
        error = jnp.abs(energy(p) / energy(spin) - 1.0)
        return (q, p, jnp.maximum(largest, error)), None

    def part(state, _):
        (*state, largest), _ = jax.lax.scan(advance, (*state, 0.0), None,
                                            length=n // parts)
        return tuple(state), largest
    return np.array(jax.jit(
        lambda: jax.lax.scan(part, start, None, length=parts)[1])())


drift = {}
for label, step in (*methods.items(), ("Runge-Kutta 4", runge_kutta)):
    if label == "cubic path":
        continue
    drift[label] = largest_errors(step, 0.02, 50_000)
    print(f"{label:15s} largest energy error {drift[label][0]:.1e} in the "
          f"first 10 s, {drift[label].max():.1e} in 1,000 s")
for label, expected in (("order 2", 4.9e-4), ("three steps", 4.8e-6),
                        ("five steps", 3.0e-8), ("quadratic path", 6.0e-8)):
    assert np.isclose(drift[label].max(), expected, rtol=0.05)
    assert drift[label].max() < 1.05 * drift[label][:10].max()
growth = drift["Runge-Kutta 4"]
assert np.isclose(growth[-1], 5.1e-5, rtol=0.05)
assert growth[-1] > 9.0 * growth[9] and (np.diff(growth) > 0.0).all()

# %% [markdown]
# ## 6. Data for the figure

# %%
times = 10.0 * np.arange(1, 101)
np.savez("tools/src/fig_chapter26.npz", times=times,
         **{f"work {label}": rows for label, rows in work.items()},
         **{f"energy {label}": errors for label, errors in drift.items()})
