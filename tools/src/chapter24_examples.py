# %% [markdown]
# # Chapter 24 examples: many simulations at once
#
# This notebook tests the classes of
# [Chapter 24](https://thduynguyen.github.io/discrete-mechanics-book/chapter24):
# unit quaternions, the step in closed form, the selection of contacts, and a
# batch that runs on eight CPU devices. The times depend on the machine and on
# its load, so the notebook asserts only coarse bounds on their ratios.

# %%
import os

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

h, mu = 0.01, 0.5
rng = np.random.default_rng(0)


def draw(*shape):
    return jnp.array(rng.normal(size=shape))


def timed(function, *arguments, repeat=5):
    """The shortest time of a call after compilation, and its result."""
    jax.block_until_ready(function(*arguments))
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = jax.block_until_ready(function(*arguments))
        times.append(time.perf_counter() - start)
    return min(times), result


# %% [markdown]
# ## 1. Unit quaternions (Section 2)
#
# The class satisfies the protocol `LieGroup`, and it describes the same group
# operations as `SO3`.

# %%
Q, SO3, cay = dm.UnitQuaternion(), dm.SO3(), dm.QuaternionCayley()
assert isinstance(Q, dm.LieGroup) and isinstance(cay, dm.Retraction)
worst = 0.0
for _ in range(50):
    a, b, w = Q.exp(draw(3)), Q.exp(draw(3)), draw(3)
    worst = max(worst, *(float(jnp.abs(x - y).max()) for x, y in (
        (dm.rotation(Q.compose(a, b)), dm.rotation(a) @ dm.rotation(b)),
        (dm.rotation(Q.inverse(a)), dm.rotation(a).T),
        (dm.rotation(Q.exp(w)), SO3.exp(w)),
        (Q.log(Q.exp(w)), SO3.log(SO3.exp(w))),
        (dm.rotation(cay(w)), dm.Cayley()(w)), (cay.inverse(cay(w)), w))))
print(f"largest difference between quaternions and matrices: {worst:.0e}")
assert worst < 1e-13

# %% [markdown]
# The step of Part II runs on the new group without a change.

# %%
inertia = dm.box_inertia(1.0, jnp.array([0.3, 0.2, 0.1]))
spin = inertia @ jnp.array([1.0, 8.0, 1.0])
top = dm.FreeRotation(inertia)
R, p = SO3.identity(), spin
q, pq = Q.identity(), spin
for _ in range(20):
    R, p = dm.group_step(SO3, dm.GroupDiscretized(top, dm.Cayley()), R, p, h)
    q, pq = dm.group_step(Q, dm.GroupDiscretized(top, cay), q, pq, h)
apart = float(jnp.abs(dm.rotation(q) - R).max())
print(f"20 steps on SO3 and UnitQuaternion differ by {apart:.0e}")
assert apart < 1e-13

# %% [markdown]
# A product of many rotation matrices loses its orthogonality. A quaternion is
# divided by its length after every step. The block tumbles for 100,000 steps
# in 64-bit and in 32-bit numbers.


# %%
def tumble(dtype, steps=100_000):
    I, p0, step = inertia.astype(dtype), spin.astype(dtype), dtype(h)

    def advance(state, _):
        R, q, p = state
        w = dm.cayley_velocity(I, p, step, 4)
        R = R @ dm.Cayley()(step * w)
        q = Q.compose(q, cay(step * w))
        q = q / jnp.sqrt(jnp.dot(q, q))
        p = dm.cayley_momentum(I, w, -step)
        return (R, q, p), (jnp.abs(R.T @ R - jnp.eye(3)).max(),
                           jnp.abs(jnp.dot(q, q) - 1), 0.5 * jnp.dot(w, I @ w))

    start = jnp.eye(3, dtype=dtype), Q.identity().astype(dtype), p0
    _, history = jax.jit(lambda: jax.lax.scan(advance, start, None,
                                              length=steps))()
    return [np.array(x, float) for x in history]


skew = {}
for dtype in (jnp.float64, jnp.float32):
    with jax.enable_x64(dtype == jnp.float64):
        matrix, length, E = tumble(dtype)
    skew[dtype] = matrix[-1], length[-1], np.abs(E / E[0] - 1).max()
    print(f"{dtype.__name__}: R^T R - I = {matrix[-1]:.0e}, |q|^2 - 1 = "
          f"{length[-1]:.0e}, energy error {skew[dtype][2]:.1e}")
assert skew[jnp.float64][0] < 1e-12 and 1e-5 < skew[jnp.float32][0] < 1e-3
assert skew[jnp.float32][1] < 3e-7 and skew[jnp.float32][2] < 1e-3

# %% [markdown]
# ## 2. The step in closed form (Section 3)
#
# A cube lies on a palm between four fingertips. A servo pulls each fingertip
# to a target. The large moment of inertia keeps the fingertips from turning.

# %%
side, ball, fingers = 0.06, 0.01, 4
sides = side * jnp.ones(3)
hand = dm.DrivenBodies(
    m=jnp.array([0.2] + [0.05] * fingers),
    inertia=jnp.concatenate([jnp.diagonal(dm.box_inertia(0.2, sides))[None],
                             1e3 * jnp.ones((fingers, 3))]),
    k=jnp.array([0.0] + [300.0] * fingers),
    d=jnp.array([0.0] + [4.0] * fingers),
    g=jnp.array([9.81] + [0.0] * fingers))
geometry = dm.Together((
    dm.BoxOnFloor(sides / 2, mu, 0),
    dm.SpheresOnBox(sides / 2, ball, mu, 0, (1, 2, 3, 4))))
law = dm.CompliantContact(d=1e3, dt=1e5)
sweeps = partial(dm.matrix_gauss_seidel, iterations=20)
reach = side / 2 + ball
x0 = jnp.array([[0, 0, side / 2], [-reach, 0, side / 2], [reach, 0, side / 2],
                [0, -reach, side / 2], [0, reach, side / 2]])
rest = dm.State(jnp.tile(Q.identity(), (5, 1)), x0, jnp.zeros((5, 3)),
                jnp.zeros((5, 3)))
grip = jnp.concatenate([x0[:1], x0[1:] * jnp.array([0.9, 0.9, 1.0])])


# %% [markdown]
# The generic step of Chapter 22 needs a Lagrangian, a force and a retraction
# for five bodies.

# %%
@dm.model
class Passive:
    """The kinetic energy minus the potential energy of the bodies."""
    bodies: dm.DrivenBodies

    def __call__(self, q, v):
        b, V = self.bodies, v.reshape(-1, 6)
        return (0.5 * jnp.sum(b.inertia * V[:, :3] ** 2)
                + 0.5 * jnp.sum(b.m[:, None] * V[:, 3:] ** 2)
                - jnp.sum(b.m * b.g * q[1][:, 2]))


@dm.model
class Servos:
    """The spring-damper forces that pull each body to its target u."""
    bodies: dm.DrivenBodies

    def __call__(self, q, v, u):
        b, V = self.bodies, v.reshape(-1, 6)
        f = b.k[:, None] * (u - q[1]) - b.d[:, None] * V[:, 3:]
        return jnp.concatenate([jnp.zeros_like(f), f], axis=1).reshape(-1)


psi = dm.PowerRetraction(dm.PairRetraction(
    dm.Cayley(), dm.Exponential(dm.Euclidean(3))), 5)


def generic(bodies, solver, s, targets, iterations):
    q = jax.vmap(dm.rotation)(s.quat), s.x
    p = jnp.concatenate([s.spin, s.push], axis=1).reshape(-1)
    return dm.contact_rollout(
        psi.group, dm.GroupDiscretized(Passive(bodies), psi), geometry, law,
        solver, q, p, h, len(targets),
        force=dm.EndpointForce(Servos(bodies), psi), controls=targets,
        iterations=iterations)


light = jnp.array([[1e-4, 2e-4, 3e-4]] + [[2e-5] * 3] * 4)
free = dm.DrivenBodies(hand.m, light, hand.k, hand.d, hand.g)
difference = 0.0
for _ in range(10):
    start = dm.State(
        jax.vmap(Q.exp)(0.2 * draw(5, 3)), x0 + 2e-3 * draw(5, 3),
        10 * light * draw(5, 3), 0.5 * hand.m[:, None] * draw(5, 3))
    targets = grip + 0.01 * draw(1, 5, 3)
    s, lam, _ = dm.batch_rollout(free, geometry, law, dm.newton, start,
                                 targets, h, 6)
    qs, ps, lams, _ = generic(free, dm.newton, start, targets, 8)
    ends = ((jax.vmap(dm.rotation)(s.quat[-1]), qs[0][-1]),
            (s.x[-1], qs[1][-1]), (lam, lams), (jnp.concatenate(
                [s.spin[-1], s.push[-1]], axis=1).reshape(-1), ps[-1]))
    difference = max(difference, *(float(jnp.abs(a - b).max())
                                   for a, b in ends))
print(f"closed form and generic step differ by {difference:.0e}")
assert difference < 1e-12

# %% [markdown]
# The closed form inverts matrices of size 3 x 3 by Cramer's rule. The general
# routine of the library gives the same result more slowly.

# %%
from dmech.rigid import inverse3

small = draw(100_000, 3, 3) + 3.0 * jnp.eye(3)
general, one_way = timed(jax.jit(jnp.linalg.inv), small)
cramer, other_way = timed(jax.jit(jax.vmap(inverse3)), small)
print(f"100,000 inverses: general routine {1e3 * general:.1f} ms, Cramer's "
      f"rule {1e3 * cramer:.1f} ms, ratio {general / cramer:.0f}")
assert jnp.abs(small @ other_way - jnp.eye(3)).max() < 1e-9
assert general > 3 * cramer

# %% [markdown]
# Gauss-Seidel gives the same impulses with the velocities of the bodies and
# with the matrix W.

# %%
first = [dm.batch_step(hand, geometry, law, partial(solver, iterations=20),
                       rest, grip, h)[1]
         for solver in (dm.gauss_seidel, dm.matrix_gauss_seidel)]
assert jnp.abs(first[0] - first[1]).max() < 1e-12

# %%
steps, batch = 50, 80
targets = grip + 3e-3 * draw(batch, steps, 5, 3)
one = lambda t: dm.batch_rollout(hand, geometry, law, sweeps, rest, t, h)
slow, _ = timed(jax.jit(jax.vmap(
    lambda t: generic(hand, sweeps, rest, t, 6))), targets)
fast, _ = timed(jax.jit(jax.vmap(one)), targets)
slow, fast = (1e6 * t / (steps * batch) for t in (slow, fast))
print(f"generic step {slow:.0f} us, closed form {fast:.0f} us, ratio "
      f"{slow / fast:.1f}")
assert slow > 3 * fast

# %% [markdown]
# ## 3. A fixed number of contacts (Section 4)

# %%
closest = dm.Closest(geometry, 8)
assert isinstance(closest, dm.ContactGeometry)
few, _ = timed(jax.jit(jax.vmap(lambda t: dm.batch_rollout(
    hand, closest, law, sweeps, rest, t, h))), targets)
few = 1e6 * few / (steps * batch)
paths = [jax.jit(jax.vmap(lambda t: dm.batch_rollout(
    hand, g, law, dm.newton, rest, t, h)[0].x))(targets)
    for g in (geometry, closest)]
print(f"8 of 12 contacts: {few:.0f} us instead of {fast:.0f} us per step, "
      f"paths differ by {float(jnp.abs(paths[0] - paths[1]).max()):.0e} m")
assert few < fast and jnp.abs(paths[0] - paths[1]).max() < 1e-7

# %% [markdown]
# ## 4. A fixed budget of iterations (Section 5)
#
# The residual and the time per step for each number of sweeps, and the drift
# of a cube that the fingers hold for 10 s.

# %%
budget = {}
still = jnp.broadcast_to(grip, (1000, 5, 3))
for count in (5, 10, 20, 40, 100):
    solver = partial(dm.matrix_gauss_seidel, iterations=count)
    t, (_, _, error) = timed(jax.jit(jax.vmap(lambda u: dm.batch_rollout(
        hand, closest, law, solver, rest, u, h))), targets)
    held = jax.jit(lambda: dm.batch_rollout(
        hand, closest, law, solver, rest, still, h)[0].x[-1, 0])()
    budget[count] = (1e6 * t / (steps * batch), float(jnp.median(error)),
                     float(error.max()),
                     1e3 * float(jnp.abs(held[:2]).max()))
    print(f"{count:3d} sweeps: {budget[count][0]:3.0f} us per step, median "
          f"residual {budget[count][1]:.1e} m/s, largest "
          f"{budget[count][2]:.1e} m/s, drift in 10 s "
          f"{budget[count][3]:.4f} mm")
for iterations in (8, 20):
    solver = partial(dm.newton, iterations=iterations, bisections=12
                     if iterations == 8 else 25)
    t, (s, _, error) = timed(jax.jit(jax.vmap(lambda u: dm.batch_rollout(
        hand, closest, law, solver, rest, u, h))), targets)
    print(f"Newton, {iterations:2d} iterations: "
          f"{1e6 * t / (steps * batch):3.0f} us per step, median residual "
          f"{float(jnp.nanmedian(error)):.0e} m/s, largest "
          f"{float(jnp.nanmax(error)):.0e} m/s, steps that are not a number: "
          f"{int(jnp.isnan(error).sum())}")
    budget[f"newton {iterations}"] = (
        1e6 * t / (steps * batch), float(jnp.nanmedian(error)),
        float(jnp.nanmax(error)))
# The largest residual of 4,000 steps is an extreme value. It changes a little
# from run to run, because contacts amplify the rounding error of parallel
# sums.
for count, median, largest, drift in (
        (5, 16, 60, 0.44), (10, 5.4, 30, 0.49), (20, 1.4, 11, 0.003),
        (40, 0.35, 5, 0.0003), (100, 0.05, 2, 0.0002)):
    assert np.isclose(1e3 * budget[count][1], median, rtol=0.15)
    assert np.isclose(1e3 * budget[count][2], largest, rtol=0.4)
    assert np.isclose(budget[count][3], drift, rtol=0.3)
assert budget["newton 8"][1] < 1e-9 and budget["newton 8"][2] > 5.0
assert budget["newton 20"][0] > 5 * budget[20][0]

# %% [markdown]
# ## 5. Batches, devices and precision (Section 6)

# %%
shares = jax.sharding.NamedSharding(
    jax.sharding.Mesh(np.array(jax.devices()), ("simulations",)),
    jax.sharding.PartitionSpec("simulations"))
one = lambda t: dm.batch_rollout(hand, closest, law, sweeps, rest, t, h)
speeds = {1: {}, 8: {}}
for size in (1, 8, 64, 512, 4096):
    controls = grip + 3e-3 * draw(size, steps, 5, 3)
    for devices in (1, 8):
        if devices == 8 and size < 8:
            continue
        u = jax.device_put(controls, shares) if devices == 8 else controls
        t, _ = timed(jax.jit(jax.vmap(one)), u, repeat=3)
        speeds[devices][size] = size * steps / t
        print(f"{size:5d} simulations on {devices} device(s): "
              f"{speeds[devices][size]:8.0f} steps per second")
best = max(speeds[8].values()), max(speeds[1].values())
print(f"best: {best[0]:.0f} on eight devices, {best[1]:.0f} on one")
assert best[0] > best[1]

# %% [markdown]
# The same scene in 32-bit numbers.

# %%
single = lambda tree: jax.tree.map(
    lambda leaf: leaf.astype(jnp.float32) if hasattr(leaf, "dtype") else leaf,
    tree)
double = jax.jit(lambda: dm.batch_rollout(
    hand, closest, law, sweeps, rest, still, h))()
data = single((hand, closest, law, rest, still))
with jax.enable_x64(False):
    half = jax.jit(lambda: dm.batch_rollout(
        data[0], data[1], data[2], sweeps, data[3], data[4], h))()
assert half[0].x.dtype == jnp.float32
gap = np.abs(np.array(half[0].x, float) - np.array(double[0].x)).max()
print(f"after 10 s, 32-bit and 64-bit positions differ by {gap:.0e} m")
assert gap < 1e-6

# %% [markdown]
# Every simulation can have its own parameters, because the parameters are
# leaves of the objects.

# %%
count = 200
masses = jnp.array(rng.uniform(0.1, 0.3, size=count))
friction = jnp.array(rng.uniform(0.1, 0.9, size=count))


def lifted(mass, mu):
    """Lift the cube by 3 cm in 0.5 s, and return the final height."""
    bodies = dm.DrivenBodies(
        hand.m.at[0].set(mass),
        hand.inertia.at[0].multiply(mass / hand.m[0]), hand.k, hand.d, hand.g)
    pads = dm.Closest(dm.Together((
        dm.BoxOnFloor(sides / 2, mu, 0),
        dm.SpheresOnBox(sides / 2, ball, mu, 0, (1, 2, 3, 4)))), 8)
    height = 0.03 * jnp.clip(jnp.arange(100) / 50, 0, 1)
    tight = x0 * jnp.array([0.75, 0.75, 1.0])
    path = tight + height[:, None, None] * jnp.array([0.0, 0.0, 1.0])
    return dm.batch_rollout(bodies, pads, law, partial(
        dm.matrix_gauss_seidel, iterations=100), rest, path, h)[0].x[-1, 0, 2]


rise = 1e3 * (np.array(jax.jit(jax.vmap(lifted))(masses, friction)) - 0.03)
force = 300.0 * 0.25 * reach
needed = np.array(masses) * 9.81 / (4 * force)
held = rise > 20.0
print(f"{count} cubes with different masses and friction: {held.sum()} are "
      f"lifted; smallest friction coefficient of a lifted cube relative to "
      f"m g / 4 N: {(np.array(friction) / needed)[held].min():.2f}, largest of "
      f"the others {(np.array(friction) / needed)[~held].max():.2f}")
assert held.sum() == 185 and np.all(held == (np.array(friction) >= needed))

# %% [markdown]
# The data of the figures: the impulses in the eight contact slots of a few
# simulations at one instant, the throughput and the residuals.

# %%
import pathlib

if pathlib.Path("tools/src").is_dir():
    wild = grip + jnp.array([0.02, 0.02, 0.01]) * draw(6, 1, 5, 3)
    wild = jnp.concatenate([wild, wild.at[..., 2].add(0.03)])
    s, lam, _ = jax.vmap(lambda t: dm.batch_rollout(
        hand, geometry, law, dm.newton, rest, t, h))(
            jnp.broadcast_to(wild, (12, 30, 5, 3)))
    print(np.round(1e3 * np.array(lam[:, -1, :, 0])).astype(int))
    np.savez("tools/src/fig_chapter24.npz", slots=np.array(lam[:, -1, :, 0]),
             x=np.array(s.x[:, -1]), quat=np.array(s.quat[:, -1]),
             sizes1=list(speeds[1]), speeds1=list(speeds[1].values()),
             sizes8=list(speeds[8]), speeds8=list(speeds[8].values()),
             sweeps=[k for k in budget if isinstance(k, int)],
             residual=[budget[k][1] for k in budget if isinstance(k, int)],
             largest=[budget[k][2] for k in budget if isinstance(k, int)])
