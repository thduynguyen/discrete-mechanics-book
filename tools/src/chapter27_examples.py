# %% [markdown]
# # Chapter 27 examples: rolling without slipping
#
# This notebook tests the step with velocity constraints of
# [Chapter 27](https://thduynguyen.github.io/discrete-mechanics-book/chapter27)
# on a skate and on a ball that rolls on a turntable. It then compares the
# constraint with a contact that sticks, for the ball and for a cube that
# swings between two fingers.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

g = 9.81

# %% [markdown]
# ## 1. A skate on a slope (Sections 3, 5 and 6)
#
# The skate glides on a slope of 30 degrees and turns at 2 rad/s. The first
# coordinate points down the slope.


# %%
@dm.model
class Skate:
    """A body on a slope: (x, y, theta) with x down the slope."""
    m: float = 1.0
    inertia: float = 0.01
    pull: float = 0.5 * g

    def __call__(self, q, v):
        return (0.5 * self.m * (v[0] ** 2 + v[1] ** 2)
                + 0.5 * self.inertia * v[2] ** 2 + self.m * self.pull * q[0])


@dm.model
class Blade:
    """A skate at (x, y) with heading q[2] that cannot move sideways."""
    dim: int = dm.static(1)

    def __call__(self, q, v):
        return jnp.array([jnp.cos(q[2]) * v[1] - jnp.sin(q[2]) * v[0]])


assert isinstance(Blade(), dm.VelocityConstraint)
plane = dm.Euclidean(3)
glide = dm.GroupDiscretized(Skate(), dm.Exponential(plane))
omega, pull = 2.0, 0.5 * g


def skate(h, seconds, at):
    def advance(state, _):
        q, p, lam = dm.rolling_step(plane, glide, Blade(), *state, h, at=at)
        return (q, p), (q, p)

    start = jnp.zeros(3), jnp.array([0.0, 0.0, 0.01 * omega])
    q, p = jax.jit(lambda: jax.lax.scan(
        advance, start, None, length=int(round(seconds / h)))[1])()
    return np.array(q), np.array(p)


def cycloid(t):
    return pull / (4 * omega ** 2) * np.stack(
        [1 - np.cos(2 * omega * t), 2 * omega * t - np.sin(2 * omega * t)],
        axis=-1)


depth = pull / (2 * omega ** 2)
print(f"exact: lowest point {depth:.4f} m")
runs = {}
for h in (0.02, 0.01, 0.005):
    for place, at in (("middle", 0.5), ("start", 0.0)):
        q, p = skate(h, 100.0, at)
        t = h * np.arange(1, len(q) + 1)
        error = np.abs(q[int(round(1 / h)) - 1, :2] - cycloid(1.0)).max()
        # The descent: a line plus one oscillation, fitted to the second half.
        late = t[len(t) // 2:]
        basis = np.stack([late, np.ones_like(late), np.cos(2 * omega * late),
                          np.sin(2 * omega * late)], axis=1)
        descent = np.linalg.lstsq(basis, q[len(t) // 2:, 0], rcond=None)[0][0]
        runs[h, place] = error, q[:, 0].max(), descent, q
        print(f"h = {1e3 * h:2.0f} ms, constraint at the {place:6s}: error "
              f"after 1 s {1e3 * error:7.3f} mm, lowest point "
              f"{q[:, 0].max():.4f} m, average descent {1e3 * descent:8.4f} "
              f"mm/s")
        assert np.allclose(p[:, 2], 0.01 * omega, atol=1e-15)
for h in (0.02, 0.01, 0.005):
    factor = (omega * h / np.sin(omega * h)) ** 2
    error, lowest, descent, q = runs[h, "middle"]
    t = h * np.arange(1, len(q) + 1)
    assert np.abs(q[:, 0] - depth * factor * np.sin(omega * t) ** 2
                  ).max() < 1e-9
    assert abs(descent) < 1e-9
    assert np.isclose(runs[h, "start"][2], 0.5 * h * pull, rtol=1e-3)
for place, order in (("middle", 2), ("start", 1)):
    ratio = runs[0.01, place][0] / runs[0.005, place][0]
    print(f"{place}: halving the step divides the error by {ratio:.2f}")
    assert abs(np.log2(ratio) - order) < 0.05
assert np.allclose([1e3 * runs[h, "middle"][0] for h in (0.02, 0.01)],
                   [0.45, 0.11], rtol=0.03)
assert np.allclose([1e3 * runs[h, "start"][0] for h in (0.02, 0.01)],
                   [34, 17], rtol=0.02)
assert np.allclose([runs[h, "start"][1] for h in (0.02, 0.01)], [5.5, 3.1],
                   atol=0.05)
assert np.isclose((0.02 / np.sin(0.02)) ** 2, 1.00013, atol=5e-6)

# %% [markdown]
# ## 2. A ball on a turntable as a constraint (Section 6)
#
# The contact point of the ball moves with the table, and the centre keeps its
# height.

# %%
turn, radius, mass = 2.0, 0.02, 0.1
up = jnp.array([0.0, 0.0, 1.0])
inertia = 0.4 * mass * radius ** 2 * jnp.eye(3)


@dm.model
class RollsOnTable:
    """The contact point of a ball has the velocity of the table."""
    dim: int = dm.static(3)

    def __call__(self, q, v):
        R, x = q
        point = v[3:] + jnp.cross(R @ v[:3], -radius * up)
        return point - turn * jnp.cross(up, x * jnp.array([1.0, 1.0, 0.0]))


body = dm.body_group()
psi = dm.PairRetraction(dm.Exponential(dm.SO3()),
                        dm.Exponential(dm.Euclidean(3)))
ball = dm.GroupDiscretized(dm.RigidBody(mass, inertia, g), psi)
x0, nu0 = jnp.array([0.3, 0.0, radius]), jnp.array([0.0, 0.2, 0.0])
slide = (nu0 - turn * jnp.cross(up, x0)) / radius
spin0 = jnp.array([-slide[1], slide[0], 0.0])
orbit = 2.0 / 7.0 * turn
centre, size = np.array([0.3 - 0.2 / orbit, 0.0]), 0.2 / orbit
print(f"exact: a circle of {size:.3f} m around {centre} m, one round in "
      f"{2 * np.pi / orbit:.2f} s, friction {mass * orbit * 0.2:.4f} N = "
      f"{100 * orbit * 0.2 / g:.1f} % of the weight")
assert jnp.abs(RollsOnTable()((jnp.eye(3), x0),
                              jnp.concatenate([spin0, nu0]))).max() < 1e-15


def measure(x, h):
    """The distances from the centre and the angular velocity."""
    offset = x[:, :2] - centre
    angles = np.unwrap(np.arctan2(offset[:, 1], offset[:, 0]))
    t = h * np.arange(len(x))
    return np.linalg.norm(offset, axis=1), np.polyfit(t, angles, 1)[0]


def constrained_ball(h, seconds=22.0):
    def advance(state, _):
        q, p, lam = dm.rolling_step(body, ball, RollsOnTable(), *state, h)
        return (q, p), (q[1], lam)

    start = ((jnp.eye(3), x0),
             jnp.concatenate([inertia @ spin0, mass * nu0]))
    x, lam = jax.jit(lambda: jax.lax.scan(
        advance, start, None, length=int(round(seconds / h)))[1])()
    return np.concatenate([x0[None], x]), np.array(lam)


for h in (0.02, 0.01):
    x, lam = constrained_ball(h)
    r, speed = measure(x, h)
    print(f"constraint, h = {1e3 * h:.0f} ms: radius changes by at most "
          f"{np.abs(r - size).max():.0e} m in 22 s, angular velocity wrong by "
          f"{100 * abs(speed / orbit - 1):.4f} %, friction "
          f"{np.linalg.norm(lam[5:, :2], axis=1).max() / h:.4f} N")
    assert np.abs(r - size).max() < 1e-11
    assert abs(speed / orbit - 1) < 2e-5
as_constraint = x

# %% [markdown]
# ## 3. The same ball as a contact (Sections 4 and 6)
#
# The table is a heavy box on a hinge. The contact law decides in every step
# that the ball rolls.

# %%
half = jnp.array([1.0, 1.0, 0.05])
table = dm.Bodies(jnp.array([1e3, mass]),
                  jnp.stack([1e3 * jnp.eye(3), inertia]), g)
pair = table.group
scene = dm.GroupDiscretized(table, dm.Exponential(pair))
axle = dm.Joints((dm.Hinge(jnp.zeros(3), 0.05 * up, up),), ((dm.WORLD, 0),))


def ball_with_contact(h, centred, mu=0.5, seconds=22.0):
    q0 = (jnp.stack([jnp.eye(3)] * 2), jnp.stack([-0.05 * up, x0]))
    p0 = jnp.concatenate([1e3 * turn * up, jnp.zeros(3), inertia @ spin0,
                          mass * nu0])
    q, p, lam, error = jax.jit(lambda: dm.contact_rollout(
        pair, scene, dm.SpheresOnBox(half, radius, mu), dm.RigidContact(),
        dm.interior_point, q0, p0, h, int(round(seconds / h)), axle,
        centred=centred))()
    assert error.max() < 1e-7
    return np.array(q[1][:, 1]), np.array(lam)


orbits = {}
for h in (0.01, 0.005):
    for centred in (False, True):
        x, lam = ball_with_contact(h, centred)
        r, speed = measure(x, h)
        orbits[h, centred] = x, r
        print(f"contact, h = {1e3 * h:.0f} ms, centred {centred}: radius "
              f"{r[0]:.4f} to {r[-1]:.4f} m, largest change "
              f"{1e3 * np.abs(r - size).max():.4f} mm, angular velocity "
              f"{speed:.5f} rad/s (exact {orbit:.5f})")
    assert np.abs(r - size).max() < 1e-6 and abs(speed / orbit - 1) < 1e-4
    x, r = orbits[h, False]
    growth = np.log(r[-1] / r[0]) / 22.0
    assert np.isclose(growth, 0.5 * h * orbit ** 2, rtol=0.05)
assert np.isclose(orbits[0.01, False][1][-1], 0.363, atol=5e-4)

# %% [markdown]
# On a slippery table, the ball slides instead. The constraint would keep it on
# its circle with any force.

# %%
x, lam = ball_with_contact(0.01, True, mu=0.01)
r, _ = measure(x, 0.01)
print(f"friction coefficient 0.01: distance from the centre up to "
      f"{r.max():.2f} m")
assert r.max() > 0.4

# %% [markdown]
# ## 4. A cube that swings between two fingers (Section 4)
#
# The grasp of Chapter 23, with the contact velocity at the middle of the step.

# %%
side, finger, reach = 0.06, 0.01, 0.04
x_axis = jnp.array([1.0, 0.0, 0.0])


@dm.model
class Squeeze:
    """The force u on both fingers, toward the cube."""

    def __call__(self, q, v, u):
        return jnp.zeros(18).at[jnp.array([9, 15])].set(
            u * jnp.array([1.0, -1.0]))


ends = jnp.array([[-reach, 0.0, 0.0], [reach, 0.0, 0.0]])
grasp = dm.Bodies(jnp.array([0.2, 0.05, 0.05]),
                  jnp.stack([dm.box_inertia(0.2, side * jnp.ones(3))]
                            + [0.4 * 0.05 * finger ** 2 * jnp.eye(3)] * 2), g)
three = grasp.group
held = dm.GroupDiscretized(grasp, dm.Exponential(three))
rails = dm.Joints(tuple(dm.Slider(c, jnp.zeros(3), x_axis) for c in ends),
                  ((dm.WORLD, 1), (dm.WORLD, 2)))
push = dm.EndpointForce(Squeeze(), dm.Exponential(three))


def swing(h, centred, seconds):
    R = dm.SO3().exp(1.0 * x_axis)
    q0 = (jnp.stack([R, jnp.eye(3), jnp.eye(3)]),
          jnp.concatenate([(R @ jnp.array([0.0, 0.0, -0.02]))[None], ends]))
    steps = int(round(seconds / h))
    q, _, _, error = jax.jit(lambda: dm.contact_rollout(
        three, held, dm.SpheresOnBox(0.5 * side * jnp.ones(3), finger, 0.5,
                                     0, (1, 2)),
        dm.RigidContact(), dm.interior_point, q0, jnp.zeros(18), h, steps,
        rails, push, jnp.full(steps, 6.0), centred=centred))()
    assert error.max() < 1e-6
    return 1e3 * np.linalg.norm(np.array(q[1][:, 0, 1:]), axis=1)


apart = swing(0.01, False, 2.0)
print(f"h = 10 ms, constraint at the start: {apart[100]:.2f} mm after 1 s, "
      f"edge reached after {0.01 * np.argmax(apart > 30.0):.2f} s")
assert np.isclose(apart[100], 27.98, atol=0.01)
for h, expected in ((0.01, 20.26), (0.005, 20.05), (0.0025, 20.01)):
    apart = swing(h, True, 2.0)
    print(f"h = {1e3 * h:4.1f} ms, constraint in the middle: "
          f"{apart[int(round(1 / h))]:.3f} mm after 1 s, {apart[-1]:.3f} mm "
          f"after 2 s")
    assert np.isclose(apart[-1], expected, atol=0.01)

# %% [markdown]
# The data of the figure.

# %%
import pathlib

if pathlib.Path("tools/src").is_dir():
    np.savez("tools/src/fig_chapter27.npz",
             middle=runs[0.02, "middle"][3][:1000],
             start=runs[0.02, "start"][3][:1000],
             constraint=as_constraint, contact=orbits[0.01, False][0],
             centred=orbits[0.01, True][0])
