# %% [markdown]
# # Chapter 16 examples: constraints and joints in code
#
# This notebook tests the classes of
# [Chapter 16](https://thduynguyen.github.io/discrete-mechanics-book/chapter16):
# the two protocols, the dense constrained step, and the solver that follows
# the tree of a mechanism.

# %%
import time

import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

y_axis = jnp.array([0.0, 1.0, 0.0])

# %% [markdown]
# ## 1. The protocols (Sections 2 and 3)

# %%
point = jnp.zeros(3)
joints = [dm.Free(), dm.Rod(point, point), dm.BallJoint(point, point),
          dm.Hinge(point, point, y_axis), dm.Slider(point, point, y_axis),
          dm.Weld(point, point)]
for joint in joints:
    assert isinstance(joint, dm.Joint)
    assert joint(dm.world_pose(), dm.world_pose()).shape == (joint.dim,)
print("joints and their numbers of equations:",
      {type(joint).__name__: joint.dim for joint in joints})

# %% [markdown]
# ## 2. A mechanism with branches (Sections 4 and 5)
#
# A free base with two arms: the first arm has two hinged links, the second a
# ball joint and a slider. The base is body 0.

# %%
n = 5
key = jax.random.key(0)
bodies = dm.Bodies(jnp.array([5.0, 1.0, 0.8, 1.2, 0.6]), jnp.stack(
    [dm.box_inertia(m, jnp.array(sides)) for m, sides in (
        (5.0, (0.3, 0.3, 0.3)), (1.0, (0.05, 0.05, 0.4)),
        (0.8, (0.05, 0.05, 0.3)), (1.2, (0.06, 0.06, 0.4)),
        (0.6, (0.04, 0.04, 0.2)))]))
z = lambda s: jnp.array([0.0, 0.0, s])
x = lambda s: jnp.array([s, 0.0, 0.0])
mechanism = dm.Joints(
    (dm.Free(),
     dm.Hinge(x(-0.15), z(0.2), y_axis), dm.Hinge(z(-0.2), z(0.15), x(1.0)),
     dm.BallJoint(x(0.15), z(0.2)), dm.Slider(z(-0.2), z(0.1), z(1.0))),
    ((dm.WORLD, 0), (0, 1), (1, 2), (0, 3), (3, 4)))
assert isinstance(mechanism, dm.Constraint) and mechanism.dim == 18

# An assembled start: every body hangs straight down from its joint.
R = jnp.tile(jnp.eye(3), (n, 1, 1))
positions = [jnp.zeros(3), x(-0.15) - z(0.2)]
positions.append(positions[1] - z(0.2) - z(0.15))
positions.append(x(0.15) - z(0.2))
positions.append(positions[3] - z(0.2) - z(0.1))
q0 = (R, jnp.stack(positions))
G = bodies.group
assert jnp.abs(mechanism(q0)).max() < 1e-15
velocity = jax.random.normal(key, (6 * n,))
p0 = dm.project_momentum(G, bodies, mechanism, q0,
                         jax.grad(bodies, argnums=1)(q0, velocity))

h = 0.01
Ld = dm.GroupDiscretized(bodies, dm.Exponential(G))


@jax.jit
def both(q, p):
    q1, p1, lam = dm.constrained_step(G, Ld, mechanism, q, p, h,
                                      iterations=6)
    q2, p2, parts = dm.tree_step(bodies, mechanism, q, p, h, iterations=6)
    error = jnp.max(jnp.array([jnp.abs(a - b).max() for a, b in
                               zip((*q1, p1), (*q2, p2))]))
    return q2, p2, (error, jnp.abs(jnp.concatenate(parts) - lam).max(),
                    jnp.abs(mechanism(q2)).max())


q, p, records = q0, p0, []
for _ in range(100):
    q, p, record = both(q, p)
    records.append([float(v) for v in record])
records = np.array(records).max(axis=0)
print(f"100 steps, 30 pose variables and 18 equations: dense and tree "
      f"solver differ by {records[0]:.0e} in the state and "
      f"{records[1]:.0e} N s in the impulses; |phi| <= {records[2]:.0e}")
assert records[0] < 1e-12 and records[1] < 1e-10 and records[2] < 1e-13

# %% [markdown]
# The dense Newton matrix has mostly zero blocks.

# %%
blocks = np.zeros((n, 5), dtype=bool)
for j, (parent, child) in enumerate(mechanism.pairs):
    for body in (parent, child):
        if body != dm.WORLD and mechanism.joints[j].dim:
            blocks[body, j] = True
size = 6 * n + mechanism.dim
filled = 36 * n + 2 * sum(6 * joint.dim * blocks[:, j].sum()
                          for j, joint in enumerate(mechanism.joints))
print(f"Newton matrix {size} x {size}: at most {filled} of {size ** 2} "
      f"entries differ from zero ({100 * filled / size ** 2:.0f}%)")
assert (size, filled) == (48, 612)

# %% [markdown]
# ## 3. Time of one step for a chain of rods (Section 6)

# %%
def chain(n):
    return dm.rod_chain(0.3 * jnp.ones(n), jnp.ones(n),
                        jnp.tile(y_axis, (n, 1)))


def best_time(step, *state, repeats=200):
    jax.block_until_ready(step(*state))
    best = np.inf
    for _ in range(repeats):
        begin = time.perf_counter()
        jax.block_until_ready(step(*state))
        best = min(best, time.perf_counter() - begin)
    return 1e3 * best


timings = {}
for n_links in (2, 4, 8, 16):
    rods, tree = chain(n_links)
    group = rods.group
    Ld_rods = dm.GroupDiscretized(rods, dm.Exponential(group))
    state = tree(0.3 * jnp.ones(n_links)), jnp.zeros(6 * n_links)
    dense = jax.jit(lambda q, p: dm.constrained_step(
        group, Ld_rods, tree.joints, q, p, h, iterations=4))
    sparse = jax.jit(lambda q, p: dm.tree_step(
        rods, tree.joints, q, p, h, iterations=4))
    timings[n_links] = best_time(dense, *state), best_time(sparse, *state)
    print(f"{n_links:2d} rods: dense {timings[n_links][0]:.2f} ms, "
          f"tree {timings[n_links][1]:.2f} ms")
assert timings[16][0] > 3 * timings[16][1]
assert timings[16][1] < 3 * timings[8][1]

# %% [markdown]
# ## 4. Derivatives of the step (Section 6)
#
# The height of the lower end of a three-link chain after 20 steps, as a
# function of the three motor torques.

# %%
rods, tree = chain(3)
motors = dm.JointTorques(jnp.tile(y_axis, (3, 1)), tree.joints.pairs)


def final_height(u):
    def advance(state, _):
        q, p, _ = dm.tree_step(rods, tree.joints, *state, h, motors, u,
                               iterations=5)
        return (q, p), None
    start = tree(jnp.array([0.4, 0.3, -0.2])), jnp.zeros(18)
    (q, _), _ = jax.lax.scan(advance, start, None, length=20)
    return (q[1][2] + q[0][2] @ jnp.array([0.0, 0.0, -0.15]))[2]


u = jnp.array([0.5, -0.2, 0.1])
forward = jax.jit(jax.jacfwd(final_height))(u)
height = jax.jit(final_height)
step = 1e-5
differences = jnp.array([
    (height(u + step * d) - height(u - step * d)) / (2 * step)
    for d in jnp.eye(3)])
print("derivative of the height:", np.round(np.array(forward), 6))
print(f"difference to central differences "
      f"{float(jnp.abs(forward - differences).max()):.0e}")
assert jnp.abs(forward - differences).max() < 1e-8
