# %% [markdown]
# # Chapter 20 examples: contact models on one sliding block
#
# This notebook runs the contact models of
# [Chapter 20](https://thduynguyen.github.io/discrete-mechanics-book/chapter20)
# on the same block and measures what each choice costs: a gap, a
# penetration, a creeping motion or a wrong friction direction.

# %%
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

g, mu, m = 9.81, 0.5, 1.0
sides = jnp.array([0.2, 0.2, 0.1])
block = dm.Bodies(jnp.array([m]), dm.box_inertia(m, sides)[None])
G, psi = block.group, dm.Exponential(block.group)
Ld = dm.GroupDiscretized(block, psi)
floor = dm.BoxOnFloor(sides / 2, mu)


@dm.model
class Push:
    """A horizontal force of size u at the centre of the block."""
    def __call__(self, q, v, u):
        return u * jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])


push = dm.EndpointForce(Push(), psi)


def simulate(law, solver, steps, geometry=floor):
    """A function that runs many starts (h, force, velocity, gap) at once."""
    def one(h, force, velocity, gap):
        q0 = jnp.eye(3)[None], jnp.array([[0.0, 0.0, 0.05]]).at[0, 2].add(gap)
        p0 = m * jnp.concatenate([jnp.zeros(3), velocity])
        qs, _, lams, errors = dm.contact_rollout(
            G, Ld, geometry, law, solver, q0, p0, h, steps, force=push,
            controls=jnp.full(steps, force))
        return qs[1][:, 0] - jnp.array([0.0, 0.0, 0.05]), lams, errors
    return jax.jit(jax.vmap(one))


# %% [markdown]
# ## 1. One block, six models
#
# The first start slides at 1 m/s. The second start rests and is pushed with
# 3 N, less than the friction limit of 4.905 N. All steps have h = 0.01 s.

# %%
barrier = 1e-6 * m * g / 4          # gives a gap of 0.001 mm at rest


def soft(beta):
    return dm.CompliantContact(k=1e5, d=1e2, dt=1e4, beta=beta)


pyramid = dm.RigidContact(1.0, dm.FrictionPyramid())
models = {
    "exact Coulomb": (dm.RigidContact(1.0), dm.interior_point),
    "friction pyramid": (pyramid, partial(dm.admm, iterations=1000)),
    "convex": (dm.RigidContact(0.0), dm.interior_point),
    "regularized convex": (soft(0.0), dm.newton),
    "spring and damper": (soft(1.0), dm.interior_point),
    "barrier": (dm.RigidContact(1.0),
                partial(dm.interior_point, barrier=barrier)),
}
along = jnp.array([1.0, 0.0, 0.0])
starts = (jnp.array([0.01, 0.01, 0.005]), jnp.array([0.0, 3.0, 0.0]),
          jnp.stack([along, 0.0 * along, along]), jnp.zeros(3))
table, heights = {}, {}
for name, (law, solver) in models.items():
    x, lams, errors = simulate(law, solver, 100)(*starts)
    x = np.array(x)
    heights[name] = 1e3 * x[0, :, 2]
    table[name] = (x[0, -1, 0], 1e3 * x[0, :, 2].max(), 1e3 * x[0, -1, 2],
                   1e3 * (x[1, -1, 0] - x[1, 50, 0]) / 0.5,
                   float(errors.max()), 1e3 * x[2, :, 2].max())
print(f"{'model':20s} {'stops after':>12s} {'rises by':>10s} "
      f"{'rests at':>10s} {'creeps at':>11s} {'residual':>9s}")
for name, (stop, rise, rest, creep, error, _) in table.items():
    print(f"{name:20s} {stop:10.4f} m {rise:7.3f} mm {rest:+7.4f} mm "
          f"{creep:6.3f} mm/s {error:9.1e}")

# %%
exact_stop = 1 / (2 * mu * g)
for name, (stop, rise, rest, creep, error, _) in table.items():
    assert np.isclose(stop, exact_stop, atol=3e-4)
    if name != "barrier":
        assert error < 1e-8
assert table["exact Coulomb"][1] < 1e-6 and abs(table["exact Coulomb"][2]) < 1e-6
assert abs(table["exact Coulomb"][3]) < 1e-6
print(f"rise of the convex model at h = 0.005: {table['convex'][5]:.2f} mm")
assert np.isclose(table["convex"][1], 9.72, atol=0.01)
assert np.isclose(table["convex"][5], 8.95, atol=0.01)
# The height for a tenth of the step, and the limit for small steps: the block
# leaves the floor at mu v / (1 + mu^2).
x, _, errors = simulate(dm.RigidContact(0.0), dm.interior_point, 120)(
    jnp.array([0.001]), jnp.zeros(1), along[None], jnp.zeros(1))
fine = 1e3 * float(x[0, :, 2].max())
limit = 1e3 * (mu / (1 + mu ** 2)) ** 2 / (2 * g)
print(f"at h = 0.001: {fine:.2f} mm; limit {limit:.2f} mm")
assert float(errors.max()) < 1e-8
assert np.isclose(fine, 8.32, atol=0.01) and np.isclose(limit, 8.15, atol=0.01)
assert np.isclose(table["regularized convex"][1], 9.38, atol=0.01)
for name in ("regularized convex", "spring and damper"):
    assert np.isclose(table[name][2], -1e3 * m * g / (4 * 1e5), atol=1e-5)
    # Each corner carries a quarter of the push: w_t = (F / 4) / dt.
    assert np.isclose(table[name][3], 1e3 * (3.0 / 4) / 1e4, atol=1e-5)
assert np.isclose(table["barrier"][2], 1e-3, rtol=0.02)
assert np.isclose(table["barrier"][3], 0.194, atol=2e-3)

# %% [markdown]
# ## 2. The direction of friction on a pyramid (Section 3)
#
# The block starts at 1 m/s in directions between 0 and 45 degrees. On the
# cone, it moves on a straight line. On the pyramid, friction first acts along
# one axis only, so the path bends, and along the diagonal friction is weaker
# by the factor 1 / sqrt(2).

# %%
angles = np.radians([0.0, 15.0, 30.0, 45.0])
directions = jnp.stack([jnp.cos(angles), jnp.sin(angles), 0 * angles], axis=1)
fan = (jnp.full(4, 0.01), jnp.zeros(4), directions, jnp.zeros(4))
round_paths, _, e1 = simulate(dm.RigidContact(1.0), dm.interior_point,
                              40)(*fan)
square_paths, square, e2 = simulate(
    pyramid, partial(dm.admm, iterations=1000), 40)(*fan)
round_paths, square_paths = np.array(round_paths), np.array(square_paths)
for i, a in enumerate(np.degrees(angles)):
    end = square_paths[i, -1]
    print(f"start at {a:4.1f} deg: cone stops after "
          f"{np.linalg.norm(round_paths[i, -1, :2]):.4f} m, pyramid after "
          f"{np.linalg.norm(end[:2]):.4f} m at "
          f"{np.degrees(np.arctan2(end[1], end[0])):.1f} deg")
print("largest residuals:", float(e1.max()), float(e2.max()))
assert float(e1.max()) < 1e-8 and float(e2.max()) < 1e-6
assert np.allclose(np.linalg.norm(round_paths[:, -1, :2], axis=1),
                   exact_stop, atol=3e-4)
assert np.isclose(np.linalg.norm(square_paths[3, -1, :2]),
                  np.sqrt(2) * exact_stop, atol=1e-3)
end = square_paths[1, -1]
assert np.isclose(np.degrees(np.arctan2(end[1], end[0])), 26.6, atol=0.5)

# %% [markdown]
# The solution on the pyramid satisfies the linear complementarity problem of
# Stewart and Trinkle, whose unknowns are the four edge impulses.

# %%
D = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]).T          # edge directions
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(200):
    A = rng.normal(size=(3, 3))
    problem = dm.ContactProblem(
        jnp.array(A @ A.T + 0.3 * np.eye(3)), jnp.array(rng.normal(size=3)),
        jnp.eye(3)[None], jnp.zeros(3), jnp.zeros((1, 3)), jnp.array([mu]),
        1.0, dm.FrictionPyramid())
    lam = np.array(dm.gauss_seidel(problem, 2000))[0]
    if float(problem.error(jnp.array(lam[None]))) > 1e-9:
        continue
    w = np.array(problem.J @ problem.velocity(jnp.array(lam[None])))[0]
    edges = np.maximum(D.T @ lam[1:], 0.0)                  # lam_t = D edges
    sigma = np.max(-D.T @ w[1:]) if lam[0] > 1e-9 else np.max(
        np.maximum(-D.T @ w[1:], 0))
    pairs = [(lam[0], w[0]), (sigma, mu * lam[0] - edges.sum())]
    pairs += list(zip(edges, D.T @ w[1:] + sigma))
    worst = max([worst] + [max(-min(a, 0), -min(b, 0), abs(a * b))
                           for a, b in pairs])
print(f"largest violation of the complementarity problem: {worst:.1e}")
assert worst < 1e-7

# %% [markdown]
# ## 3. The gap of convex contact while sliding (Section 4)
#
# A push equal to the friction limit keeps the speed constant. The block then
# hovers at the height h mu |w_t|.

# %%
steady = simulate(dm.RigidContact(0.0), dm.interior_point, 150)
hs = jnp.array([0.01, 0.005])
x, lams, errors = steady(hs, jnp.full(2, mu * m * g), jnp.stack([along] * 2),
                         hs * mu)
speed = np.array((x[:, -1, 0] - x[:, -2, 0]) / hs)
for i, h in enumerate(np.array(hs)):
    print(f"h = {h}: gap {1e3 * float(x[i, -1, 2]):.3f} mm, "
          f"h mu |w_t| = {1e3 * h * mu * speed[i]:.3f} mm")
    assert np.isclose(float(x[i, -1, 2]), h * mu * speed[i], rtol=1e-6)
assert float(errors.max()) < 1e-8

# %% [markdown]
# ## 4. A start with overlapping bodies (Section 5)
#
# The block starts 10 mm inside the floor. Rigid contact pushes it out within
# one step. A damper with d / k = 0.1 s lets it rise slowly.

# %%
deep = (jnp.array([0.01]), jnp.zeros(1), jnp.zeros((1, 3)), jnp.array([-0.01]))
burst, _, e1 = simulate(dm.RigidContact(1.0), dm.interior_point, 60)(*deep)
gentle = dm.CompliantContact(k=1e5, d=1e4, dt=1e4, beta=1.0)
calm, _, e2 = simulate(gentle, dm.interior_point, 60)(*deep)
print(f"rigid contact throws the block {1e3 * float(burst[0, :, 2].max()):.1f}"
      f" mm high; with the damper it rises to "
      f"{1e3 * float(calm[0, :, 2].max()):.3f} mm")
print(f"depth after 0.1, 0.2 and 0.3 s with the damper: "
      f"{np.round(1e3 * np.array(calm[0, jnp.array([10, 20, 30]), 2]), 2)} mm")
assert max(float(e1.max()), float(e2.max())) < 1e-8
# The gap closes at 0.01 m / h = 1 m/s, and gravity acts in the same step.
assert np.isclose(float(burst[0, :, 2].max()),
                  (1.0 - 0.01 * g / 2) ** 2 / (2 * g), atol=2e-4)
assert np.isclose(1e3 * float(burst[0, :, 2].max()), 46.0, atol=0.1)
assert float(calm[0, :, 2].max()) < 0.0
assert np.isclose(float(calm[0, 10, 2] / calm[0, 0, 2]), 1.1 ** -10, atol=0.02)

# %% [markdown]
# ## 5. Gap and creep of the barrier model (Section 7)
#
# Both are proportional to the barrier parameter t.

# %%
rows = []
for factor in (1.0, 10.0, 100.0):
    solver = partial(dm.interior_point, barrier=factor * barrier)
    x, lams, _ = simulate(dm.RigidContact(1.0), solver, 60)(
        jnp.array([0.01]), jnp.array([3.0]), jnp.zeros((1, 3)), jnp.zeros(1))
    gap = 1e3 * float(x[0, -1, 2])
    creep = 1e3 * float(x[0, -1, 0] - x[0, 40, 0]) / 0.2
    product = float(lams[0, -1, 0, 0]) * gap / 1e3 / 0.01
    rows.append((factor, gap, creep))
    print(f"t = {factor * barrier:.2e} J: gap {gap:.4f} mm, creep "
          f"{creep:.2f} mm/s")
rows = np.array(rows)
assert np.allclose(rows[:, 1] / rows[0, 1], rows[:, 0], rtol=0.05)
assert np.allclose(rows[:, 2] / rows[0, 2], rows[:, 0], rtol=0.05)

# %%
figure = go.Figure()
for name in ("exact Coulomb", "convex", "spring and damper", "barrier"):
    figure.add_scatter(x=0.01 * np.arange(101), y=heights[name], name=name)
figure.update_layout(xaxis_title="time (s)", yaxis_title="gap (mm)",
                     title="Gap under a sliding block in four contact models")
figure.show()
np.savez("tools/src/fig_chapter20.npz", convex=heights["convex"],
         exact=heights["exact Coulomb"], cone=round_paths,
         pyramid=square_paths, calm=np.array(calm[0, :, 2]),
         burst=np.array(burst[0, :, 2]))
