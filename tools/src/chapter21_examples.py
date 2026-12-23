# %% [markdown]
# # Chapter 21 examples: four solvers on the same contact problems
#
# This notebook runs the solvers of
# [Chapter 21](https://thduynguyen.github.io/discrete-mechanics-book/chapter21)
# on a ball that lies on a light block and on 1,000 random landings of a
# block. Every solver is judged by the same residual, in m/s.

# %%
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

g, mu, h = 9.81, 0.5, 0.01
sides, radius = jnp.array([0.2, 0.2, 0.1]), 0.05
none, tolerance = dm.Unconstrained(), 1e-6
coulomb = dm.RigidContact(1.0)                      # exact Coulomb friction
soft = dm.CompliantContact(k=1e5, d=1e2, dt=1e4, beta=0.0)

# %% [markdown]
# ## 1. A ball on a light block
#
# The block has 0.1 kg and lies on the floor. The ball on top of it has
# `ratio` times this mass. There are nine contacts.

# %%
contacts = dm.Together((dm.BoxOnFloor(sides / 2, mu, 0),
                        dm.SpheresOnBox(sides / 2, radius, mu, 0, (1,))))
at_rest = (jnp.stack([jnp.eye(3)] * 2),
           jnp.array([[0.0, 0.0, 0.05], [0.0, 0.0, 0.15]]))


def scene(ratio, light=0.1):
    inertia = jnp.stack([dm.box_inertia(light, sides),
                         0.4 * ratio * light * radius ** 2 * jnp.eye(3)])
    return dm.Bodies(light * jnp.array([1.0, ratio]), inertia)


def discretize(bodies):
    return dm.GroupDiscretized(bodies, dm.Exponential(bodies.group))


def stack(ratio, law, speed=0.0):
    """The contact problem when the block moves at `speed` under the ball."""
    bodies = scene(ratio)
    p = jnp.zeros(12).at[3].set(0.1 * speed)
    return dm.contact_problem(bodies.group, discretize(bodies), none,
                              contacts, law, at_rest, p, h, dm.NoForce(),
                              0.0, 6)


@partial(jax.jit, static_argnums=1)
def hold(ratio, solver):
    """One second of the ball on the block, both at rest at the start."""
    bodies = scene(ratio)
    qs, _, _, errors = dm.contact_rollout(
        bodies.group, discretize(bodies), contacts, coulomb, solver, at_rest,
        jnp.zeros(12), h, 100)
    return 1e3 * (qs[1] - at_rest[1])[..., 2], errors


few = {n: partial(dm.gauss_seidel, iterations=n) for n in (10, 50)}
for name, solver in (("10 sweeps", few[10]), ("50 sweeps", few[50]),
                     ("interior point", dm.interior_point)):
    z, errors = map(np.array, hold(100.0, solver))
    print(f"{name:15s} after 0.1 s: block {z[10, 0]:7.2f} mm, ball "
          f"{z[10, 1]:7.2f} mm; after 1 s: block {z[100, 0]:7.2f} mm, ball "
          f"{z[100, 1]:9.2f} mm; largest residual {errors.max():.0e} m/s")
    if name == "10 sweeps":
        assert np.isclose(z[10, 0], -22.9, atol=0.1)
        assert z[50, 0] > 50 and z[100, 1] < -1000
    if name == "50 sweeps":
        assert np.isclose(z[10, 0], -4.3, atol=0.1)
    if name == "interior point":
        assert np.abs(z).max() < 1e-6 and errors.max() < 1e-9

# %% [markdown]
# ## 2. The contact law as one equation (Section 1)
#
# At a solution, the impulse equals the projection of lam - rho w_hat for
# every rho. At any other impulse, it does not.

# %%
problem = stack(10.0, coulomb, speed=1.0)
lam = dm.interior_point(problem)
cone = dm.FrictionCone()
for rho in (0.01, 0.1, 1.0):
    solved = lam - cone.project(lam - rho * problem.slack(lam), problem.mu)
    other = 1.1 * lam
    wrong = other - cone.project(other - rho * problem.slack(other),
                                 problem.mu)
    print(f"rho = {rho}: violation {float(jnp.abs(solved).max()):.0e} at the "
          f"solution, {float(jnp.abs(wrong).max()):.0e} for 1.1 lam")
    assert jnp.abs(solved).max() < 1e-6 * jnp.abs(wrong).max()

# The nearest point y of K to x: y in K, y - x in K*, y . (y - x) = 0.
rng = np.random.default_rng(0)
x = jnp.array(rng.normal(size=(10000, 3)))
y = cone.project(x, mu * jnp.ones(10000))
gap = y - x
assert jnp.all(jnp.linalg.norm(y[:, 1:], axis=1) <= mu * y[:, 0] + 1e-14)
assert jnp.all(gap[:, 0] - mu * jnp.linalg.norm(gap[:, 1:], axis=1) > -1e-14)
assert jnp.abs(jnp.sum(y * gap, axis=1)).max() < 1e-14

# %% [markdown]
# ## 3. Sweeps of projected Gauss-Seidel (Section 2)

# %%
def sweeps(problem, limit):
    """The number of sweeps until the residual is below the tolerance."""
    def unfinished(state):
        lam, count = state
        return (problem.error(lam) > tolerance) & (count < limit)

    def sweep(state):
        lam, count = state
        return dm.gauss_seidel(problem, 1, lam), count + 1

    return jax.lax.while_loop(unfinished, sweep,
                              (jnp.zeros((problem.m, 3)), 0))[1]


ratios = jnp.array([1.0, 10.0, 100.0])
resting = jax.vmap(lambda r: stack(r, coulomb))(ratios)
needed = np.array(jax.jit(jax.vmap(lambda p: sweeps(p, 10000)))(resting))
print("sweeps for the mass ratios 1, 10, 100:", needed)
assert np.allclose(needed, [62, 311, 2778], rtol=0.02)
after = jax.jit(jax.vmap(lambda p: p.error(dm.gauss_seidel(p, 50))))(resting)
print("residual after 50 sweeps:", np.array(after), "m/s")
assert np.isclose(float(after[2]), 0.034, atol=5e-4)

# %% [markdown]
# For convex contact, every sweep lowers the convex function.

# %%
convex = stack(10.0, dm.RigidContact(0.0), speed=1.0)


def value(problem, lam):
    flat = lam.reshape(-1)
    offset = problem.J @ problem.v_free + problem.b
    A = problem.W + jnp.diag(jnp.tile(problem.G, problem.m))
    return 0.5 * flat @ A @ flat + flat @ offset.reshape(-1)


def follow(lam, _):
    lam = dm.gauss_seidel(convex, 1, lam)
    return lam, value(convex, lam)


values = np.array(jax.lax.scan(follow, jnp.zeros((9, 3)), None, 300)[1])
print("values after 1, 10, 100 and 300 sweeps:", values[[0, 9, 99, 299]])
assert values[0] < 0 and np.diff(values).max() < 1e-15

# %% [markdown]
# Starting from the impulses of the previous step helps when nothing changes.

# %%
@partial(jax.jit, static_argnums=0)
def with_memory(keep):
    bodies = scene(10.0)
    G, Ld = bodies.group, discretize(bodies)

    def advance(state, _):
        q, p, last = state
        problem = dm.contact_problem(G, Ld, none, contacts, coulomb, q, p, h,
                                     dm.NoForce(), 0.0, 6)
        lam = dm.gauss_seidel(problem, 50, last if keep else None)
        q, p, _ = dm.constrained_step(
            G, Ld, none, q, p + problem.rows.T @ lam.reshape(-1), h,
            iterations=6)
        return (q, p, lam), problem.error(lam)
    return jax.lax.scan(advance, (at_rest, jnp.zeros(12), jnp.zeros((9, 3))),
                        None, 100)[1]


cold, warm = float(with_memory(False)[-1]), float(with_memory(True)[-1])
print(f"residual after 100 steps with 50 sweeps each: {cold:.1e} m/s from "
      f"zero, {warm:.1e} m/s from the previous impulses")
assert np.isclose(cold, 0.018, atol=1e-3) and warm < 1e-7

# %% [markdown]
# With the whole space in place of the cone, the projection does nothing. The
# sweeps then correct the joints of a chain one after the other, as SHAKE
# does. SHAKE uses the inverse of the block W_ii, and the sweep the number
# 1 / rho_i in its place.

# %%
@dm.model
class Everything:
    """The cone of a joint: every impulse is admissible."""
    def project(self, x, mu):
        return x

    def slip(self, w):
        return jnp.zeros_like(w[..., 0])


def shake(problem, lam):
    """One pass that closes each joint exactly."""
    inverse = jnp.linalg.inv(jnp.einsum("mia,ab,mjb->mij", problem.J,
                                        problem.response, problem.J))

    def joint(state, i):
        lam, v = state
        d = -inverse[i] @ (problem.J[i] @ v + problem.b[i])
        return (lam.at[i].add(d),
                v + problem.response @ problem.J[i].T @ d), None
    return jax.lax.scan(joint, (lam, problem.velocity(lam)),
                        jnp.arange(problem.m))[0][0]


@jax.jit
def shake_passes(problem):
    def unsolved(state):
        return problem.error(state[0]) > tolerance
    start = jnp.zeros((problem.m, 3)), 0
    return jax.lax.while_loop(
        unsolved, lambda s: (shake(problem, s[0]), s[1] + 1), start)[1]


n = 8
chain_sweeps, chain_passes = {}, {}
for load in (0.5, 50.0):
    masses = jnp.full(n, 0.5).at[-1].set(load)
    rods, tree = dm.rod_chain(0.3 * jnp.ones(n), masses,
                              jnp.tile(jnp.array([0.0, 1.0, 0.0]), (n, 1)))
    q = tree(jnp.zeros(n))
    J = jnp.zeros((n, 3, 6 * n))
    for i in range(n):                  # joint i holds the top end of rod i
        top = q[1][i] + jnp.array([0.0, 0.0, 0.15])
        J = J.at[i].set(dm.contact_jacobian(q, i - 1 if i else dm.WORLD, i,
                                            top, jnp.array([0.0, 0.0, 1.0])))
    M = jax.hessian(rods, argnums=1)(q, jnp.zeros(6 * n))
    fall = jnp.tile(jnp.array([0.0, 0, 0, 0, 0, -g * h]), n)
    joints = dm.ContactProblem(jnp.linalg.inv(M), fall, J, jnp.zeros(3),
                               jnp.zeros((n, 3)), jnp.zeros(n), 0.0,
                               Everything())
    chain_sweeps[load] = int(jax.jit(partial(sweeps, limit=100000))(joints))
    chain_passes[load] = int(shake_passes(joints))
    print(f"chain of {n} rods, last rod {load} kg: "
          f"{chain_sweeps[load]} sweeps, {chain_passes[load]} passes of SHAKE")
assert np.isclose(chain_sweeps[0.5], 1794, rtol=0.01)
assert np.isclose(chain_sweeps[50.0], 46903, rtol=0.01)
assert np.isclose(chain_passes[0.5], 261, rtol=0.01)
assert np.isclose(chain_passes[50.0], 6858, rtol=0.01)

# %% [markdown]
# ## 4. Random landings
#
# A block of 1 kg arrives at the floor at about 1 m/s. One landing in five is
# flat; the others are tilted by about one degree. All blocks spin.

# %%
block = dm.Bodies(jnp.array([1.0]), dm.box_inertia(1.0, sides)[None])
floor, G, Ld = dm.BoxOnFloor(sides / 2, mu), block.group, discretize(block)
count = 1000
rng = np.random.default_rng(3)
tilt = rng.normal(size=(count, 3)) * [0.02, 0.02, 1.0]
tilt[:count // 5, :2] = 0.0
velocity = rng.normal(size=(count, 6)) * [1, 1, 1, 0.7, 0.7, 0.5]
velocity[:, 5] = -np.abs(velocity[:, 5]) - 0.5
lift = np.where(rng.uniform(size=count) < 0.5, 0.0,
                2e-3 * rng.uniform(size=count))
drops = jnp.array(tilt), jnp.array(velocity), jnp.array(lift)


@partial(jax.jit, static_argnums=2)
def landings(law, h, geometry=floor):
    def one(tilt, velocity, lift):
        R = dm.SO3().exp(tilt)[None]
        low = floor((R, jnp.zeros((1, 3)))).gap.min()
        q = R, jnp.array([[0.0, 0.0, 0.0]]).at[0, 2].set(lift - low)
        p = jnp.concatenate([block.inertia[0] @ velocity[:3], velocity[3:]])
        return dm.contact_problem(G, Ld, none, geometry, law, q, p, h,
                                  dm.NoForce(), 0.0, 6)
    return jax.vmap(one)(*drops)


def residuals(problems, solver):
    found = jax.jit(jax.vmap(lambda p: p.error(solver(p))))(problems)
    return np.nan_to_num(np.array(found), nan=np.inf)


# %% [markdown]
# ## 5. Newton's method needs a line search (Section 3)

# %%
def without_search(problem, iterations=20):
    """Newton's method that always takes the full step."""
    def error(z):
        v = problem.v_free + problem.response @ z
        lam = dm.impulse_of(problem, v)
        return z - problem.rows.T @ lam.reshape(-1)

    def iterate(z, _):
        return z - jnp.linalg.solve(jax.jacfwd(error)(z), error(z)), None
    z, _ = jax.lax.scan(iterate, jnp.zeros_like(problem.v_free), None,
                        length=iterations)
    return dm.impulse_of(problem, problem.v_free + problem.response @ z)


regular = landings(soft, h)
for iterations in (20, 50):
    failed = np.mean(residuals(regular, partial(
        without_search, iterations=iterations)) > tolerance)
    print(f"full steps, {iterations} iterations: {100 * failed:.1f} percent "
          "of the landings unsolved")
    assert np.isclose(failed, 0.133, atol=0.005)
runs = np.array(jax.jit(jax.vmap(lambda p: jnp.stack(
    [p.error(dm.newton(p, n)) for n in range(1, 15)])))(regular))
first = 1 + np.argmax(runs < tolerance, axis=1)
print(f"with line search: {np.median(first):.0f} iterations in the median, "
      f"at most {first.max()}; largest residual {runs[:, -1].max():.0e} m/s")
assert np.median(first) == 4 and first.max() == 11
assert runs[:, -1].max() < 1e-12

# %% [markdown]
# ## 6. The penalty of operator splitting (Section 4)

# %%
def first_below(problems, solve, counts):
    """The smallest entry of `counts` with a residual below the tolerance."""
    table = np.array(jax.jit(jax.vmap(lambda p: jnp.stack(
        [p.error(solve(p, n)) for n in counts])))(problems))
    return np.array(counts)[np.argmax(table < tolerance, axis=1)], table


counts = (60, 80, 100, 120, 140, 160, 180)
split, _ = first_below(resting, dm.admm, counts)
print("iterations with a balanced penalty, mass ratios 1, 10, 100:", split)
assert np.all(split == [60, 80, 120])

fixed = residuals(resting, partial(dm.admm, iterations=1000, every=10 ** 6))
print("residual after 1,000 iterations with a constant penalty:", fixed)
assert np.isclose(fixed[2], 3.9e-3, atol=2e-4)

# %% [markdown]
# ## 7. The interior-point method (Section 5)
#
# The iterations do not depend on the mass ratio. At a positive barrier
# parameter t, every contact satisfies lam . w_hat = t, and friction opposes
# sliding.

# %%
inner, _ = first_below(resting, dm.interior_point, tuple(range(12, 24)))
print("iterations for the mass ratios 1, 10, 100:", inner)
assert inner.max() == 18
t = 1e-4
sliding = stack(10.0, coulomb, speed=1.0)
lam = dm.interior_point(sliding, barrier=t)
s = sliding.slack(lam)
products = jnp.sum(lam * s, axis=1)
opposite = (mu * lam[:, 0, None] * s[:, 1:]
            + s[:, 0, None] / mu * lam[:, 1:])
print(f"lam . w_hat between {float(products.min()):.6e} and "
      f"{float(products.max()):.6e} J for t = {t}; friction and sliding are "
      f"opposite up to {float(jnp.abs(opposite).max()):.0e}")
assert jnp.allclose(products, t, rtol=1e-6)
assert jnp.abs(opposite).max() < 1e-9

# %% [markdown]
# ## 8. All solvers on all landings (Section 6)
#
# The table counts the landings, out of 1,000, whose residual stays above
# 1e-6 m/s, and gives the largest residual.

# %%
models = {"exact Coulomb": coulomb, "convex": dm.RigidContact(0.0),
          "spring and damper": dm.CompliantContact(1e5, 1e2, 1e4, 1.0),
          "regularized convex": soft}
solvers = {"Gauss-Seidel, 100": partial(dm.gauss_seidel, iterations=100),
           "Gauss-Seidel, 1000": partial(dm.gauss_seidel, iterations=1000),
           "splitting, 300": partial(dm.admm, iterations=300),
           "splitting, 1000": partial(dm.admm, iterations=1000),
           "interior point, 40": dm.interior_point,
           "Newton, 20": dm.newton}
sets = {name: landings(law, h) for name, law in models.items()}
unsolved = {}
print(f"{'':20s}" + "".join(f"{name:>20s}" for name in models))
for method, solver in solvers.items():
    row = ""
    for name, problems in sets.items():
        if method.startswith("Newton") and name != "regularized convex":
            row += f"{'-':>20s}"
            continue
        e = residuals(problems, solver)
        unsolved[method, name] = int(np.sum(e > tolerance))
        row += f"{unsolved[method, name]:9d} ({e.max():.1e})"
    print(f"{method:20s}" + row)

# %%
expected = {
    "Gauss-Seidel, 100": (133, 933, 928, 980),
    "Gauss-Seidel, 1000": (57, 786, 100, 97),
    "splitting, 300": (23, 752, 0, 0),
    "splitting, 1000": (1, 376, 0, 0),
    "interior point, 40": (5, 0, 0, 0)}
for method, row in expected.items():
    for name, number in zip(models, row):
        assert abs(unsolved[method, name] - number) <= 2 + 0.03 * number
assert unsolved["Newton, 20", "regularized convex"] == 0

# %% [markdown]
# The failures of the interior-point method disappear with a compliance that
# moves the block by less than a micrometre.

# %%
stiff = dm.CompliantContact(k=1e7, d=1e2, dt=1e6, beta=1.0)
e = residuals(landings(stiff, h), dm.interior_point)
hard = residuals(sets["exact Coulomb"], dm.interior_point)
print(f"exact Coulomb: {np.sum(hard > tolerance)} of {count} landings above "
      f"{tolerance} m/s, largest residual {hard.max():.1e} m/s")
print(f"with k = 1e7 N/m: {np.sum(e > tolerance)} landings, largest residual "
      f"{e.max():.0e} m/s, sag {1e6 * g / (4 * 1e7):.2f} micrometres")
assert np.sum(e > tolerance) == 0 and hard.max() < 2e-3

# %% [markdown]
# ## 9. Residuals per iteration
#
# The block slides at 1 m/s under the ball. The model is regularized convex
# contact, which all four solvers accept.

# %%
moving = jax.vmap(lambda r: stack(r, soft, 1.0))(jnp.array([1.0, 100.0]))


def sweep_history(problem):
    def sweep(lam, _):
        lam = dm.gauss_seidel(problem, 1, lam)
        return lam, problem.error(lam)
    return jax.lax.scan(sweep, jnp.zeros((9, 3)), None, 10000)[1]


grid = {"Newton": tuple(range(1, 11)), "interior point": tuple(range(2, 33, 2)),
        "splitting": tuple(range(10, 100, 10)) + tuple(range(100, 401, 25))}
history = {"Gauss-Seidel": (np.arange(1, 10001), np.array(
    jax.jit(jax.vmap(sweep_history))(moving)))}
for name, solve in (("Newton", dm.newton), ("interior point",
                    dm.interior_point), ("splitting", dm.admm)):
    history[name] = np.array(grid[name]), first_below(
        moving, solve, grid[name])[1]
reached = {}
for name, (its, e) in history.items():
    reached[name] = [int(its[np.argmax(row < tolerance)])
                     if (row < tolerance).any() else None for row in e]
    print(f"{name:15s} iterations until {tolerance} m/s: {reached[name]}")
assert reached["Newton"] == [3, 5]
assert reached["interior point"] == [20, 26]
assert reached["splitting"] == [60, 175]

assert abs(reached["Gauss-Seidel"][0] - 3662) < 50
assert reached["Gauss-Seidel"][1] is None

# %%
figure = go.Figure()
for name, (its, e) in history.items():
    figure.add_scatter(x=its, y=e[1], name=name)
figure.update_layout(xaxis_type="log", yaxis_type="log",
                     xaxis_title="iterations", yaxis_title="residual (m/s)",
                     title="Block sliding under a ball of 100 times its mass")
figure.show()
np.savez("tools/src/fig_chapter21.npz", **{
    name.replace(" ", "_").replace("-", "_") + suffix: data
    for name, pair in history.items()
    for suffix, data in zip(("_n", "_e"), pair)})

# %% [markdown]
# ## 10. A step that has no solution
#
# The double pendulum of Chapter 17 with h = 0.05 s fails in its 192nd step.
# The residual of the step equation reveals it. A line search does not help:
# it ends at a local minimum of the residual. Two steps of half the size
# succeed.

# %%
y_axis, down = jnp.array([0.0, 1.0, 0.0]), jnp.array([0.0, 0.0, -1.0])
points = dm.Bodies(jnp.ones(2), jnp.zeros((2, 3, 3)))
arms = dm.HingeTree(jnp.zeros((2, 3)), jnp.tile(-down, (2, 1)),
                    jnp.tile(y_axis, (2, 1)), (dm.WORLD, 0))
P, phi, Lp = points.group, arms.joints, discretize(points)
big = 0.05
qs, ps, lams = jax.jit(lambda: dm.constrained_rollout(
    P, Lp, phi, arms(jnp.array([2.0, 1.0])), jnp.zeros(12), big, 250,
    iterations=6))()
ends = [jax.tree.map(lambda a: a[s], qs) for s in (slice(0, -1),
                                                   slice(1, None))]
errors = np.array(jax.jit(jax.vmap(
    lambda q0, p0, q1, lam: dm.step_error(P, Lp, phi, q0, p0, q1, lam, big)))(
        ends[0], ps[:-1], ends[1], lams))
bad = int(np.argmax(~(errors < tolerance)))
print(f"largest residual of the steps before step {bad + 1}: "
      f"{errors[:bad].max():.0e}; of step {bad + 1}: {errors[bad]:.2f} N s")
assert bad + 1 == 192 and errors[:bad].max() < 1e-12
assert np.isclose(errors[bad], 1.1, atol=0.05)
qk, pk = jax.tree.map(lambda a: a[bad], qs), ps[bad]


def equations(x):
    q1 = P.compose(qk, P.exp(x[:12]))
    J = dm.constraint_jacobian(P, phi, qk)
    return jnp.concatenate([pk + dm.group_D1(P, Lp, qk, q1, big)
                            + J.T @ x[12:], phi(q1)])


@jax.jit
def searched(x):
    """Newton's method on the step equation with a backtracking search."""
    def iterate(x, _):
        r = equations(x)
        step = -jnp.linalg.solve(jax.jacfwd(equations)(x), r)
        sizes = 0.5 ** jnp.arange(30)
        norms = jax.vmap(lambda a: jnp.linalg.norm(equations(x + a * step)))(
            sizes)
        good = norms < (1.0 - 1e-4 * sizes) * jnp.linalg.norm(r)
        a = jnp.where(good.any(), sizes[jnp.argmax(good)], 0.0)
        return x + a * step, jnp.linalg.norm(r)
    return jax.lax.scan(iterate, x, None, 60)[1]


norms = np.array(searched(jnp.zeros(12 + phi.dim)))
print(f"with a line search, the residual stops at {norms[-1]:.3f} N s")
assert np.isclose(norms[-1], 0.092, atol=2e-3) and norms.min() > 0.09
q, p, worst_half = qk, pk, 0.0
for _ in range(2):
    q1, p1, lam = dm.constrained_step(P, Lp, phi, q, p, big / 2,
                                      iterations=8)
    worst_half = max(worst_half, float(dm.step_error(
        P, Lp, phi, q, p, q1, lam, big / 2)))
    q, p = q1, p1
print(f"two steps of half the size: residual {worst_half:.0e}")
assert worst_half < 1e-10
