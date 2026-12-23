# %% [markdown]
# # Chapter 22 examples: contact in code
#
# This notebook tests the classes of
# [Chapter 22](https://thduynguyen.github.io/discrete-mechanics-book/chapter22):
# the contact geometry, the cones, the contact laws, and the time step that
# combines them.

# %%
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

g, h = 9.81, 0.01
up = jnp.array([0.0, 0.0, 1.0])

# %% [markdown]
# ## 1. The smallest geometry: a point above a floor (Section 2)

# %%
@dm.model
class PointOnFloor:
    """A point mass above the plane z = 0."""
    mu: float = 0.5

    def __call__(self, q):
        J = dm.contact_frame(jnp.array([0.0, 0.0, 1.0]))[None]
        return dm.Contacts(q[2:], J, self.mu * jnp.ones(1))


contacts = PointOnFloor()(jnp.array([0.3, 0.1, 0.02]))
print("gap", contacts.gap, "m; shape of the Jacobian", contacts.J.shape)
print(contacts.J[0])
assert contacts.J.shape == (1, 3, 3) and contacts.gap.shape == (1,)

# %% [markdown]
# Every class satisfies its protocol.

# %%
sides, mu = jnp.array([0.2, 0.2, 0.1]), 0.5
floor = dm.BoxOnFloor(sides / 2, mu)
balls = dm.SpheresOnBox(sides / 2, 0.05, mu, 0, (1, 2))
both = dm.Together((floor, balls))
for geometry in (PointOnFloor(), floor, balls, both):
    assert isinstance(geometry, dm.ContactGeometry)
for cone in (dm.FrictionCone(), dm.FrictionPyramid(), dm.Frictionless()):
    assert isinstance(cone, dm.Cone)
for law in (dm.RigidContact(), dm.BouncingContact(), dm.CompliantContact()):
    assert isinstance(law, dm.ContactLaw)
for solver in (dm.gauss_seidel, dm.newton, dm.admm, dm.interior_point,
               partial(dm.interior_point, iterations=20)):
    assert isinstance(solver, dm.ContactSolver)

# %% [markdown]
# ## 2. Tests of the geometry (Sections 2 and 7)
#
# The normal row of the Jacobian is the derivative of the gap. The other rows
# belong to the relative velocity of the two bodies at the contact point,
# which is the Jacobian of a ball joint at this point.

# %%
rng = np.random.default_rng(0)
G = dm.Power(dm.body_group(), 3)
worst_gap = worst_joint = 0.0
cases = set()                   # number of box sides that clip the centre
for trial in range(50):
    R = jax.vmap(dm.SO3().exp)(jnp.array(rng.normal(size=(3, 3))))
    x = jnp.array(rng.normal(size=(3, 3))) * (0.25 if trial % 2 else 0.05)
    q = R, x
    contacts = both(q)
    slope = jax.jacfwd(lambda e: both(G.compose(q, G.exp(e))).gap)(
        jnp.zeros(18))
    worst_gap = max(worst_gap, float(jnp.abs(slope - contacts.J[:, 0]).max()))
    centers = (x[1:] - x[0]) @ R[0]
    cases |= set(np.array(jnp.sum(jnp.abs(centers) > sides / 2, axis=1)))
    point, normal = jnp.array(rng.normal(size=(2, 3)))
    normal = normal / jnp.linalg.norm(normal)
    ball = dm.Joints((dm.BallJoint(R[0].T @ (point - x[0]),
                                   R[1].T @ (point - x[1])),), ((0, 1),))
    joint = dm.contact_frame(normal) @ dm.constraint_jacobian(G, ball, q)
    direct = dm.contact_jacobian(q, 0, 1, point, normal)
    worst_joint = max(worst_joint, float(jnp.abs(joint - direct).max()))
print(f"normal rows and derivative of the gap differ by {worst_gap:.0e}, "
      f"all rows and the ball joint by {worst_joint:.0e}")
print("sides that clip the centre of a sphere (0 inside, 1 face, 2 edge, "
      "3 corner):", sorted(int(c) for c in cases))
assert worst_gap < 1e-13 and worst_joint < 1e-13 and len(cases) == 4

# Four corners overestimate the friction torque about the normal of a square
# face: compare their distance from the centre with the mean distance.
line = (np.arange(1000) + 0.5) / 1000 - 0.5
mean = np.hypot(*np.meshgrid(line, line)).mean()
print(f"friction torque of the corners over that of uniform pressure: "
      f"{np.sqrt(0.5) / mean:.3f}")
assert np.isclose(np.sqrt(0.5) / mean, 1.85, atol=5e-3)

# %% [markdown]
# ## 3. Tests of the cones (Sections 3 and 7)
#
# The nearest point y of x satisfies y in K, y - x in K*, y . (y - x) = 0.
# The dual cone is w_n >= mu slip(w) for the first two cones, and w_n >= 0
# without friction. A tenth of the contacts have mu = 0, and a tenth of the
# points lie on the normal.

# %%
x = rng.normal(size=(20000, 3))
x[::10, 1:] = 0.0
mus = rng.uniform(0.1, 1.5, size=20000)
mus[:2000] = 0.0
x, mus = jnp.array(x), jnp.array(mus)
for cone in (dm.FrictionCone(), dm.FrictionPyramid(), dm.Frictionless()):
    y = cone.project(x, mus)
    d = y - x
    again = float(jnp.abs(cone.project(y, mus) - y).max())
    dual = float(jnp.min(d[:, 0] - mus * cone.slip(d)))
    product = float(jnp.abs(jnp.sum(y * d, axis=1)).max())
    print(f"{type(cone).__name__:16s} projecting twice changes {again:.0e}, "
          f"margin to the dual cone {dual:.0e}, product {product:.0e}")
    assert again < 1e-14 and dual > -1e-14 and product < 1e-14
    assert float(y[:, 0].min()) >= 0.0

# %% [markdown]
# ## 4. Tests of the step (Sections 6 and 7)
#
# Two bodies collide in free space. The contact impulses are opposite, so the
# total momentum and the total angular momentum do not change.

# %%
radius = 0.05
masses = jnp.array([1.0, 0.7])
bodies = dm.Bodies(masses, jnp.stack([
    dm.box_inertia(1.0, sides), 0.4 * 0.7 * radius ** 2 * jnp.eye(3)]), 0.0)
G2, psi2 = bodies.group, dm.Exponential(bodies.group)
Ld2 = dm.GroupDiscretized(bodies, psi2)
pair = dm.SpheresOnBox(sides / 2, radius, mu, 0, (1,))


def totals(q, p):
    """Linear and angular momentum of all bodies in the world frame."""
    R, x = q
    P = p.reshape(2, 6)
    spin = jnp.einsum("bij,bj->i", R, P[:, :3])
    return jnp.concatenate([P[:, 3:].sum(0), spin + jnp.cross(
        x, P[:, 3:]).sum(0)])


collide = jax.jit(partial(dm.contact_step, G2, Ld2, pair, dm.RigidContact(),
                          dm.interior_point))
change = 0.0
for _ in range(50):
    R = jax.vmap(dm.SO3().exp)(jnp.array(rng.normal(size=(2, 3))))
    offset = jnp.array(rng.uniform(-0.05, 0.05, size=2))
    x = jnp.stack([jnp.zeros(3), R[0] @ jnp.array([*offset, 0.101])])
    p = jnp.array(rng.normal(size=12)) * jnp.repeat(
        jnp.array([0.005, 0.3, 0.0005, 0.3]), 3)
    p = p.at[9:].add(-1.0 * R[0][:, 2])
    q1, p1, lam, error = collide((R, x), p, h)
    assert lam[0, 0] > 0.1 and error < 1e-9
    change = max(change, float(jnp.abs(totals(q1, p1)
                                       - totals((R, x), p)).max()))
print(f"largest change of a total momentum in 50 collisions: {change:.0e}")
assert change < 1e-14

# %% [markdown]
# Without contact, the step equals the step of Part II.

# %%
block = dm.Bodies(jnp.array([1.0]), dm.box_inertia(1.0, sides)[None])
G1, psi1 = block.group, dm.Exponential(block.group)
Ld1 = dm.GroupDiscretized(block, psi1)
q = dm.SO3().exp(jnp.array([0.3, -0.2, 0.5]))[None], jnp.array([[0, 0, 1.0]])
p = jnp.array([0.01, 0.02, -0.01, 0.5, 0.2, 1.0])
high = dm.contact_step(G1, Ld1, floor, dm.RigidContact(), dm.interior_point,
                       q, p, h)
plain = dm.group_step(G1, Ld1, q, p, h)
apart = max(float(jnp.abs(a - b).max()) for a, b in zip(
    (*high[0], high[1]), (*plain[0], plain[1])))
print(f"contact step and step of Part II differ by {apart:.0e} in the air; "
      f"largest impulse {float(jnp.abs(high[2]).max()):.0e} N s")
assert apart < 1e-14

# %% [markdown]
# A rod on a hinge falls onto the floor. The response has rank one, and three
# solvers find the same impulses.

# %%
y_axis = jnp.array([0.0, 1.0, 0.0])
rod, _ = dm.rod_chain([0.5], [2.0], y_axis[None])
tip = dm.BoxOnFloor(jnp.array([0.025, 0.025, 0.25]), mu, 0)
post = dm.Joints((dm.Hinge(jnp.array([0, 0, 0.1]), jnp.array([0, 0, 0.25]),
                           y_axis),), ((dm.WORLD, 0),))
Gr, Lr = rod.group, dm.GroupDiscretized(rod, dm.Exponential(rod.group))
turned = dm.SO3().exp(1.4197 * y_axis)      # the lower corners touch
qr = turned[None], (jnp.array([0.0, 0.0, 0.1])
                    - turned @ jnp.array([0.0, 0.0, 0.25]))[None]
law = dm.CompliantContact(k=1e5, d=1e2, dt=1e4, beta=0.0)
print("gaps of the rod's corners (mm):",
      np.round(1e3 * np.array(tip(qr).gap), 2))
assert jnp.abs(post(qr)).max() < 1e-15
pr = dm.project_momentum(Gr, rod, post, qr, jnp.array(
    [0.0, -0.3, 0.0, 0.0, 0.0, 0.0]))
problem = dm.contact_problem(Gr, Lr, post, tip, law, qr, pr, h, dm.NoForce(),
                             0.0, 8)
rank = int(jnp.linalg.matrix_rank(problem.response, rtol=1e-9))
answers = [solver(problem) for solver in (
    dm.newton, dm.interior_point, partial(dm.admm, iterations=2000))]
speeds = [problem.velocity(lam) for lam in answers]
spread = max(float(jnp.abs(v - speeds[0]).max()) for v in speeds)
print(f"rank of the response {rank}, normal impulse "
      f"{float(answers[0][:, 0].sum()):.4f} N s, residuals "
      f"{[f'{float(problem.error(lam)):.0e}' for lam in answers]}, "
      f"velocities differ by {spread:.0e}")
assert rank == 1 and spread < 1e-8 and answers[0][:, 0].sum() > 0.1
eigenvalues = jnp.linalg.eigvalsh(problem.response)
assert eigenvalues.min() > -1e-14 * eigenvalues.max()

# %% [markdown]
# ## 5. Every valid pair of model and solver (Sections 4 and 5)
#
# The seven models of Chapter 20 and the four solvers of Chapter 21 meet in
# one step of a slightly tilted block that hits the floor.

# %%
barrier = 1e-6
laws = {"exact Coulomb": dm.RigidContact(),
        "pyramid": dm.RigidContact(cone=dm.FrictionPyramid()),
        "convex": dm.RigidContact(beta=0.0),
        "spring and damper": dm.CompliantContact(beta=1.0),
        "regularized convex": dm.CompliantContact(),
        "restitution": dm.BouncingContact(0.8),
        "barrier": dm.RigidContact()}
solvers = {"gauss_seidel": partial(dm.gauss_seidel, iterations=3000),
           "newton": dm.newton, "admm": partial(dm.admm, iterations=3000),
           "interior_point": dm.interior_point}


def valid(law, solver):
    if law == "barrier":
        return solver == "interior_point"
    if solver == "newton":
        return law == "regularized convex"
    return solver != "interior_point" or law != "pyramid"


tilted = dm.SO3().exp(jnp.array([0.004, 0.003, 0.4]))[None], jnp.array(
    [[0.0, 0.0, 0.0502]])
hit = jnp.array([0.001, -0.002, 0.001, 0.4, 0.2, -0.8])
pairs, largest = 0, 0.0
for law_name, law in laws.items():
    for solver_name, solver in solvers.items():
        if not valid(law_name, solver_name):
            continue
        if law_name == "barrier":
            solver = partial(solver, barrier=barrier)
        q1, p1, lam, error = jax.jit(partial(
            dm.contact_step, G1, Ld1, floor, law, solver))(tilted, hit, h)
        pairs += 1
        if law_name != "barrier":
            largest = max(largest, float(error))
print(f"{pairs} pairs of a contact model and a solver, largest residual "
      f"{largest:.0e} m/s")
assert pairs == 19 and largest < 1e-4

# %% [markdown]
# The interior-point method refuses a pyramid. Newton's method cannot check
# the values of beta and Gamma, so its residual reveals a wrong use.

# %%
problem = {name: dm.contact_problem(
    G1, Ld1, dm.Unconstrained(), floor, laws[name], tilted, hit, h,
    dm.NoForce(), 0.0, 6) for name in laws}
try:
    dm.interior_point(problem["pyramid"])
    raise AssertionError("a pyramid was accepted")
except TypeError as message:
    print("interior_point:", message)
for name in ("regularized convex", "spring and damper", "exact Coulomb"):
    error = float(problem[name].error(dm.newton(problem[name])))
    print(f"newton on {name}: residual {error:.1e} m/s")
    assert (error < 1e-9) == (name == "regularized convex")
    assert name != "spring and damper" or np.isclose(error, 0.015, atol=5e-4)
    assert name != "exact Coulomb" or np.isnan(error)

# %% [markdown]
# ## 6. The initial momentum of a sliding block (Section 6)
#
# The momentum p_k does not contain the impulse at q_k. A block that slides
# at 1 m/s at time zero starts with p_0 = M v_0.

# %%
def stopping(p_z, h, steps):
    start = jnp.eye(3)[None], jnp.array([[0.0, 0.0, 0.05]])
    qs, _, _, errors = dm.contact_rollout(
        G1, Ld1, floor, dm.RigidContact(), dm.interior_point, start,
        jnp.array([0, 0, 0, 1.0, 0, p_z]), h, steps)
    return qs[1][-1, 0, 0], errors.max()


exact = 1 / (2 * mu * g)
for name, p_z in (("p_z = 0", 0.0), ("p_z = -m g h / 2", -g * h / 2)):
    distance, error = map(float, jax.jit(partial(stopping, p_z, h, 40))())
    print(f"{name:17s}: stops after {distance:.4f} m, exact {exact:.4f} m")
    assert error < 1e-9
    assert np.isclose(distance, 0.1019 if p_z == 0 else 0.0970, atol=6e-5)

# %% [markdown]
# ## 7. Derivatives of a step with contact (Section 7)
#
# With the barrier model, the end of the step is a smooth function of its
# start. Automatic differentiation through the solver agrees with central
# differences.

# %%
smooth = partial(dm.interior_point, barrier=1e-4)
near = jnp.eye(3)[None], jnp.array([[0.0, 0.0, 0.051]])


def after(p):
    q1, p1, _, _ = dm.contact_step(G1, Ld1, floor, dm.RigidContact(), smooth,
                                   near, p, h)
    return jnp.concatenate([q1[1][0], p1])


p = jnp.array([0.001, 0.002, 0.0005, 0.3, 0.1, -0.2])
D = jax.jit(jax.jacfwd(after))(p)
step = 1e-5
run = jax.jit(jax.vmap(after))
probes = jnp.concatenate([p + step * jnp.eye(6), p - step * jnp.eye(6)])
values = run(probes)
numeric = ((values[:6] - values[6:]) / (2 * step)).T
print(f"largest entry of the derivative {float(jnp.abs(D).max()):.3f}, "
      f"largest difference {float(jnp.abs(D - numeric).max()):.0e}")
assert jnp.abs(D - numeric).max() < 1e-6 * jnp.abs(D).max()

# %% [markdown]
# ## 8. Time of one step (Section 7)

# %%
def best_time(f, *args, repeats=200):
    f(*args)
    times = []
    for _ in range(repeats):
        begin = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - begin)
    return min(times)


soft = dm.CompliantContact(beta=0.0)
q = dm.SO3().exp(jnp.array([0.004, 0.003, 0.4]))[None], jnp.array(
    [[0.0, 0.0, 0.0505]])
p = jnp.array([0.001, -0.002, 0.001, 0.4, 0.2, -0.8])
timing = {}
for name, solver in (
        ("no contact", None),
        ("Gauss-Seidel, 100", partial(dm.gauss_seidel, iterations=100)),
        ("Newton, 20", dm.newton),
        ("splitting, 300", partial(dm.admm, iterations=300)),
        ("interior point, 40", dm.interior_point)):
    if solver is None:
        f = jax.jit(lambda q, p: dm.group_step(G1, Ld1, q, p, h,
                                               iterations=6))
    else:
        f = jax.jit(lambda q, p, solver=solver: dm.contact_step(
            G1, Ld1, floor, soft, solver, q, p, h, iterations=6))
    begin = time.perf_counter()
    jax.block_until_ready(f(q, p))
    compile_time = time.perf_counter() - begin
    timing[name] = best_time(f, q, p)
    print(f"{name:20s} {1e6 * timing[name]:7.0f} microseconds, compiled in "
          f"{compile_time:.1f} s")
assert timing["interior point, 40"] > 1.5 * timing["Gauss-Seidel, 100"]
assert timing["Gauss-Seidel, 100"] > timing["no contact"]
