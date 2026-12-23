# %% [markdown]
# # Chapter 19 examples: the contact problem of one time step
#
# This notebook checks the statements of
# [Chapter 19](https://thduynguyen.github.io/discrete-mechanics-book/chapter19):
# how contacts couple, which properties of the step are exact, when the
# contact problem has a solution, and how it dissipates energy.

# %%
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

g = 9.81

# %% [markdown]
# ## 1. A block that lands on four corners
#
# A block of 1 kg with sides 0.2 m, 0.2 m and 0.1 m falls flat on a floor.

# %%
sides, m, mu = jnp.array([0.2, 0.2, 0.1]), 1.0, 0.5
block = dm.Bodies(jnp.array([m]), dm.box_inertia(m, sides)[None])
G, floor = block.group, dm.BoxOnFloor(sides / 2, mu)
Ld = dm.GroupDiscretized(block, dm.Exponential(G))
solver = partial(dm.gauss_seidel, iterations=300)


def at_height(z):
    return jnp.eye(3)[None], jnp.array([[0.0, 0.0, z]])


def problem_at(q, p, h, law, geometry=floor):
    return dm.contact_problem(G, Ld, dm.Unconstrained(), geometry, law, q, p,
                              h, dm.NoForce(), 0.0, 6)


h = 0.01
q0, p0 = at_height(0.05), jnp.array([0.0, 0, 0, 0, 0, -1.0])
problem = problem_at(q0, p0, h, dm.RigidContact())
low = [i for i in range(8) if problem.b[i, 0] < 1e-9]
normal = np.array(problem.W)[::3, ::3][np.ix_(low, low)]
print("normal part of W for the four lower corners, in 1/kg:")
print(np.round(normal, 3))
opposite = normal[0, 3] / normal[0, 0]
beside = normal[0, 1] / normal[0, 0]
print(f"after corner 1 is stopped, its neighbours move down at "
      f"{1 - beside:.3f} and the opposite corner at {1 - opposite:.3f} times "
      "the speed of impact")
assert np.isclose(normal[0, 0], 5.8, atol=1e-2)
assert np.isclose(normal[0, 3], -3.8, atol=1e-2)
assert np.isclose(1 - beside, 0.828, atol=1e-3)
assert np.isclose(1 - opposite, 1.655, atol=1e-3)

# One pass over the corners, each stopped in turn, is not a solution.
lam, speed = np.zeros(4), -np.ones(4)
for i in range(4):
    push = max(-speed[i], 0.0) / normal[i, i]
    lam[i] += push
    speed = speed + normal[:, i] * push
print("normal velocities after one pass over the corners:",
      np.round(speed, 3), "m/s")
assert np.allclose(speed, [-0.457, -0.677, 0.220, 0.0], atol=1e-3)

# %% [markdown]
# The solution of the coupled problem stops all four corners. Half of the
# impulse of gravity acts before the contact impulse, and half after it.

# %%
lam = solver(problem)
w = problem.J @ problem.velocity(lam)
print("normal velocities of the solution:",
      np.round(np.array(w[jnp.array(low), 0]), 12))
print(f"residual {float(problem.error(lam)):.1e} m/s, "
      f"sum of the normal impulses {float(lam[:, 0].sum()):.4f} N s")
assert float(problem.error(lam)) < 1e-10
assert np.isclose(float(lam[:, 0].sum()), m * (1.0 + h * g / 2), atol=1e-9)

# %% [markdown]
# ## 2. The offset lets an open contact close
#
# A contact with an open gap receives an impulse only if the gap would
# otherwise close within the step.

# %%
rows = []
for gap in (0.02, 0.012, 0.008, 0.0):
    q = at_height(0.05 + gap)
    q1, p1, lam, error = dm.contact_step(G, Ld, floor, dm.RigidContact(),
                                         solver, q, p0, h)
    assert error < 1e-9
    rows.append((gap, float(lam[:, 0].sum()), float(q1[1][0, 2]) - 0.05))
    print(f"gap {gap:.3f} m: normal impulse {rows[-1][1]:.4f} N s, "
          f"gap after the step {rows[-1][2]:+.6f} m")
assert rows[0][1] == 0.0 and rows[1][1] == 0.0
assert rows[2][1] > 0.0 and all(abs(r[2]) < 1e-9 for r in rows[2:])

# %% [markdown]
# ## 3. The momentum balance is exact for any impulse
#
# The step solves the momentum balance with the impulses as known numbers, so
# a wrong impulse violates the contact law and not the balance. A tilted block
# hits the floor with one corner while the others are close.

# %%
key = jax.random.key(0)
R = dm.SO3().exp(jnp.array([0.02, 0.015, 0.4]))[None]
lowest = float(floor((R, jnp.zeros((1, 3)))).gap.min())
q = R, jnp.array([[0.0, 0.0, -lowest + 5e-4]])
p = jnp.array([0.002, -0.004, 0.001, 0.4, 0.2, -1.5])
wrong = partial(dm.gauss_seidel, iterations=1)
found = {}
for name, method in (("converged", partial(dm.admm, iterations=3000)),
                     ("300 sweeps", solver), ("one sweep", wrong)):
    q1, p1, lam, error = dm.contact_step(
        G, Ld, floor, dm.RigidContact(), method, q, p, h, iterations=8)
    J = floor(q).J.reshape(-1, 6)
    balance = (p + J.T @ lam.reshape(-1)
               + dm.group_D1(G, Ld, q, q1, h))
    found[name] = float(jnp.abs(balance).max()), float(error)
    print(f"{name}: momentum balance {found[name][0]:.1e} N s, "
          f"contact law {error:.1e} m/s, "
          f"{int(jnp.sum(lam[:, 0] > 1e-12))} corners pushed")
assert max(f[0] for f in found.values()) < 1e-14
assert found["converged"][1] < 1e-9
assert np.isclose(found["one sweep"][1], 0.60, atol=0.01)
assert 1e-4 < found["300 sweeps"][1] < 1e-3

# %% [markdown]
# ## 4. Existence of a solution
#
# With compliance, the contact problem has a solution for every free velocity
# and for both values of beta. The impulses stay inside the bound of the
# proof. Two methods run on each problem, and the smaller residual counts.

# %%
def random_problems(count, m, d, Gamma, beta, seed, closed=False):
    """A batch of contact problems with random masses, contacts and gaps."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(count, d, d))
    gap = rng.normal(size=(count, m, 3)) * [1, 0, 0]
    return dm.ContactProblem(
        jnp.array(np.linalg.inv(A @ A.transpose(0, 2, 1) + np.eye(d))),
        jnp.array(rng.normal(size=(count, d))),
        jnp.array(rng.normal(size=(count, m, 3, d))),
        jnp.full((count, 3), Gamma), jnp.array(np.abs(gap) if closed else gap),
        jnp.array(rng.uniform(0.1, 1.5, size=(count, m))),
        jnp.full(count, beta))


@jax.jit
@jax.vmap
def solve(problem):
    first = dm.interior_point(problem)
    second = dm.admm(problem, 3000)
    errors = jnp.array([problem.error(first), problem.error(second)])
    lam = jnp.where(errors[0] <= errors[1], first, second)
    A = problem.W + jnp.diag(jnp.tile(problem.G, problem.m))
    r = problem.J @ problem.v_free + problem.b
    bound = 2.0 * jnp.linalg.norm(r) / jnp.linalg.eigvalsh(A)[0]
    return lam, jnp.min(errors), jnp.linalg.norm(lam) / bound


count, Gamma = 500, 1e-2
for beta in (0.0, 1.0):
    lam, errors, share = solve(random_problems(count, 3, 6, Gamma, beta, 0))
    print(f"beta = {beta}: largest residual of {count} problems "
          f"{float(errors.max()):.1e} m/s, impulse at most "
          f"{float(share.max()):.2f} of the bound")
    assert float(errors.max()) < 1e-8 and float(share.max()) <= 1.0

# %% [markdown]
# The velocity is unique for beta = 0, and the impulses are not: a block on
# four corners has more impulses than equations.

# %%
# At rest, half of the impulse of gravity is in the momentum of each step.
q, p = at_height(0.05), jnp.array([0.0, 0, 0, 0, 0, -m * g * h / 2])
problem = problem_at(q, p, h, dm.RigidContact(beta=0.0))
first = solver(problem)
second = dm.gauss_seidel(problem, 2000, start=jnp.zeros((8, 3)).at[
    jnp.array(low), 0].set(jnp.array([0.05, 0.0, 0.0, 0.05])))
print("normal impulses / h of two solutions, in N:")
print(np.round(np.array(first[jnp.array(low), 0]) / h, 3))
print(np.round(np.array(second[jnp.array(low), 0]) / h, 3))
print("difference of the velocities:", float(jnp.abs(
    problem.velocity(first) - problem.velocity(second)).max()))
rank = np.linalg.matrix_rank(np.array(problem.W)[np.ix_(
    [3 * i + k for i in low for k in range(3)],
    [3 * i + k for i in low for k in range(3)])], tol=1e-9)
print("rank of W for the 12 impulses of the lower corners:", rank)
assert max(float(problem.error(first)), float(problem.error(second))) < 1e-9
assert np.allclose(first[jnp.array(low), 0] / h, m * g / 4)
assert np.allclose(second[jnp.array(low), 0] / h,
                   m * g * np.array([0.5, 0, 0, 0.5]), atol=1e-6)
assert float(jnp.abs(problem.velocity(first)
                     - problem.velocity(second)).max()) < 1e-10
assert rank == 6

# %% [markdown]
# With beta = 1, two solutions can have different velocities. The contact of
# this example moves apart at 0.1 m/s and slides at 1 m/s, and its W couples
# the normal and the tangent. With mu = 1.5, it can separate or jam.

# %%
W2 = jnp.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 1.0]])
free = jnp.array([0.1, 1.0, 0.0])
for beta in (1.0, 0.0):
    jam = dm.ContactProblem(W2, free, jnp.eye(3)[None], jnp.zeros(3),
                            jnp.zeros((1, 3)), jnp.array([1.5]), beta)
    apart, stuck = jnp.zeros((1, 3)), -jnp.linalg.solve(W2, free)[None]
    print(f"beta = {beta}: residual of separation "
          f"{float(jam.error(apart)):.1e} m/s, of sticking "
          f"{float(jam.error(stuck)):.1e} m/s; impulse "
          f"{np.round(np.array(stuck[0]), 3)} N s")
    assert (float(jam.error(apart)) < 1e-12) == (beta == 1.0)
    assert float(jam.error(stuck)) < 1e-12

# A small compliance leaves both solutions of Coulomb's law.
soft = dm.ContactProblem(W2, free, jnp.eye(3)[None], 0.01 * jnp.ones(3),
                         jnp.zeros((1, 3)), jnp.array([1.5]), 1.0)
stuck = -jnp.linalg.solve(W2 + 0.01 * jnp.eye(3), free)[None]
assert float(soft.error(jnp.zeros((1, 3)))) < 1e-12
assert float(soft.error(stuck)) < 1e-12
print("with a compliance of 0.01/kg, separation and sticking both remain")

# %% [markdown]
# A spring of 10^5 N/m at each of the four corners yields by 0.025 mm under
# the weight of the block.

# %%
k = 1e5
soft = dm.CompliantContact(k=k, d=0.0, dt=1e4, beta=0.0)
q, p = at_height(0.05), jnp.array([0.0, 0, 0, 0, 0, -m * g * h / 2])
qs, ps, lams, errors = jax.jit(lambda: dm.contact_rollout(
    G, Ld, floor, soft, dm.newton, q, p, h, 60))()
assert float(errors.max()) < 1e-9
sag = 0.05 - float(qs[1][-1, 0, 2])
print(f"penetration at rest {1e3 * sag:.4f} mm, "
      f"m g / (4 k) = {1e3 * m * g / (4 * k):.4f} mm")
assert np.isclose(sag, m * g / (4 * k), rtol=1e-3)

# %% [markdown]
# ## 5. Contacts add no energy in the contact problem
#
# The gaps of these problems are not negative. The kinetic energy of the step
# velocity minus that of the free velocity is minus the friction loss, minus
# the terms of the compliance and of the gap, and minus half of lam . W lam.

# %%
@jax.jit
@jax.vmap
def energies(problem, lam):
    M = jnp.linalg.inv(problem.response)
    v, free = problem.velocity(lam), problem.v_free
    w = problem.J @ v + problem.G * lam + problem.b
    gain = 0.5 * v @ M @ v - 0.5 * free @ M @ free
    friction = jnp.sum(problem.mu * lam[:, 0]
                       * jnp.linalg.norm(w[:, 1:], axis=-1))
    offsets = jnp.sum(lam * (problem.G * lam + problem.b))
    flat = lam.reshape(-1)
    return gain, -friction - offsets - 0.5 * flat @ problem.W @ flat


problems = random_problems(count, 3, 6, Gamma, 1.0, 1, closed=True)
lam, errors, _ = solve(problems)
gain, formula = energies(problems, lam)
print(f"largest residual {float(errors.max()):.1e} m/s, "
      f"largest change of the kinetic energy {float(gain.max()):.1e} J")
assert float(errors.max()) < 1e-8
assert np.allclose(gain, formula, atol=1e-7) and float(gain.max()) < 1e-12

# %% [markdown]
# ## 6. The error of the linear gap
#
# The contact problem predicts the gap at the end of the step from the
# Jacobian at the start. 200 blocks with random orientations touch the floor
# with one corner and move with random velocities. The gaps of the corners
# that received an impulse should be zero after the step.

# %%
rng = np.random.default_rng(0)
turns = jnp.array(rng.normal(size=(200, 3)) * [0.1, 0.1, 1.0])
speeds = jnp.array(rng.normal(size=(200, 6)) * [5, 5, 5, 1, 1, 1])


def landing(turn, speed, h):
    R = dm.SO3().exp(turn)[None]
    low = floor((R, jnp.zeros((1, 3)))).gap.min()
    q = R, jnp.array([[0.0, 0.0, 1.0]]) * -low
    p = jnp.concatenate([block.inertia[0] @ speed[:3], m * speed[3:]])
    problem = problem_at(q, p, h, dm.RigidContact())
    lam = dm.interior_point(problem)
    q1, _, _ = dm.constrained_step(G, Ld, dm.Unconstrained(), q,
                                   p + problem.rows.T @ lam.reshape(-1), h)
    gap = jnp.where(lam[:, 0] > 1e-9, floor(q1).gap, 0.0)
    M = jax.scipy.linalg.block_diag(block.inertia[0], m * jnp.eye(3))
    change = jnp.abs(problem.response @ M - jnp.eye(6)).max()
    return gap, problem.error(lam), change


landings = jax.jit(jax.vmap(landing, in_axes=(0, 0, None)))
size = {}
for h in (0.02, 0.01, 0.005):
    gap, errors, change = landings(turns, speeds, h)
    worst = 1e3 * jnp.max(jnp.abs(gap), axis=1)          # of each block, mm
    size[h] = float(jnp.sqrt(jnp.mean(worst ** 2)))
    print(f"h = {h}: gap after the step {size[h]:.3f} mm (root mean square), "
          f"at most {float(worst.max()):.2f} mm; "
          f"residual {float(errors.max()):.0e} m/s, response minus M^-1 "
          f"{float(change.max()):.3f}")
    assert float(errors.max()) < 1e-8
    if h == 0.01:
        assert np.isclose(float(change.max()), 0.022, atol=1e-3)
assert np.isclose(size[0.01], 0.193, atol=2e-3)
assert 3.3 < size[0.02] / size[0.01] < 4.5
assert 3.3 < size[0.01] / size[0.005] < 4.5
