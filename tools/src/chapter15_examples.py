# %% [markdown]
# # Chapter 15 examples: joint coordinates without multipliers
#
# This notebook checks the statements of
# [Chapter 15](https://thduynguyen.github.io/discrete-mechanics-book/chapter15):
# the step in joint coordinates and the constrained step in body poses
# produce the same motion, and each variant of the reduced step follows from
# one choice.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

g = 9.81
y_axis = jnp.array([0.0, 1.0, 0.0])

# %% [markdown]
# ## 1. The kinematic Jacobian spans the null space (Section 2)
#
# An arm of seven links, with the axes of a common seven-joint robot.

# %%
axes = jnp.array([[0, 0, 1.0], [0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, 1],
                  [0, 1, 0], [0, 0, 1]])
arm, tree = dm.rod_chain(0.2 * jnp.ones(7), 2.0 * jnp.ones(7), axes,
                         width=0.08)
G, joints = arm.group, tree.joints
r0 = jnp.array([0.3, 0.8, -0.5, 1.1, 0.4, -0.7, 0.2])
q0 = tree(r0)
J = dm.constraint_jacobian(G, joints, q0)
P = dm.kinematic_jacobian(G, tree, r0)
print(f"poses {G.dim} numbers, constraints {joints.dim}, joint angles "
      f"{P.shape[1]}")
print(f"|phi(varphi(r))| = {float(jnp.abs(joints(q0)).max()):.1e}, "
      f"|J P| = {float(jnp.abs(J @ P).max()):.1e}, rank of P = "
      f"{np.linalg.matrix_rank(np.array(P))}")
assert (G.dim, joints.dim, P.shape[1]) == (42, 35, 7)
assert jnp.abs(joints(q0)).max() < 1e-14 and jnp.abs(J @ P).max() < 1e-14
assert np.linalg.matrix_rank(np.array(P)) == 7

# %% [markdown]
# ## 2. One step in both descriptions (Section 3)
#
# The arm moves with joint rates of about 1 rad/s and motor torques in all
# joints. The constrained step has 77 unknowns, the reduced step has 7.

# %%
h = 0.01
rates = jnp.array([1.0, -0.8, 1.2, 0.7, -1.1, 0.9, 1.3])
u = jnp.array([1.0, 8.0, -0.5, 4.0, 0.3, -1.0, 0.2])
Ld = dm.GroupDiscretized(arm, dm.Exponential(G))
motors = dm.JointTorques(axes, joints.pairs)
p0 = jax.grad(arm, argnums=1)(q0, P @ rates)

q1, p1, lam = jax.jit(lambda: dm.constrained_step(
    G, Ld, joints, q0, p0, h, motors, u, iterations=8))()

reduced = dm.Reduced(Ld, tree)
pr0 = P.T @ p0
r1, pr1 = jax.jit(lambda: dm.step(
    reduced, r0, pr0, h, dm.MidpointForce(dm.JointTorque()), u,
    iterations=8))()
pose_error = max(float(jnp.abs(a - b).max())
                 for a, b in zip(q1, tree(r1)))
P1 = dm.kinematic_jacobian(G, tree, r1)
print(f"after one step, the poses differ by {pose_error:.1e} and the "
      f"momenta by {float(jnp.abs(P1.T @ p1 - pr1).max()):.1e}")
assert pose_error < 1e-14 and jnp.abs(P1.T @ p1 - pr1).max() < 1e-12

# %% [markdown]
# The loads in the joints follow from the reduced step by one linear solve.
# The first impulse covers half an interval, so the load is
# $2 \lambda_0 / h$.

# %%
residual = (p0 + dm.group_D1(G, Ld, q0, tree(r1), h)
            + motors.left(q0, tree(r1), h, u))
recovered = -jnp.linalg.lstsq(J.T, residual)[0]
load = 2.0 * float(jnp.abs(lam).max()) / h
print(f"largest component of a joint load {load:.1f} N; the recovered loads "
      f"differ by {2.0 * float(jnp.abs(recovered - lam).max()) / h:.1e} N")
assert np.isclose(load, 89.0, atol=0.5)
assert 2.0 * jnp.abs(recovered - lam).max() / h < 1e-9
_, _, second = jax.jit(lambda: dm.constrained_step(
    G, Ld, joints, q1, p1, h, motors, u, iterations=8))()
print(f"the second impulse covers a whole interval: "
      f"{float(jnp.abs(second).max()) / h:.1f} N")
assert np.isclose(float(jnp.abs(second).max()) / h, load, atol=0.5)

# %% [markdown]
# On a chaotic system, rounding errors grow, so the two trajectories separate
# after a while although the two steps are the same map.

# %%
double, pair = dm.rod_chain([1.0, 1.0], [1.0, 1.0], [y_axis, y_axis])
G2 = double.group
Ld2 = dm.GroupDiscretized(double, dm.Exponential(G2))
start = jnp.array([2.0, 1.0])


@jax.jit
def both(steps_done):
    def advance(state, _):
        (q, p), (r, pr) = state
        q, p, _ = dm.constrained_step(G2, Ld2, pair.joints, q, p, h,
                                      iterations=6)
        r, pr = dm.step(dm.Reduced(Ld2, pair), r, pr, h, iterations=6)
        error = jnp.max(jnp.array([
            jnp.abs(a - b).max() for a, b in zip(q, pair(r))]))
        return ((q, p), (r, pr)), (error, jnp.abs(pair.joints(q)).max())
    return jax.lax.scan(advance, ((pair(start), jnp.zeros(12)),
                                  (start, jnp.zeros(2))), None,
                        length=1000)[1]


separation, violation = map(np.array, both(0))
for k in (1, 100, 500, 1000):
    print(f"double pendulum after {k:4d} steps: the poses differ by "
          f"{separation[k - 1]:.1e}")
print(f"largest constraint error {violation.max():.1e}")
assert separation[0] < 1e-15 and separation[99] < 1e-12
assert separation[999] < 1e-6 and violation.max() < 1e-14

# %% [markdown]
# ## 3. Restricting before or after discretizing (Section 4)
#
# The Lagrangian in joint angles, discretized as in Part I, is a second
# discrete Lagrangian for the same system. Both have order two.

# %%
angles_lagrangian = dm.Restricted(double, pair, G2)
part_one = dm.Discretized(angles_lagrangian, dm.Trapezoid())
part_three = dm.Reduced(Ld2, pair)
calm = jnp.array([0.5, 0.3])


def simulate(Ld, h, T, start):
    steps = int(round(T / h))
    return jax.jit(lambda: dm.rollout(Ld, start, jnp.zeros(2), h, steps))()


reference = simulate(part_one, 1.0 / 3200, 1.0, calm)[0][-1]
other = simulate(part_three, 1.0 / 3200, 1.0, calm)[0][-1]
print(f"references agree to {float(jnp.abs(reference - other).max()):.1e}")
order_errors = {}
for name, Ld_any in (("before", part_one), ("after", part_three)):
    errors = [float(jnp.abs(simulate(Ld_any, 1.0 / n, 1.0, calm)[0][-1]
                            - reference).max()) for n in (50, 100, 200)]
    order_errors[name] = errors
    print(f"restricted {name} discretizing: errors at 1 s "
          + " ".join(f"{e:.2e}" for e in errors)
          + f" rad, order {np.log2(errors[1] / errors[2]):.2f}")
    assert np.isclose(np.log2(errors[1] / errors[2]), 2.0, atol=0.02)
    assert np.isclose(errors[1], {"before": 5.3e-5, "after": 6.6e-5}[name],
                      rtol=0.02)


def energy_error(Ld, h, T, start):
    rs, ps = simulate(Ld, h, T, start)
    def energy(r, p):
        v = dm.velocity(angles_lagrangian, r, p)
        return dm.energy(angles_lagrangian, r, v)
    E = np.array(jax.jit(jax.vmap(energy))(rs, ps))
    half = len(E) // 2
    return np.abs(E[:half] - E[0]).max(), np.abs(E - E[0]).max()


for name, Ld_any in (("before", part_one), ("after", part_three)):
    first, whole = energy_error(Ld_any, 0.01, 60.0, calm)
    print(f"restricted {name} discretizing: energy error over 60 s "
          f"{first:.1e} J in the first half, {whole:.1e} J overall")
    assert np.isclose(first, whole, rtol=0.05)
    assert np.isclose(whole, {"before": 8.1e-4, "after": 9.1e-4}[name],
                      rtol=0.02)

# %% [markdown]
# ## 4. A null-space basis instead of coordinates (Section 5)
#
# The momentum balance is multiplied by a basis of the null space of $J_k$,
# computed from $J_k$ alone. The configuration stays an element of the group.

# %%
def null_space(J):
    """An orthonormal basis of the null space of a full-rank J."""
    return jnp.linalg.qr(J.T, mode="complete")[0][:, J.shape[0]:]


def null_space_step(group, Ld, phi, q0, p0, h, iterations=8):
    basis = null_space(dm.constraint_jacobian(group, phi, q0))

    def residual(q1):
        balance = p0 + dm.group_D1(group, Ld, q0, q1, h)
        return jnp.concatenate([basis.T @ balance, phi(q1)])

    def newton(q1, _):
        shifted = lambda e: residual(group.compose(q1, group.exp(e)))
        e = jnp.linalg.solve(jax.jacfwd(shifted)(jnp.zeros(group.dim)),
                             -residual(q1))
        return group.compose(q1, group.exp(e)), None

    q1, _ = jax.lax.scan(newton, q0, None, length=iterations)
    return q1, dm.group_D2(group, Ld, q0, q1, h)


free, _, _ = jax.jit(lambda: dm.constrained_step(
    G, Ld, joints, q0, p0, h, iterations=8))()
basis_step, _ = jax.jit(lambda: null_space_step(G, Ld, joints, q0, p0, h))()
error = max(float(jnp.abs(a - b).max()) for a, b in zip(free, basis_step))
print(f"null-space step and constrained step differ by {error:.1e}; "
      f"unknowns: {G.dim} instead of {G.dim + joints.dim}")
assert error < 1e-14

# %% [markdown]
# ## 5. A closed loop: the four-bar linkage (Section 6)
#
# Crank, coupler and rocker of 0.3, 0.8 and 0.6 m; the ground pivots are
# 0.7 m apart. The crank and the coupler form one branch of a tree and the
# rocker the other. The end of the coupler meets the end of the rocker.

# %%
lengths = jnp.array([0.3, 0.8, 0.6])
bars, _ = dm.rod_chain(lengths, 1.0 * lengths, jnp.tile(y_axis, (3, 1)))
ends = -0.5 * lengths[:, None] * jnp.array([0.0, 0.0, 1.0])
ground = jnp.array([0.7, 0.0, 0.0])
linkage = dm.HingeTree(jnp.stack([jnp.zeros(3), ends[0], ground]), -ends,
                       jnp.tile(y_axis, (3, 1)), (dm.WORLD, 0, dm.WORLD))


@dm.model
class LoopClosure:
    """The two in-plane components of the gap between coupler and rocker."""
    dim: int = dm.static(2)

    def __call__(self, q):
        coupler, rocker = dm.pose_of(q, 1), dm.pose_of(q, 2)
        gap = (coupler[1] + coupler[0] @ ends[1]
               - rocker[1] - rocker[0] @ ends[2])
        return gap[jnp.array([0, 2])]


@dm.model
class Composed:
    """A constraint on the group, written in the coordinates of varphi."""
    phi: object
    varphi: object

    @property
    def dim(self):
        return self.phi.dim

    def __call__(self, r):
        return self.phi(self.varphi(r))


@dm.model
class Both:
    first: object
    second: object

    @property
    def dim(self):
        return self.first.dim + self.second.dim

    def __call__(self, q):
        return jnp.concatenate([self.first(q), self.second(q)])


R3 = dm.Euclidean(3)
loop = Composed(LoopClosure(), linkage)
guess = jnp.array([2.2, 2.0, 2.7])          # the crank stays, the rest closes
for _ in range(8):
    J_loop = jax.jacfwd(loop)(guess)[:, 1:]
    guess = guess.at[1:].add(-jnp.linalg.solve(J_loop, loop(guess)))
print("closed at crank, coupler, rocker angles", np.round(guess, 4),
      " |gap| =", f"{float(jnp.abs(loop(guess)).max()):.0e}")
assert jnp.abs(loop(guess)).max() < 1e-14

G3 = bars.group
Ld_bars = dm.GroupDiscretized(bars, dm.Exponential(G3))
cut, _, tension = jax.jit(lambda: dm.constrained_rollout(
    R3, dm.Reduced(Ld_bars, linkage), loop, guess, jnp.zeros(3), 0.01, 500,
    iterations=8))()
full, _, _ = jax.jit(lambda: dm.constrained_rollout(
    G3, Ld_bars, Both(linkage.joints, LoopClosure()), linkage(guess),
    jnp.zeros(18), 0.01, 500, iterations=8))()
poses = jax.vmap(linkage)(cut)
gap = np.abs(np.array(jax.vmap(loop)(cut))).max()
error = max(np.abs(np.array(a) - np.array(b)).max()
            for a, b in zip(poses, full))
print(f"four-bar over 5 s: gap {gap:.1e} m; tree with cut loop "
      f"(3 + 2 unknowns) and all poses (18 + 17 unknowns) differ by "
      f"{error:.1e}")
print("crank angle range", float(cut[:, 0].min()), float(cut[:, 0].max()))
ranks = [np.linalg.matrix_rank(np.array(dm.constraint_jacobian(
    G3, dm.Joints(linkage.joints.joints + (dm.Hinge(ends[1], ends[2],
                                                    y_axis),),
                  linkage.joints.pairs + ((1, 2),)), linkage(guess))))]
print(f"four hinges: {4 * 5} equations of rank {ranks[0]}")
assert gap < 1e-13 and error < 1e-9 and ranks[0] == 17

# %% [markdown]
# ## 6. A free-flying robot (Section 6)
#
# A base of 10 kg carries an arm of two links in empty space. The
# configuration is the pose of the base with two joint angles. Motor torques
# move the arm; the total momentum is zero and stays zero.

# %%
parts, arm_tree = dm.rod_chain([0.5, 0.5, 0.5], [10.0, 2.0, 2.0],
                               jnp.tile(y_axis, (3, 1)), g=0.0)
parts = dm.Bodies(parts.m, parts.inertia.at[0].set(
    dm.box_inertia(10.0, jnp.array([0.4, 0.4, 0.4]))), 0.0)
shoulder = jnp.array([0.0, 0.0, -0.2])
two_links = dm.HingeTree(
    jnp.stack([shoulder, jnp.array([0.0, 0.0, -0.25])]),
    jnp.tile(jnp.array([0.0, 0.0, 0.25]), (2, 1)),
    jnp.tile(y_axis, (2, 1)), (dm.WORLD, 0))
robot = dm.FloatingBase(two_links)
source = dm.Product(dm.body_group(), dm.Euclidean(2))
Ld_robot = dm.Reduced(dm.GroupDiscretized(
    parts, dm.Exponential(parts.group)), robot)


@dm.model
class ArmTorques:
    """Motor torques on the last two coordinates of (pose, angles)."""
    def left(self, q0, q1, h, u):
        return 0.5 * h * jnp.concatenate([jnp.zeros(6), u])

    right = left


T, n = 2.0, 200
time = (T / n) * jnp.arange(n)
controls = jnp.stack([0.4 * jnp.sin(jnp.pi * time),
                      -0.2 * jnp.sin(jnp.pi * time)], axis=1)
rest = ((jnp.eye(3), jnp.zeros(3)), jnp.zeros(2))
qs, ps = jax.jit(lambda: dm.group_rollout(
    source, Ld_robot, rest, jnp.zeros(8), T / n, n, ArmTorques(), controls,
    iterations=8))()


def total_momentum(q, p):
    """Linear and angular momentum of the robot about the world origin."""
    (R, x), _ = q
    # The first six components of p belong to a motion of the whole robot.
    return jnp.concatenate([p[3:6], R @ p[:3] + jnp.cross(x, p[3:6])])


drift = np.abs(np.array(jax.vmap(total_momentum)(qs, ps))).max()
turn = np.degrees(np.arctan2(qs[0][0][:, 0, 2], qs[0][0][:, 0, 0]))
print(f"total momentum stays below {drift:.1e}; the arm ends at "
      f"{np.degrees(np.array(qs[1][-1])).round(1)} degrees and the base has "
      f"turned by {turn[-1]:.1f} degrees")
assert drift < 1e-12
assert np.allclose(np.degrees(np.array(qs[1][-1])), [156.0, -191.5], atol=0.1)
assert np.isclose(turn[-1], -59.3, atol=0.1)
