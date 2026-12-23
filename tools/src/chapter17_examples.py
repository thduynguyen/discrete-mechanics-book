# %% [markdown]
# # Chapter 17 examples: a double pendulum with hinges, a robot arm, a linkage
#
# This notebook runs the experiments of
# [Chapter 17](https://thduynguyen.github.io/discrete-mechanics-book/chapter17).
# Every number quoted in the chapter is checked by an assertion.

# %%
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

g = 9.81
y_axis = jnp.array([0.0, 1.0, 0.0])
down = jnp.array([0.0, 0.0, -1.0])

# %% [markdown]
# ## 1. The double pendulum of Part I as two bodies (Section 2)
#
# Each body has 1 kg at the end of a rod of 1 m and no moment of inertia
# about its centre of mass, as the point masses of Part I.

# %%
points = dm.Bodies(jnp.ones(2), jnp.zeros((2, 3, 3)))
arms = dm.HingeTree(jnp.stack([jnp.zeros(3), jnp.zeros(3)]),
                    jnp.tile(-down, (2, 1)), jnp.tile(y_axis, (2, 1)),
                    (dm.WORLD, 0))
G = points.group
from_bodies = dm.Restricted(points, arms, G)
part_one = dm.DoublePendulum()
rng = np.random.default_rng(1)
gaps = []
for _ in range(20):
    r, rdot = jnp.array(rng.normal(size=2)), jnp.array(rng.normal(size=2))
    gaps.append(float(from_bodies(r, rdot) - part_one(r, rdot)))
print(f"Lagrangian of the two bodies minus Lagrangian of Part I: "
      f"{np.ptp(gaps):.0e} (up to a constant {np.mean(gaps):.3f} J)")
assert np.ptp(gaps) < 1e-12

# %%
Ld = dm.GroupDiscretized(points, dm.Exponential(G))
start = jnp.array([0.5, 1.0])


def with_hinges(h, steps, r0):
    return jax.jit(lambda: dm.constrained_rollout(
        G, Ld, arms.joints, arms(r0), jnp.zeros(12), h, steps,
        iterations=6))()


def angles_of(q):
    """The joint angles of a configuration of the two bodies."""
    turn = jnp.arctan2(q[0][..., 0, 2], q[0][..., 0, 0])
    return jnp.stack([turn[..., 0], turn[..., 1] - turn[..., 0]], axis=-1)


reference = dm.rollout(dm.Discretized(part_one, dm.Trapezoid()), start,
                       jnp.zeros(2), 1 / 3200, 3200)[0][-1]
for n in (50, 100, 200):
    hinged = angles_of(with_hinges(1.0 / n, n, start)[0])[-1]
    in_angles = jax.jit(lambda: dm.rollout(
        dm.Discretized(part_one, dm.Trapezoid()), start, jnp.zeros(2),
        1.0 / n, n))()[0][-1]
    first = float(jnp.abs(hinged - reference).max())
    second = float(jnp.abs(in_angles - reference).max())
    print(f"h = 1/{n}: error at 1 s with hinges {first:.2e} rad, in angles "
          f"{second:.2e} rad")
    assert np.isclose(first, {50: 4.2e-3, 100: 1.05e-3, 200: 2.6e-4}[n],
                      rtol=0.02)
    assert np.isclose(second, {50: 1.07e-3, 100: 2.7e-4, 200: 6.7e-5}[n],
                      rtol=0.02)

# %% [markdown]
# The long run of Chapter 6: 100,000 steps from rest at (2, 1). The momentum
# in joint coordinates is $P^\top p$, so no projection is needed.

# %%
def joint_state(q, p):
    r = angles_of(q)
    return r, dm.kinematic_jacobian(G, arms, r).T @ p


def joint_energy(q, p):
    r, pr = joint_state(q, p)
    return dm.energy(part_one, r, dm.velocity(part_one, r, pr))


h, steps = 0.01, 100000
qs, ps, lams = with_hinges(h, steps, jnp.array([2.0, 1.0]))
E = np.array(jax.jit(jax.vmap(joint_energy))(qs, ps))
error = np.abs(E - E[0])
fifths = [error[k * steps // 5:(k + 1) * steps // 5].max() for k in range(5)]
closed = np.abs(np.array(jax.vmap(arms.joints)(qs))).max()
pivot = np.linalg.norm(np.array(lams)[:, :3], axis=1) / h
print(f"energy {E[0]:.3f} J; largest error in the five fifths:",
      " ".join(f"{e:.3f}" for e in fifths))
print(f"largest constraint error {closed:.0e}; largest force at the pivot "
      f"{pivot.max():.0f} N, weight of the pendulum {2 * g:.1f} N")
assert np.isclose(E[0], 17.877, atol=1e-3)
assert 0.300 < min(fifths) and max(fifths) < 0.306
assert np.isclose(pivot.max(), 341, atol=1)
assert closed < 1e-14

# %% [markdown]
# ## 2. A robot arm of seven links (Section 3)
#
# The arm hangs from a ceiling. The motor torques follow the usual control law
# $u = M(r) (\ddot{r}_d + 40\, \dot{e} + 400\, e) + \nabla V(r)$ with the
# tracking error $e = r_d - r$. All joints move by 1 rad in 1 s and then hold.

# %%
axes = jnp.array([[0, 0, 1.0], [0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, 1],
                  [0, 1, 0], [0, 0, 1]])
arm, tree = dm.rod_chain([0.17, 0.17, 0.2, 0.2, 0.2, 0.2, 0.1],
                         [4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 0.5], axes,
                         width=0.1)
G7, joints = arm.group, tree.joints
motors = dm.JointTorques(axes, joints.pairs)
moving = lambda t: 0.5 * (1 - jnp.cos(jnp.pi * jnp.clip(t, 0.0, 1.0)))


def joint_angles(q):
    """The joint angles of the arm, one per hinge."""
    angles = []
    for i, (parent, child) in enumerate(joints.pairs):
        relative = dm.pose_of(q, parent)[0].T @ q[0][child]
        s = axes[i]
        # tr(hat(s) R) = -2 sin and s-perpendicular trace = 2 cos.
        sine = -0.5 * jnp.trace(dm.hat(s) @ relative)
        cosine = 0.5 * (jnp.trace(relative) - 1.0)
        angles.append(jnp.arctan2(sine, cosine))
    return jnp.stack(angles)


def potential(r):
    return jnp.dot(arm.m, tree(r)[1][:, 2]) * g


def control(q, p, t):
    r = joint_angles(q)
    P = dm.kinematic_jacobian(G7, tree, r)
    M = jax.hessian(arm, argnums=1)(q, jnp.zeros(42))
    joint_mass = P.T @ M @ P
    rate = jnp.linalg.solve(joint_mass, P.T @ p)
    wanted, speed = moving(t), jax.grad(moving)(t)
    pull = (jax.grad(jax.grad(moving))(t) + 40.0 * (speed - rate)
            + 400.0 * (wanted - r))
    return joint_mass @ pull + jax.grad(potential)(r)


def run_arm(h, T):
    def advance(state, t):
        q, p = state
        u = control(q, p, t)
        q1, p1, lam = dm.tree_step(arm, joints, q, p, h, motors, u,
                                   iterations=5)
        r, r1 = joint_angles(q), joint_angles(q1)
        work = jnp.dot(u, r1 - r)
        return (q1, p1), (r1, u, work, jnp.stack(
            [jnp.linalg.norm(l[:3]) for l in lam]) / h,
            jnp.abs(joints(q1)).max(), p1)
    start = tree(jnp.zeros(7)), jnp.zeros(42)
    times = h * jnp.arange(int(round(T / h)))
    (q, p), out = jax.lax.scan(advance, start, times)
    return q, p, out


def arm_energy(q, p):
    p = dm.project_momentum(G7, arm, joints, q, p)
    M = jax.hessian(arm, argnums=1)(q, jnp.zeros(42))
    return 0.5 * p @ jnp.linalg.solve(M, p) + g * arm.m @ q[1][:, 2]


for h in (0.01, 0.005):
    q, p, (rs, us, work, loads, closed, _) = jax.jit(
        lambda: run_arm(h, 1.5))()
    change = float(arm_energy(q, p) - arm_energy(tree(jnp.zeros(7)),
                                                 jnp.zeros(42)))
    wanted = jax.vmap(moving)(h * jnp.arange(1, len(rs) + 1))[:, None]
    print(f"h = {h}: largest tracking error "
          f"{float(jnp.abs(rs - wanted).max()):.4f} rad, at the end "
          f"{float(jnp.abs(rs[-1] - 1.0).max()):.0e} rad; largest torque "
          f"{float(jnp.abs(us).max()):.1f} N m; load of the first hinge "
          f"{float(loads[:, 0].max()):.0f} N; |phi| {float(closed.max()):.0e}")
    print(f"          energy change {change:.4f} J, work of the motors "
          f"{float(work.sum()):.4f} J, difference "
          f"{change - float(work.sum()):.1e} J")
    assert np.isclose(change, 23.892, atol=1e-3) and closed.max() < 1e-14
    assert abs(change - float(work.sum())) < {0.01: 2e-4, 0.005: 5e-5}[h]
    if h == 0.01:
        assert np.isclose(float(jnp.abs(us).max()), 38.4, atol=0.05)
        assert np.isclose(float(loads[:, 0].max()), 196, atol=0.5)
        assert np.isclose(float(jnp.abs(rs - wanted).max()), 0.022,
                          atol=5e-4)
        arm_poses, arm_torques = jax.vmap(tree)(rs), np.array(us)

# %% [markdown]
# ## 3. The same map, twice (Section 2)
#
# The double pendulum with hinges and the reduced step use one discrete
# Lagrangian. The trapezoidal rule in joint angles is another one.

# %%
@jax.jit
def compare(r0):
    in_angles = dm.Discretized(part_one, dm.Trapezoid())
    reduced = dm.Reduced(Ld, arms)

    def advance(state, _):
        (q, p), (r, pr), (s, ps) = state
        q, p, _ = dm.constrained_step(G, Ld, arms.joints, q, p, 0.01,
                                      iterations=6)
        r, pr = dm.step(reduced, r, pr, 0.01, iterations=6)
        s, ps = dm.step(in_angles, s, ps, 0.01, iterations=6)
        gap = lambda a: jnp.abs(q[1] - arms(a)[1]).max()
        return ((q, p), (r, pr), (s, ps)), jnp.stack([gap(r), gap(s)])

    start = ((arms(r0), jnp.zeros(12)), (r0, jnp.zeros(2)),
             (r0, jnp.zeros(2)))
    return jax.lax.scan(advance, start, None, length=2500)[1]


separation = np.array(compare(jnp.array([2.0, 1.0])))
for k in (1, 100, 1000):
    print(f"after {k:4d} steps: positions differ from the reduced step by "
          f"{separation[k - 1, 0]:.0e} m and from the step in angles by "
          f"{separation[k - 1, 1]:.0e} m")
assert separation[0, 0] < 1e-14 and separation[99, 0] < 1e-12
assert np.isclose(separation[99, 1], 8e-3, atol=5e-4)
seconds = 0.01 * np.arange(1, 2501)
window = (seconds > 2) & (seconds < 18)
rate = np.polyfit(seconds[window], np.log10(separation[window, 0]), 1)[0]
apart = seconds[np.argmax(separation[:, 0] > 1)]
print(f"the first difference grows tenfold every {1 / rate:.1f} s and "
      f"exceeds 1 m after {apart:.1f} s")
assert 1.2 < 1 / rate < 2.0 and 17 < apart < 23

# %% [markdown]
# ## 4. A linkage with redundant hinges (Section 4)
#
# The four-bar linkage of Chapter 15 with four complete hinges: 20 equations
# of rank 17. A compliance makes the Newton matrix invertible.

# %%
lengths = jnp.array([0.3, 0.8, 0.6])
bars, _ = dm.rod_chain(lengths, lengths, jnp.tile(y_axis, (3, 1)))
ends = 0.5 * lengths[:, None] * down
linkage = dm.HingeTree(
    jnp.stack([jnp.zeros(3), ends[0], jnp.array([0.7, 0.0, 0.0])]), -ends,
    jnp.tile(y_axis, (3, 1)), (dm.WORLD, 0, dm.WORLD))
closing = dm.Hinge(ends[1], ends[2], y_axis)
complete = dm.Joints(linkage.joints.joints + (closing,),
                     linkage.joints.pairs + ((1, 2),))
G3 = bars.group
guess = jnp.array([2.2, 2.0, 2.7])
in_plane = lambda r: complete(linkage(r))[jnp.array([15, 17])]
for _ in range(8):
    slope = jax.jacfwd(in_plane)(guess)[:, 1:]
    guess = guess.at[1:].add(-jnp.linalg.solve(slope, in_plane(guess)))
q0 = linkage(guess)
Ld_bars = dm.GroupDiscretized(bars, dm.Exponential(G3))
J = np.array(dm.constraint_jacobian(G3, complete, q0))
print(f"four hinges: {complete.dim} equations of rank "
      f"{np.linalg.matrix_rank(J)}")


def run_linkage(compliance):
    return jax.jit(lambda: dm.constrained_rollout(
        G3, Ld_bars, complete, q0, jnp.zeros(18), 0.01, 500,
        compliance=compliance, iterations=6))()


crank = lambda qs: np.array(jnp.unwrap(jnp.arctan2(qs[0][:, 0, 0, 2],
                                                   qs[0][:, 0, 0, 0])))
soft = {gamma: run_linkage(gamma) for gamma in (1e-9, 1e-11)}
for gamma, (qs3, _, lams3) in soft.items():
    opening = float(jnp.abs(jax.vmap(complete)(qs3)).max())
    print(f"compliance {gamma:.0e} m/(N s): largest opening of a joint "
          f"{opening:.0e} m, crank angle after 5 s {crank(qs3)[-1]:.6f} rad")
difference = np.abs(crank(soft[1e-9][0]) - crank(soft[1e-11][0])).max()
print(f"the two crank angles differ by at most {difference:.0e} rad")
assert np.linalg.matrix_rank(J) == 17 and difference < 1e-6

# %% [markdown]
# ## 5. Failure modes (Section 5)
#
# A load of 1,000 kg hangs on a chain of light links. Neighbouring links
# vibrate against each other with the frequency $\sqrt{12\, T / (m \ell)}$,
# where $T$ is the tension, and the step must resolve this vibration.

# %%
heavy, chain = dm.rod_chain(0.3 * jnp.ones(8),
                            jnp.array([1.0] * 7 + [1000.0]),
                            jnp.tile(y_axis, (8, 1)))


@jax.jit
def hang(h):
    def advance(state, _):
        q, p, lam = dm.tree_step(heavy, chain.joints, *state, h,
                                 iterations=5)
        return (q, p), (jnp.abs(chain.joints(q)).max(),
                        jnp.abs(q[1][:, 0]).max(),
                        jnp.linalg.norm(lam[0][:3]) / h)
    kinks = 1e-4 * jnp.array([1.0, -2, 2, -2, 2, -2, 2, -2])
    return jax.lax.scan(advance, (chain(kinks), jnp.zeros(48)), None,
                        length=1500)[1]


tension = 1003.5 * g
limit = np.sqrt(1.0 * 0.3 / (3 * tension))
print(f"tension {tension / 1e3:.2f} kN, predicted step limit "
      f"{1e3 * limit:.2f} ms")
assert np.isclose(1e3 * limit, 3.19, atol=5e-3)
for h in (3.1e-3, 3.5e-3):
    opening, sideways, load = map(np.array, hang(h))
    print(f"h = {1e3 * h:.1f} ms: largest sideways displacement "
          f"{sideways.max():.0e} m, constraint error {opening.max():.0e}, "
          f"load of the first hinge {load[10] / 1e3:.2f} kN")
    assert (sideways.max() < 1e-4) == (h < limit)

flat = dm.tree_step(points, arms.joints, arms(start), jnp.zeros(12), 0.01)
print("tree step for bodies without inertia returns finite numbers:",
      bool(jnp.isfinite(flat[1]).all()))
assert not jnp.isfinite(flat[1]).all()

for h in (0.03, 0.05):
    qs4, _, _ = with_hinges(h, int(100 / h), jnp.array([2.0, 1.0]))
    violation = np.abs(np.array(jax.vmap(arms.joints)(qs4))).max(axis=1)
    failed = np.nonzero(~(violation < 1e-6))[0]
    count = failed[0] if len(failed) else len(violation)
    angle = np.arctan2(qs4[0][:count, :, 0, 2], qs4[0][:count, :, 0, 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(angle, axis=0)))).max()
    print(f"h = {h}: " + (f"Newton's method fails at step {failed[0]}"
                          if len(failed) else f"all {count - 1} steps "
                          "converge")
          + f"; a link turns by up to {turn:.2f} rad per step")
    assert (len(failed) == 0) == (h == 0.03)
    assert np.isclose(turn, {0.03: 0.43, 0.05: 0.88}[h], atol=0.01)
    assert h == 0.03 or failed[0] == 192

# %%
figure = go.Figure()
time = 0.01 * np.arange(1, len(separation) + 1)
figure.add_scatter(x=time, y=separation[:, 0],
                   name="same discrete Lagrangian, joint coordinates")
figure.add_scatter(x=time, y=separation[:, 1],
                   name="trapezoidal rule in joint angles")
figure.update_layout(xaxis_title="time (s)", yaxis_type="log",
                     yaxis_title="distance to the hinged bodies (m)",
                     title="Double pendulum: three simulations")
figure.show()
np.savez("tools/src/fig_chapter17.npz", separation=separation,
         arm=np.array(arm_poses[1]), arm_R=np.array(arm_poses[0]),
         torques=arm_torques)
