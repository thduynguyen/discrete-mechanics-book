# %% [markdown]
# # Chapter 14 examples: constraint methods as choices
#
# This notebook checks every row of the table of
# [Chapter 14](https://thduynguyen.github.io/discrete-mechanics-book/chapter14):
# it runs the published form of each method beside the constrained step of
# Chapter 13 and asserts that the two agree.

# %%
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go

import dmech as dm

g = 9.81

# %% [markdown]
# ## 1. SHAKE and RATTLE (Section 2)
#
# A double pendulum of two masses of 1 kg on rods of 1 m, in Cartesian
# coordinates. SHAKE in its original form corrects the positions of one rod
# after the other along the old direction of the rod, until all lengths hold.

# %%
R4 = dm.Euclidean(4)


@dm.model
class Chain:
    """Two masses of 1 kg in a vertical plane under gravity."""
    def __call__(self, q, v):
        return 0.5 * jnp.dot(v, v) - g * (q[1] + q[3])


@dm.model
class TwoRods:
    """phi(q) for the rods from the origin to mass 1 and on to mass 2."""
    dim: int = dm.static(2)

    def __call__(self, q):
        return jnp.array([jnp.linalg.norm(q[:2]) - 1.0,
                          jnp.linalg.norm(q[2:] - q[:2]) - 1.0])


def shake(before, now, h, sweeps=60):
    """The two-step form of Ryckaert, Ciccotti and Berendsen (1977)."""
    q = 2 * now - before + h ** 2 * np.array([0.0, -g, 0.0, -g])
    first, second = now[:2].copy(), now[2:] - now[:2]
    for _ in range(sweeps):
        s = q[:2]
        q[:2] -= first * (s @ s - 1.0) / (2 * (s @ first))
        s = q[2:] - q[:2]
        gain = (s @ s - 1.0) / (4 * (s @ second))
        q[2:] -= second * gain
        q[:2] += second * gain
    return q


def rattle(q, v, h, sweeps=60):
    """The one-step form of Andersen (1983), with corrected velocities."""
    gravity = np.array([0.0, -g, 0.0, -g])
    first, second = q[:2].copy(), q[2:] - q[:2]
    half = v + 0.5 * h * gravity
    for _ in range(sweeps):
        s = q[:2] + h * half[:2]
        half[:2] -= first * (s @ s - 1.0) / (2 * h * (s @ first))
        s = q[2:] - q[:2] + h * (half[2:] - half[:2])
        gain = (s @ s - 1.0) / (4 * h * (s @ second))
        half[2:] -= second * gain
        half[:2] += second * gain
    q = q + h * half
    v = half + 0.5 * h * gravity
    first, second = q[:2], q[2:] - q[:2]
    for _ in range(sweeps):
        v[:2] -= first * (first @ v[:2])
        gain = 0.5 * second @ (v[2:] - v[:2])
        v[2:] -= second * gain
        v[:2] += second * gain
    return q, v


start = np.array([np.sin(1.0), -np.cos(1.0),
                  np.sin(1.0) + np.sin(0.5), -np.cos(1.0) - np.cos(0.5)])
h, steps = 0.01, 500
trapezoidal = dm.GroupDiscretized(Chain(), dm.Exponential(R4))
qs, ps, lams = jax.jit(lambda: dm.constrained_rollout(
    R4, trapezoidal, TwoRods(), jnp.array(start), jnp.zeros(4), h, steps))()
qs = np.array(qs)

positions = [qs[0], qs[1]]
for _ in range(steps - 1):
    positions.append(shake(positions[-2], positions[-1], h))
difference = np.abs(np.array(positions) - qs)
print(f"SHAKE and the constrained step: largest difference "
      f"{difference.max():.1e} m over {steps} steps")
assert difference.max() < 1e-11

q, v = start.copy(), np.zeros(4)
one, speeds = [q], [v]
for _ in range(steps):
    q, v = rattle(q, v, h)
    one.append(q)
    speeds.append(v)
difference = np.abs(np.array(one) - qs)
print(f"RATTLE and the constrained step: largest difference "
      f"{difference.max():.1e} m")
assert difference.max() < 1e-11

projected = np.array(jax.vmap(lambda q, p: dm.project_momentum(
    R4, Chain(), TwoRods(), q, p))(qs, ps))
before = np.abs(np.array(ps) - speeds).max()
after = np.abs(projected - speeds).max()
print(f"momenta of RATTLE and of the constrained step: largest difference "
      f"{before:.2f} kg m/s, after the projection {after:.1e} kg m/s")
assert np.isclose(before, 0.17, atol=0.005) and after < 1e-11

# %% [markdown]
# ## 2. The impulse direction at the end of the step (Section 3)
#
# Position-based dynamics and implicit Euler evaluate the direction of the
# impulse at the new configuration. The pendulum of Chapter 13 loses energy.

# %%
def implicit_direction(x, v, h, iterations=8):
    """M (v1 - v) = h F + J(x1)^T lam, x1 = x + h v1, |x1| = 1."""
    free = x + h * v + h ** 2 * jnp.array([0.0, -g])
    # For one rod, the point of the circle nearest to the free position
    # satisfies the equations.
    x1 = free / jnp.linalg.norm(free)
    return x1, (x1 - x) / h


def roll(step, x, v, h, steps):
    def advance(state, _):
        state = step(*state, h)
        return state, state
    return jax.lax.scan(advance, (x, v), None, length=steps)[1]


def highest_angle(xs):
    return float(np.degrees(np.arctan2(np.abs(xs[:, 0]), -xs[:, 1])).max())


x0 = jnp.array([jnp.sin(1.0), -jnp.cos(1.0)])
xs, _ = roll(implicit_direction, x0, jnp.zeros(2), 0.01, 2000)
xs = np.array(xs)
swing = 210                                        # about one period
print(f"direction at the end of the step: the pendulum swings to "
      f"{highest_angle(xs[-swing:]):.1f} degrees after 20 s, "
      f"from {np.degrees(1.0):.1f} degrees")
assert np.isclose(highest_angle(xs[-swing:]), 18.6, atol=0.05)
assert np.abs(np.linalg.norm(xs, axis=1) - 1).max() < 1e-14


def energy_gains(angle, rate, steps=200):
    """The change of energy in every step, and whether the rod pushes."""
    x = jnp.array([jnp.sin(angle), -jnp.cos(angle)])
    v = rate * jnp.array([jnp.cos(angle), jnp.sin(angle)])
    xs, vs = roll(implicit_direction, x, v, 0.01, steps)
    xs, vs = jnp.vstack([x, xs]), jnp.vstack([v, vs])
    free = xs[:-1] + 0.01 * vs[:-1] + 1e-4 * jnp.array([0.0, -g])
    E = 0.5 * jnp.sum(vs ** 2, axis=1) + g * xs[:, 1]
    return np.array(jnp.diff(E)), np.array(jnp.linalg.norm(free, axis=1) < 1)


gain, pushes = energy_gains(1.0, 0.0)
assert gain.max() < 0.0 and not pushes.any()
gain, pushes = energy_gains(np.pi - 0.2, 0.75)     # slowly over the top
print(f"slowly over the top: the energy grows in {(gain > 0).sum()} of 200 "
      f"steps, and the rod pushes in {(pushes & (gain > 0)).sum()} of these")
assert (gain > 0).sum() > 50 and pushes[gain > 0].all()

R2 = dm.Euclidean(2)


@dm.model
class Particle:
    def __call__(self, q, v):
        return 0.5 * jnp.dot(v, v) - g * q[1]


@dm.model
class OnCircle:
    dim: int = dm.static(1)

    def __call__(self, q):
        return jnp.array([jnp.linalg.norm(q) - 1.0])


@dm.model
class OnCircleSquared:
    """The same circle, described by another function."""
    dim: int = dm.static(1)

    def __call__(self, q):
        return jnp.array([0.5 * (q @ q - 1.0)])


single = dm.GroupDiscretized(Particle(), dm.Exponential(R2))
runs = [np.array(jax.jit(lambda: dm.constrained_rollout(
    R2, single, phi, x0, jnp.zeros(2), 0.01, 2000))()[0])
    for phi in (OnCircle(), OnCircleSquared())]
print(f"direction at the start of the step: "
      f"{highest_angle(runs[0][-swing:]):.1f} degrees after 20 s")
assert np.isclose(highest_angle(runs[0][-swing:]), 57.3, atol=0.05)
print(f"two functions with the same zero set: positions differ by "
      f"{np.abs(runs[0] - runs[1]).max():.1e} m")
assert np.abs(runs[0] - runs[1]).max() < 1e-11

# %% [markdown]
# ## 3. Joints between two bodies (Section 4)
#
# For every joint: the rank of its Jacobian at a random configuration that
# satisfies the constraint, the closed form of the Jacobian, and the momentum
# that the impulses add to the pair of bodies.

# %%
SO3 = dm.SO3()
hat = dm.hat
rng = np.random.default_rng(0)
a, b = jnp.array([0.3, -0.1, 0.2]), jnp.array([-0.2, 0.1, 0.4])
axis = jnp.array([0.6, 0.0, 0.8])
parent = (SO3.exp(jnp.array(rng.normal(size=3))),
          jnp.array(rng.normal(size=3)))


def child_pose(turn, offset):
    """The child whose frame is turned and shifted relative to the parent."""
    R = parent[0] @ SO3.exp(turn)
    point = parent[1] + parent[0] @ (a + offset)
    return R, point - R @ b


free = jnp.array(rng.normal(size=3))
joints = {
    "rod": (dm.Rod(a, b, float(jnp.linalg.norm(free))),
            child_pose(free, free)),
    "ball joint": (dm.BallJoint(a, b), child_pose(free, 0.0 * free)),
    "hinge": (dm.Hinge(a, b, axis), child_pose(0.7 * axis, 0.0 * free)),
    "slider": (dm.Slider(a, b, axis), child_pose(0.0 * free, 0.5 * axis)),
    "weld": (dm.Weld(a, b), child_pose(0.0 * free, 0.0 * free)),
}


def world_motion(pose, zeta):
    """The displacement of a body when the world moves by zeta."""
    R, x = pose
    turn, shift = zeta[:3], zeta[3:]
    return jnp.concatenate([R.T @ turn, shift + jnp.cross(turn, x)])


for name, (joint, child) in joints.items():
    phi = joint(parent, child)
    assert isinstance(joint, dm.Joint) and phi.shape == (joint.dim,)
    A, B = dm.joint_jacobians(joint, parent, child)
    J = np.array(jnp.hstack([A, B]))
    xi = jax.vmap(lambda z: jnp.concatenate(
        [world_motion(parent, z), world_motion(child, z)]))(jnp.eye(6))
    print(f"{name:10s}  equations {joint.dim}, rank "
          f"{np.linalg.matrix_rank(J)}, free motions {6 - joint.dim}, "
          f"|phi| {float(jnp.abs(phi).max()):.0e}, "
          f"momentum of an impulse {np.abs(J @ np.array(xi).T).max():.0e}")
    assert np.abs(phi).max() < 1e-14
    assert np.linalg.matrix_rank(J) == joint.dim
    assert np.abs(J @ np.array(xi).T).max() < 1e-14

# %%
Rp, Rc = parent[0], joints["hinge"][1][0]
ball = np.hstack([Rp @ hat(a), -np.eye(3), -Rc @ hat(b), np.eye(3)])
A, B = dm.joint_jacobians(dm.BallJoint(a, b), parent, joints["hinge"][1])
assert np.allclose(ball, np.hstack([A, B]), atol=1e-14)

relative = Rp.T @ Rc
N = np.array(dm.normals(axis))
tilt = N @ hat(axis) @ np.hstack(
    [np.eye(3), np.zeros((3, 3)), -relative, np.zeros((3, 3))])
A, B = dm.joint_jacobians(joints["hinge"][0], parent, joints["hinge"][1])
assert np.allclose(tilt, np.hstack([A, B])[3:], atol=1e-14)
print("the closed forms of the ball-joint and hinge Jacobians hold")

# %% [markdown]
# ## 4. A servo motor as a constraint (Section 5)
#
# A uniform link of 1 kg and 1 m hangs from a hinge. A servo raises it from
# rest to the horizontal in 1 s along a cosine profile. The impulse of the
# servo gives its torque.

# %%
m, length, width = 1.0, 1.0, 0.05
inertia = m / 12 * jnp.diag(jnp.array([length ** 2 + width ** 2,
                                       length ** 2 + width ** 2,
                                       2 * width ** 2]))
link = dm.Bodies(jnp.array([m]), inertia[None])
y_axis = jnp.array([0.0, 1.0, 0.0])
pivot_in_link = jnp.array([0.0, 0.0, length / 2])
hinge = dm.Hinge(jnp.zeros(3), pivot_in_link, y_axis)


@dm.model
class Servo:
    """A hinge to the world whose angle has a prescribed target."""
    hinge: dm.Hinge
    target: jax.Array
    dim: int = dm.static(6)

    def __call__(self, q):
        pose = q[0][0], q[1][0]
        R = pose[0]
        angle = jnp.arctan2(R[0, 2], R[0, 0])
        return jnp.append(self.hinge(dm.world_pose(), pose),
                          angle - self.target)


def link_pose(theta):
    R = SO3.exp(y_axis * theta)
    return R[None], (-R @ pivot_in_link)[None]


profile = lambda t: 0.25 * jnp.pi * (1 - jnp.cos(jnp.pi * t))


def raise_link(h):
    n = int(round(1.0 / h))
    Ld_link = dm.GroupDiscretized(link, dm.Exponential(link.group))

    def advance(state, t):
        q, p, lam = dm.constrained_step(
            link.group, Ld_link, Servo(hinge, profile(t + h)), *state, h)
        return (q, p), lam[5] / h
    state = (link_pose(0.0), jnp.zeros(6))
    return np.array(jax.lax.scan(advance, state, h * jnp.arange(n))[1])


pitch_inertia = float(inertia[1, 1]) + m * (length / 2) ** 2
for h in (0.02, 0.01):
    t = h * jnp.arange(int(round(1.0 / h)))
    second = jax.vmap(jax.grad(jax.grad(profile)))(t)
    exact = np.array(pitch_inertia * second
                     + m * g * length / 2 * jnp.sin(profile(t)))
    torque = raise_link(h)
    error = np.abs(torque[1:] - exact[1:]).max()
    print(f"h = {h}: largest servo torque {torque[1:].max():.3f} N m, "
          f"largest error {error:.1e} N m")
    assert np.isclose(torque[1:].max(), 3.473, atol=5e-4)
    assert np.isclose(error, {0.02: 1.4e-3, 0.01: 3.6e-4}[h], rtol=0.03)

# %% [markdown]
# ## 5. Soft constraints (Section 6)
#
# A mass of 1 kg hangs from a spring of stiffness $k$ and damping $d$. The
# compliance $\Gamma = 1 / (h k + d)$ with the target
# $b = d\, \phi(q_k) / (h k + d)$ gives the same step as the velocity
# constraint with the parameters ERP and CFM of physics engines.

# %%
R1 = dm.Euclidean(1)


@dm.model
class Hanging:
    def __call__(self, q, v):
        return 0.5 * jnp.dot(v, v) - g * q[0]


@dm.model
class Height:
    """phi(q) = q - target."""
    target: float = 0.0
    dim: int = dm.static(1)

    def __call__(self, q):
        return q - self.target


euler = dm.GroupDiscretized(Hanging(), dm.Exponential(R1), (0.0,), (1.0,))


def soft_step(q, p, h, k, d):
    compliance = 1.0 / (h * k + d)
    target = d * q[0] * compliance
    q1, p1, lam = dm.constrained_step(R1, euler, Height(target), q, p, h,
                                      compliance=compliance)
    return q1, p1


def engine_step(x, v, h, k, d):
    """J v1 = -(ERP / h) phi - CFM (lam / h) with an explicit force."""
    erp, cfm = h * k / (h * k + d), 1.0 / (h * k + d)
    free = v - h * g
    lam = -(free + erp * x / h) / (1.0 + cfm / h)
    v = free + lam
    return x + h * v, v


h = 0.01
for k, d in ((100.0, 2.0), (1e6, 0.0), (1e6, 100.0)):
    q, p = jnp.array([0.01]), jnp.array([0.0])
    x, v = 0.01, 0.0
    step = jax.jit(lambda q, p: soft_step(q, p, h, k, d))
    worst = 0.0
    for _ in range(200):
        # p of the constrained step lacks the impulse at the new position.
        q, p = step(q, p)
        x, v = engine_step(x, v, h, k, d)
        worst = max(worst, abs(float(q[0]) - x))
    print(f"k = {k:.0e} N/m, d = {d:.0f} N s/m: the two steps differ by "
          f"{worst:.0e} m; position after 2 s {1e6 * x:.2f} um, "
          f"rest position {-1e6 * g / k:.2f} um")
    assert worst < 1e-13
    if k == 1e6:
        assert np.isclose(1e6 * x, -9.81, atol=1e-6)


# %% [markdown]
# Two free bodies on a soft ball joint. The class of the library expresses
# the gap in world axes, and the class below in the axes of the parent.

# %%
@dm.model
class GapInParent:
    """A ball joint whose function ignores a common rotation."""
    a: jax.Array
    b: jax.Array
    dim: int = dm.static(3)

    def __call__(self, parent, child):
        world = (child[1] + child[0] @ self.b
                 - parent[1] - parent[0] @ self.a)
        return parent[0].T @ world


pair = dm.Bodies(jnp.array([1.0, 2.0]), jnp.stack([
    dm.box_inertia(1.0, jnp.array([0.1, 0.2, 0.4])),
    dm.box_inertia(2.0, jnp.array([0.2, 0.3, 0.5]))]), 0.0)
on_a, on_b = jnp.array([0.0, 0.0, -0.2]), jnp.array([0.05, 0.0, 0.25])
together = (jnp.stack([jnp.eye(3)] * 2), jnp.stack([jnp.zeros(3),
                                                    on_a - on_b]))
spin = jnp.array([1.0, 2.0, -1.0, 0.3, 0.2, 0.1, -3.0, 1.0, 2.0, 0.0, 0.0,
                  0.0])


def angular_momentum(q, p):
    p = p.reshape(2, 6)
    return sum(q[0][i] @ p[i, :3] + jnp.cross(q[1][i], p[i, 3:])
               for i in (0, 1))


for name, joint, expected in (
        ("world axes", dm.BallJoint(on_a, on_b), 1.1e-4),
        ("axes of the parent", GapInParent(on_a, on_b), None)):
    phi = dm.Joints((joint,), ((0, 1),))
    p0 = dm.project_momentum(pair.group, pair, phi, together,
                             jax.grad(pair, argnums=1)(together, spin))
    poses, momenta, _ = jax.jit(lambda: dm.constrained_rollout(
        pair.group, dm.GroupDiscretized(pair, dm.Exponential(pair.group)),
        phi, together, p0, 0.01, 1000, compliance=1.0 / (0.01 * 1e3)))()
    total = np.array(jax.vmap(angular_momentum)(poses, momenta))
    change = np.abs(total - total[0]).max()
    print(f"soft ball joint, gap in {name}: the angular momentum of "
          f"{np.linalg.norm(total[0]):.2f} changes by {change:.1e} kg m^2/s")
    if expected:
        assert np.isclose(change, expected, rtol=0.05)
        assert np.isclose(np.linalg.norm(total[0]), 0.18, atol=0.005)
    else:
        assert change < 1e-12


# %%
def explicit_spring(x, v, h, k):
    v = v + h * (-g - k * x)
    return x + h * v, v


for h in (0.0019, 0.0021):
    x, v = 0.0, 0.0
    for _ in range(1000):
        x, v = explicit_spring(x, v, h, 1e6)
    print(f"explicit spring of 1e6 N/m, h = {1e3 * h:.1f} ms: |x| = "
          f"{abs(x):.1e} m after 1,000 steps")
    assert (abs(x) < 1e-3) == (h < 0.002)

# %%
figure = go.Figure()
time = 0.01 * np.arange(1, 2001)
angle = lambda xs: np.degrees(np.arctan2(xs[:, 0], -xs[:, 1]))
figure.add_scatter(x=time, y=angle(runs[0][1:]),
                   name="direction at the start (SHAKE)")
figure.add_scatter(x=time, y=angle(xs), name="direction at the end")
figure.update_layout(xaxis_title="time (s)", yaxis_title="angle (degrees)",
                     title="Two directions of the constraint impulse")
figure.show()
np.savez("tools/src/fig_chapter14.npz", start=angle(runs[0][1:]),
         end=angle(xs))
