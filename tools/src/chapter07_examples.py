# %% [markdown]
# # Chapter 7 examples: rotations in flat coordinates and on the group
#
# This notebook runs the experiments of
# [Chapter 7](https://thduynguyen.github.io/discrete-mechanics-book/chapter07):
# the integrator of Part I applied to a rigid body in Euler angles, the
# addition of a velocity to a rotation matrix, and numerical checks of the
# adjoint and coadjoint actions.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm

# %% [markdown]
# ## 1. A block in Euler angles (Section 1)
#
# A block of 1.2 kg with sides 0.3, 0.2 and 0.1 m has principal moments of
# inertia 0.005, 0.010 and 0.013 kg m^2. The class below satisfies the
# `Lagrangian` protocol of Part I with yaw, pitch and roll as flat
# coordinates.

# %%
inertia = dm.box_inertia(1.2, jnp.array([0.3, 0.2, 0.1]))
print("principal moments:", np.diag(np.array(inertia)))
assert np.allclose(np.diag(np.array(inertia)), [0.005, 0.010, 0.013])


def rotation(q):
    """The rotation matrix of yaw, pitch and roll."""
    (cy, cp, cr), (sy, sp, sr) = jnp.cos(q), jnp.sin(q)
    yaw = jnp.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    pitch = jnp.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    roll = jnp.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return yaw @ pitch @ roll


def body_velocity(q, v):
    R, R_dot = jax.jvp(rotation, (q,), (v,))
    return dm.vee(R.T @ R_dot)


@dm.model
class BlockInEulerAngles:
    inertia: jax.Array

    def __call__(self, q, v):
        omega = body_velocity(q, v)
        return 0.5 * omega @ self.inertia @ omega


block = BlockInEulerAngles(inertia)
conditions = {}
for pitch in (0.0, 1.0, 1.5, 1.57):
    M = dm.mass_matrix(block, jnp.array([0.3, pitch, 0.2]), jnp.zeros(3))
    conditions[pitch] = float(np.linalg.cond(M))
    print(f"pitch {pitch:4.2f}: condition number of M(q) = "
          f"{conditions[pitch]:.3g}")
assert np.isclose(conditions[0.0], 2.6, atol=0.01)
assert np.isclose(conditions[1.5], 315, atol=1)
assert np.isclose(conditions[1.57], 2.48e6, rtol=0.01)

# %% [markdown]
# ## 2. The integrator of Part I near gimbal lock (Section 1)
#
# The block turns at 5 rad/s about its body y axis. No torque acts, so the
# exact motion is a steady rotation. The initial roll angle decides how
# close the pitch comes to 90 degrees.

# %%
h, steps = 0.01, 200
Ld = dm.Discretized(block, dm.Midpoint())
spin = jnp.array([0.0, 5.0, 0.0])


def energy_error(roll):
    q0 = jnp.array([0.0, 0.0, roll])
    rates = jnp.linalg.solve(
        jax.jacfwd(lambda v: body_velocity(q0, v))(jnp.zeros(3)), spin)
    p0 = dm.momentum(block, q0, rates)
    qs, ps = jax.jit(lambda: dm.rollout(Ld, q0, p0, h, steps))()
    E = jax.vmap(lambda q, p: dm.energy(
        block, q, dm.velocity(block, q, p)))(qs, ps)
    return np.abs(np.array(E / E[0]) - 1.0)


errors = {}
for roll in (0.3, 0.1, 0.03, 0.01):
    error = energy_error(roll)
    broken = not np.all(np.isfinite(error))
    errors[roll] = np.inf if broken else error.max()
    first = int(np.argmax(~np.isfinite(error))) if broken else None
    print(f"initial roll {roll:4.2f}: largest relative energy error "
          + (f"not finite after step {first}" if broken
             else f"{error.max():.4f}"))
assert np.isclose(errors[0.3], 0.0022, atol=1e-4)
assert np.isclose(errors[0.1], 0.033, atol=1e-3)
assert np.isclose(errors[0.03], 0.13, atol=0.01)
assert errors[0.01] == np.inf      # the Newton iteration diverges
assert first < 100                 # within the first second

# %% [markdown]
# The step of Chapter 9 on the group of rotations has no singular
# orientation. It takes the same steps on the same block.

# %%
SO3 = dm.SO3()
on_group = dm.GroupDiscretized(dm.FreeRotation(inertia), dm.Cayley())
_, ps = jax.jit(lambda: dm.group_rollout(
    SO3, on_group, SO3.exp(jnp.array([0.01, 0.0, 0.0])), inertia @ spin, h,
    steps))()
E = 0.5 * jnp.einsum("ki,ij,kj->k", ps, jnp.linalg.inv(inertia), ps)
group_error = float(jnp.max(jnp.abs(E / E[0] - 1)))
print(f"on the group: largest relative energy error {group_error:.1e}")
assert group_error < 1e-13

# %% [markdown]
# ## 3. Adding a velocity to a rotation matrix (Section 1)
#
# The update $R_{k+1} = R_k + h \dot{R}_k$ leaves the group of rotations. At
# 1 rad/s and $h = 0.01$ s, the matrix stretches the block.

# %%
R, W = np.eye(3), np.array(dm.hat(jnp.array([0.0, 0.0, 1.0])))
for _ in range(1000):
    R = R + 0.01 * R @ W
stretch = np.linalg.norm(R[:, 0])
print(f"after 1000 steps the first column of R has length {stretch:.4f}")
assert np.isclose(stretch, 1.051, atol=1e-3)

# %% [markdown]
# ## 4. Body and world velocities (Section 3)
#
# The matrix `Ad(q)` turns the body velocity into the world velocity of the
# same motion. Here $q(t) = q_0 \exp(t v)$ on SE(3), and the world velocity
# is read off $\dot{q} q^{-1}$.

# %%
SE3 = dm.SE3()
key = jax.random.key(0)
w, v, p = jax.random.normal(key, (3, 6))
q0 = SE3.exp(w)


def matrix(q):
    """The 4 x 4 matrix of a rigid transformation."""
    top = jnp.concatenate([q[0], q[1][:, None]], axis=1)
    return jnp.concatenate([top, jnp.array([[0.0, 0.0, 0.0, 1.0]])])


T, T_dot = jax.jvp(
    lambda t: matrix(SE3.compose(q0, SE3.exp(t * v))), (0.0,), (1.0,))
world = T_dot @ jnp.linalg.inv(T)
world = jnp.concatenate([dm.vee(world[:3, :3]), world[:3, 3]])
assert np.allclose(world, SE3.Ad(q0) @ v)
print("Ad(q) v equals the world velocity")

# The power p . v has the same value in both frames.
p_world = dm.world_momentum(SE3, q0, p)
assert np.isclose(p_world @ world, p @ v)
print(f"power in the body frame {float(p @ v):.6f}, "
      f"in the world frame {float(p_world @ world):.6f}")

# %% [markdown]
# ## 5. A constant world momentum seen from the body (Section 4)
#
# Along any motion of the body, a momentum that is constant in the world
# frame changes in the body frame at the rate $\mathrm{ad}_v^\top p$.

# %%
for group in (SO3, SE3, dm.body_group()):
    k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
    q = group.exp(jax.random.normal(k1, (group.dim,)))
    velocity = jax.random.normal(k2, (group.dim,))
    fixed = jax.random.normal(k3, (group.dim,))

    def seen_from_body(t):
        return group.Ad(group.compose(q, group.exp(t * velocity))).T @ fixed

    p_body, p_dot = jax.jvp(seen_from_body, (0.0,), (1.0,))
    assert np.allclose(p_dot, dm.ad(group, velocity).T @ p_body)
    print(f"{type(group).__name__:8s} dp/dt = ad_v^T p")
assert np.allclose(dm.ad(SO3, v[:3]), dm.hat(v[:3]))
