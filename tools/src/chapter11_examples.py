# %% [markdown]
# # Chapter 11 examples: Lie groups as protocols
#
# This notebook runs the code of
# [Chapter 11](https://thduynguyen.github.io/discrete-mechanics-book/chapter11):
# the protocols `LieGroup` and `Retraction`, the classes that satisfy them,
# and one step function for every group. It also checks the formulas of
# [Appendix B](https://thduynguyen.github.io/discrete-mechanics-book/appendix-b)
# against automatic differentiation.

# %%
import jax
import jax.numpy as jnp
import numpy as np

import dmech as dm
from dmech.groups import cosc, tanc

# %% [markdown]
# ## 1. The classes satisfy their protocols (Sections 2 and 3)

# %%
SO3, SE3, pair = dm.SO3(), dm.SE3(), dm.body_group()
groups = {"R^4": dm.Euclidean(4), "SO(3)": SO3, "SE(3)": SE3,
          "SO(3) x R^3": pair, "(SO(3) x R^3)^2": dm.Power(pair, 2)}
for group in groups.values():
    assert isinstance(group, dm.LieGroup)
for psi in (dm.Exponential(SE3), dm.Cayley(),
            dm.PairRetraction(dm.Cayley(), dm.Exponential(dm.Euclidean(3)))):
    assert isinstance(psi, dm.Retraction)
print("every class satisfies its protocol")

# %% [markdown]
# ## 2. The laws of a group, checked for every class (Section 2)

# %%
def same(a, b, atol=1e-12):
    return all(np.allclose(x, y, rtol=0, atol=atol)
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


for name, group in groups.items():
    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    w, e = 0.4 * jax.random.normal(k1, (group.dim,)), \
        0.3 * jax.random.normal(k2, (group.dim,))
    a = group.exp(w)
    b = group.exp(0.4 * jax.random.normal(k3, (group.dim,)))
    assert same(group.compose(a, group.inverse(a)), group.identity())
    assert same(group.log(a), w)
    conjugate = group.compose(group.compose(a, group.exp(e)),
                              group.inverse(a))
    assert same(conjugate, group.exp(group.Ad(a) @ e))
    assert same(group.Ad(group.compose(a, b)), group.Ad(a) @ group.Ad(b))
    print(f"{name:16s} dim {group.dim:2d}: inverse, logarithm and adjoint")

# %% [markdown]
# ## 3. Derived operations equal the closed forms (Appendix B)
#
# `ad` and `tangent` are written once for every group. On SO(3) and SE(3)
# they reproduce the formulas of Appendix B.

# %%
key = jax.random.key(1)
v = jax.random.normal(key, (6,))
W, N, zero = dm.hat(v[:3]), dm.hat(v[3:]), jnp.zeros((3, 3))
assert same(dm.ad(SO3, v[:3]), W)
assert same(dm.ad(SE3, v), jnp.block([[W, zero], [N, W]]))

for scale in (1.0, 1e-3, 0.0):
    w = scale * v[:3]
    W, s, eye = dm.hat(w), jnp.dot(w, w), jnp.eye(3)
    exponential = dm.tangent(dm.Exponential(SO3), w)
    assert same(exponential, eye - cosc(s) * W + tanc(s) * W @ W, 1e-10)
    cayley = dm.tangent(dm.Cayley(), w)
    assert same(cayley, (eye - 0.5 * W) / (1 + 0.25 * s), 1e-10)
    assert same(jnp.linalg.inv(cayley),
                eye + 0.5 * W + 0.25 * jnp.outer(w, w), 1e-10)
    assert same(dm.Cayley()(w),
                jnp.linalg.solve(eye - 0.5 * W, eye + 0.5 * W))
    assert same(dm.Cayley().inverse(dm.Cayley()(w)), w)
print("ad and d psi equal their closed forms, also at zero")

# The tangent of exp and Ad satisfy dexp_{-w} = Ad(exp(w)) dexp_w.
for group in (SO3, SE3):
    w = 0.7 * v[:group.dim]
    exp = dm.Exponential(group)
    assert same(dm.tangent(exp, -w),
                group.Ad(group.exp(w)) @ dm.tangent(exp, w), 1e-10)

# %% [markdown]
# ## 4. One step function for every group (Section 5)

# %%
m = 1.2
inertia = dm.box_inertia(m, jnp.array([0.3, 0.2, 0.1]))
body = dm.RigidBody(m, inertia)
step = jax.jit(dm.group_step, static_argnums=(0,))
h = 0.01

flat = dm.Euclidean(2)
Ld = dm.GroupDiscretized(dm.DoublePendulum(), dm.Exponential(flat))
q, p = jnp.array([2.0, 1.0]), jnp.zeros(2)
a = step(flat, Ld, q, p, h)
b = dm.step(dm.Discretized(dm.DoublePendulum(), dm.Trapezoid()), q, p, h)
assert same(a, b, 1e-13)
print("R^2:         the step of Chapter 5")

p0 = jnp.concatenate([inertia @ jnp.array([1.0, 10.0, 2.0]),
                      m * jnp.array([1.0, 0.0, 3.0])])
q0 = pair.identity()
for name, group in (("SE(3)", SE3), ("SO(3) x R^3", pair)):
    Ld = dm.GroupDiscretized(body, dm.Exponential(group))
    q1, p1 = step(group, Ld, q0, p0, h)
    residual = p0 + dm.group_D1(group, Ld, q0, q1, h)
    print(f"{name:12s} residual of the momentum equation "
          f"{float(jnp.abs(residual).max()):.1e}")
    assert float(jnp.abs(residual).max()) < 1e-13

# %% [markdown]
# Newton's method roughly squares the residual at each iteration. The block
# spins and its centre rests.

# %%
Ld = dm.GroupDiscretized(dm.FreeRotation(inertia), dm.Exponential(SO3))
history = []
for n in range(1, 6):
    R1, _ = dm.group_step(SO3, Ld, q0[0], p0[:3], h, iterations=n)
    residual = p0[:3] + dm.group_D1(SO3, Ld, q0[0], R1, h)
    history.append(float(jnp.linalg.norm(residual)
                         / jnp.linalg.norm(p0[:3])))
    print(f"{n} iterations: relative residual {history[-1]:.1e}")
assert np.isclose(history[0], 3.9e-3, rtol=0.02)
assert np.isclose(history[1], 4.8e-7, rtol=0.02)
assert history[2] < 1e-14
Ld = dm.GroupDiscretized(body, dm.Exponential(pair))

# %% [markdown]
# ## 5. A batch of bodies (Section 5)
#
# `jax.vmap` maps the rollout over 1,000 initial spins.

# %%
spins = 10.0 * jax.random.normal(jax.random.key(2), (1000, 3))


def final_momentum(spin):
    p = jnp.concatenate([inertia @ spin, jnp.zeros(3)])
    q, ps = dm.group_rollout(pair, Ld, q0, p, h, 100, iterations=6)
    end = jax.tree.map(lambda leaf: leaf[-1], q)
    return dm.world_momentum(SO3, end[0], ps[-1, :3]), inertia @ spin


after, before = jax.jit(jax.vmap(final_momentum))(spins)
drift = float(jnp.abs(after - before).max())
print(f"1,000 bodies, 100 steps: largest change of the world angular "
      f"momentum {drift:.1e}")
assert drift < 1e-13

# %% [markdown]
# ## 6. The formulas of Appendix B
#
# Every closed form is compared with the matrix exponential or with an
# automatic derivative at 20 random arguments.

# %%
from jax.scipy.linalg import expm

from dmech.groups import hat, vee
from dmech.lie import ad, tangent

I, zero, worst = jnp.eye(3), jnp.zeros((3, 3)), {}
quaternion, cayley = dm.UnitQuaternion(), dm.Cayley()


def compare(name, a, b):
    worst[name] = max(worst.get(name, 0.0), float(jnp.abs(a - b).max()))


def d_exp(w):
    """The tangent of the exponential map of SO(3)."""
    t, W = jnp.linalg.norm(w), hat(w)
    return I - (1 - jnp.cos(t)) / t**2 * W + (t - jnp.sin(t)) / t**3 * W @ W


def d_exp_inverse(w):
    t, W = jnp.linalg.norm(w), hat(w)
    c = 1 / t**2 - (1 + jnp.cos(t)) / (2 * t * jnp.sin(t))
    return I + 0.5 * W + c * W @ W


def block(w, rho):
    """The block B(w, rho) of the tangent of SE(3)."""
    t, W, P = jnp.linalg.norm(w), hat(w), hat(rho)
    b1 = (t - jnp.sin(t)) / t**3
    b2 = (1 - t**2 / 2 - jnp.cos(t)) / t**4
    b3 = (t - jnp.sin(t) - t**3 / 6) / t**5
    return (0.5 * P + b1 * (W @ P + P @ W + W @ P @ W)
            - b2 * (W @ W @ P + P @ W @ W - 3 * W @ P @ W)
            - 0.5 * (b2 - 3 * b3) * (W @ P @ W @ W + W @ W @ P @ W))


for w, u, x, rho, pi, P in jax.random.normal(jax.random.key(5), (20, 6, 3)):
    t, W, R = jnp.linalg.norm(w), hat(w), SO3.exp(u)
    # Section 2: rotations
    compare("hat", W @ u, jnp.cross(w, u))
    compare("rotated hat", R @ W @ R.T, hat(R @ w))
    compare("square of hat", W @ W, jnp.outer(w, w) - t**2 * I)
    compare("bracket", W @ hat(u) - hat(u) @ W, hat(jnp.cross(w, u)))
    turned = I + jnp.sin(t) / t * W + (1 - jnp.cos(t)) / t**2 * W @ W
    compare("exp", turned, expm(W))
    a = vee(turned - turned.T)
    angle = jnp.arctan2(0.5 * jnp.linalg.norm(a), 0.5 * (jnp.trace(turned) - 1))
    compare("log", angle / (2 * jnp.sin(angle)) * a, SO3.log(turned))
    compare("d exp", d_exp(w), tangent(dm.Exponential(SO3), w))
    compare("inverse of d exp", d_exp(w) @ d_exp_inverse(w), I)
    # Section 3: the Cayley map and quaternions
    n, C = 1 + t**2 / 4, cayley(w)
    compare("cay", C, I + (W + 0.5 * W @ W) / n)
    compare("inverse of cay", 2 / (1 + jnp.trace(C)) * vee(C - C.T), w)
    compare("d cay", (I - 0.5 * W) / n, tangent(cayley, w))
    compare("inverse of d cay", (I - 0.5 * W) / n @ (
        I + 0.5 * W + 0.25 * jnp.outer(w, w)), I)
    compare("quaternion exp", quaternion.exp(w), jnp.concatenate(
        [jnp.cos(t / 2)[None], jnp.sin(t / 2) / t * w]))
    turning = jax.jacfwd(lambda s: quaternion.compose(
        quaternion.exp(u), quaternion.exp(s * w)))(0.0)
    compare("quaternion rate", turning, 0.5 * quaternion.compose(
        quaternion.exp(u), jnp.concatenate([jnp.zeros(1), w])))
    # Section 4: rigid motions
    v, wrench = jnp.concatenate([w, rho]), jnp.concatenate([pi, P])
    both = expm(jnp.block([[W, rho[:, None]], [jnp.zeros((1, 4))]]))
    compare("SE(3) exp", SE3.exp(v)[1], both[:3, 3])
    compare("SE(3) d exp of the angle", d_exp(-w) @ rho, both[:3, 3])
    Ad = jnp.block([[R, zero], [hat(x) @ R, R]])
    compare("Ad", Ad, SE3.Ad((R, x)))
    compare("ad", jnp.block([[W, zero], [hat(rho), W]]), ad(SE3, v))
    compare("Ad transposed", Ad.T @ wrench, jnp.concatenate(
        [R.T @ (pi - jnp.cross(x, P)), R.T @ P]))
    compare("ad transposed", ad(SE3, v).T @ wrench, jnp.concatenate(
        [jnp.cross(pi, w) + jnp.cross(P, rho), jnp.cross(P, w)]))
    compare("SE(3) d exp", jnp.block([[d_exp(w), zero],
                                      [block(-w, -rho), d_exp(w)]]),
            tangent(dm.Exponential(SE3), v))
print(", ".join(f"{name} {gap:.0e}" for name, gap in worst.items()))
assert max(worst.values()) < 1e-13

# %% [markdown]
# Near zero, the closed forms lose their digits. The series of the library do
# not.

# %%
angles = np.linspace(0.9e-6, 1.1e-6, 1001)
values = (angles - np.sin(angles)) / angles**3
error = np.abs(6 * values - 1).max()
print(f"(t - sin t) / t^3 near t = 1e-6: relative error up to {error:.0e}; "
      f"at t = 1e-8: {(1e-8 - np.sin(1e-8)) / 1e-8**3}")
assert 3e-4 < error < 8e-4 and 1e-8 - np.sin(1e-8) == 0.0
assert np.allclose(jax.vmap(tanc)(jnp.array(angles)**2), 1 / 6, rtol=1e-12)
