"""Mechanisms: rigid bodies on SO(3) x R^3 connected by joints
(Chapters 15 to 17).

The configuration of n bodies is an element of Power(body_group(), n): the
pair (R, x) with shapes (n, 3, 3) and (n, 3). Velocities and momenta have
shape (6 n,), with six numbers (rotation, translation) per body.
"""
import jax
import jax.numpy as jnp
from jax import Array

from .constraints import Hinge
from .forces import NoForce
from .groups import Exponential, Power, body_group
from .integrator import NEWTON_ITERATIONS
from .lie import GroupDiscretized, between, group_D1, group_D2
from .protocols import Joint, Lagrangian, LieGroup
from .rigid import RigidBody, box_inertia
from .tree import model, static

WORLD = -1


def world_pose():
    """The pose of the fixed world, used as the parent of a base joint."""
    return jnp.eye(3), jnp.zeros(3)


@model
class Bodies:
    """The Lagrangian of n rigid bodies: the sum of their Lagrangians."""
    m: Array                                   # shape (n,)
    inertia: Array                             # shape (n, 3, 3)
    g: float = 9.81

    @property
    def n(self) -> int:
        return self.m.shape[0]

    @property
    def group(self) -> Power:
        return Power(body_group(), self.n)

    def body(self, i) -> RigidBody:
        return RigidBody(self.m[i], self.inertia[i], self.g)

    def __call__(self, q, v: Array) -> Array:
        one = lambda m, inertia, pose, w: RigidBody(m, inertia, self.g)(
            pose, w)
        return jnp.sum(jax.vmap(one)(self.m, self.inertia, q,
                                     v.reshape(self.n, 6)))


def pose_of(q, i: int):
    """The pose of body i, or the world pose for i = WORLD."""
    return world_pose() if i == WORLD else (q[0][i], q[1][i])


@model
class Joints:
    """All joints of a mechanism, stacked into one constraint phi(q).

    `pairs[j]` is (parent, child) of joint j; the parent may be WORLD.
    """
    joints: tuple
    pairs: tuple = static()

    @property
    def dim(self) -> int:
        return sum(joint.dim for joint in self.joints)

    def __call__(self, q) -> Array:
        return jnp.concatenate([
            joint(pose_of(q, parent), pose_of(q, child))
            for joint, (parent, child) in zip(self.joints, self.pairs)])


@model
class JointTorques:
    """The discrete force of motors that turn child against parent.

    The motor of joint j applies the torque u[j] about `axes[j]`, fixed in
    the parent, to the child and the opposite torque to the parent.
    """
    axes: Array                                # shape (joints, 3)
    pairs: tuple = static()

    def _impulse(self, q, h, u):
        torque = jnp.zeros((q[0].shape[0], 6))
        for j, (parent, child) in enumerate(self.pairs):
            world = pose_of(q, parent)[0] @ self.axes[j] * u[j]
            torque = torque.at[child, :3].add(q[0][child].T @ world)
            if parent != WORLD:
                torque = torque.at[parent, :3].add(-q[0][parent].T @ world)
        return 0.5 * h * torque.reshape(-1)

    def left(self, q0, q1, h, u) -> Array:
        return self._impulse(q0, h, u)

    def right(self, q0, q1, h, u) -> Array:
        return self._impulse(q1, h, u)


def _displaced(pose, e):
    """The pose of one body moved by e in R^6."""
    group = body_group()
    return group.compose(pose, group.exp(e))


def joint_jacobians(joint: Joint, parent, child):
    """The Jacobians of phi with respect to both poses: (dim, 6) each."""
    zero = jnp.zeros(6)
    return (jax.jacfwd(lambda e: joint(_displaced(parent, e), child))(zero),
            jax.jacfwd(lambda e: joint(parent, _displaced(child, e)))(zero))


def tree_solve(Z, r, joints):
    """Solve the linear system of a Newton iteration on a tree of joints.

    Body b has the block Z[b] and the residual r[b]. Its joint is given by
    (parent, A, B, A1, B1, c), with the Jacobians A, B of the parent and the
    child at the start of the step, A1, B1 at its end, and c = -phi:

        Z[b] e[b] = r[b] + B^T lam[b] + sum over children j of A_j^T lam[j],
        A1 e[parent] + B1 e[b] = c.

    Bodies are numbered so that parents come first. Eliminating a leaf adds
    a matrix to the block of its parent, so the cost is linear in n.
    """
    n = len(joints)
    Z, r = [Z[b] for b in range(n)], [r[b] for b in range(n)]
    saved = [None] * n
    for b in reversed(range(n)):                      # from leaves to root
        parent, A, B, A1, B1, c = joints[b]
        Y, y = jnp.linalg.solve(Z[b], B.T), jnp.linalg.solve(Z[b], r[b])
        S, s = B1 @ Y, c - B1 @ y
        saved[b] = Y, y, S, s
        if parent != WORLD and S.size:
            Z[parent] = Z[parent] + A.T @ jnp.linalg.solve(S, A1)
            r[parent] = r[parent] + A.T @ jnp.linalg.solve(S, s)
    e, lam = [None] * n, [None] * n
    for b in range(n):                                # from root to leaves
        parent, _, _, A1, _, _ = joints[b]
        Y, y, S, s = saved[b]
        if parent != WORLD:
            s = s - A1 @ e[parent]
        lam[b] = jnp.linalg.solve(S, s) if S.size else s
        e[b] = y + Y @ lam[b]
    return jnp.stack(e), lam


def tree_step(bodies: Bodies, joints: Joints, q0, p0: Array, h: float,
              force=NoForce(), u: Array = 0.0, psi=Exponential(body_group()),
              iterations: int = NEWTON_ITERATIONS):
    """The constrained step for a tree of bodies, with one joint per body.

    Joint b must have body b as its child, and parents must have smaller
    numbers than their children. A free body has the joint `Free`. Returns
    (q1, p1, lam), with lam a list of one impulse vector per joint.
    """
    n, one, pairs = bodies.n, body_group(), joints.pairs
    assert all(child == b and parent < b
               for b, (parent, child) in enumerate(pairs))
    index = jnp.arange(n)

    def derivative(which, q, r):
        def single(i, a, b):
            return which(one, GroupDiscretized(bodies.body(i), psi), a, b, h)
        return jax.vmap(single)(index, q, r)

    def block(i, a, b):
        moved = lambda e: group_D1(one, GroupDiscretized(bodies.body(i), psi),
                                   a, one.compose(b, one.exp(e)), h)
        return -jax.jacfwd(moved)(jnp.zeros(6))

    applied = lambda f: jnp.broadcast_to(f, (6 * n,)).reshape(n, 6)
    ends = lambda q, pair: (pose_of(q, pair[0]), pose_of(q, pair[1]))
    start = [joint_jacobians(joint, *ends(q0, pair))
             for joint, pair in zip(joints.joints, pairs)]

    def newton(state, _):
        q1, lam = state
        r = (p0.reshape(n, 6) + derivative(group_D1, q0, q1)
             + applied(force.left(q0, q1, h, u)))
        system = []
        for b, (joint, pair) in enumerate(zip(joints.joints, pairs)):
            A, B = start[b]
            r = r.at[b].add(B.T @ lam[b])
            if pair[0] != WORLD:
                r = r.at[pair[0]].add(A.T @ lam[b])
            system.append((pair[0], A, B,
                           *joint_jacobians(joint, *ends(q1, pair)),
                           -joint(*ends(q1, pair))))
        e, change = tree_solve(jax.vmap(block)(index, q0, q1), r, system)
        return (jax.vmap(_displaced)(q1, e),
                [a + b for a, b in zip(lam, change)]), None

    zero = [jnp.zeros(joint.dim) for joint in joints.joints]
    (q1, lam), _ = jax.lax.scan(newton, (q0, zero), None, length=iterations)
    p1 = derivative(group_D2, q0, q1) + applied(force.right(q0, q1, h, u))
    return q1, p1.reshape(-1), lam


# Minimal coordinates (Chapter 15). The map varphi takes joint coordinates r to
# an element q = varphi(r) of the group. The coordinates are an array, or an
# element of a second group `source`, such as a base pose with joint angles.

def _moved(source, r, w: Array):
    """The coordinates r displaced by w."""
    return r + w if source is None else source.compose(r, source.exp(w))


def kinematic_jacobian(group: LieGroup, varphi, r, source=None) -> Array:
    """The matrix P with varphi(r exp(w)) = varphi(r) exp(P w + ...)."""
    q, n = varphi(r), r.shape[0] if source is None else source.dim
    return jax.jacfwd(lambda w: group.log(
        between(group, q, varphi(_moved(source, r, w)))))(jnp.zeros(n))


@model
class Restricted:
    """The Lagrangian in joint coordinates: L(varphi(r), P(r) rdot)."""
    lagrangian: Lagrangian
    varphi: object
    group: object = static()
    source: object = static(None)

    def __call__(self, r, rdot: Array) -> Array:
        q = self.varphi(r)
        v = jax.jvp(lambda s: self.group.log(between(
            self.group, q, self.varphi(_moved(self.source, r, s * rdot)))),
            (0.0,), (1.0,))[1]
        return self.lagrangian(q, v)


@model
class Reduced:
    """The discrete Lagrangian of a group in joint coordinates."""
    Ld: object
    varphi: object

    def __call__(self, r0, r1, h: float) -> Array:
        return self.Ld(self.varphi(r0), self.varphi(r1), h)


@model
class HingeTree:
    """Forward kinematics of a tree of hinges, one hinge per body.

    Hinge i turns body i about `axes[i]` relative to body `parents[i]`, or
    relative to the root pose for WORLD. The hinge is at `a[i]` in the parent
    and at `b[i]` in body i. Parents have smaller numbers than children.
    """
    a: Array                                   # shape (n, 3)
    b: Array
    axes: Array
    parents: tuple = static()

    @property
    def joints(self) -> Joints:
        """The same tree as constraints between poses."""
        return Joints(tuple(Hinge(*row) for row in zip(self.a, self.b,
                                                       self.axes)),
                      tuple((p, i) for i, p in enumerate(self.parents)))

    def __call__(self, angles: Array, root=None):
        exp = body_group().first.exp
        poses = {WORLD: world_pose() if root is None else root}
        for i, parent in enumerate(self.parents):
            R, x = poses[parent]
            turned = R @ exp(self.axes[i] * angles[i])
            poses[i] = turned, x + R @ self.a[i] - turned @ self.b[i]
        ordered = [poses[i] for i in range(len(self.parents))]
        return (jnp.stack([R for R, _ in ordered]),
                jnp.stack([x for _, x in ordered]))


@model
class FloatingBase:
    """A free body 0 that carries a tree of hinges, with q = (pose, angles)."""
    tree: HingeTree

    def __call__(self, q):
        base, angles = q
        R, x = self.tree(angles, base)
        return (jnp.concatenate([base[0][None], R]),
                jnp.concatenate([base[1][None], x]))


def rod_chain(lengths, masses, axes, width: float = 0.05, g: float = 9.81):
    """A serial chain of uniform square rods, hanging along -z at angle 0.

    Returns its bodies and its tree of hinges.
    """
    lengths, masses = jnp.asarray(lengths), jnp.asarray(masses)
    n = lengths.shape[0]
    inertia = jnp.stack([box_inertia(m, jnp.array([width, width, length]))
                         for m, length in zip(masses, lengths)])
    down = jnp.array([0.0, 0.0, -0.5])
    a = jnp.concatenate([jnp.zeros((1, 3)), lengths[:-1, None] * down])
    tree = HingeTree(a, -lengths[:, None] * down, jnp.asarray(axes),
                     (WORLD,) + tuple(range(n - 1)))
    return Bodies(masses, inertia, g), tree
