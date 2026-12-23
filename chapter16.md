---
numbering:
  enumerator: 16.%s
---
# Chapter 16: Constraints and joints in code

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A chain of 16 rods connected by hinges has 96 pose variables and 80 joint
impulses. Solved as one dense linear system, a time step takes 3.5 ms on a
laptop. The same step takes 0.4 ms when the solver visits the rods one after
the other, from the free end to the fixed end. From 8 to 16 rods, the second
time doubles and the first grows by a factor of six. A robot with a mobile
base, two arms and two hands can have more than fifty joints, so the
difference decides how fast such a robot can be simulated.

In this chapter, we turn the constrained step of [Chapter 13](chapter13.md)
into code. We add two protocols to those of Parts I and II, one for a
constraint and one for a joint, and write the step twice: once in twenty lines
for any constraint, and once for mechanisms whose joints form a tree. The two
versions test each other. We assume Chapter 13, the list of joints in [Chapter
14](chapter14.md), and [Chapter 11](chapter11.md). Readers who want to run the
code can start from the companion notebook
[chapter16_examples.ipynb](chapter16_examples.ipynb).

## 1. From mathematical objects to protocols

The step of Chapter 13 contains one object that Part II does not have, the
function $\phi$. Its derivative along the group and its multipliers follow
from it. We want the code to have the same economy: a user writes $\phi$ and
nothing else, and the library derives the rest.

Two protocols and six classes of joints express the mechanisms of Part III:

:::{div}
:class: keys-2
| Mathematical object | Protocol | Operations | Classes |
|---|---|---|---|
| Constraint $\phi(q)$ | `Constraint` | `phi.dim`, `phi(q)` | `Joints`, or a user's class |
| Joint $\phi(q_a, q_b)$ | `Joint` | `joint.dim`, `joint(parent, child)` | `Rod`, `BallJoint`, `Hinge`, `Slider`, `Weld`, `Free` |
| Poses of $n$ bodies | `LieGroup` | as in Chapter 11 | `Power(body_group(), n)` |
| Lagrangian of $n$ bodies | `Lagrangian` | `L(q, v)` | `Bodies` |
| Motor torques | `DiscreteForce` | `left`, `right` | `JointTorques` |
| Forward kinematics $\varphi(r)$ | none | `varphi(r)` | `HingeTree`, `FloatingBase` |
:::

The classes are in `dmech/constraints.py` and `dmech/mechanism.py`. Section 2
defines the constraint and its Jacobian, Section 3 the joints, Section 4 the
dense step, and Section 5 the step for a tree. Section 6 lists the tests.

## 2. Constraint

The step asks a constraint for its number of equations and for their values.
The number must be known before the code runs, because JAX compiles for arrays
of fixed shape. The values depend on the configuration. The protocol contains
these two operations:

```python
@runtime_checkable
class Constraint(Protocol):
    """A holonomic constraint phi(q) = 0 with `dim` equations."""

    @property
    def dim(self) -> int: ...

    def __call__(self, q: Element) -> Array: ...
```

The argument `q` is an element of any group. The result has shape `(dim,)`.
The rod of the pendulum in Chapter 13 satisfies the protocol with three lines:

```python
@dm.model
class OnCircle:
    """phi(q) = |q| - length: a rod from the origin."""
    length: float = 1.0
    dim: int = dm.static(1)

    def __call__(self, q):
        return jnp.array([jnp.linalg.norm(q) - self.length])
```

The Jacobian along the group comes from automatic differentiation:

```python
def constraint_jacobian(group: LieGroup, phi, q: Element) -> Array:
    """The matrix J with phi(q exp(eta)) = phi(q) + J eta + ..."""
    return jax.jacfwd(lambda e: phi(group.compose(q, group.exp(e))))(
        jnp.zeros(group.dim))
```

The function is [](#chapter13-eq-jacobian), line for line: it displaces `q` by
`exp(e)` and differentiates at `e = 0`. A user never writes a Jacobian. The
closed forms of [](#chapter14-eq-joint-jacobian) serve as tests, and in the
notebook of Chapter 14 the two agree to $10^{-14}$.

A mechanism needs many constraints, each between two bodies. Writing them as
one function of all poses would repeat the same code for each pair, so the
library separates the joint from the bodies that it connects.

## 3. Joint

A hinge does not know which bodies it connects. It relates two poses, and the
mechanism decides whose. We want a joint to be a function of two poses, so
that the same class serves an elbow, a door and a wheel. The second protocol
has the form of the first with two arguments:

```python
@runtime_checkable
class Joint(Protocol):
    """A constraint between the poses of a parent and a child body."""

    @property
    def dim(self) -> int: ...

    def __call__(self, parent: Element, child: Element) -> Array: ...
```

Each row of the table of joints in Chapter 14 becomes one class. The hinge
returns the gap between its two anchor points and the tilt of its axis:

```python
@model
class Hinge:
    """A ball joint whose bodies share one axis."""
    a: Array
    b: Array
    axis: Array
    dim: int = static(5)

    def __call__(self, parent, child) -> Array:
        point = anchor(child, self.b) - anchor(parent, self.a)
        tilt = normals(self.axis) @ parent[0].T @ child[0] @ self.axis
        return jnp.concatenate([point, tilt])
```

A pose is the pair `(R, x)`, which makes `parent[0]` a rotation matrix. The
function `anchor(pose, a)` returns `x + R @ a`, and `normals(axis)` returns
the matrix $N$. The points and the axis are ordinary arrays, which allows a
user to differentiate a simulation with respect to them.

The class `Joints` connects joints to bodies and is itself a constraint:

```python
@model
class Joints:
    """All joints of a mechanism, stacked into one constraint phi(q)."""
    joints: tuple
    pairs: tuple = static()

    @property
    def dim(self) -> int:
        return sum(joint.dim for joint in self.joints)

    def __call__(self, q) -> Array:
        return jnp.concatenate([
            joint(pose_of(q, parent), pose_of(q, child))
            for joint, (parent, child) in zip(self.joints, self.pairs)])
```

Entry `j` of `pairs` holds the numbers of the parent and the child of joint
`j`. The number `WORLD` stands for the fixed world and has the identity pose.
A body without a joint gets the class `Free`, which has zero equations. The
pairs are static, because the structure of the mechanism determines the shape
of the equations.

The bodies satisfy the protocols of Part II without new code. The poses of $n$
bodies form the group `Power(body_group(), n)`, and the class `Bodies` adds
the Lagrangians of the single bodies. With a group, a discrete Lagrangian and
a constraint, everything that the step needs is in place.

## 4. The constrained step

Chapter 11 solved a step with one Newton iteration for the configuration. The
constrained step has two kinds of unknowns, a group element that is updated by
a product and an array of impulses that is updated by a sum. The function that
solves for both is short enough to print:

```python
def constrained_step(group, Ld, phi, q0, p0, h, force=NoForce(), u=0.0,
                     compliance=0.0, iterations=NEWTON_ITERATIONS):
    d = group.dim
    J0 = constraint_jacobian(group, phi, q0)

    def residual(q1, lam):
        balance = (p0 + group_D1(group, Ld, q0, q1, h)
                   + force.left(q0, q1, h, u) + J0.T @ lam)
        return jnp.concatenate([balance, phi(q1) + compliance * lam])

    def newton(state, _):
        q1, lam = state

        def shifted(z):
            return residual(group.compose(q1, group.exp(z[:d])), lam + z[d:])

        z = jnp.linalg.solve(jax.jacfwd(shifted)(jnp.zeros(d + phi.dim)),
                             -residual(q1, lam))
        return (group.compose(q1, group.exp(z[:d])), lam + z[d:]), None

    start = (q0, jnp.zeros(phi.dim))
    (q1, lam), _ = jax.lax.scan(newton, start, None, length=iterations)
    p1 = group_D2(group, Ld, q0, q1, h) + force.right(q0, q1, h, u)
    return q1, p1, lam
```

The two entries of `residual` are the first two lines of
[](#chapter13-eq-step). The last line before the return is the third. The
matrix `J0` is computed once, at the known configuration, because the impulse
acts there. The array `z` contains the displacement $e$ and the change
$\Delta\lambda$ of [](#chapter13-eq-saddle), and `jacfwd` builds the block
matrix of that system. Its first row has the opposite sign on both sides,
which leaves the solution as it is. A positive `compliance` fills its block of
zeros.

The function accepts every group and every constraint. It runs the pendulum on
$\mathbb{R}^2$, the double pendulum of SHAKE on $\mathbb{R}^4$, a door on two
hinges and the four-bar linkage of [Chapter 15](chapter15.md) in joint
coordinates. The names in the listing have no type annotations to keep it
short; the source file has them.

A second function projects a momentum onto the velocities that the constraint
allows:

```python
def project_momentum(group, lagrangian, phi, q, p):
    """Add impulses J^T mu so that the velocity M^{-1} p satisfies J v = 0."""
    J = constraint_jacobian(group, phi, q)
    M = jax.hessian(lagrangian, argnums=1)(q, jnp.zeros(group.dim))
    mu = jnp.linalg.solve(J @ jnp.linalg.solve(M, J.T),
                          -J @ jnp.linalg.solve(M, p))
    return p + J.T @ mu
```

It is [](#chapter13-eq-projection), and with it the step becomes RATTLE.

The dense step treats all unknowns as coupled. For the 16 rods, it factorizes
a matrix with 176 rows, although each rod interacts with two neighbours only.
The time grows with the cube of the number of bodies. Section 5 uses the
neighbourhood to avoid this.

## 5. Elimination along the tree of a mechanism

The Newton matrix of a mechanism has a zero block for every pair of bodies
that no joint connects. For a base with two arms of two links, 27% of its
entries can differ from zero, and for a long chain the fraction tends to zero.
We want to solve the linear system with work proportional to the number of
bodies.

The linear system couples each body to its joints and each joint to its two
bodies ([](#fig-joint-graph)):

(chapter16-eq-system)=
$$
Z_b\, e_b = r_b + B_b^\top \lambda_b + \sum_{j \text{ child of } b} A_j^\top \lambda_j,
\qquad
A_b'\, e_a + B_b'\, e_b = c_b .
$$

Body $b$ has the displacement $e_b$, the block $Z_b$, about $M_b / h$, and the
residual $r_b$ of its momentum balance, which contains the current impulses.
Joint $b$ connects body $b$ to its parent $a$, and $\lambda_b$ stands for the
change $\Delta\lambda_b$ of its impulse in this iteration. The matrices $A_b$
and $B_b$ are its Jacobians for the parent and the child at $q_k$, the primed
matrices are those at the current iterate of $q_{k+1}$, and $c_b = -\phi_b$.
Below, we eliminate one body after the other and read off the cost. Readers
who know variable elimination on factor graphs can skip to the listing.

:::{figure} figures/JointGraph.svg
:label: fig-joint-graph
:alt: Left: five circles for the displacements of five bodies form a tree with body 0 at the top. A square on each edge stands for a joint, and a square beside each circle for the momentum balance of the body. Right: the block matrix with rows and columns in the order e2, λ2, e1, λ1, e4, λ4, e3, λ3, e0. Blocks on the diagonal belong to bodies, and a joint fills only the blocks of its two bodies.

In the order from the leaves to the root, the matrix of a mechanism fills only
the blocks of its bodies and its joints.
:::

Eliminating a leaf leaves a system of the same form without this leaf. A leaf
$b$ has no children, so its balance gives
$e_b = Z_b^{-1} (r_b + B_b^\top \lambda_b)$. Inserting $e_b$ into the equation
of its joint yields the change of the impulse as a function of the motion of
the parent:

(chapter16-eq-impulse)=
$$
\lambda_b = S_b^{-1} \big( s_b - A_b'\, e_a \big), \qquad
S_b = B_b' Z_b^{-1} B_b^\top, \qquad
s_b = c_b - B_b' Z_b^{-1} r_b .
$$

The matrix $S_b$ has one row for each equation of the joint, at most six.

The parent carries the leaf as an additional mass:

(chapter16-eq-parent)=
$$
Z_a \leftarrow Z_a + A_b^\top S_b^{-1} A_b', \qquad
r_a \leftarrow r_a + A_b^\top S_b^{-1} s_b .
$$

This is the result of inserting $\lambda_b$ into the balance of the parent.
The added matrix is the inertia that the parent feels when it moves the leaf
through the joint. For a weld, it is the full inertia of the leaf, and for a
free body, it is zero. Robotics knows it as part of the articulated-body
inertia of Featherstone's algorithm.

The solver applies the elimination from the leaves to the root and then
computes the unknowns from the root to the leaves:

```python
def tree_solve(Z, r, joints):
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
```

Bodies are numbered so that every parent has a smaller number than its
children. The Python loops run once, when JAX traces the function, and the
compiled code contains only the matrix operations. Each body costs a fixed
number of solves with matrices of size six or less, so the total cost is
proportional to the number of bodies. Baraff [\[1\]](#ch16-baraff1996) used
this elimination for the forces of joints, and Brüdigam and Manchester
[\[2\]](#ch16-bruedigam2021) applied it to a variational integrator with one
pose per body.

The elimination is the one that a factor graph library performs. A leaf is a
variable whose factors involve one other variable, and removing it adds one
factor on the parent [\[3\]](#ch16-dellaert2017). A mechanism with a closed
loop is a graph with a cycle. Eliminating it creates blocks between bodies
that no joint connects, and the cost depends on the order of elimination. The
tree solver rejects such mechanisms. The dense step solves them, or one joint
of the loop is cut as in Chapter 15.

The function `tree_step` wraps the solver in the Newton iteration of Section 4
and returns the same triple. Two implementations of one map invite a
comparison.

## 6. Tests and timings

A time step with joints has many places for sign errors. A wrong sign often
produces a plausible motion, which hides the error from inspection. We check
the implementation against facts that do not depend on it: closed formulas, a
second implementation and conservation laws.

Each test compares two independent computations of the same quantity:

| Test | Compared quantities | Difference |
|---|---|---|
| Joint Jacobians (Chapter 14) | `jacfwd` and closed form | below $10^{-14}$ |
| Dense and tree step, base with two arms, 100 steps | States | $10^{-13}$ |
| Constrained and reduced step (Chapter 15) | Poses after one step | below $10^{-14}$ |
| Constraint at the end of each step | $\phi(q_{k+1})$ and zero | below $10^{-14}$ |
| Derivative of the height of a chain with respect to its motor torques | `jacfwd` through 20 steps and central differences | $10^{-10}$ |

The base with two arms is a free body and contains two hinges about different
axes, a ball joint and a slider, so the second row exercises four of the six
classes of joints. The last row shows that the whole simulation can be
differentiated, because every iteration count is fixed. An optimizer can hence
tune torques, joint positions or masses through the simulator.

The time of the tree solver grows in proportion to the length of the chain:

| Rods in the chain | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| Dense step | 0.08 ms | 0.17 ms | 0.54 ms | 3.5 ms |
| Tree step | 0.08 ms | 0.12 ms | 0.19 ms | 0.36 ms |

The tree solver is at least as fast for every length in the table. The times
are for one step with four Newton iterations in double precision on one core
of a laptop. They vary between machines, and the notebook asserts only that
the tree step of 16 rods is at least three times as fast as the dense step.
Both versions compile in one to three seconds.

The code of Part III is complete with these functions. A mechanism is a
`Bodies` object and a `Joints` object, and one call advances it.

## 7. Summary

Three things carry forward from this chapter.

- The protocol `Constraint` asks for a number of equations and a function
  $\phi(q)$, and `Joint` asks for the same with two poses. The library obtains
  the Jacobians by automatic differentiation along the group.
- The function `constrained_step` solves [](#chapter13-eq-step) for every
  group and every constraint with a dense Newton iteration on
  $(e, \Delta\lambda)$.
- For a tree of joints, eliminating the bodies from the leaves to the root
  [](#chapter16-eq-parent) solves the linear system with work proportional to
  the number of bodies. Each elimination adds the inertia of a branch to its
  parent.

**Where this leads.** In [Chapter 17](chapter17.md), the code runs a double
pendulum, a robot arm and a linkage. The results are compared with Part I.
In Part IV, a contact is one more function of two poses. Its impulse is
restricted to a cone, so Newton's method alone no longer solves the step.

(chapter16-references)=
## 8. References

(ch16-baraff1996)=
\[1\] D. Baraff,
[Linear-time dynamics using Lagrange
multipliers](https://doi.org/10.1145/237170.237226), *Proceedings of SIGGRAPH
96*, 137-146, 1996. Elimination along the tree of a mechanism for the forces
of its joints.

(ch16-bruedigam2021)=
\[2\] J. Brüdigam and Z. Manchester,
[Linear-time variational integrators in maximal
coordinates](https://doi.org/10.1007/978-3-030-66723-8_12), *Algorithmic
Foundations of Robotics XIV*, 194-209, Springer, 2021. The same elimination
for a variational integrator with unit quaternions.

(ch16-dellaert2017)=
\[3\] F. Dellaert and M. Kaess,
[Factor graphs for robot perception](https://doi.org/10.1561/2300000043),
*Foundations and Trends in Robotics*, 6(1-2):1-139, 2017. Variable elimination
on factor graphs.

---

Previous: [Chapter 15: Minimal coordinates and the null-space method](chapter15.md).
Next: [Chapter 17: A double pendulum with hinges, a robot arm and a linkage](chapter17.md).
