---
numbering:
  enumerator: 12.%s
---
# Chapter 12: Lie groups and retractions in code

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

The step function of [Chapter 6](chapter06.md) contains two subtractions that
are not defined for rotations. The quadrature rule computes a velocity as
`(q1 - q0) / h`, and Newton's method updates its unknown as
`q1 - solve(jacobian, residual)`. When `q0` and `q1` are rotation matrices,
the first result is not an angular velocity and the second is not a rotation.
The step also differentiates $L_d$ with respect to the entries of `q0` and
`q1`, which cannot vary independently in a rotation matrix.

In this chapter, we replace the subtractions and the derivatives by operations
of two protocols, `LieGroup` and `Retraction`. One function, `group_step`,
then advances joint angles, rotations, poses and whole collections of bodies.
All derivatives still come from automatic differentiation, and the formulas of
[Chapter 10](chapter10.md) serve as tests. We assume Chapters 5 and 9. Readers
who want to run the code can start from the companion notebook
[chapter12_examples.ipynb](chapter12_examples.ipynb), which executes every
listing.

## 1. From mathematical objects to protocols

Chapter 10 defined a simulator by a group, a Lagrangian, a retraction and a
quadrature rule. Part I already has protocols for a Lagrangian and for a
discrete Lagrangian. We want to keep them, so that every algorithm written
against them runs on a group as well. What is missing is an interface for the
group and one for the retraction.

Two new protocols join three protocols of Chapter 6:

| Mathematical object | Protocol | Operations | Classes |
|---|---|---|---|
| Lie group $Q$ | `LieGroup` | `identity`, `compose`, `inverse`, `exp`, `log`, `Ad` | `Euclidean`, `SO3`, `SE3`, `Product`, `Power` |
| Retraction $\psi$ | `Retraction` | `psi(w)`, `psi.inverse(q)` | `Exponential`, `Cayley`, `PairRetraction` |
| Lagrangian $L(q, v)$ | `Lagrangian` | `L(q, v)` | `FreeRotation`, `HeavyTop`, `RigidBody` |
| Discrete Lagrangian $L_d$ | `DiscreteLagrangian` | `Ld(q0, q1, h)` | `GroupDiscretized`, `MoserVeselov` |
| Discrete forces $f_d^-, f_d^+$ | `DiscreteForce` | `left`, `right` | `NoForce`, `EndpointForce` |

The new classes are in `dmech/groups.py`, `dmech/lie.py` and
`dmech/rigid.py`. Section 2 defines the group, Section 3 the retraction,
Section 4 the derivatives along the group, and Section 5 the step.

## 2. LieGroup

The formulas of Chapters 7 to 9 use a group through six operations only.
These are the identity, the product, the inverse, the exponential map, its
local inverse and the adjoint matrix. An algorithm that calls nothing else
runs on every group. The protocol lists the six operations and the
dimension:

```python
@runtime_checkable
class LieGroup(Protocol):
    """A configuration space whose elements multiply."""

    @property
    def dim(self) -> int: ...

    def identity(self) -> Element: ...

    def compose(self, a: Element, b: Element) -> Element: ...

    def inverse(self, a: Element) -> Element: ...

    def exp(self, w: Array) -> Element: ...

    def log(self, a: Element) -> Array: ...

    def Ad(self, a: Element) -> Array: ...
```

An `Element` is an array or a tuple of arrays. A rotation is a $3 \times 3$
matrix, and a pose is a pair of a matrix and a vector. Velocities, variations
and momenta are arrays of shape `(dim,)` for every group. GTSAM separates a
manifold value from its tangent vector in the same way. Solà, Deray and
Atchuthan [\[1\]](#ch12-sola2018) describe this interface for state
estimation.

The class `SO3` writes the formulas of Chapter 10 in terms of functions that
stay smooth at zero:

```python
@model
class SO3:
    """Rotation matrices. The body velocity is the angular velocity."""
    dim: int = static(3)

    def compose(self, a: Array, b: Array) -> Array:
        return a @ b

    def inverse(self, a: Array) -> Array:
        return a.T

    def exp(self, w: Array) -> Array:
        W, s = hat(w), jnp.dot(w, w)
        return jnp.eye(3) + sinc(s) * W + cosc(s) * W @ W

    def Ad(self, a: Array) -> Array:
        return a
```

The listing omits `identity` and `log`. The functions `sinc` and `cosc`
return $\sin\alpha/\alpha$ and $(1 - \cos\alpha)/\alpha^2$ as functions of
$s = \alpha^2$. For small angles, they evaluate a Taylor series. Without it,
the derivative of $\lVert w \rVert$ at $w = 0$ would produce a division by
zero, and automatic differentiation evaluates the map at $w = 0$ in every
step. The field `dim` is static: it belongs to the type, so JAX compiles for
it and does not differentiate it.

The vectors of Part I form the class `Euclidean`, whose operations are one
line each:

```python
@model
class Euclidean:
    """The vectors of R^n under addition: the flat coordinates of Part I."""
    dim: int = static(3)

    def compose(self, a: Array, b: Array) -> Array:
        return a + b

    def inverse(self, a: Array) -> Array:
        return -a

    def exp(self, w: Array) -> Array:
        return w

    def Ad(self, a: Array) -> Array:
        return jnp.eye(self.dim)
```

A joint angle is thus an element of a Lie group, and the systems of Part I
need no separate code path.

Two classes build larger groups from smaller ones, `Product` and `Power`:

```python
def body_group() -> Product:
    """The group of one rigid body in Parts III to V: SO(3) x R^3."""
    return Product(SO3(), Euclidean(3))
```

`Product(a, b)` pairs an element of one group with an element of another, and
the two multiply independently. `Power(a, n)` stores $n$ elements of the same
group with a leading axis of length $n$. The configuration of a robot with
$n$ links is an element of `Power(body_group(), n)`. For every class, the
notebook asserts the laws of a group at random elements, among them
`log(exp(w)) == w` and the conjugation rule [](#chapter09-eq-conjugate).

A group provides the products of the step. The velocity of the step comes
from a map between vectors and group elements, for which Chapter 10 allows
several choices. The exponential map in the protocol is only one of them.

## 3. Retraction

The discrete velocity [](#chapter11-eq-velocity) depends on a retraction
$\psi$, which the user chooses separately from the group. The `Retraction`
protocol therefore holds a map, its inverse and the group to which the map
belongs:

```python
@runtime_checkable
class Retraction(Protocol):
    """A map from the Lie algebra to the group, and its local inverse."""

    @property
    def group(self) -> LieGroup: ...

    def __call__(self, w: Array) -> Element: ...

    def inverse(self, a: Element) -> Array: ...
```

The class `Exponential(group)` satisfies the protocol for every group by
calling `group.exp` and `group.log`.

The class `Cayley` implements [](#chapter11-eq-maps) without solving a linear
system:

```python
@model
class Cayley:
    """cay(w) = (I - W/2)^{-1} (I + W/2) on SO(3), with W = hat(w)."""
    group: LieGroup = static(SO3())

    def __call__(self, w: Array) -> Array:
        W = hat(w)
        scale = 1.0 / (1.0 + 0.25 * jnp.dot(w, w))
        return jnp.eye(3) + scale * (W + 0.5 * W @ W)

    def inverse(self, a: Array) -> Array:
        return 2.0 * vee(a - a.T) / (1.0 + jnp.trace(a))
```

The matrix inverse in the definition has a closed form because
$\hat{w}^3 = -\lVert w \rVert^2\, \hat{w}$. The notebook checks it against
`jnp.linalg.solve`. The inverse map divides by $1 + \mathrm{tr}(\Delta)$,
which is zero for a half turn, the rotation that the Cayley map cannot
represent. For a rigid body,
`PairRetraction(Cayley(), Exponential(Euclidean(3)))` combines the Cayley map
for the rotation with the identity map for the translation.

The group and the retraction replace the first subtraction, `(q1 - q0) / h`,
by `psi.inverse(between(group, q0, q1)) / h`, where `between` returns
$q_0^{-1} q_1$. The step also needs derivatives with respect to a
configuration, and automatic differentiation computes derivatives with
respect to arrays. Section 4 connects the two.

## 4. Derivatives along the group

Automatic differentiation of a function of a rotation matrix returns nine
partial derivatives, whereas the step needs three. Six of the nine directions
leave the group and have no meaning. We obtain the right three by
differentiating with respect to a displacement $e \in \mathbb{R}^d$ instead of
the configuration:

```python
def group_grad(group: LieGroup, function, q: Element) -> Array:
    """The derivative of a scalar function of q along q exp(s eta)."""
    return jax.grad(lambda e: function(group.compose(q, group.exp(e))))(
        jnp.zeros(group.dim))
```

The function `group_grad` is the definition [](#chapter09-eq-gradient) in one
line. The inner function maps a flat vector $e$ to the value at
$q \exp(e)$, and `jax.grad` differentiates it at $e = 0$. JAX never sees that
$q$ belongs to a group.

The same device yields the two derivatives of the discrete Lagrangian:

```python
def group_D1(group: LieGroup, Ld: DiscreteLagrangian, q0: Element,
             q1: Element, h: float) -> Array:
    """The derivative of L_d with respect to its first argument."""
    return group_grad(group, lambda q: Ld(q, q1, h), q0)


def group_D2(group: LieGroup, Ld: DiscreteLagrangian, q0: Element,
             q1: Element, h: float) -> Array:
    """The derivative of L_d with respect to its second argument."""
    return group_grad(group, lambda q: Ld(q0, q, h), q1)
```

These are the derivatives [](#chapter11-eq-derivatives). Their arguments are
the same protocol `DiscreteLagrangian` as in Chapter 6, so the Moser-Veselov
Lagrangian, which contains no retraction, works as well.

The matrices of Chapters 7 and 9 also follow from their definitions, for
every group at once:

```python
def ad(group: LieGroup, v: Array) -> Array:
    """The matrix ad_v: the derivative of Ad(exp(s v)) at s = 0."""
    return jax.jvp(lambda s: group.Ad(group.exp(s * v)), (0.0,), (1.0,))[1]


def tangent(psi: Retraction, w: Array) -> Array:
    """The matrix dpsi_w with psi(w + e) = psi(w) exp(dpsi_w e + ...)."""
    group, base = psi.group, psi(w)
    return jax.jacfwd(lambda e: group.log(between(group, base, psi(w + e))))(
        jnp.zeros_like(w))
```

The step itself calls neither. They serve the equations of motion and the
tests. The notebook compares them with the closed forms of [Appendix
B](appendix_b.md) on $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$, at random vectors
and at zero, and finds agreement to $10^{-10}$. A user who adds a group writes
six short methods and derives no Jacobian.

## 5. Solving a step

All parts of the position-momentum form [](#chapter11-eq-step) are now
available. The group supplies the products, the retraction supplies the
velocity, and `group_grad` supplies the derivatives. We assemble them into a
discrete Lagrangian and a step, then check the step on three groups.

The class `GroupDiscretized` implements the quadrature [](#chapter11-eq-ld):

```python
@model
class GroupDiscretized:
    """The discrete Lagrangian of L(q, v) along the path q0 psi(s h v)."""
    lagrangian: Lagrangian
    psi: Retraction = static()
    nodes: tuple = static((0.0, 1.0))
    weights: tuple = static((0.5, 0.5))

    def __call__(self, q0: Element, q1: Element, h: float) -> Array:
        group = self.psi.group
        v = self.psi.inverse(between(group, q0, q1)) / h
        return h * sum(
            b * self.lagrangian(group.compose(q0, self.psi(c * h * v)), v)
            for c, b in zip(self.nodes, self.weights))
```

The default nodes and weights are those of the trapezoidal rule. The nodes
$(0,)$, $(1,)$ and $(\tfrac{1}{2},)$ with weight one give the other three
rules of [Chapter 5](chapter05.md).

The function `group_step` has the structure of the `step` of Chapter 6, with
derivatives along the group and an update by a product:

```python
def group_step(group: LieGroup, Ld: DiscreteLagrangian, q0: Element,
               p0: Array, h: float, force: DiscreteForce = NoForce(),
               u: Array = 0.0,
               iterations: int = NEWTON_ITERATIONS) -> tuple[Element, Array]:
    """One time step in position-momentum form on a Lie group."""
    zero = jnp.zeros(group.dim)

    def residual(q1):
        return (p0 + group_D1(group, Ld, q0, q1, h)
                + force.left(q0, q1, h, u))

    def newton(q1, _):
        def shifted(e):
            return residual(group.compose(q1, group.exp(e)))
        e = jnp.linalg.solve(jax.jacfwd(shifted)(zero), -residual(q1))
        return group.compose(q1, group.exp(e)), None

    q1, _ = jax.lax.scan(newton, q0, None, length=iterations)
    p1 = group_D2(group, Ld, q0, q1, h) + force.right(q0, q1, h, u)
    return q1, p1
```

The unknown of the linear system is a displacement $e \in \mathbb{R}^d$, and
the update multiplies $q_1$ by $\exp(e)$, which replaces the second
subtraction of the opening paragraph. The Jacobian is a $d \times d$ matrix
and is computed by forward-mode differentiation through the same product.

The step converges quadratically, as Newton's method should. For the block of
1.2 kg spinning at $(1, 10, 2)$ rad/s with $h = 0.01$ s, the relative residual
is $3.9 \times 10^{-3}$ after one iteration, $4.8 \times 10^{-7}$ after two
and below $10^{-14}$ after three. The default of 12 iterations leaves a margin
for large steps.

One function serves every group of this book. The notebook runs `group_step`
on $\mathbb{R}^2$, where its step of the double pendulum agrees with that of
the flat code to $10^{-13}$, and on $\mathrm{SE}(3)$ and
$\mathrm{SO}(3) \times \mathbb{R}^3$ with the class `RigidBody`. JAX compiles
one version for each combination of classes. The function `group_rollout`
repeats the step with `jax.lax.scan`, and `jax.vmap` maps the rollout over
1,000 bodies with different spins. After 100 steps, the world angular
momentum of every body agrees with its initial value to within $10^{-13}$.

## 6. Summary

Three things carry forward from this chapter.

- The protocol `LieGroup` lists the six operations that the theory uses, and
  the protocol `Retraction` holds the map $\psi$ of
  [](#chapter11-eq-velocity). `Euclidean`, `SO3`, `SE3`, `Product` and `Power`
  satisfy the first; `Exponential` and `Cayley` satisfy the second.
- A derivative along the group is the gradient with respect to a flat
  displacement at zero, `group_grad`, so automatic differentiation applies
  without change.
- The function `group_step` implements [](#chapter11-eq-step) once for every
  group, discrete Lagrangian and force.

**Where this leads.** In [Chapter 13](chapter13.md), this code runs the block
and a body with thrust for up to 100,000 steps. In [Chapter 17](chapter17.md),
a constraint between two bodies becomes a protocol of its own, and the linear
system of the Newton iteration acquires the sparsity of the mechanism.

(chapter13-references)=
## 7. References

(ch12-sola2018)=
\[1\] J. Solà, J. Deray, and D. Atchuthan,
[A micro Lie theory for state estimation in
robotics](https://arxiv.org/abs/1812.01537), arXiv:1812.01537, 2018. The
operations of a Lie group that an estimation library needs, with formulas for
the groups of robotics.

---

Previous: [Chapter 11: Rigid-body equations and integrators as special cases](chapter11.md).
Next: [Chapter 13: A tumbling block and a body with thrust](chapter13.md).
