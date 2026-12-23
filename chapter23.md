---
numbering:
  enumerator: 23.%s
---
# Chapter 23: Contact in code

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A block that creeps out of a simulated grasp needs another contact model. A
simulation whose solver stalls needs another solver. The seven models of
Chapter 21 and the four solvers of Chapter 22 combine in 19 valid ways, and
each combination must work for boxes, spheres and robot hands. If the time
step contains the model and the solver, every change means editing the step,
and every edit puts the balance of momentum at risk.

In this chapter, we separate the geometry, the contact law and the solver of a
contact simulation. Each one becomes a protocol with one or two operations. A
time step of a dozen lines combines them, and it accepts every group, joint
and force of the previous parts. We assume the code of [Chapter
16](chapter17.md) and the theory of Chapters 19 to 21. Readers who want to run
the code can start from the companion notebook
[chapter23_examples.ipynb](chapter23_examples.ipynb).

## 1. From mathematical objects to protocols

The time step [](#chapter21-eq-step) contains quantities of three origins. The
gap and the Jacobian come from the shapes of the bodies. The cone, the
compliance, the offset and the friction correction describe the physics of the
contact. The impulses come from an algorithm. We want to exchange one of the
three without touching the other two.

Four protocols and one record express a contact simulation:

:::{div}
:class: keys-2
| Mathematical object | Protocol | Operations | Classes or functions |
|---|---|---|---|
| Gap $\phi(q)$ and Jacobian $J(q)$ | `ContactGeometry` | `geometry(q)` | `BoxOnFloor`, `SpheresOnBox`, `Together` |
| Cone $K$ | `Cone` | `project(x, mu)`, `slip(w)` | `FrictionCone`, `FrictionPyramid`, `Frictionless` |
| Contact law $K$, $\Gamma$, $b$, $\beta$ | `ContactLaw` | `terms(contacts, h)` | `RigidContact`, `CompliantContact`, `BouncingContact` |
| Contact problem | none | `velocity(lam)`, `error(lam)` | `ContactProblem` |
| Solution $\lambda$ | `ContactSolver` | `solver(problem)` | `gauss_seidel`, `newton`, `admm`, `interior_point` |
:::

The code is in `dmech/geometry.py`, `dmech/contact.py` and `dmech/solvers.py`.
The listings of this chapter omit type annotations and comments of these
files, some members of `ContactProblem`, and the option `centred` of the step,
which [Chapter 28](chapter28.md) introduces. Sections 2 to 5 define the
protocols in the order of the table. Section 6 combines them in the time step
([](#fig-contact-flow)), and Section 7 lists the tests.

:::{figure} figures/ContactFlow.svg
:label: fig-contact-flow
:alt: A flow chart. The state enters a free step, which gives the velocity v star, and the contact geometry, which gives the gaps, the Jacobian and the friction coefficients. The contact law turns these into the compliance, the offset, the switch and the cone. The contact problem combines both, the solver returns the impulses, and a final step gives the new state.

A user chooses the geometry, the law and the solver of a contact simulation,
and the library connects them.
:::

## 2. ContactGeometry

A contact law needs the distance of two surfaces and the velocity with which
they approach. Both refer to the points at which the surfaces are nearest to
each other. Finding these points is a problem of its own, and its solution
depends on the shapes. We want an interface that hides the shapes from the
rest of the simulator.

A geometry is a function that maps a configuration to the data of its
contacts:

```python
@runtime_checkable
class ContactGeometry(Protocol):
    """The gaps and the contact frames of a configuration."""

    def __call__(self, q: Element): ...


@model
class Contacts:
    """The contacts of one configuration, in a fixed number m."""
    gap: Array                                 # shape (m,)
    J: Array                                   # shape (m, 3, d)
    mu: Array                                  # shape (m,)
    approach: Array | float = 0.0
```

The number `m` counts the contacts that can occur, not those that are closed.
A contact whose gap stays open during the step receives no impulse, as Section
1 of [Chapter 20](chapter20.md) explains, so the arrays keep their size during
a simulation. The field `approach` holds the normal velocity before the step
for the impact law. The time step fills it in.

A point above a floor is the smallest geometry:

```python
@dm.model
class PointOnFloor:
    """A point mass above the plane z = 0."""
    mu: float = 0.5

    def __call__(self, q):
        J = dm.contact_frame(jnp.array([0.0, 0.0, 1.0]))[None]
        return dm.Contacts(q[2:], J, self.mu * jnp.ones(1))
```

The configuration `q` is a vector of three coordinates, and the gap is its
height. The function `contact_frame(normal)` returns a rotation matrix whose
rows are the normal and two tangents. Component 0 of every impulse and every
contact velocity is therefore the normal one.

For two bodies, the Jacobian is that of a ball joint at the contact point:

```python
def contact_jacobian(q, first, second, point, normal):
    """The velocity of `second` relative to `first` at a point, (3, 6 n)."""
    J = jnp.zeros((3, q[0].shape[0], 6))
    for body, sign in ((first, -1.0), (second, 1.0)):
        if body != WORLD:
            R, x = pose_of(q, body)
            J = J.at[:, body].set(sign * jnp.hstack(
                [-hat(point - x) @ R, jnp.eye(3)]))
    return contact_frame(normal) @ J.reshape(3, -1)
```

The matrix in the loop is the Jacobian [](#chapter16-eq-joint-jacobian) of a
ball joint, and the last line expresses it in the contact frame. The normal
points from the first body to the second, so a positive normal impulse pushes
the second body away from the first. A body that rests on the fixed world has
`WORLD` as its first body.

A box on a floor has eight contacts, one for each corner:

```python
@model
class BoxOnFloor:
    """The eight corners of a box against the plane z = 0."""
    half: Array                                # half of the three sides
    mu: float = 0.5
    body: int = static(0)

    def __call__(self, q) -> Contacts:
        R, x = pose_of(q, self.body)
        signs = jnp.array([[i, j, k] for i in (-1.0, 1.0)
                           for j in (-1.0, 1.0) for k in (-1.0, 1.0)])
        corners = x + (signs * self.half) @ R.T
        up = jnp.array([0.0, 0.0, 1.0])
        J = jax.vmap(lambda c: contact_jacobian(q, WORLD, self.body, c, up))(
            corners)
        return Contacts(corners[:, 2], J, self.mu * jnp.ones(8))
```

A face of the box that lies on the floor touches it at infinitely many points.
Forces at the four corners can replace any distribution of the normal pressure
over the face, with the same total force and the same tilting torque. They
overestimate the friction torque about the normal, because the corners are the
points farthest from the centre. For a square face with uniform pressure, the
factor is 1.85.

For a sphere and a box, the point of the box nearest to the centre decides the
contact ([](#fig-sphere-contact)). In the coordinates of the box, this point
is `clip(center, -half, half)`. The normal points from it to the centre, and
the gap is the distance minus the radius. If the centre lies inside the box,
the normal points out through the closest face, and the gap is negative. The
class `SpheresOnBox` computes one such contact for each of several spheres,
for example the fingertips of a hand. Other pairs of convex shapes need an
iterative algorithm for the nearest points, such as that of Gilbert, Johnson
and Keerthi [\[1\]](#ch23-gilbert1988).

:::{figure} figures/SphereContact.svg
:label: fig-sphere-contact
:alt: Three drawings of a circle and a rectangle. In the first, the centre of the circle is above a face and the nearest point lies straight below it. In the second, the nearest point is a corner and the normal points from it to the centre. In the third, the centre lies inside the rectangle, the normal points out through the closest face, and the gap is negative.

The nearest point of the box (blue) gives the normal $n$ and the gap $\phi$ of
a contact with a sphere.
:::

Several geometries form one geometry. The class `Together((floor, spheres))`
returns the contacts of its parts one after the other, so a hand that lifts a
block from a table needs no new code.

The geometry says where bodies may touch and not how they push. The admissible
impulses are the next choice.

## 3. Cone

Every solver of Chapter 22 uses the cone of a contact in the same two ways. It
projects impulses onto the cone, and it corrects the velocity for friction. We
want these two operations as a protocol, so that a solver works for round
cones and pyramids alike.

The protocol contains the projection and the speed in the friction correction:

```python
@runtime_checkable
class Cone(Protocol):
    """A cone of admissible contact impulses with friction coefficient mu."""

    def project(self, x: Array, mu: Array) -> Array: ...

    def slip(self, w: Array) -> Array: ...
```

The arrays `x` and `w` have shape `(..., 3)`, so one call treats all contacts.
The value `slip(w)` is the norm $\lVert w_t \rVert$ for which the dual cone is
$w_n \geq \mu \lVert w_t \rVert$. It is the Euclidean norm for the round cone
and the larger absolute component for the pyramid [](#chapter22-eq-pyramid).

The projection onto the friction cone follows its closed form line by line:

```python
@model
class FrictionCone:
    """lam_n >= 0 and |lam_t| <= mu lam_n: Coulomb's friction cone."""

    def project(self, x, mu):
        n, t = x[..., 0], x[..., 1:]
        s = _norm(t)
        # The nearest point of the boundary has the normal component a.
        a = (n + mu * s) / (1.0 + mu ** 2)
        ratio = jnp.where(s > 0.0, mu * a / jnp.where(s > 0.0, s, 1.0), 0.0)
        edge = jnp.concatenate([a[..., None], ratio[..., None] * t], axis=-1)
        inside, behind = (n >= 0.0) & (s <= mu * n), mu * s <= -n
        return jnp.where(inside[..., None], x,
                         jnp.where(behind[..., None], 0.0, edge))

    def slip(self, w):
        return _norm(w[..., 1:])
```

The three cases of [](#chapter23-eq-cone) are computed for every contact, and
`where` selects one of them. A branch would not work here, because contacts in
different states are processed by the same instructions. The inner `where`
keeps the derivative finite for $x_t = 0$. The class `FrictionPyramid` has
more cases, and `Frictionless` keeps the positive part of the normal
component.

A cone describes one ingredient of a contact model. The law adds the others.

## 4. ContactLaw

[Chapter 21](chapter21.md) described a contact model by its cone $K$, the
compliance $\Gamma$, the offset $b$ and the switch $\beta$. The cone and the
switch are constants of the model. The compliance and the offset depend on the
step size, and the offset also on the gap. We want a law to be an object that
supplies all four.

The protocol has two fields and one operation:

```python
@runtime_checkable
class ContactLaw(Protocol):
    """The compliance G, the offset b, the switch beta and the cone."""
    beta: float
    cone: Cone

    def terms(self, contacts, h: float) -> tuple[Array, Array]: ...
```

The method `terms` returns the diagonal of $\Gamma$ for one contact and the
offsets $b$ of all contacts.

Rigid contact has no compliance and the gap as its offset:

```python
@model
class RigidContact:
    """No compliance: the gap at the end of the step is not negative."""
    beta: float = 1.0
    cone: Cone = FrictionCone()

    def terms(self, contacts, h):
        zero = jnp.zeros_like(contacts.gap)
        return jnp.zeros(3), jnp.stack([contacts.gap / h, zero, zero], axis=-1)
```

The offset is $\phi(q_k)\, e_n / h$ from [](#chapter22-eq-exact). The class
covers three models of Chapter 21: exact friction, the pyramid and convex
contact differ only in `beta` and `cone`.

Compliant contact computes the two terms from its stiffness and damping:

```python
@model
class CompliantContact:
    """A spring k and dampers d and dt, evaluated at the end of the step."""
    k: float = 1e5
    d: float = 1e2
    dt: float = 1e4
    beta: float = 0.0
    cone: Cone = FrictionCone()

    def terms(self, contacts, h):
        G = jnp.array([1.0 / (h * (h * self.k + self.d)),
                       1.0 / (h * self.dt), 1.0 / (h * self.dt)])
        zero = jnp.zeros_like(contacts.gap)
        return G, jnp.stack([contacts.gap / (h + self.d / self.k), zero,
                             zero], axis=-1)
```

These are the formulas [](#chapter22-eq-compliant). The parameters are
ordinary numbers, so an optimizer can fit the stiffness of a fingertip to
measurements.

The third law, `BouncingContact(e)`, reads the field `approach` of the
contacts and returns the offset [](#chapter22-eq-bounce). For an open contact,
it returns the offset $10^6$ m/s, a speed at which no body can close the gap.

Every model of Chapter 21 is one expression:

| Model | Contact law | Suitable solver |
|---|---|---|
| Exact Coulomb friction | `RigidContact()` | `interior_point`, `admm` |
| Friction pyramid | `RigidContact(cone=FrictionPyramid())` | `admm` |
| Convex contact | `RigidContact(beta=0.0)` | `interior_point` |
| Spring and damper | `CompliantContact(k, d, dt, beta=1.0)` | `interior_point`, `admm` |
| Regularized convex contact | `CompliantContact(k, d, dt)` | `newton` |
| Impact with restitution | `BouncingContact(e)` | `interior_point`, `admm` |
| Barrier | `RigidContact()` | `partial(interior_point, barrier=t)` |

The barrier is a property of the solver and not of the law, because it
replaces the three conditions of the contact law by an approximation. A law
and a geometry together determine the contact problem.

## 5. ContactProblem and ContactSolver

A solver should not know whether its impulses hold a box or a robot. The
contact problem [](#chapter21-eq-problem) contains only matrices and vectors,
so it is a suitable boundary between mechanics and numerics. We want this
boundary as a record that a solver reads, and a common way to judge the
answer.

The record holds the data of the contact problem and computes its residual:

```python
@model
class ContactProblem:
    """The data of the contact problem: w = J v + G lam + b."""
    response: Array                            # M^{-1}, shape (d, d)
    v_free: Array                              # shape (d,)
    J: Array                                   # shape (m, 3, d)
    G: Array                                   # shape (3,)
    b: Array                                   # shape (m, 3)
    mu: Array                                  # shape (m,)
    beta: float = 1.0
    cone: Cone = FrictionCone()

    def velocity(self, lam):
        """v = v_free + M^{-1} J^T lam."""
        return self.v_free + self.response @ (self.rows.T @ lam.reshape(-1))

    def slack(self, lam):
        """w + beta mu |w_t| e_n, the quantity that must lie in K*."""
        w = self.J @ self.velocity(lam) + self.G * lam + self.b
        return w + (self.beta * self.mu * self.cone.slip(w))[:, None] * NORMAL

    def error(self, lam):
        """The largest violation of the contact law, in m/s."""
        s = self.scale()[:, None]
        nearest = self.cone.project(lam - self.slack(lam) / s, self.mu)
        return jnp.max(jnp.abs(s * (lam - nearest)))
```

Impulses are stored with shape `(m, 3)`, one row per contact, and `rows` is
$J$ as one matrix. The method `slack` returns the corrected velocity
$\hat{w}$, and `error` the residual [](#chapter23-eq-residual). The method
`scale` returns $1 / \rho_i$, the largest absolute row sum of each
$3 \times 3$ block. The record has no reference to a body or a shape.

A solver is any function from a problem to impulses:

```python
@runtime_checkable
class ContactSolver(Protocol):
    """A function from a contact problem to impulses of shape (m, 3)."""

    def __call__(self, problem) -> Array: ...
```

The four functions of Chapter 22 satisfy the protocol as they are. Their
remaining arguments, such as the number of iterations, have defaults, and
`partial(admm, iterations=1000)` fixes other values.

Two solvers accept only a part of all problems. The interior-point method
needs a round cone and raises a `TypeError` for any other class, because the
class of the cone is known when JAX traces the code. Newton's method needs
$\beta = 0$ and $\Gamma > 0$. These are values that exist only when the code
runs, so the function cannot check them. The residual reveals a wrong use. For
the block of the notebook, it is 15 mm/s with a spring and $\beta = 1$, and it
is not a number for rigid contact.

Newton's method iterates on the generalized impulse $z = J^\top \lambda$ and
not on the velocity. For bodies with joints, the response is the matrix
$M^{-1} - M^{-1} J_c^\top (J_c M^{-1} J_c^\top)^{-1} J_c M^{-1}$ of Section 2
of [Chapter 20](chapter20.md). It has no inverse, because the joints forbid
some motions. The velocity $v = v^* + M^{-1} z$ needs only the response
itself. A rod on a hinge has a response of rank one, and Newton's method,
operator splitting and the interior-point method find the same velocity for
it.

With the problem and its solution separated, the time step has little left to
do.

## 6. The time step with joints and contacts

Section 2 of Chapter 20 split a time step into a free step, a contact problem
and a final step. The free step and the final step are calls of
`constrained_step`, which handles joints, gravity and motors. We want to write
the rest once, for every geometry, law and solver.

The first function assembles the contact problem:

```python
def contact_problem(group, Ld, phi, geometry, law, q0, p0, h, force, u,
                    iterations):
    free, _, _ = constrained_step(group, Ld, phi, q0, p0, h, force, u,
                                  iterations=iterations)
    v = Ld.psi.inverse(between(group, q0, free)) / h
    response = step_response(group, Ld, phi, q0, free, h, force, u, v)
    contacts = geometry(q0)
    contacts = replace(contacts, approach=contacts.J[:, 0] @ (response @ p0))
    G, b = law.terms(contacts, h)
    return ContactProblem(response, v, contacts.J, G, b, contacts.mu,
                          law.beta, law.cone)
```

The first two lines compute the free velocity $v^*$, and the last three
combine geometry and law. This is the only place at which they meet.

The response is the block of an inverse matrix that belongs to the velocities:

(chapter24-eq-response)=
$$
\begin{bmatrix} S & J_c^\top \\ J_c & 0 \end{bmatrix}
\begin{bmatrix} \Delta v \\ \sigma \end{bmatrix}
= \begin{bmatrix} \Delta p \\ 0 \end{bmatrix}, \qquad S = M + O(h) .
$$

Here $\Delta v$ is the change of the free velocity that an impulse $\Delta p$
at $q_k$ causes, and $\sigma$ is the reaction of the joints with the Jacobian
$J_c$. The function `step_response` obtains $S$ from the derivative of the
step equation, which also contains the damping of the forces, and keeps its
symmetric part. The matrix $W$ is then symmetric and positive semidefinite, as
the solvers require. The error of order $h$ affects the gap at the end of the
step in second order, as Section 5 of Chapter 20 measured.

The second function solves the problem and applies the impulses:

```python
def contact_step(group, Ld, geometry, law, solver, q0, p0, h,
                 phi=Unconstrained(), force=NoForce(), u=0.0,
                 iterations=NEWTON_ITERATIONS):
    """One time step with joints phi and contacts."""
    problem = contact_problem(group, Ld, phi, geometry, law, q0, p0, h,
                              force, u, iterations)
    lam = solver(problem)
    q1, p1, _ = constrained_step(
        group, Ld, phi, q0, p0 + problem.rows.T @ lam.reshape(-1), h, force,
        u, iterations=iterations)
    return q1, p1, lam, problem.error(lam)
```

The contact impulses enter the final step as an addition to the momentum
$p_k$, which is the first line of [](#chapter21-eq-step). The balance of
momentum therefore holds for any `lam`, even if the solver failed. The step
returns the residual of the contact law as its fourth value, and
`contact_rollout` collects it for every step of a simulation.

The momentum $p_k$ does not contain the contact impulse at $q_k$. This matters
at the start of a simulation. A block that slides at 1 m/s at time zero starts
with $p_0 = M v_0$ and stops after 0.1019 m, the exact distance to four
digits. A block that has rested on a floor ends each step with the vertical
momentum $-m g h / 2$, which the next impulse cancels. If the sliding block
starts with this momentum, its first contact impulse and its first friction
impulse are twice as large, and it stops after 0.0970 m.

The step takes the geometry, the law and the solver as arguments, as promised.
What remains is to check that the pieces are correct.

## 7. Tests and timings

A contact simulation can look right although its impulses are wrong. A sign
error in the friction impulse changes nothing for a block that falls flat and
lets a sliding block accelerate. We test each piece against a fact that does
not depend on it.

Each test of the notebook compares two independent computations:

| Test | Compared quantities | Difference |
|---|---|---|
| Normal rows of $J$ | `J[:, 0]` and the derivative of the gaps | below $10^{-13}$ |
| All rows of $J$ | the contact and a ball joint at the same point | below $10^{-13}$ |
| Projections onto the three cones | $y \cdot (y - x)$ and zero | below $10^{-14}$ |
| Collision of a sphere and a box in free space | total momentum before and after | below $10^{-14}$ |
| Contact step of a block in the air | the step of Part II | none |
| Hinged rod that hits the floor | velocities from three solvers | below $10^{-8}$ m/s |
| Derivative of a step with the barrier model | `jacfwd` and central differences | $10^{-7}$ |

The first two tests use random poses of a box and two spheres, in which every
case of the nearest point occurs. The fourth one checks that the impulses on
two bodies are opposite and act at the same point. The total linear and
angular momentum change by no more than a rounding error, although the solver
knows nothing of conservation laws. The last one shows that a whole step with
contact, including the 40 iterations of its solver, can be differentiated. An
optimizer can therefore improve a motion with contacts by following
derivatives.

The solver determines the cost of a step with contact:

| Solver | none | `gauss_seidel`, 100 | `admm`, 300 | `newton`, 20 | `interior_point`, 40 |
|---|---|---|---|---|---|
| Time of one step | 0.04 ms | 0.14 ms | 0.18 ms | 0.26 ms | 0.58 ms |

The block has eight contacts, and the time covers the free step, the contact
problem and the final step, in double precision on one core of a laptop. The
first column is a step without contact. The times vary between machines, and
the notebook asserts only that the interior-point step is the slowest. All
steps are at least 15 times faster than the 10 ms that they simulate.

## 8. Summary

Three things carry forward from this chapter.

- The protocol `ContactGeometry` maps a configuration to the gaps, the
  Jacobians and the friction coefficients of a fixed number of contacts.
  Contacts that stay open remain in the arrays and receive no impulse.
- A `ContactLaw` supplies $K$, $\Gamma$, $b$ and $\beta$, so each model of
  Chapter 21 is one expression. A `ContactSolver` is a function from a
  `ContactProblem` to impulses, and `problem.error` judges the result.
- The function `contact_step` combines a free step, the contact problem and a
  final step for every group, joint, force, geometry, law and solver. It
  returns the residual with the new state.

**Where this leads.** In [Chapter 24](chapter24.md), the code lets a block
fall, slide and rock and holds it between two fingers. The results are
compared with exact solutions. In [Chapter 25](chapter25.md), the same step
runs for thousands of simulations at once.

(chapter24-references)=
## 9. References

(ch23-gilbert1988)=
\[1\] E. G. Gilbert, D. W. Johnson, and S. S. Keerthi,
[A fast procedure for computing the distance between complex objects in
three-dimensional space](https://doi.org/10.1109/56.2083), *IEEE Journal on
Robotics and Automation*, 4(2):193-203, 1988. The algorithm that finds the
nearest points of two convex bodies in most physics engines.

---

Previous: [Chapter 22: Solvers for the contact problem](chapter22.md).
Next: [Chapter 24: A falling block, a rocking block and a two-finger grasp](chapter24.md).
