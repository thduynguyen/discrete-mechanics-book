---
numbering:
  enumerator: C.%s
---
# Appendix C: Protocols and classes of the code

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

This appendix lists every protocol of the companion code with its mathematical
object and its classes. A **protocol** names the operations and the fields
that an algorithm may use. A class satisfies a protocol by defining them and
does not inherit from it. The code is the Python package `dmech` in the
repository of the book, and `import dmech as dm` makes all names below
available.

## 1. Protocols

Each protocol stands for one mathematical object:

| Protocol | Object | Operations and fields | Defined in |
|---|---|---|---|
| `Lagrangian` | $L(q, v)$ | call | [Chapter 6](chapter06.md) |
| `Quadrature` | a rule for $\int L\, dt$ | call | [Chapter 6](chapter06.md) |
| `DiscreteLagrangian` | $L_d(q_0, q_1, h)$ | call | [Chapter 6](chapter06.md) |
| `Force` | $f(q, v, u)$ | call | [Chapter 6](chapter06.md) |
| `DiscreteForce` | $f_d^-$ and $f_d^+$ | `left`, `right` | [Chapter 6](chapter06.md) |
| `LieGroup` | the configuration space $Q$ | `identity`, `compose`, `inverse`, `exp`, `log`, `Ad`, `dim` | [Chapter 12](chapter12.md) |
| `Retraction` | $\psi$ and $\psi^{-1}$ | call, `inverse`, `group` | [Chapter 12](chapter12.md) |
| `Constraint` | $\phi(q) = 0$ | call, `dim` | [Chapter 17](chapter17.md) |
| `Joint` | $\phi$ between two poses | call, `dim` | [Chapter 17](chapter17.md) |
| `Cone` | the cone $K$ | `project`, `slip` | [Chapter 23](chapter23.md) |
| `ContactGeometry` | the gaps $\phi$ and the Jacobian $J$ | call | [Chapter 23](chapter23.md) |
| `ContactLaw` | the compliance $\Gamma$, the offset $b$, the switch $\beta$ and the cone $K$ | `terms`, `beta`, `cone` | [Chapter 23](chapter23.md) |
| `ContactSolver` | the solution $\lambda$ of the contact problem | call | [Chapter 23](chapter23.md) |
| `VelocityConstraint` | $A(q)\, v - c(q) = 0$ | call, `dim` | [Chapter 28](chapter28.md) |

A check such as `isinstance(group, dm.LieGroup)` tests whether an object has
the operations and fields. It does not test whether they are correct, which is
the task of the notebooks.

## 2. Classes

The classes are the special cases of the book. Each one satisfies the protocol
in the first column:

:::{div}
:class: keys-2

| Protocol | Class | Special case |
|---|---|---|
| `Lagrangian` | `HarmonicOscillator`, `Pendulum`, `DoublePendulum` | systems in joint angles, Part I |
| | `FreeRotation`, `HeavyTop`, `RigidBody` | one rigid body, Part II |
| | `Bodies` | several rigid bodies, Part III |
| | `Restricted` | a mechanism in minimal coordinates, Chapter 16 |
| `Quadrature` | `LeftRectangle`, `RightRectangle` | symplectic Euler |
| | `Trapezoid` | Störmer-Verlet |
| | `Midpoint` | implicit midpoint rule |
| `DiscreteLagrangian` | `Discretized`, `GroupDiscretized` | a Lagrangian and a rule |
| | `MoserVeselov` | straight chords between rotations, Chapter 11 |
| | `Reduced` | restriction after discretization, Chapter 16 |
| | `Galerkin` | polynomial paths, Chapter 27 |
| `Force` | `JointTorque`, `JointDamping`, `SumOfForces` | motors and dampers |
| `DiscreteForce` | `NoForce`, `MidpointForce`, `EndpointForce`, `JointTorques` | the place in the step where a force acts |
| `LieGroup` | `Euclidean(n)`, `SO3`, `SE3` | flat coordinates, rotations, rigid motions |
| | `UnitQuaternion` | rotations as four numbers, Chapter 25 |
| | `Product`, `Power` | several factors that multiply independently |
| `Retraction` | `Exponential`, `Cayley`, `QuaternionCayley` | the path within a step |
| | `PairRetraction`, `PowerRetraction` | one retraction for each factor |
| `Constraint` | `Joints`, `Unconstrained` | all joints of a mechanism, no joint |
| `Joint` | `Rod`, `BallJoint`, `Hinge`, `Slider`, `Weld`, `Free` | one, three, five, five, six and no equations |
| `Cone` | `FrictionCone`, `FrictionPyramid`, `Frictionless` | exact cone, pyramid, normal impulse only |
| `ContactGeometry` | `BoxOnFloor`, `SpheresOnBox` | corners on a plane, balls on a box |
| | `Together`, `Closest` | the union of geometries, the closest contacts |
| `ContactLaw` | `RigidContact(beta=1)` | exact Coulomb friction |
| | `RigidContact(beta=0)` | convex contact |
| | `BouncingContact` | restitution |
| | `CompliantContact` | springs and dampers |
| `ContactSolver` | `gauss_seidel`, `matrix_gauss_seidel` | one contact after the other |
| | `newton` | compliant convex contact |
| | `admm` | operator splitting |
| | `interior_point` | exact friction and barriers |

:::

## 3. Steps and rollouts

Each algorithm is written once against the protocols. A **step** maps the
state $(q_k, p_k)$ to $(q_{k+1}, p_{k+1})$, and a **rollout** repeats it:

| Step | Rollout | Equation | Systems |
|---|---|---|---|
| `step` | `rollout` | [](#chapter04-eq-pm) | flat coordinates, forces |
| `group_step` | `group_rollout` | [](#chapter11-eq-step) | any Lie group, forces |
| `constrained_step` | `constrained_rollout` | [](#chapter15-eq-step) | joints, dense linear system |
| `tree_step` | | [](#chapter15-eq-step) | joints that form a tree, linear cost |
| `contact_step` | `contact_rollout` | [](#chapter21-eq-step) | joints and contacts |
| `batch_step` | `batch_rollout` | [](#chapter26-eq-step) | many simulations of bodies with contacts |
| `galerkin_step` | | [](#chapter28-eq-stages) | higher order on any Lie group |
| `composed(step)` | | [](#chapter28-eq-composition) | order four from a symmetric step |
| `rolling_step` | | [](#chapter29-eq-step) | velocity constraints |
| `impact_step` | | [](#chapter30-eq-impact) | contacts with impact nodes |

Every step is a pure function of arrays with fixed shapes. The functions
`jax.jit`, `jax.vmap` and `jax.jacfwd` therefore apply to all of them.

## 4. Choosing the pieces of a simulator

A simulator consists of one choice for each protocol. The following
combinations are the ones that the examples of the book recommend:

| Task | Bodies and joints | Step | Contact law and solver |
|---|---|---|---|
| Pendulum or arm without contact | joint angles, `Restricted` with `HingeTree` | `group_step`, trapezoidal rule | |
| Long chain of hinges | `Bodies` with `Joints` | `tree_step` | |
| Free flight, spinning bodies | `RigidBody` on `SO3` $\times\, \mathbb{R}^3$ | `group_step` with `Cayley` or `Exponential` | |
| Free flight, high accuracy | the same | `composed` or `galerkin_step` | |
| Sliding, tumbling, stacking | `Bodies` | `contact_step` | `RigidContact`, `interior_point` |
| Grasp | `Bodies` with `Joints` | `contact_step`, `centred=True` | `CompliantContact(dt=1e6)`, `newton` |
| Few decisive impacts | `Bodies` | `impact_step` | `RigidContact` or `BouncingContact`, `interior_point` |
| Planning and learning | `DrivenBodies` | `batch_step` | `CompliantContact(d=1e3, dt=1e5)`, `matrix_gauss_seidel` with 20 sweeps |
| Wheels that never slip | any | `rolling_step` | |

The table gives a starting point for a new simulator. Each entry
can be replaced by another class of the same protocol. The functions
`contact_step` and `batch_step` also return the error of the contact problem,
which shows whether the solver was accurate enough.

---

Previous: [Appendix B: Formulas for SO(3) and SE(3)](appendix_b.md).
