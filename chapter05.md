---
numbering:
  enumerator: 5.%s
---
# Chapter 5: The action as a factor graph

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulator that is rewritten for every robot and every integrator cannot
be checked against the theory. This chapter gives each mathematical object
of Chapters 1 to 4 a Python protocol with the same name, and writes the
time step once, against the protocols. The discrete action becomes a chain
of factors, and the forced discrete Euler-Lagrange equations become the
stationarity condition of that chain. The chapter assumes Chapters 2 and 4,
Python with NumPy, and Newton's method. The code is the package `dmech` in
the repository of the book, and the companion notebook
[chapter05_examples.ipynb](chapter05_examples.ipynb) runs every listing.

## 1. From mathematical objects to protocols

*Each object of the theory is a protocol, and each special case is a class
that satisfies it.*

A protocol lists the operations that an algorithm may use on an object.
Python's `typing.Protocol` checks a class against a protocol by its
methods; the class does not inherit from the protocol. The step of
[](#chapter02-eq-pm) uses one operation of a discrete Lagrangian, its
evaluation at two configurations. Any object that provides the operation is
a valid argument of the step.

Part I has five protocols:

| Mathematical object | Protocol | Operation | Classes |
|---|---|---|---|
| Lagrangian $L(q, \dot{q})$ | `Lagrangian` | `L(q, v)` | `HarmonicOscillator`, `Pendulum`, `DoublePendulum` |
| Quadrature rule | `Quadrature` | `rule(L, q0, q1, h)` | `LeftRectangle`, `RightRectangle`, `Midpoint`, `Trapezoid` |
| Discrete Lagrangian $L_d(q_k, q_{k+1})$ | `DiscreteLagrangian` | `Ld(q0, q1, h)` | `Discretized` |
| Force $f(q, \dot{q}, u)$ | `Force` | `f(q, v, u)` | `JointDamping`, `JointTorque`, `SumOfForces` |
| Discrete forces $f_d^-, f_d^+$ | `DiscreteForce` | `left`, `right` | `NoForce`, `MidpointForce` |

The classes are the special cases of [Chapter 4](chapter04.md) and the
running examples of Part I.

JAX compiles one version of a generic function for each combination of
classes. A function such as the step is written once in terms of the
protocols. When `jax.jit` first sees it with a `Pendulum` and a `Midpoint`,
it traces the Python code with those classes and compiles the result; the
protocols and the method calls leave no cost in the compiled code. The
decorator `dmech.model` makes a class a frozen dataclass that JAX treats as
a tree of arrays, so an object is an ordinary argument of a compiled,
differentiated or batched function.

## 2. Lagrangian

*A Lagrangian is a callable of a configuration and a velocity that returns
a scalar.*

The protocol has one method:

```python
@runtime_checkable
class Lagrangian(Protocol):
    """A Lagrangian L(q, v): configuration and velocity to a scalar."""

    def __call__(self, q: Array, v: Array) -> Array: ...
```

The configuration `q` and the velocity `v` are arrays of shape `(n,)`, and
the result is a scalar array.

The pendulum is a class whose fields are its parameters:

```python
@model
class Pendulum:
    """L = m l^2 v^2 / 2 + m g l cos(q), with q the angle from the vertical."""
    m: float = 1.0
    l: float = 1.0
    g: float = 9.81

    def __call__(self, q: Array, v: Array) -> Array:
        kinetic = 0.5 * self.m * self.l ** 2 * jnp.sum(v ** 2)
        return kinetic + self.m * self.g * self.l * jnp.sum(jnp.cos(q))
```

The method is the formula $L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g
\ell \cos\theta$ of [Chapter 1](chapter01.md).

The double pendulum states its kinematics and leaves the mass matrix to
automatic differentiation:

```python
@model
class DoublePendulum:
    m1: float = 1.0
    m2: float = 1.0
    l1: float = 1.0
    l2: float = 1.0
    g: float = 9.81

    def positions(self, q: Array) -> Array:
        """Cartesian positions of the two masses, one per row."""
        a, b = q[0], q[0] + q[1]
        x1 = self.l1 * jnp.array([jnp.sin(a), -jnp.cos(a)])
        x2 = x1 + self.l2 * jnp.array([jnp.sin(b), -jnp.cos(b)])
        return jnp.stack([x1, x2])

    def __call__(self, q: Array, v: Array) -> Array:
        x, xdot = jax.jvp(self.positions, (q,), (v,))
        masses = jnp.array([self.m1, self.m2])
        kinetic = 0.5 * jnp.sum(masses * jnp.sum(xdot ** 2, axis=1))
        potential = self.g * jnp.sum(masses * x[:, 1])
        return kinetic - potential
```

The method `positions` is the map $\varphi$ of
[](#chapter03-eq-embedding), and `jax.jvp` returns $\varphi(q)$ together
with $D\varphi(q)\, \dot{q}$. The class evaluates the restricted Lagrangian
of [](#chapter03-eq-reduced). No rod force, mass matrix or Coriolis term is
written by hand.

The quantities that Chapter 1 derives from a Lagrangian are generic
functions of the protocol:

```python
def momentum(lagrangian: Lagrangian, q: Array, v: Array) -> Array:
    """The conjugate momentum p = dL/dv."""
    return jax.grad(lagrangian, argnums=1)(q, v)


def energy(lagrangian: Lagrangian, q: Array, v: Array) -> Array:
    """The energy E = p . v - L."""
    return jnp.dot(momentum(lagrangian, q, v), v) - lagrangian(q, v)
```

These are [](#chapter01-eq-momentum) and [](#chapter01-eq-energy). They
apply to every class that satisfies `Lagrangian`.

## 3. Quadrature and DiscreteLagrangian

*A quadrature rule and a Lagrangian compose into a discrete Lagrangian.*

A discrete Lagrangian is a callable of two configurations and the time
step:

```python
@runtime_checkable
class DiscreteLagrangian(Protocol):
    """A discrete Lagrangian L_d(q0, q1, h): two configurations to a scalar."""

    def __call__(self, q0: Array, q1: Array, h: float) -> Array: ...
```

The step depends on this protocol alone. A discrete Lagrangian that is not
built by quadrature, such as the Lie group discrete Lagrangians of Part II,
satisfies it as well.

A quadrature rule is a callable that evaluates a Lagrangian on one step:

```python
@model
class Midpoint:
    """h L((q0 + q1) / 2, (q1 - q0) / h)."""

    def __call__(self, lagrangian: Lagrangian, q0: Array, q1: Array,
                 h: float) -> Array:
        return h * lagrangian(0.5 * (q0 + q1), (q1 - q0) / h)
```

This is $L_d^{1/2}$ of [](#chapter04-eq-alpha). The classes
`LeftRectangle`, `RightRectangle` and `Trapezoid` differ in one line each.

The class `Discretized` composes a Lagrangian and a quadrature rule:

```python
@model
class Discretized:
    """The discrete Lagrangian of a Lagrangian under a quadrature rule."""
    lagrangian: Lagrangian
    quadrature: Quadrature

    def __call__(self, q0: Array, q1: Array, h: float) -> Array:
        return self.quadrature(self.lagrangian, q0, q1, h)
```

The expression `Discretized(Pendulum(), Trapezoid())` is the discrete
Lagrangian of the Störmer-Verlet method for the pendulum. The three
Lagrangians and four rules of Part I give twelve integrators from seven
classes and `Discretized`.

The derivatives $D_1 L_d$ and $D_2 L_d$ come from automatic
differentiation:

```python
def D1(Ld: DiscreteLagrangian, q0: Array, q1: Array, h: float) -> Array:
    """The derivative of L_d with respect to its first argument."""
    return jax.grad(Ld, argnums=0)(q0, q1, h)


def D2(Ld: DiscreteLagrangian, q0: Array, q1: Array, h: float) -> Array:
    """The derivative of L_d with respect to its second argument."""
    return jax.grad(Ld, argnums=1)(q0, q1, h)
```

For the pendulum under the midpoint rule, the notebook asserts that `D1`
and `D2` equal the hand-derived expressions of Section 4 of Chapter 4.

## 4. DiscreteForce

*A discrete force provides the left and right forces of one step.*

The protocol has one method for each of the two forces of
[](#chapter02-eq-fd):

```python
@runtime_checkable
class DiscreteForce(Protocol):
    """The left and right discrete forces of one step."""

    def left(self, q0: Array, q1: Array, h: float, u: Array) -> Array: ...

    def right(self, q0: Array, q1: Array, h: float, u: Array) -> Array: ...
```

The argument `u` is the control input of the step.

The class `MidpointForce` discretizes a continuous force by
[](#chapter04-eq-force):

```python
@model
class MidpointForce:
    """Both discrete forces equal (h / 2) f at the midpoint of the step."""
    force: Force

    def _half(self, q0: Array, q1: Array, h: float, u: Array) -> Array:
        return 0.5 * h * self.force(0.5 * (q0 + q1), (q1 - q0) / h, u)

    def left(self, q0: Array, q1: Array, h: float, u: Array) -> Array:
        return self._half(q0, q1, h, u)

    def right(self, q0: Array, q1: Array, h: float, u: Array) -> Array:
        return self._half(q0, q1, h, u)
```

A `Force` is a callable `f(q, v, u)`; `JointDamping(c)` returns $-c\,
\dot{q}$ and `JointTorque()` returns $u$. The class `NoForce` returns zero
from both methods and is the default of the step.

## 5. Solving a step

*The step solves the momentum equation for the next configuration by
Newton's method with a fixed number of iterations.*

The step function is the position-momentum form [](#chapter02-eq-pm):

```python
def step(Ld: DiscreteLagrangian, q0: Array, p0: Array, h: float,
         force: DiscreteForce = NoForce(), u: Array = 0.0,
         iterations: int = NEWTON_ITERATIONS) -> tuple[Array, Array]:
    def residual(q1):
        return p0 + D1(Ld, q0, q1, h) + force.left(q0, q1, h, u)

    def newton(q1, _):
        jacobian = jax.jacfwd(residual)(q1)
        return q1 - jnp.linalg.solve(jacobian, residual(q1)), None

    q1, _ = jax.lax.scan(newton, q0, None, length=iterations)
    p1 = D2(Ld, q0, q1, h) + force.right(q0, q1, h, u)
    return q1, p1
```

The function `residual` is the first line of [](#chapter02-eq-pm), moved to
one side. Newton's method starts from `q1 = q0`, and `jax.jacfwd` supplies
the Jacobian, which is $D_2 D_1 L_d$ plus the derivative of the left force.
The last two lines evaluate the second line of [](#chapter02-eq-pm).

The iteration count is fixed so that every step has the same sequence of
operations. A compiled JAX function cannot stop a loop early for some
elements of a batch and not for others, and a fixed count of 12 keeps the
function batchable with `jax.vmap`. For the double pendulum with $h =
0.01$, the notebook asserts a residual below $10^{-11}$ after the step.
Section 7 of [Chapter 6](chapter06.md) discusses the steps for which a
fixed count fails.

The same step function advances every system of Part I. The notebook
compiles `jax.jit(dmech.step)` and calls it with a pendulum and with a
double pendulum; JAX compiles one version for each. A rollout is a
`jax.lax.scan` of the step over a sequence of controls, and `jax.vmap` maps
a rollout over 1,000 initial angles without a change to the step.

## 6. The action as a factor graph

*The discrete action is a chain of factors whose stationarity condition is
the discrete Euler-Lagrange equations.*

The discrete action is a sum of terms that each involve two neighbouring
configurations:

(chapter05-eq-chain)=
$$
S_d(q_0, \dots, q_N) = L_d(q_0, q_1) + L_d(q_1, q_2) + \dots + L_d(q_{N-1}, q_N) .
$$

In a factor graph [\[1\]](#ch05-dellaert2017), the configurations are the
variables and each term is a factor that connects two of them. The graph is
a chain, the same graph as that of a smoothing problem in state estimation.
The code is one line, a `jax.vmap` of the discrete Lagrangian over
consecutive pairs followed by a sum.

The gradient of the action at an interior variable is the left-hand side of
the discrete Euler-Lagrange equations:

(chapter05-eq-gradient)=
$$
\frac{\partial S_d}{\partial q_k}
 = D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) .
$$

Only the two factors that touch $q_k$ contribute. A discrete path is a
trajectory of the simulator exactly when this gradient vanishes at every
interior variable. At the two ends, the gradient is $-p_0$ and $p_N$, by
[](#chapter02-eq-pm). The notebook simulates 200 steps of the double
pendulum and differentiates the action of the result with `jax.grad`: the
largest interior component is $1.1 \times 10^{-13}$, and the end components
equal $-p_0$ and $p_N$.

The factor graph of mechanics differs from the factor graph of estimation
in two ways. First, a trajectory is a stationary point of the action and
**NOT** a minimum. The Hessian of the action of the 200-step trajectory has
2 negative and 396 positive eigenvalues, so a solver that assumes a
positive definite Hessian, such as Gauss-Newton, does not apply. Second, a
force is not the gradient of a factor. The discrete forces add to the
gradient [](#chapter05-eq-gradient) directly, which gives
[](#chapter02-eq-del).

A forward simulation solves the stationarity conditions one variable at a
time. The condition at $q_k$ involves $q_{k-1}$, $q_k$ and $q_{k+1}$. With
the first two known, it determines $q_{k+1}$, and the step of Section 5
performs this solve. The chain structure is what makes the forward solve
possible: each condition introduces one new unknown. Parts III and IV add
factors for joints and contacts between the bodies of one time step, and
the solve of one step then becomes a sparse linear algebra problem.

## 7. Summary

Three things carry forward from this chapter.

- The objects of Part I are five protocols: `Lagrangian`, `Quadrature`,
  `DiscreteLagrangian`, `Force` and `DiscreteForce`. A special case is a
  class that satisfies one of them.
- The function `step` implements the position-momentum form
  [](#chapter02-eq-pm) once, for every discrete Lagrangian and discrete
  force, with derivatives from automatic differentiation.
- The discrete action is a chain of factors, and a trajectory is a
  stationary point of it that is not a minimum.

**Where this leads.** [Chapter 6](chapter06.md) runs the code on the
pendulum and the double pendulum and measures energy, momentum and
phase-space area. Chapter 11 adds the `LieGroup` protocol, with which the
same step advances a rigid body.

(chapter05-references)=
## 8. References

(ch05-dellaert2017)=
\[1\] F. Dellaert and M. Kaess,
[Factor graphs for robot perception](https://doi.org/10.1561/2300000043),
*Foundations and Trends in Robotics*, 6(1-2):1-139, 2017. Factor graphs,
their chain-structured special cases and their solution by elimination.

---

Previous: [Chapter 4: Integrators as choices of discrete Lagrangian](chapter04.md).
Next: [Chapter 6: Pendulum and double pendulum](chapter06.md).
