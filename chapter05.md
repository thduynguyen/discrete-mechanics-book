---
numbering:
  enumerator: 5.%s
---
# Chapter 5: The action as a factor graph

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulator rewritten from scratch for every robot and every integrator
cannot be verified cleanly against the general theory. Hand-deriving mass
matrices, Coriolis terms, and integrator updates for each mechanism also
duplicates work that automatic differentiation can perform once.

This chapter maps each mathematical object of Chapters 1 to 4 to a Python
protocol and implements the time step once. It then interprets the
discrete action as a chain of factors whose stationarity condition is the
forced discrete Euler-Lagrange equation. The chapter assumes Chapters 2
and 4, Python with NumPy, and Newton's method. The code lives in the
`dmech` package of this repository, and the companion notebook
[chapter05_examples.ipynb](chapter05_examples.ipynb) runs every listing.

## 1. From mathematical objects to protocols

Naive simulator code mixes the system model, quadrature rule and
time-stepping solver together even though Chapters 1 to 4 separate them.
This section maps each mathematical object to a Python **protocol** and
explains how JAX compiles generic protocol-based functions with zero
runtime overhead.

A protocol specifies the operations that an algorithm may call on an
object without requiring inheritance. Python's `typing.Protocol` checks a
class structurally by its methods. Because the step [](#chapter02-eq-pm)
needs only to evaluate $L_d$ at two configurations, any class providing
that operation works as an argument to the step.

Part I defines five protocols that mirror the objects of Chapters 1 to 4:

| Mathematical object | Protocol | Operation | Classes |
|---|---|---|---|
| Lagrangian $L(q, \dot{q})$ | `Lagrangian` | `L(q, v)` | `HarmonicOscillator`, `Pendulum`, `DoublePendulum` |
| Quadrature rule | `Quadrature` | `rule(L, q0, q1, h)` | `LeftRectangle`, `RightRectangle`, `Midpoint`, `Trapezoid` |
| Discrete Lagrangian $L_d(q_k, q_{k+1})$ | `DiscreteLagrangian` | `Ld(q0, q1, h)` | `Discretized` |
| Force $f(q, \dot{q}, u)$ | `Force` | `f(q, v, u)` | `JointDamping`, `JointTorque`, `SumOfForces` |
| Discrete forces $f_d^-, f_d^+$ | `DiscreteForce` | `left`, `right` | `NoForce`, `MidpointForce` |

The concrete classes implement the quadrature rules of
[Chapter 4](chapter04.md) and the running examples of Part I.

JAX compiles a specialized version of each generic function for every
combination of concrete classes. When `jax.jit` first traces `step` with a
`Pendulum` and a `Midpoint`, it inlines the method calls and compiles raw
array operations, leaving no Python dispatch overhead. The decorator
`dmech.model` turns a class into a frozen dataclass registered as a JAX
pytree, so model objects pass directly into compiled, differentiated, or
batched functions.

## 2. Lagrangian

Every mechanical system enters the theory of Chapter 1 through one scalar
function $L(q, \dot{q})$. Here we define the `Lagrangian` protocol,
implement `Pendulum` and `DoublePendulum`, and derive conjugate momentum
and energy generically via automatic differentiation.

The `Lagrangian` protocol requires a single call method:

```python
@runtime_checkable
class Lagrangian(Protocol):
    """A Lagrangian L(q, v): configuration and velocity to a scalar."""

    def __call__(self, q: Array, v: Array) -> Array: ...
```

Both `q` and `v` are one-dimensional arrays of shape `(n,)`, and the return
value is a scalar array.

The `Pendulum` class stores its physical parameters as fields and
evaluates its Lagrangian directly:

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

This method implements $L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g
\ell \cos\theta$ from [Chapter 1](chapter01.md).

The `DoublePendulum` class specifies only forward kinematics and delegates
the mass matrix to automatic differentiation:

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

Here `positions` is the constraint-surface map $\varphi$ of
[](#chapter03-eq-embedding), and `jax.jvp` computes $\varphi(q)$ together
with $D\varphi(q)\, \dot{q}$. The method evaluates the restricted
Lagrangian [](#chapter03-eq-reduced) without hand-coding any rod force,
mass matrix, or Coriolis term.

Conjugate momentum and energy are generic functions written against the
`Lagrangian` protocol:

```python
def momentum(lagrangian: Lagrangian, q: Array, v: Array) -> Array:
    """The conjugate momentum p = dL/dv."""
    return jax.grad(lagrangian, argnums=1)(q, v)


def energy(lagrangian: Lagrangian, q: Array, v: Array) -> Array:
    """The energy E = p . v - L."""
    return jnp.dot(momentum(lagrangian, q, v), v) - lagrangian(q, v)
```

These functions implement [](#chapter01-eq-momentum) and
[](#chapter01-eq-energy) for every class satisfying `Lagrangian`.

## 3. Quadrature and DiscreteLagrangian

The position-momentum update of Chapter 2 operates on a discrete
Lagrangian $L_d(q_k, q_{k+1})$ rather than directly on $L(q, \dot{q})$.
This section defines `DiscreteLagrangian` and `Quadrature`, composes them
through `Discretized`, and obtains $D_1 L_d$ and $D_2 L_d$ automatically.

A `DiscreteLagrangian` maps two consecutive configurations and a time step
to a scalar:

```python
@runtime_checkable
class DiscreteLagrangian(Protocol):
    """A discrete Lagrangian L_d(q0, q1, h): two configurations to a scalar."""

    def __call__(self, q0: Array, q1: Array, h: float) -> Array: ...
```

Because the time step depends only on this protocol, discrete Lagrangians
that do not arise from flat quadrature—such as the Lie group discrete
Lagrangians of Part II—plug into the same solver.

A `Quadrature` rule turns any `Lagrangian` into a discrete action over one
step:

```python
@model
class Midpoint:
    """h L((q0 + q1) / 2, (q1 - q0) / h)."""

    def __call__(self, lagrangian: Lagrangian, q0: Array, q1: Array,
                 h: float) -> Array:
        return h * lagrangian(0.5 * (q0 + q1), (q1 - q0) / h)
```

This implements $L_d^{1/2}$ from [](#chapter04-eq-alpha). The companion
classes `LeftRectangle`, `RightRectangle`, and `Trapezoid` differ by one
line each.

The `Discretized` wrapper binds a `Lagrangian` and a `Quadrature` into a
`DiscreteLagrangian`:

```python
@model
class Discretized:
    """The discrete Lagrangian of a Lagrangian under a quadrature rule."""
    lagrangian: Lagrangian
    quadrature: Quadrature

    def __call__(self, q0: Array, q1: Array, h: float) -> Array:
        return self.quadrature(self.lagrangian, q0, q1, h)
```

For example, `Discretized(Pendulum(), Trapezoid())` builds the
Störmer-Verlet discrete Lagrangian for the pendulum. Together, the three
Lagrangians and four quadrature rules of Part I yield twelve integrators
from seven small classes and `Discretized`.

Automatic differentiation supplies the endpoint derivatives $D_1 L_d$ and
$D_2 L_d$:

```python
def D1(Ld: DiscreteLagrangian, q0: Array, q1: Array, h: float) -> Array:
    """The derivative of L_d with respect to its first argument."""
    return jax.grad(Ld, argnums=0)(q0, q1, h)


def D2(Ld: DiscreteLagrangian, q0: Array, q1: Array, h: float) -> Array:
    """The derivative of L_d with respect to its second argument."""
    return jax.grad(Ld, argnums=1)(q0, q1, h)
```

For the pendulum under the midpoint rule, the companion notebook asserts
that `D1` and `D2` match the hand-derived formulas of Section 4 of
Chapter 4.

## 4. DiscreteForce

Non-conservative forces such as motor torques and joint damping enter the
variational principle through the left and right discrete forces of
[](#chapter02-eq-fd). To keep force models interchangeable, we define the
`DiscreteForce` protocol and discretize continuous forces with
`MidpointForce`.

The `DiscreteForce` protocol provides one method for each endpoint impulse:

```python
@runtime_checkable
class DiscreteForce(Protocol):
    """The left and right discrete forces of one step."""

    def left(self, q0: Array, q1: Array, h: float, u: Array) -> Array: ...

    def right(self, q0: Array, q1: Array, h: float, u: Array) -> Array: ...
```

The argument `u` passes the control input held constant over the step.

The `MidpointForce` class applies the midpoint rule
[](#chapter04-eq-force) to any continuous `Force`:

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

A `Force` is a callable `f(q, v, u)`: `JointDamping(c)` returns
$-c\, \dot{q}$, and `JointTorque()` returns $u$. The default `NoForce`
class returns zero from both methods for conservative systems.

## 5. Solving a step

With `DiscreteLagrangian` and `DiscreteForce` defined, we can implement
the position-momentum update [](#chapter02-eq-pm) once for every system
and quadrature rule in Part I. This section writes the generic `step`
function using a fixed-iteration Newton solver and explains how fixed
iterations keep **rollouts** compilable and batchable.

The `step` function solves the first line of [](#chapter02-eq-pm) for
`q1` and evaluates the second line for `p1`:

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

Here `residual` moves all terms of the first line of [](#chapter02-eq-pm)
to one side. Newton's method initializes at `q1 = q0` and calls
`jax.jacfwd` for the exact Jacobian $D_2 D_1 L_d + D_2 f_d^-$. Once `q1`
is found, the final line evaluates $p_1$ directly.

Fixing the Newton iteration count keeps the compiled loop uniform across
batched trajectories. A compiled JAX function cannot exit a loop early for
some batch elements while continuing others, so a fixed count of 12
iterations preserves full compatibility with `jax.vmap`. For the double
pendulum at $h = 0.01$, the notebook asserts a residual below $10^{-11}$
after one step. Section 7 of [Chapter 6](chapter06.md) examines regimes
where a fixed count fails.

One `step` function advances every system of Part I and composes directly
into batched trajectories. The notebook compiles `jax.jit(dmech.step)` and
runs it on both `Pendulum` and `DoublePendulum`, with JAX specializing one
kernel for each. Chaining `step` with `jax.lax.scan` over a control
sequence produces a rollout, and `jax.vmap` maps that rollout across 1,000
initial angles without modifying `step`.

## 6. The action as a factor graph

Advancing one configuration at a time hides the global structure that
connects every configuration along a trajectory. Viewing the discrete
action as a **factor graph** exposes why forward stepping works on a
chain, why trajectories are saddle points rather than minima, and how
Parts III and IV add joints and contacts to the same graph.

The discrete action sums factors that each couple two consecutive
configurations:

(chapter05-eq-chain)=
$$
S_d(q_0, \dots, q_N) = L_d(q_0, q_1) + L_d(q_1, q_2) + \dots + L_d(q_{N-1}, q_N) .
$$

In factor-graph terminology [\[1\]](#ch05-dellaert2017), the configurations
$q_k$ are variables and each term $L_d(q_k, q_{k+1})$ is a binary factor
linking adjacent variables. The resulting graph is a chain identical to a
smoothing graph in state estimation, and evaluating $S_d$ in JAX takes one
`jax.vmap` over consecutive pairs followed by a sum.

Differentiating the discrete action at any interior variable recovers the
discrete Euler-Lagrange residual:

(chapter05-eq-gradient)=
$$
\frac{\partial S_d}{\partial q_k}
 = D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) .
$$

Only the two factors incident to $q_k$ contribute to this derivative. A
discrete path is a conservative trajectory if and only if
[](#chapter05-eq-gradient) vanishes at every interior node; at the two
endpoints, the gradient equals $-p_0$ and $p_N$ by [](#chapter02-eq-pm).
The notebook simulates 200 steps of the double pendulum and applies
`jax.grad` to $S_d$: the largest interior gradient component is $1.1
\times 10^{-13}$, and the boundary gradients match $-p_0$ and $p_N$.

The factor graph of mechanics differs from an estimation factor graph in
two critical respects. First, a physical trajectory is a stationary point
of $S_d$ and **NOT** a minimum: the Hessian of the 200-step double
pendulum action has 2 negative and 396 positive eigenvalues, so solvers
that assume positive definiteness, such as Gauss-Newton, do not apply.
Second, non-conservative forces do not come from the gradient of a scalar
factor; they add directly to [](#chapter05-eq-gradient) to produce
[](#chapter02-eq-del).

Forward simulation exploits the chain structure to solve stationarity one
variable at a time. Each interior condition links $(q_{k-1}, q_k,
q_{k+1})$, introducing a single new unknown $q_{k+1}$ once the previous
two are known; the `step` function of Section 5 performs that local solve.
Parts III and IV attach joint and contact factors between multiple bodies
at the same time step, turning each step into a sparse linear-algebra
problem on that single-step graph.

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
phase-space area. [Chapter 11](chapter11.md) adds the `LieGroup` protocol,
with which the same step advances a rigid body.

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
