---
numbering:
  enumerator: 2.%s
---
# Chapter 2: The discrete variational principle

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulator must advance a system by millions of time steps without
creating energy or momentum. A method that
replaces the derivatives in the Euler-Lagrange equations by differences
gives no such guarantee. This chapter discretizes the Lagrange-d'Alembert
principle of [Chapter 1](chapter01.md) instead of its equations. It derives
the discrete Euler-Lagrange equations, the discrete momentum, the discrete
Noether theorem and the symplectic property of the step. It assumes
Chapter 1. The result is [](#chapter00-eq-step) without its constraint and
contact terms, which Parts III and IV add.

## 1. Statement

*A discrete path makes the discrete action stationary, up to the virtual
work of the discrete forces.*

A discrete path replaces the path of Chapter 1. It is a sequence of
configurations $q_0, q_1, \dots, q_N$ in $\mathbb{R}^n$, where $q_k$
approximates the configuration at time $t_k = kh$. A discrete path has no
velocities. Two neighbouring configurations carry the information that a
configuration and a velocity carry in the continuous theory.

A discrete Lagrangian approximates the action of the path over one time
step:

(chapter02-eq-ld)=
$$
L_d(q_k, q_{k+1}) \approx \int_{t_k}^{t_{k+1}} L\big(q(t), \dot{q}(t)\big)\, dt .
$$

The function $L_d$ takes two configurations and returns a scalar. It
depends on $h$, which the notation omits. Its derivatives with respect to
its first and second argument are $D_1 L_d$ and $D_2 L_d$. The discrete
action of a discrete path is the sum $S_d = \sum_{k=0}^{N-1}
L_d(q_k, q_{k+1})$. [Chapter 4](chapter04.md) builds discrete Lagrangians
from quadrature rules; this chapter uses only that $L_d$ is a smooth
function of two configurations.

Two discrete forces approximate the virtual work of the applied force over
one time step:

(chapter02-eq-fd)=
$$
f_d^-(q_k, q_{k+1}) \cdot \delta q_k + f_d^+(q_k, q_{k+1}) \cdot \delta q_{k+1}
\approx \int_{t_k}^{t_{k+1}} f \cdot \delta q\, dt .
$$

The left force $f_d^-$ is the share of the work that the variation of the
first configuration receives, and the right force $f_d^+$ is the share of
the second. Both have units of force times time. Both may depend on a
control input $u_k$ that is constant over the step.

The discrete Lagrange-d'Alembert principle selects the discrete paths that
a simulator computes:

(chapter02-eq-principle)=
$$
\delta \sum_{k=0}^{N-1} L_d(q_k, q_{k+1})
 + \sum_{k=0}^{N-1} \Big( f_d^-(q_k, q_{k+1}) \cdot \delta q_k
 + f_d^+(q_k, q_{k+1}) \cdot \delta q_{k+1} \Big) = 0 .
$$

The equation must hold for all variations $\delta q_1, \dots,
\delta q_{N-1}$ of the interior configurations, with $\delta q_0 =
\delta q_N = 0$. Marsden and West [\[1\]](#ch02-marsden2001) develop the
theory that follows from this principle. An integrator derived from it is a
variational integrator.

## 2. Derivation

*The principle holds exactly when every interior configuration satisfies
the forced discrete Euler-Lagrange equations.*

The principle is equivalent to one equation per interior configuration, the
forced discrete Euler-Lagrange equations:

(chapter02-eq-del)=
$$
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1})
 + f_d^+(q_{k-1}, q_k) + f_d^-(q_k, q_{k+1}) = 0, \qquad k = 1, \dots, N-1 .
$$

The configuration $q_k$ appears in two terms of the discrete action,
$L_d(q_{k-1}, q_k)$ and $L_d(q_k, q_{k+1})$, and in two terms of the virtual
work. Collecting the coefficient of $\delta q_k$ in
[](#chapter02-eq-principle) gives the left-hand side of
[](#chapter02-eq-del). The variations are independent, so each coefficient
vanishes. The sum $f_d^+(q_{k-1}, q_k) + f_d^-(q_k, q_{k+1})$ is the force
$f_k$ of [](#chapter00-eq-step). No integration by parts is needed: the
rearrangement of a finite sum takes its place.

Equation [](#chapter02-eq-del) defines one step of the simulator. Given
$q_{k-1}$ and $q_k$, it is a system of $n$ equations for the $n$ unknowns
$q_{k+1}$. The system has a unique solution near $q_k$ when the matrix
$D_1 D_2 L_d(q_k, q_{k+1})$ of mixed second derivatives is invertible. A
discrete Lagrangian with this property is called regular. The discrete
Lagrangians of [Chapter 4](chapter04.md) are regular for small $h$ when the
mass matrix is invertible.

The discrete momentum splits [](#chapter02-eq-del) into two equations that
involve one step each:

(chapter02-eq-pm)=
$$
\begin{aligned}
p_k &= -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \\
p_{k+1} &= D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
\end{aligned}
$$

The second line, shifted by one step, defines $p_k$ from the step that ends
at $q_k$. The first line defines $p_k$ from the step that starts at $q_k$.
Equation [](#chapter02-eq-del) states that the two definitions agree.
Without forces, [](#chapter02-eq-pm) is the discrete form of
[](#chapter01-eq-endpoints): the momenta are the derivatives of the action
of one step with respect to its endpoints. Equations [](#chapter02-eq-pm)
are the position-momentum form of the integrator.

The position-momentum form advances a state $(q_k, p_k)$ to
$(q_{k+1}, p_{k+1})$. The simulator solves the first line of
[](#chapter02-eq-pm) for $q_{k+1}$ and evaluates the second line for
$p_{k+1}$. A simulation starts from $q_0$ and $p_0 =
\frac{\partial L}{\partial \dot{q}}(q_0, \dot{q}_0)$, the state that the
continuous problem prescribes. The two-step form [](#chapter02-eq-del)
needs $q_0$ and $q_1$ instead, and $q_1$ is not given.

## 3. Consequences

*The step conserves the momenta of symmetries, preserves the symplectic
form and has the order of accuracy of its discrete Lagrangian.*

A symmetry of the discrete Lagrangian controls the change of one component
of the discrete momentum over a step:

(chapter02-eq-noether)=
$$
p_{k+1} \cdot \xi(q_{k+1}) - p_k \cdot \xi(q_k)
 = f_d^-(q_k, q_{k+1}) \cdot \xi(q_k) + f_d^+(q_k, q_{k+1}) \cdot \xi(q_{k+1}) .
$$

A symmetry of $L_d$ is a family of maps $\Phi_s$ with
$L_d\big(\Phi_s(q_k), \Phi_s(q_{k+1})\big) = L_d(q_k, q_{k+1})$, and $\xi$
is its generator, as in [](#chapter01-eq-noether). Equation
[](#chapter02-eq-noether) is the discrete Noether theorem with forces.
Without forces, $p_k \cdot \xi(q_k)$ has the same value at every step, to
the accuracy of the nonlinear solve. The conservation is exact for every
$h$; it is **NOT** an approximation of order $h$. A discrete Lagrangian
inherits a symmetry of $L$ when the quadrature rule that builds it commutes
with $\Phi_s$, which holds for the rules of Chapter 4 and symmetries that
are affine maps.

:::{dropdown} Proof of the discrete Noether theorem with forces
Differentiate the symmetry condition with respect to $s$ at $s = 0$:

$$
D_1 L_d(q_k, q_{k+1}) \cdot \xi(q_k)
 + D_2 L_d(q_k, q_{k+1}) \cdot \xi(q_{k+1}) = 0 .
$$

Substitute $D_1 L_d = -p_k - f_d^-$ and $D_2 L_d = p_{k+1} - f_d^+$ from
[](#chapter02-eq-pm) and rearrange.
:::

Without forces, the step preserves the symplectic form:

(chapter02-eq-symplectic)=
$$
A^\top \Omega A = \Omega, \qquad
\Omega = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix} .
$$

Here $A$ is the $2n \times 2n$ Jacobian of the map $(q_k, p_k) \mapsto
(q_{k+1}, p_{k+1})$, and $I$ is the $n \times n$ identity. The matrix
$\Omega$ defines the symplectic form $\omega(a, b) = a^\top \Omega\, b$ of
two perturbations $a$ and $b$ of the state. For $n = 1$, $\omega(a, b)$ is
the oriented area of the parallelogram that $a$ and $b$ span, and
[](#chapter02-eq-symplectic) reduces to $\det A = 1$: the step preserves
area in the $(q, p)$ plane. For any $n$, the determinant of $A$ is 1, so
the step preserves volume. A map with property
[](#chapter02-eq-symplectic) is called symplectic. The exact flow of the
Euler-Lagrange equations without forces is symplectic, and the discrete
step shares the property because both have a generating function: the
action for the flow, $L_d$ for the step.

:::{dropdown} Proof that the step is symplectic
Let $a = D_1 D_1 L_d$, $b = D_1 D_2 L_d$ and $c = D_2 D_2 L_d$ denote the
blocks of second derivatives of $L_d(q_k, q_{k+1})$. The blocks $a$ and $c$
are symmetric. Perturb the step by $(\delta q_k, \delta q_{k+1})$. Equations
[](#chapter02-eq-pm) without forces give the perturbations of the momenta:

$$
\delta p_k = -a\, \delta q_k - b\, \delta q_{k+1}, \qquad
\delta p_{k+1} = b^\top \delta q_k + c\, \delta q_{k+1} .
$$

Take a second perturbation, marked by a prime. The symplectic form of the
two perturbations at the end of the step is

$$
\delta q_{k+1} \cdot \delta p_{k+1}' - \delta p_{k+1} \cdot \delta q_{k+1}'
 = \delta q_{k+1}^\top b^\top \delta q_k' - \delta q_k^\top b\, \delta q_{k+1}' ,
$$

because the terms with $c$ cancel by symmetry. At the start of the step,

$$
\delta q_k \cdot \delta p_k' - \delta p_k \cdot \delta q_k'
 = -\delta q_k^\top b\, \delta q_{k+1}' + \delta q_{k+1}^\top b^\top \delta q_k' ,
$$

because the terms with $a$ cancel. The two values are equal, which is
[](#chapter02-eq-symplectic).
:::

A symplectic step keeps the energy error bounded over long simulations.
The step does **NOT** conserve the energy [](#chapter01-eq-energy)
exactly. Backward error analysis shows that a symplectic integrator of
order $r$ follows, up to exponentially small terms, the exact flow of a
modified system whose energy differs from $E$ by $O(h^r)$. The energy error
of a bounded trajectory therefore oscillates with amplitude $O(h^r)$ and
has no drift over times that grow exponentially as $h$ decreases. The
statement requires an analytic Lagrangian and a fixed step $h$. Hairer,
Lubich and Wanner [\[2\]](#ch02-hairer2006) give the proof. A method that is
not symplectic, such as a Runge-Kutta method of order four, has an energy
error that grows with the number of steps. [Chapter 6](chapter06.md)
measures both behaviours.

The order of accuracy of the step equals the order to which $L_d$
approximates the exact discrete Lagrangian. The exact discrete Lagrangian
$L_d^E(q_k, q_{k+1})$ is the action [](#chapter01-eq-action) of the solution
of the Euler-Lagrange equations that goes from $q_k$ to $q_{k+1}$ in time
$h$. By [](#chapter01-eq-endpoints), its position-momentum form
[](#chapter02-eq-pm) returns the exact momenta, so its discrete path
samples the exact solution. If $L_d = L_d^E + O(h^{r+1})$, the step has
order $r$: the error of $(q_k, p_k)$ at a fixed time is $O(h^r)$
[\[1\]](#ch02-marsden2001). The accuracy of an integrator is therefore
decided by one scalar function.

With forces, the step is not symplectic and the energy changes by the work
of the discrete forces. The principle [](#chapter02-eq-principle) still
places the forces consistently with the momentum: equation
[](#chapter02-eq-noether) holds exactly. The energy balance
[](#chapter01-eq-energy) holds to the order of the method;
[Chapter 6](chapter06.md) measures the mismatch for a damped pendulum.

## 4. Summary

Three things carry forward from this chapter.

- The discrete Lagrange-d'Alembert principle [](#chapter02-eq-principle)
  defines a simulator from a discrete Lagrangian $L_d(q_k, q_{k+1})$ and two
  discrete forces. It is equivalent to the forced discrete Euler-Lagrange
  equations [](#chapter02-eq-del).
- The position-momentum form [](#chapter02-eq-pm) advances $(q_k, p_k)$ by
  solving $n$ equations for $q_{k+1}$.
- Without forces, the step conserves the momentum of every symmetry of
  $L_d$ exactly, is symplectic, and has the order to which $L_d$
  approximates the exact discrete Lagrangian.

**Where this leads.** [Chapter 3](chapter03.md) recovers the continuous
equations of motion from [](#chapter02-eq-del) in the limit $h \to 0$.
[Chapter 4](chapter04.md) chooses $L_d$ by quadrature and recovers the
symplectic Euler, Störmer-Verlet and implicit midpoint methods.
[Chapter 5](chapter05.md) implements the step.

(chapter02-references)=
## 5. References

(ch02-marsden2001)=
\[1\] J. E. Marsden and M. West,
[Discrete mechanics and variational integrators](https://doi.org/10.1017/S096249290100006X),
*Acta Numerica*, 10:357-514, 2001. The discrete variational principle,
discrete forces, the discrete Noether theorem and the order of variational
integrators.

(ch02-hairer2006)=
\[2\] E. Hairer, C. Lubich, and G. Wanner,
[*Geometric Numerical Integration*](https://doi.org/10.1007/3-540-30666-8),
2nd ed., Springer, 2006. Symplectic integrators and backward error
analysis.

---

Previous: [Chapter 1: Hamilton's principle and the Lagrange-d'Alembert principle](chapter01.md).
Next: [Chapter 3: Newton's law and the Euler-Lagrange equations](chapter03.md).
