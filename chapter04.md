---
numbering:
  enumerator: 4.%s
---
# Chapter 4: Integrators as choices of discrete Lagrangian

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulator needs a formula for the discrete Lagrangian, which the discrete
variational principle leaves open. This chapter builds discrete
Lagrangians from quadrature rules. Each rule reproduces a known integrator:
the two symplectic Euler methods, the Störmer-Verlet method and the
implicit midpoint rule. All of them therefore have the conservation
properties that [Chapter 2](chapter02.md) derives. The chapter assumes
Chapter 2. The companion notebook
[chapter04_examples.ipynb](chapter04_examples.ipynb) checks each
identification step for step.

## 1. The general result and its free choices

*The position-momentum form of the step leaves the quadrature rule and the
discretization of the force free.*

The general result is the position-momentum form of the forced discrete
Euler-Lagrange equations:

$$
p_k = -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \qquad
p_{k+1} = D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
$$

This is [](#chapter02-eq-pm). The discrete Lagrangian $L_d$ must
approximate the action of one step ([](#chapter02-eq-ld)), and the discrete
forces must approximate the virtual work of one step
([](#chapter02-eq-fd)).

A quadrature rule turns a Lagrangian into a discrete Lagrangian:

(chapter04-eq-alpha)=
$$
L_d^\alpha(q_k, q_{k+1}) = h\, L\big( (1 - \alpha)\, q_k + \alpha\, q_{k+1},\; v \big),
\qquad v = \frac{q_{k+1} - q_k}{h} .
$$

The rule approximates the path over the step by the straight line from
$q_k$ to $q_{k+1}$, whose velocity is $v$, and evaluates the Lagrangian at
one point of the line. The parameter $\alpha \in [0, 1]$ selects the point.
The trapezoidal rule averages the two ends: $L_d^{\mathrm{trap}} =
\tfrac{1}{2} L_d^0 + \tfrac{1}{2} L_d^1$.

The same quadrature idea discretizes the force:

(chapter04-eq-force)=
$$
f_d^-(q_k, q_{k+1}) = f_d^+(q_k, q_{k+1})
 = \frac{h}{2}\, f\!\left( \frac{q_k + q_{k+1}}{2},\; v,\; u_k \right) .
$$

The force is evaluated at the midpoint of the step, and each end of the
step receives half of its impulse. The examples of Part I use this choice
for joint damping and motor torques.

In Sections 2 to 4, the Lagrangian has a constant mass matrix:

(chapter04-eq-separable)=
$$
L(q, \dot{q}) = \tfrac{1}{2}\, \dot{q}^\top M \dot{q} - V(q) .
$$

A constant $M$ makes the classical forms of the integrators appear. Each
quadrature rule then produces one known method:

| Quadrature rule | $L_d$ | Integrator | Order | Section |
|---|---|---|---|---|
| Left rectangle | $L_d^0$ | Symplectic Euler, momentum first | 1 | 2 |
| Right rectangle | $L_d^1$ | Symplectic Euler, position first | 1 | 2 |
| Trapezoid | $\tfrac{1}{2} L_d^0 + \tfrac{1}{2} L_d^1$ | Störmer-Verlet, velocity Verlet, explicit Newmark | 2 | 3 |
| Midpoint | $L_d^{1/2}$ | Implicit midpoint rule | 2 | 4 |

For a mass matrix $M(q)$ that depends on the configuration, the same rules
define variational integrators whose steps are implicit.

## 2. Rectangle rules: the symplectic Euler methods

*The left and right rectangle rules give the two symplectic Euler methods.*

The left rectangle rule evaluates the potential at the start of the step:

(chapter04-eq-left)=
$$
L_d^0 = \tfrac{h}{2}\, v^\top M v - h\, V(q_k)
\quad \Longrightarrow \quad
p_{k+1} = p_k - h\, \nabla V(q_k), \qquad
q_{k+1} = q_k + h\, M^{-1} p_{k+1} .
$$

The derivatives are $D_1 L_d^0 = -M v - h \nabla V(q_k)$ and $D_2 L_d^0 =
M v$. The second line of [](#chapter02-eq-pm) gives $p_{k+1} = M v$, and the
first line gives $p_k = p_{k+1} + h \nabla V(q_k)$. The method updates the
momentum with the force at the old position, then the position with the
new momentum.

The right rectangle rule evaluates the potential at the end of the step:

(chapter04-eq-right)=
$$
L_d^1 = \tfrac{h}{2}\, v^\top M v - h\, V(q_{k+1})
\quad \Longrightarrow \quad
q_{k+1} = q_k + h\, M^{-1} p_k, \qquad
p_{k+1} = p_k - h\, \nabla V(q_{k+1}) .
$$

The derivatives are $D_1 L_d^1 = -M v$ and $D_2 L_d^1 = M v - h
\nabla V(q_{k+1})$. The method updates the position with the old momentum,
then the momentum with the force at the new position.

Both methods are explicit and of first order. They are the two variants of
the symplectic Euler method [\[1\]](#ch04-hairer2006), also called
semi-implicit Euler. Each differs from the explicit Euler method only in
which of the two updates uses a new value. That difference makes the step
symplectic, by [](#chapter02-eq-symplectic). For the pendulum with $h =
0.05$, the notebook asserts that each rule and its classical method agree
to $10^{-13}$ after one step.

## 3. The trapezoidal rule: the Störmer-Verlet method

*The trapezoidal rule gives the Störmer-Verlet method.*

The trapezoidal rule evaluates the potential at both ends of the step:

(chapter04-eq-verlet)=
$$
\begin{aligned}
p_{k+1/2} &= p_k - \tfrac{h}{2}\, \nabla V(q_k), \\
q_{k+1} &= q_k + h\, M^{-1} p_{k+1/2}, \\
p_{k+1} &= p_{k+1/2} - \tfrac{h}{2}\, \nabla V(q_{k+1}) .
\end{aligned}
$$

The discrete Lagrangian is $L_d^{\mathrm{trap}} = \tfrac{h}{2}\, v^\top M v -
\tfrac{h}{2} \big( V(q_k) + V(q_{k+1}) \big)$, with $D_1
L_d^{\mathrm{trap}} = -M v - \tfrac{h}{2} \nabla V(q_k)$ and $D_2
L_d^{\mathrm{trap}} = M v - \tfrac{h}{2} \nabla V(q_{k+1})$. The first line
of [](#chapter02-eq-pm) gives $M v = p_k - \tfrac{h}{2} \nabla V(q_k)$,
which [](#chapter04-eq-verlet) names $p_{k+1/2}$. The method is explicit
and of second order, and it evaluates the force once per step.

Three other names denote the same method. Written in positions and
velocities, [](#chapter04-eq-verlet) is the velocity Verlet method of
molecular dynamics. Written with the momenta at half steps only, it is the
leapfrog method. With the parameters $\beta = 0$ and $\gamma =
\tfrac{1}{2}$, the Newmark method of structural dynamics takes the same
steps; Kane, Marsden, Ortiz and West [\[2\]](#ch04-kane2000) show that the
Newmark methods with $\gamma = \tfrac{1}{2}$ are variational. The two-step
form [](#chapter02-eq-del) of the method is $M (q_{k+1} - 2 q_k + q_{k-1})
= -h^2 \nabla V(q_k)$, the central difference scheme that Störmer and
Verlet used [\[1\]](#ch04-hairer2006).

## 4. The midpoint rule: the implicit midpoint rule

*The midpoint rule gives the implicit midpoint rule.*

The midpoint rule evaluates the potential at the midpoint $\bar{q} =
\tfrac{1}{2}(q_k + q_{k+1})$ of the step:

(chapter04-eq-midpoint)=
$$
q_{k+1} = q_k + h\, M^{-1}\, \frac{p_k + p_{k+1}}{2}, \qquad
p_{k+1} = p_k - h\, \nabla V(\bar{q}) .
$$

The discrete Lagrangian is $L_d^{1/2} = \tfrac{h}{2}\, v^\top M v - h\,
V(\bar{q})$, with $D_1 L_d^{1/2} = -M v - \tfrac{h}{2} \nabla V(\bar{q})$
and $D_2 L_d^{1/2} = M v - \tfrac{h}{2} \nabla V(\bar{q})$. The difference
of the two lines of [](#chapter02-eq-pm) gives the momentum update, and
their sum gives $M v = \tfrac{1}{2}(p_k + p_{k+1})$. The method is implicit:
$q_{k+1}$ appears inside $\nabla V$, and each step solves a nonlinear
system. It is of second order.

The examples of Part I use the midpoint rule. A system in
joint coordinates has a mass matrix that depends on $q$, so every rule of
this chapter gives an implicit step and the explicit form of
[](#chapter04-eq-verlet) is lost. Among the two second-order rules, the
midpoint rule evaluates the Lagrangian once per step.

## 5. Order of accuracy

*A discrete Lagrangian that is symmetric under time reversal gives a method
of even order.*

A discrete Lagrangian is symmetric when exchanging its arguments and
reversing the time step changes its sign:

(chapter04-eq-symmetric)=
$$
L_d(q_k, q_{k+1}, h) = -L_d(q_{k+1}, q_k, -h) .
$$

The notation shows the dependence on $h$ for this equation. The step of a
symmetric $L_d$, run with $-h$ from $(q_{k+1}, p_{k+1})$, returns
$(q_k, p_k)$. An integrator with that property has even order
[\[3\]](#ch04-marsden2001). The midpoint and trapezoidal rules are
symmetric, so they have order two. The rectangle rules are not symmetric:
exchanging the arguments maps $L_d^0$ to $L_d^1$. They have order one.

The measured orders agree with the table of Section 1. The notebook
integrates the pendulum from rest at $\theta_0 = 2$ to $t = 1$ and compares
the angle with a reference solution. The table lists the error:

| Quadrature rule | Error, $h = 1/200$ | Error, $h = 1/400$ | Observed order |
|---|---|---|---|
| Left rectangle | $7.78 \times 10^{-3}$ | $3.90 \times 10^{-3}$ | 0.999 |
| Right rectangle | $7.81 \times 10^{-3}$ | $3.90 \times 10^{-3}$ | 1.001 |
| Midpoint | $9.23 \times 10^{-6}$ | $2.31 \times 10^{-6}$ | 2.000 |
| Trapezoid | $2.25 \times 10^{-5}$ | $5.62 \times 10^{-6}$ | 2.000 |

The observed order is the base-2 logarithm of the ratio of the two errors.
Chapter 26 constructs discrete Lagrangians of higher order from quadrature
rules with more points.

## 6. Summary

Three things carry forward from this chapter.

- A quadrature rule turns a Lagrangian into a discrete Lagrangian
  ([](#chapter04-eq-alpha)), and a discrete Lagrangian defines an
  integrator.
- The symplectic Euler, Störmer-Verlet and implicit midpoint methods are
  the integrators of the rectangle, trapezoidal and midpoint rules. They
  are symplectic and conserve the momenta of symmetries because every
  variational integrator does.
- A symmetric discrete Lagrangian gives a method of even order; the
  midpoint and trapezoidal rules have order two.

**Where this leads.** [Chapter 5](chapter05.md) writes the Lagrangian, the
quadrature rule and the step as code. [Chapter 6](chapter06.md) runs the
integrators of this chapter on the pendulum and the double pendulum.

(chapter04-references)=
## 7. References

(ch04-hairer2006)=
\[1\] E. Hairer, C. Lubich, and G. Wanner,
[*Geometric Numerical Integration*](https://doi.org/10.1007/3-540-30666-8),
2nd ed., Springer, 2006. The symplectic Euler, Störmer-Verlet and implicit
midpoint methods.

(ch04-kane2000)=
\[2\] C. Kane, J. E. Marsden, M. Ortiz, and M. West,
[Variational integrators and the Newmark algorithm for conservative and dissipative mechanical systems](https://doi.org/10.1002/1097-0207(20001210)49:10<1295::AID-NME993>3.0.CO;2-W),
*International Journal for Numerical Methods in Engineering*,
49(10):1295-1325, 2000. The Newmark methods as variational integrators.

(ch04-marsden2001)=
\[3\] J. E. Marsden and M. West,
[Discrete mechanics and variational integrators](https://doi.org/10.1017/S096249290100006X),
*Acta Numerica*, 10:357-514, 2001. Discrete Lagrangians from quadrature,
adjoint methods and order.

---

Previous: [Chapter 3: Newton's law and the Euler-Lagrange equations](chapter03.md).
Next: [Chapter 5: The action as a factor graph](chapter05.md).
