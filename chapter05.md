---
numbering:
  enumerator: 5.%s
---
# Chapter 5: Integrators as choices of discrete Lagrangian

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

Chapter 3 built a variational simulator around an abstract discrete
Lagrangian $L_d$, leaving open how to construct $L_d$ and $f_d^\pm$ in
practice. Without a systematic recipe for choosing $L_d$, every integrator
would have to be invented and proved symplectic by hand.

This chapter constructs discrete Lagrangians from numerical quadrature
rules to recover four classical integrators. Those rules reproduce both
symplectic Euler methods, the Störmer-Verlet method, and the implicit
midpoint rule. Every method therefore inherits the exact momentum
conservation and symplecticity proved in [Chapter 3](chapter03.md). The
chapter assumes Chapter 3, and the companion notebook
[chapter05_examples.ipynb](chapter05_examples.ipynb) checks every
identification step for step.

## 1. The general result and its free choices

While [Chapter 4](chapter04.md) took $h \to 0$ to recover continuous
mechanics, a simulator must keep $h$ finite and approximate the action
integral over one step. This section recalls the position-momentum update
from Chapter 3, introduces a family of quadrature rules for $L_d$ and
$f_d^\pm$, and maps out the four integrators recovered in Sections 2 to 4.

The starting point is the position-momentum form [](#chapter04-eq-pm) of
the forced discrete Euler-Lagrange equations:

$$
p_k = -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \qquad
p_{k+1} = D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
$$

To make this update concrete, $L_d$ must approximate the action integral
over one step ([](#chapter04-eq-ld)), and $f_d^\pm$ must approximate the
virtual work of applied forces over one step ([](#chapter04-eq-fd)).

A **quadrature rule** turns any continuous Lagrangian $L$ into a discrete
Lagrangian by approximating the path over one step as a straight line:

(chapter06-eq-alpha)=
$$
L_d^\alpha(q_k, q_{k+1}) = h\, L\big( (1 - \alpha)\, q_k + \alpha\, q_{k+1},\; v \big),
\qquad v = \frac{q_{k+1} - q_k}{h} .
$$

The straight line from $q_k$ to $q_{k+1}$ has constant velocity $v$, and
the parameter $\alpha \in [0, 1]$ chooses the evaluation point along the
segment. Averaging the two endpoint rules defines the trapezoidal rule,
$L_d^{\mathrm{trap}} = \tfrac{1}{2} L_d^0 + \tfrac{1}{2} L_d^1$.

The same midpoint quadrature discretizes an applied force $f(q, \dot{q},
u)$:

(chapter06-eq-force)=
$$
f_d^-(q_k, q_{k+1}) = f_d^+(q_k, q_{k+1})
 = \frac{h}{2}\, f\!\left( \frac{q_k + q_{k+1}}{2},\; v,\; u_k \right) .
$$

The force is evaluated at the midpoint of the step, and each endpoint
receives half of the resulting impulse. The forced examples of Part I use
this rule for joint damping and motor torques.

Sections 2 to 4 specialize to a mechanical Lagrangian with a constant mass
matrix $M$:

(chapter06-eq-separable)=
$$
L(q, \dot{q}) = \tfrac{1}{2}\, \dot{q}^\top M \dot{q} - V(q) .
$$

A constant $M$ lets the classical explicit and implicit update formulas
appear in closed form. Each quadrature rule then yields one known method:

| Quadrature rule | $L_d$ | Integrator | Order | Section |
|---|---|---|---|---|
| Left rectangle | $L_d^0$ | Symplectic Euler, momentum first | 1 | 2 |
| Right rectangle | $L_d^1$ | Symplectic Euler, position first | 1 | 2 |
| Trapezoid | $\tfrac{1}{2} L_d^0 + \tfrac{1}{2} L_d^1$ | Störmer-Verlet, velocity Verlet, explicit Newmark | 2 | 3 |
| Midpoint | $L_d^{1/2}$ | Implicit midpoint rule | 2 | 4 |

When the mass matrix $M(q)$ depends on configuration, the same quadrature
rules still define valid variational integrators whose steps are implicit.

## 2. Rectangle rules: the symplectic Euler methods

Evaluating the action integral at one endpoint of the step is the simplest
quadrature choice. In this section, we substitute $\alpha = 0$ and
$\alpha = 1$ into [](#chapter06-eq-alpha) to recover both explicit
first-order **symplectic Euler** methods.

The left rectangle rule ($\alpha = 0$) evaluates the potential at the
start of the step and updates momentum before position:

(chapter06-eq-left)=
$$
L_d^0 = \tfrac{h}{2}\, v^\top M v - h\, V(q_k)
\quad \Longrightarrow \quad
p_{k+1} = p_k - h\, \nabla V(q_k), \qquad
q_{k+1} = q_k + h\, M^{-1} p_{k+1} .
$$

Differentiating $L_d^0$ gives $D_1 L_d^0 = -M v - h \nabla V(q_k)$ and
$D_2 L_d^0 = M v$. Substituting into [](#chapter04-eq-pm) gives
$p_{k+1} = M v$ from the second line and $p_k = p_{k+1} + h \nabla V(q_k)$
from the first. Solving for $p_{k+1}$ and then $q_{k+1}$ yields
[](#chapter06-eq-left).

The right rectangle rule ($\alpha = 1$) evaluates the potential at the end
of the step and updates position before momentum:

(chapter06-eq-right)=
$$
L_d^1 = \tfrac{h}{2}\, v^\top M v - h\, V(q_{k+1})
\quad \Longrightarrow \quad
q_{k+1} = q_k + h\, M^{-1} p_k, \qquad
p_{k+1} = p_k - h\, \nabla V(q_{k+1}) .
$$

Here $D_1 L_d^1 = -M v$ and $D_2 L_d^1 = M v - h \nabla V(q_{k+1})$, so
the first line of [](#chapter04-eq-pm) gives $q_{k+1}$ directly from $p_k$
and the second line updates $p_{k+1}$ with the force at the new position.

Both rectangle rules yield explicit first-order symplectic integrators.
They are the two variants of the symplectic Euler (or semi-implicit Euler)
method [\[1\]](#ch05-hairer2006). Each differs from unstable explicit
Euler only by using the newly updated variable in the second half of the
step, yet that change makes the step symplectic by
[](#chapter04-eq-symplectic). For the pendulum with $h = 0.05$, the
companion notebook asserts that each rule agrees with its classical update
formula to $10^{-13}$ after one step.

## 3. The trapezoidal rule: the Störmer-Verlet method

The rectangle rules achieve only first-order accuracy because they bias
the potential toward one end of the step. Averaging both endpoints with
the trapezoidal rule removes that bias and yields the second-order
**Störmer-Verlet** method while remaining explicit for constant $M$.

The trapezoidal rule evaluates the potential at both endpoints and splits
the momentum update into two half-steps:

(chapter06-eq-verlet)=
$$
\begin{aligned}
p_{k+1/2} &= p_k - \tfrac{h}{2}\, \nabla V(q_k), \\
q_{k+1} &= q_k + h\, M^{-1} p_{k+1/2}, \\
p_{k+1} &= p_{k+1/2} - \tfrac{h}{2}\, \nabla V(q_{k+1}) .
\end{aligned}
$$

The discrete Lagrangian is $L_d^{\mathrm{trap}} = \tfrac{h}{2}\, v^\top M
v - \tfrac{h}{2} \big( V(q_k) + V(q_{k+1}) \big)$, whose derivatives are
$D_1 L_d^{\mathrm{trap}} = -M v - \tfrac{h}{2} \nabla V(q_k)$ and
$D_2 L_d^{\mathrm{trap}} = M v - \tfrac{h}{2} \nabla V(q_{k+1})$. The
first line of [](#chapter04-eq-pm) gives $M v = p_k - \tfrac{h}{2} \nabla
V(q_k)$, which [](#chapter06-eq-verlet) labels $p_{k+1/2}$. The method is
explicit, second-order, and evaluates $\nabla V$ once per step when the
final gradient is reused at the start of the next step.

Three other widely used names refer to this exact same integrator. Written
in positions and velocities, [](#chapter06-eq-verlet) is the **velocity
Verlet** method of molecular dynamics. Written with momenta stored only at
half-steps, it is the **leapfrog** method. With parameters $\beta = 0$ and
$\gamma = \tfrac{1}{2}$, the **Newmark** method of structural dynamics
takes the same steps; Kane, Marsden, Ortiz and West
[\[2\]](#ch05-kane2000) show that all Newmark methods with $\gamma =
\tfrac{1}{2}$ are variational. In two-step form [](#chapter04-eq-del), the
rule becomes $M (q_{k+1} - 2 q_k + q_{k-1}) = -h^2 \nabla V(q_k)$, the
central difference scheme of Störmer and Verlet [\[1\]](#ch05-hairer2006).

## 4. The midpoint rule: the implicit midpoint rule

When a robot's mass matrix $M(q)$ depends on configuration, even the
trapezoidal rule becomes implicit and evaluates the Lagrangian twice per
step. Evaluating the Lagrangian once at the step midpoint ($\alpha =
\tfrac{1}{2}$) keeps second-order accuracy while halving the number of
Lagrangian evaluations per step.

The midpoint rule evaluates the potential at $\bar{q} = \tfrac{1}{2}(q_k +
q_{k+1})$ and produces the **implicit midpoint rule**:

(chapter06-eq-midpoint)=
$$
q_{k+1} = q_k + h\, M^{-1}\, \frac{p_k + p_{k+1}}{2}, \qquad
p_{k+1} = p_k - h\, \nabla V(\bar{q}) .
$$

The discrete Lagrangian is $L_d^{1/2} = \tfrac{h}{2}\, v^\top M v - h\,
V(\bar{q})$, with derivatives $D_1 L_d^{1/2} = -M v - \tfrac{h}{2} \nabla
V(\bar{q})$ and $D_2 L_d^{1/2} = M v - \tfrac{h}{2} \nabla V(\bar{q})$.
Subtracting the two lines of [](#chapter04-eq-pm) gives the momentum
update, and adding them gives $M v = \tfrac{1}{2}(p_k + p_{k+1})$. Because
$q_{k+1}$ appears inside $\nabla V(\bar{q})$, each step solves a nonlinear
system; the method is implicit and second-order.

The examples of Part I default to the midpoint rule. For an articulated
system in joint coordinates, $M(q)$ varies with $q$, so every quadrature
rule of this chapter produces an implicit step and the explicit advantage
of [](#chapter06-eq-verlet) disappears. Between the two second-order
rules, the midpoint rule requires only one evaluation of $L$ per step.

## 5. Order of accuracy

Sections 2 to 4 stated that the rectangle rules are first-order while the
trapezoidal and midpoint rules are second-order without explaining the
cause. Here we connect time-reversal symmetry of $L_d$ to even-order
accuracy and verify the convergence rates of all four rules numerically on
the pendulum.

A discrete Lagrangian is **symmetric** when swapping its arguments and
reversing the sign of the time step flips its sign:

(chapter06-eq-symmetric)=
$$
L_d(q_k, q_{k+1}, h) = -L_d(q_{k+1}, q_k, -h) .
$$

Running the step of a symmetric $L_d$ backward with $-h$ from $(q_{k+1},
p_{k+1})$ recovers $(q_k, p_k)$ exactly. Any time-reversible integrator
necessarily has even order [\[3\]](#ch05-marsden2001). Both the midpoint
and trapezoidal rules satisfy [](#chapter06-eq-symmetric), so they achieve
order two. The rectangle rules break symmetry because swapping arguments
maps $L_d^0$ to $L_d^1$, leaving them at order one.

Measured convergence rates on the pendulum match the table of Section 1.
The companion notebook integrates the pendulum from rest at $\theta_0 = 2$
to $t = 1$ and compares the final angle against a reference solution:

| Quadrature rule | Error, $h = 1/200$ | Error, $h = 1/400$ | Observed order |
|---|---|---|---|
| Left rectangle | $7.78 \times 10^{-3}$ | $3.90 \times 10^{-3}$ | 0.999 |
| Right rectangle | $7.81 \times 10^{-3}$ | $3.90 \times 10^{-3}$ | 1.001 |
| Midpoint | $9.23 \times 10^{-6}$ | $2.31 \times 10^{-6}$ | 2.000 |
| Trapezoid | $2.25 \times 10^{-5}$ | $5.62 \times 10^{-6}$ | 2.000 |

The observed order is $\log_2$ of the ratio of the two errors.
[Chapter 27](chapter27.md) constructs higher-order discrete Lagrangians from
curved paths and multi-point quadrature rules.

## 6. Summary

Three things carry forward from this chapter.

- A quadrature rule turns a Lagrangian into a discrete Lagrangian
  ([](#chapter06-eq-alpha)), and a discrete Lagrangian defines an
  integrator.
- The symplectic Euler, Störmer-Verlet and implicit midpoint methods are
  the integrators of the rectangle, trapezoidal and midpoint rules. They
  are symplectic and conserve the momenta of symmetries because every
  variational integrator does.
- A symmetric discrete Lagrangian gives a method of even order; the
  midpoint and trapezoidal rules have order two.

**Where this leads.** [Chapter 6](chapter06.md) writes the Lagrangian, the
quadrature rule and the step as code. [Chapter 7](chapter07.md) runs the
integrators of this chapter on the pendulum and the double pendulum.

(chapter06-references)=
## 7. References

(ch05-hairer2006)=
\[1\] E. Hairer, C. Lubich, and G. Wanner,
[*Geometric Numerical Integration*](https://doi.org/10.1007/3-540-30666-8),
2nd ed., Springer, 2006. The symplectic Euler, Störmer-Verlet and implicit
midpoint methods.

(ch05-kane2000)=
\[2\] C. Kane, J. E. Marsden, M. Ortiz, and M. West,
[Variational integrators and the Newmark algorithm for conservative and dissipative mechanical systems](https://doi.org/10.1002/1097-0207(20001210)49:10<1295::AID-NME993>3.0.CO;2-W),
*International Journal for Numerical Methods in Engineering*,
49(10):1295-1325, 2000. The Newmark methods as variational integrators.

(ch05-marsden2001)=
\[3\] J. E. Marsden and M. West,
[Discrete mechanics and variational integrators](https://doi.org/10.1017/S096249290100006X),
*Acta Numerica*, 10:357-514, 2001. Discrete Lagrangians from quadrature,
adjoint methods and order.

---

Previous: [Chapter 4: Newton's law and the Euler-Lagrange equations](chapter04.md).
Next: [Chapter 6: The action as a factor graph](chapter06.md).
