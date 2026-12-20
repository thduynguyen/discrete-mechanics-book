---
numbering:
  enumerator: 1.%s
---
# Chapter 1: Why ordinary integrators drift

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

Standard numerical integrators are designed for general differential
equations, not mechanical systems. When applied to a conservative physical
system, explicit Euler injects energy on every step and implicit Euler drains
it, even at modest step sizes. This chapter demonstrates that failure on the
unit harmonic oscillator, derives the exact energy and area laws of three
one-step updates, and shows why the Störmer–Verlet method avoids long-term
energy drift. It assumes only undergraduate calculus and linear algebra;
readers already familiar with symplectic integration can skim Section 3 and
proceed to the variational derivation in Chapter 3.

**Run the examples.** The code of this chapter's examples is in the companion
notebook [chapter01_examples.ipynb](chapter01_examples.ipynb), which runs
online:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thduynguyen/discrete-mechanics-book/blob/main/chapter01_examples.ipynb)

## 1. The unit harmonic oscillator

*A linear spring-mass system exposes numerical energy drift without
nonlinear complications.*

The unit harmonic oscillator models a mass $m = 1$ on a spring of stiffness
$k = 1$. Writing $q(t) \in \mathbb{R}$ for position and
$p(t) = \dot{q}(t) \in \mathbb{R}$ for momentum, its equations of motion
are:

(chapter01-eq-oscillator)=
$$
\dot{q} = p, \qquad \dot{p} = -q.
$$

From $(q_0, p_0) = (1, 0)$, the exact solution traces the unit circle in
phase space. Explicitly, $(q(t), p(t)) = (\cos t, -\sin t)$ returns to its
starting state every $2\pi$ units of time.

Along every exact trajectory of [](#chapter01-eq-oscillator), the total
mechanical energy remains constant:

(chapter01-eq-energy)=
$$
H(q, p) = \frac{1}{2} p^2 + \frac{1}{2} q^2.
$$

Differentiating [](#chapter01-eq-energy) along [](#chapter01-eq-oscillator)
gives $\frac{d}{dt} H = p\dot{p} + q\dot{q} = -pq + qp = 0$. For the initial
state $(q_0, p_0) = (1, 0)$, the exact energy is $H_0 = 0.5$ for all time.

## 2. Explicit and implicit Euler break energy conservation

*First-order Euler updates multiply the oscillator's energy by a fixed factor
at every step.*

With a constant time step $h > 0$, explicit Euler replaces the derivatives in
[](#chapter01-eq-oscillator) with forward differences:

(chapter01-eq-ee)=
$$
\begin{bmatrix} q_{k+1} \\ p_{k+1} \end{bmatrix}
=
\begin{bmatrix} 1 & h \\ -h & 1 \end{bmatrix}
\begin{bmatrix} q_k \\ p_k \end{bmatrix}.
$$

Squaring and summing the two rows of [](#chapter01-eq-ee) shows that the
discrete energy grows geometrically at every step:

(chapter01-eq-ee-energy)=
$$
H(q_{k+1}, p_{k+1}) = (1 + h^2) H(q_k, p_k).
$$

Because $1 + h^2 > 1$ for every $h > 0$, the trajectory spirals outward
forever ([](#chapter01-fig-phase)). With $h = 0.2$ and $H_0 = 0.5$, after
$100$ steps ($t = 20$) the energy reaches
$H_{100} = 0.5 \times 1.04^{100} \approx 25.2525$, more than fifty times the
true value.

Implicit Euler replaces the derivatives with backward differences and solves
a $2 \times 2$ linear system at each step:

(chapter01-eq-ie)=
$$
\begin{bmatrix} q_{k+1} \\ p_{k+1} \end{bmatrix}
=
\frac{1}{1 + h^2}
\begin{bmatrix} 1 & h \\ -h & 1 \end{bmatrix}
\begin{bmatrix} q_k \\ p_k \end{bmatrix}.
$$

Every step divides the energy by $1 + h^2$, giving
$H(q_{k+1}, p_{k+1}) = (1 + h^2)^{-1} H(q_k, p_k)$. Although implicit Euler
never blows up, it injects artificial damping that pulls the state toward
the origin ([](#chapter01-fig-phase)). With $h = 0.2$, after $100$ steps the
energy decays to $H_{100} \approx 0.00990$, losing over $98\%$ of the
system's motion.

:::{figure} figures/HarmonicPhasePortrait.svg
:label: chapter01-fig-phase
:alt: Three phase-space plots comparing explicit Euler spiraling outward, implicit Euler spiraling inward, and Störmer–Verlet staying near the exact unit circle.

Phase-space trajectories of the unit harmonic oscillator for $h = 0.25$ over
32 steps under explicit Euler, implicit Euler, and Störmer–Verlet against the
exact unit circle.
:::

## 3. Störmer–Verlet preserves area and bounds energy

*Splitting the momentum update into two half-steps yields a closed orbit with
no secular energy drift.*

The Störmer–Verlet method splits each momentum update into two half-steps
around one position update [\[1\]](#ch01-hairer2006):

(chapter01-eq-verlet)=
$$
p_{k+1/2} = p_k - \frac{h}{2} q_k, \qquad
q_{k+1} = q_k + h p_{k+1/2}, \qquad
p_{k+1} = p_{k+1/2} - \frac{h}{2} q_{k+1}.
$$

Eliminating $p_{k+1/2}$ expresses [](#chapter01-eq-verlet) as a single linear
map from $(q_k, p_k)$ to $(q_{k+1}, p_{k+1})$:

(chapter01-eq-verlet-matrix)=
$$
\begin{bmatrix} q_{k+1} \\ p_{k+1} \end{bmatrix}
=
\begin{bmatrix}
1 - \frac{h^2}{2} & h \\
-h\left(1 - \frac{h^2}{4}\right) & 1 - \frac{h^2}{2}
\end{bmatrix}
\begin{bmatrix} q_k \\ p_k \end{bmatrix}.
$$

Unlike either Euler update, the transition matrix in
[](#chapter01-eq-verlet-matrix) has determinant equal to $1$ for every step
size $h$. A determinant of $1$ means the map preserves signed area in the
$(q, p)$ plane, preventing both inward collapse and outward blow-up.

Furthermore, the Störmer–Verlet map conserves a modified quadratic energy
exactly for every $0 < h < 2$:

(chapter01-eq-modified-energy)=
$$
\tilde{H}(q, p) = \frac{1}{2} p^2 + \frac{1}{2}\left(1 - \frac{h^2}{4}\right) q^2.
$$

Because [](#chapter01-eq-modified-energy) is constant along the numerical
trajectory and differs from [](#chapter01-eq-energy) by only
$\frac{h^2}{8} q^2$, the true energy $H(q_k, p_k)$ oscillates without
drifting. For $h = 0.2$, the energy error stays bounded by
$|H_k - 0.5| \le \frac{h^2}{8} = 0.00500$ even after $10{,}000$ steps.

:::{dropdown} Proof that Störmer–Verlet preserves area and $\tilde{H}$
Let $A$ denote the $2 \times 2$ matrix in [](#chapter01-eq-verlet-matrix).
Its determinant is
$$
\det(A)
= \left(1 - \frac{h^2}{2}\right)^2 + h^2\left(1 - \frac{h^2}{4}\right)
= 1 - h^2 + \frac{h^4}{4} + h^2 - \frac{h^4}{4} = 1.
$$
To verify conservation of $\tilde{H}$, write
$2\tilde{H}(q, p) = \begin{bmatrix} q & p \end{bmatrix} S \begin{bmatrix} q \\ p \end{bmatrix}$
with $S = \operatorname{diag}(1 - h^2/4,\, 1)$. Direct matrix multiplication
gives $A^\top S A = S$, so $\tilde{H}(q_{k+1}, p_{k+1}) = \tilde{H}(q_k, p_k)$
identically for all $k \ge 0$.
:::

## 4. Beyond the linear oscillator

*The same qualitative behavior carries over to nonlinear mechanical systems
such as the simple pendulum.*

A nonlinear pendulum exhibits the same bounded energy error under
Störmer–Verlet. With unit mass $m = 1$, length $\ell = 1$, and gravity
$g = 9.81$, the equation of motion is $\ddot{\theta} = -g \sin\theta$, with
total energy $H(\theta, \omega) = \frac{1}{2}\omega^2 - g\cos\theta$.
Applying [](#chapter01-eq-verlet) with force $-g\sin\theta$ keeps the
trajectory's energy error bounded without drift over thousands of periods.
Starting from rest at $\theta_0 = 1.0\text{ rad}$ ($H_0 \approx -5.3004$)
with $h = 0.05$ over $2{,}000$ steps, the maximum energy deviation remains
bounded at $0.02553$.

What looks like a clever algebraic trick in [](#chapter01-eq-verlet) is in
fact an instance of a general construction [\[2\]](#ch01-marsden2001). Every
variational integrator derived by discretizing Hamilton's action principle
automatically preserves a symplectic form and exhibits bounded energy error
on general nonlinear systems.

## 5. Summary

Three things carry forward from this chapter.

- Explicit Euler scales oscillator energy by $1 + h^2$ per step
  ([](#chapter01-eq-ee-energy)), and implicit Euler scales it by
  $(1 + h^2)^{-1}$, causing exponential blow-up or artificial damping.
- The Störmer–Verlet update ([](#chapter01-eq-verlet)) has unit phase-space
  determinant and preserves the modified energy
  [](#chapter01-eq-modified-energy) exactly.
- Bounded long-term energy error comes from preserving the geometric
  structure of mechanics rather than shrinking the step size alone.

**Where this leads.** Chapter 2 reviews continuous Lagrangian mechanics and
Hamilton's principle. Chapter 3 then discretizes the action integral to
derive Störmer–Verlet and a broad family of variational integrators
automatically.

(chapter01-references)=
## 6. References

(ch01-hairer2006)=
\[1\] E. Hairer, C. Lubich, and G. Wanner,
[*Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations*](https://doi.org/10.1007/3-540-30666-8),
2nd ed., Springer, 2006. Comprehensive treatment of Störmer–Verlet,
symplectic integrators, and backward error analysis.

(ch01-marsden2001)=
\[2\] J. E. Marsden and M. West,
["Discrete mechanics and variational integrators"](https://doi.org/10.1017/S096249290100006X),
*Acta Numerica*, 10:357–514, 2001. Foundational survey deriving variational
integrators from discrete Hamilton's principle.

---

Previous: [Chapter 0: Introduction](chapter00.md).
Next: [Appendix A: Notation](appendix_a.md).
