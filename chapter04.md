---
numbering:
  enumerator: 4.%s
---
# Chapter 4: Newton's law and the Euler-Lagrange equations

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

Chapter 3 derived a discrete time-stepping law from an abstract discrete
Lagrangian without yet connecting it to continuous mechanics. Every
familiar formulation of classical mechanics and robotics must emerge from
that discrete equation when the time step shrinks to zero.

This chapter recovers four continuous equations from the forced discrete
Euler-Lagrange equations of [Chapter 3](chapter03.md). It derives the
forced Euler-Lagrange equations as $h \to 0$, Newton's second law in
Cartesian coordinates, the manipulator equation in joint coordinates, and
the reduced equations on an ideal constraint surface without constraint
forces. The chapter assumes Chapters 1 and 2. Readers who already accept
these identifications can go straight to [Chapter 5](chapter05.md).

## 1. The general result and its free choices

The discrete variational principle of Chapter 3 leaves three modeling
choices open before it yields a specific equation of motion. This section
recalls the forced discrete Euler-Lagrange equations and tabulates the
four continuous special cases that Sections 2 to 5 recover.

The starting point is the forced discrete Euler-Lagrange equation
[](#chapter04-eq-del):

$$
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1})
 + f_d^+(q_{k-1}, q_k) + f_d^-(q_k, q_{k+1}) = 0 .
$$

Three choices remain free: the time step $h$, the continuous Lagrangian
$L$ that $L_d$ approximates, and the coordinate representation $q$.

Taking $h \to 0$ with four choices of $L$ and $q$ produces four classical
equations:

| Choice | Result | Section |
|---|---|---|
| $h \to 0$ | Forced Euler-Lagrange equations | 2 |
| $h \to 0$, particles in Cartesian coordinates | Newton's second law | 3 |
| $h \to 0$, $L = \tfrac{1}{2} \dot{q}^\top M(q)\, \dot{q} - V(q)$ | Manipulator equation | 4 |
| $h \to 0$, coordinates on a constraint surface | Equations without constraint forces | 5 |

[Chapter 5](chapter05.md) keeps $h$ finite instead and varies the discrete
Lagrangian to recover known numerical integrators.

## 2. The limit of a small time step

Equation [](#chapter04-eq-del) couples three discrete configurations at a
finite time step, whereas continuous mechanics describes smooth motion by
differential equations. To bridge the two, we pick a consistent discrete
Lagrangian and discrete force, divide [](#chapter04-eq-del) by $h$, and
take the limit $h \to 0$.

Dividing [](#chapter04-eq-del) by $h$ produces a finite-difference
approximation of the forced Euler-Lagrange equations:

(chapter05-eq-difference)=
$$
-\frac{1}{h} \left[ \frac{\partial L}{\partial \dot{q}}(q_k, v_{k+1/2})
 - \frac{\partial L}{\partial \dot{q}}(q_{k-1}, v_{k-1/2}) \right]
 + \frac{\partial L}{\partial q}(q_k, v_{k+1/2}) + f = 0 .
$$

Here $v_{k+1/2} = (q_{k+1} - q_k)/h$ is the finite-difference velocity on
step $k$. As $h \to 0$ along a smooth path $q_k = q(t_k)$, this difference
equation converges to the forced Euler-Lagrange equations
[](#chapter01-eq-lagrange-vec). Readers who accept this continuum limit can skip to
Section 3.

Taking the limit requires a concrete discrete Lagrangian and discrete
force that are consistent with $L$ and $f$:

(chapter05-eq-consistent)=
$$
L_d(q_k, q_{k+1}) = h\, L\!\left(q_k, \frac{q_{k+1} - q_k}{h}\right), \qquad
f_d^-(q_k, q_{k+1}) = f_d^+(q_k, q_{k+1}) = \frac{h}{2}\, f .
$$

This discrete Lagrangian applies the rectangle rule to the action integral
[](#chapter04-eq-ld) using the difference quotient $v_{k+1/2}$ for the
velocity, and evaluates $f$ at $q_k$. Applying the chain rule to
[](#chapter05-eq-consistent) yields $D_2 L_d(q_{k-1}, q_k) =
\frac{\partial L}{\partial \dot{q}}(q_{k-1}, v_{k-1/2})$ and
$D_1 L_d(q_k, q_{k+1}) = h \frac{\partial L}{\partial q}(q_k, v_{k+1/2}) -
\frac{\partial L}{\partial \dot{q}}(q_k, v_{k+1/2})$. Substituting both
derivatives and $f_d^\pm$ into [](#chapter04-eq-del) and dividing by $h$
gives [](#chapter05-eq-difference). Along a smooth path, the bracketed
difference quotient converges to $\frac{d}{dt}\frac{\partial L}{\partial
\dot{q}}$ as $h \to 0$, and any other consistent quadrature rule gives the
same limit.

## 3. Newton's second law

The forced Euler-Lagrange equations [](#chapter01-eq-lagrange-vec) hold for any
Lagrangian and must reproduce Newton's second law for unconstrained
particles. Evaluating the derivatives of the Cartesian particle Lagrangian
recovers $F = ma$ directly.

For $N$ particles in Cartesian coordinates, the Euler-Lagrange equations
reduce to Newton's second law:

(chapter05-eq-newton)=
$$
m_i \ddot{x}_i = -\frac{\partial V}{\partial x_i} + f_i .
$$

Here $x_i \in \mathbb{R}^3$ and $m_i$ are the position and mass of
particle $i$, $V(x)$ is the potential energy, and $f_i$ is the
non-conservative applied force on particle $i$.

The Cartesian particle Lagrangian subtracts the potential energy from the
sum of particle kinetic energies:

(chapter05-eq-particles)=
$$
L(x, \dot{x}) = \sum_{i=1}^{N} \tfrac{1}{2} m_i \lVert \dot{x}_i \rVert^2 - V(x) .
$$

Differentiating [](#chapter05-eq-particles) gives the conjugate momentum
$\frac{\partial L}{\partial \dot{x}_i} = m_i \dot{x}_i$ and the potential
force $\frac{\partial L}{\partial x_i} = -\frac{\partial V}{\partial x_i}$.
Substituting both into [](#chapter01-eq-lagrange-vec) yields [](#chapter05-eq-newton).
In these coordinates, conjugate momentum equals linear momentum, and the
energy [](#chapter02-eq-energy) equals kinetic plus potential energy.

## 4. The manipulator equation

Articulated robots move in joint angles whose kinetic energy has a
configuration-dependent mass matrix rather than constant particle masses.
Here we evaluate the Euler-Lagrange equations for a varying mass matrix
$M(q)$ to obtain the standard equation of motion in robotics.

For a mechanical system with configuration-dependent mass matrix $M(q)$,
the Euler-Lagrange equations take the form of the **manipulator equation**:

(chapter05-eq-manipulator)=
$$
M(q)\, \ddot{q} + C(q, \dot{q})\, \dot{q} + \nabla V(q) = f, \qquad
C_{ij} = \sum_{k=1}^{n} \tfrac{1}{2} \left(
 \frac{\partial M_{ij}}{\partial q^k} + \frac{\partial M_{ik}}{\partial q^j}
 - \frac{\partial M_{jk}}{\partial q^i} \right) \dot{q}^k .
$$

The term $C(q, \dot{q})\, \dot{q}$ collects the **Coriolis and centrifugal
forces**, and $f$ is the vector of generalized applied forces such as
motor torques and damping [\[1\]](#ch04-murray1994). Readers familiar with
this standard robotics equation can skip to Section 5.

A robot in joint coordinates has a quadratic kinetic energy whose mass
matrix varies with configuration:

(chapter05-eq-mechanical)=
$$
L(q, \dot{q}) = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q} - V(q) .
$$

The mass matrix $M(q)$ is symmetric and positive definite, and it depends
on $q$ because the effective inertia felt by a joint changes with the pose
of the links beyond it. Differentiating [](#chapter05-eq-mechanical) gives
momentum $p = M(q)\, \dot{q}$, time derivative $\dot{p} = M\ddot{q} +
\dot{M}\dot{q}$, and $\frac{\partial L}{\partial q^i} = \tfrac{1}{2}\,
\dot{q}^\top \frac{\partial M}{\partial q^i}\, \dot{q} - \frac{\partial
V}{\partial q^i}$. Collecting the velocity-quadratic terms into a matrix
$C$ linear in $\dot{q}$ yields [](#chapter05-eq-manipulator). A simulator
built on the discrete position-momentum form [](#chapter04-eq-pm) never
assembles $C$ explicitly: the derivatives $D_1 L_d$ and $D_2 L_d$ already
include its full effect.

## 5. Constraint forces

Both Newton's law and the manipulator equation assume unconstrained
coordinates, yet mechanical joints restrict particles to lower-dimensional
surfaces and introduce unknown reaction forces. Building on the
ideal-constraint condition from Chapter 1, this section restricts the
variational principle to an embedded constraint surface $x = \varphi(q)$
and eliminates constraint forces from the equations of motion.

Generalized coordinates on an ideal constraint surface satisfy the
Euler-Lagrange equations of the **restricted Lagrangian** with no
constraint force appearing:

(chapter05-eq-reduced)=
$$
\frac{d}{dt} \frac{\partial \tilde{L}}{\partial \dot{q}}
 - \frac{\partial \tilde{L}}{\partial q} = D\varphi(q)^\top f^a, \qquad
\tilde{L}(q, \dot{q}) = L\big(\varphi(q), D\varphi(q)\, \dot{q}\big) .
$$

Here $\varphi$ maps $n$ generalized coordinates $q$ to the $3N$ Cartesian
particle positions $x$, and $f^a$ collects the applied forces. Readers who
accept this reduction can proceed to Section 6.

A constrained system of particles moves on a surface parametrized by
generalized coordinates:

(chapter05-eq-embedding)=
$$
x = \varphi(q), \qquad \dot{x} = D\varphi(q)\, \dot{q} .
$$

Every configuration $x = \varphi(q)$ satisfies the geometric constraints
automatically. For a planar pendulum of length $\ell$, the map
$\varphi(\theta) = \ell\, (\sin\theta, -\cos\theta)$ keeps the bob at
distance $\ell$ from the pivot for every angle $\theta$.

In Cartesian coordinates, Newton's second law includes an unknown
constraint force $f^c$ alongside the applied force $f^a$:

(chapter05-eq-constrained)=
$$
M_x\, \ddot{x} = -\nabla V(x) + f^a + f^c .
$$

Here $M_x$ is the diagonal matrix of particle masses, and $f^c$ represents
the reaction forces—such as rod tension or hinge reactions—that hold the
particles on the surface.

An ideal constraint force does zero virtual work on every variation that
stays tangent to the constraint surface:

(chapter05-eq-ideal)=
$$
D\varphi(q)^\top f^c = 0 .
$$

Any variation staying on the surface has the form $\delta x = D\varphi(q)\,
\delta q$, so its virtual work is $f^c \cdot \delta x = (D\varphi^\top
f^c) \cdot \delta q$. Condition [](#chapter05-eq-ideal) restates
d'Alembert's principle from Chapter 1 in matrix form: $f^c$ is orthogonal to
the tangent space of the surface. Rigid rods and frictionless hinges obey
it; joints with dry friction do not.

Restricting the Lagrange-d'Alembert principle to variations $\delta x =
D\varphi\, \delta q$ removes $f^c$ and produces [](#chapter05-eq-reduced).
Newton's law [](#chapter05-eq-constrained) states that $\delta S + \int
(f^a + f^c) \cdot \delta x\, dt = 0$ for all Cartesian variations
$\delta x$. When $\delta x = D\varphi\, \delta q$, the work of $f^c$
vanishes by [](#chapter05-eq-ideal), leaving the Lagrange-d'Alembert
principle [](#chapter02-eq-principle) for $q(t)$ with Lagrangian
$\tilde{L}$ and generalized force $D\varphi^\top f^a$. The restricted
Lagrangian has the mechanical form [](#chapter05-eq-mechanical) with mass
matrix $M(q) = D\varphi^\top M_x\, D\varphi$. For the pendulum,
$\tilde{L} = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$,
and the rod tension never appears.

The same restriction applies directly to the discrete variational
principle. Building a discrete Lagrangian from $\tilde{L}$ produces a
minimal-coordinate simulator in $q$ that never solves for constraint
forces. Part III develops the alternative approach, which retains the
Cartesian coordinates $x$ and computes constraint forces as Lagrange
multipliers.

## 6. Summary

Three things carry forward from this chapter.

- The forced discrete Euler-Lagrange equations converge to the forced
  Euler-Lagrange equations as $h \to 0$ ([](#chapter05-eq-difference)).
- Newton's second law [](#chapter05-eq-newton) and the manipulator equation
  [](#chapter05-eq-manipulator) are the Euler-Lagrange equations of two
  Lagrangians.
- Ideal constraint forces do no virtual work, so a Lagrangian restricted to
  the constraint surface yields equations of motion without them
  ([](#chapter05-eq-reduced)).

**Where this leads.** [Chapter 5](chapter05.md) keeps the time step finite
and recovers known integrators from choices of the discrete Lagrangian.
[Chapter 14](chapter14.md) states the principle with constraints that are
kept as equations.

(chapter05-references)=
## 7. References

(ch04-murray1994)=
\[1\] R. M. Murray, Z. Li, and S. S. Sastry,
[*A Mathematical Introduction to Robotic Manipulation*](https://www.cds.caltech.edu/~murray/mlswiki/),
CRC Press, 1994. Lagrangian dynamics of open-chain manipulators and the
Coriolis matrix.

---

Previous: [Chapter 3: The discrete variational principle](chapter03.md).
Next: [Chapter 5: Integrators as choices of discrete Lagrangian](chapter05.md).
