---
numbering:
  enumerator: 3.%s
---
# Chapter 3: Newton's law and the Euler-Lagrange equations

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A reader who knows Newton's second law needs to see that the discrete
variational principle contains it. This chapter recovers the continuous
equations of motion from the forced discrete Euler-Lagrange equations of
[Chapter 2](chapter02.md): the Euler-Lagrange equations in the limit of a
small time step, Newton's second law in Cartesian coordinates, and the
manipulator equation in generalized coordinates. It then shows why the
forces of ideal constraints are absent from all of them. It assumes
Chapters 1 and 2. A reader who accepts these equations can go to
[Chapter 4](chapter04.md).

## 1. The general result and its free choices

*Each equation of motion in this chapter follows from the forced discrete
Euler-Lagrange equations by a limit and a choice of Lagrangian.*

The general result is the forced discrete Euler-Lagrange equations:

$$
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1})
 + f_d^+(q_{k-1}, q_k) + f_d^-(q_k, q_{k+1}) = 0 .
$$

This is [](#chapter02-eq-del). It leaves three choices free: the time step
$h$, the Lagrangian $L$ that the discrete Lagrangian $L_d$ approximates, and
the coordinates $q$.

The choices of this chapter produce four known equations:

| Choice | Result | Section |
|---|---|---|
| $h \to 0$ | Forced Euler-Lagrange equations | 2 |
| $h \to 0$, particles in Cartesian coordinates | Newton's second law | 3 |
| $h \to 0$, $L = \tfrac{1}{2} \dot{q}^\top M(q)\, \dot{q} - V(q)$ | Manipulator equation | 4 |
| $h \to 0$, coordinates on a constraint surface | Equations without constraint forces | 5 |

[Chapter 4](chapter04.md) keeps $h$ finite and varies the discrete
Lagrangian instead.

## 2. The limit of a small time step

*The forced discrete Euler-Lagrange equations converge to the forced
Euler-Lagrange equations as the time step tends to zero.*

A discrete Lagrangian and discrete forces that are consistent with $L$ and
$f$ are needed to take the limit:

(chapter03-eq-consistent)=
$$
L_d(q_k, q_{k+1}) = h\, L\!\left(q_k, \frac{q_{k+1} - q_k}{h}\right), \qquad
f_d^-(q_k, q_{k+1}) = f_d^+(q_k, q_{k+1}) = \frac{h}{2}\, f .
$$

The discrete Lagrangian is the rectangle rule for the integral
[](#chapter02-eq-ld), with the velocity replaced by a difference quotient.
The force $f$ is evaluated at $q_k$. Any other consistent choice gives the
same limit.

The discrete equations, divided by $h$, are a difference approximation of
the Euler-Lagrange equations:

(chapter03-eq-difference)=
$$
-\frac{1}{h} \left[ \frac{\partial L}{\partial \dot{q}}(q_k, v_{k+1/2})
 - \frac{\partial L}{\partial \dot{q}}(q_{k-1}, v_{k-1/2}) \right]
 + \frac{\partial L}{\partial q}(q_k, v_{k+1/2}) + f = 0 .
$$

Here $v_{k+1/2} = (q_{k+1} - q_k)/h$. The chain rule applied to
[](#chapter03-eq-consistent) gives $D_2 L_d(q_{k-1}, q_k) =
\frac{\partial L}{\partial \dot{q}}(q_{k-1}, v_{k-1/2})$ and
$D_1 L_d(q_k, q_{k+1}) = h \frac{\partial L}{\partial q}(q_k, v_{k+1/2}) -
\frac{\partial L}{\partial \dot{q}}(q_k, v_{k+1/2})$. When $q_k = q(t_k)$
samples a smooth path, the bracket divided by $h$ converges to
$\frac{d}{dt} \frac{\partial L}{\partial \dot{q}}$ as $h \to 0$, and
[](#chapter03-eq-difference) converges to the forced Euler-Lagrange
equations [](#chapter01-eq-el).

## 3. Newton's second law

*For particles in Cartesian coordinates, the Euler-Lagrange equations are
Newton's second law.*

A system of particles in Cartesian coordinates has the kinetic energy of
its particles minus a potential as Lagrangian:

(chapter03-eq-particles)=
$$
L(x, \dot{x}) = \sum_{i=1}^{N} \tfrac{1}{2} m_i \lVert \dot{x}_i \rVert^2 - V(x) .
$$

The configuration $x = (x_1, \dots, x_N)$ lists the positions $x_i \in
\mathbb{R}^3$ of the particles, and $m_i$ is the mass of particle $i$.

The Euler-Lagrange equations of this Lagrangian are Newton's second law:

(chapter03-eq-newton)=
$$
m_i \ddot{x}_i = -\frac{\partial V}{\partial x_i} + f_i .
$$

The momentum is $\frac{\partial L}{\partial \dot{x}_i} = m_i \dot{x}_i$, and
$\frac{\partial L}{\partial x_i} = -\frac{\partial V}{\partial x_i}$ is the
force of the potential. Equation [](#chapter01-eq-el) therefore states that
mass times acceleration equals the total force. The conjugate momentum is
the linear momentum, and the energy [](#chapter01-eq-energy) is the kinetic
plus the potential energy.

## 4. The manipulator equation

*In generalized coordinates, the Euler-Lagrange equations contain a
velocity-dependent term that Newton's law in Cartesian coordinates lacks.*

A robot in joint coordinates has a kinetic energy whose mass matrix depends
on the configuration:

(chapter03-eq-mechanical)=
$$
L(q, \dot{q}) = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q} - V(q) .
$$

The mass matrix $M(q)$ is symmetric and positive definite. It depends on
$q$ because the inertia that a joint must accelerate changes with the pose
of the links beyond it.

The Euler-Lagrange equations of this Lagrangian are the manipulator
equation:

(chapter03-eq-manipulator)=
$$
M(q)\, \ddot{q} + C(q, \dot{q})\, \dot{q} + \nabla V(q) = f, \qquad
C_{ij} = \sum_{k=1}^{n} \tfrac{1}{2} \left(
 \frac{\partial M_{ij}}{\partial q^k} + \frac{\partial M_{ik}}{\partial q^j}
 - \frac{\partial M_{jk}}{\partial q^i} \right) \dot{q}^k .
$$

The momentum is $p = M(q)\, \dot{q}$, and its time derivative is
$M \ddot{q} + \dot{M} \dot{q}$. The derivative
$\frac{\partial L}{\partial q^i}$ is $\tfrac{1}{2}\, \dot{q}^\top
\frac{\partial M}{\partial q^i}\, \dot{q} - \frac{\partial V}{\partial q^i}$.
Their difference, written with a matrix $C$ that is linear in $\dot{q}$,
gives [](#chapter03-eq-manipulator). The term $C \dot{q}$ collects the
Coriolis and centrifugal forces. Murray, Li and Sastry
[\[1\]](#ch03-murray1994) derive the equation for a robot arm. A simulator
built on [](#chapter02-eq-pm) never forms $C$: the derivatives
$D_1 L_d$ and $D_2 L_d$ of the discrete Lagrangian contain its effect.

## 5. Constraint forces

*The forces of ideal constraints do not appear in the Euler-Lagrange
equations in coordinates on the constraint surface.*

A constrained system of particles moves on a surface that generalized
coordinates parametrize:

(chapter03-eq-embedding)=
$$
x = \varphi(q), \qquad \dot{x} = D\varphi(q)\, \dot{q} .
$$

The map $\varphi$ takes $n$ generalized coordinates to the $3N$ Cartesian
coordinates of the particles, and every $x = \varphi(q)$ satisfies the
constraints. A pendulum has $\varphi(\theta) = \ell\, (\sin\theta,
-\cos\theta)$, which keeps the mass at distance $\ell$ from the pivot.

Newton's second law for the constrained particles contains an unknown
constraint force $f^c$:

(chapter03-eq-constrained)=
$$
M_x\, \ddot{x} = -\nabla V(x) + f^a + f^c .
$$

Here $M_x$ is the diagonal matrix of the particle masses and $f^a$ is the
applied force. The constraint force is whatever force keeps the particles
on the surface: the tension of the pendulum rod, the reaction of a hinge.

An ideal constraint force does no virtual work on a variation that stays on
the constraint surface:

(chapter03-eq-ideal)=
$$
D\varphi(q)^\top f^c = 0 .
$$

A variation that stays on the surface is $\delta x = D\varphi(q)\,
\delta q$, and its virtual work is $f^c \cdot \delta x =
(D\varphi^\top f^c) \cdot \delta q$. Condition [](#chapter03-eq-ideal)
states that $f^c$ is normal to the surface. It is d'Alembert's principle,
and it is a physical assumption about the constraint: a rigid rod and a
frictionless hinge satisfy it, and a hinge with friction does not.

The generalized coordinates satisfy the Euler-Lagrange equations of the
restricted Lagrangian, without the constraint force:

(chapter03-eq-reduced)=
$$
\frac{d}{dt} \frac{\partial \tilde{L}}{\partial \dot{q}}
 - \frac{\partial \tilde{L}}{\partial q} = D\varphi(q)^\top f^a, \qquad
\tilde{L}(q, \dot{q}) = L\big(\varphi(q), D\varphi(q)\, \dot{q}\big) .
$$

Newton's law [](#chapter03-eq-constrained) is the statement that
$\delta S + \int (f^a + f^c) \cdot \delta x\, dt = 0$ for every variation
$\delta x$. Restricted to variations $\delta x = D\varphi\, \delta q$, the
work of $f^c$ vanishes by [](#chapter03-eq-ideal). What remains is the
Lagrange-d'Alembert principle [](#chapter01-eq-principle) for the path
$q(t)$, with Lagrangian $\tilde{L}$ and force $D\varphi^\top f^a$. The
restricted Lagrangian has the form [](#chapter03-eq-mechanical) with
$M(q) = D\varphi^\top M_x\, D\varphi$. For the pendulum, $\tilde{L} =
\tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$, and the rod
tension appears nowhere.

The same argument applies to the discrete principle. A discrete Lagrangian
built from $\tilde{L}$ defines a simulator in the coordinates $q$ that
never computes a constraint force. Part III treats the alternative, which
keeps the coordinates $x$ and computes the constraint force as a Lagrange
multiplier.

## 6. Summary

Three things carry forward from this chapter.

- The forced discrete Euler-Lagrange equations converge to the forced
  Euler-Lagrange equations as $h \to 0$ ([](#chapter03-eq-difference)).
- Newton's second law [](#chapter03-eq-newton) and the manipulator equation
  [](#chapter03-eq-manipulator) are the Euler-Lagrange equations of two
  Lagrangians.
- Ideal constraint forces do no virtual work, so a Lagrangian restricted to
  the constraint surface yields equations of motion without them
  ([](#chapter03-eq-reduced)).

**Where this leads.** [Chapter 4](chapter04.md) keeps the time step finite
and recovers known integrators from choices of the discrete Lagrangian.
Chapter 13 states the principle with constraints that are
kept as equations.

(chapter03-references)=
## 7. References

(ch03-murray1994)=
\[1\] R. M. Murray, Z. Li, and S. S. Sastry,
[*A Mathematical Introduction to Robotic Manipulation*](https://www.cds.caltech.edu/~murray/mlswiki/),
CRC Press, 1994. Lagrangian dynamics of open-chain manipulators and the
Coriolis matrix.

---

Previous: [Chapter 2: The discrete variational principle](chapter02.md).
Next: [Chapter 4: Integrators as choices of discrete Lagrangian](chapter04.md).
