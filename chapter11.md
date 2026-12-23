---
numbering:
  enumerator: 11.%s
---
# Chapter 11: Rigid-body equations and integrators as special cases

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

The equations of a rigid body come in several versions that look unrelated.
A robotics text describes a drone by the Newton-Euler equations in body axes,
and a physics engine describes the same drone by Euler's equations plus
$F = ma$ in world axes. Papers on spacecraft use the Moser-Veselov
integrator, and papers on animation use the Cayley map. Each method comes
with its own derivation. A reader who implements one of them cannot tell
which guarantees carry over to the others.

In this chapter, we recover all of these methods from the two general results
of Part II. These are the Euler-Poincaré equations of
[Chapter 9](chapter09.md) and the discrete step of
[Chapter 10](chapter10.md). Each method corresponds to one
choice of the group, the Lagrangian or the retraction, so each inherits exact
momentum and bounded energy without a new proof. The comparison also settles
a design question for the rest of the book: on which group should a simulator
place a rigid body? We assume Chapters 7 to 9. Readers who know these methods
can read the table in Section 1 and the comparison in Section 7, then proceed
to [Chapter 12](chapter12.md).

## 1. The general result and its free choices

Chapters 8 and 9 stated one equation of motion and one time step for every
Lie group. We recall both, list the choices that they leave open, and name
the method that each choice produces.

The equation of motion and the step are the starting points of this chapter:

$$
\dot{p} = \mathrm{ad}_v^\top\, p + \frac{\partial L}{\partial q} + f,
\qquad
\begin{aligned}
p_k &= -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \\
p_{k+1} &= D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
\end{aligned}
$$

They are [](#chapter10-eq-euler-poincare) and [](#chapter11-eq-step). The
free choices are the group $Q$, the Lagrangian $L(q, v)$, the retraction
$\psi$ and the quadrature rule.

Each row of the table fixes one choice and names the method that results:

| Choice | Result | Section |
|---|---|---|
| $Q = \mathbb{R}^n$, $\psi$ the identity map | Euler-Lagrange equations and the methods of Chapter 5 | 2 |
| $Q = \mathrm{SO}(3)$, $L = \tfrac{1}{2}\, \omega \cdot \mathcal{I} \omega$ | Euler's equations | 3 |
| $Q = \mathrm{SE}(3)$ | Newton-Euler equations in body axes | 4 |
| $Q = \mathrm{SO}(3) \times \mathbb{R}^3$ | Newton-Euler equations with the translation in world axes | 4 |
| $Q = \mathrm{SO}(3)$, potential of gravity about a fixed point | Heavy top | 5 |
| $Q = \mathrm{SO}(3)$, $\psi = \mathrm{cay}$ | Cayley step, a cubic equation in $\omega$ | 6 |
| $Q = \mathrm{SO}(3)$, straight chords for every mass point | Moser-Veselov integrator | 7 |

The companion notebook [chapter11_examples.ipynb](chapter11_examples.ipynb)
checks every row: it evaluates the general formula and the known formula for
the same state and asserts that they agree.

## 2. Flat coordinates: the methods of Part I

The general step has to contain Part I, because every system of Part I is a
system on the group $\mathbb{R}^n$. On this group, the product is addition,
the bracket vanishes and $\exp$ is the identity map. We check what the
formulas of Part II become.

Addition as the group operation turns the general step into the step of
Chapter 3:

$$
\Delta_k = q_{k+1} - q_k, \qquad
v_k = \frac{q_{k+1} - q_k}{h}, \qquad
\mathrm{Ad}_{\Delta_k} = I, \qquad
\mathrm{d}\psi_w = I .
$$

The derivatives along the group are ordinary partial derivatives, and the
quadrature [](#chapter11-eq-ld) evaluates the Lagrangian on the straight line
of [](#chapter06-eq-alpha). The three lines of [](#chapter11-eq-kick) are
those of the Störmer-Verlet method. The notebook takes one step of the double
pendulum of [Chapter 7](chapter07.md) with the flat code of Part I and with
the group code of Part II, for the left rectangle, midpoint and trapezoidal
rules. The two agree to $10^{-14}$. One implementation can therefore serve
joint angles and rotations.

## 3. Rotations: Euler's equations

Flat coordinates cover positions and joint angles, whereas a rigid body also
rotates. To apply the general equation to a rotation, we need its kinetic
energy as a function of the angular velocity.

The kinetic energy of a rotating rigid body is a quadratic form in its
angular velocity:

(chapter12-eq-inertia)=
$$
L(\omega) = \tfrac{1}{2} \sum_i m_i \lVert \omega \times r_i \rVert^2
 = \tfrac{1}{2}\, \omega \cdot \mathcal{I}\, \omega, \qquad
\mathcal{I} = \sum_i m_i \big( \lVert r_i \rVert^2 I - r_i r_i^\top \big) .
$$

A mass point at the constant body position $r_i$ moves with velocity
$\omega \times r_i$ in body axes, and rotating the axes does not change its
speed. Summing over the points gives the inertia matrix $\mathcal{I}$, which
is constant because every $r_i$ is. For a uniform box with sides $a$, $b$ and
$c$, it is
$\tfrac{m}{12}\, \mathrm{diag}(b^2 + c^2,\, c^2 + a^2,\, a^2 + b^2)$. The
block of 1.2 kg with sides 0.3, 0.2 and 0.1 m has
$\mathcal{I} = \mathrm{diag}(0.005, 0.010, 0.013)$ kg m².

With this Lagrangian on $\mathrm{SO}(3)$, the general equation becomes
**Euler's equations**:

(chapter12-eq-euler)=
$$
\mathcal{I}\, \dot{\omega} = \mathcal{I} \omega \times \omega + \tau,
\qquad \dot{R} = R\, \hat{\omega} .
$$

The momentum is $p = \mathcal{I} \omega$, the frame term is
$\mathrm{ad}_\omega^\top p = p \times \omega$, and the Lagrangian does not
depend on $R$. The generalized force on a rotation is the torque $\tau$ in
body axes. The discrete step is $p_{k+1} = R_{k+1}^\top R_k\, p_k$ plus the
impulses of the torque.

Euler's equations describe the rotation of a body and leave out its
translation. Adding the position of the centre of mass requires a second
choice, because rotations and translations can be combined into a group in
two ways.

## 4. Rigid poses: the Newton-Euler equations on two groups

A rigid body has a rotation $R$ and a position $x$ of its centre of mass,
which form a group in two ways. In $\mathrm{SE}(3)$, two poses multiply as
transformations: $(R_1, x_1)(R_2, x_2) = (R_1 R_2,\, x_1 + R_1 x_2)$. In the
product $\mathrm{SO}(3) \times \mathbb{R}^3$, the two parts do not interact:
$(R_1, x_1)(R_2, x_2) = (R_1 R_2,\, x_1 + x_2)$. We derive the equation of
motion on each group, then compare the two discrete steps.

The two groups give the two common versions of the **Newton-Euler
equations**:

(chapter12-eq-newton-euler)=
$$
\begin{aligned}
\mathrm{SE}(3): \quad & \mathcal{I}\, \dot{\omega}
 = \mathcal{I} \omega \times \omega + \tau, &
m\, \dot{\nu} &= m\, \nu \times \omega - m g\, R^\top e_3 + f_\nu, \\
\mathrm{SO}(3) \times \mathbb{R}^3: \quad & \mathcal{I}\, \dot{\omega}
 = \mathcal{I} \omega \times \omega + \tau, &
m\, \ddot{x} &= -m g\, e_3 + R\, f_\nu .
\end{aligned}
$$

Here $\nu = R^\top \dot{x}$ is the velocity of the centre of mass in body
axes, and $f_\nu$ is the applied force in body axes. Both lines come from the
kinetic energy $\tfrac{1}{2}\, \omega \cdot \mathcal{I} \omega + \tfrac{1}{2}
m \lVert \dot{x} \rVert^2$ and the potential $m g\, x_3$. Because $\lVert
\dot{x} \rVert = \lVert \nu \rVert$, the same function of the velocity serves
both groups. Below, we derive the difference between the two lines and measure
its effect on a time step. Readers who know both versions can skip to the last
two paragraphs of the section.

The bracket of $\mathrm{SE}(3)$ produces the term $m\, \nu \times \omega$. The
matrix $\mathrm{ad}_{(\omega, \nu)}$ of Chapter 8 gives
$\mathrm{ad}_v^\top\, p = (p_\omega \times \omega + p_\nu \times \nu,\ p_\nu
\times \omega)$ with $p = (\mathcal{I} \omega, m \nu)$. The part
$p_\nu \times \nu$ vanishes because $p_\nu$ is parallel to $\nu$. The part
$m\, \nu \times \omega$ is the rate at which a constant linear momentum
appears to turn from the body. On the product group, the translation is a
vector in world axes, and its bracket is zero. There, a force fixed in the
body has to be rotated into the world frame.

The two discrete steps move the centre of mass along different paths
([](#fig-two-groups)):

:::{figure} figures/TwoGroups.svg
:label: fig-two-groups
:alt: Two rows of a block that turns while it moves to the right. In the upper row, for SE(3), the centre of mass follows an arc in every step. In the lower row, for the product of SO(3) and R^3, it moves along a straight line.

During one step, a constant body velocity on $\mathrm{SE}(3)$ carries the
centre of mass along an arc, whereas on $\mathrm{SO}(3) \times \mathbb{R}^3$
it carries it along a straight line.
:::

A constant velocity on $\mathrm{SE}(3)$ is constant in body axes, so its
direction in the world turns with the block during the step. A free body does
not move in this way: its centre of mass travels in a straight line. The
notebook throws a block without gravity at 1 m/s while it spins at 10 rad/s,
with $h = 0.02$ s. After 1 s, the centre of mass has travelled 0.9967 m on
$\mathrm{SE}(3)$ and exactly 1 m on the product group. The error of
$\mathrm{SE}(3)$ is about $(h \lVert \omega \rVert)^2 / 12$ of the distance.

This book places every rigid body on $\mathrm{SO}(3) \times \mathbb{R}^3$
from Part III on. Besides the exact free flight, the choice makes the
translation explicit: Newton's method solves three equations for the rotation
instead of six for the pose. $\mathrm{SE}(3)$ remains the group of relative
poses, such as the pose of one link in the frame of another. A pose object of
GTSAM stores the same pair $(R, x)$, and only the update differs.

## 5. A body on a pivot: the heavy top

Sections 3 and 4 used potentials that do not depend on the orientation. A
**heavy top** is a rigid body that turns about a fixed point under gravity,
such as a spinning top on a table or a payload on a ball joint. Its
potential energy depends on the direction of the vertical as seen from the
body, and the general equation supplies the torque.

Gravity adds one torque to Euler's equations:

(chapter12-eq-heavy-top)=
$$
\mathcal{I}\, \dot{\omega} = \mathcal{I} \omega \times \omega
 + m g\, (R^\top e_3) \times \chi .
$$

Here $\chi$ is the vector from the fixed point to the centre of mass in body
axes, and $\mathcal{I}$ is taken about the fixed point. The potential energy
is $V(R) = m g\, e_3 \cdot R \chi$, and Chapter 8 computed its negative
gradient on the group, which is the torque in [](#chapter12-eq-heavy-top).
The discrete step applies half of this torque's impulse before and half after
a free step, by [](#chapter11-eq-kick).

A top in steady precession tests the discrete step against an exact solution.
A symmetric top with moments of inertia $(I_1, I_1, I_3)$, spin $\omega_3$
and tilt $\theta$ can keep its tilt while its axis turns about the vertical
at a constant rate $\Omega_{\mathrm{p}}$, which solves

$$
I_1 \cos\theta\; \Omega_{\mathrm{p}}^2 - I_3\, \omega_3\, \Omega_{\mathrm{p}}
 + m g \lVert \chi \rVert = 0 .
$$

For the top of Chapter 9, with $\omega_3 = 200$ rad/s and $\theta = 0.5$ rad,
the slow root is 5.461 rad/s. Over 1 s with $h = 10^{-4}$ s, the simulated
rate agrees with it to within 0.1% and the tilt varies by less than
$3 \times 10^{-5}$ rad. Gravity pulls the top down all the time, and the top
answers by turning sideways, because the torque [](#chapter12-eq-heavy-top) is
perpendicular to the momentum.

## 6. The Cayley map: a step in polynomials

The sections so far varied the group and the Lagrangian, which fix the
equation of motion. The retraction fixes the integrator. A simulator that
advances thousands of bodies spends most of a free step in the solve for the
velocity, so we want this equation to be as cheap as possible.

With the Cayley map, one step of a rotation reduces to a cubic equation for
$\omega$ and two explicit updates:

(chapter12-eq-cayley)=
$$
\begin{aligned}
p_k &= \mathcal{I} \omega + \tfrac{h}{2}\, \omega \times \mathcal{I} \omega
 + \tfrac{h^2}{4}\, (\omega \cdot \mathcal{I} \omega)\, \omega, \\
R_{k+1} &= R_k\, \mathrm{cay}(h\, \omega), \\
p_{k+1} &= p_k - h\, \omega \times \mathcal{I} \omega .
\end{aligned}
$$

The first line determines the velocity $\omega$ of the step, and the other two
apply it. Below, we derive the three lines from [](#chapter11-eq-dep) and
count the cost of the solve. Readers who want to use the step can skip to the
last paragraph of the section.

The tangent matrix of the Cayley map has a polynomial inverse:

(chapter12-eq-cayley-tangent)=
$$
\mathrm{d}\mathrm{cay}_w^{-1} = I + \tfrac{1}{2} \hat{w}
 + \tfrac{1}{4}\, w w^\top .
$$

[Appendix B](appendix_b.md) derives it. Transposing it and inserting
$w = h\, \omega$ into $p_{k+1} = \mathrm{d}\psi_w^{-\top} \mathcal{I} \omega$
gives $p_{k+1} = \mathcal{I} \omega - \tfrac{h}{2}\, \omega \times \mathcal{I}
\omega + \tfrac{h^2}{4}\, (\omega \cdot \mathcal{I} \omega)\,
\omega$. Reversing the step replaces $h$ by $-h$, which turns the same formula
into the first line of [](#chapter12-eq-cayley), and subtracting the two gives
the third line.

The third line shows how the step repairs the semi-implicit update of
Chapter 10. Both add $h\, \mathcal{I} \omega \times \omega$ to the momentum.
The semi-implicit update evaluates this increment at the old velocity, which
lengthens the momentum. The Cayley step evaluates it at the velocity of the
step itself, which it finds by solving the first line, and the length of the
momentum is then unchanged.

Three Newton iterations solve the cubic equation to machine precision. They
start from $\omega = \mathcal{I}^{-1} p_k$. While the block of Chapter 10
tumbles for 10 s with $h = 0.01$ s, the largest relative residual is
$6 \times 10^{-6}$ after one iteration, $6 \times 10^{-13}$ after two and
$3 \times 10^{-16}$ after three. Each iteration solves a $3 \times 3$ linear
system and evaluates no trigonometric function. The notebook confirms that
[](#chapter12-eq-cayley) and the generic step of Chapter 10 give the same
$R_{k+1}$ and $p_{k+1}$.

## 7. Straight chords: the Moser-Veselov integrator

The Cayley step starts from a retraction, whereas the oldest variational
integrator for rotations was derived without one. Moser and Veselov
[\[1\]](#ch11-moser1991) discretized the Lagrangian of a free rigid body
through the entries of the rotation matrix. We recover their step by applying
Part I to every mass point of the body.

Every mass point moves along a straight chord during a step, which gives the
Moser-Veselov discrete Lagrangian:

(chapter12-eq-mv-lagrangian)=
$$
\begin{aligned}
L_d(R_k, R_{k+1})
 &= h \sum_i \tfrac{1}{2} m_i
   \left\lVert \frac{(R_{k+1} - R_k)\, r_i}{h} \right\rVert^2
 = \frac{1}{h}\, \mathrm{tr}\big( (I - \Delta_k)\, \mathcal{I}_d \big), \\
\mathcal{I}_d &= \sum_i m_i\, r_i r_i^\top .
\end{aligned}
$$

The first expression is the rectangle rule of Chapter 5 for each particle,
with $R_k r_i$ and $R_{k+1} r_i$ as its positions at the two ends of the step.
Expanding the square and using $\Delta_k = R_k^\top R_{k+1}$ gives the trace.
The matrix $\mathcal{I}_d$ is the second moment of the mass distribution, and
[](#chapter12-eq-inertia) gives
$\mathcal{I}_d = \tfrac{1}{2} \mathrm{tr}(\mathcal{I})\, I - \mathcal{I}$.
Below, we derive the step and compare it with the steps of the two
retractions.

The Moser-Veselov Lagrangian also belongs to a retraction. If $\Delta_k$ turns
by the angle $\varphi$ about the unit axis $n$, the trace is $(1 - \cos
\varphi)\, n \cdot \mathcal{I} n = 2 \sin^2(\varphi / 2)\, n \cdot \mathcal{I}
n$. This makes $L_d$ equal to $h\,
L(v_k)$ for the retraction that turns about $w$ by the angle $2 \arcsin(
\lVert w \rVert / 2 )$. The step is therefore a choice of $\psi$ in
[](#chapter11-eq-ld), and all results of Chapter 10 apply to it.

Differentiating the trace along the group produces the Moser-Veselov
equations:

(chapter12-eq-mv)=
$$
h\, \hat{p}_k = \Delta_k\, \mathcal{I}_d - \mathcal{I}_d\, \Delta_k^\top,
\qquad
R_{k+1} = R_k\, \Delta_k, \qquad
p_{k+1} = \Delta_k^\top\, p_k .
$$

Displacing $R_k$ to $R_k \exp(\hat{\eta})$ changes $\Delta_k$ to
$\exp(-\hat{\eta})\, \Delta_k$ and $L_d$ by
$\tfrac{1}{h} \mathrm{tr}(\hat{\eta}\, \Delta_k\, \mathcal{I}_d)$. A trace of
a skew-symmetric matrix $\hat{\eta}$ with a matrix $A$ equals $-\eta \cdot a$,
where $\hat{a} = A - A^\top$. Collecting $\eta$ in $p_k = -D_1 L_d$ gives the
first equation, which determines the rotation $\Delta_k$ from the momentum.
The third is the coadjoint action of [](#chapter11-eq-dep), which holds for
every discrete Lagrangian of a free body. Lee, Leok and McClamroch
[\[2\]](#ch11-lee2007) extend this step to several rigid bodies with gravity
between them.

The three steps for rotations differ in accuracy and share the exact
momentum:

| Step | Energy error | Orientation error after 1 s | Angle turned in a steady spin |
|---|---|---|---|
| Exponential map | $1.9 \times 10^{-4}$, bounded | $2.7 \times 10^{-4}$ rad | $\theta$ |
| Cayley map | $5.7 \times 10^{-4}$, bounded | $3.3 \times 10^{-2}$ rad | $\theta\, (1 - \theta^2 / 3)$ |
| Moser-Veselov | below $10^{-11}$ | $1.7 \times 10^{-2}$ rad | $\theta\, (1 + \theta^2 / 6)$ |

The numbers are for the tumbling block of Chapter 10 with $h = 0.01$ s, where
one step turns the block by $\theta = h \lVert \omega \rVert \approx 0.1$
rad. All three have order two. The Moser-Veselov step conserves the energy of
a free body exactly, because it follows the exact curves of
[](#fig-momentum-sphere) at a slightly wrong speed
[\[3\]](#ch11-mclachlan2005). Its orientation is nevertheless sixty times
less accurate than that of the exponential map, so exact energy does **NOT**
imply an accurate motion. The last column explains the difference: in a
steady spin, the exponential map turns by the correct angle, and the other
two are wrong by a fraction of $\theta^2$.

The choice between the three depends on the task. The exponential map is the
most accurate, and Parts II to IV use it. The Cayley map needs the fewest
operations, and the batched simulator of [Chapter 25](chapter25.md) uses it,
because there it amounts to normalizing one quaternion. All three are
discrete Lagrangians with the same protocol, so a user can exchange them.

## 8. Summary

Three things carry forward from this chapter.

- Euler's equations [](#chapter12-eq-euler), the Newton-Euler equations
  [](#chapter12-eq-newton-euler) and the heavy top [](#chapter12-eq-heavy-top)
  are the Euler-Poincaré equations for one choice each of group and
  Lagrangian.
- On $\mathrm{SO}(3) \times \mathbb{R}^3$, the centre of mass of a free body
  moves exactly and the translation is explicit, so later parts place rigid
  bodies on this group.
- The Cayley step [](#chapter12-eq-cayley) and the Moser-Veselov step
  [](#chapter12-eq-mv) are variational integrators for two choices of the
  discrete Lagrangian. They share exact momentum and differ in the accuracy
  of the orientation.

**Where this leads.** In [Chapter 12](chapter12.md), the group and the
retraction become protocols that one step function serves. In [Chapter
12](chapter13.md), the steps run for 100,000 steps on a free block and for 1 s
on a block with gravity and thrust. In Part III, joints connect several bodies
on $\mathrm{SO}(3) \times \mathbb{R}^3$.

(chapter12-references)=
## 9. References

(ch11-moser1991)=
\[1\] J. Moser and A. P. Veselov,
[Discrete versions of some classical integrable systems and factorization of
matrix polynomials](https://doi.org/10.1007/BF02352494), *Communications in
Mathematical Physics*, 139(2):217-243, 1991. The first variational integrator
for the free rigid body.

(ch11-lee2007)=
\[2\] T. Lee, M. Leok, and N. H. McClamroch,
[Lie group variational integrators for the full body
problem](https://doi.org/10.1016/j.cma.2007.01.017), *Computer Methods in
Applied Mechanics and Engineering*, 196:2907-2924, 2007. Rigid bodies that
attract each other, on $\mathrm{SE}(3)$.

(ch11-mclachlan2005)=
\[3\] R. I. McLachlan and A. Zanna,
[The discrete Moser-Veselov algorithm for the free rigid body,
revisited](https://doi.org/10.1007/s10208-004-0118-6), *Foundations of
Computational Mathematics*, 5(1):87-123, 2005. The Moser-Veselov step as the
exact motion at a modified speed, and corrections that raise its order.

---

Previous: [Chapter 10: Variational integrators on a Lie group](chapter10.md).
Next: [Chapter 12: Lie groups and retractions in code](chapter12.md).
