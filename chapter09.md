---
numbering:
  enumerator: 9.%s
---
# Chapter 9: The Euler-Poincaré equations

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A block that spins about its middle axis in free space turns over by
itself. Started at 10 rad/s about that axis, with 0.1 rad/s about each of
the other two, the block of [Chapter 8](chapter08.md) reverses its spin
after 1.5 s and then again every 2.555 s. No torque acts on it. A simulator
must reproduce this motion. It must also handle a drone, whose thrust turns
with its body, and a spinning top, which gravity pulls over.

In this chapter, we derive the equation of motion of a system whose
configuration space is a Lie group. We restate the Lagrange-d'Alembert
principle of [Chapter 1](chapter01.md) with the body velocity in place of
$\dot{q}$ and obtain one equation that covers the block, the drone and the
top. It differs from the Euler-Lagrange equations by one term, which comes
from the turning of the body axes. We then derive the balances of momentum
and energy, because the integrators of [Chapter 10](chapter10.md) must
reproduce both. We assume Chapters 1 and 7. Readers who know the
Euler-Poincaré equations with a potential and forces can proceed to
[Chapter 10](chapter10.md).

## 1. Free rotation of a block about its middle axis

Chapter 8 ended with a complete equation of motion for one system, a
rotating body without forces. It followed from the conservation of angular
momentum: a momentum that is constant in the world obeys
$\dot{p} = p \times \omega$ in body axes. We want to know which motions this
equation explains and where it stops. Below, we use it to explain why the
block turns over, then list the systems that it leaves out. Readers who know
the tennis racket effect can skip to the last paragraph of the section.

The block turns over although its angular momentum in the world never
changes:

| Quantity | Behaviour over 10 s |
|---|---|
| Angular momentum in the world | constant |
| Kinetic energy | constant |
| Spin $\omega_2$ about the middle axis | changes sign at 1.507, 4.062, 6.617 and 9.172 s |
| Body momentum $p_2$ about the middle axis | swings between $+0.100$ and $-0.100$ kg m²/s |

The angular momentum is a fixed vector in the world, and the block turns
underneath it. At the start, the vector points along the middle axis of the
block. After 3 s, it points along the same axis in the opposite direction,
so the block has turned over while the vector stood still. The numbers come
from an accurate solution of Euler's equations in the companion notebook
[chapter09_examples.ipynb](chapter09_examples.ipynb), which asserts them.

Two conserved quantities confine the body momentum to a curve
([](#fig-momentum-sphere)):

(chapter10-eq-sphere)=
$$
\lVert p \rVert = \text{const}, \qquad
\tfrac{1}{2}\, p \cdot \mathcal{I}^{-1} p = E .
$$

The first equation describes a sphere, because turning the axes preserves the
length of $p$. The second describes an ellipsoid of constant energy. Around
the long axis, which has the smallest moment of inertia, and around the short
axis, which has the largest, the two surfaces meet in small closed loops, so a
spin about either axis stays close to it. Near the middle axis, the curves
cross the sphere to the opposite pole. The momentum follows such a curve, and
the block turns over [\[1\]](#ch09-ashbaugh1991).

:::{figure} figures/MomentumSphere.svg
:label: fig-momentum-sphere
:alt: A sphere with three marked axes. Closed blue curves circle the long axis and closed green curves circle the short axis. A red curve starts next to the middle axis, runs across the sphere to the opposite pole and returns.

The body momentum of a free block moves on a sphere along curves of constant
energy, and a curve that starts near the middle axis runs to the opposite
pole.
:::

The equation of Chapter 8 stops at the first force that depends on the
configuration. Gravity turns a top with a torque that depends on its tilt.
The thrust of a drone is fixed in the body and changes the momentum in the
world. Two bodies joined by a spring exchange momentum. An equation that
starts from a conserved momentum cannot supply these terms, because the
momentum is no longer conserved. Section 2 therefore returns to the
principle of Chapter 1, which accepts any Lagrangian and any force.

## 2. The Lagrange-d'Alembert principle on a Lie group

Section 1 needs an equation with forces, which the Lagrange-d'Alembert
principle [](#chapter02-eq-principle) provides in flat coordinates. There, the
velocity $\dot{q}$ and the variation $\delta q$ are vectors of $\mathbb{R}^n$.
On a Lie group, neither is a vector of a fixed space, and Chapter 8 replaced
both by elements of the Lie algebra: $v = q^{-1} \dot{q}$ and
$\eta = q^{-1} \delta q$. We state the principle in these terms and read off
the equation of motion that it implies.

A system on a Lie group moves so that the variation of its action balances
the virtual work of its forces:

(chapter10-eq-principle)=
$$
\delta \int_{t_0}^{t_1} L(q, v)\, dt
 + \int_{t_0}^{t_1} f \cdot \eta\, dt = 0
\quad \text{for every } \eta(t) \in \mathfrak{g}
\text{ with } \eta(t_0) = \eta(t_1) = 0 .
$$

Here $L(q, v)$ is the Lagrangian as a function of the configuration and the
body velocity, and $f \in \mathfrak{g}^*$ is the generalized force in body
axes, defined so that $f \cdot \eta$ is its virtual work. For a drone, $f$
holds the torque and the thrust of the rotors as the drone itself feels
them: six numbers that stay constant while the rotors run steadily,
whatever the orientation.

The principle is equivalent to the **Euler-Poincaré equations**:

(chapter10-eq-euler-poincare)=
$$
\dot{q} = q\, v, \qquad
p = \frac{\partial L}{\partial v}, \qquad
\dot{p} = \mathrm{ad}_v^\top\, p + \frac{\partial L}{\partial q} + f .
$$

The first equation defines the body velocity, the second defines the body
momentum, and the third is the law of motion. Poincaré published it in 1901
for a Lagrangian that may depend on the configuration
[\[2\]](#ch09-poincare1901). Below, we interpret its terms, and Section 3
derives it. Readers who know the derivation can skip to Section 4.

Three terms change the body momentum, the turning of the frame, the potential
energy and the applied force. The first, $\mathrm{ad}_v^\top\, p$, is the rate
[](#chapter09-eq-coadjoint-motion) at which a fixed momentum appears to turn
when it is seen from the moving body. The second,
$\frac{\partial L}{\partial q}$, is the derivative [](#chapter09-eq-gradient)
along the group; for the top of Chapter 8, it is the torque of gravity
$m g\, (R^\top e_3) \times \chi$. The third, $f$, collects motors, thrust and
damping.

Each earlier equation of the book keeps some of these terms and drops the
others. On $\mathbb{R}^n$, the bracket vanishes, and
[](#chapter10-eq-euler-poincare) becomes the momentum form
[](#chapter02-eq-pdot) of the Euler-Lagrange equations. Without a potential
and a force, it becomes $\dot{p} = \mathrm{ad}_v^\top\, p$, the free motion
of Section 1. The term $\mathrm{ad}_v^\top\, p$ is therefore all that a
simulator of Part I lacks. Section 3 shows that the principle produces it.

## 3. Derivation of the Euler-Poincaré equations

Section 2 replaced $\dot{q}$ by $v$ in the action, which changes how the
action varies. In Chapter 1, a variation $\delta q$ changes the velocity by
$\frac{d}{dt} \delta q$, and every later step rests on that rule. On a Lie
group, $v$ and $\eta$ are both measured in axes that turn, so the rule must
be derived again. Our goal is the variation of the body velocity:

(chapter10-eq-delta-v)=
$$
\delta v = \dot{\eta} + \mathrm{ad}_v\, \eta .
$$

Here $\mathrm{ad}_v\, \eta = v\, \eta - \eta\, v$ is the Lie bracket
[](#chapter09-eq-ad). Below, we first explain and prove this rule, then
insert it into the action and integrate by parts as in Chapter 1. Readers
who know the rule can skip to the second half of the section.

### Variation of the body velocity

A displacement that is constant in body axes still changes the velocity,
because the axes turn ([](#fig-varied-path)). A camera mounted at a fixed
offset $\eta$ from the centre of a turning robot moves with the velocity of
the centre plus $\omega \times \eta$. The camera follows a varied path: at
every time, it is the path of the centre displaced by $\eta$. Its velocity
differs from that of the centre although $\dot{\eta} = 0$. The bracket in
[](#chapter10-eq-delta-v) is this lever-arm velocity, extended to
displacements that also turn.

:::{figure} figures/VariedPath.svg
:label: fig-varied-path
:alt: A block moves along an arc and turns with it. A second block stays at a fixed offset in the axes of the first and moves along a longer, outer arc. Two green arrows show the offset at two times; they point in different directions.

A varied body at a constant offset $\eta$ in the axes of the first body
travels a longer path, so its velocity differs by $\omega \times \eta$.
:::

Two derivatives of one family of paths, taken in either order, prove the
rule:

$$
\delta \dot{q} = \delta(q\, v) = q\, (\eta\, v + \delta v), \qquad
\frac{d}{dt}\, \delta q = \frac{d}{dt} (q\, \eta)
 = q\, (v\, \eta + \dot{\eta}) .
$$

A family of paths $q(t, s)$ has the given path at $s = 0$, and $\delta$
denotes the derivative with respect to $s$ there. The first equation
differentiates $\dot{q} = q\, v$ in $s$ and uses $\delta q = q\, \eta$. The
second differentiates $\delta q = q\, \eta$ in $t$ and uses $\dot{q} = q\, v$.
Derivatives in $s$ and in $t$ may be exchanged, so the two right-hand sides
agree, and $\delta v = \dot{\eta} + v\, \eta - \eta\, v$. For rotations, this
reads $\delta \omega = \dot{\eta} + \omega \times \eta$. The notebook checks
the rule by automatic differentiation of a path on $\mathrm{SE}(3)$: the two
sides agree to $10^{-10}$, and omitting the bracket gives a wrong variation.

### Equations of motion

Substituting the variation into the action and integrating by parts gathers
every term on $\eta$:

(chapter10-eq-variation)=
$$
\begin{aligned}
\delta \int_{t_0}^{t_1} L\, dt
 &= \int_{t_0}^{t_1} \left( \frac{\partial L}{\partial q} \cdot \eta
   + p \cdot \big( \dot{\eta} + \mathrm{ad}_v\, \eta \big) \right) dt \\
 &= \int_{t_0}^{t_1} \left( \frac{\partial L}{\partial q}
   + \mathrm{ad}_v^\top\, p - \dot{p} \right) \cdot \eta\, dt
   + \big[ p \cdot \eta \big]_{t_0}^{t_1} .
\end{aligned}
$$

The first line applies the chain rule to $L(q, v)$, with
$\frac{\partial L}{\partial q}$ taken along the group and
$p = \frac{\partial L}{\partial v}$. The second line moves the time
derivative from $\eta$ to $p$, which leaves the boundary term, and moves the
matrix $\mathrm{ad}_v$ from $\eta$ to $p$, which transposes it.

Adding the virtual work and choosing $\eta$ freely delivers the law of motion
[](#chapter10-eq-euler-poincare). With $\eta = 0$ at both ends, the boundary
term vanishes, and the principle [](#chapter10-eq-principle) becomes $\int
\big( \frac{\partial L}{\partial q} + \mathrm{ad}_v^\top\, p - \dot{p} + f
\big) \cdot \eta\, dt = 0$. The components of $\eta(t)$ are arbitrary at every
interior time, so the expression in parentheses is zero. The transposed matrix
$\mathrm{ad}_v^\top$, which Chapter 8 obtained by differentiating a conserved
momentum, appears here from the variation of the velocity alone, for every
Lagrangian.

The boundary term $\big[ p \cdot \eta \big]_{t_0}^{t_1}$ identifies the
body momentum as the endpoint derivative of the action, as in Chapter 1.
[Chapter 10](chapter10.md) uses this fact to define a discrete momentum on a
group. First, two questions remain for the continuous equations: when does
the law of motion simplify, and what does it conserve? Sections 4 and 5
answer them.

## 4. Reduction by symmetry

Section 3 derived $2d$ equations, $d$ for the configuration and $d$ for the
momentum, which a simulator solves together. In Section 1, the momentum of
the free block could be computed without knowing its orientation. We want to
know when the two sets of equations separate, because the separation tells
us which parts of a time step depend on where the body is.

Without applied forces, a Lagrangian that depends on the body velocity alone
gives a closed equation for the momentum:

(chapter10-eq-reduced)=
$$
L = L(v) \quad \Longrightarrow \quad
\dot{p} = \mathrm{ad}_v^\top\, p \ \text{ with }\ p = \frac{\partial L}{\partial v}(v),
\qquad \text{then} \quad \dot{q} = q\, v .
$$

The first equation determines $v(t)$ by itself, in $d$ unknowns instead of
$2d$. The second integrates the velocity to recover the configuration.
Going from $2d$ equations to $d$ is called **reduction**, and recovering the
configuration is called reconstruction. Below, we show which systems allow
it and what happens when gravity breaks their symmetry. Readers who know
reduction can skip to Section 5.

A Lagrangian depends on the body velocity alone when moving the whole system
does not change it. Moving the system by a fixed group element $a$ replaces
$q$ by $a\, q$, and the body velocity stays the same because
$(a q)^{-1} (a \dot{q}) = q^{-1} \dot{q}$. A system in empty space satisfies
$L(a q, v) = L(q, v)$ for every $a$. Choosing $a = q^{-1}$ gives
$L(q, v) = L(e, v)$, where $e$ is the identity, so $q$ drops out. The
free block is such a system, and [](#chapter10-eq-reduced) is Euler's
equation on the sphere of [](#fig-momentum-sphere).

Gravity breaks the symmetry of a top, whose Lagrangian still depends on the
orientation through one vector only:

(chapter10-eq-top)=
$$
\dot{p} = p \times \omega + m g\, z \times \chi, \qquad
\dot{z} = z \times \omega, \qquad z = R^\top e_3 .
$$

The vector $z$ is the vertical direction seen from the body, and $\chi$ is
the centre of mass in body axes, measured from the fixed point. The vertical
is constant in the world, so it turns in the body frame exactly as a
conserved momentum does. The pair $(p, z)$ therefore satisfies a closed
system in which the heading of the top does not appear. The same pattern
holds for any potential: each fixed direction of the world that the
potential depends on adds one equation of this kind [\[3\]](#ch09-holm1998).

The simulator of this book advances $q$ and $p$ together and does not need
the reduced equations. Joints and contacts depend on where the bodies are,
so the configuration has to be known in every step. Symmetry matters to us
for another reason: it determines the conserved quantities, which every
integrator should keep. Section 5 derives them.

## 5. Conservation laws on a Lie group

The Euler-Poincaré equations do not say which quantities a simulation must
keep constant. In Chapter 1, the symmetry of the Lagrangian supplied them.
On a Lie group, every component of the body momentum changes even for a free
block, so the conserved momentum must be another combination of $q$ and $p$.

Only forces change the momentum in the world and the energy of the system:

(chapter10-eq-balance)=
$$
\frac{d}{dt} \big( \mathrm{Ad}_{q^{-1}}^\top\, p \big)
 = \mathrm{Ad}_{q^{-1}}^\top \left( \frac{\partial L}{\partial q} + f \right),
\qquad
\frac{dE}{dt} = f \cdot v, \qquad E = p \cdot v - L .
$$

On the left stands the world momentum $p^{\mathrm{w}}$ of
[](#chapter09-eq-coadjoint). Its rate of change is the force of the
potential plus the applied force, both converted to the world frame. Below,
we derive the two balances, relate them to Noether's theorem and describe
the surface on which the body momentum moves. Readers who know coadjoint
orbits can skip to the summary.

Converting the momentum to the world frame removes the frame term from the law
of motion. Differentiating $p = \mathrm{Ad}_q^\top\, p^{\mathrm{w}}$ gives
$\dot{p} = \mathrm{ad}_v^\top\, p + \mathrm{Ad}_q^\top\,
\dot{p}^{\mathrm{w}}$: the first term is the derivative of the matrix,
computed in Chapter 8, and the second is the derivative of the vector.
Comparing with [](#chapter10-eq-euler-poincare) leaves $\mathrm{Ad}_q^\top\,
\dot{p}^{\mathrm{w}} = \frac{\partial L}{\partial q} +
f$, and multiplying by $\mathrm{Ad}_{q^{-1}}^\top$ gives the first balance.
For a free body, the right-hand side is zero, and all $d$ components of
$p^{\mathrm{w}}$ are constant.

A symmetry about one direction of the world conserves one component of the
world momentum:

(chapter10-eq-noether)=
$$
\frac{\partial L}{\partial q} \cdot \mathrm{Ad}_{q^{-1}}\, \zeta = 0
\quad \Longrightarrow \quad
\frac{d}{dt} \big( p^{\mathrm{w}} \cdot \zeta \big)
 = f \cdot \mathrm{Ad}_{q^{-1}}\, \zeta .
$$

Here $\zeta \in \mathfrak{g}$ is a fixed motion of the world, such as a
rotation about the vertical. Applying it moves the configuration from $q$ to
$\exp(s\, \zeta)\, q$, which by [](#chapter09-eq-conjugate) is a displacement
$\eta = \mathrm{Ad}_{q^{-1}}\, \zeta$ in body axes. When the Lagrangian does
not change under it, pairing the momentum balance with $\zeta$ gives
[](#chapter10-eq-noether), which is Noether's theorem
[](#chapter02-eq-noether) on the group. For a top, $\zeta = e_3$ leaves the
height of the centre of mass unchanged. In the notebook, a top of 0.1 kg
with its centre of mass 4 cm from the fixed point spins at 200 rad/s with a
tilt of 0.5 rad. The $x$ component of its world momentum swings between
$-0.0039$ and $0.0039$ kg m²/s, and the vertical component is constant to
nine decimals.

The energy balance follows because the frame term does no work:

$$
\frac{dE}{dt}
 = \left( \dot{p} - \frac{\partial L}{\partial q} \right) \cdot v
 = \big( \mathrm{ad}_v^\top\, p + f \big) \cdot v
 = p \cdot \mathrm{ad}_v\, v + f \cdot v = f \cdot v .
$$

Differentiating $E = p \cdot v - L$ produces the first expression, because
the terms with $\dot{v}$ cancel as in Chapter 1. The last step uses
$\mathrm{ad}_v\, v = v\, v - v\, v = 0$. The energy of the top stays
constant to $10^{-10}$ J over 2 s, although gravity changes its momentum all
the time.

Without forces, the body momentum stays on a surface fixed by its initial
value:

(chapter10-eq-orbit)=
$$
p(t) = \mathrm{Ad}_{q(t)}^\top\, p^{\mathrm{w}}
\in \left\{ \mathrm{Ad}_a^\top\, p^{\mathrm{w}} : a \in Q \right\} .
$$

This set of all images of one momentum is its **coadjoint orbit**
[\[4\]](#ch09-marsden1999). For rotations, it is the sphere of
[](#fig-momentum-sphere). For poses, two functions are constant on it: the
length of the linear momentum $\lVert p_\nu \rVert$ and the product
$p_\omega \cdot p_\nu$. An integrator that moves $p$ off its orbit has
changed the momentum of a free body. A time step on a Lie group should
therefore move $p$ by a coadjoint action. Adding an increment that is
evaluated at the old velocity does not do this. [Chapter 10](chapter10.md)
measures the damage that such increments cause and derives a step that avoids
it.

## 6. Summary

Three things carry forward from this chapter.

- The Lagrange-d'Alembert principle on a Lie group
  ([](#chapter10-eq-principle)) is equivalent to the Euler-Poincaré equations
  $\dot{q} = q\, v$ and
  $\dot{p} = \mathrm{ad}_v^\top\, p + \frac{\partial L}{\partial q} + f$
  ([](#chapter10-eq-euler-poincare)).
- The new term comes from the variation of the body velocity,
  $\delta v = \dot{\eta} + \mathrm{ad}_v\, \eta$ ([](#chapter10-eq-delta-v)),
  and it does no work.
- The world momentum $\mathrm{Ad}_{q^{-1}}^\top\, p$ changes only by forces,
  the energy changes at the rate $f \cdot v$ ([](#chapter10-eq-balance)),
  and the momentum of a free body moves on its coadjoint orbit
  ([](#chapter10-eq-orbit)).

**Where this leads.** In [Chapter 10](chapter10.md), replacing the action by a
sum over products $q_k\, \Delta_k$ gives a time step with the same balances.
In [Chapter 11](chapter11.md), choosing the group and the Lagrangian turns
[](#chapter10-eq-euler-poincare) into Euler's equations, the Newton-Euler
equations and the equations of the heavy top. In Part III, joints add
constraint forces to the term $f$.

(chapter10-references)=
## 7. References

(ch09-ashbaugh1991)=
\[1\] M. S. Ashbaugh, C. C. Chicone, and R. H. Cushman,
[The twisting tennis racket](https://doi.org/10.1007/BF01049489),
*Journal of Dynamics and Differential Equations*, 3(1):67-85, 1991. The
rotation of a free body about its middle axis, explained from Euler's
equations.

(ch09-poincare1901)=
\[2\] H. Poincaré, "Sur une forme nouvelle des équations de la mécanique",
*Comptes Rendus de l'Académie des Sciences*, 132:369-371, 1901. The
equations of motion in terms of a Lie algebra. C.-M. Marle gives
[a modern account](https://doi.org/10.7546/jgsp-29-2013-1-38), *Journal of
Geometry and Symmetry in Physics*, 29:1-38, 2013.

(ch09-holm1998)=
\[3\] D. D. Holm, J. E. Marsden, and T. S. Ratiu,
[The Euler-Poincaré equations and semidirect products with applications to
continuum theories](https://doi.org/10.1006/aima.1998.1721), *Advances in
Mathematics*, 137(1):1-81, 1998. Reduction of systems whose symmetry is broken
by vectors that the motion carries along, with the heavy top as an example.

(ch09-marsden1999)=
\[4\] J. E. Marsden and T. S. Ratiu,
[*Introduction to Mechanics and Symmetry*](https://doi.org/10.1007/978-0-387-21792-5),
2nd ed., Springer, 1999. Euler-Poincaré reduction, coadjoint orbits and the
rigid body.

---

Previous: [Chapter 8: Velocity and momentum on a Lie group](chapter08.md).
Next: [Chapter 10: Variational integrators on a Lie group](chapter10.md).
