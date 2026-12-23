---
numbering:
  enumerator: 8.%s
---
# Chapter 8: Velocity and momentum on a Lie group

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulator of a thrown block, a drone or a walking robot must track
orientation, which has no coordinates that work everywhere. The
integrator of Part I stores a configuration as a vector in $\mathbb{R}^n$.
When we give it a block described by yaw, pitch and roll, its energy error
grows to 13% as the pitch passes 90°, and a slightly different start makes
the simulation fail outright. The block itself passes through that
orientation without any event.

In this chapter, we replace the coordinate vector by an element of a Lie group
and measure velocity and momentum in body axes. The change raises two
questions. How does a velocity measured on the body relate to the same
velocity measured in the world? How does a momentum that is constant in the
world look from the body? The adjoint and the coadjoint action answer them,
and both return in every later chapter. We assume Part I and Lie groups as a
factor graph library uses them: $\mathrm{SO}(3)$, $\mathrm{SE}(3)$, tangent
spaces and the exponential map. Readers who know body velocities, adjoint and
coadjoint actions can proceed to [Chapter 9](chapter09.md).

## 1. Rotations in flat coordinates

Part I advances every configuration by adding a vector to it, an operation
that rotations do not have. Two workarounds are common. The first
describes a rotation by three angles, so that addition is allowed. The
second stores the rotation matrix and adds a velocity to its entries. Below,
we measure how each one fails on a block of 1.2 kg with sides 0.3, 0.2 and
0.1 m, then name the operation that both should have used. Readers who have
met gimbal lock can skip to [](#chapter09-eq-additive).

Three angles make the mass matrix singular at a pitch of ±90°, which stops
the integrator of Part I:

| Initial roll | Largest relative energy error over 2 s |
|---|---|
| 0.30 rad | 0.2% |
| 0.10 rad | 3.3% |
| 0.03 rad | 13% |
| 0.01 rad | Newton's method diverges within the first second |

The block turns at 5 rad/s about its body $y$ axis with no torque, so the
exact motion is a steady rotation with constant energy. The Lagrangian in
yaw, pitch and roll satisfies the protocol of [Chapter 6](chapter06.md),
and the implicit midpoint step of Part I runs on it unchanged with
$h = 0.01$ s. A smaller initial roll lets the pitch pass closer to
$\pi/2$, where yaw and roll turn the block about the same axis. There, one
combination of angular rates produces no motion, so the mass matrix $M(q)$
loses rank: its condition number is 2.6 at zero pitch, 315 at a pitch of
1.5 rad and 2.5 million at 1.57 rad. Choosing other angles moves the
singular orientations and does not remove them, because every set of three
coordinates for rotations fails somewhere [\[1\]](#ch08-stuelpnagel1964).
The companion notebook [chapter08_examples.ipynb](chapter08_examples.ipynb)
asserts these numbers.

Adding a velocity to the entries of a rotation matrix stretches the body:

(chapter09-eq-additive)=
$$
R_{k+1} = R_k + h\, \dot{R}_k
\quad \Longrightarrow \quad
R_{k+1}^\top R_{k+1} \ne I .
$$

A rotation matrix $R \in \mathrm{SO}(3)$ describes every orientation without a
singularity. Its columns are the three body axes, written in world
coordinates, so they have length one and are mutually perpendicular. A
straight step $h\, \dot{R}_k$ moves the tip of each axis along the tangent of
its circle, which leaves the circle on the outside. After 1,000 steps of
$h = 0.01$ s at 1 rad/s, the two axes perpendicular to the spin are 5.1% too
long: the simulated block has grown.

Both failures come from adding where the configuration calls for
multiplying. Two rotations performed one after the other give the product
of their matrices, never the sum. A set with such an associative product,
an identity and an inverse for every element is a group, and a group whose
elements form a smooth surface is a **Lie group**. From here on, the
configuration space $Q$ is a Lie group, and a time step multiplies the
configuration by a small group element:

(chapter09-eq-update)=
$$
q_{k+1} = q_k\, \Delta_k , \qquad \Delta_k = q_k^{-1} q_{k+1} \in Q .
$$

The product of two rotation matrices is a rotation matrix to machine
precision at every orientation. The vectors of Part I are the
special case $Q = \mathbb{R}^n$, whose group operation is addition:
$\Delta_k = q_{k+1} - q_k$ is then the increment of a flat step. What
remains open is the meaning of a velocity when the step is a product, which
Section 2 settles.

## 2. The body velocity

Section 1 advanced the configuration by a product, which leaves the
principle of Part I without a velocity. The time derivative $\dot{R}$ of a
rotation matrix is a poor candidate: it has nine entries for three degrees
of freedom, and which matrices are admissible depends on $R$. We want a
velocity with as many components as the system has degrees of freedom, taken
from one vector space that is the same at every configuration.

Undoing the configuration on the left turns the velocity at any
configuration into a vector at the identity, the **body velocity**:

(chapter09-eq-velocity)=
$$
v = q^{-1} \dot{q} \in \mathfrak{g}, \qquad \dot{q} = q\, v .
$$

Here $\mathfrak{g}$ is the **Lie algebra** of $Q$, the tangent space of the
group at the identity. It is a vector space of dimension $d$, the number of
degrees of freedom. We describe its elements by $d$ coordinates and use the
same letter $v$ for the element and for its coordinate vector in
$\mathbb{R}^d$. Multiplying by $q^{-1}$ on the left expresses the motion in
axes fixed to the body, so a drone in a steady turn has a constant $v$ while
$\dot{q}$ changes direction all the time ([](#fig-body-frame-velocity)).
Mathematicians call this step left trivialization. Below, we compute $v$ for
rotations, poses and vectors, then use the same construction for variations
and derivatives. Readers who know twists can skip to [](#chapter09-eq-eta).

:::{figure} figures/BodyFrameVelocity.svg
:label: fig-body-frame-velocity
:alt: Two drawings of a turning block. Left: in the world frame, the block is shown at three times along a circular path and its velocity arrow points in three directions. Right: in the body frame, the block is drawn once with its axes, and the velocity is one constant arrow.

Seen from the world, the velocity of a turning block changes direction;
seen from the block, the velocity $v = q^{-1} \dot{q}$ is constant.
:::

For rotations, the body velocity is the **angular velocity** $\omega$ about
the body axes:

(chapter09-eq-omega)=
$$
\dot{R} = R\, \hat{\omega}, \qquad
\hat{\omega} = \begin{pmatrix} 0 & -\omega_3 & \omega_2 \\
\omega_3 & 0 & -\omega_1 \\ -\omega_2 & \omega_1 & 0 \end{pmatrix}, \qquad
\hat{\omega}\, x = \omega \times x .
$$

Differentiating $R^\top R = I$ gives
$R^\top \dot{R} + (R^\top \dot{R})^\top = 0$, so $R^\top \dot{R}$ is
skew-symmetric and has three independent entries. The hat map
$\omega \mapsto \hat{\omega}$ collects them in a vector. A gyroscope fixed
to the body measures exactly this $\omega$.

For rigid poses, the body velocity is a **twist**, the angular velocity
followed by the linear velocity in body axes:

(chapter09-eq-twist)=
$$
q = \begin{pmatrix} R & x \\ 0 & 1 \end{pmatrix}, \qquad
q^{-1} \dot{q} = \begin{pmatrix} \hat{\omega} & \nu \\ 0 & 0 \end{pmatrix},
\qquad v = (\omega, \nu), \qquad \nu = R^\top \dot{x} .
$$

A pose $q \in \mathrm{SE}(3)$ holds the rotation $R$ and the position $x$
of the body origin in one $4 \times 4$ matrix. We place the body origin at the
centre of mass. The product of two such matrices composes the motions. We put
the rotational part first, as GTSAM does.

For vectors, the body velocity is the ordinary velocity, which makes Part I a
special case. The group operation of $\mathbb{R}^n$ is addition and its
inverse is the minus sign, so $q^{-1} \dot{q}$ means $\dot{q}$ itself. Part I
therefore needs no change of notation: its velocity $v$ is the body velocity
on the group $\mathbb{R}^n$.

A variation of a configuration is described in the same way as a velocity:

(chapter09-eq-eta)=
$$
\eta = q^{-1} \delta q \in \mathfrak{g}, \qquad \delta q = q\, \eta .
$$

A virtual displacement $\delta q$ of [Chapter 1](chapter01.md) is a small
change of configuration with time held fixed. Its body coordinates $\eta$
range freely over $\mathbb{R}^d$, whatever $q$ is, so the $d$ components of
$\eta$ play the role of the independent variations $\delta q^j$. No
constraint such as $R^\top R = I$ has to be carried along.

The derivative of a function on the group is measured along the same
directions:

(chapter09-eq-gradient)=
$$
\frac{\partial F}{\partial q} \cdot \eta
 = \left. \frac{d}{ds} F\big( q \exp(s\, \eta) \big) \right|_{s=0}
\qquad \text{for every } \eta \in \mathbb{R}^d .
$$

The exponential map sends $s\,\eta$ to the configuration reached by moving
with constant body velocity $\eta$ for a time $s$. The derivative
$\frac{\partial F}{\partial q}$ is a vector in $\mathbb{R}^d$, and on
$\mathbb{R}^n$ it is the ordinary gradient. For a body that hangs from a fixed
point, with its centre of mass at $\chi$ in body axes, the potential energy is
$V(R) = m g\, e_3 \cdot R \chi$, with $e_3$ the upward unit vector. Moving
along $R \exp(s\,\hat{\eta})$ changes it by $m g\, e_3 \cdot R (\eta \times
\chi) = m g\, (\chi \times R^\top e_3) \cdot \eta$, so $-\frac{\partial
V}{\partial q} = m g\, (R^\top e_3) \times \chi$. That vector is the torque of
gravity about the fixed point in body axes: the negative gradient of Chapter
1, computed on a group.

The body velocity gives the principle of Part I a velocity, a variation and
a gradient that all live in $\mathbb{R}^d$. It has a cost: the axes in which
we express them move with the body. Section 3 converts between those axes
and fixed ones.

## 3. The adjoint action

The body velocity of Section 2 is measured in moving axes, whereas cameras,
neighbouring links and conservation laws refer to fixed ones.
A simulator must therefore convert a velocity from one frame to the other.
For two frames that differ by a rotation, the conversion is one matrix
product. For two frames that also have different origins, a rotation about
one origin moves the other, so angular velocity in one frame contributes
linear velocity in the other.

The conversion from the body frame to the world frame is the **adjoint
action** of the configuration on the velocity:

(chapter09-eq-adjoint)=
$$
v^{\mathrm{w}} = \dot{q}\, q^{-1} = \mathrm{Ad}_q\, v , \qquad
\mathrm{Ad}_q\, v = q\, v\, q^{-1} .
$$

Here $v^{\mathrm{w}}$ is the **world velocity**, obtained by undoing the
configuration on the right instead of the left. Substituting
$\dot{q} = q\, v$ gives the product $q\, v\, q^{-1}$, which is linear in
$v$, so we write $\mathrm{Ad}_q$ as a $d \times d$ matrix that acts on
coordinate vectors. Below, we compute this matrix for rotations and poses,
then differentiate it to obtain the effect of a frame that moves. Readers
who use the adjoint matrix of a pose in GTSAM can skip to
[](#chapter09-eq-ad).

For rotations, the adjoint matrix is the rotation matrix itself:

$$
\mathrm{Ad}_R = R, \qquad \omega^{\mathrm{w}} = R\, \omega .
$$

The identity $R\, \hat{\omega}\, R^\top = \widehat{R \omega}$ states that
rotating a cross product rotates its factors. The world angular velocity is
the body angular velocity in world axes, and no lever arm appears because a
pure rotation has one origin.

For poses, the adjoint matrix contains the lever arm between the two
origins:

(chapter09-eq-adjoint-se3)=
$$
\mathrm{Ad}_{(R, x)} = \begin{pmatrix} R & 0 \\ \hat{x} R & R \end{pmatrix},
\qquad
\omega^{\mathrm{w}} = R\, \omega, \qquad
\nu^{\mathrm{w}} = R\, \nu + x \times R\, \omega .
$$

Expanding $q\, v\, q^{-1}$ with the block matrices of [](#chapter09-eq-twist)
gives the two rows. The second row adds $x \times R\,\omega$, the velocity
that the rotation gives to a point of the moving body that currently coincides
with the world origin. The world velocity $\nu^{\mathrm{w}}$ is therefore
**NOT** the velocity $\dot{x}$ of the body origin; it belongs to the point of
the body, extended if necessary, that passes through the origin of the world.

The adjoint action also moves a small displacement from one side of a
configuration to the other:

(chapter09-eq-conjugate)=
$$
q\, \exp(\eta) = \exp\!\big( \mathrm{Ad}_q\, \eta \big)\, q .
$$

Conjugating a group element by $q$ conjugates every power of $\eta$ in the
series of the exponential, which gives
$q \exp(\eta)\, q^{-1} = \exp(q\, \eta\, q^{-1})$. The left-hand side of
[](#chapter09-eq-conjugate) displaces the configuration in body axes and the
right-hand side displaces it in world axes. The two displacements agree when
the second is the adjoint image of the first. In [Chapter 10](chapter10.md),
this rule carries the variation of one end of a time step to the other end.

Differentiating the adjoint action along a motion gives the rate at which a
moving frame turns the vectors expressed in it:

(chapter09-eq-ad)=
$$
\mathrm{ad}_v\, \eta
 = \left. \frac{d}{ds}\, \mathrm{Ad}_{\exp(s v)}\, \eta \right|_{s=0}
 = v\, \eta - \eta\, v .
$$

The matrix $\mathrm{ad}_v$ is linear in $v$, and the product
$v\,\eta - \eta\,v$ is the **Lie bracket** of $v$ and $\eta$. For rotations,
$\mathrm{ad}_\omega = \hat{\omega}$, so
$\mathrm{ad}_\omega\, \eta = \omega \times \eta$. For poses,

$$
\mathrm{ad}_{(\omega, \nu)}
 = \begin{pmatrix} \hat{\omega} & 0 \\ \hat{\nu} & \hat{\omega}
\end{pmatrix} .
$$

For vectors, the adjoint matrix is the identity and the bracket vanishes.
Adding in either order gives the same sum, so $\mathrm{Ad}_q = I$ and
$\mathrm{ad}_v = 0$, and the body and world frames coincide. The bracket is
the only new object that mechanics on a group adds to Part I, and every
gyroscopic, centrifugal and Coriolis term of a rigid body comes from it.

A velocity can now be expressed in either frame. Momentum is the quantity
that nature conserves, and it does not transform like a velocity. Section 4
derives how it does.

## 4. Momentum and the coadjoint action

A gyroscope on a thrown block reads a changing angular velocity, although the
angular momentum of the block in the world is constant. To simulate the block
in body axes, we need the law by which a constant world momentum varies when
it is measured on the body. The adjoint action of Section 3 converts
velocities only, so we first derive the conversion rule for momenta and then
differentiate it.

A momentum that is constant in the world changes in the body frame at a rate
set by the body velocity:

(chapter09-eq-coadjoint-motion)=
$$
p = \mathrm{Ad}_q^\top\, p^{\mathrm{w}}, \qquad
\dot{p}^{\mathrm{w}} = 0
\quad \Longrightarrow \quad
\dot{p} = \mathrm{ad}_v^\top\, p .
$$

Here $p$ is the momentum in the body frame, $p^{\mathrm{w}}$ is the same
momentum in the world frame, and $\mathrm{ad}_v^\top$ is the transpose of the
matrix [](#chapter09-eq-ad). For rotations,
$\mathrm{ad}_\omega^\top p = -\omega \times p$, so
[](#chapter09-eq-coadjoint-motion) reads $\dot{p} = p \times \omega$. Below,
we define the body momentum, derive its conversion from the invariance of
power, and differentiate. Readers who know the coadjoint action can skip to
the summary.

The **body momentum** is the derivative of the Lagrangian with respect to
the body velocity:

(chapter09-eq-momentum)=
$$
p = \frac{\partial L}{\partial v}(q, v) \in \mathfrak{g}^* .
$$

We write $L(q, v)$ for the Lagrangian as a function of the configuration and
the body velocity, which on $\mathbb{R}^n$ is the function $L(q, \dot{q})$ of
Part I. The definition is that of the conjugate momentum
[](#chapter02-eq-momentum). For a rotating body with kinetic energy
$\tfrac{1}{2}\, \omega^\top \mathcal{I}\, \omega$, it gives the angular
momentum $p = \mathcal{I}\, \omega$, where the **inertia matrix**
$\mathcal{I}$ holds the moments of inertia about the body axes and is
constant because the axes move with the body. For a rigid body with a pose,
$p = (\mathcal{I} \omega, m \nu)$ collects angular and linear momentum. A
momentum acts on a velocity to give a number, so it is an element of the
**dual space** $\mathfrak{g}^*$. In coordinates, both are vectors in
$\mathbb{R}^d$ and the number is the dot product $p \cdot v$.

Momentum and velocity transform differently because their product has the
same value in both frames:

(chapter09-eq-coadjoint)=
$$
p^{\mathrm{w}} \cdot v^{\mathrm{w}} = p \cdot v
\quad \text{for every } v
\qquad \Longrightarrow \qquad
p^{\mathrm{w}} = \mathrm{Ad}_{q^{-1}}^\top\, p .
$$

The product $f \cdot v$ of a force and a velocity is a power, and $p \cdot v$
is twice the kinetic energy of a free body; neither can depend on the axes in
which we compute it. Substituting $v = \mathrm{Ad}_{q^{-1}} v^{\mathrm{w}}$
into $p \cdot v$ moves the matrix to the other factor as a transpose, which
gives [](#chapter09-eq-coadjoint). The map
$p \mapsto \mathrm{Ad}_{q^{-1}}^\top\, p$ is the **coadjoint action** of $q$
on a momentum. Books on geometric mechanics write $\mathrm{Ad}^*_{q^{-1}}$
for it [\[2\]](#ch08-marsden1999); we write the transpose because it is the
matrix that the code multiplies.

For poses, the coadjoint action adds the angular momentum of the moving
centre of mass:

$$
p^{\mathrm{w}} = \begin{pmatrix} R & \hat{x} R \\ 0 & R \end{pmatrix}
\begin{pmatrix} p_\omega \\ p_\nu \end{pmatrix}
\quad \Longrightarrow \quad
p^{\mathrm{w}}_\omega = R\, p_\omega + x \times R\, p_\nu, \qquad
p^{\mathrm{w}}_\nu = R\, p_\nu .
$$

The linear part is the momentum $m \dot{x}$ in world axes. The angular part
is the spin of the body plus the moment $x \times m \dot{x}$ about the world
origin, the total that a free body conserves. Comparing with
[](#chapter09-eq-adjoint-se3) shows the exchange: a lever arm turns angular
velocity into linear velocity, and it turns linear momentum into angular
momentum. Forces and torques are momenta per unit of time, so they transform
in the same way.

Differentiating the conversion along the motion produces the law
[](#chapter09-eq-coadjoint-motion). After a short time $s$, the configuration
is $q \exp(s v)$ to first order, so the body sees the constant momentum
$p^{\mathrm{w}}$ as $\mathrm{Ad}_{q \exp(s v)}^\top\, p^{\mathrm{w}} =
\mathrm{Ad}_{\exp(s v)}^\top\, \mathrm{Ad}_q^\top\, p^{\mathrm{w}} =
\mathrm{Ad}_{\exp(s v)}^\top\, p$. Its derivative at $s =
0$ is $\mathrm{ad}_v^\top\, p$ by [](#chapter09-eq-ad). The notebook confirms
the identity by automatic differentiation on $\mathrm{SO}(3)$,
$\mathrm{SE}(3)$ and $\mathrm{SO}(3) \times \mathbb{R}^3$.

For a free rotating body, this law is already a complete equation of motion:

$$
\dot{p} = p \times \omega, \qquad p = \mathcal{I}\, \omega
\quad \Longrightarrow \quad
\mathcal{I}\, \dot{\omega} = \mathcal{I} \omega \times \omega .
$$

The conservation of angular momentum in the world, which Chapter 1 derived
from rotational symmetry, turns into **Euler's equations** for the body
angular velocity. The body momentum changes direction but keeps its length,
because $p \cdot (p \times \omega) = 0$. No torque acts; the term
$p \times \omega$ describes a fixed vector seen from turning axes. A force,
a potential energy or a Lagrangian without symmetry adds further terms,
which a conservation law cannot supply. For them, [Chapter 9](chapter09.md)
returns to the variational principle.

## 5. Summary

Three things carry forward from this chapter.

- On a Lie group, a configuration advances by a product, and velocities,
  variations and gradients are vectors in $\mathbb{R}^d$ in the body frame:
  $v = q^{-1} \dot{q}$ ([](#chapter09-eq-velocity)), $\eta = q^{-1} \delta q$
  ([](#chapter09-eq-eta)) and $\frac{\partial F}{\partial q}$
  ([](#chapter09-eq-gradient)).
- The adjoint action $\mathrm{Ad}_q$ converts a body velocity to a world
  velocity ([](#chapter09-eq-adjoint)), and its derivative $\mathrm{ad}_v$ is
  the Lie bracket ([](#chapter09-eq-ad)).
- The body momentum $p = \frac{\partial L}{\partial v}$ converts by the
  coadjoint action $p^{\mathrm{w}} = \mathrm{Ad}_{q^{-1}}^\top p$
  ([](#chapter09-eq-coadjoint)), so a momentum that is constant in the world
  obeys $\dot{p} = \mathrm{ad}_v^\top p$ in the body frame
  ([](#chapter09-eq-coadjoint-motion)).

**Where this leads.** In [Chapter 9](chapter09.md), the Lagrange-d'Alembert
principle on a Lie group adds potential energy and forces to
$\dot{p} = \mathrm{ad}_v^\top p$. In [Chapter 10](chapter10.md), the discrete
principle turns the same equation into a time step. [Appendix
B](appendix_b.md) lists the matrices of this chapter for $\mathrm{SO}(3)$ and
$\mathrm{SE}(3)$.

(chapter09-references)=
## 6. References

(ch08-stuelpnagel1964)=
\[1\] J. Stuelpnagel,
[On the parametrization of the three-dimensional rotation
group](https://doi.org/10.1137/1006093), *SIAM Review*, 6(4):422-430, 1964.
Every parametrization of rotations by three numbers has singular points.

(ch08-marsden1999)=
\[2\] J. E. Marsden and T. S. Ratiu,
[*Introduction to Mechanics and Symmetry*](https://doi.org/10.1007/978-0-387-21792-5),
2nd ed., Springer, 1999. Lie groups, adjoint and coadjoint actions, and
momentum in the body and in the spatial frame.

---

Previous: [Chapter 7: Pendulum and double pendulum](chapter07.md).
Next: [Chapter 9: The Euler-Poincaré equations](chapter09.md).
