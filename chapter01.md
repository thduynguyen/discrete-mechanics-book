---
numbering:
  enumerator: 1.%s
---
# Chapter 1: Hamilton's principle and the Lagrange-d'Alembert principle

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

Newton's second law, $F = ma$, is awkward for connected bodies such as a
robot arm. It needs every force between the links, and it is stated in
Cartesian coordinates, while a simulator wants joint angles and no link
forces. This chapter tells how Bernoulli, d'Alembert, Lagrange and Hamilton
removed both obstacles, and how the function $T - V$, kinetic minus
potential energy, came out of their work. It then states the result in
general form, the Lagrange-d'Alembert principle, and derives the
Euler-Lagrange equations, the conjugate momentum, Noether's theorem and the
energy balance from it. It assumes Newton's second law, partial derivatives
and integration by parts. A reader who knows Lagrangian mechanics can go to
[Chapter 2](chapter02.md).

## 1. Newton's second law and its two problems

*Newton's second law needs the constraint forces and Cartesian coordinates,
and a simulator of connected bodies wants neither.*

Newton's second law relates the force on a particle to its acceleration:

(chapter01-eq-fma)=
$$
F = m a, \qquad a = \ddot{x} .
$$

The position $x(t)$ of the particle is a function of time, a dot denotes a
time derivative, and $m$ is the mass. For a thrown ball the law is all that
is needed: the force is gravity, and the equation gives the motion.

Connected bodies are subject to forces of two kinds, constraint forces and
applied forces. A **constraint** is a restriction on where a body can be: a rod keeps a mass at a fixed distance
from a pivot, a hinge keeps two links joined, a table keeps a block from
sinking into it. A **constraint force** is the force that enforces the
restriction: the tension of the rod, the reaction of the hinge, the push of
the table. An **applied force** is every other force, such as gravity, a
spring or a motor. A formula gives an applied force in advance. No formula
gives a constraint force: it takes whatever value keeps the restriction
satisfied, which depends on the motion.

A pendulum shows the first problem, the constraint force
([](#fig-pendulum-forces)):

(chapter01-eq-pendulum-newton)=
$$
m \ddot{x} = -\tau\, \frac{x}{\ell}, \qquad
m \ddot{y} = -\tau\, \frac{y}{\ell} - m g, \qquad
x^2 + y^2 = \ell^2 .
$$

The mass $m$ hangs at position $(x, y)$ on a rod of length $\ell$ from a
pivot at the origin, with $y$ pointing up. Gravity is known. The rod pulls
the mass toward the pivot with a tension $\tau$ that is **NOT** known: it
is whatever keeps the mass at distance $\ell$. The tension is part of the
force $F$ in $F = ma$, and it has its place in
[](#chapter01-eq-pendulum-newton). The difficulty is that no formula gives
it in advance. Gravity is $m g$ whatever the motion is, while the tension
depends on the motion that is still to be found. Newton's law therefore
gives two equations for the three unknowns $x$, $y$ and $\tau$, and the
constraint is the third equation.

The unknown force can be handled in two ways. The first way keeps $\tau$
as an unknown and solves for it together with the motion. Differentiating
the constraint twice in time and inserting the two equations of motion
gives $\tau = m\, (\dot{x}^2 + \dot{y}^2 - g\, y) / \ell$. This way is
sound, and Part III of the book follows it. Its cost grows with the
system: a robot arm with seven joints has five unknown force components at
every hinge, and all of them must be solved at every instant. The second
way chooses a description of the system in which the unknown forces never
appear. The eighteenth century, which computed by hand, took the second
way, and this chapter follows it.

:::{figure} figures/PendulumForces.svg
:label: fig-pendulum-forces
:alt: A mass hangs on a rod from a pivot. A blue arrow marked gravity, known, points straight down from the mass. A red arrow marked tension, unknown, points from the mass along the rod toward the pivot. A dashed circle marks the positions that the rod allows.

The first problem. Newton's law needs both forces on the mass. Gravity is
known; the tension of the rod is whatever keeps the mass on the circle, and
must be solved for together with the motion.
:::

The same pendulum shows the second problem, the coordinates
([](#fig-pendulum-coordinates)). One number describes the pendulum, the
angle $\theta$ of the rod from the downward vertical. The Cartesian
coordinates follow from it:

(chapter01-eq-pendulum-angle)=
$$
x = \ell \sin\theta, \qquad y = -\ell \cos\theta .
$$

These satisfy the constraint $x^2 + y^2 = \ell^2$ for every value of
$\theta$.

The acceleration of the mass is not the second derivative of the angle:

(chapter01-eq-pendulum-acceleration)=
$$
\ddot{x} = \ell \cos\theta\, \ddot{\theta} - \ell \sin\theta\, \dot{\theta}^2,
\qquad
\ddot{y} = \ell \sin\theta\, \ddot{\theta} + \ell \cos\theta\, \dot{\theta}^2 .
$$

Both lines follow from differentiating [](#chapter01-eq-pendulum-angle)
twice in time with the chain rule. The terms with $\dot{\theta}^2$ are the
acceleration toward the pivot that every circular motion has, even at
constant angular velocity. This is the second problem. In $F = ma$, the
acceleration $a$ is the second derivative of the Cartesian coordinates. In
any other coordinates, $a$ contains additional terms in the velocities,
called centrifugal and Coriolis terms, and they must be worked out again
for every system. In polar coordinates $(r, \theta)$, for example, the
radial acceleration is $\ddot{r} - r \dot{\theta}^2$ and not $\ddot{r}$.

Inserting the acceleration into Newton's law gives one equation for the
angle:

(chapter01-eq-pendulum-theta)=
$$
m \ell^2\, \ddot{\theta} = -m g \ell \sin\theta .
$$

With [](#chapter01-eq-pendulum-angle) and
[](#chapter01-eq-pendulum-acceleration), the two equations of motion in
[](#chapter01-eq-pendulum-newton) read $m \ell\, (\cos\theta\,
\ddot{\theta} - \sin\theta\, \dot{\theta}^2) = -\tau \sin\theta$ and $m
\ell\, (\sin\theta\, \ddot{\theta} + \cos\theta\, \dot{\theta}^2) = \tau
\cos\theta - m g$. Multiply the first by $\cos\theta$, the second by
$\sin\theta$, and add. The terms with $\tau$ cancel, the terms with
$\dot{\theta}^2$ cancel, and $\cos^2\theta + \sin^2\theta = 1$ leaves $m
\ell\, \ddot{\theta} = -m g \sin\theta$. Multiplying by $\ell$ gives
[](#chapter01-eq-pendulum-theta).

The tension dropped out for a geometric reason. The vector $(\cos\theta,
\sin\theta)$ points along the circle, in the direction in which the mass
can move. Multiplying the two equations by its components and adding them
projects Newton's law onto that direction. The rod pulls at a right angle
to it, so the tension has no component there. Section 2 turns this
observation into a method.

:::{figure} figures/PendulumCoordinates.svg
:label: fig-pendulum-coordinates
:alt: Two drawings of the same pendulum. Left: the position of the mass as Cartesian coordinates x and y, with the note that x squared plus y squared must equal the rod length squared. Right: the position as one angle theta from the downward vertical, with the note that every angle is an allowed position.

The second problem. Newton's law is stated in the coordinates on the left,
which need a constraint. The natural description is the one on the right,
in which Newton's law has no simple form.
:::

The mathematicians of the eighteenth century looked for a method without
these two problems. Their goal was practical: equations of motion for
connected bodies, in coordinates of one's choice, without the constraint
forces. Sections 2 to 4 follow their solution in three steps. The function
$T - V$ appears at the end of the second step as a by-product; nobody set
out to find it.

## 2. Equilibrium and virtual work

*For bodies at rest, a test by small displacements removes the constraint
forces and works in any coordinates.*

The study of bodies at rest met the constraint-force problem first. That
branch of mechanics is called **statics**: it asks where a body can stay at
rest, which is where the forces on it balance, and it is older and simpler
than **dynamics**, the study of motion. A ball rests in a bowl
under two forces, gravity and the push of the bowl. The push of the bowl is
unknown, like the tension of the rod. The question of statics is where the
ball can rest.

**Work** measures what a force accomplishes over a displacement:

(chapter01-eq-work)=
$$
W = F \cdot \delta x .
$$

The dot product keeps the part of the force that points along the
displacement $\delta x$ and multiplies it by the distance moved. A force at
a right angle to the displacement does no work. Work is the quantity that
simple machines leave unchanged: a lever lets a small force lift a large
weight, and the small force must then move through a proportionally larger
distance. Work is also how a force changes energy: the work of the total
force on a moving particle equals the change of its kinetic energy
$\tfrac{1}{2} m \lVert \dot{x} \rVert^2$.[^work-energy]

[^work-energy]: In a short time $dt$ the particle moves by $\dot{x}\, dt$,
    so the work of the force is $F \cdot \dot{x}\, dt = m \ddot{x} \cdot
    \dot{x}\, dt$ by Newton's law. The product rule gives $\frac{d}{dt}
    (\dot{x} \cdot \dot{x}) = 2\, \ddot{x} \cdot \dot{x}$, so $m \ddot{x}
    \cdot \dot{x} = \frac{d}{dt} \big( \tfrac{1}{2} m\, \dot{x} \cdot
    \dot{x} \big)$. In one dimension with speed $v$, this reads
    $\frac{d}{dt} (\tfrac{1}{2} m v^2) = m v\, \dot{v}$.

Johann Bernoulli tested equilibrium by the work of the known forces alone:

(chapter01-eq-virtual-work)=
$$
F \cdot \delta x = 0
\qquad \text{for every small displacement } \delta x
\text{ that the constraints allow} .
$$

Here $F$ is the applied force, gravity for the ball, and $\delta x$ is a
small displacement along the bowl ([](#fig-ball-in-bowl)). A body is in
equilibrium exactly when the applied forces do no work on any allowed
displacement. On the slope of the bowl, gravity has a component along the
surface, the work is not zero, and the ball cannot rest. At the bottom,
gravity is at a right angle to the surface and the ball rests. The
displacement is called **virtual** because it is a test of the position and
not a motion in time.

:::{figure} figures/BallInBowl.svg
:label: fig-ball-in-bowl
:alt: Two drawings of a ball in a bowl. Each shows gravity pointing down in blue, the push of the bowl at a right angle to the surface in red, and an allowed displacement along the surface in green. On the slope, gravity has a component along the displacement. At the bottom, gravity is at a right angle to it.

The test of virtual work. The push of the bowl is at a right angle to
every allowed displacement $\delta x$, so it does no work and the test
ignores it. The ball rests where gravity does no work on $\delta x$
either.
:::

The test follows from the balance of forces. A body at rest has zero total
force: $F + N = 0$, where $N$ is the push of the bowl. Taking the dot
product with an allowed displacement gives $F \cdot \delta x + N \cdot
\delta x = 0$. The bowl is smooth, so $N$ is at a right angle to the
surface and $N \cdot \delta x = 0$, which leaves
[](#chapter01-eq-virtual-work). Conversely, a force $F$ that does no work
on any displacement along the surface is at a right angle to the surface,
and the bowl can balance it.

The test rests on one assumption, that the constraint forces do no work on
allowed displacements. A constraint with this property is called **ideal**. A
smooth surface, a rigid rod and a frictionless hinge are ideal: each exerts
a force only in the directions in which it blocks motion. Sliding friction
is **NOT** ideal, because it acts along the surface and does work. The
method still applies when friction is counted among the applied forces.
Part IV treats friction in contact.

Bernoulli stated the test as a principle, in a letter early in the
eighteenth century. It generalized what was known of levers and pulleys
since antiquity, and it was called the principle of virtual velocities; the
modern name is the principle of virtual work
[\[1\]](#ch01-lanczos1970). Lagrange later took it as the single
foundation of his mechanics.

Many applied forces derive from a potential energy, a function that gives
an energy to every position that a body could occupy. The **potential
energy** $V$ of a body at a position is the work that the force would do on
the body if the body moved from that position to a fixed reference
position. Take a mass $m$ at height $z$, with the floor as reference. On
the way down to the floor, gravity acts along the motion with the force
$m g$ over the distance $z$, so it does the work $m g z$, and $V(z) = m g
z$. The word potential says that this work has not been done yet: it is
work that the force can still do. When the mass falls, the force does the
work, and the work becomes kinetic energy. A spring of stiffness $k$
stretched by $x$ does the work $\tfrac{1}{2} k x^2$ on its way back to
rest, so $V(x) = \tfrac{1}{2} k x^2$.

The force is minus the rate of change of the potential energy with
position. Each bit of work that the force does uses up the same amount of
potential energy: $F\, \delta z = -\delta V$ for a small displacement
$\delta z$. Dividing by $\delta z$ gives $F = -dV/dz$. For gravity,
$dV/dz = m g$ and the force is $-m g$; for the spring, the force is $-k x$.
The potential energy is a function of position: it assigns one number to
every position, as a map assigns an altitude to every point of a terrain.
Physicists call such a function a scalar field, and picture it as an
energy landscape. The derivative $dV/dz$ is the slope of that landscape,
and the force points down the slope.

In three dimensions, the derivative becomes the gradient:

(chapter01-eq-potential)=
$$
F = -\nabla V(x), \qquad
\nabla V = \left( \frac{\partial V}{\partial x^1},
 \frac{\partial V}{\partial x^2}, \frac{\partial V}{\partial x^3} \right) .
$$

The potential energy $V(x)$ is now a scalar field over the three
coordinates of the position. The **gradient** $\nabla V$ is the vector of
its partial derivatives. It points in the direction in which $V$ increases
fastest, the uphill direction of the terrain
([](#fig-potential-landscape)). The minus sign
states that the force pushes toward lower potential energy: a ball on a
slope is pushed downhill. A force of this form is called **conservative**.
Gravity, springs and electrostatic forces are conservative. Motor torques and friction are
not, and Section 5 adds them separately.

:::{figure} figures/PotentialLandscape.svg
:label: fig-potential-landscape
:alt: Left: a curve of potential energy against position with two valleys and a hill. Arrows show the force pointing downhill, longer where the curve is steeper and absent at the bottoms of the valleys and at the top of the hill. Right: closed level lines of a potential energy in the plane, with force arrows crossing the lines toward the lowest point.

A potential energy and its force. Left: in one dimension, the force is
minus the slope of $V(x)$. It points downhill, grows with the steepness,
and vanishes where the curve is flat. Right: in two dimensions, the lines
join positions of equal potential energy, and the force $-\nabla V$
crosses them at a right angle toward lower $V$.
:::

For such forces, the test of virtual work is a test of the potential
energy:

(chapter01-eq-statics)=
$$
\delta V = \nabla V(x) \cdot \delta x = 0
\qquad \text{for every allowed displacement } \delta x .
$$

The quantity $\delta V$ is the change of $V$, to first order, when the
body is displaced by $\delta x$. It equals minus the work
[](#chapter01-eq-work) of the force $F = -\nabla V$. The ball rests at the bottom of the bowl: a
small displacement along the bowl leaves its height, and so its potential
energy, unchanged to first order. A point where a function does not change
to first order is called a **stationary point** of the function.

The test solves both problems of Section 1 for bodies at rest. The
constraint force never appears. The test also works in any coordinates: the
position of the ball can be given by an angle along the bowl, and the test
is still that the derivative of $V$ with respect to the angle is zero. One
scalar function, $V$, holds everything that the test needs. Sections 3 and
4 carry this from rest to motion.

## 3. Lagrange's equations

*D'Alembert and Lagrange extended the test from rest to motion, and the
kinetic and potential energies appeared in the resulting equations.*

D'Alembert carried the test of virtual work from rest to motion in 1743:

(chapter01-eq-dalembert)=
$$
\sum_{i} \big( F_i - m_i \ddot{x}_i \big) \cdot \delta x_i = 0
\qquad \text{for every displacement that the constraints allow} .
$$

The sum runs over the particles of the system, and $F_i$ is the applied
force on particle $i$, without constraint forces. D'Alembert's idea was to
treat $-m_i \ddot{x}_i$ as one more force. Newton's law $F = ma$ then reads
"the total force is zero", so a moving system passes the equilibrium test
at every instant.

The principle follows from Newton's law and the assumption of ideal
constraints. Newton's law for particle $i$ contains both kinds of force:
$F_i + N_i - m_i \ddot{x}_i = 0$, where $N_i$ is the constraint force on
the particle. The left-hand side is zero, so its dot product with any
displacement is zero, and so is the sum over the particles: $\sum_i (F_i +
N_i - m_i \ddot{x}_i) \cdot \delta x_i = 0$. For a particle without
constraints, that is the whole argument, and the displacement is arbitrary.
With constraints, the bracket of [](#chapter01-eq-dalembert) is **NOT**
zero: it equals $-N_i$. The sum vanishes because ideal constraint forces do
no work in total on an allowed displacement, $\sum_i N_i \cdot \delta x_i
= 0$. That removes $N_i$ and leaves [](#chapter01-eq-dalembert). The
restriction to allowed displacements is therefore the content of the
principle: it is what makes the unknown forces drop out.

Lagrange described the allowed displacements by coordinates of his own
choice. His *Mécanique analytique* of 1788 [\[2\]](#ch01-lagrange1788)
writes the positions as functions $x_i(q)$ of coordinates $q = (q^1, \dots,
q^n)$ that satisfy the constraints for every value of $q$: the two angles
of a double pendulum, for example. An allowed displacement is $\delta x_i =
\sum_j \frac{\partial x_i}{\partial q^j}\, \delta q^j$, with arbitrary
$\delta q^j$. Equation [](#chapter01-eq-dalembert) then splits into one
equation per coordinate: $\sum_i (F_i - m_i \ddot{x}_i) \cdot
\frac{\partial x_i}{\partial q^j} = 0$.

The acceleration terms of these equations follow from the kinetic energy
alone:

(chapter01-eq-identity)=
$$
\sum_i m_i \ddot{x}_i \cdot \frac{\partial x_i}{\partial q^j}
 = \frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
 - \frac{\partial T}{\partial q^j},
\qquad T = \sum_i \tfrac{1}{2} m_i \lVert \dot{x}_i \rVert^2 .
$$

Here $T$ is the **kinetic energy**, written as a function of $q$ and $\dot{q}$
through $\dot{x}_i = \sum_k \frac{\partial x_i}{\partial q^k}\, \dot{q}^k$.
This identity is the reason the kinetic energy enters mechanics as a tool.
Mass times acceleration is laborious to write in curved coordinates,
because the centrifugal and Coriolis terms must be found one by one. The
identity replaces that labour by a recipe: write one scalar, $T$, and
differentiate it.

:::{dropdown} Proof of the identity
The velocity $\dot{x}_i = \sum_k \frac{\partial x_i}{\partial q^k}\,
\dot{q}^k$ is linear in $\dot{q}$, so $\frac{\partial \dot{x}_i}{\partial
\dot{q}^j} = \frac{\partial x_i}{\partial q^j}$. The order of the
derivatives with respect to $t$ and $q^j$ can be exchanged, so
$\frac{d}{dt} \frac{\partial x_i}{\partial q^j} =
\frac{\partial \dot{x}_i}{\partial q^j}$. The derivatives of $T$ are
therefore

$$
\frac{\partial T}{\partial \dot{q}^j}
 = \sum_i m_i \dot{x}_i \cdot \frac{\partial x_i}{\partial q^j}, \qquad
\frac{\partial T}{\partial q^j}
 = \sum_i m_i \dot{x}_i \cdot \frac{\partial \dot{x}_i}{\partial q^j} .
$$

The product rule applied to the first expression gives

$$
\frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
 = \sum_i m_i \ddot{x}_i \cdot \frac{\partial x_i}{\partial q^j}
 + \sum_i m_i \dot{x}_i \cdot \frac{\partial \dot{x}_i}{\partial q^j} ,
$$

and the last sum is $\frac{\partial T}{\partial q^j}$.
:::

The force terms form the generalized force, one number for each
coordinate:

(chapter01-eq-general-lagrange)=
$$
\frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
 - \frac{\partial T}{\partial q^j} = Q_j, \qquad
Q_j = \sum_i F_i \cdot \frac{\partial x_i}{\partial q^j} .
$$

This is the form of Lagrange's equations that holds for every applied
force; it is d'Alembert's principle [](#chapter01-eq-dalembert) in the
coordinates $q$. The **generalized force** $Q_j$ is the work of the
applied forces per unit change of the coordinate $q^j$. For a joint angle,
it is the torque about the joint.

The generalized force splits into a conservative part and a
non-conservative part, as the applied forces do:

(chapter01-eq-split)=
$$
F_i = -\frac{\partial V}{\partial x_i} + F_i^{\mathrm{nc}}
\quad \Longrightarrow \quad
Q_j = -\frac{\partial V}{\partial q^j} + f_j, \qquad
f_j = \sum_i F_i^{\mathrm{nc}} \cdot \frac{\partial x_i}{\partial q^j} .
$$

The conservative forces are those that have a potential energy $V$, such
as gravity and springs. By the chain rule, their generalized force is
$-\frac{\partial V}{\partial q^j}$, with $V$ written as a function of $q$.
A **non-conservative** force $F_i^{\mathrm{nc}}$ has no potential energy.
A motor torque has none, because a controller sets its value. Friction and
damping have none, because the work they do depends on the route taken.
Their generalized force $f_j$ stays as it is: for a joint angle, it is the
motor torque minus the friction torque at that joint.

Together, these results are Lagrange's equations of motion:

(chapter01-eq-lagrange1788)=
$$
\frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
 - \frac{\partial T}{\partial q^j} = -\frac{\partial V}{\partial q^j} + f_j,
\qquad j = 1, \dots, n .
$$

The equations contain two scalar functions, the non-conservative forces
and no constraint force. The pendulum of Section 1, with the angle
$\theta$ as its coordinate, has $T = \tfrac{1}{2} m \ell^2
\dot{\theta}^2$ and $V = -m g \ell \cos\theta$. Without a motor or
friction, $f = 0$ and [](#chapter01-eq-lagrange1788) gives $m \ell^2
\ddot{\theta} = -m g \ell \sin\theta$. This is
[](#chapter01-eq-pendulum-theta). Section 1 needed the accelerations
[](#chapter01-eq-pendulum-acceleration) and a projection to obtain it;
here two derivatives of $T$ and one of $V$ suffice, and $\tau$ was never
written down. A motor that applies a torque $u$ at the pivot adds $f = u$
to the right-hand side.

One function replaces the two:

(chapter01-eq-lagrangian)=
$$
L(q, \dot{q}) = T(q, \dot{q}) - V(q) .
$$

This equation is a definition. It names the difference of the kinetic and
the potential energy $L$.

In terms of $L$, Lagrange's equations of motion take a shorter form:

(chapter01-eq-lagrange)=
$$
\frac{d}{dt} \frac{\partial L}{\partial \dot{q}^j}
 - \frac{\partial L}{\partial q^j} = f_j, \qquad j = 1, \dots, n .
$$

These are the conditions that a motion $q(t)$ must satisfy. The potential
energy $V$ does not depend on the velocity, so the derivative with respect
to $\dot{q}^j$ sees only $T$, and the derivative with respect to $q^j$
sees $T$ and $-V$. Equation [](#chapter01-eq-lagrange) is therefore
[](#chapter01-eq-lagrange1788) with the term of $V$ moved to the left. The
conservative forces are inside $L$, and the non-conservative forces remain
on the right. When every applied force is conservative, the right-hand
side is zero. The minus sign of $T - V$ is the minus sign of $F = -\nabla
V$. Lagrange wrote $T$ and $V$ separately; his successors merged them, and
the function $L$ now carries his name.

The manipulator equation of robotics is [](#chapter01-eq-lagrange) for a
robot arm. Its kinetic energy is $T = \tfrac{1}{2}\, \dot{q}^\top M(q)\,
\dot{q}$ with a mass matrix $M(q)$, and working out the left-hand side
gives $M(q)\, \ddot{q} + C(q, \dot{q})\, \dot{q} + \nabla V(q) = f$. The
right-hand side $f$ collects the motor torques and the joint friction.
Section 4 of [Chapter 3](chapter03.md) carries out the computation.

The three gains of this section follow from one decision, to replace the
vector equation $F = ma$ by a statement about work. First, the constraint
forces drop out because a constraint force points only in directions that
the constraint blocks, and the test uses only the directions that it
allows. Multiplying by an allowed displacement is a projection onto the
directions in which the system can move, one for each coordinate $q^j$.
Second, the coordinates become free because work is a scalar. The
components of a vector change with the coordinates; the value of a scalar
does not, and the chain rule carries $\delta x$ to $\delta q$. Third, the
energies appear because both are defined through work. The potential
energy is the work that the applied force can do, and the kinetic energy
is what the work of a force turns into. A statement about work is
therefore a statement about $T$ and $V$.

Lagrange's equations solve the two problems of Section 1. Most simulators
start from them. One problem remains, and it appears when a computer
solves the equations.

### Lagrange's equations on a computer

*Two discretizations of Lagrange's equations that differ in one line
behave differently over many steps, and the equations do not say why.*

On a computer, the solution of Lagrange's equations can only be
approximated. On paper, the equations solve both problems of Newton's law.
A computer cannot follow a continuous motion: it advances the system by
finite time steps, and replaces the derivatives in the equations by
differences over a step.

The simplest discretization replaces each derivative by a difference over
one time step $h$:

(chapter01-eq-explicit-euler)=
$$
\theta_{k+1} = \theta_k + h\, \omega_k, \qquad
\omega_{k+1} = \omega_k - h\, \frac{g}{\ell} \sin\theta_k .
$$

The equations are those of the pendulum, [](#chapter01-eq-pendulum-theta),
written as two equations of first order: $\dot{\theta} = \omega$ for the
angle and $\dot{\omega} = -(g/\ell) \sin\theta$ for the angular velocity
$\omega$. The index $k$ counts the time steps, so $\theta_k$ is the angle
at time $k h$. Each line computes a new value from the old values and the
rate of change at the old values. This is the **explicit Euler method**.

A second method changes one line, the update of the angle:

(chapter01-eq-semi-implicit-euler)=
$$
\omega_{k+1} = \omega_k - h\, \frac{g}{\ell} \sin\theta_k, \qquad
\theta_{k+1} = \theta_k + h\, \omega_{k+1} .
$$

The velocity is updated first, and the angle then moves with the new
velocity $\omega_{k+1}$ in place of the old velocity $\omega_k$. This is
the **semi-implicit Euler method**. Both methods cost the same, and both
approximate the same equations with an error per step of the same order.

Over many steps, the two methods behave differently
([](#fig-two-euler-methods)). A frictionless pendulum released at rest at
1 radian must swing back to 1 radian forever. With $h = 0.01$ seconds and
2,000 steps, the swing under the explicit Euler method grows from 1 radian
to 2.22 radians, and its energy increases at every step. Under the
semi-implicit Euler method the swing is still 1.000 radian at the end. The
companion notebook [chapter01_examples.ipynb](chapter01_examples.ipynb)
runs both methods and asserts these numbers.

:::{figure} figures/TwoEulerMethods.svg
:label: fig-two-euler-methods
:alt: Two oscillating curves of the angle of a pendulum against time over 20 seconds. The curve of the explicit Euler method grows from a swing of 1 radian to more than 2 radians. The curve of the semi-implicit Euler method keeps a swing of 1 radian.

The same pendulum, the same time step, and two discretizations of the same
equation that differ in one line. The explicit Euler method adds energy at
every step. The semi-implicit Euler method does not.
:::

Lagrange's equations do not explain the difference. Both methods are
legitimate approximations of the same differential equation, and nothing
in that equation marks one of them as the better. The semi-implicit method
was found by experience. It is now standard in physics simulation, and
MuJoCo offers it among its integrators [\[3\]](#ch01-mujoco). Experience
runs out for methods of higher order, for rotations, for joints and for
contact, the subjects of Parts II to IV. A simulator needs a rule that
tells in advance which discretizations keep the energy. Section 4 states
the principle that supplies the rule.

## 4. Hamilton's principle

*Hamilton's principle selects the true motion as the path that makes one
number, the action, stationary.*

The open problem of Section 3 calls for a statement about the motion as a
whole. The two Euler methods are equally accurate in every single step,
and they differ in what accumulates over many steps. Lagrange's equations
hold at one instant and are silent about accumulation. Hamilton's
principle assigns one number to a whole motion and selects the true motion
by that number. This section states the principle and derives it from
d'Alembert's principle. Its subsection "From the action to an integrator"
then obtains the semi-implicit Euler method from the principle.

Hamilton's idea came from optics. He did not have computation in mind.
In the seventeenth century, Fermat explained the bending of a light ray at
the surface of water by one rule: between two points, light takes the path
of least travel time. In the 1740s, Maupertuis and Euler proposed a rule of
the same kind for moving bodies. Hamilton worked on optics first, where he
described all the rays of an instrument by one function of their end
points. He then saw that mechanics has the same mathematical form, and
carried his method over [\[1\]](#ch01-lanczos1970). His aim was one
function from which every motion of a system follows. The use of his
principle to construct integrators dates from the late twentieth century.

Hamilton published the principle for mechanics in 1834. His result
concerns systems whose applied forces are all conservative, $f = 0$;
Section 5 adds the others.

The action is the integral of the Lagrangian over the motion:

(chapter01-eq-tminusv)=
$$
S = \int_0^T L\, dt, \qquad L = T - V .
$$

The **action** $S$ is the integral over time of the function $L = T - V$
of [](#chapter01-eq-lagrangian), which is called the **Lagrangian**. Every
conceivable path of the system between a given start and a given end has
an action: one number for the whole path [\[1\]](#ch01-lanczos1970).

The name action is historical and has no everyday meaning. Maupertuis gave
the name to the quantity that, in his view, nature spends as sparingly as
possible in any change, and the name passed to Hamilton's integral. The
action has the units of energy times time. It is not a property of the
state of a system at one instant, as energy and momentum are. It belongs
to a whole path: the difference $T - V$, accumulated over the duration of
the motion.

Hamilton's principle states that the true motion makes the action
stationary:

(chapter01-eq-hamilton)=
$$
\delta S = 0 \qquad \text{for every variation } \delta x(t)
\text{ with } \delta x(0) = \delta x(T) = 0 .
$$

A **variation** $\delta x(t)$ is a small change of the path at every time
that keeps its two ends in place. The symbol $\delta S$ denotes the
resulting change of the action, to first order: the action of the path
$x(t) + \delta x(t)$ minus the action of the path $x(t)$. The action $S$
is a number and contains no $\delta x$; its change $\delta S$ does. The
test is the one of Section 2, applied to a path. The ball rests at the
position where the potential energy is stationary, $\delta V = 0$. The
system moves along the path for which the action is stationary, $\delta S
= 0$.

For one particle, the change of the action follows by expanding the action
of the varied path:

(chapter01-eq-delta-s-expand)=
$$
S[x + \delta x]
 = \int_0^T \Big( \tfrac{1}{2} m \lVert \dot{x} + \delta \dot{x} \rVert^2
   - V(x + \delta x) \Big)\, dt
 = S[x] + \underbrace{\int_0^T \big( m \dot{x} \cdot \delta \dot{x}
   - \nabla V \cdot \delta x \big)\, dt}_{\delta S} + \dots
$$

The notation $S[x]$ means the action [](#chapter01-eq-tminusv) of the path
$x(t)$, with $T = \tfrac{1}{2} m \lVert \dot{x} \rVert^2$. The varied path
has the position $x + \delta x$ and the velocity $\dot{x} + \delta
\dot{x}$, where $\delta \dot{x}$ is the time derivative of $\delta x$. The
square expands to $\lVert \dot{x} \rVert^2 + 2\, \dot{x} \cdot \delta
\dot{x} + \lVert \delta \dot{x} \rVert^2$, and the potential energy to
$V(x) + \nabla V \cdot \delta x + \dots$, by the definition of the
gradient. The terms without $\delta x$ add up to $S[x]$. The terms with
one factor of $\delta x$ or $\delta \dot{x}$ are $\delta S$. The dots
stand for terms with two or more such factors, which are negligible for a
small variation.

The change of the action is d'Alembert's expression, added up over time:

(chapter01-eq-delta-s)=
$$
\delta S
 = \int_0^T \big( m \dot{x} \cdot \delta \dot{x} - \nabla V \cdot \delta x \big)\, dt
 = \int_0^T \big( -m \ddot{x} - \nabla V \big) \cdot \delta x\, dt
 = \int_0^T \big( F - m \ddot{x} \big) \cdot \delta x\, dt .
$$

The first expression is $\delta S$ from [](#chapter01-eq-delta-s-expand).
The second follows by integration by parts. The product rule gives $m
\dot{x} \cdot \delta \dot{x} = \frac{d}{dt} \big( m \dot{x} \cdot \delta x
\big) - m \ddot{x} \cdot \delta x$, and the integral of the first term is
$m \dot{x} \cdot \delta x$ at the end minus its value at the start, which
is zero because $\delta x$ is zero at both ends. The third uses $F =
-\nabla V$. The integrand $(F - m \ddot{x}) \cdot \delta x$ is the
left-hand side of d'Alembert's principle [](#chapter01-eq-dalembert) at
one instant.

The true motion makes the action stationary because it passes d'Alembert's
test at every instant. If $(F - m \ddot{x}) \cdot \delta x = 0$ at every
time, the integral in [](#chapter01-eq-delta-s) vanishes and $\delta S =
0$. Conversely, if $F - m \ddot{x}$ were nonzero at some time, a variation
concentrated near that time would make $\delta S$ nonzero. Hamilton's
principle [](#chapter01-eq-hamilton) is therefore the same statement as
Newton's law at every instant, and it holds for no other reason.

A computed example shows the stationarity
([](#fig-stationary-action)). A pendulum is released at 1 radian and
followed for one second. Each varied path adds to the true motion a bump
of size $\varepsilon$ that vanishes at both ends. The action of the true
motion is 9.959. A bump of size 0.1 changes it by 0.003, and a bump of
size 0.01 by 0.00003: a variation ten times smaller changes the action a
hundred times less. The change is of second order, so the curve of the
action against $\varepsilon$ is flat at the true motion. The companion
notebook asserts these numbers.

:::{figure} figures/StationaryAction.svg
:label: fig-stationary-action
:alt: Left: the true motion of a pendulum over one second as a solid curve, with four dashed varied paths that share its two ends. Right: the action of each path plotted against the size of the variation, a curve whose lowest point, at zero, is flat.

Hamilton's principle on a pendulum. Left: the true motion and four varied
paths between the same two ends. Right: the action of each path. The curve
is flat at the true motion, so a small variation does not change the
action to first order.
:::

Hamilton's principle is therefore equivalent to Lagrange's equations
without non-conservative forces. A path makes the action stationary
exactly when it satisfies [](#chapter01-eq-lagrange) with $f = 0$. The principle is not a new law of nature and
says nothing new about the motion. It says the same thing in the form that
a simulator can approximate as a whole, one number. A dropdown in Section 6 repeats the
step of [](#chapter01-eq-delta-s) for any Lagrangian and any coordinates.

Within classical mechanics, the principle has no deeper cause than
Newton's law. Relativity and quantum mechanics give one. The two dropdowns
contain their arguments, which the rest of the book does not use.

:::{dropdown} Why the action is stationary: the explanation of quantum mechanics
In Feynman's formulation of quantum mechanics
[\[4\]](#ch01-feynman1964), a particle that goes from one point to another
does not follow one path. Every conceivable path contributes. Each path
contributes a complex number of unit length, an arrow in the plane, whose
angle is the action of the path divided by Planck's constant, $S / \hbar$.
The probability of arrival follows from the sum of the arrows.

Away from the stationary path, neighbouring paths have different actions,
so their arrows point in all directions and cancel. Near the stationary
path, the action does not change to first order, so neighbouring arrows
point the same way and add. For an everyday object the action is enormous
compared with $\hbar$, the cancellation is almost complete, and only the
paths next to the stationary one survive. That path is the classical
trajectory.

The argument explains two features of the classical principle. The path is
stationary and need not be a minimum, because arrows align wherever the
action is flat to first order. The particle does not need to know the
right path in advance, because no path is selected: the others cancel.

The integrand $T - V$ is the rate at which the wave of the particle
accumulates phase. A particle of momentum $p$ and energy $E$ is a wave
whose phase advances by $(p \cdot dx - E\, dt) / \hbar$. With $dx = v\,
dt$, $p = m v$ and $E = T + V$,

$$
p \cdot v - E = m v^2 - (T + V) = 2T - T - V = T - V .
$$
:::

:::{dropdown} Why kinetic minus potential: the explanation of relativity
In relativity, the quantity that belongs to a path is its proper time
$\tau$, the time that a clock carried along the path records. The action
of a free particle is $-m c^2$ times the proper time
[\[5\]](#ch01-landau1975), where $c$ is the speed of light.

Two effects change the rate of a clock. Motion slows it by the fraction
$v^2 / 2c^2$. Height in a gravitational field speeds it up by the fraction
$\Phi / c^2$, where $\Phi$ is the gravitational potential energy per unit
mass. For low speeds and weak gravity, the two effects add:

$$
-m c^2\, d\tau \approx \big( -m c^2 + \tfrac{1}{2} m v^2 - m \Phi \big)\, dt
 = \big( -m c^2 + T - V \big)\, dt .
$$

The constant $-m c^2$ does not affect which path is stationary. The
integral of $T - V$ is therefore the proper time of the path, up to a
constant and a negative factor. A body in free fall follows the path on
which its own clock records the most time. The minus sign between $T$ and
$V$ states that speed and height change the rate of the clock in opposite
directions.

The argument covers gravity. Other forces enter the relativistic action in
other ways. Both explanations reduce classical mechanics to a deeper
theory; neither derives it from nothing.
:::

Hamilton's principle keeps the two gains of Lagrange's equations. The
action is a scalar, so it has the same value in every coordinate system,
and the principle can be written in joint angles directly. An ideal
constraint force does no work on a variation that the constraints allow,
so it does not appear.

### From the action to an integrator

*Replacing the integral by a sum and taking the stationary point of the
sum yields the semi-implicit Euler method.*

A simulator approximates the action of the pendulum by a sum over the time
steps:

(chapter01-eq-discrete-action)=
$$
S \approx S_d = \sum_{k=0}^{N-1} h \left[ \tfrac{1}{2} m \ell^2
 \left( \frac{\theta_{k+1} - \theta_k}{h} \right)^2
 + m g \ell \cos\theta_k \right] .
$$

The angles $\theta_0, \dots, \theta_N$ at the times $0, h, \dots, N h$
replace the path. Each term is the time step $h$ times the Lagrangian of
the pendulum, $L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell
\cos\theta$, with the angle taken at the start of the step and the velocity
replaced by the difference quotient $\omega_{k+1} = (\theta_{k+1} -
\theta_k) / h$.

The sum is stationary when its derivative with respect to every inner
angle vanishes:

(chapter01-eq-discrete-stationary)=
$$
\frac{\partial S_d}{\partial \theta_k}
 = m \ell^2 \big( \omega_k - \omega_{k+1} \big) - h\, m g \ell \sin\theta_k
 = 0, \qquad k = 1, \dots, N - 1 .
$$

This condition is Hamilton's principle for the sum: the inner angles vary,
and the two ends $\theta_0$ and $\theta_N$ stay in place. The angle
$\theta_k$ appears in two terms of the sum, the step that ends at
$\theta_k$ and the step that starts there, and each contributes one
velocity. Solving for the new velocity gives $\omega_{k+1} = \omega_k - h\,
\frac{g}{\ell} \sin\theta_k$, and the definition of $\omega_{k+1}$ gives
$\theta_{k+1} = \theta_k + h\, \omega_{k+1}$. These two lines are the
semi-implicit Euler method [](#chapter01-eq-semi-implicit-euler). The order
of its two updates, which experience had found, follows here from one
choice, the sum [](#chapter01-eq-discrete-action).
[Chapter 2](chapter02.md) carries out the same construction for any
Lagrangian and proves that its result conserves momentum and keeps the
energy error bounded. The explicit Euler method is not the stationarity
condition of any such sum, which accounts for its drift.
[Chapter 4](chapter04.md) obtains other integrators from other sums.

### The limit of Hamilton's principle: non-conservative forces

*The action contains only the applied forces that have a potential, so
Hamilton's principle leaves out motor torques and friction.*

Applied forces are of two kinds, conservative and non-conservative.
Hamilton's principle covers only the first kind. A conservative force,
such as gravity or the force of a spring, has a potential energy, and the
action contains it through $V$. A non-conservative force has no potential
energy. A motor torque has none: its value is set by a controller and not
by the position. Friction and damping have none: the work they do depends
on the route taken and is lost as heat. A robot has all three. These
forces are absent from $\delta S$, so $\delta S = 0$ describes a robot
with its motors off and its joints without friction. Lagrange's equations
[](#chapter01-eq-lagrange) do contain these forces, as their right-hand
side $f$. Section 5 gives the principle the same term.

## 5. The Lagrange-d'Alembert principle

*The work of the non-conservative forces on the variation, added to
$\delta S$, completes the principle.*

The principle that a robot simulator discretizes must contain the motor
torques and the friction. Hamilton's principle lacks them, and a force
without a potential cannot be put inside the action. The remedy is to go
back one step, to the formula [](#chapter01-eq-delta-s) that produced
$\delta S$ from d'Alembert's principle, and to carry the non-conservative
force through it.

A force without a potential keeps the place that d'Alembert's principle
gave it:

(chapter01-eq-with-force)=
$$
\int_0^T \big( F + F^{\mathrm{nc}} - m \ddot{x} \big) \cdot \delta x\, dt
 = \delta S + \int_0^T F^{\mathrm{nc}} \cdot \delta x\, dt = 0 .
$$

Here the applied force on the particle is split as in
[](#chapter01-eq-split), into the conservative part $F = -\nabla V$ and
the non-conservative part $F^{\mathrm{nc}}$. D'Alembert's test contains
both. By [](#chapter01-eq-delta-s), the terms with $F$ and $m \ddot{x}$
add up to $\delta S$. The term with $F^{\mathrm{nc}}$ cannot be absorbed
into the action, so it remains as it was: the work of $F^{\mathrm{nc}}$ on
the variation, added up over time.

The same work, written in the coordinates $q$, contains the generalized
force:

(chapter01-eq-work-in-q)=
$$
F^{\mathrm{nc}} \cdot \delta x
 = F^{\mathrm{nc}} \cdot \sum_j \frac{\partial x}{\partial q^j}\, \delta q^j
 = \sum_j f_j\, \delta q^j = f \cdot \delta q .
$$

A variation $\delta q$ of the coordinates displaces the particle by
$\delta x = \sum_j \frac{\partial x}{\partial q^j}\, \delta q^j$, which is
the chain rule. Inserting this displacement and collecting the factor of
each $\delta q^j$ gives $f_j = F^{\mathrm{nc}} \cdot
\frac{\partial x}{\partial q^j}$, the generalized force of
[](#chapter01-eq-split). Work is a scalar, so $F^{\mathrm{nc}} \cdot
\delta x$ and $f \cdot \delta q$ are the same number in two sets of
coordinates. For several particles, both sides are summed over the
particles.

The action is likewise the same number in any coordinates:

(chapter01-eq-action)=
$$
S[q] = \int_0^T L\big(q(t), \dot{q}(t)\big)\, dt .
$$

The **configuration** $q \in \mathbb{R}^n$ lists the coordinates that fix
the position of every part of the system, such as the joint angles of a
robot arm. A path $q(t)$ gives the configuration at each time $t \in [0,
T]$. The Lagrangian $L(q, \dot{q})$ is the kinetic energy minus the
potential energy, written in these coordinates. For the pendulum of
Section 1, $L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell
\cos\theta$. A variation is a function $\delta q(t)$ with $\delta q(0) =
\delta q(T) = 0$, and $\delta S$ is the change of $S[q]$ to first order
when the path changes from $q$ to $q + \delta q$.

With [](#chapter01-eq-work-in-q) and [](#chapter01-eq-action), equation
[](#chapter01-eq-with-force) becomes the Lagrange-d'Alembert principle:

(chapter01-eq-principle)=
$$
\delta S[q] + \int_0^T f\big(q(t), \dot{q}(t), t\big) \cdot \delta q(t)\, dt
= 0 \qquad \text{for every variation } \delta q .
$$

The force $f$ is the generalized force of the non-conservative forces:
$f \cdot \delta q$ is the work that they do when the configuration changes
by $\delta q$. For a joint angle, the component of $f$ is the torque at
that joint. The work $f \cdot \delta q$ is called virtual work, because $\delta
q$ is a comparison between two paths and not a displacement in time.
Motors, damping and friction enter through $f$; forces that have a
potential enter through $L$. Marsden and Ratiu [\[6\]](#ch01-marsden1999)
give the principle on a general configuration manifold.

Hamilton's principle is the case without such forces, $\delta S = 0$. A
path that satisfies it is a stationary point of the action. It is **NOT** a
minimum in general, and the name "principle of least action" describes only
short paths.

The principle is equivalent to Lagrange's equations with forces, written
here for all coordinates at once:

(chapter01-eq-el)=
$$
\frac{d}{dt} \frac{\partial L}{\partial \dot{q}}
 - \frac{\partial L}{\partial q} = f .
$$

This is [](#chapter01-eq-lagrange) in vector notation, a system of $n$
differential equations of second order for the $n$ coordinates. The
equations are called the forced **Euler-Lagrange equations**. They are
Lagrange's equations under a second name. Euler found the same equations
earlier, as the condition for any integral of the form $\int L\, dt$ to
be stationary, and the double name is used when the equations are obtained
that way, from an action. The word forced marks the right-hand side $f$.
Section 3
derived them from d'Alembert's principle at one instant, and the principle
[](#chapter01-eq-principle) is d'Alembert's principle added up over time,
so the two say the same thing. A dropdown in Section 6 confirms it by computing $\delta
S$ in the coordinates $q$. For the pendulum with a motor torque $f$, the
equations read $m \ell^2 \ddot{\theta} + m g \ell \sin\theta = f$.

The Euler-Lagrange equations have the same form in every coordinate system.
Let $q = \varphi(r)$ express the coordinates $q$ in new coordinates $r$. The
Lagrangian in the new coordinates is $\tilde{L}(r, \dot{r}) =
L\big(\varphi(r), D\varphi(r)\, \dot{r}\big)$, and the force is $\tilde{f} =
D\varphi(r)^\top f$, which preserves the virtual work. The action and the
virtual work of a path do not depend on the coordinates that describe the
path. The principle therefore holds in the coordinates $r$ exactly when it
holds in the coordinates $q$, and $r(t)$ satisfies [](#chapter01-eq-el) with
$\tilde{L}$ and $\tilde{f}$. A program can accept any Lagrangian for this
reason: the derivation of the equations of motion does not depend on what
the coordinates mean. Goldstein, Poole and Safko
[\[7\]](#ch01-goldstein2002) verify the invariance by direct computation.

The Lagrange-d'Alembert principle closes the gap that Hamilton's principle
left. Its equations of motion [](#chapter01-eq-el) contain every applied
force, so the principle describes a robot with motors and friction. A
simulator treats its two terms in the same way. It replaces the action by
a sum, as in [](#chapter01-eq-discrete-action), and the integral of the
virtual work by a second sum, and it requires the total to vanish for
every variation of the inner configurations. The motor torque then enters
the update of [](#chapter01-eq-discrete-stationary) as one more term.
[Chapter 2](chapter02.md) states this discrete principle, and it is the
general formulation of Part I.

## 6. Conservation of momentum and energy

*The laws that govern momentum and energy follow from the action, by steps
that a discrete action can repeat.*

A simulator should conserve what the real system conserves. The explicit
Euler method of Section 3 failed this test: it gave energy to a pendulum
that has no motor. A simulated robot that floats in space fails it when
the robot starts to drift or to spin although nothing pushes it.

A real system conserves two quantities, its momentum and its energy, each
under a condition:

| Quantity | What it is | Conserved when | Why |
|---|---|---|---|
| Momentum | mass times velocity, $p = m \dot{x}$ | no force acts along the direction considered | a force is the only thing that changes momentum, $\dot{p} = F^{\mathrm{total}}$ |
| Energy | kinetic plus potential energy, $E = T + V$ | no non-conservative force acts | a conservative force only moves energy between $T$ and $V$ |

When its condition fails, each quantity changes by exactly what the forces
deliver. The momentum changes by the force times the time, and the energy
by the work of the motors and of friction. A simulator should keep both
laws: momentum and energy may change only by what the forces deliver. The
explicit Euler method broke the second row, and a floating robot that
starts to spin breaks the first. The next three paragraphs ground the
table for one particle, where both rows follow from Newton's law in two
lines.

The momentum of a particle is its mass times its velocity, the quantity
that a force changes:

(chapter01-eq-particle-momentum)=
$$
p = m \dot{x}, \qquad \dot{p} = F^{\mathrm{total}} .
$$

The **momentum** is a name for the product of mass and velocity, chosen
because Newton's law is a statement about this product. For a constant
mass, $\dot{p} = m \ddot{x}$, so the second equation is $F = m a$ with
all forces on the particle on the right; nothing new is assumed.
Conservation of momentum is this equation with no force: $F^{\mathrm{total}}
= 0$ gives $\dot{p} = 0$, so $p$ is constant. This is the observation
behind Newton's law, that a body keeps its velocity until something pushes
it. With a constant force $F$
that acts for a time $t$, the momentum changes by $F t$. A push of 10
newtons for 3 seconds adds 30 kilogram metres per second to the momentum
of any body: a body of 1 kilogram gains 30 metres per second, and a body
of 10 kilograms gains 3. The product is used in place of the velocity for
this reason. The same push changes the velocities of a light and a heavy
body by different amounts, and their momenta by the same amount. The
momentum is thus also the push needed to stop a body, which is why a
bowling ball is harder to catch than a tennis ball of the same speed.

Momentum is conserved because forces come in pairs
([](#fig-momentum-exchange)). When one body pushes another, the second
pushes back on the first with an equal and opposite force, for the same
time; this is Newton's third law. The momentum that one body gains is
therefore the momentum that the other loses. Two skaters at rest who push
each other apart illustrate it: a skater of 60 kilograms leaves at 1 metre
per second, a skater of 20 kilograms leaves at 3 metres per second in the
opposite direction, and their momenta, $-60$ and $+60$ kilogram metres per
second, add up to the zero they started with. Forces move momentum from
one body to another and never create it. The total momentum of a system
changes only when something outside the system pushes on it. A ball in
flight loses upward momentum because the Earth, which is not counted as
part of the system, pulls on it.

:::{figure} figures/MomentumExchange.svg
:label: fig-momentum-exchange
:alt: Three drawings of a body of 60 kilograms and a body of 20 kilograms on ice. Before, both are at rest. During the push, equal and opposite forces act on them. After, the heavy body moves left at 1 metre per second and the light body moves right at 3 metres per second, so their momenta are equal and opposite.

Two bodies at rest push each other apart. The pushes are equal and
opposite and last the same time, so the two bodies receive equal and
opposite momenta, and the total stays zero.
:::

For one body, the momentum along a direction is conserved when nothing
outside pushes along that direction:

(chapter01-eq-particle-momentum-law)=
$$
\frac{d}{dt} \big( p \cdot \xi \big)
 = -\nabla V \cdot \xi + F^{\mathrm{nc}} \cdot \xi .
$$

The momentum and the force are vectors, so the argument $\dot{p} = 0$
applies to each direction separately. Here $\xi$ is a fixed direction, $p
\cdot \xi$ is the momentum along it,
and the force is split as in [](#chapter01-eq-split) into its conservative
and its non-conservative part. The right-hand side has two terms, and the
condition for conservation is that both vanish. The first term is minus
the slope of the potential energy along $\xi$. It vanishes when the
potential energy is the same after a shift of the particle along $\xi$,
which is called a **symmetry**: a landscape that is flat in one direction
pushes nothing in that direction. The potential energy stands for a
partner outside the system, such as the Earth, and a symmetry means that
this partner does not push along $\xi$. The second term vanishes when no
non-conservative force pushes along $\xi$. A ball in flight has $V = m g
z$, which does not change under a horizontal shift, so the ball keeps its
horizontal momentum. Its vertical momentum changes, because the potential
energy changes with height. For several bodies, the forces between them
cancel in pairs, so only the forces from outside change the total
momentum. In terms of the potential, the forces between the bodies come
from a potential that depends only on their relative positions, and a
shift of all of them together leaves it unchanged. A robot that floats in
space therefore keeps its total momentum, however hard its joints push.

The energy of a particle changes only by the work of the non-conservative
force:

(chapter01-eq-particle-energy-law)=
$$
E = T + V, \qquad \frac{dE}{dt} = F^{\mathrm{nc}} \cdot \dot{x} .
$$

The kinetic energy changes at the rate $m \ddot{x} \cdot \dot{x} =
(-\nabla V + F^{\mathrm{nc}}) \cdot \dot{x}$, by Newton's law. The
potential energy changes at the rate $\nabla V \cdot \dot{x}$, by the
chain rule. In the sum, the two terms with $\nabla V$ cancel: what the
conservative force adds to the kinetic energy, it takes from the potential
energy. The energy is therefore conserved when no non-conservative force
acts. A motor adds energy, and friction removes it, at the rate at which
each does work.

The rest of this section derives both laws from the action. The two lines
above hold for particles in Cartesian coordinates, and a robot simulator
needs the laws in joint angles. A derivation that uses only the action can
also be repeated for the sum that replaces the action in an integrator.
[Chapter 2](chapter02.md) does so and finds that the integrator keeps the
law of momentum exactly, at any step size, and keeps the energy error
bounded. The subsections define the momentum in any coordinates and
derive the law of momentum and the law of energy. A
reader who wants only the results can go to the summary.

### Momentum in any coordinates

*In any coordinates, the momentum is the derivative of the Lagrangian with
respect to the velocity.*

For joint angles and other coordinates, the momentum is the derivative of
the Lagrangian with respect to the velocity:

(chapter01-eq-momentum)=
$$
p = \frac{\partial L}{\partial \dot{q}}(q, \dot{q}) .
$$

This is the **conjugate momentum**, also called the generalized momentum.
The word conjugate means paired: each coordinate $q^j$ has its own
component $p_j$. It is the same physical quantity as before, written in
the coordinates $q$. For a particle in Cartesian coordinates, $L =
\tfrac{1}{2} m \lVert \dot{x} \rVert^2 - V(x)$ gives $p = m \dot{x}$. For
the pendulum, $L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell
\cos\theta$ gives $p = m \ell^2 \dot{\theta}$, the angular momentum about
the pivot. For a robot arm with kinetic energy $T = \tfrac{1}{2}
\dot{q}^\top M(q)\, \dot{q}$, it is $p = M(q)\, \dot{q}$, the mass matrix
times the joint velocities.

With this momentum, the Euler-Lagrange equations state how the momentum
changes:

(chapter01-eq-pdot)=
$$
\dot{p} = \frac{\partial L}{\partial q} + f
 = \underbrace{-\frac{\partial V}{\partial q}}_{\text{conservative force}}
 + \underbrace{\frac{\partial T}{\partial q}}_{\text{term of the coordinates}}
 + \underbrace{f}_{\text{non-conservative force}} .
$$

The first equality is [](#chapter01-eq-el), $\frac{d}{dt}
\frac{\partial L}{\partial \dot{q}} - \frac{\partial L}{\partial q} = f$,
with $p$ written for $\frac{\partial L}{\partial \dot{q}}$ and the second
term moved to the right. The second equality uses $L = T - V$. The result
is $\dot{p} = F$ in the coordinates $q$, with one term that Cartesian
coordinates do not have. The term $-\frac{\partial V}{\partial q}$ is the
generalized force of the conservative forces, and $f$ is that of the
non-conservative forces. The term $\frac{\partial T}{\partial q}$ is not a
force. It is zero in Cartesian coordinates, where the kinetic energy
depends on the velocity alone, and it appears when the kinetic energy also
depends on the position. In polar coordinates, $T = \tfrac{1}{2} m
(\dot{r}^2 + r^2 \dot{\theta}^2)$ gives $\frac{\partial T}{\partial r} = m
r \dot{\theta}^2$, the centrifugal term. For a robot arm, this term is
part of the Coriolis and centrifugal term $C(q, \dot{q})\, \dot{q}$ of the
manipulator equation.

The term of the coordinates arises because the directions of the
coordinates turn as the body moves:

(chapter01-eq-coordinate-term)=
$$
p_j = m \dot{x} \cdot \frac{\partial x}{\partial q^j}
\quad \Longrightarrow \quad
\dot{p}_j
 = \underbrace{m \ddot{x} \cdot \frac{\partial x}{\partial q^j}}_{Q_j}
 + \underbrace{m \dot{x} \cdot \frac{d}{dt} \frac{\partial x}{\partial q^j}}_{\partial T / \partial q^j} .
$$

The formula is written for one particle with position $x(q)$. The vector
$\frac{\partial x}{\partial q^j}$ is the direction in which the particle
moves when the coordinate $q^j$ alone changes. The momentum $p_j$ of
[](#chapter01-eq-momentum) is the Cartesian momentum $m \dot{x}$ projected
onto this direction. The product rule gives its rate of change as two
terms. In the first, the Cartesian momentum changes, by Newton's law: $m
\ddot{x}$ is the total force, and its projection is the generalized force
$Q_j$ of [](#chapter01-eq-general-lagrange), which is $-\frac{\partial
V}{\partial q^j} + f_j$. In the second, the Cartesian momentum stays and
the direction onto which it is projected changes. This term equals
$\frac{\partial T}{\partial q^j}$, by the computation in the proof of
[](#chapter01-eq-identity). The total force is therefore the same in both
descriptions, and the extra term accounts for the motion of the coordinate
directions. A particle that flies past the origin in a straight line, with
no force on it, shows the term alone. Its Cartesian momentum is constant.
Its distance $r$ from the origin first decreases and then increases, so
its radial momentum $m \dot{r}$ changes, at the rate $m r \dot{\theta}^2$,
because the radial direction turns to follow the particle.

The components of the momentum depend on the coordinates. Its product
with a displacement does not. The same moving particle has the momentum $m
\dot{x}$ in Cartesian coordinates and the momenta $p_r = m \dot{r}$ and
$p_\theta = m r^2 \dot{\theta}$ in polar coordinates, which do not even
share units. Under a change of coordinates $q = \varphi(r)$, the momentum
transforms as the generalized force does in Section 5, $\tilde{p} =
D\varphi(r)^\top p$. The scalar $p \cdot \delta q$ has the same value in
every coordinate system, as the work $f \cdot \delta q$ has. The
statements of this section that do not depend on the coordinates are
therefore statements about such products: the endpoint term $p \cdot
\delta q$ of the action, and the momentum $p \cdot \xi$ along a symmetry.

### The law of momentum: Noether's theorem

*The momentum along a symmetry of the Lagrangian changes only by what the
non-conservative forces deliver along that symmetry.*

A coordinate that the Lagrangian does not contain has a momentum that only
the non-conservative force changes:

(chapter01-eq-cyclic)=
$$
\frac{\partial L}{\partial q^j} = 0
\quad \Longrightarrow \quad
\dot{p}_j = f_j .
$$

This is [](#chapter01-eq-pdot), $\dot{p}_j = \frac{\partial L}{\partial
q^j} + f_j$, with its first term equal to zero. The condition says that
shifting the coordinate $q^j$, with everything else unchanged, does not
change the Lagrangian. Such a shift is called a **symmetry** of the
Lagrangian. The ball in flight has $L = \tfrac{1}{2} m (\dot{x}^2 +
\dot{z}^2) - m g z$, which does not contain $x$, so its horizontal
momentum $p_x = m \dot{x}$ is constant. The same $L$ contains $z$, and the
vertical momentum changes at the rate $\frac{\partial L}{\partial z} = -m
g$. A wheel on a frictionless axle has $L = \tfrac{1}{2} I
\dot{\theta}^2$, which does not contain $\theta$. Its angular momentum $p
= I \dot{\theta}$ is constant, and a motor torque $f$ changes it at the
rate $\dot{p} = f$. The pendulum has $\cos\theta$ in its Lagrangian, and
its angular momentum is not conserved.

Noether's theorem states the same law for a symmetry that moves several
coordinates at once:

(chapter01-eq-noether)=
$$
\frac{d}{dt} \big( p \cdot \xi(q) \big) = f \cdot \xi(q) .
$$

Many symmetries are not shifts of one coordinate. Two bodies on a line,
joined by a spring, have $L = \tfrac{1}{2} m_1 \dot{x}_1^2 + \tfrac{1}{2}
m_2 \dot{x}_2^2 - V(x_1 - x_2)$. This Lagrangian contains both $x_1$ and
$x_2$, so [](#chapter01-eq-cyclic) applies to neither. It is unchanged
when both bodies are shifted together by the same amount, because the
spring sees only their distance. In general, a symmetry is a way of moving
the whole system, by an adjustable amount, that leaves the Lagrangian
unchanged. A small amount $s$ of the movement takes the configuration $q$
to $q + s\, \xi(q)$. The vector $\xi(q)$, the **generator** of the
symmetry, thus has one entry for each coordinate, which says how much that
coordinate moves per unit of $s$. It is written as a function of $q$
because the movement can differ from one configuration to another. For the
two bodies, a shift by $s$ takes $(x_1, x_2)$ to $(x_1 + s, x_2 + s)$, so
$\xi = (1, 1)$ everywhere, and $p \cdot \xi = m_1 \dot{x}_1 + m_2
\dot{x}_2$ is their total momentum. For a particle in
the plane with a potential that depends only on the distance from the
origin, a rotation about the origin is a symmetry. A rotation by a small
angle $s$ takes the point $(x, y)$ to $(x - s y, y + s x)$, so $\xi = (-y,
x)$, which depends on where the point is, and $p \cdot \xi = m (x \dot{y} - y
\dot{x})$ is the angular momentum. Equation [](#chapter01-eq-noether)
states that the momentum along the symmetry, $p \cdot \xi$, changes only
at the rate $f \cdot \xi$, the rate at which the non-conservative forces
do work along the symmetry. With $\xi$ the $j$-th unit vector, it is
[](#chapter01-eq-cyclic). It is also the statement $\dot{p} = F$ along one
direction, [](#chapter01-eq-particle-momentum-law), written for any
coordinates: the symmetry removes the conservative force along $\xi$, and
the non-conservative force remains. The dropdown gives the precise
definition of a symmetry and the proof.

Momentum is therefore conserved only in the directions of a symmetry
along which no applied force does work. A robot that floats in space has a
Lagrangian that is unchanged by any translation and any rotation of the
whole robot, and its joint motors do no work on such a motion, so all of
its linear and angular momentum is conserved. A ball in flight under
gravity keeps its horizontal momentum and not its vertical momentum,
because the potential energy $m g z$ changes with height. The pendulum
conserves no momentum: its Lagrangian depends on $\theta$. What a
simulator must keep is the balance [](#chapter01-eq-noether) itself. The
momentum along a symmetry may change only by the amount that the applied
forces deliver, and it may not change when they deliver none.

:::{dropdown} Proof of Noether's theorem with forces
A symmetry is a family of maps $\Phi_s$ of the configuration space, one
for each value of a parameter $s$, the amount of the movement. The map
$\Phi_s$ sends each configuration $q$ to the moved configuration
$\Phi_s(q)$, and $\Phi_0$ moves nothing. For the two bodies on a line,
$\Phi_s(x_1, x_2) = (x_1 + s, x_2 + s)$. When the configuration is moved,
the velocity is moved with it: a path $q(t)$ becomes $\Phi_s(q(t))$, whose
velocity is $D\Phi_s(q)\, \dot{q}$ by the chain rule, where $D\Phi_s(q)$
is the Jacobian matrix of $\Phi_s$ at $q$. The family is a symmetry of the
Lagrangian when $L\big(\Phi_s(q), D\Phi_s(q)\, \dot{q}\big) = L(q,
\dot{q})$ for every $s$. Its generator is $\xi(q) = \frac{d}{ds}
\Phi_s(q) \big|_{s=0}$.

Differentiate the symmetry condition with respect to $s$ at $s = 0$. The
first argument contributes $\frac{\partial L}{\partial q} \cdot \xi(q)$. The
derivative of $D\Phi_s(q)\, \dot{q}$ with respect to $s$ is $D\xi(q)\,
\dot{q}$, which equals $\frac{d}{dt} \xi(q(t))$ along a path. The symmetry
condition therefore gives

$$
\frac{\partial L}{\partial q} \cdot \xi(q)
 + \frac{\partial L}{\partial \dot{q}} \cdot \frac{d}{dt} \xi(q) = 0 .
$$

Along a solution, $\dot{p} = \frac{\partial L}{\partial q} + f$, so

$$
\frac{d}{dt} \big( p \cdot \xi(q) \big)
 = \left( \frac{\partial L}{\partial q} + f \right) \cdot \xi(q)
 + \frac{\partial L}{\partial \dot{q}} \cdot \frac{d}{dt} \xi(q)
 = f \cdot \xi(q) .
$$
:::

### The law of energy

*The energy changes only by the work of the non-conservative forces.*

In any coordinates, the energy changes at the rate at which the
non-conservative forces do work:

(chapter01-eq-energy)=
$$
E = p \cdot \dot{q} - L, \qquad \frac{dE}{dt} = f \cdot \dot{q} .
$$

The time derivative of $E$ is $\dot{p} \cdot \dot{q} + p \cdot \ddot{q} -
\frac{\partial L}{\partial q} \cdot \dot{q} -
\frac{\partial L}{\partial \dot{q}} \cdot \ddot{q}$. The second and fourth
terms cancel by [](#chapter01-eq-momentum), and the Euler-Lagrange equations
reduce the rest to $f \cdot \dot{q}$. The result requires that $L$ does not
depend on time explicitly, which is the symmetry under shifts of time. For
$L = T - V$ with $T$ quadratic in the velocity, $p \cdot \dot{q} = 2T$ and
the energy is $E = T + V$.

:::{dropdown} The momentum as a derivative of the action (used in Chapter 2)
An integrator needs the momentum without a velocity. The integrators of
this book advance the pair $(q, p)$ from step to step, and a discrete path
has positions only. They obtain the momentum as a derivative of the action
itself. The formula comes from the change of the action when the ends of
the path are allowed to move, and the law of momentum comes from the same
change.

The change of the action under a variation is the integral of the change
of the Lagrangian:

(chapter01-eq-delta-l)=
$$
\delta S = \int_0^T \delta L\, dt, \qquad
\delta L = \frac{\partial L}{\partial q} \cdot \delta q
 + \frac{\partial L}{\partial \dot{q}} \cdot \delta \dot{q} .
$$

A variation changes the path from $q(t)$ to $q(t) + \delta q(t)$ and the
velocity from $\dot{q}$ to $\dot{q} + \delta \dot{q}$, where $\delta
\dot{q}$ is the time derivative of $\delta q$. The Lagrangian $L(q,
\dot{q})$ depends on both, and the chain rule gives its change to first
order, $\delta L$. The action is the integral of $L$, so its change is the
integral of $\delta L$.

The product rule removes the derivative from $\delta \dot{q}$:

(chapter01-eq-by-parts)=
$$
\frac{\partial L}{\partial \dot{q}} \cdot \delta \dot{q}
 = \frac{d}{dt} \left( \frac{\partial L}{\partial \dot{q}} \cdot \delta q \right)
 - \frac{d}{dt} \frac{\partial L}{\partial \dot{q}} \cdot \delta q .
$$

The first term on the right is a total time derivative. Its integral from
$0$ to $T$ is its value at the end minus its value at the start, which is
written with square brackets below.

The variation of the action therefore splits into an integral over the
path and a term at its endpoints:

(chapter01-eq-variation)=
$$
\delta S = \int_0^T \left( \frac{\partial L}{\partial q}
 - \frac{d}{dt} \frac{\partial L}{\partial \dot{q}} \right) \cdot \delta q\, dt
 + \left[ \frac{\partial L}{\partial \dot{q}} \cdot \delta q \right]_0^T .
$$

This formula is [](#chapter01-eq-delta-l) with
[](#chapter01-eq-by-parts) inserted. For a variation with fixed endpoints,
the endpoint term vanishes, and the principle [](#chapter01-eq-principle)
then requires the bracket plus $f$ to vanish at every time, which is
[](#chapter01-eq-el). Formula [](#chapter01-eq-variation) also holds for a
$\delta q$ that moves the endpoints, and the momentum comes from that
case.

The action of the true motion between two given end positions is a
function of those positions:

(chapter01-eq-action-function)=
$$
S(q_0, q_T) = \text{the action of the motion that starts at } q_0
\text{ and arrives at } q_T \text{ after the time } T .
$$

A start, an end and a duration fix a motion: to throw a ball from one hand
to the other in one second, there is one way to throw it. That motion has
an action, and the action is therefore a number that depends on $q_0$ and
$q_T$. The motion is taken without non-conservative forces, $f = 0$. For a
free particle, the motion is a straight line at the constant velocity $v =
(x_T - x_0) / T$, the Lagrangian is $\tfrac{1}{2} m v^2$ throughout, and
$S(x_0, x_T) = \tfrac{1}{2} m\, (x_T - x_0)^2 / T$.

Moving the two end positions changes this action by the momenta at the
ends:

(chapter01-eq-endpoint-change)=
$$
\delta S = p(T) \cdot \delta q_T - p(0) \cdot \delta q_0 .
$$

When the end positions move by $\delta q_0$ and $\delta q_T$, the true
motion between them changes into a neighbouring true motion. The
difference is a variation $\delta q(t)$ that equals $\delta q_0$ at the
start and $\delta q_T$ at the end, and [](#chapter01-eq-variation) gives
the change of the action. The integral vanishes, because its bracket is
zero along a true motion by [](#chapter01-eq-el). The endpoint term
remains. It is $\frac{\partial L}{\partial \dot{q}} \cdot \delta q$ at the
end minus its value at the start, and $\frac{\partial L}{\partial
\dot{q}}$ is the momentum [](#chapter01-eq-momentum).

The momenta at the two ends are therefore the derivatives of the action
with respect to the end positions:

(chapter01-eq-endpoints)=
$$
\frac{\partial S}{\partial q_T} = p(T), \qquad
\frac{\partial S}{\partial q_0} = -p(0) .
$$

These are the coefficients of $\delta q_T$ and $\delta q_0$ in
[](#chapter01-eq-endpoint-change). The free particle confirms them: the
derivative of $\tfrac{1}{2} m\, (x_T - x_0)^2 / T$ with respect to $x_T$
is $m\, (x_T - x_0) / T = m v$, and with respect to $x_0$ it is $-m v$.
The formula gives the momentum from positions alone. An integrator has
exactly these: for each time step, it holds the two positions $q_k$ and
$q_{k+1}$ and an approximation of the action of the step between them.
[Chapter 2](chapter02.md) defines the discrete momentum as the derivatives
of that approximation with respect to $q_{k+1}$ and $q_k$.
:::

## 7. Summary

Three things carry forward from this chapter.

- The Lagrange-d'Alembert principle [](#chapter01-eq-principle) defines the
  motion from a Lagrangian and an applied force, in any coordinates. It is
  equivalent to the forced Euler-Lagrange equations [](#chapter01-eq-el).
- The momentum $p = \frac{\partial L}{\partial \dot{q}}$ is the derivative of
  the action of a solution with respect to its endpoints
  ([](#chapter01-eq-endpoints)).
- A symmetry with generator $\xi$ gives $\frac{d}{dt}(p \cdot \xi) = f \cdot
  \xi$ ([](#chapter01-eq-noether)), and the energy satisfies
  $\frac{dE}{dt} = f \cdot \dot{q}$ ([](#chapter01-eq-energy)).

**Where this leads.** [Chapter 2](chapter02.md) derives the discrete
counterpart of each result of this chapter. It replaces the path by a
sequence of configurations and the integral by a sum.
[Chapter 3](chapter03.md) recovers Newton's second law from
[](#chapter01-eq-el) and shows why constraint forces drop out.

(chapter01-references)=
## 8. References

(ch01-lanczos1970)=
\[1\] C. Lanczos, *The Variational Principles of Mechanics*, 4th ed.,
University of Toronto Press, 1970. The principles of virtual work,
d'Alembert, Lagrange and Hamilton, with their history.

(ch01-lagrange1788)=
\[2\] J. L. Lagrange, *Mécanique analytique*, Paris, 1788. English
translation of the second edition: *Analytical Mechanics*, A. Boissonnade
and V. N. Vagliente, Kluwer, 1997. Mechanics derived from the principle of
virtual velocities in arbitrary coordinates.

(ch01-mujoco)=
\[3\] MuJoCo documentation,
[Computation: numerical integration](https://mujoco.readthedocs.io/en/stable/computation/index.html),
Google DeepMind. The integrators of MuJoCo, among them the semi-implicit
Euler method.

(ch01-feynman1964)=
\[4\] R. P. Feynman, R. B. Leighton, and M. Sands,
[*The Feynman Lectures on Physics*](https://www.feynmanlectures.caltech.edu/II_19.html),
vol. II, ch. 19, Addison-Wesley, 1964. The principle of least action, its
relation to Newton's law and its origin in quantum mechanics.

(ch01-landau1975)=
\[5\] L. D. Landau and E. M. Lifshitz, *The Classical Theory of Fields*,
4th ed., Butterworth-Heinemann, 1975. The relativistic action of a particle
and its limit in a weak gravitational field.

(ch01-marsden1999)=
\[6\] J. E. Marsden and T. S. Ratiu,
[*Introduction to Mechanics and Symmetry*](https://doi.org/10.1007/978-0-387-21792-5),
2nd ed., Springer, 1999. Variational principles, momentum and symmetry on
configuration manifolds.

(ch01-goldstein2002)=
\[7\] H. Goldstein, C. Poole, and J. Safko, *Classical Mechanics*, 3rd ed.,
Addison-Wesley, 2002. Derivation of the Euler-Lagrange equations and their
invariance under changes of coordinates.

---

Previous: [Chapter 0: The discrete variational principle](chapter00.md).
Next: [Chapter 2: The discrete variational principle](chapter02.md).
