---
numbering:
  enumerator: 19.%s
---
# Chapter 19: Contact, impulses and Coulomb friction

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A ball that falls from 1 m and returns 0.8 of its speed at every impact comes
to rest after 4.06 s. On the way, it hits the floor infinitely often. A
simulator that stops at each impact, reverses the velocity and continues
handles 62 impacts until two of them are less than a microsecond apart, and it
never gets past 4.06 s. A contact force does not help. At the first
impact, the velocity jumps from $-4.43$ m/s to 3.54 m/s in an instant, which
no finite force achieves. Every object that a robot drops, pushes or grasps
poses this problem.

In this chapter, we state the laws of contact and friction in a form that a
time step can use. We first replace the force of a contact by its impulse over
an interval, which stays finite through impacts. We then derive the law of the
normal impulse from the condition that bodies push and never pull, add
restitution and Coulomb friction, and combine them into one statement about
two cones. This statement distinguishes no cases, and it contains the joints
of Part III. We assume [Chapter 14](chapter14.md). Readers who know
complementarity conditions and the cone form of Coulomb's law can proceed to
[Chapter 20](chapter20.md), where the law becomes a time step.

## 1. Contact events and the balance of momentum

A joint of Part III holds at every instant, whereas a contact begins, slides,
sticks and ends during the motion. A simulator that follows these events must
find the time of each one and restart after it. We want an equation of motion
that stays valid across the events, so that a step does not need to know when
they happen.

Over any interval, the momentum changes by the integral of the known terms and
by the impulses of the contacts:

(chapter20-eq-balance)=
$$
p(t_2) - p(t_1)
 = \int_{t_1}^{t_2} \Big( \mathrm{ad}_v^\top\, p
   + \frac{\partial L}{\partial q} + f \Big)\, dt
 + \int_{[t_1, t_2]} J(q)^\top\, d\Lambda .
$$

The first integral contains the terms of [](#chapter15-eq-motion) without the
constraint force. The matrix $J$ maps the body velocities to the relative
velocity of two bodies at their contact point. The symbol $d\Lambda$ assigns
an impulse to every interval of time: $\lambda(t)\, dt$ while a force
$\lambda(t)$ acts, and a finite impulse at the instant of an impact. Such an
assignment is a **measure**. Below, we examine the two events that a force
cannot describe, impacts and the end of sliding. Readers who know impulses as
measures can skip to Section 2.

An impact changes the velocity in an instant. A finite force that acts for no
time transfers no momentum, so the force of an ideal impact would have to be
infinite. In a real impact, the bodies deform for a short time, and a force
law for this deformation needs steps that are much shorter than the contact.
A step of 10 ms, which suffices for the flight of the ball, passes over the
whole impact.

The impacts of a bouncing ball accumulate at a finite time:

(chapter20-eq-accumulation)=
$$
t_n = t_0 + 2\, t_0 \sum_{i=1}^{n} e^i
\quad \longrightarrow \quad
t_\infty = t_0\, \frac{1 + e}{1 - e}, \qquad
t_0 = \sqrt{\frac{2 z_0}{g}} .
$$

Here $z_0$ is the height from which the ball falls, $t_0$ is the time of the
first impact, and $e$ is the ratio of the rebound speed to the speed before
the impact. Each flight takes $e$ times as long as the one before it. For
$z_0 = 1$ m and $e = 0.8$, the first impact happens at 0.45 s and the last one
at 4.06 s. The ball hits the floor 19 times in the first 4 s and infinitely
often in the next 64 ms ([](#fig-bouncing-ball)). A simulator that advances
from event to event, called event-driven [\[1\]](#ch19-acary2008), cannot pass
this time.

Friction also changes its direction in an instant. While a block slides with
velocity $v$, the friction force has the size $\mu m g$ and the direction
$-\mathrm{sign}(v)$. Once the block rests, the force takes any value between
$-\mu m g$ and $\mu m g$, namely the one that keeps the block at rest. A step
that evaluates $-\mu m g\, \mathrm{sign}(v)$ never reaches this state. With
$\mu = 0.5$ and $h = 0.01$ s, the velocity of a block that slides at 1 m/s
decreases for 0.2 s and then jumps between 0.019 m/s and $-0.030$ m/s forever.

:::{figure} figures/BouncingBall.svg
:label: fig-bouncing-ball
:alt: Left: the height of a ball against time, with bounces that become shorter and lower and red ticks at the impacts, which accumulate at 4.06 seconds. Right: the velocity of a sliding block falls from 1 metre per second to zero in 0.2 seconds; a red curve then jumps around zero, whereas a blue curve stays at zero.

The impacts of a ball accumulate at 4.06 s, and a friction force computed from
the sign of the velocity never lets a block rest.
:::

The impulse of a contact over an interval stays finite through all of these
events. The impulses of all impacts of the ball, for a mass of 1 kg, add up to
39.87 N s, its weight times 4.06 s. A time step can therefore treat the
impulse of a contact as one unknown vector, whatever number of events the step
contains. This idea is due to Moreau [\[2\]](#ch19-moreau1988). With steps of
2 ms, it carries the ball past the accumulation point, and with steps of
10 ms, it brings the sliding block to rest and keeps it there.

The balance now holds across every event. It does not yet determine the
impulse. The next two sections derive the laws that do, first along the
normal and then along the tangent.

## 2. The normal impulse and the gap

The balance [](#chapter20-eq-balance) contains one unknown impulse for each
contact and no equation for it. A joint supplied the equation $\phi(q) = 0$.
Two bodies in contact are free to separate, so an equation would glue them
together. We want conditions that prevent penetration and allow separation.

Three conditions link the distance between two bodies and the normal impulse:

(chapter20-eq-signorini)=
$$
\phi(q) \geq 0, \qquad \lambda_n \geq 0, \qquad \phi(q)\, \lambda_n = 0 .
$$

The **gap function** $\phi$ gives the distance between the two bodies and is
negative when they overlap. The **contact normal** is the unit vector from the
first body to the second. The impulse $\lambda$ acts on the second body and
$-\lambda$ on the first, and $\lambda_n$ is its component along the normal.
Two nonnegative numbers whose product is zero satisfy a **complementarity
condition**, and this one is named after Signorini. Below, we justify the
three conditions, write them for the velocity, and add a law for impacts.
Readers who know complementarity can skip to Section 3.

Each condition excludes one behaviour that rigid bodies do not have. A
negative gap means that the bodies overlap. A negative impulse pulls, as glue
would. The product excludes an impulse between bodies that do not touch. For a
sphere of radius $r$ above a floor, $\phi = z - r$, and for two spheres,
$\phi = \lVert x_2 - x_1 \rVert - r_1 - r_2$. The gap function has the same
symbol as the joint function of Part III, because both are functions of the
configuration that restrict it.

At a closed contact, the three conditions apply to the velocity:

(chapter20-eq-velocity)=
$$
\phi(q) = 0: \qquad
w_n \geq 0, \qquad \lambda_n \geq 0, \qquad w_n\, \lambda_n = 0, \qquad
w = J(q)\, v .
$$

The vector $w \in \mathbb{R}^3$ is the velocity of the second body relative to
the first at the contact point. Its normal component is the rate of the gap,
$w_n = \dot{\phi}$. If it were negative, the bodies would overlap an instant
later. If it is positive, the contact opens and its impulse ends. The matrix
$J$ is the Jacobian [](#chapter16-eq-joint-jacobian) of a ball joint at the
contact point, with its rows rotated so that the first one points along the
normal. A time step uses this form of the law, because its unknown is a
velocity.

An impact needs one more parameter, since the conditions do not say how fast
two bodies rebound:

(chapter20-eq-restitution)=
$$
w_n^+ + e\, w_n^- \geq 0, \qquad \lambda_n \geq 0, \qquad
\big( w_n^+ + e\, w_n^- \big)\, \lambda_n = 0 .
$$

The superscripts denote the velocities before ($-$) and after ($+$) the
impact, and $e \in [0, 1]$ is the **coefficient of restitution**. A positive
impulse requires $w_n^+ = -e\, w_n^-$, which is Newton's impact law. With
$e = 0$, the bodies stay together, and with $e = 1$, they rebound at full
speed. The law is a model, and it has limits: in some impacts with friction,
it adds energy [\[3\]](#ch19-brogliato2016). Objects that a robot grasps or
stacks are simulated with $e = 0$, which is the default of the chapters that
follow.

These conditions determine the normal impulse. They say nothing about its
tangential part, and an object that is held between two fingers would slip
out.

## 3. Coulomb's law of friction

A contact that only pushes along its normal cannot hold an object against
gravity. A block that slides on such a contact never stops. We want to extend
the friction force of Section 1, which had one direction, to every direction
in the tangent plane, at rest and in motion.

Coulomb's law bounds the tangential impulse and fixes its direction during
sliding:

(chapter20-eq-coulomb)=
$$
\lVert \lambda_t \rVert \leq \mu\, \lambda_n, \qquad
\lambda_t = -\mu\, \lambda_n\, \frac{w_t}{\lVert w_t \rVert}
\quad \text{if } w_t \neq 0 .
$$

The vectors $\lambda_t, w_t \in \mathbb{R}^2$ are the tangential components of
the impulse and of the relative velocity, and the **friction coefficient**
$\mu \geq 0$ is a property of the two surfaces. A closed contact is
**sticking** if $w_t = 0$ and **sliding** otherwise ([](#fig-contact-cases)).
Below, we describe the admissible impulses as a cone and derive the sliding
direction from the dissipated energy. Readers who know the friction cone can
skip to Section 4.

:::{figure} figures/ContactCases.svg
:label: fig-contact-cases
:alt: Three blocks near a floor. In the first, the block is above the floor and its velocity points up. In the second, it rests, and the impulse lies inside the friction cone. In the third, it slides to the right, and the impulse lies on the left boundary of the cone.

A contact separates, sticks or slides, and each state restricts the impulse in
a different way.
:::

The impulses that push and satisfy the bound form a cone:

(chapter20-eq-cone)=
$$
K_\mu = \big\{\, (\lambda_n, \lambda_t) \in \mathbb{R}^3 :
 \lambda_n \geq 0, \; \lVert \lambda_t \rVert \leq \mu\, \lambda_n \,\big\} .
$$

This set is the **friction cone**. A **cone** contains every nonnegative
multiple of each of its elements. The friction cone is also convex, so it
contains the sum of any two of its elements. Its axis is the contact normal,
and its half angle is $\arctan \mu$, which is 26.6 degrees for $\mu = 0.5$. A
block rests on a slope that is less steep than this angle, because the
impulse that balances its weight then lies inside the cone. The condition
$\lambda_n \geq 0$ is the second one of [](#chapter20-eq-signorini). For
$\mu > 0$, the bound implies it.

A sliding contact dissipates as much energy as the cone allows:

(chapter20-eq-dissipation)=
$$
\lambda_t = \underset{\lVert x \rVert \leq \mu \lambda_n}{\arg\min}\;
 x \cdot w_t .
$$

The product $x \cdot w_t$ is the work of the friction impulse $x$. Its
smallest value is $-\mu\, \lambda_n \lVert w_t \rVert$, and $x$ reaches it by
pointing against $w_t$. This is the **principle of maximum dissipation**. For
$w_t = 0$, every admissible $x$ is a minimizer, and the balance of momentum
selects the one that keeps the contact at rest.

The minimization takes the normal impulse as given, although it is unknown as
well. Friction is therefore **NOT** the minimizer of one function of all
impulses. An impulse with a larger $\lambda_n$ could dissipate more, but the
law does not let the contact choose it. This coupling makes exact friction
harder to compute than contact without friction, and [Chapter
19](chapter20.md) shows where it enters.

Each contact now has a complete law with three cases. Section 4 turns the
three cases into one statement.

## 4. Contact as a cone problem

A solver does not know in advance which contacts separate, stick or slide. A
block with eight corners has $3^8 = 6{,}561$ combinations, and testing them
one after the other takes too long. We want one statement that holds in all
three cases and that a solver can treat as a system of equations.

One statement about two cones replaces the conditions of a closed contact:

(chapter20-eq-law)=
$$
\lambda \in K_\mu, \qquad \hat{w} \in K_\mu^*, \qquad
\lambda \cdot \hat{w} = 0, \qquad
\hat{w} = w + \mu\, \lVert w_t \rVert\, e_n .
$$

The vector $e_n = (1, 0, 0)$ is the normal direction of the contact frame,
$K_\mu^*$ is the dual cone of $K_\mu$, and $\hat{w}$ is a corrected velocity.
De Saxcé and Feng found this form of the law [\[4\]](#ch19-desaxce1998).
Below, we define the dual cone, explain the correction, and show that joints
satisfy the same statement. Readers who know dual cones can continue with
Section 5.

The dual cone collects the velocities at which no admissible impulse does
negative work:

(chapter20-eq-dual)=
$$
K^* = \{\, w : \lambda \cdot w \geq 0 \text{ for all } \lambda \in K \,\},
\qquad
K_\mu^* = \{\, (w_n, w_t) : w_n \geq \mu\, \lVert w_t \rVert \,\} .
$$

This is the **dual cone** of $K$. The second formula follows from
[](#chapter20-eq-dissipation): among the impulses with $\lambda_n = 1$, the
smallest work is $w_n - \mu \lVert w_t \rVert$. A large friction coefficient
makes the friction cone wide and its dual narrow.

Without the correction, the statement would lift every sliding contact.
Suppose that $w$ itself had to lie in $K_\mu^*$. A sliding contact has
$w_t \neq 0$, so its normal velocity would be at least
$\mu \lVert w_t \rVert$. A block that slides at 1 m/s with $\mu = 0.5$ would
rise at 0.5 m/s. This is the law of a different contact. Many simulators use
it because it makes contact a convex problem, and [Chapter 21](chapter21.md)
examines the price.

The correction adds the missing normal velocity to $w$ before the test. The
velocity of a sliding contact lies in the tangent plane, outside of the dual
cone. The term $\mu \lVert w_t \rVert\, e_n$ moves it onto the boundary of the
dual cone, where it is perpendicular to the impulse of Coulomb's law
([](#fig-dual-cones)). The motion of the bodies does not change, since
$\hat{w}$ appears in the test and nowhere else.

:::{figure} figures/DualCones.svg
:label: fig-dual-cones
:alt: A narrow red cone K and a wide blue cone K star share their tip. The impulse lambda lies on the left boundary of K. The velocity w points along the surface to the right, outside of K star. A green arrow along the normal lifts it onto the boundary of K star, where it is perpendicular to lambda.

The correction moves the velocity of a sliding contact onto the boundary of
the dual cone.
:::

The statement is equivalent to the conditions of Signorini and Coulomb. The
proof in the dropdown writes $\lambda \cdot \hat{w}$ as a sum of two
nonnegative terms, so that both must vanish. One of them is the
complementarity of the normal components, and the other one is Coulomb's law.
The companion notebook [chapter19_examples.ipynb](chapter19_examples.ipynb)
confirms the equivalence on 2,000 random contacts.

:::{dropdown} Proof that the cone form is Coulomb's law
Let $\lambda \in K_\mu$. By the definition of $\hat{w}$,

$$
\lambda \cdot \hat{w}
 = \lambda_n\, w_n
 + \big( \mu\, \lambda_n \lVert w_t \rVert + \lambda_t \cdot w_t \big) .
$$

The condition $\hat{w} \in K_\mu^*$ reads
$w_n + \mu \lVert w_t \rVert \geq \mu \lVert w_t \rVert$, that is,
$w_n \geq 0$. The first term is therefore nonnegative. The second term is
nonnegative as well, because $\lambda_t \cdot w_t \geq -\lVert \lambda_t
\rVert \lVert w_t \rVert \geq -\mu\, \lambda_n \lVert w_t \rVert$. Their sum
vanishes exactly when both vanish.

The first term vanishes when $\lambda_n w_n = 0$. Together with
$\lambda_n \geq 0$ and $w_n \geq 0$, this is [](#chapter20-eq-velocity). The
second term vanishes when both inequalities for $\lambda_t \cdot w_t$ are
equalities. This holds if $w_t = 0$, or if $\lambda_t$ points against $w_t$
and has the length $\mu \lambda_n$, which is [](#chapter20-eq-coulomb). Every
step is an equivalence, so the converse holds too.
:::

Joints and contacts differ only in their cones:

| Connection | Cone $K$ | Dual cone $K^*$ | Behaviour |
|---|---|---|---|
| Joint | $\mathbb{R}^m$ | $\{0\}$ | any impulse, no relative velocity |
| Joint limit, or contact without friction | $\lambda_n \geq 0,\; \lambda_t = 0$ | $w_n \geq 0$ | pushes, never pulls |
| Contact with friction | $\lambda_n \geq 0,\; \lVert \lambda_t \rVert \leq \mu \lambda_n$ | $w_n \geq \mu \lVert w_t \rVert$ | pushes, and holds up to a bound |

If every impulse is admissible, a velocity with $\lambda \cdot w \geq 0$ for
all of them must be zero. The first row is therefore the joint condition
$J v = 0$ of [](#chapter15-eq-hidden). Only the last row needs the correction.
A mechanism with several joints and contacts has one cone for each of them,
and its law is the list of their statements.

The law now has one form for every connection between two bodies. Section 5
examines what it implies for the momentum and the energy of a simulation.

## 5. Momentum and energy of a contact

The impulses of joints conserve the total momentum and do no work, which
Section 5 of Chapter 14 used to judge the constrained step. A contact in
general removes energy. We want to know which balances remain, because a time
step with contact has to reproduce them.

A contact impulse changes the kinetic energy by its product with the mean
relative velocity:

(chapter20-eq-energy)=
$$
T^+ - T^- = \lambda \cdot \tfrac{1}{2} \big( w^- + w^+ \big) .
$$

Here $T = \frac{1}{2}\, v \cdot M v$, and the superscripts denote the values
before and after the impulse. The formula follows from the balance
$M (v^+ - v^-) = J^\top \lambda$ after a multiplication with
$\frac{1}{2} (v^- + v^+)$. Below, we apply it to impacts and to sliding.
Readers who need only the law can skip to the summary.

A contact between two bodies conserves their total momentum. The bodies
receive opposite impulses at the same point. If both bodies move with the
world by $\xi$, their relative velocity $J \xi$ is zero, and hence
$J^\top \lambda \cdot \xi = 0$, as for the joints in
[](#chapter15-eq-noether). A contact with the fixed floor adds $\lambda$ to
the momentum of the body.

An impact with $e < 1$ removes energy, here for a contact without friction:

(chapter20-eq-loss)=
$$
T^+ - T^- = - \frac{1 - e^2}{2\, W_{nn}}\, \big( w_n^- \big)^2 .
$$

The number $W_{nn}$ is the normal entry of the Delassus operator
[](#chapter15-eq-delassus), and $1 / W_{nn}$ is the mass that the contact has
to stop. The impulse $\lambda_n = -(1 + e)\, w_n^- / W_{nn}$ and
$w_n^+ = -e\, w_n^-$ give the formula. The ball of the introduction loses
$1 - 0.8^2 = 36$ percent of its kinetic energy at each impact.

A sliding contact dissipates the power $\mu\, \lambda_n \lVert w_t \rVert$,
where $\lambda$ now denotes the contact force. The law gives
$\lambda \cdot \hat{w} = 0$, hence
$\lambda \cdot w = -\mu\, \lambda_n \lVert w_t \rVert$. A block of 1 kg that
slides at 1 m/s with $\mu = 0.5$ stops after $v^2 / (2 \mu g) = 0.102$ m, over
which friction removes its 0.5 J. A sticking contact does no work.

A time step with contact should therefore satisfy three requirements. It
balances the momentum exactly, it keeps the bodies apart while the impulses
stay in their cones, and its contacts never add energy. Between contacts, it
should remain the variational integrator of the previous parts.
[Chapter 20](chapter20.md) derives a step with these properties.

## 6. Summary

Three things carry forward from this chapter.

- A contact enters the motion through its impulse over an interval, as in
  [](#chapter20-eq-balance). The impulse stays finite when velocities jump and
  when infinitely many impacts happen in one step.
- One statement contains separation, sticking and sliding:
  $\lambda \in K_\mu$, $\hat{w} \in K_\mu^*$ and $\lambda \cdot \hat{w} = 0$,
  with the corrected velocity $\hat{w} = w + \mu \lVert w_t \rVert\, e_n$. A
  joint satisfies it with $K = \mathbb{R}^m$.
- Contacts between bodies conserve the total momentum. They remove energy at
  impacts with $e < 1$ and, during sliding, at the rate
  $\mu\, \lambda_n \lVert w_t \rVert$.

**Where this leads.** In [Chapter 20](chapter20.md), the law joins the
constrained step of Chapter 14 and becomes a problem for the impulses of all
contacts together. In [Chapter 21](chapter21.md), changes to the cone, to the
correction and to the stiffness of the contact produce the contact models of
current physics engines. In [Chapter 22](chapter22.md), we solve the problem
numerically. In [Chapter 29](chapter29.md), the time of an impact becomes a
variable of the discrete action.

(chapter20-references)=
## 7. References

(ch19-acary2008)=
\[1\] V. Acary and B. Brogliato, [*Numerical Methods for Nonsmooth Dynamical
Systems*](https://doi.org/10.1007/978-3-540-75392-6), Springer, 2008. Compares
event-driven simulation with time stepping, and derives the time-stepping
methods for contact and friction.

(ch19-moreau1988)=
\[2\] J. J. Moreau, [Unilateral contact and dry friction in finite freedom
dynamics](https://doi.org/10.1007/978-3-7091-2624-0_1), in *Nonsmooth
Mechanics and Applications*, 1-82, Springer, 1988. Writes the motion with
contacts as a balance of measures.

(ch19-brogliato2016)=
\[3\] B. Brogliato, [*Nonsmooth Mechanics: Models, Dynamics and
Control*](https://doi.org/10.1007/978-3-319-28664-8), 3rd ed., Springer, 2016.
Covers impact laws, including the energy that Newton's law can add when
friction acts during an impact.

(ch19-desaxce1998)=
\[4\] G. de Saxcé and Z.-Q. Feng,
[The bipotential method: a constructive approach to design the complete
contact law with friction and improved numerical
algorithms](https://doi.org/10.1016/S0895-7177(98)00119-8), *Mathematical and
Computer Modelling*, 28(4-8):225-245, 1998. Introduces the corrected velocity
and the cone form of Coulomb's law.

---

Previous: [Chapter 18: A double pendulum with hinges, a robot arm and a linkage](chapter18.md).
Next: [Chapter 20: The contact problem of one time step](chapter20.md).
