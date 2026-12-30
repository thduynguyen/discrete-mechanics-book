---
numbering:
  enumerator: 2.%s
---
# Chapter 2: Hamilton's principle and the Lagrange-d'Alembert principle

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

Discretizing Lagrange's equations directly can make a simulator predict
wrong motions, because nothing guarantees that it conserves momentum or
energy. In the true motion, momentum changes only through external forces,
and energy only through forces such as motors and friction. A simulator
that violates these laws predicts wrong positions and velocities: false
energy gain can make velocities grow until the simulation blows up, false
energy loss makes a swinging robot arm stop too early, and false momentum
makes a floating robot drift without a push. In Section 4 of
[Chapter 1](chapter01.md), explicit Euler and semi-implicit Euler
approximated the same differential equation to the same order, yet
explicit Euler pumped energy into a frictionless pendulum until its swing
more than doubled. Engines such as MuJoCo and Drake manage such errors
through small time steps and hand-picked schemes. To choose a scheme
systematically, we must know where conservation comes from and make sure
that discretization keeps it.

In this chapter, we trace momentum conservation to a principle about
whole trajectories that remains usable in discrete time. We start from
$\dot{p} = F$ and [d'Alembert's principle](#chapter01-eq-dalembert), and find that the change of
momentum over a time interval equals the change of one scalar, the time
integral of $L = T - V$. Marsden and West [\[1\]](#ch02-marsden2001)
discretize that scalar instead of the differential equation. As
[Chapter 3](chapter03.md) shows, the resulting integrators conserve
momentum exactly when the discretization keeps the symmetry behind it,
and their energy error stays bounded for small enough steps. Section 1
derives the action integral and Hamilton's principle, Section 2 adds
non-conservative forces, and Section 3 derives momentum and energy
conservation in any coordinates. We assume [Chapter 1](chapter01.md) and
integration by parts. Readers who know Hamilton's principle, the
Lagrange-d'Alembert principle and Noether's theorem can proceed to
[Chapter 3](chapter03.md).

## 1. Hamilton's principle

In this section, we turn momentum conservation into a variational principle
over a time interval, without constraint forces. Lagrange's equations already
remove the constraint forces, but they describe motion at one instant, and
replacing their derivatives by finite differences can lose momentum. Section
1.1 shows what a simulator loses without conservation. Sections 1.2 and 1.3
define the variation $\delta$ of a path and express the rate of change of
momentum through $L$. Section 1.4 integrates that rate over time to obtain the
action integral $S$ and Hamilton's principle [](#chapter02-eq-hamilton), which
[Chapter 3](chapter03.md) discretizes directly. Readers who know Hamilton's
principle can skip to Section 2.

### 1.1 Momentum conservation

By Newton's second law, only a net force can change the momentum
$p = m \dot{x}$ of a body:

(chapter02-eq-newton-momentum)=
$$
\dot{p} = m \ddot{x} = F .
$$

Without force, $\dot{p} = 0$, so $p$ stays constant: a puck on frictionless ice
keeps its velocity because nothing pushes it along the ice. For a system of
several bodies, the forces they exert on each other cancel in pairs, so their
total momentum changes only under external forces.

Without momentum conservation, a discrete simulator makes a free robot drift
when its center of mass should stay fixed. Consider a robot floating at rest
without gravity, with springs in the two joints of its bent arm. Releasing the
arm swings it under internal forces only, so the center of mass should not move.
With MuJoCo's default Euler integrator [\[2\]](#ch02-mujoco) at a time step of
0.01 s, the center of mass drifts 7.4 cm in ten seconds
([chapter02_examples.ipynb](chapter02_examples.ipynb)). The simulation does not
blow up, since blow-up comes from false energy as in [Chapter 1](chapter01.md);
instead, it predicts the wrong position. Standard simulators such as MuJoCo
and Drake [\[3\]](#ch02-drake) step the joint accelerations $\ddot{q}$ directly,
which does not preserve total momentum at finite step sizes. The dropdown below
explains why they still work for most ground robots and when the drift matters.

::::{dropdown} Why standard simulators still work
MuJoCo's Euler integrator [\[2\]](#ch02-mujoco) and the discrete update of
Drake [\[3\]](#ch02-drake) evaluate $\ddot{q}$ at the start of the step,
update $\dot{q}$, and then advance $q$ with the new $\dot{q}$. Because total
momentum depends on both $q$ and $\dot{q}$, its value after the step does not
in general match its value before.

In practice, three effects hide this drift for many robots. First, the error
shrinks with the step size: at MuJoCo's default step of 0.002 s, the floating
robot drifts 1.5 cm instead of 7.4 cm. Second, a standing or walking robot
exchanges momentum with the ground at every step, and friction damps slow
drifts. Third, feedback controllers measure the state and correct small
position errors regardless of their source.

Shrinking the step costs computation, and ground contact and feedback vanish
in free flight, as for a satellite with a robot arm or a jumping robot in the
air. Internal actuators cannot cancel a false total momentum. A higher-order
method such as fourth-order Runge-Kutta cuts the drift to 0.24 mm at a step of
0.01 s, but evaluates the dynamics four times per step and still leaves a
residual drift.
::::

We want an integrator that conserves momentum at any step size without bringing
back the unknown constraint forces of [Chapter 1](chapter01.md). Writing
[](#chapter02-eq-newton-momentum) for each link of a robot reintroduces the
joint forces, because each link is pushed by its neighbors.
[D'Alembert's principle](#chapter01-eq-dalembert) eliminated those forces, so
we start from it to express momentum conservation in joint coordinates.

### 1.2 Variations of a path

To derive momentum conservation from
[d'Alembert's principle](#chapter01-eq-dalembert), we must extend the principle
from a single instant to the whole motion. The principle tests the forces with a
displacement $\delta x$ at one instant, but conservation compares the momentum
at different times. We therefore generalize $\delta x$ to a time-dependent
displacement $\delta x(t)$ along the motion. This displacement leads from one
path to another, so we need a derivative in the space of paths, where each point
is an entire path from $t_0$ to $t_1$. This derivative is called the
**variation** and written $\delta$. It is **NOT** a time derivative:
$\frac{d}{dt}$ compares two instants of one path, whereas $\delta$ compares two
neighboring paths.
Readers who know variations can skip to [Section 1.3](#chapter02-sec-momentum).

:::{figure} figures/PathVariation.svg
:label: fig-path-variation
:alt: Position against time for an actual path, drawn solid, and three nudged paths, drawn dashed above it. At one time t, a vertical arrow labelled epsilon delta x leads from the actual path to the outermost nudged path. Arrows along the two paths show their velocities, and the nudged path is steeper.

Nudging the actual path $x$ (blue) gives a family of nearby paths
$x_\varepsilon$ (dashed), which lie farther away as the size $\varepsilon$ of
the nudge grows. At a fixed time $t$, the nudge displaces the system by
$\varepsilon\, \delta x$ (red), from $x(t)$ to $x_\varepsilon(t)$. The nudged
path has a different slope there, so the velocity (black) also changes, from
$\dot{x}$ to $\dot{x} + \varepsilon\, \delta \dot{x}$.
:::

We displace a moving system by nudging its whole path $x(t)$ along a chosen
function $\eta(t)$ ([](#fig-path-variation)), which also nudges its velocity:

(chapter02-eq-nudge)=
$$
x_\varepsilon(t) = x(t) + \varepsilon\, \eta(t)
\quad \Longrightarrow \quad
\dot{x}_\varepsilon(t) = \dot{x}(t) + \varepsilon\, \dot{\eta}(t) .
$$

The function $\eta(t)$ gives the direction of the nudge at each time, and
the number $\varepsilon$ gives its size. At $\varepsilon = 0$, we recover
the original path.

The variation $\delta A$ of any quantity $A$ is its rate of change as
the nudge grows from zero:

(chapter02-eq-delta)=
$$
\delta A = \frac{d}{d\varepsilon} A[x_\varepsilon] \Big|_{\varepsilon = 0} .
$$

The variation is a derivative with respect to $\varepsilon$, which selects the
path, not with respect to $t$, which selects an instant on it. In
[](#fig-path-variation), $\delta$ crosses from the blue path to a dashed one,
whereas $\frac{d}{dt}$ follows a single path.

Applying this definition to [](#chapter02-eq-nudge) gives the variations of
position and velocity:

(chapter02-eq-delta-velocity)=
$$
\delta x = \eta, \qquad
\delta \dot{x} = \dot{\eta} = \frac{d}{dt} \delta x .
$$

The displacement $\delta x$ is thus the nudge itself, and the variation of
the velocity is the time derivative of $\delta x$.

:::{dropdown} Why $\delta$ and $\frac{d}{dt}$ can be taken in either order
The time derivative holds $\varepsilon$ fixed and varies $t$. The variation of
$x(t)$ holds $t$ fixed and varies $\varepsilon$. Because $t$ and $\varepsilon$
vary independently, the two derivatives can be taken in either order, which is
why $\delta \dot{x} = \frac{d}{dt} \delta x$. As a derivative, $\delta$ also
obeys the sum, product and chain rules.
:::

Replacing $\eta$ by $\delta x$ in [](#chapter02-eq-nudge) writes the nudged
path and its velocity in terms of variations:

(chapter02-eq-nudged)=
$$
x_\varepsilon = x + \varepsilon\, \delta x, \qquad
\dot{x}_\varepsilon = \dot{x} + \varepsilon\, \delta \dot{x} .
$$

To compute the variation of any quantity, we substitute these two formulas
into it and differentiate with respect to $\varepsilon$. For a constrained
system such as a pendulum, we nudge the angle instead of the position, and
the same rules hold; the dropdown shows why.

:::{dropdown} Variations of a constrained system
A straight nudge $x + \varepsilon\, \eta$ would pull a pendulum bob off its
circle, whereas nudging its angle to $\theta + \varepsilon\, \delta\theta$
keeps the bob on it. For the bob at
$x = (\ell \sin\theta, -\ell \cos\theta)$, the definition
[](#chapter02-eq-delta) and the chain rule give

$$
\delta x
 = \frac{d}{d\varepsilon}
   \begin{pmatrix}
   \ell \sin(\theta + \varepsilon\, \delta\theta) \\
   -\ell \cos(\theta + \varepsilon\, \delta\theta)
   \end{pmatrix} \Big|_{\varepsilon = 0}
 = \begin{pmatrix} \ell \cos\theta \\ \ell \sin\theta \end{pmatrix}
   \delta\theta .
$$

This $\delta x$ is tangent to the circle, which is the allowed direction of
[Chapter 1](chapter01.md). The rule
$\delta \dot{x} = \frac{d}{dt} \delta x$ still holds, because the
derivatives in $\varepsilon$ and $t$ can be taken in either order. Because
the circle bends away from its tangent, [](#chapter02-eq-nudged) gains
terms in $\varepsilon^2$ and higher. Their derivatives vanish at
$\varepsilon = 0$, so they change no variation.
:::

(chapter02-sec-momentum)=
### 1.3 Momentum from d'Alembert's principle

With variations defined, we can find how the momentum of a whole robot
changes without computing its joint forces. The law $\dot{p} = F$ cannot
tell us, because it needs the joint forces on every link. In this
subsection, we use d'Alembert's principle to express the change of momentum
through one scalar, the Lagrangian $L = T - V$. The result is
[](#chapter02-eq-momentum-rate), which [Section 1.4](#chapter02-sec-interval)
integrates over a time step.

To remove the joint forces from [](#chapter02-eq-newton-momentum),
[d'Alembert's principle](#chapter01-eq-dalembert) of Chapter 1 projects
Newton's law at one instant onto an allowed displacement $\delta x$:

(chapter02-eq-dalembert)=
$$
\sum_i \big( F_i - m_i \ddot{x}_i \big) \cdot \delta x_i = 0
\qquad \text{for every allowed displacement } \delta x_i .
$$

Here $i$ runs over all particles of all bodies in the system, and $F_i$ is
the applied force on particle $i$, such as gravity. The dot product with
$\delta x_i$ is the projection: it keeps the component along $\delta x_i$,
scaled by the length of $\delta x_i$. We sum over all particles because
ideal constraint forces do zero virtual work only in total: a joint pushes
on two links with equal and opposite forces, which cancel only when both
links are counted.

To follow momentum along the path, **Lagrange's central equation** (derived in
the dropdown below) gives its rate of change along a displacement $\delta x(t)$:

(chapter02-eq-momentum-rate)=
$$
\frac{d}{dt} \Big( \sum_i m_i \dot{x}_i \cdot \delta x_i \Big)
 = \delta T - \delta V = \delta L .
$$

The sum on the left projects the system's momentum onto $\delta x(t)$, the
vector of all $\delta x_i(t)$. Its rate of change has two parts: conservative
forces contribute $-\delta V = \sum_i F_i^{\mathrm{c}} \cdot \delta x_i$, and
a time-varying $\delta x(t)$ contributes $\delta T$ (see details in the
dropdown), totaling $\delta L$ for $L = T - V$. Non-conservative forces like
motor torques and friction have no potential energy, so we restore them in
Section 2.

For a falling ball, [](#chapter02-eq-momentum-rate) is Newton's law. Let $x$
be the height of the ball, with $L = \tfrac{1}{2} m \dot{x}^2 - m g x$, and
nudge it upward by the constant $\delta x = 1$. The projected momentum is
$m \dot{x}$. The nudge leaves the velocity unchanged, so $\delta T = 0$, and
it raises the potential energy at the rate $\delta V = m g$. Equation
[](#chapter02-eq-momentum-rate) therefore reads
$\frac{d}{dt} (m \dot{x}) = -m g$, where the right side is the force of
gravity.

:::{dropdown} Derivation of Lagrange's central equation [](#chapter02-eq-momentum-rate)
We expand the left side of [](#chapter02-eq-momentum-rate) by the product
rule and show that its two terms equal $\delta T$ and $-\delta V$:

(chapter02-eq-inertia-momentum)=
$$
\frac{d}{dt} \Big( \sum_i m_i \dot{x}_i \cdot \delta x_i \Big)
 = \underbrace{\sum_i m_i \dot{x}_i \cdot \delta \dot{x}_i}_{\text{displacement changes}}
 + \underbrace{\sum_i m_i \ddot{x}_i \cdot \delta x_i}_{\text{particles accelerate}} .
$$

The first term is $\delta T$, the variation of the kinetic energy:

(chapter02-eq-delta-t)=
$$
\begin{aligned}
\delta T
 &= \frac{d}{d\varepsilon} T[x_\varepsilon] \Big|_{\varepsilon = 0}
  = \frac{d}{d\varepsilon} \sum_i \tfrac{1}{2} m_i
    \lVert \dot{x}_i + \varepsilon\, \delta \dot{x}_i \rVert^2
    \Big|_{\varepsilon = 0} \\
 &= \frac{d}{d\varepsilon} \Big(
    \sum_i \tfrac{1}{2} m_i \lVert \dot{x}_i \rVert^2
  + \varepsilon \sum_i m_i \dot{x}_i \cdot \delta \dot{x}_i
  + \varepsilon^2 \sum_i \tfrac{1}{2} m_i \lVert \delta \dot{x}_i \rVert^2
    \Big) \Big|_{\varepsilon = 0} \\
 &= \sum_i m_i \dot{x}_i \cdot \delta \dot{x}_i .
\end{aligned}
$$

The first line substitutes the nudged velocity from
[](#chapter02-eq-nudged), and the second expands the square. Differentiating
then keeps only the coefficient of $\varepsilon$: the first sum does not
depend on $\varepsilon$, and the derivative of the last is proportional to
$\varepsilon$, which is zero at $\varepsilon = 0$.

The second term is the virtual work of the conservative forces
$F_i^{\mathrm{c}}$, by d'Alembert's principle [](#chapter02-eq-dalembert)
with $F_i = F_i^{\mathrm{c}}$:

(chapter02-eq-inertia-force)=
$$
\sum_i m_i \ddot{x}_i \cdot \delta x_i
 = \sum_i F_i^{\mathrm{c}} \cdot \delta x_i .
$$

Equation [](#chapter01-eq-potential-work) of Chapter 1 then replaces that
virtual work by $-\delta V$, the potential energy that the forces use up:

(chapter02-eq-inertia-work)=
$$
\sum_i m_i \ddot{x}_i \cdot \delta x_i = -\delta V .
$$

Adding the two terms of [](#chapter02-eq-inertia-momentum) gives
$\delta T - \delta V = \delta (T - V)$, which proves
[](#chapter02-eq-momentum-rate).
:::

As a check, [](#chapter02-eq-momentum-rate) reproduces momentum conservation
whenever a nudge leaves $L$ unchanged. For a robot floating in empty space,
shifting or rotating the whole robot leaves every speed and spring length
unchanged, so $\delta L = 0$ and linear and angular momentum stay constant
(details in the dropdown below).

::::{dropdown} Verification of Lagrange's central equation [](#chapter02-eq-momentum-rate) with linear and angular momentum of a floating robot
Nudge the whole robot in one direction, so that every particle moves by the
same constant vector, $\delta x_i = \vec{a}$ ([](#fig-constant-nudge)):

:::{figure} figures/ConstantNudge.svg
:label: fig-constant-nudge
:alt: Left: position against time for one particle. The nudged path, dashed, is the actual path shifted up by the same amount at every time, and the velocity arrows on the two paths are parallel and equally long. Right: a robot of three links with a spring between its two ends, and a dashed copy shifted by the same arrow at every joint. The spring has the same length in both.

A constant nudge shifts everything by the same vector
$\varepsilon\, \vec{a}$ (red). Left: the nudged path of each particle is
parallel to its actual path, so the velocity $\dot{x}_i$ (black) is the same
on both. Right: at any one time, the robot moves without changing shape, so
its spring (green) keeps its length.
:::

Two things stay the same:

- The velocities do not change, because $\delta \dot{x}_i = \frac{d}{dt}
  \vec{a} = 0$. Hence $\delta T = 0$.
- The potential energy does not change, because there is no gravity and
  the springs inside the robot keep their lengths. Hence $\delta V = 0$.

The right side of [](#chapter02-eq-momentum-rate) is therefore zero, which
leaves

$$
\frac{d}{dt} \Big( \sum_i m_i \dot{x}_i \cdot \vec{a} \Big) = 0
\quad \Longrightarrow \quad
\sum_i m_i \dot{x}_i \ \text{is constant},
$$

because $\vec{a}$ can point in any direction. This agrees with
[Section 1.1](#chapter02-eq-newton-momentum), where the forces between
bodies cancelled in pairs.

A different nudge gives a different conserved momentum. Rotate the whole
floating robot about the origin, with a constant vector $\vec{\omega}$ along
the rotation axis, so that $\delta x_i = \vec{\omega} \times x_i$. The
rotation turns every velocity without changing its length, and it keeps the
length of every spring, so again $\delta T = \delta V = 0$. Equation
[](#chapter02-eq-momentum-rate) then gives

$$
\begin{aligned}
&\frac{d}{dt} \Big( \sum_i m_i \dot{x}_i \cdot
  (\vec{\omega} \times x_i) \Big)
 = \frac{d}{dt} \Big( \vec{\omega} \cdot
   \sum_i x_i \times m_i \dot{x}_i \Big) = 0 \\
&\quad \Longrightarrow \quad
\sum_i x_i \times m_i \dot{x}_i \ \text{is constant},
\end{aligned}
$$

which is conservation of angular momentum. In general, if a nudge leaves
$L$ unchanged, the momentum along that nudge is constant.
::::

For a simulator, the first gain of using [](#chapter02-eq-momentum-rate) is
that the single scalar $L$ determines how conservative forces change momentum.
If a nudge does change $L$, as a vertical nudge does under gravity, then
$\delta L$ is the rate at which the momentum along it changes. In both cases,
no joint force appears.

The second gain of using [](#chapter02-eq-momentum-rate) is that $L$ has the
same value in any coordinates. As in [Chapter 1](#chapter01-eq-lagrange), $T$ and $V$ are properties of the
motion: the kinetic energy of a pendulum is one number, whether we compute
it from $\dot{x}$ or from $\dot{\theta}$. The variation $\delta L$ is
therefore also the same, so a simulator can nudge independent coordinates
$q$, such as joint angles, instead of positions $x$. Every such nudge is an
allowed displacement.

(chapter02-sec-interval)=
### 1.4 The action integral and Hamilton's principle

Although [](#chapter02-eq-momentum-rate) tracks momentum from $L$ without
constraint forces, its instantaneous rate $\frac{d}{dt}$ cannot be discretized
safely. Replacing $\frac{d}{dt}$ with a finite difference breaks the exact
cancellation of momentum, bringing back the drift of Section 1.1.

To remove $\frac{d}{dt}$, we integrate [](#chapter02-eq-momentum-rate) over
$[t_0, t_1]$ and derive Hamilton's principle from the resulting scalar
integral. We first define that integral as the action integral $S$
[](#chapter02-eq-action), then equate its variation $\delta S$ to the momentum
change across the interval [](#chapter02-eq-action-momentum). Fixed-end
variations give Hamilton's principle $\delta S = 0$
[](#chapter02-eq-hamilton), which selects the true motion, while free-end
variations give momentum conservation. In [Chapter 3](chapter03.md),
approximating $S$ instead of $\frac{d}{dt}$ yields a finite-step update that
conserves momentum automatically. Readers who know Hamilton's principle can
skip to Section 2.

Integrating [](#chapter02-eq-momentum-rate) from $t_0$ to $t_1$ gives the
change of momentum over the interval that a simulator must cross:

(chapter02-eq-interval)=
$$
\Big[ \sum_i m_i \dot{x}_i \cdot \delta x_i \Big]_{t_0}^{t_1}
 = \int_{t_0}^{t_1} \delta L\, dt
 = \delta \int_{t_0}^{t_1} L\, dt .
$$

The left side, called the **boundary term**, is the momentum along
$\delta x$ at the end of the interval minus that at the start. The right
side is the variation of a single number. If a displacement
leaves that number unchanged, the momentum along it is the same at both
ends.

The integral $\int L\, dt$ on the right side is defined as the **action
integral** $S[q]$ (also called the **action** for short), written here in
independent coordinates $q$:

(chapter02-eq-action)=
$$
S[q] \triangleq \int_{t_0}^{t_1} L\big(q(t), \dot{q}(t)\big)\, dt .
$$

The brackets indicate that $S$ takes an entire path $q(t)$ on
$[t_0, t_1]$ and returns one number. It is **NOT** an action in the sense of a
robot command in control or reinforcement learning, so we use "action integral"
throughout this book to avoid confusion.

For the true motion, [](#chapter02-eq-interval) says that the variation of
the action integral $S$ equals the change of momentum along the nudge:

(chapter02-eq-action-momentum)=
$$
\delta S[q]
 = \Big[ \sum_i m_i \dot{x}_i \cdot \delta x_i \Big]_{t_0}^{t_1} .
$$

This equation has two corollaries, one for nudges that keep the ends of the
path fixed and one for nudges that move them.

The first corollary of [](#chapter02-eq-action-momentum), for fixed-end
nudges, which make the boundary term zero, is **Hamilton's principle**, also
known as the **principle of least action**:

(chapter02-eq-hamilton)=
$$
\delta S = 0
\qquad \text{for every variation } \delta q(t)
\text{ with } \delta q(t_0) = \delta q(t_1) = 0 .
$$

The condition $\delta S = 0$ selects the true motion from all paths that
join the same two ends. It says that the true motion is a **stationary**
path, where the slope [](#chapter02-eq-delta) of $S$ is zero for every nudge.
For example, a ball that leaves your hand and returns one second later could
in principle hover at the hand. Nudging the hovering path upward gives
$\delta S = -\int m g\, \delta x\, dt \neq 0$, so the ball does not hover;
only the path with $\ddot{x} = -g$ gives $\delta S = 0$ for every nudge.
Despite the name "least action", a stationary path is **NOT** necessarily a
minimum of $S$ [\[4\]](#ch02-lanczos1970).

The second corollary of [](#chapter02-eq-action-momentum) tracks momentum
for nudges that move the ends of the true motion. The boundary term then
remains, and $\delta S$ equals the change of momentum along the nudge from
$t_0$ to $t_1$. For the same ball, the constant upward nudge $\delta x = 1$
gives $\delta S = -m g\, (t_1 - t_0)$, which is the upward momentum that
gravity removes during the flight. A constant sideways nudge changes neither
$T$ nor $V$, so $\delta S = 0$ and the sideways momentum is conserved. One
scalar $S$ therefore gives a simulator both the motion and its conserved
momenta.

Using Hamilton's principle in place of d'Alembert's principle loses nothing,
because the two select the same motion. The first dropdown below proves it,
and the second checks Hamilton's principle numerically on a pendulum.

::::{dropdown} Equivalence of Hamilton's principle and d'Alembert's principle
Each principle states a condition that the true motion must satisfy:

- [D'Alembert's principle](#chapter01-eq-dalembert) checks each instant: the
  applied forces $F_i$ balance $m_i \ddot{x}_i$ along every allowed
  displacement.
- [Hamilton's principle](#chapter02-eq-hamilton) compares whole paths: no
  small nudge with fixed ends changes $S$ to first order.

We show that Hamilton's principle is both necessary and sufficient for
d'Alembert's principle. For any path and any nudge with fixed ends, $\delta S$
is the left-hand side of d'Alembert's principle added up over time:

(chapter02-eq-delta-s)=
$$
\delta S
 = \int_{t_0}^{t_1} \underbrace{\sum_i \big( F_i^{\mathrm{c}}
   - m_i \ddot{x}_i \big) \cdot \delta x_i}_{\text{left-hand side of
   d'Alembert's principle}} \, dt .
$$

Here $F_i^{\mathrm{c}}$ is the conservative force on particle $i$, the only
applied force in this section. To derive this equation, add up the variations
of $T$ and $V$ over time:

$$
\delta S
 = \int_{t_0}^{t_1} \big( \delta T - \delta V \big)\, dt
 = \int_{t_0}^{t_1} \sum_i \big( m_i \dot{x}_i \cdot \delta \dot{x}_i
   + F_i^{\mathrm{c}} \cdot \delta x_i \big)\, dt .
$$

The product rule replaces $\delta \dot{x}_i$ by $\delta x_i$:

$$
m_i \dot{x}_i \cdot \delta \dot{x}_i
 = \frac{d}{dt} \big( m_i \dot{x}_i \cdot \delta x_i \big)
 - m_i \ddot{x}_i \cdot \delta x_i .
$$

The total derivative integrates to the boundary term
$\big[ \sum_i m_i \dot{x}_i \cdot \delta x_i \big]_{t_0}^{t_1}$, which is zero
because $\delta x_i = 0$ at both ends. The remaining terms give
[](#chapter02-eq-delta-s).

**Necessary.** If d'Alembert's principle holds, the integrand of
[](#chapter02-eq-delta-s) is zero at every instant, so $\delta S = 0$ and
Hamilton's principle holds.

**Sufficient.** The converse needs more care, because an integral can be zero
while its integrand is positive at some instants and negative at others. A
nudge confined to a short time around one instant prevents this cancellation.
Suppose that a path satisfies Hamilton's principle, but that the integrand is
positive at some instant $t^*$ for some allowed displacement. By continuity,
it stays positive for a short time around $t^*$. Nudge the path along that
displacement during this short time only. The integrand is then positive
during the nudge and zero elsewhere, so $\delta S > 0$, which contradicts
$\delta S = 0$. A negative integrand fails in the same way. The integrand is
therefore zero at every instant for every allowed displacement, which is
d'Alembert's principle.
::::

::::{dropdown} Numerical check of Hamilton's principle on a pendulum
Computing the action integral $S$ of varied pendulum trajectories confirms that
$S$ is stationary at the true motion ([](#fig-stationary-action)):

:::{figure} figures/StationaryAction.svg
:label: fig-stationary-action
:alt: Left: the true motion of a pendulum over one second as a solid curve, with four dashed varied paths that share its two ends. Right: the action integral S of each path plotted against the size of the variation, a curve whose lowest point, at zero, is flat.

Varying the pendulum path between fixed endpoints changes the action integral
$S$ only at second order, so the curve of $S$ against perturbation size
$\varepsilon$ is flat at the true trajectory.
:::

For the pendulum released from 1 radian over $[0, 1]$ seconds, adding a
bump $\varepsilon \sin(\pi t)$ to the true trajectory, a family of paths as
in [](#chapter02-eq-delta), changes the action integral $S$ from 9.959 by 0.003
at $\varepsilon = 0.1$ and by 0.00003 at $\varepsilon = 0.01$. Shrinking
$\varepsilon$ by ten shrinks the change in $S$ by a hundred, showing
that the linear term $\delta S$ vanishes; the companion notebook
[chapter01_examples.ipynb](chapter01_examples.ipynb) asserts these numbers.
::::

Hamilton's principle expresses conservative motion without constraint forces
through one scalar integral $S$, ready for discretization in
[Chapter 3](chapter03.md), yet it leaves out non-conservative forces such as
motor torques, damping and friction. Because those forces have no potential
energy, they cannot sit inside $L = T - V$, so Section 2 restores them
alongside $\delta S$.

## 2. The Lagrange-d'Alembert principle

This section adds motor torques, damping and friction to Section 1 while keeping
its two results, the true motion and momentum conservation.
Section 1 derived both results from one scalar $S$, for conservative forces
only. Fixed-end variations select the motion [](#chapter02-eq-hamilton), and
moving-end variations track the momentum [](#chapter02-eq-action-momentum).
Motor torques, damping and friction have no potential energy $V$, so they cannot
enter $S$ through $L = T - V$ and need a term of their own.

The **Lagrange-d'Alembert principle** extends Hamilton's principle
[](#chapter02-eq-hamilton) by adding the virtual work of the generalized
non-conservative forces $f$ to $\delta S$:

(chapter02-eq-principle)=
$$
\begin{gathered}
\delta S[q] + \int_{t_0}^{t_1} f\big(q(t), \dot{q}(t), t\big)
 \cdot \delta q(t)\, dt = 0 \\
\text{for every variation } \delta q
\text{ with } \delta q(t_0) = \delta q(t_1) = 0 .
\end{gathered}
$$

Conservative forces enter through $L(q, \dot{q})$ inside $S[q]$, whereas
non-conservative forces enter through the virtual-work integral
$f \cdot \delta q$. When $f = 0$, [](#chapter02-eq-principle) is exactly
Hamilton's principle. When $f \neq 0$, the true motion no longer makes $S$
stationary: $\delta S$ balances the virtual work of $f$ instead of vanishing.
Marsden and Ratiu
[\[5\]](#ch02-marsden1999) state the same principle on general configuration
manifolds.

Four subsections establish the origin of this principle, its equivalence with
Lagrange's equations, its coordinate invariance and when momentum is conserved:

1. **Where does it come from?** It follows from d'Alembert's principle, and
   therefore from Newton's law (Section 2.1).
2. **Does it predict the same motion as Lagrange's equations?** Yes, the two
   are equivalent in continuous time (Section 2.2).
3. **Does it depend on the choice of coordinates?** No, so one simulator works
   for any coordinates $q$ (Section 2.3).
4. **Is momentum still conserved?** Yes, along every direction in which it was
   conserved in Section 1 and in which the non-conservative forces do no work
   (Section 2.4).

Readers who already know these answers can skip to Section 3.

### 2.1 Derivation from d'Alembert's principle

Integrating d'Alembert's principle [](#chapter01-eq-dalembert) over time, with
non-conservative forces included, produces the boundary term alongside $\delta S$
and the virtual work of $f$:

(chapter02-eq-dalembert-int)=
$$
\begin{aligned}
0 &= \int_{t_0}^{t_1} \sum_i \big( F_i^{\mathrm{c}} + F_i^{\mathrm{nc}}
     - m_i \ddot{x}_i \big) \cdot \delta x_i\, dt \\
  &= \int_{t_0}^{t_1} \sum_i \big( m_i \dot{x}_i \cdot \delta \dot{x}_i
     + F_i^{\mathrm{c}} \cdot \delta x_i \big)\, dt
     - \Big[ \sum_i m_i \dot{x}_i \cdot \delta x_i \Big]_{t_0}^{t_1}
     + \int_{t_0}^{t_1} \sum_i F_i^{\mathrm{nc}} \cdot \delta x_i\, dt \\
  &= \delta S - \Big[ \sum_i m_i \dot{x}_i \cdot \delta x_i \Big]_{t_0}^{t_1}
     + \int_{t_0}^{t_1} f \cdot \delta q\, dt .
\end{aligned}
$$

The first line splits the applied force in [](#chapter01-eq-dalembert) into
conservative and non-conservative parts, $F_i = F_i^{\mathrm{c}} +
F_i^{\mathrm{nc}}$. The second line applies the product rule
$-m_i \ddot{x}_i \cdot \delta x_i = m_i \dot{x}_i \cdot \delta \dot{x}_i -
\frac{d}{dt}(m_i \dot{x}_i \cdot \delta x_i)$ and integrates the total
derivative to the boundary term. The third line recognizes the first integral as
$\int_{t_0}^{t_1} (\delta T - \delta V)\, dt = \delta S$, because
$\sum_i m_i \dot{x}_i \cdot \delta \dot{x}_i = \delta T$ by
[](#chapter02-eq-delta-t) and
$\sum_i F_i^{\mathrm{c}} \cdot \delta x_i = -\delta V$ by
[](#chapter01-eq-potential-work). It also substitutes
$\delta x_i = \sum_j \frac{\partial x_i}{\partial q^j}\, \delta q^j$ to convert
$\sum_i F_i^{\mathrm{nc}} \cdot \delta x_i$ into $\sum_j f_j\, \delta q^j =
f \cdot \delta q$, where $f_j$ is the generalized non-conservative force
[](#chapter01-eq-generalized-force) and $f = (f_1, \dots, f_n)^\top$. Fixing
the endpoints $\delta q(t_0) = \delta q(t_1) = 0$ makes the boundary term zero
and yields the Lagrange-d'Alembert principle [](#chapter02-eq-principle).

### 2.2 Equivalence with Lagrange's equations

A path $q(t)$ satisfies the Lagrange-d'Alembert principle
[](#chapter02-eq-principle) if and only if it satisfies Lagrange's equations
[](#chapter01-eq-lagrange-vec). The principle tests a whole path against every
variation $\delta q$, whereas Lagrange's equations hold at each instant. To
compare them, we first write $\delta S$ as an integral against $\delta q$, and
then prove both directions.

The **first variation formula** writes $\delta S$ in terms of $\delta q$ alone
(derived in the dropdown below):

(chapter02-eq-variation)=
$$
\delta S[q]
 = \int_{t_0}^{t_1} \left( \frac{\partial L}{\partial q}
 - \frac{d}{dt} \frac{\partial L}{\partial \dot{q}} \right)
 \cdot \delta q\, dt
 + \left[ \frac{\partial L}{\partial \dot{q}} \cdot \delta q \right]_{t_0}^{t_1} .
$$

This formula is a calculus identity, **NOT** a law of motion: it holds for any
smooth path and any smooth variation. The bracket at the end is the
**boundary term**. It vanishes in this section because the endpoints are fixed,
and Section 2.4 lets the endpoints move to recover the momentum.

:::{dropdown} Derivation of the first variation formula [](#chapter02-eq-variation)
Varying the path $q(t)$ to $q_\varepsilon(t) = q(t) + \varepsilon\, \delta q(t)$
shifts the velocity to $\dot{q}_\varepsilon(t) = \dot{q}(t) + \varepsilon\,
\delta \dot{q}(t)$. Applying the chain rule inside $S[q] = \int_{t_0}^{t_1}
L(q, \dot{q})\, dt$ gives

$$
\delta S[q]
 = \int_{t_0}^{t_1} \left( \frac{\partial L}{\partial q} \cdot \delta q
 + \frac{\partial L}{\partial \dot{q}} \cdot \delta \dot{q} \right) dt .
$$

To eliminate $\delta \dot{q} = \frac{d}{dt} \delta q$, rewrite the second term
using the product rule (integration by parts):

$$
\frac{\partial L}{\partial \dot{q}} \cdot \delta \dot{q}
 = \frac{d}{dt} \left( \frac{\partial L}{\partial \dot{q}} \cdot \delta q \right)
 - \left( \frac{d}{dt} \frac{\partial L}{\partial \dot{q}} \right) \cdot \delta q .
$$

Integrating from $t_0$ to $t_1$ turns the total time derivative into the
boundary term $\big[\frac{\partial L}{\partial \dot{q}} \cdot \delta q\big]_{t_0}^{t_1}$
and groups the remaining terms into [](#chapter02-eq-variation).
:::

With fixed endpoints, the first variation formula turns the left-hand side of
[](#chapter02-eq-principle) into a single integral:

(chapter02-eq-residual)=
$$
\delta S[q] + \int_{t_0}^{t_1} f \cdot \delta q\, dt
 = \int_{t_0}^{t_1} \left( \frac{\partial L}{\partial q}
 - \frac{d}{dt} \frac{\partial L}{\partial \dot{q}} + f \right)
 \cdot \delta q\, dt .
$$

The parenthesis is zero exactly when Lagrange's equations
[](#chapter01-eq-lagrange-vec) hold. Both directions of the equivalence follow:

- **Lagrange's equations imply the principle.** If the parenthesis is zero at
  every instant, the integral is zero for every $\delta q$, which is
  [](#chapter02-eq-principle).
- **The principle implies Lagrange's equations.** Suppose the integral is zero
  for every $\delta q$, but some component of the parenthesis is positive at
  an interior instant. By continuity, it stays positive on a short interval
  around that instant. Choosing a smooth $\delta q$ that is positive in that
  component inside the interval, and zero everywhere else, makes the integral
  positive, which is a contradiction. The same argument excludes negative
  values, so the parenthesis is zero at every instant.

### 2.3 Coordinate invariance

The Lagrange-d'Alembert principle [](#chapter02-eq-principle) keeps the same
form under any smooth change of coordinates (proof in the dropdown below). The
reason is that the action integral $S$ and the virtual work are scalars, whose
values do not depend on the coordinates. By the equivalence of Section 2.2,
Lagrange's equations keep their form too. A simulator can therefore accept any
Lagrangian $L(q, \dot{q})$ and generalized non-conservative force $f$ without
knowing what the coordinates $q$ represent.

:::{dropdown} Proof of coordinate invariance
Let $q = \varphi(r)$ be any smooth change of coordinates and let
$D\varphi(r)$ denote its Jacobian matrix at $r$, so velocities and variations
transform as $\dot{q} = D\varphi(r)\, \dot{r}$ and
$\delta q = D\varphi(r)\, \delta r$. Defining the transformed Lagrangian
$\tilde{L}(r, \dot{r}) = L\big(\varphi(r), D\varphi(r)\, \dot{r}\big)$ and
force $\tilde{f} = D\varphi(r)^\top f$ preserves both the action integral $S$
and the virtual work:

$$
\tilde{f} \cdot \delta r
 = \big( D\varphi(r)^\top f \big) \cdot \delta r
 = f \cdot D\varphi(r)\, \delta r
 = f \cdot \delta q .
$$

Hence [](#chapter02-eq-principle) holds in $r$ if and only if it holds in $q$,
and $r(t)$ satisfies [](#chapter01-eq-lagrange-vec) with $\tilde{L}$ and $\tilde{f}$
[\[6\]](#ch02-goldstein2002).
:::

### 2.4 Momentum balance for non-conservative forces

Under non-conservative forces, momentum is not conserved in general yet may stay
conserved along specific directions. Keeping the endpoints free in
[](#chapter02-eq-dalembert-int) instead of fixing them leaves the boundary term
nonzero and yields the **momentum balance**, an equation that tracks how
momentum changes along a given direction:

(chapter02-eq-forced-momentum)=
$$
\underbrace{\Big[ \sum_i m_i \dot{x}_i \cdot \delta x_i
 \Big]_{t_0}^{t_1}}_{\text{change of momentum along } \delta x}
 = \underbrace{\delta S[q]}_{\text{as in Section 1}}
 + \underbrace{\int_{t_0}^{t_1} f \cdot \delta q\, dt}_{\text{work of motors
   and friction}} .
$$

Momentum along a variation is conserved whenever $\delta S$ and the work of $f$
both vanish. The bracket is the momentum at $t_1$ minus that at $t_0$. When
$f = 0$, this balance reduces to [](#chapter02-eq-action-momentum) of Section 1.
For a floating robot shifted sideways, $T$ and $V$ stay unchanged, so
$\delta S = \int_{t_0}^{t_1} (\delta T - \delta V)\, dt = 0$. Because every
joint angle also stays unchanged, the joint motors do no virtual work
($\int_{t_0}^{t_1} f \cdot \delta q\, dt = 0$), and the sideways momentum is
conserved even while the motors run. On a floor, friction does work along that
shift ($\int_{t_0}^{t_1} f \cdot \delta q\, dt \neq 0$) and changes the
sideways momentum. Section 3 rewrites this balance in generalized coordinates
$q$ and identifies which variations make $\delta S = 0$.

## 3. Conservation of momentum and energy

The momentum balance [](#chapter02-eq-forced-momentum) still depends on particle
momenta $m_i \dot{x}_i$, leaves conserved directions unspecified and omits
energy. A simulator works in generalized coordinates $q$ without
tracking individual particles, needs a systematic rule for which variations make
$\delta S = 0$, and must also track energy.

This section fills all three gaps by deriving balance equations that track
momentum and energy changes in arbitrary coordinates $q$ from
[](#chapter02-eq-variation):

| Quantity | Changes by | Conserved when |
|---|---|---|
| Momentum along a direction leaving $L$ unchanged | work of non-conservative forces $f$ along that direction | $f$ does zero work along that direction |
| Energy | power $f \cdot \dot{q}$ of non-conservative forces $f$[^ch02-power] | $L$ has no explicit time dependence and $f = 0$ |

[^ch02-power]: The **power** of a force is the rate at which it does work
    (transfers energy per unit time), $P = f \cdot \dot{q}$. Over a tiny time
    $dt$, the system moves by $dq = \dot{q}\, dt$, so the force does work
    $dW = f \cdot dq = (f \cdot \dot{q})\, dt$; dividing by $dt$ gives power:

    - $f \cdot \dot{q} > 0$: a motor pushing in the direction of motion adds
      energy.
    - $f \cdot \dot{q} < 0$: friction or damping opposing motion removes energy.
    - $f \cdot \dot{q} = 0$: a force perpendicular to velocity (or $f = 0$) does
      no work and leaves energy unchanged.

We deliver these laws in three steps: Section 3.1 rewrites momentum in
coordinates $q$ via endpoint derivatives of $S$, Section 3.2 identifies the
directions that leave $L$ unchanged (Noether's theorem), and Section 3.3
derives energy balance when $L$ has no explicit time dependence. Readers who
already know conjugate momentum, Noether's theorem and energy balance in
Lagrangian mechanics can skip to Section 4.

### 3.1 Conjugate momentum and endpoint derivatives

To rewrite momentum in coordinates $q$ without tracking $\dot{q}$, we express
it as the velocity derivative $p = \frac{\partial L}{\partial \dot{q}}$ of the
Lagrangian, then as endpoint derivatives of the action integral $S$. The
momentum balance [](#chapter02-eq-forced-momentum) uses particle momenta
$m_i \dot{x}_i$; the first form replaces these in continuous time, and the
second removes $\dot{q}$ altogether so [Chapter 3](chapter03.md) can define
momentum from configurations alone. Readers who already know conjugate momentum
can skip to Section 3.2.

When the endpoints of a conservative solution are allowed to move, the first
variation formula [](#chapter02-eq-variation) leaves only its boundary term:

(chapter02-eq-boundary)=
$$
\delta S = \left[ \frac{\partial L}{\partial \dot{q}}
 \cdot \delta q \right]_{t_0}^{t_1} .
$$

With $f = 0$, Lagrange's equations [](#chapter01-eq-lagrange-vec) make the
integral in [](#chapter02-eq-variation) identically zero. Comparing this
boundary term with [](#chapter02-eq-action-momentum) shows that
$\frac{\partial L}{\partial \dot{q}} \cdot \delta q$ plays the exact same role
as the particle momentum pairing $\sum_i m_i \dot{x}_i \cdot \delta x_i$.

The velocity derivative $\frac{\partial L}{\partial \dot{q}}$ in that boundary
term defines the **conjugate momentum** $p$:

(chapter02-eq-momentum)=
$$
p \triangleq \frac{\partial L}{\partial \dot{q}}(q, \dot{q}) .
$$

Here *conjugate* means paired: each component $p_j = \frac{\partial L}{\partial
\dot{q}^j}$ is the momentum paired with coordinate $q^j$ in the dot product
$p \cdot \delta q$. In Cartesian coordinates with
$L = \tfrac{1}{2} m \lVert \dot{x} \rVert^2 - V(x)$, this formula gives the
linear momentum $p = m \dot{x}$. For the pendulum,
$L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$ gives the
angular momentum $p = m \ell^2 \dot{\theta}$ about the pivot. For a robot arm
with $T = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q}$, it gives
$p = M(q)\, \dot{q}$.

Viewing the action integral $S$ of a conservative solution as a function of its
endpoints turns [](#chapter02-eq-boundary) into a velocity-free formula for $p$:

(chapter02-eq-endpoints)=
$$
\frac{\partial S}{\partial q_1} = p(t_1), \qquad
\frac{\partial S}{\partial q_0} = -p(t_0) .
$$

For a sufficiently short time interval $[t_0, t_1]$, a unique conservative
solution connects $q_0 = q(t_0)$ to $q_1 = q(t_1)$, so evaluating $S[q]$ on
that solution defines a function $S(q_0, q_1)$. Perturbing the endpoints by
$\delta q_0$ and $\delta q_1$ shifts the trajectory to a neighbouring
solution, and [](#chapter02-eq-boundary) becomes $\delta S = p(t_1) \cdot
\delta q_1 - p(t_0) \cdot \delta q_0$, whose coefficients are
[](#chapter02-eq-endpoints). For a free particle of mass $m$ moving at
constant velocity $v = (x_1 - x_0)/(t_1 - t_0)$, the action integral is
$S(x_0, x_1) = \tfrac{1}{2} m (x_1 - x_0)^2 / (t_1 - t_0)$, and differentiating
gives $\partial S/\partial x_1 = m v$ and $\partial S/\partial x_0 = -m v$.
Unlike standard ODE solvers that step $(q_k, \dot{q}_k)$ forward, a variational
integrator in [Chapter 3](chapter03.md) approximates $S(q_0, q_1)$ by a
discrete Lagrangian $L_d(q_k, q_{k+1})$ depending only on configurations, and
defines discrete momentum by taking these exact same endpoint derivatives.

Rewriting Lagrange's equations [](#chapter01-eq-lagrange-vec) in terms of $p$
separates physical forces from coordinate curvature:

(chapter02-eq-pdot)=
$$
\dot{p} = \frac{\partial L}{\partial q} + f
 = -\frac{\partial V}{\partial q} + \frac{\partial T}{\partial q} + f .
$$

In Cartesian coordinates, $T$ depends only on velocity, so $\frac{\partial
T}{\partial q} = 0$ and [](#chapter02-eq-pdot) reduces to $\dot{p} =
-\nabla V + f$. In curved coordinates, the coordinate basis vectors turn as
the body moves, producing the extra term $\frac{\partial T}{\partial q}$;
in polar coordinates, $T = \tfrac{1}{2} m (\dot{r}^2 + r^2 \dot{\theta}^2)$
yields the radial centrifugal term $\frac{\partial T}{\partial r} = m r
\dot{\theta}^2$. Although individual components of $p$ depend on the
coordinates, the pairing $p \cdot \delta q$ is coordinate-invariant: under
$q = \varphi(r)$, the chain rule gives $\tilde{p} = \frac{\partial
\tilde{L}}{\partial \dot{r}} = D\varphi(r)^\top p$, so $\tilde{p} \cdot
\delta r = p \cdot D\varphi(r)\, \delta r = p \cdot \delta q$.

### 3.2 Momentum balance and Noether's theorem

The preceding subsection defined conjugate momentum $p$, yet individual
components $p_j$ are not conserved when forces couple coordinates or
coordinates curve. To identify which momentum combinations stay conserved
in arbitrary coordinates—and how non-conservative forces change them—we
turn to Noether's theorem, which links every continuous symmetry of
$L$ to a momentum balance through the boundary term of
[](#chapter02-eq-variation).

A **symmetry** is a smooth family of maps $\Phi_s$ with infinitesimal
**generator** $\xi(q)$ that leaves the Lagrangian $L$ unchanged:

(chapter02-eq-symmetry)=
$$
L\big(\Phi_s(q), D\Phi_s(q)\, \dot{q}\big) = L(q, \dot{q})
\qquad \text{for all } s \in \mathbb{R} .
$$

Here $s$ parametrizes the transformation with $\Phi_0(q) = q$,
$D\Phi_s(q)\, \dot{q}$ is the transformed velocity, and the generator
$\xi(q) = \left.\frac{d}{ds} \Phi_s(q)\right|_{s=0}$ records the
infinitesimal displacement of each coordinate per unit of $s$. The
simplest symmetry is a coordinate $q^j$ absent from $L$
($\frac{\partial L}{\partial q^j} = 0$), where $\Phi_s$ shifts
$q^j \mapsto q^j + s$ and $\xi$ is the $j$-th unit vector; for a thrown
ball with $L = \tfrac{1}{2} m (\dot{x}^2 + \dot{z}^2) - m g z$,
horizontal translation is a symmetry and vertical translation is not.

A symmetry can also move several coordinates together, as for two bodies
that push each other apart on ice ([](#fig-momentum-exchange)):

:::{figure} figures/MomentumExchange.svg
:label: fig-momentum-exchange
:alt: Three drawings of a body of 60 kilograms and a body of 20 kilograms on ice. Before, both are at rest. During the push, equal and opposite forces act on them. After, the heavy body moves left at 1 metre per second and the light body moves right at 3 metres per second, so their momenta are equal and opposite.

When two isolated bodies interact through a potential depending only on
their relative position, translation symmetry keeps their total momentum
$p_1 + p_2$ constant.
:::

Two bodies on ice interacting through a potential $V(x_1 - x_2)$ that
depends only on their separation have $L = \tfrac{1}{2} m_1 \dot{x}_1^2 +
\tfrac{1}{2} m_2 \dot{x}_2^2 - V(x_1 - x_2)$, which is invariant under the
joint shift $\Phi_s(x_1, x_2) = (x_1 + s, x_2 + s)$ with generator $\xi =
(1, 1)$. Similarly, a particle in the plane under a central potential
$V(x^2 + y^2)$ is invariant under rotations about the origin, whose
generator is $\xi(x, y) = (-y, x)$.

Varying a solution along the symmetry generator $\xi(q)$ delivers the
integral form of **Noether's theorem** from the momentum balance
[](#chapter02-eq-forced-momentum):

(chapter02-eq-noether-int)=
$$
p(t_1) \cdot \xi\big(q(t_1)\big) - p(t_0) \cdot \xi\big(q(t_0)\big)
 = \int_{t_0}^{t_1} f \cdot \xi(q)\, dt .
$$

Because [](#chapter02-eq-symmetry) keeps $L$ constant along the family of
paths $\Phi_s(q(t))$, the action integral $S[\Phi_s(q)]$ does not depend on $s$,
so its first-order change $\delta S$ is zero for $\delta q(t) = \xi(q(t))$.
Setting $\delta S = 0$ and $\delta q = \xi(q)$ in the first variation formula
[](#chapter02-eq-variation) along a solution of [](#chapter01-eq-lagrange-vec)
gives [](#chapter02-eq-noether-int), which is the momentum balance
[](#chapter02-eq-forced-momentum) written in coordinates $q$ using
[](#chapter02-eq-momentum). The
endpoints of $\delta q = \xi(q)$ do **NOT** vanish; that nonzero boundary
term is what produces the momentum balance.

Differentiating [](#chapter02-eq-noether-int) with respect to the end
time $t_1$ yields the instantaneous momentum balance:

(chapter02-eq-noether)=
$$
\frac{d}{dt} \big( p \cdot \xi(q) \big) = f \cdot \xi(q) .
$$

The scalar $p \cdot \xi(q)$ is the momentum along the symmetry: $p_1 + p_2$
for the two bodies on ice, $m (x \dot{y} - y \dot{x})$ for planar
rotations, and $p_j$ when $\partial L/\partial q^j = 0$. Whenever no
non-conservative force does work along the symmetry ($f \cdot \xi = 0$),
that momentum is conserved. A robot floating in space has a Lagrangian
invariant under all rigid translations and rotations, and its internal
joint motors do zero work on rigid motions of the whole robot, so both
linear and angular momentum stay constant. By contrast, a pendulum's
Lagrangian depends on $\theta$ through $\cos\theta$, so it has no
rotational symmetry and does not conserve angular momentum. In
[Chapter 3](chapter03.md), repeating this boundary-term derivation on a
discrete action $S_d$ proves the exact discrete counterpart of
[](#chapter02-eq-noether-int) at any time step $h$.

### 3.3 Energy balance

Noether's theorem derived momentum balance from spatial symmetries, yet a
simulator also needs an energy balance valid for any time-independent
Lagrangian $L(q, \dot{q})$. For a natural system $L = T - V$ whose
kinetic energy $T = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q}$ is
quadratic in $\dot{q}$, the conjugate momentum is $p = M(q)\, \dot{q}$, so
$p \cdot \dot{q} - L = 2T - (T - V) = T + V$. Using
$E = p \cdot \dot{q} - L$, we extend energy balance to any
time-independent Lagrangian in arbitrary coordinates and show that $E$
changes only by the power of non-conservative forces.

Along any solution of [](#chapter01-eq-lagrange-vec), the energy $E$
changes solely by the power of non-conservative forces:

(chapter02-eq-energy)=
$$
E = p \cdot \dot{q} - L, \qquad \frac{dE}{dt} = f \cdot \dot{q} .
$$

Differentiating $E$ in time gives $\frac{dE}{dt} = \dot{p} \cdot \dot{q} +
p \cdot \ddot{q} - \frac{\partial L}{\partial q} \cdot \dot{q} -
\frac{\partial L}{\partial \dot{q}} \cdot \ddot{q}$. The second and fourth
terms cancel by [](#chapter02-eq-momentum), and substituting $\dot{p} -
\frac{\partial L}{\partial q} = f$ from [](#chapter01-eq-lagrange-vec) leaves
$f \cdot \dot{q}$. When $f = 0$, conservative forces only transfer energy
between $T$ and $V$ and total energy stays constant; motors add energy when
$f \cdot \dot{q} > 0$, while friction and damping remove it when $f \cdot
\dot{q} < 0$. A proof in the dropdown derives [](#chapter02-eq-energy)
directly from time-shift symmetry of the action integral $S$.

:::{dropdown} Energy balance from time-shift symmetry of the action integral $S$
When $L(q, \dot{q})$ does not depend explicitly on $t$, shifting a
trajectory $q(t)$ forward in time by a small constant $\varepsilon$ shifts
both the path and the integration interval:

$$
\int_{t_0}^{t_1} L\big(q(t + \varepsilon), \dot{q}(t + \varepsilon)\big)\, dt
 = \int_{t_0 + \varepsilon}^{t_1 + \varepsilon}
   L\big(q(u), \dot{q}(u)\big)\, du .
$$

Differentiating the right-hand side at $\varepsilon = 0$ gives
$[L]_{t_0}^{t_1}$. Differentiating the left-hand side uses the variation
$\delta q = \dot{q}$ in [](#chapter02-eq-variation), which along a solution
of [](#chapter01-eq-lagrange-vec) equals $-\int_{t_0}^{t_1} f \cdot \dot{q}\, dt +
[p \cdot \dot{q}]_{t_0}^{t_1}$. Equating the two derivatives yields

$$
\big[ p \cdot \dot{q} - L \big]_{t_0}^{t_1}
 = \int_{t_0}^{t_1} f \cdot \dot{q}\, dt ,
$$

and differentiating with respect to $t_1$ recovers
[](#chapter02-eq-energy).
:::

## 4. Summary

This chapter traced momentum and energy conservation to a single scalar
integral that [Chapter 3](chapter03.md) can discretize directly:

1. **Momentum drift in naive discretization.** Discretizing instantaneous laws
   ([](#chapter02-eq-newton-momentum) or [](#chapter01-eq-lagrange-vec)) breaks
   momentum conservation and makes a floating robot drift:

   $$
   \dot{p} = F, \qquad
   \frac{d}{dt} \frac{\partial L}{\partial \dot{q}}
    - \frac{\partial L}{\partial q} = f .
   $$

2. **Path variations and Lagrange's central equation.** Nudging whole paths
   with the variation $\delta$ ([](#chapter02-eq-delta)) turns d'Alembert's
   principle into Lagrange's central equation
   ([](#chapter02-eq-momentum-rate)), giving the momentum rate from $L$ without
   constraint forces:

   $$
   \frac{d}{dt} \Big( \sum_i m_i \dot{x}_i \cdot \delta x_i \Big)
    = \delta T - \delta V = \delta L .
   $$

3. **The action integral.** Integrating over $[t_0, t_1]$ removes
   $\frac{d}{dt}$ and equates the change of momentum
   ([](#chapter02-eq-action-momentum)) to the variation of the action integral
   $S$ ([](#chapter02-eq-action)):

   $$
   S[q] \triangleq \int_{t_0}^{t_1} L\big(q(t), \dot{q}(t)\big)\, dt, \qquad
   \delta S[q] = \Big[ \sum_i m_i \dot{x}_i \cdot \delta x_i \Big]_{t_0}^{t_1} .
   $$

4. **Hamilton's principle (principle of least action).** Fixing the path
   endpoints sets the boundary term to zero ([](#chapter02-eq-hamilton)):
   the true conservative motion is a stationary path of $S$ (not necessarily
   a minimum), recovering d'Alembert's principle [](#chapter01-eq-dalembert)
   for conservative forces:

   $$
   \delta S = 0
   \qquad \text{for every variation } \delta q(t)
   \text{ with } \delta q(t_0) = \delta q(t_1) = 0 .
   $$

5. **The Lagrange-d'Alembert principle.** Adding the virtual work of
   non-conservative forces $f$ (motors, damping and friction) to $\delta S$
   extends Hamilton's principle ([](#chapter02-eq-principle)). The result is
   equivalent to Lagrange's equations [](#chapter01-eq-lagrange-vec):

   $$
   \delta S[q] + \int_{t_0}^{t_1} f \cdot \delta q\, dt = 0
   \qquad \text{for every variation } \delta q(t)
   \text{ with } \delta q(t_0) = \delta q(t_1) = 0 .
   $$

   Letting the endpoints of the true motion move gives the momentum balance
   ([](#chapter02-eq-forced-momentum)), which conserves momentum along any
   variation where $\delta S = 0$ and $f$ does no virtual work:

   $$
   \Big[ \sum_i m_i \dot{x}_i \cdot \delta x_i \Big]_{t_0}^{t_1}
    = \delta S[q] + \int_{t_0}^{t_1} f \cdot \delta q\, dt .
   $$

6. **Conjugate momentum, Noether's theorem and energy balance.** Keeping the
   endpoint boundary term defines conjugate momentum $p$
   ([](#chapter02-eq-momentum)) as an endpoint derivative of $S$
   ([](#chapter02-eq-endpoints)) and yields Noether's momentum balance
   ([](#chapter02-eq-noether)) and energy balance ([](#chapter02-eq-energy))
   in any coordinates:

   $$
   p = \frac{\partial L}{\partial \dot{q}}, \qquad
   \frac{\partial S}{\partial q_1} = p(t_1), \qquad
   \frac{\partial S}{\partial q_0} = -p(t_0),
   $$

   $$
   \frac{d}{dt} \big( p \cdot \xi(q) \big) = f \cdot \xi(q), \qquad
   E = p \cdot \dot{q} - L, \qquad
   \frac{dE}{dt} = f \cdot \dot{q} .
   $$

**Where this leads.** In [Chapter 3](chapter03.md), replacing the action
integral $S$ by a sum produces the discrete counterpart of every result in this
chapter. In [Chapter 4](chapter04.md), taking the small-step limit $h \to
0$ recovers Newton's second law, the manipulator equation and the
elimination of ideal constraint forces from the discrete equations, and in
[Chapter 5](chapter05.md), quadrature rules for $L_d$ produce classical
symplectic integrators.

(chapter02-references)=
## 5. References

(ch02-marsden2001)=
\[1\] J. E. Marsden and M. West,
["Discrete mechanics and variational
integrators"](https://doi.org/10.1017/S096249290100006X), *Acta Numerica*,
10:357–514, 2001. Derives variational integrators and discrete conservation
laws by discretizing Hamilton's principle directly.

(ch02-mujoco)=
\[2\] Google DeepMind, [*MuJoCo documentation:
Computation*](https://mujoco.readthedocs.io/en/stable/computation/index.html).
Integrators of MuJoCo and the choice of time step. The notebook of this
chapter uses version 4.2.0.

(ch02-drake)=
\[3\] R. Tedrake and the Drake Development Team, [*Drake: Model-based design
and verification for robotics*](https://drake.mit.edu). The header
`multibody_plant.h` documents the discrete update of `MultibodyPlant`.

(ch02-lanczos1970)=
\[4\] C. Lanczos, *The Variational Principles of Mechanics*, 4th ed.,
University of Toronto Press, 1970. The principles of virtual work,
d'Alembert, Lagrange and Hamilton, with their history.

(ch02-marsden1999)=
\[5\] J. E. Marsden and T. S. Ratiu,
[*Introduction to Mechanics and Symmetry*](https://doi.org/10.1007/978-0-387-21792-5),
2nd ed., Springer, 1999. Variational principles, momentum and symmetry on
configuration manifolds.

(ch02-goldstein2002)=
\[6\] H. Goldstein, C. Poole, and J. Safko, *Classical Mechanics*, 3rd ed.,
Addison-Wesley, 2002. Derivation of the Euler-Lagrange equations and their
invariance under changes of coordinates.

---

Previous: [Chapter 1: Newton's second law and Lagrange's equations](chapter01.md).
Next: [Chapter 3: The discrete variational principle](chapter03.md).
