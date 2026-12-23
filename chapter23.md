---
numbering:
  enumerator: 23.%s
---
# Chapter 23: A falling block, a rocking block and a two-finger grasp

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulated grasp can look perfect for a minute and fail after five. Two
fingers hold a cube of 0.2 kg. Under one contact model of [Chapter
20](chapter20.md), the cube stays where it is. Under another, it sinks by 0.1
mm per second, which nobody sees in a short animation, and after five minutes
it drops out of the hand. Nothing in the program is wrong. The user has chosen
a model without knowing what it does to a grasp.

In this chapter, we run the code of [Chapter 22](chapter22.md) on four
experiments with known outcomes. A block falls and comes to rest, a block
slides to rest, a block rocks from edge to edge, and two fingers hold a cube.
We compare each run with an exact solution or an energy balance, and we then
look for the limits of the method. We assume Chapters 18 to 22. Every number
comes from the companion notebook
[chapter23_examples.ipynb](chapter23_examples.ipynb), which asserts it.
Readers who only want the limits can skip to Section 6.

## 1. Systems and parameters

Each experiment tests one claim of Part IV. The falling block tests the
energy balance of contacts, the sliding block tests friction, and the
rocking block tests impacts. The grasp tests the contact models, because they
differ most where friction has to hold a load.

Four systems cover impact, sliding, rolling over an edge and sticking:

| System | Bodies | Start | Reference |
|---|---|---|---|
| Falling block | 1 kg, 0.2 × 0.2 × 0.1 m | centre at 0.6 m, tilted, 2.3 rad/s, 0.54 m/s sideways | energy balance |
| Sliding block | the same block | 1 m/s on a square face | distance $v^2 / (2 \mu g)$ |
| Rocking block | 1 kg, 0.1 × 0.1 × 0.3 m | tilted by 0.2 rad over one edge | impact rule of Housner |
| Grasp | cube of 0.2 kg and 0.06 m, two fingers of 0.05 kg | at rest | statics |

The friction coefficient is $\mu = 0.5$, gravity is 9.81 m/s², and the step is
$h = 0.01$ s unless stated otherwise. A floor contact is one of the eight
corners of a block (`BoxOnFloor`). A finger is a ball of 1 cm radius on a
slider (`SpheresOnBox` and `Slider`), and a force pushes it toward the cube.
All runs use the exponential map and the trapezoidal rule.

The reference model is exact Coulomb friction, solved by the interior-point
method of [Chapter 21](chapter21.md). Every run checks the error that
`contact_rollout` returns with the trajectory. Unless the text says otherwise,
the contact law holds to $10^{-7}$ m/s in every step.

## 2. A block that falls and comes to rest

A falling block passes through every state of a contact within one second. Its
corners hit the floor, slide, stick, lift off and hit again, and at the end
the block has to lie still. We want to know which features of such a
simulation we can trust. Below, we look first at the energy of one fall and
then at the outcome of many. Readers who want an experiment with an exact
solution can skip to Section 3.

The energy is constant in the air, falls at every impact and is constant again
at the end ([](#fig-falling-block)). It starts at 6.04 J, and the first corner
touches the floor after 0.30 s. While the block turns about a corner, the
energy can rise by up to $1.2 \times 10^{-4}$ J in one step of 10 ms, and by a
third of this in one of 5 ms. The discretization causes these gains, and they
vanish against the losses. No corner enters the floor by more than the
rounding error. After 1.2 s, the block lies still, and its energy equals the
potential energy of the final pose.

:::{figure} figures/FallingBlock.svg
:label: fig-falling-block
:alt: Top: six poses of a flat block at 0, 0.3, 0.4, 0.55, 0.75 and 1.1 seconds. It turns in the air, lands on a corner at 0.3 seconds, tumbles and comes to rest on a square face. Bottom: the energy is constant at 6 joules until 0.3 seconds, falls in steps at the impacts and stays constant at the end, at 1 joule for a step of 10 milliseconds and at 0.5 joule for a step of 5 milliseconds.

The block lands on a corner and tumbles, and its energy falls only when a
corner hits the floor or slides.
:::

The final pose of one fall depends on the step. With $h = 10$ ms, the block
ends on a narrow side with an energy of 0.98 J, and with $h = 5$ ms, it ends
on a square face with 0.49 J. After 0.6 s, the block stands almost upright on
an edge. To pass over this edge, it needs an energy of 1.097 J. It has 1.089 J
in the first run, so it falls back, and 1.105 J in the second run. The final
face of a thrown die depends on its start in the same way
[\[1\]](#ch23-strzalko2010). Neither run is wrong, and a comparison of two
simulators on a single fall says little about their quality.

The distribution of many falls is stable. We drop the block 480 times from
0.4 m with random attitudes and random angular velocities, and we count the
falls that end on a square face:

| Step | 10 ms | 5 ms | 2.5 ms | 1.25 ms |
|---|---|---|---|---|
| Falls that end on a square face | 57.7% | 59.6% | 61.3% | 61.0% |

The fraction settles when the step decreases. From 2.5 to 1.25 ms, it changes
by 0.3 points, which is less than its standard error of 2.2 points. About 3
percent of the falls change their outcome when the step is halved from 10 ms.
A user who trains or tests a controller on tumbling objects needs this
distribution and not a single trajectory. These runs use operator splitting
with 300 iterations, and the residual of every step stays below 20 mm/s.

A fall combines all effects of contact and has no exact solution. The next two
experiments isolate one effect each.

## 3. A block that slides to rest

A sliding block tests the magnitude and the direction of friction. A block
that slides without spin stops after a known distance. A block that also spins
has corners that move in different directions, and each corner needs its own
friction force. We want to see both cases come to rest correctly.

Four starts with the same speed of 1 m/s and different spins give:

| Spin at the start | Distance | Sliding stops | Spinning stops |
|---|---|---|---|
| 0 | 0.102 m | 0.20 s | |
| 5 rad/s | 0.111 m | 0.22 s | 0.22 s |
| 10 rad/s | 0.138 m | 0.25 s | 0.25 s |
| 20 rad/s | 0.210 m | 0.33 s | 0.33 s |

Without spin, the distance agrees with $v^2 / (2 \mu g) = 0.1019$ m to 0.04
mm. The friction force is constant during the motion, and the trapezoidal rule
is exact for a constant force. The remaining difference is the distance of the
last step, in which friction stops the block at once.

Spin makes the block slide farther. Friction opposes the velocity of each
corner. When the block spins fast, opposite corners move in almost opposite
directions, and so do the friction forces on them. The sum of the four forces
is small, and the centre loses speed slowly. The block with 20 rad/s slides
twice as far as the one without spin.

Sliding and spinning stop in the same step. Neither the model nor the code
contains a rule for this. Farkas and coauthors found the same behaviour for
sliding discs in theory and experiment [\[2\]](#ch23-farkas2003). It arises
because friction acts on the velocity of each contact point and not on the
velocity of the centre.

The block keeps its four contacts while it slides. A rocking block exchanges
them at every impact.

## 4. A block that rocks from edge to edge

Every step of a walking robot is an impact in which one contact takes over
from another. The simplest system of this kind is a tall block that leans over
one edge. It falls back, lands on the opposite edge and leans to the other
side. We want to know how accurately the simulation reproduces the loss of
energy at such an exchange, since it decides how long the block rocks.

Between two impacts, the block is an inverted pendulum about one edge. An
impact multiplies its angular velocity by a constant factor
[\[3\]](#ch23-housner1963):

(chapter23-eq-rocking)=
$$
\ddot{\theta} = -p^2 \sin(\alpha - \theta), \quad p^2 = \frac{3 g}{4 R},
\qquad
\lvert \dot{\theta}^{+} \rvert = r\, \lvert \dot{\theta}^{-} \rvert, \quad
r = 1 - \tfrac{3}{2} \sin^2 \alpha .
$$

Here $\theta$ is the tilt and $R$ is the distance from an edge to the centre.
The angle $\alpha$ lies between this line and the side of the block. The signs
$-$ and $+$ mark the values before and after the impact. Below, we compare
these equations with the simulation, which does not know them. The derivation
is in the dropdown. Readers who accept that an impact costs accuracy can skip
to Section 5.

:::{dropdown} Derivation of the impact rule
The moment of inertia of a rectangle about its centre is $\tfrac{1}{3} m R^2$,
because $\tfrac{1}{12} m (a^2 + b^2)$ with the sides $a$ and $b$ equals
$\tfrac{1}{12} m (2 R)^2$. About an edge, it is
$\tfrac{1}{3} m R^2 + m R^2 = \tfrac{4}{3} m R^2$. The weight has the lever
arm $R \sin(\alpha - \theta)$ and turns the block back, so
$\tfrac{4}{3} m R^2\, \ddot{\theta} = -m g R \sin(\alpha - \theta)$.

At the impact, the new edge receives an impulse, which has no moment about
this edge. The old edge lifts off without an impulse. The angular momentum
about the new edge is therefore conserved. Before the impact, the centre moves
on a circle about the old edge with the speed $R\, \dot{\theta}^-$. The radii
from the two edges to the centre enclose the angle $2 \alpha$, so the angular
momentum about the new edge is
$\big( \tfrac{1}{3} + \cos 2 \alpha \big) m R^2\, \dot{\theta}^-$. After the
impact, it is $\tfrac{4}{3} m R^2\, \dot{\theta}^+$. Their equality gives

$$
r = \tfrac{1}{4} (1 + 3 \cos 2 \alpha) = 1 - \tfrac{3}{2} \sin^2 \alpha .
$$
:::

Each impact takes 28 percent of the kinetic energy of the block. Its constants
are $\alpha = 0.322$ rad, $p = 6.82$ s$^{-1}$ and $r = 0.85$. The tilts become
smaller and the impacts follow each other faster, as for the bouncing ball of
[Chapter 18](chapter18.md).

The simulation finds the impact rule from the contact law alone
([](#fig-rocking-block)). No line of the code mentions an edge or the factor
$r$. When the second edge lands, its impulses stop it. The first edge then has
a velocity away from the floor, its impulses are zero, and the block turns
about the second edge.

:::{figure} figures/RockingBlock.svg
:label: fig-rocking-block
:alt: Left: a tall block leans over its lower right edge by the angle theta. Its weight acts at the centre, at the distance R from the edge, and the line to the centre makes the angle alpha with the side of the block. Right: the tilt against time. The exact curve swings between both sides with falling amplitude, 0.2, 0.12, 0.08 and 0.06 radians. The curve for a step of 2.5 milliseconds stays close to it. The curve for 10 milliseconds has smaller amplitudes and comes to rest after 0.7 seconds.

A step of 10 ms damps the rocking motion, and smaller steps approach the exact
curve.
:::

The simulated tilt loses accuracy at the first impact:

| | Exact | $h = 10$ ms | 5 ms | 2.5 ms | 1.25 ms |
|---|---|---|---|---|---|
| First impact | 0.239 s | 0.240 s | 0.239 s | 0.239 s | 0.239 s |
| Second impact | 0.553 s | 0.477 s | 0.500 s | 0.529 s | 0.545 s |
| Largest tilt between them | 0.123 rad | 0.081 rad | 0.095 rad | 0.111 rad | 0.119 rad |

The simulation resolves an impact only to within one step, which costs energy.
In the step in which the second edge lands, its impulses already carry part of
the weight. Until the true time of the impact, up to 10 ms later, the first
edge should carry it. The force on the first edge pushes this edge up and
thereby turns the block forward. Without this force, the block loses speed.
With $h = 10$ ms, the angular velocity after the first impact is 1.45 rad/s
instead of 1.72 rad/s. Averaged over many initial tilts, the error of the next
tilt is 0.038, 0.021 and 0.010 rad for steps of 10, 5 and 2.5 ms. An impact
thus reduces the order of the method from two to one.

The remedy is a smaller step or a method that finds the time of the impact.
[Chapter 28](chapter28.md) places a node of the trajectory at the impact, so
that the action is stationary for its time as well.

The rocking block has lost its energy through exchanges of contacts. A grasp
must keep its contacts for minutes.

## 5. A cube between two fingers

Two fingers can hold a cube only by friction. This is the experiment in which
the contact models of Chapter 20 differ most, because a grasp adds up the
smallest sliding velocity over its whole duration. We want to know how hard
the fingers have to press and how fast the cube sinks under each model.

Three formulas give the smallest force of the fingers and the creep of the
damper and of the barrier:

(chapter23-eq-creep)=
$$
2 \mu N \geq m g, \quad
\lVert w_t \rVert_{\text{damper}} = \frac{f_t}{d_t}, \quad
\lVert w_t \rVert_{\text{barrier}} = \frac{t}{h}\,
\frac{f_t}{\mu^2 N^2 - f_t^2}, \quad f_t = \frac{m g}{2} .
$$

Here $N$ is the force of a finger, $f_t$ is the friction force that each
finger has to supply, $d_t$ is the tangential damping of a compliant contact,
and $t$ is the barrier parameter ([](#fig-finger-grasp), left). Below, we
check the three formulas. Readers who only need the choice of a model can go
to the table of this section.

The simulation reproduces the limit of the inequality. For a cube of 0.2 kg,
the fingers must press with 1.962 N. With $N = 1.95$ N, the cube falls by 4.8
mm in 0.4 s, and with $N = 1.90$ N by 24.8 mm. Both values agree with a
fall at the acceleration $g - 2 \mu N / m$ to $10^{-6}$ mm. With $N = 1.97$ N,
the cube stays where it is.

The creep of the damper and of the barrier follow from their contact laws. A
damper produces a friction force only when the contact slides, with the
velocity $f_t / d_t$ (Section 5 of Chapter 20). For the barrier, the two
equations [](#chapter21-eq-path) have the solution $\lVert w_t \rVert = t\,
\lVert \lambda_t \rVert / (\mu^2 \lambda_n^2 - \lVert \lambda_t
\rVert^2)$, and the impulses are $\lambda_n = h N$ and $\lVert \lambda_t
\rVert = h f_t$.

A grasp of 10 s with $N = 3$ N separates the models:

| Contact model | Parameter | Sinks in 10 s, $h = 10$ ms | $h = 5$ ms |
|---|---|---|---|
| Exact Coulomb friction | | 0 | 0 |
| Convex contact | | 0 | 0 |
| Spring and damper | $d_t = 10^4$ N s/m | 0.98 mm | 0.98 mm |
| Spring and damper | $d_t = 10^6$ N s/m | 0.0098 mm | 0.0098 mm |
| Barrier | $t = 10^{-6}$ J | 0.76 mm | 1.52 mm |

The rigid models hold the cube without creep. The entries 0 stand for less
than $10^{-9}$ mm. Convex contact is as good as exact friction here, because
the two models differ only for sliding contacts. A grasp that never slides can
therefore use the convex problem, which is easier to solve.

The compliant models need a damping that suits the duration of the grasp. With
$d_t = 10^6$ N s/m, the cube sinks by 1 mm in 17 minutes, and Newton's method
still solves every step to $10^{-11}$ m/s. The barrier creeps faster when the
step decreases, since the impulses shrink with $h$ and $t$ does not. A user
who halves the step has to halve $t$ as well.

The cube hung still between the fingers. Moving loads and other parameters
reveal the limits of the method.

## 6. Failure modes and trade-offs

The experiments so far succeeded because their parameters stayed within limits
that we did not state. We now cross these limits one at a time. Each failure
looks like physics in an animation, and each has a cause that a user can
remove.

A spring bounces when the step is small enough to resolve it. A block that
lands flat with 1 m/s rebounds with these speeds:

| Damping of the contact | $h = 10$ ms | 5 ms | 2.5 ms | 1.25 ms | 0.1 ms |
|---|---|---|---|---|---|
| $d = 10^2$ N s/m, the default | 0 | 0.03 m/s | 0.08 m/s | 0.17 m/s | 0.40 m/s |
| $d = 10^3$ N s/m | 0 | 0 | 0 | 0.01 m/s | 0.02 m/s |

A large step hides the vibration of the spring. On its four springs of
$k = 10^5$ N/m, the block vibrates with a period of 10 ms. A step of 10 ms
cannot represent this vibration and damps it. A smaller step shows it, so a
refinement changes the physics instead of improving the accuracy. The falls of
Section 2 show the consequence. With the default damping, 56.7, 58.3 and 63.7
percent of the blocks end on a square face for steps of 10, 5 and 2.5 ms. With
$d = 10^3$ N s/m, about 55 percent do so at 10 ms and at 2.5 ms. A damping of
at least $2 \sqrt{k m}$, here 630 N s/m, removes the bounce almost completely.
Where a bounce is wanted, it should come from a coefficient of restitution
(Section 6 of Chapter 20).

A sticking contact slips when the body swings about it:

(chapter23-eq-drift)=
$$
\dot{\ell} = \frac{h}{2}\, \omega^2\, \ell .
$$

Here $\ell$ is the distance from the fingers to the centre of a cube that
hangs between them and swings with the angular velocity $\omega$. The contact
law sets the *velocity* of a sticking point to zero. During a step, the centre
thus moves along the tangent of its circle by $h \omega \ell$, and the
distance grows by the factor $\sqrt{1 + h^2 \omega^2}$. The formula agrees
with the simulation to 0.06 mm in 1 s ([](#fig-finger-grasp), right). A cube
that hangs 20 mm below the fingers and swings from 1 rad slips to its edge
within 1.26 s for $h = 10$ ms and falls. The exact contact law with an exact
solver does not prevent this. A smaller step reduces the slip in proportion.

The slip also removes energy. While the distance grows, the contact forces
keep the angular momentum about the fingers constant, so the cube slows down.
Without gravity, a cube that turns about the fingers at 6 rad/s keeps 93.3
percent of its kinetic energy after 0.5 s for $h = 10$ ms, 96.5 percent for
5 ms and 98.2 percent for 2.5 ms.

Two remedies fix the position of the contact. A joint does not slip, because
it constrains positions. A contact can do the same if the code remembers the
point at which it began to stick and adds the displacement from this point,
divided by $h$, to the offset $b$. In the notebook, this memory keeps the
distance within 0.2 mm of its value during 2 s at $h = 10$ ms. Section 4 of
[Chapter 27](chapter27.md) removes the slip without a memory.

:::{figure} figures/FingerGrasp.svg
:label: fig-finger-grasp
:alt: Left: a cube between two balls on rails. A force N pushes each ball toward the cube. The weight mg acts at the centre, and the friction force at each contact is half of the weight. Right: the distance from the fingers to the centre of a swinging cube against time. It starts at 20 millimetres. With a step of 10 milliseconds, it reaches the edge of the cube at 30 millimetres after 1.3 seconds, and the cube falls. After 2 seconds, it is 28 millimetres with 5 milliseconds and 24 millimetres with 2.5 milliseconds.

Friction holds a cube at rest without creep, and a cube that swings slips
through the fingers at a rate proportional to the step.
:::

Two point contacts give no torque about the line through them. A cube that is
held 20 mm below its centre turns over. A tilt of 0.01 rad grows to 0.082 rad
within 0.2 s, as the equation of an inverted pendulum predicts, and to 1.3 rad
within 0.4 s. A soft fingertip touches an area and resists this rotation,
which grasp analysis describes by a separate torsional friction
[\[4\]](#ch23-murray1994). In a simulator with point contacts, several balls
per fingertip have the same effect. With two balls on each side, the cube
stays upright.

More contacts than necessary make the friction forces ambiguous. The four
balls hold the same cube with different forces under different solvers.
Operator splitting returns 0.49 N at each contact. The interior-point method
lets two balls push up with 1.43 N and the other two down with 0.45 N, and it
adds horizontal forces of 0.46 N that cancel each other. Both sets satisfy the
contact law, and the motion is the same. A controller that reads the force of
a single finger needs a compliance, which removes this ambiguity of contacts
that stick (Section 4 of [Chapter 19](chapter19.md)).

The experiments suggest a contact model and a step for each task:

| Task | Contact model | Largest step |
|---|---|---|
| Tumbling objects, statistics of outcomes | exact, or spring and damper with $d \geq 2 \sqrt{k m}$ | 5 ms |
| Sliding and stopping distances | exact | 10 ms |
| Rocking and other sequences of impacts | exact | 1 ms |
| Grasp at rest | exact, convex, or damper with $d_t \geq 10^6$ N s/m | 10 ms |
| Grasp with a swinging load | the same | small enough for [](#chapter23-eq-drift) |

## 7. Summary

Three things carry forward from this chapter.

- The contact step reproduces the stopping distance of a sliding block, the
  smallest force of a grasp and the impact rule [](#chapter23-eq-rocking) of a
  rocking block, without any rule specific to these systems.
- Rigid contact holds a grasp without creep. A damper and a barrier let it
  sink with the velocities [](#chapter23-eq-creep), which a user can make
  small enough for the duration of the grasp.
- Errors of order $h$ arise where a contact begins and where a sticking
  contact moves with its body [](#chapter23-eq-drift). They limit the step
  more than the smooth motion does.

**Where this leads.** One rollout of the cube takes a fraction of a second. A
controller that plans by simulation needs thousands of them in the time of one
control step. In [Chapter 24](chapter24.md), the same code runs for many
simulations at once. In [Chapter 25](chapter25.md), a controller uses them to
turn a block between spherical fingertips.

(chapter23-references)=
## 8. References

(ch23-strzalko2010)=
\[1\] J. Strzałko, J. Grabski, A. Stefański, and T. Kapitaniak,
[Can the dice be fair by
dynamics?](https://doi.org/10.1142/S021812741002637X), *International Journal
of Bifurcation and Chaos*, 20(4):1175-1184, 2010. Simulations of a bouncing
die and the dependence of its final face on the start.

(ch23-farkas2003)=
\[2\] Z. Farkas, G. Bartels, T. Unger, and D. E. Wolf,
[Frictional coupling between sliding and spinning
motion](https://doi.org/10.1103/PhysRevLett.90.248302), *Physical Review
Letters*, 90:248302, 2003. Theory and experiments on discs that slide and spin
at the same time.

(ch23-housner1963)=
\[3\] G. W. Housner,
[The behavior of inverted pendulum structures during
earthquakes](https://doi.org/10.1785/BSSA0530020403), *Bulletin of the
Seismological Society of America*, 53(2):403-417, 1963. The equations of the
rocking block and its impact rule.

(ch23-murray1994)=
\[4\] R. M. Murray, Z. Li, and S. S. Sastry, [*A Mathematical Introduction to
Robotic Manipulation*](https://doi.org/10.1201/9781315136370), CRC Press,
1994. Chapter 5 on grasps, with models of point contacts and soft fingers.

---

Previous: [Chapter 22: Contact in code](chapter22.md).
Next: [Chapter 24: Many simulations at once](chapter24.md).
