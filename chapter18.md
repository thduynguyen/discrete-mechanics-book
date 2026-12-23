---
numbering:
  enumerator: 18.%s
---
# Chapter 18: A double pendulum with hinges, a robot arm and a linkage

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulator with joints can be wrong in ways that a plot does not show. A
hinge whose impulse has the wrong sign on one side still moves smoothly, and a
joint that opens by a millimetre per minute looks closed in every image. The
systems of Part I offer a strict test: a double pendulum has only one correct
motion, whether it is described by two angles or by two bodies with two
hinges.

In this chapter, we run the code of [Chapter 17](chapter17.md) on three
mechanisms. The double pendulum of [Chapter 7](chapter07.md) returns as two
hinged bodies. We compare its path with the description in angles until chaos
separates the two, and follow its energy for 100,000 steps. A robot arm of
seven links moves under motor torques, and the work of its motors is compared
with its energy. A linkage with more hinges than it needs tests the
compliance. We then look for the limits of the method. We assume Chapters 13
to 16. Every number comes from the companion notebook
[chapter18_examples.ipynb](chapter18_examples.ipynb), which asserts it.
Readers who only want the limits can skip to Section 5.

## 1. Systems and parameters

Each mechanism tests one claim of Part III. The double pendulum tests that the
constrained step equals the reduced step, the arm tests that motors and joints
work together, and the linkage tests that redundant joints are harmless.

Three mechanisms cover a chain, a driven chain and a closed loop:

| System | Bodies and joints | Parameters |
|---|---|---|
| Double pendulum | 2 bodies, 2 hinges about the $y$ axis | 1 kg at the end of each rod of 1 m, no moment of inertia about the centre of mass, released at rest from $(2, 1)$ rad |
| Robot arm | 7 links, 7 hinges with motors | links of 0.1 to 0.2 m, 18.5 kg in total, hanging from a ceiling, at rest |
| Four-bar linkage | 3 bars, 4 hinges | bars of 0.3, 0.8 and 0.6 m with 1 kg/m, pivots 0.7 m apart, released at rest |

Gravity is 9.81 m/s², the step is $h = 0.01$ s unless stated otherwise, and
all runs use the exponential map and the trapezoidal rule. The double pendulum
consists of the point masses of Part I. Its two Lagrangians, one computed from
the bodies through [](#chapter17-eq-orders) and one written in angles, agree
to $10^{-12}$ J at random states, so the two descriptions concern the same
system.

Four quantities measure each run. The constraint error is the largest entry of
$\phi(q_k)$. The energy of the double pendulum is evaluated in joint
coordinates, where the momentum is $P^\top p$ and no projection is needed. The
energy of the arm uses the projected momentum [](#chapter15-eq-projection).
The joint loads are $\lambda_k / h$ from the second step on, and the work of a
motor is its torque times the change of its angle.

## 2. The double pendulum as two bodies with hinges

Chapter 16 proved that the constrained step and the reduced step are the same
map [\[1\]](#ch18-leyendecker2008). The proof assumes exact arithmetic and
exact solutions of the nonlinear equations. We test how much of it survives in
a program, and then repeat the long run of Chapter 7.

The two implementations stay together until chaos separates them
([](#fig-two-formulations)). After one step, the positions of the masses
differ by $7 \times 10^{-16}$ m, and after 100 steps by $2 \times 10^{-13}$ m.
The difference grows by a factor of ten about every 1.6 s and reaches the size
of the pendulum after about 20 s. This growth is a property of the double
pendulum, which amplifies any perturbation, including a rounding error in the
last digit.

:::{figure} figures/TwoFormulations.svg
:label: fig-two-formulations
:alt: Two curves on a logarithmic axis over 25 seconds. The curve for the same discrete Lagrangian starts at 1e-16 metres, grows exponentially, and reaches the size of the pendulum after about 20 seconds. The curve for the discrete Lagrangian of Part I rises to about 0.01 metres within the first second.

Two implementations of one discrete Lagrangian differ by rounding errors,
which the chaotic motion amplifies, whereas another discrete Lagrangian
differs from the first steps on.
:::

The rule of Part I produces a visibly different trajectory. The trapezoidal
rule in joint angles is another discrete Lagrangian for the same pendulum, and
its positions differ by 8 mm after 1 s. Both rules converge to the exact
motion with order two. For a calmer start from $(0.5, 1)$ rad, the error of
the angles after 1 s is $1.1 \times 10^{-3}$ rad with hinges and
$2.7 \times 10^{-4}$ rad in angles, and halving the step divides both by four.
The difference between two simulators is therefore a test of correctness only
when both use the same discrete Lagrangian.

The energy error stays bounded for 100,000 steps of chaotic motion:

| Fifth of the run | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Largest energy error, bodies with hinges | 0.305 J | 0.304 J | 0.301 J | 0.305 J | 0.304 J |

The initial energy is 17.877 J, as in Chapter 7, where the midpoint rule in
angles had an error between 0.206 and 0.213 J on the same run. The constraint
error never exceeds $10^{-14}$, and it does not accumulate, because every step
solves $\phi(q_{k+1}) = 0$ anew.

The impulses reveal loads that the angles hide. The force at the pivot reaches
341 N, seventeen times the weight of the two masses, when both rods whip
through the lowest point together. In joint coordinates, the same number
requires the second solve of [](#chapter17-eq-recover). A designer who sizes a
bearing needs it.

The double pendulum swings freely. A robot adds motors, whose energy has to
appear in the balance.

## 3. A robot arm with motor torques

The arm has seven hinges with the alternating axes of a common industrial
robot. A controller commands torques, and the simulator has to transmit them
through the joints, support the weight of the links and return the angles. We
let all joints turn by 1 rad in 1 s, with the profile
$r_d(t) = \tfrac{1}{2} (1 - \cos \pi t)$, and then hold.

The controller computes the torques from the tracking error:

$$
u = M(r) \big( \ddot{r}_d + 40\, \dot{e} + 400\, e \big) + \nabla V(r),
\qquad e = r_d - r .
$$

Here $M(r)$ is the mass matrix in joint coordinates and $\nabla V(r)$ is the
torque of gravity. The controller reads the angles from the poses. It ignores
the Coriolis forces, and the arm therefore lags by up to 0.022 rad during the
motion. At the end, the error is below $10^{-5}$ rad.

:::{figure} figures/ArmMotion.svg
:label: fig-arm-motion
:alt: Left: the arm at three times. It hangs straight down at 0 seconds and folds into a bent pose at 1 second. Right: the torques of joints 2, 4 and 6 over 1.5 seconds rise during the motion and stay constant while the arm holds its final pose.

The arm moves from the hanging pose to a bent pose in 1 s, and joint 2 carries
most of the weight.
:::

The motors supply exactly the energy that the arm gains ([](#fig-arm-motion)).
The arm stops at a higher potential energy, 23.892 J above the start. The work
of the motors, summed as $\sum_k u_k \cdot (r_{k+1} - r_k)$, differs from this
by $1.7 \times 10^{-4}$ J at $h = 0.01$ s and by $4.1 \times 10^{-5}$ J at
$h = 0.005$ s. The hinges contribute nothing: their impulses do no work on the
motion that they allow, up to the order of the step.

The simulation supplies the numbers that a designer of the arm needs. The
largest torque is 38.4 N m, in joint 2, at the moment when the arm stops. The
first hinge carries up to 196 N, compared with a weight of 181 N. The
constraint error stays below $10^{-14}$, and `tree_step` solves each step with
its 77 unknowns in a fraction of a millisecond.

The hinges of the arm form a chain, which keeps the joint equations
independent. A closed loop breaks this independence.

## 4. A linkage with redundant hinges

A four-bar linkage in a plane has one free motion. As a mechanism of rigid
bodies in space, it has three bars with 18 pose variables and four hinges with
20 equations. More equations than unknowns suggest that nothing can move. In
fact, only 17 of the equations are independent, because all axes are parallel
and three equations repeat what others already require.

A compliance of any small size makes the step solvable. With
$\Gamma = 10^{-9}$ m/(N s), a stiffness of $10^{11}$ N/m at this step size,
the joints open by at most $6 \times 10^{-10}$ m during 5 s of motion. With
$\Gamma = 10^{-11}$ m/(N s), they open by $6 \times 10^{-12}$ m. The crank
angle differs between the two runs by less than $10^{-6}$ rad, so the motion
does not depend on the choice. The impulses along the redundant directions do
depend on the ratio of the stiffnesses, as they do in a real linkage whose
bearings are not perfectly aligned.

The alternative is to remove the redundant equations by hand. Chapter 16
closed the same loop with two equations in the plane, which requires the
knowledge that the linkage is planar. A program that reads a mechanism from a
file does not have this knowledge. A small compliance on every joint is
therefore the robust default for the dense solver.

## 5. Failure modes and trade-offs

The runs so far succeeded because their parameters stayed within limits that
we did not state. We now cross these limits one at a time, because each
failure points to a design decision in the later parts.

Light links under a heavy load limit the step size:

(chapter19-eq-limit)=
$$
h < \frac{2}{\omega} = \sqrt{\frac{m\, \ell}{3\, T}}, \qquad
\omega = \sqrt{\frac{12\, T}{m\, \ell}} .
$$

Consider a load of 1,000 kg on a chain of links of 1 kg and 0.3 m. The tension
$T = 9.8$ kN pulls neighbouring links back into line when they form a kink,
and the links vibrate about their centres with the frequency $\omega$, because
the moment of inertia of a rod is $m \ell^2 / 12$. The step evaluates the
direction of the tension at $q_k$, so it treats this vibration explicitly,
with the stability limit of the Störmer-Verlet method. The formula predicts
3.19 ms. In the notebook, the chain hangs still with $h = 3.1$ ms, whereas
with $h = 3.5$ ms a kink of $10^{-4}$ rad grows until the simulation fails.
The implicit direction $J(q_{k+1})$ of Section 3 of [Chapter 15](chapter15.md)
removes the limit and damps the motion. The tendon of a robot hand, modelled
as a chain of light links, meets the same limit.

Newton's method fails when a body turns too far within one step. The iteration
starts from the previous configuration. For the double pendulum with
$h = 0.03$ s, a rod turns by up to 0.43 rad per step, and all 3,333 steps
converge. With $h = 0.05$ s, the iteration fails at step 192, when a rod turns
by 0.88 rad. A step should keep the rotation of every body below about half a
radian. [Chapter 22](chapter22.md) adds a convergence check, so that a failure
is reported and not simulated.

Bodies without inertia require the dense solver. The double pendulum of
Section 2 consists of point masses, whose rotation has no kinetic energy. The
dense step still works, because every motion that the hinges allow moves a
mass. The tree solver inverts the block $Z_b$ of each body before it knows the
joints, and this block is singular. A small moment of inertia for every body
avoids the failure.

The two formulations suit different mechanisms:

| Mechanism | Suitable formulation |
|---|---|
| One arm with a fixed base, no contact | Joint coordinates |
| Many bodies, trees of joints, contacts | Poses with `tree_step` |
| Closed loops with redundant joints | Poses with `constrained_step` and a compliance |
| Heavy loads on light links | Poses with a smaller step, or implicit directions |

## 6. Summary

Three things carry forward from this chapter.

- The double pendulum with hinges reproduces its description in joint
  coordinates to $10^{-13}$ m over 100 steps, keeps its energy error bounded
  over 100,000 steps, and reports the force at the pivot in addition.
- A driven arm gains exactly the energy that its motors supply, up to an error
  of order $h^2$, while its hinges stay closed to $10^{-14}$.
- The step size is limited by the tension in light links
  [](#chapter19-eq-limit) and by the rotation per step, which should stay
  below about half a radian.

**Where this leads.** Every joint of Part III can pull as well as push. In
[Chapter 19](chapter19.md), a contact can only push, and it can appear and
disappear within a step. The impulses then satisfy inequalities, and the
constrained step becomes the contact problem of [Chapter 20](chapter20.md).

(chapter19-references)=
## 7. References

(ch18-leyendecker2008)=
\[1\] S. Leyendecker, J. E. Marsden, and M. Ortiz,
[Variational integrators for constrained dynamical
systems](https://doi.org/10.1002/zamm.200700173), *ZAMM*, 88(9):677-708, 2008.
The equivalence of variational integrators with multipliers and in reduced
coordinates.

---

Previous: [Chapter 17: Constraints and joints in code](chapter17.md).
Next: [Chapter 19: Contact, impulses and Coulomb friction](chapter19.md).
