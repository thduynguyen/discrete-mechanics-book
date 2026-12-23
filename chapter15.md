---
numbering:
  enumerator: 15.%s
---
# Chapter 15: Constraint methods and joints as special cases

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

Two well-known methods simulate a pendulum on a rod and disagree. Released at
57 degrees, the pendulum still swings to 57 degrees after 20 s with SHAKE, a
method of molecular dynamics. With position-based dynamics, a method of
computer graphics, it swings to 19 degrees only. Both methods keep the rod at
its length to 14 digits. Papers on robotics add a list of joint types, and
physics engines add two parameters called ERP and CFM. A reader who compares
these methods finds a different derivation for each.

In this chapter, we recover all of them from the constrained step of
[Chapter 14](chapter14.md). Each method follows from one choice: the discrete
Lagrangian, the point at which the impulse direction is evaluated, the
constraint function, or the compliance. The comparison explains why one
pendulum keeps its energy and the other loses it, and it supplies the joints
from which later chapters build robots. We assume Chapter 14. Readers who know
these methods can read the table in Section 1 and Section 3, then proceed to
[Chapter 16](chapter16.md).

## 1. The general result and its free choices

Chapter 14 derived one time step for every system with ideal constraints. We
recall it, extend its constraint by a compliance and a target, and name the
method that each choice produces.

The step advances the configuration $q_k$ and the momentum $p_k$ and returns
the impulses $\lambda_k$:

(chapter16-eq-step)=
$$
\begin{aligned}
p_k + J(q_k)^\top \lambda_k
 &= -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \\
\phi(q_{k+1}) + \Gamma \lambda_k &= b_k, \\
p_{k+1} &= D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
\end{aligned}
$$

With $\Gamma = 0$ and $b_k = 0$, it is [](#chapter15-eq-step). The free
choices are the discrete Lagrangian $L_d$, the constraint $\phi$, the
compliance $\Gamma$ and the target $b_k$.

Each row of the table fixes one choice and names the method that results:

| Choice | Result | Section |
|---|---|---|
| $L_d$ from the trapezoidal rule | SHAKE | 2 |
| The same, with projected momenta | RATTLE | 2 |
| Impulse direction $J(q_{k+1})$ instead of $J(q_k)$ | Implicit Euler, position-based dynamics | 3 |
| $\phi$ a function of two poses | Rod, ball joint, hinge, slider, weld | 4 |
| $\phi$ with a prescribed angle | Servo motor | 5 |
| $\Gamma > 0$, $b_k = 0$ | Spring, evaluated at the end of the step | 6 |
| $\Gamma > 0$, $b_k \neq 0$ | Spring with damper, ERP and CFM | 6 |

The third row changes the step itself, so it lies outside the variational
family. It is in the table because the comparison shows what the family
guarantees. The companion notebook
[chapter15_examples.ipynb](chapter15_examples.ipynb) runs the published form
of each method beside the general step and asserts that they agree.

## 2. SHAKE and RATTLE

Molecular dynamics met the problem of Chapter 14 in the 1970s. The bonds of a
molecule vibrate so fast that a simulation cannot resolve them, and the usual
remedy replaces each bond by a rod of fixed length. The method that enforces
these lengths is the first constrained variational step in wide use.

**SHAKE** [\[1\]](#ch15-ryckaert1977) adds constraint forces to the two-step
form of the Störmer-Verlet method:

(chapter16-eq-shake)=
$$
M\, \frac{q_{k+1} - 2 q_k + q_{k-1}}{h^2}
 = - \nabla V(q_k) + \tfrac{1}{h}\, J(q_k)^\top \lambda_k,
\qquad \phi(q_{k+1}) = 0 .
$$

Here $q \in \mathbb{R}^n$ collects the positions of the particles, and $V$ is
the potential. Below, we identify SHAKE with the general step and then relate
it to RATTLE, its form with velocities. Readers who know both methods can skip
to Section 3.

The trapezoidal discrete Lagrangian of [Chapter 5](chapter05.md) turns the
general step into SHAKE. With it, every step ends with the momentum
$p_k = M (q_k - q_{k-1}) / h - \tfrac{h}{2} \nabla V(q_k)$, which contains no
impulse at $q_k$. The first line of [](#chapter16-eq-step) reads $p_k +
J(q_k)^\top \lambda_k = M (q_{k+1} - q_k) / h + \tfrac{h}{2} \nabla
V(q_k)$. Eliminating $p_k$ yields [](#chapter16-eq-shake). The published
algorithm corrects one bond after the other along its old direction and
repeats the sweep until all lengths hold. This iteration is a Gauss-Seidel
solver for the system [](#chapter15-eq-schur), and [Chapter 22](chapter22.md)
compares it with others.

**RATTLE** [\[2\]](#ch15-andersen1983) writes the same step in one-step form,
with velocities that satisfy the constraint:

(chapter16-eq-rattle)=
$$
\begin{aligned}
p_{k+\frac{1}{2}} &= \bar{p}_k - \tfrac{h}{2} \nabla V(q_k)
 + J(q_k)^\top \bar{\lambda}_k, \\
q_{k+1} &= q_k + h\, M^{-1} p_{k+\frac{1}{2}}, &
\phi(q_{k+1}) &= 0, \\
\bar{p}_{k+1} &= p_{k+\frac{1}{2}} - \tfrac{h}{2} \nabla V(q_{k+1})
 + J(q_{k+1})^\top \mu_{k+1}, &
J(q_{k+1})\, M^{-1} \bar{p}_{k+1} &= 0 .
\end{aligned}
$$

The first line is a kick, and the second is a drift that ends on the
constraint. The third line is the other half of the kick, followed by the
projection [](#chapter15-eq-projection) onto the velocities that the
constraint allows.

SHAKE and RATTLE produce the same positions. The next step contains the
momentum only in the sum $p_k + J_k^\top \lambda_k$, so the impulse of SHAKE
is the sum of the two impulses of RATTLE,
$\lambda_k = \mu_k + \bar{\lambda}_k$. In the notebook, a double pendulum of
two masses of 1 kg on rods of 1 m runs for 500 steps with the published form
of each method and with the general step. The positions agree to
$2 \times 10^{-12}$ m. The momentum of SHAKE differs from that of RATTLE by up
to 0.17 kg m/s before the projection and by less than $10^{-11}$ after it.
Leimkuhler and Skeel [\[3\]](#ch15-leimkuhler1994) proved that both methods
are symplectic, which now follows from the discrete principle of Chapter 14.

The same choice of $L_d$ on $\mathrm{SO}(3) \times \mathbb{R}^3$ extends SHAKE
and RATTLE to rigid bodies. The kick, drift and kick become those of
[](#chapter11-eq-kick), and nothing else changes. Both methods evaluate the
direction of the impulse at the start of the step. Position-based dynamics
makes a different choice, which Section 3 examines.

## 3. Implicit Euler and position-based dynamics

Computer graphics prefers another step, because it returns a valid pose for
every step size. It moves every body as if there were no joints and then
moves the bodies back onto the constraints. We want to relate this step to the
general one and to find out what it costs.

**Position-based dynamics** [\[4\]](#ch15-mueller2007) projects the free
configuration $\tilde{q}$ onto the constraint:

(chapter16-eq-pbd)=
$$
\begin{aligned}
\tilde{q} &= q_k + h\, v_k + h^2 M^{-1} F, \\
q_{k+1} &= \arg\min_{\phi(q) = 0}\; \tfrac{1}{2} (q - \tilde{q})^\top M (q - \tilde{q}),
\qquad
v_{k+1} = \frac{q_{k+1} - q_k}{h} .
\end{aligned}
$$

Here $F$ is the applied force. Below, we write the projection as a constrained
step, locate the one place where it differs, and measure the effect. Readers
who know that implicit Euler dissipates energy can skip to Section 4.

The projection is a step of the implicit Euler method with an impulse whose
direction is evaluated at the end of the step:

(chapter16-eq-implicit)=
$$
M (v_{k+1} - v_k) = h\, F + J(q_{k+1})^\top \lambda_k, \qquad
q_{k+1} = q_k + h\, v_{k+1}, \qquad \phi(q_{k+1}) = 0 .
$$

At the minimum, the gradient $M (q_{k+1} - \tilde{q})$ is a combination of the
rows of $J(q_{k+1})$, and dividing by $h$ gives the first equation. The
semi-implicit Euler form of the variational step differs from
[](#chapter16-eq-implicit) in one index: its impulse has the direction
$J(q_k)$. No discrete Lagrangian produces the direction $J(q_{k+1})$. The
published algorithm approximates the minimum by sweeps over the constraints.

The direction at the end of the step removes energy whenever the rod pulls
([](#fig-impulse-direction)). Consider a mass that moves on a circle from
$x_{k-1}$ over $x_k$ to $x_{k+1}$ along two chords. The impulse of the
variational step acts along the radius at $x_k$. It has opposite components
along the two chords, so its work cancels when the chords are equally long.
The radius at $x_{k+1}$ makes an acute angle with both chords, and a pull
toward the centre along this radius opposes both. The pendulum of Chapter 14
loses two thirds of its amplitude in 20 s, although no force in the model
dissipates energy. A rod that pushes, as it does near the top of a slow full
turn, adds energy by the same argument.

:::{figure} figures/ImpulseDirection.svg
:label: fig-impulse-direction
:alt: The angle of a pendulum over 20 seconds. The blue curve, for the impulse direction at the start of the step, swings between plus and minus 57 degrees throughout. The red curve, for the direction at the end of the step, decays to 19 degrees.

The direction of the impulse at the start of the step keeps the amplitude of
the pendulum, whereas the direction at the end damps it.
:::

The damping depends on the step size and not on a physical parameter. In a
game, it hides unwanted vibrations. In a model of a robot, it acts like
friction that the robot does not have, and a controller tuned on the model
overshoots on the hardware. The minimization form has an advantage that Part
IV uses: a minimum exists for every step size. Adding a compliance to
position-based dynamics gives XPBD [\[5\]](#ch15-macklin2016), which relates
to [](#chapter16-eq-implicit) as Section 6 relates to Section 2.

The remaining choices concern the constraint function $\phi$ and apply to
either step. Section 4 lists the functions for the joints of a robot.

## 4. Joints between two bodies

Sections 2 and 3 used rods, whereas a robot has hinges and sliders. A
simulator needs one function $\phi$ for each joint type, its Jacobian, and the
meaning of its multipliers. We want functions that depend only on the poses of
the two bodies, so that one mechanism can combine them freely.

Five functions of the two poses describe the common joints
([](#fig-joint-types)):

:::{div}
:class: keys-2
| Joint | $\phi(q_a, q_b)$ | Equations | Free motions |
|---|---|---|---|
| Rod | $\lVert d \rVert - \ell$ | 1 | 5 |
| Ball joint | $d$ | 3 | 3 |
| Hinge | $\big( d,\; N \Delta\, s \big)$ | 5 | 1 |
| Slider | $\big( N R_a^\top d,\; \tfrac{1}{2} (\Delta - \Delta^\top)^\vee \big)$ | 5 | 1 |
| Weld | $\big( d,\; \tfrac{1}{2} (\Delta - \Delta^\top)^\vee \big)$ | 6 | 0 |
:::

The parent body has the pose $q_a = (R_a, x_a)$ and the child body
$q_b = (R_b, x_b)$. The vector $d = (x_b + R_b\, r_b) - (x_a + R_a\, r_a)$
points from the joint position $r_a$ on the parent to the joint position $r_b$
on the child, and $\Delta = R_a^\top R_b$ is the relative rotation. The unit
vector $s$ is the axis of the joint, the rows of the $2 \times 3$ matrix $N$
are two unit vectors perpendicular to $s$, and $^\vee$ turns a skew-symmetric
matrix into a vector. Below, we explain the entries, differentiate them, and
interpret their multipliers. Readers who have built such a table can skip to
Section 5.

:::{figure} figures/JointTypes.svg
:label: fig-joint-types
:alt: Five drawings of a parent body and a child body. Rod: 1 equation, 5 free motions. Ball joint: 3 equations, 3 free motions. Hinge: 5 equations, 1 free motion. Slider: 5 equations, 1 free motion. Weld: 6 equations, no free motion.

Each joint removes as many of the six relative motions of two bodies as its
function $\phi$ has equations.
:::

Each function sets the forbidden relative motions to zero. The ball joint
keeps two points together. The hinge adds that the axis $s$ of the child,
seen from the parent, has no component perpendicular to the axis of the
parent. The slider lets $d$ grow along $s$ and forbids relative rotation,
because the skew-symmetric part of $\Delta$ vanishes for $\Delta = I$. It also
vanishes for a rotation by 180 degrees. Newton's method starts from the
previous configuration and therefore stays at $\Delta = I$. Dropping rows
gives more joints: with one row of $N$ instead of two, the hinge becomes a
universal joint.

The Jacobian of a joint has one block for each body:

(chapter16-eq-joint-jacobian)=
$$
J_{\text{ball}} =
\begin{bmatrix} R_a \hat{r}_a & -I & -R_b \hat{r}_b & I \end{bmatrix},
\qquad
J_{\text{tilt}} = N \hat{s}
\begin{bmatrix} I & 0 & -\Delta & 0 \end{bmatrix} .
$$

The columns belong to
$(\eta_{\omega,a}, \eta_{\nu,a}, \eta_{\omega,b}, \eta_{\nu,b})$, the
displacements of the two bodies in $\mathrm{SO}(3) \times \mathbb{R}^3$. The
first matrix follows from
$R \exp(\hat{\eta})\, r = R r - R \hat{r}\, \eta + \dots$. The second is the
derivative of $N \Delta s$ at a configuration where the hinge is closed, and
it says that the relative angular velocity $\Delta\, \omega_b - \omega_a$ is
parallel to $s$. The code obtains both by automatic differentiation, and the
notebook asserts that they agree.

The multipliers of a joint are the loads that it carries. For a hinge,
$\lambda_k / h$ consists of the three components of the force between the
bodies and of two torques that keep the axes aligned. A force sensor in the
wrist of a robot measures the same numbers. Every joint of the table gives the
pair of bodies zero total momentum, because a closed joint stays closed when
both bodies move together. The notebook verifies $J\, \xi = 0$ for all six
motions of the world and all five joints.

The step does not depend on how a joint is written. Two functions with the
same zero set and full rank have Jacobians whose rows span the same space, so
the same impulses are available and the same configurations are allowed. The
notebook replaces $\lVert x \rVert - \ell$ by
$\tfrac{1}{2} (\lVert x \rVert^2 - \ell^2)$, and the pendulum moves on the
same path to $10^{-13}$ m. Only the numerical value of $\lambda$ changes. With
a compliance, the choice matters, because $\Gamma$ relates $\lambda$ to the
size of $\phi$.

These joints are passive, whereas a robot drives its joints. Section 5 adds
the motor.

## 5. Motors: prescribed angles and applied torques

A robot arm moves because motors turn its hinges. The five functions of
Section 4 leave the angle of a hinge free, so the motor must either determine
the angle or push it. The two options correspond to the two kinds of commands
that robots accept, position commands and torque commands.

A servo that follows a position command adds one row to the hinge:

(chapter16-eq-servo)=
$$
\phi_{\text{servo}}(q_a, q_b, t) = \theta(q_a, q_b) - \theta_d(t), \qquad
\phi_{\text{servo}}(q_{k+1}, t_{k+1}) = 0 .
$$

Here $\theta$ is the joint angle as a function of the two poses, and
$\theta_d$ is the command. The target shifts $\phi$ by a number that is known
in advance, so the Jacobian and the step stay the same. A servo adds energy to
the system, because the target moves while the impulse acts.

The multiplier of the servo is the torque of the motor. A uniform link of 1 kg
and 1 m hangs from a hinge, and the servo raises it from rest to the
horizontal in 1 s with $\theta_d(t) = \tfrac{\pi}{4} (1 - \cos \pi t)$. The
torque that this motion requires is the inertia times $\ddot{\theta}_d$ plus
the moment of gravity, and its maximum is 3.473 N m. The simulated
$\lambda_k / h$ reaches the same maximum. The first impulse covers half an
interval and gives half of the torque, as in Chapter 14. From the second step
on, the error is below $1.4 \times 10^{-3}$ N m at $h = 0.02$ s and below
$3.6 \times 10^{-4}$ N m at $h = 0.01$ s, which is order two. A simulator with
servo constraints thus computes the inverse dynamics of a mechanism.

A motor that follows a torque command is an applied force:

(chapter16-eq-torque)=
$$
f_{\omega,b} = u\, R_b^\top R_a\, s, \qquad f_{\omega,a} = -u\, s .
$$

The torque $u$ turns the child about the axis $s$ of the parent, and the
opposite torque acts on the parent. Both enter the step through $f_d^-$ and
$f_d^+$, and no constraint is added. The two torques cancel in the world
frame, so a motor inside a mechanism leaves the total angular momentum
unchanged.

Servos and joints were exact so far. Real ones give way under load, and a
simulator can represent this with the compliance $\Gamma$.

## 6. Soft constraints: springs, ERP and CFM

A rubber bushing, a gear train and a tendon all resist a displacement without
forbidding it. A spring models them, but an explicit spring limits the step
size: a mass of 1 kg on a spring of $10^6$ N/m needs $h < 2$ ms. We want to
represent a spring and a damper of any stiffness at the step size of the
simulation.

A compliance and a target turn a constraint into a spring with a damper:

(chapter16-eq-soft)=
$$
\phi(q_{k+1}) + \Gamma \lambda_k = b_k, \qquad
\Gamma = \frac{1}{h\, k + d}, \qquad
b_k = \frac{d}{h\, k + d}\, \phi(q_k) .
$$

Here $k$ is the stiffness, in N/m for a constraint on a length, and $d$ is the
damping, in N s/m. Below, we derive the two parameters, translate them into
the parameters of physics engines, and check that the step stays stable.
Readers who know implicit springs can skip to the summary.

The parameters follow from the law of the spring and the damper at the end of
the step:

$$
\frac{\lambda_k}{h} = -k\, \phi(q_{k+1})
 - d\, \frac{\phi(q_{k+1}) - \phi(q_k)}{h} .
$$

Collecting $\phi(q_{k+1})$ and dividing by $h k + d$ gives
[](#chapter16-eq-soft). For $d = 0$, it is the compliance
[](#chapter15-eq-compliance). For $k \to \infty$, $\Gamma$ and $b_k$ vanish
and the constraint becomes exact.

Physics engines state the same law for the velocity and call its parameters
**ERP** and **CFM** [\[6\]](#ch15-ode):

(chapter16-eq-erp)=
$$
J v_{k+1} = - \frac{\mathrm{ERP}}{h}\, \phi(q_k)
 - \mathrm{CFM}\, \frac{\lambda_k}{h}, \quad
\mathrm{ERP} = \frac{h\, k}{h\, k + d}, \quad
\mathrm{CFM} = \frac{1}{h\, k + d} .
$$

The names stand for error reduction parameter and constraint force mixing.
Replacing $\phi(q_{k+1})$ in [](#chapter16-eq-soft) by the linear
approximation $\phi(q_k) + h\, J v_{k+1}$ gives this form, and for a linear
constraint the two agree to rounding error in the notebook. A user who sets
ERP and CFM by hand therefore sets a stiffness and a damping that change when
the step size changes. Setting $k$ and $d$ and computing the two parameters
from them avoids this. The table of Chapter 14 contains the case
$\mathrm{ERP} = 0.2$ and $\mathrm{CFM} = 0$, which no spring and damper of
finite size produce.

The soft constraint is stable for every stiffness. A mass of 1 kg on
$k = 10^6$ N/m settles at the exact elongation $m g / k = 9.81$ µm with
$h = 10$ ms, five times the limit of the explicit spring. The step does not
resolve the vibration of such a spring, whose period is 6 ms. It damps the
vibration instead, because the force is evaluated at the end of the step, as
in Section 3. To see the vibration, a user must choose a step that resolves it
and move the spring into the potential $V$.

A soft joint conserves the angular momentum only if a common rotation of the
two bodies leaves its function $\phi$ unchanged. The gap $d$ of the ball
joint, the hinge and the weld is expressed in world axes and turns with the
bodies. As long as the joint is closed, $d$ is zero and this makes no
difference. An open gap lets the two opposite impulses exert a small torque on
the pair. Two free bodies on a ball joint of $10^3$ N/m, with an angular
momentum of 0.18 kg m²/s, change it by $1.1 \times 10^{-4}$ kg m²/s in 1,000
steps. With the gap in the axes of the parent, $R_a^\top d$, the change is
below $10^{-12}$.

The general step now covers rigid joints, driven joints and soft joints. In
all of them, the simulator stores six numbers per body and one multiplier per
equation. A serial arm of seven links has seven degrees of freedom and
seventy-seven unknowns in this form, which raises the question of whether the
multipliers can be avoided.

## 7. Summary

Three things carry forward from this chapter.

- SHAKE [](#chapter16-eq-shake) and RATTLE [](#chapter16-eq-rattle) are the
  constrained step with the trapezoidal discrete Lagrangian. They produce the
  same positions, and RATTLE also projects the momentum.
- Evaluating the impulse direction at $q_{k+1}$ gives implicit Euler and
  position-based dynamics [](#chapter16-eq-implicit). The constraint still
  holds, but the step is no longer variational and damps the motion while the
  joints pull.
- A joint is a function $\phi(q_a, q_b)$ of two poses, a servo adds the row
  $\theta - \theta_d(t)$, and the pair $\Gamma = 1 / (h k + d)$ and
  $b_k = d\, \Gamma\, \phi(q_k)$ softens either into a spring with a damper.

**Where this leads.** In [Chapter 16](chapter16.md), the free motions of the
joints become coordinates, which removes the multipliers. In
[Chapter 17](chapter17.md), each joint of the table becomes a class. In
Part IV, a contact between two bodies uses the same Jacobian as a ball joint,
with an impulse restricted to a cone, and the compliance
[](#chapter16-eq-soft) turns into the contact models of physics engines.

(chapter16-references)=
## 8. References

(ch15-ryckaert1977)=
\[1\] J.-P. Ryckaert, G. Ciccotti, and H. J. C. Berendsen,
[Numerical integration of the Cartesian equations of motion of a system with
constraints: molecular dynamics of
n-alkanes](https://doi.org/10.1016/0021-9991(77)90098-5), *Journal of
Computational Physics*, 23(3):327-341, 1977. The SHAKE method.

(ch15-andersen1983)=
\[2\] H. C. Andersen,
[Rattle: a "velocity" version of the Shake algorithm for molecular dynamics
calculations](https://doi.org/10.1016/0021-9991(83)90014-1), *Journal of
Computational Physics*, 52(1):24-34, 1983. The one-step form with velocities
on the constraint.

(ch15-leimkuhler1994)=
\[3\] B. J. Leimkuhler and R. D. Skeel,
[Symplectic numerical integrators in constrained Hamiltonian
systems](https://doi.org/10.1006/jcph.1994.1085), *Journal of Computational
Physics*, 112(1):117-125, 1994. The proof that SHAKE and RATTLE are equivalent
and symplectic.

(ch15-mueller2007)=
\[4\] M. Müller, B. Heidelberger, M. Hennix, and J. Ratcliff,
[Position based dynamics](https://doi.org/10.1016/j.jvcir.2007.01.005),
*Journal of Visual Communication and Image Representation*, 18(2):109-118,
2007. Projection of positions onto constraints for interactive simulation.

(ch15-macklin2016)=
\[5\] M. Macklin, M. Müller, and N. Chentanez,
[XPBD: position-based simulation of compliant constrained
dynamics](https://doi.org/10.1145/2994258.2994272), *Proceedings of the 9th
International Conference on Motion in Games*, 49-54, 2016. Compliance in
position-based dynamics.

(ch15-ode)=
\[6\] R. Smith,
[Open Dynamics Engine user guide](https://ode.org/ode-latest-userguide.html),
Section 3.8, 2006. The parameters ERP and CFM and their relation to a spring
and a damper.

---

Previous: [Chapter 14: Constraints and Lagrange multipliers](chapter14.md).
Next: [Chapter 16: Minimal coordinates and the null-space method](chapter16.md).
