---
numbering:
  enumerator: 28.%s
---
# Chapter 28: Rolling without slipping

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A skate that turns on a slope never reaches the bottom. Released at rest on a
slope of 30 degrees with a slow rotation of 2 rad/s, it glides downhill,
curves, and climbs back to its starting height. It repeats this forever, moves
across the slope at 1.2 m/s on average, and never glides more than 0.61 m down
the slope. A simulator that forbids the sideways motion of the blade in the
most obvious way loses this property. With a step of 10 ms, its skate slides
down by 25 mm in every second.

In this chapter, we extend the discrete principle to constraints on
velocities, such as those of a blade, a wheel and a rolling ball. We show why
Part III does not cover them, state the rule for their variations, and derive
a time step. A sticking contact of Part IV turns out to be such a constraint,
and the theory removes the slip that Chapter 24 observed. We assume Chapters
9, 13 and 19. Every number comes from the companion notebook
[chapter28_examples.ipynb](chapter28_examples.ipynb), which asserts it.
Readers who only want to remove the slip of a contact can go to Section 4.

## 1. Constraints on velocities

A car reaches every parking space although it cannot move sideways. Its wheels
forbid one direction of motion at every instant, and yet no position and no
heading is out of reach. The joints of Part III work differently. A function
$\phi(q) = 0$ removes configurations. For the car, we need a constraint that
removes velocities and leaves all configurations.

A **velocity constraint** is a linear equation for the body velocity:

(chapter29-eq-constraint)=
$$
A(q)\, v = c(q) .
$$

Here the rows of the matrix $A(q)$ are the forbidden directions of motion, and
$c(q)$ is the velocity of the support, zero for a floor at rest. For a skate
at the position $(x, y)$ with the heading $\theta$, the only row is
$A = (-\sin\theta, \cos\theta, 0)$. For a ball on a turntable that turns with
the angular velocity $\Omega$, $c$ is the velocity of the table under the
ball. Below, we show how to tell such a constraint from a joint. Readers who
know nonholonomic constraints can skip to Section 2.

Some velocity constraints are derivatives of joints. The equation
$\phi(q) = 0$ has the derivative $J(q)\, v = 0$, which has the form
[](#chapter29-eq-constraint) with $c = 0$. If a function $\phi$ exists whose
Jacobian $J$ admits the same velocities as $A$, the constraint is a joint, and
Part III applies. If no such function exists, the constraint is
**nonholonomic**.

Two admissible motions reveal the difference. Let the car drive forward by a
small $\varepsilon$, turn by $\varepsilon$, drive back and turn back. Every
part of this motion is admissible, and at the end the car has moved sideways
by $\varepsilon^2$. In the axes of the car, both velocities are the same
vectors at every pose, and the bracket of Chapter 8 measures the displacement,
$[\text{drive}, \text{turn}] = \pm\, \text{sideways}$. If $A$ changes with $q$
in body axes, the bracket of two velocity fields takes its place. If the
brackets of all admissible velocities are admissible, a function $\phi$
exists. If one of them is not, the constraint is nonholonomic. This is the
theorem of Frobenius, which Bloch explains with many examples
[\[1\]](#ch28-bloch2015).

A nonholonomic constraint has no function whose value a simulator could keep
at zero. We have to put the velocity constraint into the principle itself.

## 2. The principle for velocity constraints

The principle of Part I needs a rule for the variations. It compares the
motion with neighbouring paths, and the constraint restricts either the
neighbouring paths or the variations that lead to them. For a joint, both
rules describe the same comparison. For a skate, they do not. We have to
decide which rule describes a real skate.

The variations satisfy the same linear condition as the velocities:

(chapter29-eq-principle)=
$$
\delta \int_{t_0}^{t_1} L(q, v)\, dt = 0
\quad \text{for all } \eta \text{ with } A(q)\, \eta = 0,
\qquad A(q)\, v = c(q) .
$$

Here $\eta = q^{-1} \delta q$ is the variation of Chapter 8, zero at both
ends. The rule states what the blade can do. It pushes sideways, so its
virtual work vanishes for every variation along the blade and for every
rotation of the skate. The velocity $c$ of the support does not appear in the
condition for $\eta$, because a variation compares two positions at the same
time. Below, we derive the equation of motion and compare the rule with the
alternative. Readers who accept [](#chapter29-eq-motion) can skip to Section
3.

The principle is equivalent to an equation of motion with constraint forces:

(chapter29-eq-motion)=
$$
\dot{p} = \mathrm{ad}_v^\top p + \frac{\partial L}{\partial q}
 + A(q)^\top \lambda, \qquad A(q)\, v = c(q) .
$$

The derivation is that of Chapter 14. The variation of the action pairs the
residual $\dot{p} - \mathrm{ad}_v^\top p - \frac{\partial L}{\partial q}$ with
$\eta$. The pairing vanishes for every $\eta$ in the null space of $A$, so the
residual is a combination $A^\top \lambda$ of the rows of $A$. The multiplier
$\lambda$ is the force of the blade.

Varying only admissible paths gives another motion. One could restrict the
paths to those with $A(q)\, v = c(q)$ and make the action stationary among
them. The resulting equations contain the rate of $\lambda$ and predict other
trajectories. Lewis and Murray measured a ball that rolls on a rotating table
[\[2\]](#ch28-lewis1995). With friction added, the equations
[](#chapter29-eq-motion) reproduced the measurement, and no solution of the
other equations resembled it. The other principle answers a different
question: it yields the cheapest path of a car that a controller steers.

The constraint forces do no work on a support at rest. Their power is
$(A^\top \lambda) \cdot v = \lambda \cdot c$, which vanishes for $c = 0$. The
energy of the skate is therefore constant. A turntable does work on the ball,
and its motor supplies the power $\lambda \cdot c$.

## 3. The discrete principle

A path of configurations contains no velocity at a node. Each configuration
$q_k$ lies between two steps with two velocities, and the condition
$A(q)\, v = c(q)$ needs one configuration and one velocity. We have to choose
where within a step the constraint holds. This choice decides whether the
skate slides down the slope.

A discrete step combines the momentum balance at $q_k$ with a constraint in
the middle of the step:

(chapter29-eq-step)=
$$
\begin{aligned}
p_k + A(q_k)^\top \lambda_k &= -D_1 L_d(q_k, q_{k+1}), \\
A(q_{k+1/2})\, v_k &= c(q_{k+1/2}), \qquad
 q_{k+1/2} = q_k\, \psi\big( \tfrac{h}{2} v_k \big), \\
p_{k+1} &= D_2 L_d(q_k, q_{k+1}) .
\end{aligned}
$$

Here $v_k$ is the velocity of the step [](#chapter11-eq-velocity), and
$\lambda_k$ is the impulse of the constraint at $q_k$. The first line follows
from the discrete principle, whose variations at $q_k$ satisfy
$A(q_k)\, \eta_k = 0$. Cortés and Martínez introduced this kind of step
[\[3\]](#ch28-cortes2001). Compared with the constrained step
[](#chapter15-eq-step) of Part III, only the second line is new. Below, we
compare two places for the constraint and list what the step conserves.
Readers who only want to use the step can skip to Section 5.

The middle of the step keeps the symmetry of the discrete Lagrangian. When the
two ends of a step change places and $h$ changes its sign, the middle stays
where it is, so the step has order two. This holds for the exponential map.
With the Cayley map, the middle moves by a term of order $h^3$, which leaves
the order at two. The start of the step would be more convenient, because
$A(q_k)$ is known before the step. This choice breaks the symmetry, and the
order is one.

A skate creeps down the slope if the constraint acts at the start of the step:

(chapter29-eq-skate)=
$$
x(t) = \frac{g'}{2 \omega^2}\, \sin^2 \omega t, \qquad
x_k = \frac{g'}{2 \omega^2} \Big( \frac{\omega h}{\sin \omega h} \Big)^{\!2}
 \sin^2 \omega t_k, \qquad
\overline{\dot{x}} = \tfrac{h}{2}\, g' .
$$

Here $x$ is the distance down the slope, $\omega$ is the rotation of the
skate, and $g' = g \sin\alpha$ is the acceleration on a slope with the angle
$\alpha$. The first formula is the exact motion. The second is the discrete
motion with the constraint in the middle. Its depth is wrong by the factor
$1 + \tfrac{1}{3} \omega^2 h^2$, and it returns to zero forever. The third is
the average velocity down the slope with the constraint at the start of the
step. This skate loses height in every turn. The derivation is in the
dropdown.

:::{dropdown} Derivation of the discrete motion of the skate
The blade exerts no torque, so the heading is $\theta_k = \omega t_k$ in all
three cases. Let $t(\theta) = (\cos\theta, \sin\theta)$ be the direction of
the blade. The position moves by $h\, u_k$ along the direction that the
constraint admits in step $k$.

The momentum balance along the blade at $q_k$ removes the unknown impulse. For
the constraint in the middle, the steps before and after $q_k$ enclose the
angle $\omega h / 2$ with the blade at $q_k$, and

$$
(u_k - u_{k-1}) \cos \tfrac{\omega h}{2} = h\, g' \cos \theta_k
\quad \Longrightarrow \quad
u_k = \frac{h\, g'}{\sin \omega h}\, \sin \theta_{k+1/2} .
$$

The solution satisfies the initial condition, because half of an impulse acts
at $q_0$ and gives $u_0 = h g' / (2 \cos \tfrac{\omega h}{2})$. The sum of
$h\, u_k \cos \theta_{k+1/2} = \tfrac{h}{2} \tfrac{h g'}{\sin \omega h} \sin 2
\theta_{k+1/2}$ over the steps is the second formula of
[](#chapter29-eq-skate).

For the constraint at the start, the step before $q_k$ encloses the angle
$\omega h$ with the blade at $q_k$, and the step after it is parallel to the
blade:

$$
u_k - u_{k-1} \cos \omega h = h\, g' \cos \theta_k
\quad \Longrightarrow \quad
u_k = \frac{h\, g'}{\sin \omega h}\, \sin \theta_{k+1} + C \cos^k \omega h .
$$

The last term dies out. The position moves down the slope by
$h\, u_k \cos\theta_k$, and the average of $\sin \theta_{k+1} \cos \theta_k$
is $\tfrac{1}{2} \sin \omega h$. The average velocity is $\tfrac{h}{2} g'$.
:::

The energy error has no general bound any more. The theorem of Chapter 3
requires a symplectic step, and the motion [](#chapter29-eq-motion) itself
does not preserve the symplectic form. The symmetry under a reversal of time
takes over a part of its role. The path of the skate runs through the same
states uphill and downhill, and a symmetric step cannot favour one direction.
McLachlan and Perlmutter give conditions under which a discrete step is
reversible [\[4\]](#ch28-mclachlan2006). For a motion that never retraces its
states, the energy has to be checked by experiment.

A momentum is conserved only if the constraint admits its symmetry. The
impulse $A(q_k)^\top \lambda_k$ enters the discrete Noether theorem
[](#chapter04-eq-noether) and vanishes for a symmetry that moves the system in
an admissible direction. The skate may turn about its centre, so its angular
momentum is constant. A shift across the slope is a symmetry of the Lagrangian
as well. The blade forbids it for most headings, and the momentum across the
slope changes.

## 4. Sticking contact as a velocity constraint

A contact that sticks is a velocity constraint. The law of Coulomb sets the
tangential velocity to zero as long as the impulse stays inside the friction
cone. The matrix $A$ is then the tangential part $J_t$ of the contact
Jacobian, and $c$ is the velocity of the supporting body. A ball that rolls
and a finger that holds a cube obey the same equation. The constraint is
nonholonomic if the bodies roll on each other, as the ball does on a table.
The solver of Chapter 22 decides in every step whether a contact rolls or
slides, so a wheel needs no code of its own.

The step of Part IV imposes this constraint at the start of the step. It
evaluates the Jacobian at $q_k$, because the contact problem has to be linear.
Section 3 therefore predicts an error of order one that adds up in one
direction. Chapter 24 measured this error for a cube that swings about two
fingers and slips away from them at the rate [](#chapter25-eq-drift). A
ball on a turntable spirals outward for the same reason.

One term in the offset moves the constraint to the middle of the step:

(chapter29-eq-centred)=
$$
b_t \leftarrow b_t + \big( J_t(q_{k+1/2}) - J_t(q_k) \big)\, v_{k-1},
\qquad q_{k+1/2} = q_k\, \psi\big( \tfrac{h}{2} v_{k-1} \big) .
$$

Here $v_{k-1}$ is the velocity of the previous step, and $b_t$ is the
tangential part of the offset in the contact problem
[](#chapter21-eq-problem). The matrix $W$ remains symmetric, and every solver
works as before. For a contact that persists, the velocities of two successive
steps differ by a term of order $h$, and the error of the correction is of
order $h^2$. The velocity $v^*$ of the step without contact would serve less
well. It contains a step of free fall, which moves the ball into the table and
shortens its lever arm.

The momentum supplies the velocity of the previous step. The momentum $p_k$
does not contain the contact impulse at $q_k$, so $M^{-1} p_k$ is the mean of
$v_{k-1}$ and of the velocity $v^*$ without contact. The code uses
$v_{k-1} = 2 M^{-1} p_k - v^*$ and stores nothing from the previous step.

The correction removes the slip of the swinging cube. With $h = 10$ ms, the
cube of Chapter 24 slipped by 8 mm in the first second and fell out of the
grasp after 1.26 s. With [](#chapter29-eq-centred), its distance from the
fingers changes from 20 mm to 20.26 mm in 2 s. With steps of 5 and 2.5 ms, it
changes to 20.05 and 20.01 mm. The price is a second evaluation of the contact
geometry.

A simulator can now treat a wheel as a constraint or as a contact. Both need
code.

## 5. Realization

A velocity constraint is a function of the configuration and the velocity. The
protocol `VelocityConstraint` asks for the function $A(q)\, v - c(q)$ and for
the number of its rows:

```python
@dm.model
class Blade:
    """A skate at (x, y) with heading q[2] that cannot move sideways."""
    dim: int = dm.static(1)

    def __call__(self, q, v):
        return jnp.array([jnp.cos(q[2]) * v[1] - jnp.sin(q[2]) * v[0]])
```

The matrix $A(q)$ is the derivative with respect to $v$, which JAX supplies.
On a Lie group, $v$ is the body velocity.

The step differs from the constrained step of Chapter 14 in one line:

```python
def residual(q1, lam):
    v = psi.inverse(between(group, q0, q1)) / h
    middle = group.compose(q0, psi(0.5 * h * v))
    return jnp.concatenate([
        p0 + group_D1(group, Ld, q0, q1, h) + A.T @ lam,
        rolling(middle, v)])                 # Chapter 14: phi(q1)
```

Newton's method solves this system for $q_{k+1}$ and $\lambda_k$ in the
function `rolling_step`. Joints and velocity constraints can appear in the
same step, since each contributes its own rows.

The contact step has a switch for the correction. The functions
`contact_step` and `contact_rollout` accept `centred=True` and then add the
term of [](#chapter29-eq-centred) to the offset. The default remains the
Jacobian at $q_k$, which suffices for contacts that slide or last for a short
time.

## 6. A skate on a slope and a ball on a turntable

Two systems with exact solutions test the step. The skate tests the constraint
with a support at rest. The ball adds a moving support and a rotation in three
dimensions, and it can be simulated as a constraint and as a contact.

The skate follows a cycloid across the slope ([](#fig-skate), left):

| Step $h$ | Constraint | Error after 1 s | Lowest point in 100 s | Average descent |
|---|---|---|---|---|
| exact | | | 0.613 m | 0 |
| 20 ms | middle | 0.45 mm | 0.613 m | 0 |
| 10 ms | middle | 0.11 mm | 0.613 m | 0 |
| 20 ms | start | 34 mm | 5.5 m | 49 mm/s |
| 10 ms | start | 17 mm | 3.1 m | 25 mm/s |

The numbers agree with [](#chapter29-eq-skate). The measured depth for the
middle deviates from the exact one by the predicted factor, 1.00013 for 10 ms.
The descent for the start is $\tfrac{h}{2} g'$ to 0.1 percent. Halving the
step halves this error, and it never disappears.

:::{figure} figures/SkateAndBall.svg
:label: fig-skate
:alt: Left: two paths of a skate on a slope. The blue path consists of equal arches that return to the upper edge. The red path has the same arches but moves down the slope by about 0.3 metres within 8 metres. Right: the radius of the circle of a ball against time. With the contact velocity at the start of the step, it grows from 0.350 to 0.363 metres in 22 seconds. With the velocity in the middle and with the velocity constraint, it stays at 0.350 metres.

With the constraint in the middle of the step, the skate returns to its height
and the ball stays on its circle.
:::

A ball on a turntable moves on a circle:

(chapter29-eq-turntable)=
$$
\dot{\nu} = \tfrac{2}{7}\, \Omega\; e_3 \times \nu .
$$

Here $\nu$ is the velocity of the centre of a homogeneous ball, and $\Omega$
is the angular velocity of the table. The ball needs $\tfrac{7}{2}$ turns of
the table for one round, whatever its size, its mass and the radius of its
circle. Weltner describes experiments with such orbits
[\[5\]](#ch28-weltner1979). The derivation is in the dropdown.

:::{dropdown} Derivation of the circular motion
Let $a$ be the radius of the ball, $F$ the friction force and
$\mathcal{I} = \tfrac{2}{5} m a^2$ the moment of inertia. The contact point of
the ball moves with the table,
$\nu + \omega \times (-a e_3) = \Omega\, e_3 \times x$, where $\omega$ is the
angular velocity in the world. The balances of momentum are $m \dot{\nu} = F$
and $\mathcal{I} \dot{\omega} = -a\, e_3 \times F$. The derivative of the
constraint is

$$
\dot{\nu} - a\, \dot{\omega} \times e_3 = \Omega\, e_3 \times \nu,
\qquad
-a\, \dot{\omega} \times e_3 = \frac{m a^2}{\mathcal{I}}\, \dot{\nu}
 = \tfrac{5}{2}\, \dot{\nu} .
$$

The sum gives $\tfrac{7}{2}\, \dot{\nu} = \Omega\, e_3 \times \nu$.
:::

The constraint and the contact find the same circle ([](#fig-skate), right).
The table turns at 2 rad/s, and the ball starts with 0.2 m/s on a circle of
0.35 m. The step [](#chapter29-eq-step) with $h = 10$ ms keeps this radius to
rounding error over two rounds, 22 s. The contact step of Part IV keeps the
ball rolling without being told that it rolls. With the Jacobian at $q_k$, the
radius grows from 0.350 m to 0.363 m, at the rate $\tfrac{h}{2} \omega_b^2$
with $\omega_b = \tfrac{2}{7} \Omega$. With [](#chapter29-eq-centred), it
changes by less than a micrometre.

A contact can do more than the constraint. When the table turns faster, the
friction force $m\, \omega_b \lVert \nu \rVert$ of the circle exceeds
$\mu m g$, and the ball slides. At 2 rad/s, this force is 1.2 percent of the
weight. With $\mu = 0.01$, the simulated ball leaves its circle. The
constraint would supply any force. For a wheel that may lose its grip, the
contact is therefore the better model, and for a wheel that is known to roll,
the constraint saves the contact problem. Kobilarov, Crane and Desbrun build
steps of this kind for whole vehicles [\[6\]](#ch28-kobilarov2009).

## 7. Summary

Three things carry forward from this chapter.

- A nonholonomic constraint $A(q)\, v = c(q)$ restricts velocities and leaves
  all configurations. The variations of the principle satisfy
  $A(q)\, \eta = 0$ [](#chapter29-eq-principle).
- The discrete constraint belongs in the middle of the step
  [](#chapter29-eq-step). At the start of the step, it causes an error of
  order one that adds up in one direction.
- A sticking contact is a velocity constraint. The offset
  [](#chapter29-eq-centred) evaluates it in the middle of the step and removes
  the slip of Chapter 24.

**Where this leads.** One error of order one remains in the simulator. An
impact happens between two nodes, and the step notices it too early or too
late. In [Chapter 29](chapter29.md), the time of the impact becomes a variable
of the action.

(chapter29-references)=
## 8. References

(ch28-bloch2015)=
\[1\] A. M. Bloch, [*Nonholonomic Mechanics and Control*](https://doi.org/10.1007/978-1-4939-3017-3), 2nd ed., Springer, 2015. Nonholonomic constraints, the theorem of Frobenius and both principles, with the skate and the rolling ball as examples.

(ch28-lewis1995)=
\[2\] A. D. Lewis and R. M. Murray, [Variational principles for constrained
systems: Theory and experiment](https://doi.org/10.1016/0020-7462(95)00024-0),
*International Journal of Non-Linear Mechanics*, 30(6):793-815, 1995.
Comparison of the two principles with a ball on a rotating table.

(ch28-cortes2001)=
\[3\] J. Cortés and S. Martínez, [Non-holonomic
integrators](https://doi.org/10.1088/0951-7715/14/5/322), *Nonlinearity*,
14(5):1365-1392, 2001. The discrete Lagrange-d'Alembert principle for velocity
constraints.

(ch28-mclachlan2006)=
\[4\] R. McLachlan and M. Perlmutter, [Integrators for nonholonomic mechanical
systems](https://doi.org/10.1007/s00332-005-0698-1), *Journal of Nonlinear
Science*, 16(4):283-328, 2006. Conditions for reversible discrete steps.

(ch28-weltner1979)=
\[5\] K. Weltner, [Stable circular orbits of freely moving balls on rotating
discs](https://doi.org/10.1119/1.11602), *American Journal of Physics*,
47(11):984-986, 1979. Balls that circle on a turntable.

(ch28-kobilarov2009)=
\[6\] M. Kobilarov, K. Crane, and M. Desbrun, [Lie group integrators for
animation and control of vehicles](https://doi.org/10.1145/1516522.1516527),
*ACM Transactions on Graphics*, 28(2):16, 2009. Discrete steps for cars and
boats with nonholonomic constraints.

---

Previous: [Chapter 27: Integrators of higher order](chapter27.md).
Next: [Chapter 29: Impact times as variables of the action](chapter29.md).
