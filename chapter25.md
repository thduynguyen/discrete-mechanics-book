---
numbering:
  enumerator: 25.%s
---
# Chapter 25: Turning a cube in the hand

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A controller has to turn a cube onto another face with four fingertips. The
cube is 60 mm wide and lies on a palm, and the motion may take half a second.
Each finger can push a face, slide along it or leave it. Nobody tells the
controller which finger has to push at which moment. A method that follows the
derivative of its cost finds no way to improve, because a finger that does not
touch the cube has no effect on it.

In this chapter, we use the batched step of [Chapter 24](chapter24.md) as the
model of a controller that plans by simulation. The controller simulates 256
variations of its plan, keeps a weighted average of them, and repeats this 25
times per second. We then degrade the model on purpose to find out which
errors a planner tolerates. We assume Chapters 19, 20 and 24. Every number
comes from the companion notebook
[chapter25_examples.ipynb](chapter25_examples.ipynb). The notebook asserts all
of them except the computing times, which depend on the machine. Readers who
only want to know which model a planner needs can skip to Section 4.

## 1. Systems and parameters

The task needs a hand, a planner and a second simulator that plays the real
hand. A planner that is tested on its own model looks better than it is,
because every error of the model occurs in the test as well. We therefore move
the fingers in a second simulation with a step of 2 ms and an accurate solver.
The planner sees only the state of this simulation, once every 40 ms.

The scene is that of Chapter 24:

| Part | Parameters |
|---|---|
| Cube | 0.2 kg, 60 mm, at rest on the palm |
| Fingertips | four balls of 50 g with a radius of 10 mm |
| Servos | $k = 300$ N/m, $d = 4$ N s/m |
| Friction | $\mu = 0.5$ at all contacts |
| Contact law | spring and damper with $k = 10^5$ N/m, $d = 10^3$ N s/m and $d_t = 10^5$ N s/m |
| Planner | $h = 10$ ms, 20 sweeps of Gauss-Seidel, the 8 closest contacts, $\tau = 0.02$ |
| Simulated hand | $h = 2$ ms, Newton's method with 20 iterations |

The controller commands the targets of the four servos, 12 numbers at every
instant. A servo pulls the centre of its fingertip to the target like a
spring. The surface of the cube stops this centre at a distance of 10 mm, the
radius of the ball. A target on the surface therefore presses the fingertip
against the face with 3 N. The controller sets positions and forces with the
same numbers.

Two tasks test the controller, a turn about the vertical and a tip over an
edge. In the first, the cube turns by 90 degrees on the palm. In the second,
it rolls by 90 degrees onto a neighbouring face. Each run lasts 2 s and is
repeated with five sequences of random numbers.

## 2. Planning by simulation

The controller has to find finger motions through contacts that open, close
and slide. The cost of a plan does not change when a finger in the air moves a
little, and it changes abruptly when the finger reaches the cube. A derivative
says nothing about a contact that has not happened yet. We want a method that
needs only the cost of a plan, because a batch supplies hundreds of costs at
once.

Each update averages random plans, weighted by their simulated cost:

(chapter25-eq-plan)=
$$
U \leftarrow \sum_{i=1}^{N} w_i\, U_i, \qquad
w_i = \frac{e^{-J(U_i) / \tau}}{\sum_j e^{-J(U_j) / \tau}}, \qquad
U_i = U + \varepsilon_i .
$$

Here $U$ is the plan. It contains the targets of the fingertips at five
instants within the next 0.32 s, and the targets between them are
interpolated. The random changes $\varepsilon_i$ have a standard deviation of
12 mm, and $J(U_i)$ is the cost of a simulation with the plan $U_i$. The
temperature $\tau$ decides how strongly the average prefers cheap plans.
Below, we define the cost, write the update in code and turn it into a
controller. Readers who know model predictive path integral control can skip
to Section 3.

The update contains a random search as a limit. For $\tau \to 0$, only the
best plan keeps its weight, and the method becomes the predictive sampling of
Howell and coauthors [\[1\]](#ch25-howell2022). For $\tau \to \infty$, all
plans have the same weight, and the average moves nowhere. Between the limits
lies **model predictive path integral control**, for which Williams and
coauthors derive the exponential weights from stochastic optimal control
[\[2\]](#ch25-williams2018).

The cost measures how far the cube is from its goal along the simulated
future:

(chapter25-eq-cost)=
$$
\begin{aligned}
J &= \frac{1}{T} \int_0^T c(t)\, dt + c(T), \\
c &= \lVert \log(R_g^\top R) \rVert^2 + 400\, \lVert x - x_g \rVert^2
 + 200 \sum_{i=1}^{4} \max\big( 0,\; \lVert x_i - x \rVert - r_0 \big)^2 .
\end{aligned}
$$

Here $R$ and $x$ are the orientation and the position of the cube, $R_g$ and
$x_g$ are those of the goal, and $x_i$ is the centre of fingertip $i$. The
logarithm (Section 2 of [Appendix B](appendix_b.md)) gives the remaining
rotation vector, and the length of this vector is the remaining angle. With
the factor 400 m⁻², an offset of 50 mm costs as much as an angle of one
radian. The last term keeps the fingertips within $r_0 = 50$ mm of the centre
of the cube. No term rewards a contact.

The code of the update is short:

```python
def improve(plan, state, goal, key):
    noise = sigma * jax.random.normal(key, (samples, *plan.shape))
    plans = within_reach(plan + noise.at[0].set(0.0))
    costs = jax.vmap(cost, in_axes=(0, None, None))(plans, state, goal)
    costs = jnp.where(jnp.isfinite(costs), costs, jnp.inf)
    return jnp.einsum("n,nkfi->kfi", jax.nn.softmax(-costs / tau), plans)
```

The function `cost` runs `batch_step` for 32 steps and adds up $c$. The first
plan has no noise, so the current plan always takes part in the average. The
function `within_reach` keeps the targets inside a box around the cube.

The controller repeats the update after every short interval. Every 40 ms, it
reads the state of the hand, improves the plan once, and sends the first 40 ms
of the plan to the servos. It then shifts the rest of the plan forward in time
and starts the next update from there. The new state corrects the errors of
the model, and an unfinished plan improves while the hand moves. This scheme
is called **model predictive control**.

One update fits into the interval on a laptop. It simulates 256 futures of 32
steps, which are 8,192 time steps. One more line in the notebook distributes
the futures over the cores, and eight idle cores need about 30 ms for them.

A good average needs good samples. The samples are random, and an experiment
has to show whether 256 of them suffice for a motion with many contacts.

## 3. Two reorientations

A random change of the 60 numbers of a plan is rarely a coordinated motion.
The controller improves its plan 25 times per second, however, and each update
starts from the result of the last one. We want to know whether these small
improvements add up to a turn of 90 degrees, and what the fingers do.

The fingers turn the cube by 90 degrees about the vertical in half a second
([](#fig-cube-turns)). In the five runs, the angle to the goal falls below 0.2
rad after 0.23 to 0.43 s. After 2 s, it lies between 0.01 and 0.05 rad, and
the centre of the cube is within 3 mm of its goal.

:::{figure} figures/CubeTurns.svg
:label: fig-cube-turns
:alt: Two rows of four pictures of a cube with a red and a yellow face and four fingertips. In the first row, the cube turns about the vertical by 90 degrees within 0.3 seconds, and the red face moves from the left to the right. In the second row, the cube tips over its front edge within 0.4 seconds, and the yellow face moves from the top to the front. Next to each row, five curves show the angle to the goal, which falls from 1.57 radians to nearly zero within half a second.

Four fingertips turn a cube about the vertical (top) and tip it onto its next
face (bottom); fingertips with a thick outline press on the cube.
:::

Tipping the cube needs more than the push of one finger. A finger that pushes
horizontally at the height $z$ tips the cube if its force exceeds
$m g s / (2 z)$, where $s$ is the side of the cube. The cube slides if the
force exceeds $\mu m g$. For $\mu = 0.5$, the push would have to act at the
upper edge, $z = s$, and even there the cube is as ready to slide as to tip. A
second finger has to hold the lower edge, or friction has to lift one side.

The controller finds such a combination without being told about it. In all
five runs, the finger in front stays 15 to 25 mm above the palm and blocks the
lower part of the cube, while the finger behind pushes at a height of 60 to 75
mm. The two fingers at the sides squeeze the cube with up to 5 N and lift it.
The palm carries two thirds of the weight at most, and for a quarter of the
time or more, the cube does not touch it. The centre rises by 18 mm or more,
whereas rolling over an edge needs 12 mm. The angle falls below 0.2 rad after
0.29 to 0.36 s, and it ends between 0.01 and 0.03 rad.

The planner found these motions with a model that differs from the simulated
hand in its step and in its solver. This raises the question of how much the
model may differ.

## 4. The model that a planner needs

A planner discards every simulation after one decision and corrects its plan
with the next measurement. Errors of the model therefore do not accumulate as
they do in a long simulation. A cheaper model would leave time for more
samples or for a longer future. We want to know which simplifications cost
nothing.

We change one property of the model at a time and repeat all ten runs:

| Model of the planner | Turn: solved, time | Tip: solved, time | Time per update |
|---|---|---|---|
| Reference | 5 of 5, 0.27 s | 5 of 5, 0.35 s | 30 ms |
| 5 sweeps instead of 20 | 5 of 5, 0.29 s | 5 of 5, 0.32 s | 23 ms |
| Exact Coulomb friction | 5 of 5, 0.32 s | 5 of 5, 0.40 s | 33 ms |
| Step of 20 ms | 5 of 5, 0.42 s | 5 of 5, 0.34 s | 18 ms |
| Step of 40 ms | 1 of 5 | 0 of 5 | 10 ms |
| Friction 0.3 instead of 0.5 | 5 of 5, 0.37 s | 5 of 5, 0.39 s | as the reference |
| Friction 0.8 instead of 0.5 | 5 of 5, 0.32 s | 5 of 5, 0.34 s | as the reference |
| Mass 0.4 kg instead of 0.2 kg | 5 of 5, 0.30 s | 5 of 5, 0.31 s | as the reference |

A run counts as solved if the angle to the goal is below 0.2 rad at the end,
and the time is the median over the runs until this happens for the first
time. The parameters of the simulated hand stay the same in all rows. The time
per update varies by about 20 percent between runs of the same work.

The planner tolerates an inaccurate solver. With 5 sweeps, the residual of the
contact problem is ten times as large as with 20 sweeps, and all runs still
succeed. A velocity error of 16 mm/s displaces a contact by at most 5 mm
within the 0.32 s of a plan, less than the random changes of the targets.
Exact Coulomb friction gives no better plans than the soft contacts, because a
creep of a few micrometres is invisible in a third of a second.

The servos limit the step before the contacts do. The Störmer-Verlet step of a
spring is stable only for $h < 2 / \omega$, as in [](#chapter17-eq-limit). A
fingertip has $\omega = \sqrt{k / m} = 77$ rad/s, so the limit is 26 ms. With
20 ms, all runs succeed, and an update takes 60 percent of the time. With 40
ms, the fingertips of the model oscillate with a growing amplitude. Every
changed plan then has a large cost, the average keeps the old plan, and nine
of the ten runs fail.

Wrong parameters cost time and do not prevent the motion. With a friction
coefficient of 0.3 in the model, the turn takes 1.4 times as long. A friction
of 0.8 or twice the mass makes no clear difference. The next measurement
corrects the prediction after 40 ms, before the errors grow.

The palm makes both tasks forgiving. A cube that slips on the palm costs some
time and stays in the hand. A cube that four fingers hold in the air falls if
the friction is overestimated, and no later measurement brings it back. For
such a task, the plan has to succeed for a range of parameters, as in Section
7 of Chapter 24.

All models so far solved the contact problem of Chapter 19. A last
simplification drops the problem itself.

## 5. Explicit contact forces

Many simulators compute the contact forces from the state at the start of a
step. They solve no contact problem, so a step costs less. The solver of
Chapter 24 takes about half of the time of a step, which makes the idea
attractive. We want to know what such a simulator pays for it, in the terms of
Chapter 19.

An explicit contact force leaves the matrix $W$ out of the contact problem:

(chapter25-eq-explicit)=
$$
\lambda_i = P_K\big( -\Gamma_i^{-1} (J_i v_{k-1} + b_i) \big),
\qquad \text{stable only if} \quad \Gamma \succeq \tfrac{1}{2} W .
$$

Here $v_{k-1}$ is the velocity of the previous step, $\Gamma$ is the
compliance of the contact, and $P_K$ is the projection onto the friction cone.
Below, we explain the bound and translate it into the creep of a grasp.
Readers who only want the numbers can skip to the next formula.

The bound follows from one sliding contact. A damper with the coefficient
$d_t$ changes the tangential velocity in one step from $u$ to
$(1 - h W_t d_t)\, u$, where $W_t$ is the change of the velocity per unit
impulse. If $h W_t d_t > 2$, the velocity changes its sign and grows. The
damper then adds energy until the friction force jumps between the two sides
of the cone in every step. The implicit step of Chapter 19 divides by
$1 + h W_t d_t$ instead and is stable for every $d_t$. With
$\Gamma_t = 1 / (h d_t)$, the condition $h W_t d_t \leq 2$ is the bound in
[](#chapter25-eq-explicit).

The bound on the damping is a lower bound on the creep of a grasp:

(chapter25-eq-creep)=
$$
d_t \leq \frac{2}{h\, W_t}
\qquad \Longrightarrow \qquad
\lVert w_t \rVert = \frac{f_t}{d_t} \geq \frac{h}{2}\, W_t\, f_t .
$$

For a fingertip at the centre of a face, $W_t = 1/0.05 + 1/0.2 + 7.5 = 32.5$
kg⁻¹, where the last term is the rotation of the cube. Several contacts on one
body act together, and the largest eigenvalue of $W$ then takes the place of
$W_t$. For the four fingers, it is 50 kg⁻¹ and belongs to a rotation of the
cube about the vertical.

A grasp with a step of 1 ms sinks at 12 mm/s or faster. The bound allows at
most $d_t = 40$ N s/m, and four fingers that hold the cube in the air carry
$f_t = m g / 4 = 0.49$ N each. In the notebook, the grasp is stable for this
value, and the cube sinks at 12 mm/s, as $f_t / d_t$ predicts. At this speed,
the fingers reach the upper edge of the cube after 2.4 s. With $d_t = 50$
N s/m, the friction force of a finger jumps by up to 2.7 N from one step to
the next.

The damping of Section 1 needs a step of 0.4 microseconds. The implicit
step reaches $d_t = 10^5$ N s/m with $h = 10$ ms, so the explicit method takes
25,000 times as many steps. No saving within a step can compensate this
factor.

Explicit forces can still serve a planner with a short horizon. Within 0.32 s
and at 1 ms per step, the cube creeps by 4 mm, which the next measurement
corrects. The price is ten times as many steps as in Section 1. A simulator
that has to hold a grasp for a minute has no such option.

## 6. Failure modes and trade-offs

The controller solved both tasks with one set of parameters. We now look at
the parameters that decide between success and failure, and at the parts of a
real hand that the test leaves out.

The size of the random changes matters more than their number. With a standard
deviation of 6 mm instead of 12 mm, the two tasks take 0.55 and 0.59 s instead
of 0.27 and 0.35 s, because the fingers explore in smaller moves. With 24 mm,
most samples disturb the cube, and one of the ten runs fails. The number of
samples has a weaker effect. With 64 samples, all runs succeed after 0.45 and
0.42 s. With 1,024 samples, they take 0.22 and 0.28 s, and an update takes
about five times as long.

The planner stops short of its goal. After the first second, the angle to the
goal has a median of 0.02 rad and reaches 0.09 rad in one run. An error of
0.02 rad moves the edge of a face by 0.6 mm, far less than the random changes
of 12 mm. Most changes make the plan worse, and the average hardly moves. A
noise that shrinks to 3 mm near the goal does not remove the error. The hand
becomes quiet, but it no longer finds the regrasp that would correct the cube.

A longer horizon does not help by itself. With 0.48 s and seven instants, a
plan has 84 numbers instead of 60, and the same 256 samples cover them less
densely. The two tasks then take 0.34 and 0.50 s. The number of samples has to
grow with the horizon.

A failed simulation must not enter the average. One state that is not a number
makes the sum in [](#chapter25-eq-plan) useless, and the servos would receive
it as a target. The code gives such a plan an infinite cost and hence the
weight zero. A plan whose residual exceeds a limit deserves the same
treatment, because its cost is the cost of a wrong simulation.

The test leaves out the joints, the sensors and the delays of a real hand. The
fingertips move freely, whereas those of a hand are bound to its links, which
Part III describes. The planner knows the pose of the cube exactly. The
simulated hand waits while the planner computes, whereas a real hand moves on
for 30 ms. Andrychowicz and coauthors turned a cube in a real hand with a
policy that they had trained in simulations with random parameters
[\[3\]](#ch25-andrychowicz2020). Section 7 of Chapter 24 prepares the batch
for this kind of training.

## 7. Summary

Three things carry forward from this chapter.

- A planner that averages random plans by [](#chapter25-eq-plan) needs only
  their simulated costs. It finds contact sequences that nobody specified.
- Replanning corrects errors of the solver and of the parameters after one
  interval. The step of the model must stay below the stability limit of the
  servos.
- An explicit contact force leaves out $W$. Its step then bounds the creep of
  a grasp from below by [](#chapter25-eq-creep), whereas the implicit step of
  Part IV has no such bound.

**Where this leads.** The simulator of Parts I to V is complete. Part VI
relaxes three of its assumptions: steps of order two, constraints on
configurations, and impacts at the nodes of the trajectory. In [Chapter
26](chapter26.md), we begin with the order.

(chapter25-references)=
## 8. References

(ch25-howell2022)=
\[1\] T. Howell, N. Gileadi, S. Tunyasuvunakool, K. Zakka, T. Erez, and Y. Tassa, [Predictive sampling: Real-time behaviour synthesis with MuJoCo](https://arxiv.org/abs/2212.00541), arXiv:2212.00541, 2022. Planning by random search in a simulator, with tasks for hands and legged robots.

(ch25-williams2018)=
\[2\] G. Williams, P. Drews, B. Goldfain, J. M. Rehg, and E. A. Theodorou,
[Information-theoretic model predictive control: Theory and applications to
autonomous driving](https://doi.org/10.1109/TRO.2018.2865891), *IEEE
Transactions on Robotics*, 34(6):1603-1622, 2018. Derivation of the
exponential weights.

(ch25-andrychowicz2020)=
\[3\] M. Andrychowicz et al., [Learning dexterous in-hand
manipulation](https://doi.org/10.1177/0278364919887447), *International
Journal of Robotics Research*, 39(1):3-20, 2020. A real hand turns a cube with
a policy that was trained in simulation.

---

Previous: [Chapter 24: Many simulations at once](chapter24.md).
Next: [Chapter 26: Integrators of higher order](chapter26.md).
