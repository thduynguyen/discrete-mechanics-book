---
numbering:
  enumerator: 25.%s
---
# Chapter 25: Many simulations at once

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A controller that plans by simulation compares hundreds of futures before
every decision. With 256 futures of 32 time steps and 25 decisions per second,
it needs 200,000 steps per second. The generic step of Chapter 23 takes about
0.2 ms for a cube between four fingertips. One core would compute for 45
seconds to plan a single second of motion.

In this chapter, we restructure the time step of [Chapter 23](chapter23.md)
for thousands of simulations that run side by side. We store rotations as unit
quaternions, write the free step in closed form, and fix the number of
contacts and of solver iterations. The new step computes the same motion as
the old one, and a test confirms it. We assume Chapters 10, 21 and 22. The
companion notebook [chapter25_examples.ipynb](chapter25_examples.ipynb)
measures every number of this chapter on a laptop with ten cores. Readers who
only want to use the batch can read Sections 1 and 6 and continue with
[Chapter 26](chapter26.md).

## 1. From one simulation to a batch

A batch is fast only if every simulation executes the same instructions. A
graphics processor, and the vector unit of a core, apply one instruction to
many numbers at once. If one simulation needs another iteration, all others
wait for it. If one simulation has more contacts than another, their arrays no
longer form one block of memory. We want a step whose sequence of operations
does not depend on the data.

The code of Parts I to IV has prepared this. Its arrays have fixed shapes, its
loops have fixed lengths, and its functions have no side effects. The function
`jax.vmap` therefore turns a step for one state into a step for many states
without a change of the code. What remains is to remove work that a batch
repeats millions of times.

Five parts of the simulator need a form that suits a batch:

| Part | Parts II to IV | Batch | Section |
|---|---|---|---|
| Rotation | matrix with nine numbers | unit quaternion with four | 2 |
| Free step | Newton's method on automatic derivatives | closed form | 3 |
| Contacts | all pairs that could touch | the $m$ closest | 4 |
| Solver | enough iterations for every case | a fixed budget and a returned residual | 5 |
| Parameters | the same in every simulation | one set for each simulation | 7 |

The running example is the scene of the next chapter. A cube of 0.2 kg with
sides of 60 mm lies on a palm, and four spherical fingertips of 50 g surround
it. A **servo**, a spring with a damper, pulls each fingertip to a target
position. The scene has five bodies and 12 possible contacts, eight between
the corners of the cube and the palm and four with the fingertips.

We begin with the state, which every other part of the simulator reads.

## 2. Rotations as unit quaternions

A product of many rotation matrices loses its orthogonality. Each
multiplication adds a rounding error, and nothing removes it. After 100,000
steps, the entries of $R^\top R - I$ have grown to $5 \times 10^{-14}$ in
64-bit numbers, which is harmless, and to $3 \times 10^{-5}$ in the 32-bit
numbers that graphics processors prefer. We want a representation that is
smaller and that one cheap operation repairs.

A **unit quaternion** describes a rotation by four numbers:

(chapter26-eq-quaternion)=
$$
a = \begin{bmatrix} a_0 \\ a_v \end{bmatrix}
= \begin{bmatrix} \cos \tfrac{\theta}{2} \\ \sin \tfrac{\theta}{2}\; n \end{bmatrix},
\qquad
R(a) = (a_0^2 - a_v \cdot a_v)\, I + 2\, a_v a_v^\top + 2\, a_0\, \hat{a}_v .
$$

Here $\theta$ is the angle and $n$ the unit axis of the rotation. The vector
has length one, and $a$ and $-a$ describe the same rotation. Below, we give
the product, the inverse and the Cayley map. Readers who know quaternions from
a robotics library can skip to Section 3 after the formula of the Cayley map.

Two rotations are composed with 16 multiplications:

$$
a\, b = \begin{bmatrix} a_0 b_0 - a_v \cdot b_v \\
a_0\, b_v + b_0\, a_v + a_v \times b_v \end{bmatrix},
\qquad
a^{-1} = \begin{bmatrix} a_0 \\ -a_v \end{bmatrix} .
$$

The product satisfies $R(a b) = R(a) R(b)$, and rounding errors change only
the length of $a$ and its direction by a negligible angle. A division by
$\lVert a \rVert$ after every step restores the length. Solà derives these
formulas and discusses the conventions in use [\[1\]](#ch25-sola2017).

The Cayley map of a quaternion is one division:

(chapter26-eq-cayley)=
$$
\mathrm{cay}(w) = \frac{1}{\sqrt{1 + \tfrac{1}{4} \lVert w \rVert^2}}
\begin{bmatrix} 1 \\ \tfrac{1}{2} w \end{bmatrix},
\qquad
\mathrm{cay}^{-1}(a) = \frac{2\, a_v}{a_0} .
$$

It is the map of Section 6 of [Chapter 11](chapter11.md) and needs no
trigonometric function. The proof is in the dropdown.

:::{dropdown} Proof that both forms of the Cayley map agree
The matrix $\mathrm{cay}(w) = (I - \tfrac{1}{2} \hat{w})^{-1} (I +
\tfrac{1}{2}
\hat{w})$ commutes with $\hat{w}$ and keeps $w$ fixed, so it is a rotation about $w$. In the plane perpendicular to $w$, the matrix $\hat{w}$ acts as the multiplication by $i
\lVert w \rVert$ in the complex plane. The rotation is therefore the
multiplication by

$$
\frac{1 + \tfrac{i}{2} \lVert w \rVert}{1 - \tfrac{i}{2} \lVert w \rVert},
$$

whose angle is $\theta = 2 \arctan(\lVert w \rVert / 2)$. Hence
$\tan(\theta / 2) = \lVert w \rVert / 2$. The quaternion with
$a_v / a_0 = \tan(\theta / 2)\, n = w / 2$ and length one is
[](#chapter26-eq-cayley).
:::

The class `UnitQuaternion` satisfies the protocol `LieGroup` of [Chapter
11](chapter12.md). It implements `compose`, `inverse`, `exp`, `log` and `Ad`
with the formulas of this section, and `QuaternionCayley` satisfies
`Retraction`. The generic step of Part II therefore runs on quaternions
without a change. In the notebook, 20 steps on `SO3` and on `UnitQuaternion`
lead to the same rotation up to $10^{-15}$.

The state of a body now consists of 13 numbers. They are the quaternion, the
position, the angular momentum in the body frame and the linear momentum. The
next question is how to advance them with as little work as possible.

## 3. The step in closed form

The generic step spends its time on derivatives that are known in advance. It
differentiates the discrete Lagrangian twice to obtain a Jacobian of size
$30 \times 30$ for the five bodies, and it repeats this in every Newton
iteration. For bodies without joints, the bodies do not interact during the
free step, and Chapter 11 has already differentiated the Lagrangian by hand.
We want to use these results.

For one body, the step consists of explicit formulas and one cubic equation:

(chapter26-eq-step)=
$$
\begin{aligned}
\nu &= \frac{P_k + \tfrac{h}{2} F(x_k)}{m + \tfrac{h}{2} d}, \\
\pi_k &= \mathcal{I} \omega + \tfrac{h}{2}\, \omega \times \mathcal{I} \omega
 + \tfrac{h^2}{4} (\omega \cdot \mathcal{I} \omega)\, \omega, \\
x_{k+1} &= x_k + h\, \nu, \qquad
a_{k+1} = a_k\, \mathrm{cay}(h\, \omega), \\
P_{k+1} &= m\, \nu + \tfrac{h}{2} \big( F(x_{k+1}) - d\, \nu \big), \qquad
\pi_{k+1} = \pi_k - h\, \omega \times \mathcal{I} \omega .
\end{aligned}
$$

Here $\pi$ is the angular momentum in the body frame and $P$ the linear
momentum. The force $F(x) = k\, (x^* - x) - m g\, e_z$ contains the spring of
the servo with the target $x^*$ and the weight, and $d$ is the damping of the
servo. Below, we explain where the formulas come from, derive the response to
an impulse and assemble the step with contact. Readers who only use the step
can skip to the listing.

The lines for the rotation are the Cayley step [](#chapter12-eq-cayley). The
lines for the translation are the Störmer-Verlet step of Chapter 5, in which
the damping acts on the velocity of the step. The cubic equation for $\omega$
is solved by three Newton iterations on a $3 \times 3$ matrix. A fingertip
that a mechanism keeps from turning gets a large moment of inertia, so the
same formulas serve every body.

The contact problem needs the change of the velocity per unit impulse. For the
translation, it is $1 / (m + \tfrac{h}{2} d)$. For the rotation, it follows
from the derivative of the cubic equation:

(chapter26-eq-response)=
$$
\begin{aligned}
\Delta \omega &= S^{-1} \Delta \pi, \\
S &= \mathcal{I} + \tfrac{h}{4} \big( \hat{\omega} \mathcal{I} - \mathcal{I} \hat{\omega} \big)
 + \tfrac{h^2}{4} \big( (\omega \cdot \mathcal{I} \omega) I + \omega (\mathcal{I} \omega)^\top + (\mathcal{I} \omega)\, \omega^\top \big) .
\end{aligned}
$$

This matrix is the symmetric part of the derivative, as Section 6 of Chapter
22 requires. The code inverts it by Cramer's rule, which uses three cross
products. A general routine for linear systems would treat the small matrices
of a batch one by one. It takes more than ten times as long in the notebook.

:::{dropdown} Derivation of the response
Let $\pi(\omega)$ denote the right-hand side of the cubic equation. A change
$\Delta \omega$ changes it by

$$
\Delta \pi = \Big( \mathcal{I} + \tfrac{h}{2} \big( \hat{\omega} \mathcal{I} - \widehat{\mathcal{I} \omega} \big)
 + \tfrac{h^2}{4} \big( (\omega \cdot \mathcal{I} \omega) I + 2\, \omega (\mathcal{I} \omega)^\top \big) \Big) \Delta \omega .
$$

The symmetric part of $\widehat{\mathcal{I} \omega}$ is zero, and that of
$\hat{\omega} \mathcal{I}$ is
$\tfrac{1}{2} (\hat{\omega} \mathcal{I} - \mathcal{I} \hat{\omega})$. The
symmetric part of $2\, \omega (\mathcal{I} \omega)^\top$ is
$\omega (\mathcal{I} \omega)^\top + (\mathcal{I} \omega)\, \omega^\top$. Their
sum is $S$.
:::

The function `batch_step` combines these formulas with the geometry, the law
and the solver of Chapter 23:

```python
def batch_step(bodies, geometry, law, solver, s, target, h, iterations=3):
    omega, nu = step_velocity(bodies, s, target, h, iterations)
    v = jnp.concatenate([omega, nu], axis=1).reshape(-1)
    response = body_response(bodies, omega, h)
    contacts = geometry((jax.vmap(rotation)(s.quat), s.x))
    G, b = law.terms(contacts, h)
    problem = ContactProblem(response, v, contacts.J, G, b, contacts.mu,
                             law.beta, law.cone)
    lam = solver(problem)
    kick = (problem.rows.T @ lam.reshape(-1)).reshape(-1, 6)
    s = State(s.quat, s.x, s.spin + kick[:, :3], s.push + kick[:, 3:])
    omega, nu = step_velocity(bodies, s, target, h, iterations)
    ...
```

The listing leaves out the field `approach` of the contacts, which only a law
with restitution reads, and the last lines, which update the state by
[](#chapter26-eq-step). The structure is that of `contact_step`: a free
velocity, a contact problem, and a final velocity with the impulses added to
the momentum. The geometry, the contact law and the solver are the same
objects as before.

The closed form equals the generic step to rounding error. In ten random
states of the scene, positions, momenta and impulses of the two
implementations differ by less than $10^{-12}$. This test matters more than
the speed, because it transfers every property that Parts I to IV proved for
the generic step. For a batch of 80 simulations, the time per step falls from
220 to 22 microseconds on one core.

Most of the remaining time goes into the contact problem, whose size depends
on the number of contacts.

## 4. A fixed number of contacts

The number of touching points changes during a simulation, whereas the shape
of an array must not. A cube on a palm touches it with four corners, with two
when it tips over an edge, and with none in the air. A list of the current
contacts would have a different length in every simulation. We want arrays of
one size that represent all cases.

A contact that does not touch needs no special treatment. The offset
$b = \phi(q_k) / h$ of Chapter 20 is large for a corner far above the floor,
the relative velocity stays positive, and the contact law returns the impulse
zero. A geometry can therefore return every pair that could ever touch. The
impulses select the active contacts themselves ([](#fig-contact-slots)).

:::{figure} figures/ContactSlots.svg
:label: fig-contact-slots
:alt: Three scenes with a cube, a palm and four fingertips, and a row of twelve cells below each scene. The first eight cells belong to the corners of the cube and the last four to the fingertips. When the cube rests on the palm, four corner cells are filled. When it tips over an edge, two corner cells and three finger cells are filled. When the fingers hold it in the air, only the four finger cells are filled.

Every simulation of a batch has the same contact slots, and the slots of
points that do not touch carry a zero impulse.
:::

Contacts that cannot touch still cost time. The matrix $W$ grows with the
square of the number of contacts, and at most four of the eight corners of a
cube touch the palm at the same time. The class `Closest` wraps another
geometry and keeps the $m$ contacts with the smallest gaps:

```python
@model
class Closest:
    """The m contacts of a geometry that have the smallest gaps."""
    geometry: ContactGeometry
    m: int = static()

    def __call__(self, q):
        contacts = self.geometry(q)
        _, keep = jax.lax.top_k(-contacts.gap, self.m)
        return jax.tree.map(lambda leaf: leaf[keep], contacts)
```

Eight of the 12 contacts suffice for the scene. A step then takes 11 instead
of 22 microseconds. The paths of the bodies differ by less than $10^{-7}$ m in
80 simulations of half a second.

The capacity $m$ has to cover the largest number of points that touch at once.
A contact that is left out does not exist for the solver, and the bodies pass
through each other there. For a scene with many bodies, a test should count
the gaps below zero among the contacts that were dropped.

The contact problem now has a fixed size. The time to solve it depends on the
number of iterations.

## 5. A fixed number of iterations

A convergence test would make every simulation wait for the slowest one. In a
batch of 1,000 contact problems, one difficult problem occurs almost always,
so the batch would always run for the largest number of iterations. We want to
choose the number in advance and to know what it costs in accuracy.

Each sweep of Gauss-Seidel buys accuracy at a constant price:

| Sweeps | Time per step | Median residual | Largest residual | Drift of a held cube in 10 s |
|---|---|---|---|---|
| 5 | 6 µs | 16 mm/s | 60 mm/s | 0.44 mm |
| 10 | 8 µs | 5.4 mm/s | 30 mm/s | 0.49 mm |
| 20 | 11 µs | 1.4 mm/s | 11 mm/s | 0.003 mm |
| 40 | 17 µs | 0.35 mm/s | 5 mm/s | 0.0003 mm |
| 100 | 34 µs | 0.05 mm/s | 2 mm/s | 0.0002 mm |

The last column shows the effect of the error on a task. The fingers hold the
cube for 10 s with constant targets, and the cube should not move. With 5 or
10 sweeps it creeps by half a millimetre, and with 20 sweeps it stays in
place.

A solver that stops early must still return moderate impulses. The iterates of
Gauss-Seidel lie in the friction cone after every sweep, and a truncated run
is only inaccurate. Newton's method of Chapter 22 behaves differently. After 8
iterations, it has solved half of the steps to rounding error, but some steps
end with a residual of many metres per second, because the impulse is the
residual velocity divided by a small compliance. One such step ends a
simulation. Newton's method therefore needs its full budget of 20 iterations,
which costs about 30 times as much as 20 sweeps.

Every step returns its residual. The caller can then discard a simulation
whose residual exceeds a limit, and a long run can report its largest
residual. A batch without this number hides its failures, because nobody looks
at 1,000 animations.

## 6. Batches, devices and precision

All pieces now have fixed shapes and fixed lengths. We want to run them on all
cores of a processor and to know how many simulations are worth starting at
once.

One line turns a rollout into a batch:

```python
rollouts = jax.jit(jax.vmap(partial(
    batch_rollout, bodies, geometry, law, solver, state, h=0.01)))
states, impulses, residuals = rollouts(targets)   # targets: (B, steps, n, 3)
```

The function maps over the first axis of `targets`, so all simulations start
from the same state and follow different targets. The argument `in_axes` of
`jax.vmap` selects other arrays, for example one start state for each
simulation. A second function, `jax.device_put` with a sharding, distributes
the batch over several devices. These can be the cores of a processor or
several graphics processors.

The throughput saturates at about 64 simulations per core
([](#fig-throughput)):

:::{figure} figures/Throughput.svg
:label: fig-throughput
:alt: Two curves of time steps per second against the number of simulations in the batch, from 1 to 4096 on a logarithmic axis. The curve of one device rises from about 60,000 to about 90,000 and stays flat. The curve of eight devices crosses the dashed goal of 200,000 at 64 simulations, reaches about 320,000 at 512 and falls to about 230,000 at 4096.

A batch on eight cores exceeds the 200,000 steps per second that the
controller needs.
:::

On the laptop of the notebook, one device reaches about 90,000 steps per
second and eight devices reach about 300,000. The goal of 200,000 steps per
second is met. The rate falls again for 4,096 simulations, and a larger set
runs faster as several batches of 512, one after the other. A
graphics processor runs the same code. Its larger number of cores rewards
batches of thousands of simulations, and simulators that were designed for it
report hundreds of thousands to millions of steps per second
[\[2\]](#ch25-makoviychuk2021), [\[3\]](#ch25-freeman2021). We have not
measured the code of this book on one.

Numbers with 32 bits suffice for rollouts of a few seconds. After 10 s, the
positions of the held cube differ by less than $10^{-6}$ m between 32-bit and
64-bit numbers, which is less than the error of 20 sweeps. Tests of energy and
momentum over many steps need 64 bits, because their errors are smaller than
the rounding error of a 32-bit number. For this reason, the companion code
enables 64 bits by default.

So far, all simulations of a batch had the same bodies.

## 7. Different parameters in every simulation

A controller does not know the mass and the friction of the object in its
hand. A plan that works for one friction coefficient can drop the cube for
another. We want to try a plan on many plausible objects at once.

A batch can vary every number that is a leaf of a class. The mass is a leaf of
`DrivenBodies`, and the friction coefficient is a leaf of `BoxOnFloor` and
`SpheresOnBox`. The function `jax.vmap` maps over them as it maps over states.
In the notebook, four fingers squeeze 200 cubes with random masses and
friction coefficients and lift them by 30 mm. Friction can carry the weight if
$4 \mu N \geq m g$ for the normal force $N$ of each finger. The 185 cubes that
satisfy this condition rise with the fingers, and the other 15 stay on the
palm.

Training on random parameters is called **domain randomization**. Peng and
coauthors trained a controller on simulations with random masses, friction
coefficients and delays, and it worked on the real robot without further
training [\[4\]](#ch25-peng2018). A controller that plans can use the same
idea and average the cost of a plan over several objects.

The same batch serves as an environment for reinforcement learning. Such an
environment is a function from a state and an action to a new state and a
reward. Here the action is the vector of targets, `batch_step` returns the new
state, and the reward is a function of it. A simulation that has ended is
reset by `jnp.where` between its state and a start state, so the batch never
changes its shape. The learning algorithm is a separate subject, and the
simulator does not depend on it.

## 8. Summary

Three things carry forward from this chapter.

- A batch needs a step whose operations do not depend on the data: a fixed
  number of contacts, a fixed number of iterations and no search for
  convergence.
- With unit quaternions and the Cayley map [](#chapter26-eq-cayley), the free
  step has the closed form [](#chapter26-eq-step). It equals the generic step
  to rounding error.
- A fixed budget trades accuracy for time. Every step returns its residual, so
  the caller knows the price.

**Where this leads.** The batch now simulates hundreds of futures within a few
hundredths of a second. In [Chapter 26](chapter26.md), a controller uses it to
turn a cube in a hand.

(chapter26-references)=
## 9. References

(ch25-sola2017)=
\[1\] J. Solà, [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508), arXiv:1711.02508, 2017. Formulas and conventions for unit quaternions as rotations.

(ch25-makoviychuk2021)=
\[2\] V. Makoviychuk et al., [Isaac Gym: High performance GPU-based physics simulation for robot learning](https://arxiv.org/abs/2108.10470), arXiv:2108.10470, 2021. Thousands of simulations of robots on one graphics processor.

(ch25-freeman2021)=
\[3\] C. D. Freeman, E. Frey, A. Raichuk, S. Girgin, I. Mordatch, and O. Bachem, [Brax: A differentiable physics engine for large scale rigid body simulation](https://arxiv.org/abs/2106.13281), arXiv:2106.13281, 2021. A simulator written in JAX, with measured throughput on accelerators.

(ch25-peng2018)=
\[4\] X. B. Peng, M. Andrychowicz, W. Zaremba, and P. Abbeel, [Sim-to-real
transfer of robotic control with dynamics
randomization](https://doi.org/10.1109/ICRA.2018.8460528), *IEEE International
Conference on Robotics and Automation (ICRA)*, 3803-3810, 2018. Random
physical parameters during training.

---

Previous: [Chapter 24: A falling block, a rocking block and a two-finger grasp](chapter24.md).
Next: [Chapter 26: Turning a cube in the hand](chapter26.md).
