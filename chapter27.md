---
numbering:
  enumerator: 27.%s
---
# Chapter 27: Integrators of higher order

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A method of order two pays for accuracy with many small steps. The midpoint
rule of [Chapter 5](chapter05.md) follows a swinging pendulum for one second
with an error of $1.4 \times 10^{-5}$ rad in 160 steps. An error of $10^{-10}$
rad would take it 61,000 steps, because halving the step divides the error by
only four. Such accuracy matters when one simulation serves as the reference
for another, or when a satellite coasts for months. A method of this chapter
reaches it with 40 steps.

In this chapter, we construct variational integrators of any order. We first
find out what limits the discrete Lagrangians of Part I to order two. We then
raise the order in two ways, by curved paths with better quadrature and by a
composition of steps. Both ways keep the momentum exact and the energy error
bounded. We assume Chapters 2, 4, 5 and 9. Every number comes from the
companion notebook [chapter27_examples.ipynb](chapter27_examples.ipynb), which
asserts it. Readers who want more accuracy from a step that already exists can
go to Section 3. Contact removes the advantage, as Section 6 shows. Readers
who simulate contact can continue with Section 4 of [Chapter 28](chapter28.md)
and with [Chapter 29](chapter29.md).

## 1. The exact discrete Lagrangian

The order of a variational integrator can be read from its discrete Lagrangian
alone. Chapter 3 stated this result without a proof. Chapter 5 then measured
the orders one and two of the rectangle, midpoint and trapezoidal rules, and a
symmetry explained why these orders are even for symmetric rules. Neither
chapter says how to reach order four. We want to find the property of the
discrete Lagrangian that is responsible for the order two.

The exact discrete Lagrangian is the action along the true motion between two
configurations:

(chapter28-eq-exact)=
$$
L_d^E(q_0, q_1, h) = \int_0^h L\big( q(t), \dot{q}(t) \big)\, dt,
\qquad q(0) = q_0, \quad q(h) = q_1 .
$$

Here $q(t)$ solves the Euler-Lagrange equations between $q_0$ and $q_1$. For a
small step, there is one such motion near $q_0$. Below, we prove that the
error of $L_d$ against this function decides the order, and we estimate the
error for the methods of Part I. Readers who accept the result of Chapter 3
can skip to the last paragraph of this section.

An error of order $h^{r+1}$ in the discrete Lagrangian gives an integrator of
order $r$:

(chapter28-eq-order)=
$$
L_d = L_d^E + O(h^{r+1}) \quad \Longrightarrow \quad
q_k = q(t_k) + O(h^r), \quad p_k = p(t_k) + O(h^r) .
$$

The step with $L_d^E$ makes no error, because its derivatives are the exact
momenta [](#chapter02-eq-endpoints). A step with $L_d$ therefore makes the
error that separates the derivatives of the two functions. Marsden and West
prove the statement [\[1\]](#ch27-marsden2001), and Patrick and Cuell close a
gap in the proof [\[2\]](#ch27-patrick2009). The gap is a power of $h$ that
seems to be lost, because a derivative with respect to $q_1$ divides by $h$.
The dropdown shows how it returns.

:::{dropdown} Proof that the order of the discrete Lagrangian is the order of the step
Write the error as $L_d - L_d^E = h^{r+1}\, e(q_0, v, h)$ with
$v = (q_1 - q_0) / h$ and a smooth function $e$. A derivative with respect to
$q_1$ at fixed $q_0$ divides by $h$, so

$$
D_2 L_d = D_2 L_d^E + h^r e_v, \qquad
D_1 L_d = D_1 L_d^E - h^r e_v + O(h^{r+1}) ,
$$

where $e_v$ is the derivative of $e$ with respect to $v$. Both derivatives
have an error of order $h^r$ only. Now start a step from the exact state
$(q_0, p_0)$. The first line of [](#chapter04-eq-pm) determines $q_1$. Let
$q_1^E$ be the exact configuration at the time $h$. The mixed derivative
$D_2 D_1 L_d^E$ is $-M / h + O(1)$, so equating the two expressions for $p_0$
gives

$$
\begin{aligned}
\tfrac{1}{h} M\, (q_1 - q_1^E) + h^r e_v &= O(h^{r+1}), \\
q_1 - q_1^E &= -h^{r+1} M^{-1} e_v + O(h^{r+2}) .
\end{aligned}
$$

The second line of [](#chapter04-eq-pm) contains the same term with the
opposite sign. Since $D_2 D_2 L_d^E = M / h + O(1)$,

$$
p_1 - p_1^E = \tfrac{1}{h} M\, (q_1 - q_1^E) + h^r e_v + O(h^{r+1})
 = O(h^{r+1}) .
$$

One step thus has an error of order $h^{r+1}$ in $q$ and in $p$. A fixed time
contains $1 / h$ steps, and the errors add up to order $h^r$.
:::

A straight path limits the order to two. Between two configurations, its
velocity differs from the true velocity by an amount of order $h$. The true
motion makes the action stationary, so the action changes only with the square
of this difference. Over one step, the action of the straight path is wrong by
$h \cdot h^2 = h^3$, which is order two in [](#chapter28-eq-order). A better
quadrature rule cannot repair this. With two Gauss points on the straight
path, the pendulum still converges with order two in the notebook. The path
has to bend.

## 2. Polynomial paths and quadrature

A path closer to the true motion gives a better discrete Lagrangian. A curved
path needs more information than its two ends, whereas the neighbouring steps
know only the ends. We want to add the missing information without adding
variables to the trajectory.

The **Galerkin discrete Lagrangian** is stationary with respect to the inner
points of a polynomial path:

(chapter28-eq-galerkin)=
$$
L_d(q_0, q_1, h) = \operatorname*{ext}_{q^1, \dots, q^{s-1}}\;
h \sum_{i} b_i\, L\big( q(c_i h), \dot{q}(c_i h) \big), \qquad
q(\tau h) = \sum_{j=0}^{s} \ell_j(\tau)\, q^j .
$$

Here $\ell_j$ is the polynomial of degree $s$ that is one at the node $\tau_j$
and zero at the other nodes. The first and the last node are the ends of the
step, so $q^0 = q_0$ and $q^s = q_1$. The symbol ext denotes the stationary
value, and $c_i$ and $b_i$ are the nodes and weights of a quadrature rule.
Below, we derive the order and solve for the inner points. Readers who know
collocation methods can skip to Section 3 after the table.

The degree of the path and the quadrature rule decide the order together:

| Degree $s$ | Quadrature rule | Order | Error of the pendulum, $h = 1/40$ | Known as |
|---|---|---|---|---|
| 1 | one Gauss point | 2 | $2.3 \times 10^{-4}$ | midpoint rule |
| 1 | both ends | 2 | $5.6 \times 10^{-4}$ | Störmer-Verlet |
| 1 | two Gauss points | 2 | $3.4 \times 10^{-5}$ | |
| 2 | two Gauss points | 4 | $3.0 \times 10^{-8}$ | Gauss collocation |
| 2 | Simpson's rule | 4 | $2.5 \times 10^{-8}$ | Lobatto IIIA-IIIB |
| 3 | three Gauss points | 6 | $1.6 \times 10^{-11}$ | Gauss collocation |

A polynomial of degree $s$ can follow the velocity of the true motion up to an
error of order $h^s$. The square of this error enters the action, which gives
$h^{2s+1}$ over one step and the order $2s$. The quadrature rule must not add
a larger error. Gauss quadrature with $s$ points achieves this, and so does
Lobatto quadrature, which includes both ends and needs $s + 1$ points.
Ober-Blöbaum and Saake analyse further combinations
[\[3\]](#ch27-oberblobaum2015). The names in the last column belong to
Runge-Kutta methods that take the same steps [\[4\]](#ch27-hairer2006).

The inner points never leave their step. No other term of the discrete action
contains them, so the principle of Chapter 3 determines them within the step.
With $S(q^0, \dots, q^s)$ for the sum in [](#chapter28-eq-galerkin), one step
consists of

(chapter28-eq-stages)=
$$
p_k = -\frac{\partial S}{\partial q^0}, \qquad
0 = \frac{\partial S}{\partial q^j} \;\; (0 < j < s), \qquad
p_{k+1} = \frac{\partial S}{\partial q^s} .
$$

The first two groups of equations determine $q^1, \dots, q^s$. The last one is
an evaluation. In the factor graph of [Chapter 6](chapter06.md), the
inner points are variables that touch one factor, so elimination removes them
first. The result is a discrete Lagrangian of $q_0$ and $q_1$ alone. All
theorems of Chapter 3 therefore hold for it: exact momentum, symplecticity and
bounded energy error.

A Galerkin step solves for $s$ times as many unknowns as a step of order two.
A simulator that already owns a fast step of order two can reach order four in
another way.

## 3. Composition of steps

A composition raises the order of any symmetric step without new formulas. The
closed form of Chapter 25 and the elimination of Chapter 17 took much work,
and a new discrete Lagrangian would discard it. We want to call the existing
step several times and let its errors cancel.

Three steps of different lengths cancel the leading error:

(chapter28-eq-composition)=
$$
\begin{aligned}
\Phi^{(4)}_h &= \Phi_{\gamma_1 h} \circ \Phi_{\gamma_0 h} \circ \Phi_{\gamma_1 h}, \\
\gamma_1 &= \frac{1}{2 - 2^{1/3}} \approx 1.351, \qquad
\gamma_0 = 1 - 2 \gamma_1 \approx -1.702 .
\end{aligned}
$$

Here $\Phi_h$ is the step $(q_k, p_k) \mapsto (q_{k+1}, p_{k+1})$ of length
$h$. Suzuki and Yoshida published this composition in 1990
[\[5\]](#ch27-suzuki1990), [\[6\]](#ch27-yoshida1990). Below, we derive the
coefficients, discuss the negative length and show that the result is again a
variational integrator. Readers who only want to use the composition can skip
to Section 4.

The coefficients follow from the errors of the three steps. A symmetric step
of length $\gamma h$ has the error $\gamma^3 h^3 e$ to leading order, and the
vector $e$ is the same for all three steps. The steps together cover the time
$h$ if $2 \gamma_1 + \gamma_0 = 1$, and their errors cancel if
$2 \gamma_1^3 + \gamma_0^3 = 0$. The two equations have the solution in
[](#chapter28-eq-composition). The composition is symmetric like its parts, so
its order is even (Section 5 of Chapter 5). It exceeds two and is therefore
four.

The middle step runs backward in time. The cubes of the lengths have to add up
to zero, so every composition of this kind contains a negative length. The
three steps cover the distance $4.4 h$ in total, and each of them is longer
than $h$. The errors are therefore larger than those of a Galerkin method, and
the limit of stability is lower. Suzuki's composition with four steps of
$0.414 h$ around one of $-0.658 h$ is more accurate. With 40 long steps, the
error of the pendulum is $8.7 \times 10^{-8}$ rad instead of
$2.1 \times 10^{-6}$ rad.

Damping and contact exclude a step backward in time. A damper that runs
backward adds energy, and the impulse of a contact would have to pull.
Composition therefore serves conservative systems, or the conservative part of
a motion.

The composition is again a variational integrator. The two intermediate
configurations are inner points of the long step, as in Section 2:

$$
L_d^{(4)}(q_0, q_1, h) = \operatorname*{ext}_{q',\, q''}\;
L_d(q_0, q', \gamma_1 h) + L_d(q', q'', \gamma_0 h)
 + L_d(q'', q_1, \gamma_1 h) .
$$

Stationarity with respect to $q'$ and $q''$ is the discrete Euler-Lagrange
equation between the three steps. The momentum of a symmetry is conserved
exactly, and the energy error stays bounded.

Both constructions so far used sums of configurations or the step of Part I. A
rigid body needs them on a Lie group.

## 4. Higher order on Lie groups

A polynomial path of rotations has to live in the Lie algebra. The sum of
configurations in [](#chapter28-eq-galerkin) has no meaning for rotation
matrices. Chapter 10 met this obstacle for the straight path and replaced the
path by the retraction of a velocity. We want to bend this path in the same
way as in flat coordinates.

The retraction of a polynomial is a curved path on the group:

(chapter28-eq-group-path)=
$$
\begin{aligned}
q(\tau h) &= q_0\, \psi\big( \xi(\tau) \big), &
v(\tau h) &= \tfrac{1}{h}\, \mathrm{d}\psi_{\xi(\tau)}\, \xi'(\tau), \\
\xi(0) &= 0, &
\xi(1) &= \psi^{-1}\big( q_0^{-1} q_1 \big) .
\end{aligned}
$$

Here $\xi$ is a polynomial of degree $s$ with values in the Lie algebra, and
its values at the inner nodes are the inner points of
[](#chapter28-eq-galerkin). The body velocity follows from the definition of
the tangent matrix [](#chapter11-eq-tangent). On $\mathbb{R}^n$, the path is
$q_0 + \xi(\tau)$, and the formula returns to Section 2. For $s = 1$ and the
exponential map, $v$ is constant, and the formula returns to
[](#chapter11-eq-ld).

The order is again $2s$. The logarithm of the true motion is a smooth curve in
a vector space, and a polynomial approximates it as well as before. For a
tumbling block of 1 kg with the sides of Chapter 10, which starts with the
angular velocity $(1, 8, 1)$ rad/s, the notebook measures the order 4.0 for
$s = 2$ and 5.9 for $s = 3$. Hall and Leok construct integrators of this kind
for arbitrary order [\[7\]](#ch27-hall2017).

The world momentum of a free body stays exact. The path depends on $q_0$ only
through the factor on the left. A rotation of the world moves the whole path
and leaves the body velocity and hence $L_d$ unchanged, and the discrete
Noether theorem applies. In the notebook, the world momentum of the block
changes by less than $10^{-13}$ of its value in one second.

Composition needs no change on a group. Its derivation used only the error of
a symmetric step. Section 5 of Chapter 10 showed that the step of Part II is
symmetric for both retractions, so [](#chapter28-eq-composition) turns it into
a step of order four.

## 5. Realization

The step functions of Parts I and II already accept both constructions. The
function `group_step` asks for a discrete Lagrangian, and flat coordinates are
the group `Euclidean(n)`. We therefore need one class for
[](#chapter28-eq-galerkin) and one function for [](#chapter28-eq-composition).

A Galerkin discrete Lagrangian satisfies the protocol `DiscreteLagrangian`:

```python
@model
class Galerkin:
    """The discrete Lagrangian of paths q0 psi(xi) with xi of degree s."""
    lagrangian: Lagrangian
    psi: Retraction = static()
    degree: int = static(2)
    rule: tuple = static(gauss(2))           # nodes and weights
    iterations: int = static(4)

    def __call__(self, q0, q1, h):
        end = self.psi.inverse(between(self.psi.group, q0, q1))
        action = partial(self.action, q0, end, h)
        x = self.straight(end)               # the inner points
        for _ in range(self.iterations):
            x = jax.lax.stop_gradient(newton_update(action, x))
        return action(newton_update(action, x))
```

The method `action` evaluates the sum in [](#chapter28-eq-galerkin) along the
path [](#chapter28-eq-group-path). Newton's method makes it stationary with
respect to the inner points, starting from the straight path. The library
writes this loop with `jax.lax.scan`, which compiles faster.

The last Newton update carries the derivatives. The function `group_step`
differentiates the discrete Lagrangian twice. The first derivative does not
see the inner points move, because the action is stationary there. The second
derivative does. Differentiating one update at the solution gives it exactly,
and `stop_gradient` spares the work for the others.

A step that solves for all points of the path together is over 10 times
faster. The function `group_step` finds the inner points anew whenever it
evaluates or differentiates the discrete Lagrangian. The function
`galerkin_step(Ld, q, p, h)` applies Newton's method to the first two groups
of equations in [](#chapter28-eq-stages) at once. Both functions compute the
same step, and the second serves the measurements below.

A composition maps a step to a longer step:

```python
def composed(step, lengths=TRIPLE_JUMP):
    """A step of length h that consists of steps of the lengths w h."""
    def long_step(q, p, h):
        for w in lengths:
            q, p = step(q, p, w * h)
        return q, p
    return long_step
```

The argument is any function of a configuration, a momentum and a step size,
for example `group_step` with its first arguments fixed.

Two tests compare the new class with known methods. With $s = 1$ and one
Gauss point, `Galerkin` equals the midpoint rule of Chapter 5 to
$10^{-14}$. With $s = 2$ and two Gauss points, one step of the pendulum agrees
with the Runge-Kutta form of Gauss collocation to $10^{-13}$.

## 6. Accuracy and work for the tumbling block

A step of higher order pays only if it saves more steps than it costs. A
Galerkin step with $s = 2$ solves for twice as many unknowns, and the
composition calls its step three times. We want to know at which accuracy the
methods of order four overtake those of order two. We compare them on the
tumbling block of Section 4.

Order four pays off for errors below about 0.003 rad ([](#fig-work), left).
For a larger error, 25 to 50 steps of order two per second are the cheapest
choice. For an error of $10^{-5}$ rad, the step of order two needs about 11 ms
of computing time on one core of a laptop, and Suzuki's composition of five
steps needs about 1.6 ms. This composition is faster than the one with three
steps, because the smaller error is worth more than the two additional steps.
The quadratic path takes more than twice the time of the five steps, because
Newton's method solves six coupled equations, and its error for the same $h$
is 3.5 times as large. The cubic path has order six and is the fastest method
for errors below $10^{-6}$ rad.

:::{figure} figures/WorkPrecision.svg
:label: fig-work
:alt: Left: the error of the rotation of a tumbling block after one second against the computing time, both on logarithmic axes. The curve of order two falls slowly from 0.01 at 0.3 milliseconds to 0.000003 at 19 milliseconds. The curves of the compositions of three and five steps cross it near 0.003 and 0.002 and fall twice as steeply. The quadratic path lies to the right of both compositions. The cubic path is the steepest and passes the five steps near 0.000001. Right: the largest relative energy error in every 10 seconds over 1000 seconds. Order two, three steps, the quadratic path and five steps are horizontal lines at 0.0005, 0.000005, 0.00000006 and 0.00000003. The curve of the Runge-Kutta method of order four rises from 0.0000006 to 0.00005.

The methods of order four need less time than the step of order two for small
errors, and their energy error does not grow with the simulated time.
:::

The energy error keeps its bound at order four ([](#fig-work), right). Over
50,000 steps of 20 ms, the relative error of the block's energy stays below
$4.8 \times 10^{-6}$ for three steps, $6.0 \times 10^{-8}$ for the quadratic
path and $3.0 \times 10^{-8}$ for five steps. The Runge-Kutta method of order
four changes the energy by $6.4 \times 10^{-7}$ in the first ten seconds. Its
error grows in proportion to the time and reaches $5.1 \times 10^{-5}$ after
1,000 s.

An impact removes the advantage. A ball follows a parabola between two
impacts, and the methods of order two already compute a parabola exactly. The
whole error comes from the impacts, which the step of Part IV resolves only to
within $h$. For the rocking block of [Chapter 24](chapter24.md), the error of
the tilt after one impact, averaged over many initial tilts, is 0.038, 0.021
and 0.010 rad with steps of 10, 5 and 2.5 ms. This is order one, and a better
path between the impacts does not change it. Higher order pays for motion
without contact, such as the flight of a satellite or the swing of an arm.

## 7. Summary

Three things carry forward from this chapter.

- The error of the discrete Lagrangian against the action of the true motion
  decides the order [](#chapter28-eq-order). A straight path limits it to two.
- A polynomial path of degree $s$ with a matching quadrature rule gives order
  $2s$ [](#chapter28-eq-galerkin). On a Lie group, the polynomial lives in the
  Lie algebra.
- Three calls of a symmetric step give order four
  [](#chapter28-eq-composition). One of them runs backward in time, which
  excludes damping and contact.

**Where this leads.** Every constraint so far restricted the configuration. A
wheel that rolls without slipping restricts the velocity and leaves the
configuration free. [Chapter 28](chapter28.md) extends the principle to such
constraints.

(chapter28-references)=
## 8. References

(ch27-marsden2001)=
\[1\] J. E. Marsden and M. West, [Discrete mechanics and variational
integrators](https://doi.org/10.1017/S096249290100006X), *Acta Numerica*,
10:357-514, 2001. The exact discrete Lagrangian, the order theorem and
Galerkin methods.

(ch27-patrick2009)=
\[2\] G. W. Patrick and C. Cuell, [Error analysis of variational integrators
of unconstrained Lagrangian
systems](https://doi.org/10.1007/s00211-009-0245-3), *Numerische Mathematik*,
113(2):243-264, 2009. A complete proof of the order theorem.

(ch27-oberblobaum2015)=
\[3\] S. Ober-Blöbaum and N. Saake, [Construction and analysis of higher order
Galerkin variational integrators](https://doi.org/10.1007/s10444-014-9394-8),
*Advances in Computational Mathematics*, 41(6):955-986, 2015. Order, stability
and cost for combinations of paths and rules.

(ch27-hairer2006)=
\[4\] E. Hairer, C. Lubich, and G. Wanner, [*Geometric Numerical Integration*](https://doi.org/10.1007/3-540-30666-8), 2nd ed., Springer, 2006. Collocation, compositions and symplectic Runge-Kutta methods.

(ch27-suzuki1990)=
\[5\] M. Suzuki, [Fractal decomposition of exponential operators with
applications to many-body theories and Monte Carlo
simulations](https://doi.org/10.1016/0375-9601(90)90962-N), *Physics Letters
A*, 146(6):319-323, 1990. Compositions of three and of five steps.

(ch27-yoshida1990)=
\[6\] H. Yoshida, [Construction of higher order symplectic
integrators](https://doi.org/10.1016/0375-9601(90)90092-3), *Physics Letters
A*, 150(5-7):262-268, 1990. The composition of three steps, and compositions
of order six and eight.

(ch27-hall2017)=
\[7\] J. Hall and M. Leok, [Lie group spectral variational
integrators](https://doi.org/10.1007/s10208-015-9287-3), *Foundations of
Computational Mathematics*, 17(1):199-257, 2017. Polynomial paths in the Lie
algebra.

---

Previous: [Chapter 26: Turning a cube in the hand](chapter26.md).
Next: [Chapter 28: Rolling without slipping](chapter28.md).
