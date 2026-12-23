---
numbering:
  enumerator: 20.%s
---
# Chapter 20: The contact problem of one time step

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A block falls flat on a floor and touches it with four corners at once. An
impulse that stops one corner also turns the block, so the opposite corner
moves toward the floor at 1.66 times the speed of the impact. A simulator that
stops the four corners one after the other ends the pass with two corners that
still move into the floor, at 0.46 and 0.68 of the speed of the impact. The
impulses of all contacts must be found together, within one time step, and
before anyone knows which corners will stay on the floor.

In this chapter, we derive the problem that determines these impulses. We
first add the contact law of Chapter 19 to the constrained step of Chapter 14.
We then reduce the step to a small problem for the impulses alone, add a
compliance and a switch for the friction correction, and prove that the
problem has a solution. At the end, we separate the properties of the step
that are exact from those that hold up to a small error. We assume
[Chapter 14](chapter14.md) and [Chapter 19](chapter19.md). Readers who know
time stepping for contact can proceed to [Chapter 21](chapter21.md), which
lists the contact models that the problem contains.

## 1. The time step with contacts

Chapter 19 states the law of a contact for the velocity at one instant,
whereas a time step relates two configurations. We want to insert the law into
the constrained step so that the momentum stays balanced and the bodies do not
overlap at the end of the step.

The step solves the balance of momentum together with the law of every
contact:

(chapter21-eq-step)=
$$
\begin{aligned}
p_k + J(q_k)^\top \lambda_k
 &= -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \\
\lambda_k &\in K_\mu, \qquad \hat{w}_k \in K_\mu^*, \qquad
 \lambda_k \cdot \hat{w}_k = 0, \\
p_{k+1} &= D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
\end{aligned}
$$

The first and the third line are those of [](#chapter15-eq-step), and the law
[](#chapter20-eq-law) replaces the equation $\phi(q_{k+1}) = 0$. For $m$
contacts, $\lambda_k \in \mathbb{R}^{3m}$ collects their impulses, $J$ stacks
their Jacobians, and the second line holds for each contact. Joints keep their
own equations, which we do not repeat. Below, we define the velocity
$\hat{w}_k$ of the step. Readers who know the method of Stewart and Trinkle
[\[1\]](#ch20-stewart1996) can skip to Section 2.

The gap at the end of the step depends on the velocity of the step:

(chapter21-eq-gap)=
$$
\phi(q_{k+1}) = \phi(q_k) + h\, J_n(q_k)\, v_k + O(h^2), \qquad
v_k = \frac{1}{h}\, \psi^{-1}\big( q_k^{-1} q_{k+1} \big) .
$$

The row $J_n$ is the normal part of $J$, and $v_k$ is the discrete velocity
[](#chapter11-eq-velocity) of the step from $q_k$ to $q_{k+1}$. The bodies do
not overlap at the end of the step if this expression is not negative.
Dividing it by $h$ turns the condition into one for a velocity, which the
contact law requires.

The contact velocity of the step contains the gap as an offset:

(chapter21-eq-offset)=
$$
w_k = J(q_k)\, v_k + b_k, \qquad b_k = \frac{\phi(q_k)}{h}\, e_n .
$$

Its normal component is the predicted gap divided by $h$. The condition
$w_n \geq 0$ therefore lets an open contact close at a speed up to
$\phi(q_k) / h$, and it receives an impulse only if it would close faster
([](#fig-contact-step)). With $h = 0.01$ s, a block that falls at 1 m/s from
12 mm above the floor ends the step 1.5 mm above it, without an impulse. From
8 mm, it receives 0.25 N s and ends the step on the floor.

:::{figure} figures/ContactStep.svg
:label: fig-contact-step
:alt: Two drawings of a point above a floor. On the left, the step ends above the floor and there is no impulse. On the right, the dashed free step ends below the floor, and a red impulse along the normal moves the end of the step onto the floor.

A contact receives an impulse only if its gap would close within the step
otherwise, given the impulses of the other contacts.
:::

No contact has to be switched on or off. A contact that is far from closing
has a large offset, so $w_n > 0$ and $\lambda = 0$ satisfy its law. The
simulator can therefore pass every pair of surfaces that may touch, in a fixed
number $m$, and the law itself selects the active ones. Part V relies on this
fixed number to run thousands of simulations at once.

The impulse acts at $q_k$, the start of the step, as the impulses of joints
do. The discrete principle [](#chapter15-eq-discrete-principle) places it
there. An impact that happens within the interval is therefore moved to its
start, which shifts it in time by less than $h$.

The step couples a nonlinear balance in its first line with inequalities in
its second. A solver would have to treat both at once. Section 2 separates
them.

## 2. The contact problem

The step [](#chapter21-eq-step) has the new configuration and all impulses as
unknowns, 6 and 24 numbers for a block with eight corners. The configuration
enters through a nonlinear balance, and only the impulses are subject to
inequalities. We want to eliminate the configuration, so that a solver for the
inequalities faces one matrix and one vector.

The impulses of one step solve the **contact problem**:

(chapter21-eq-problem)=
$$
\begin{aligned}
w &= (W + \Gamma)\, \lambda + J v^* + b, \\
\lambda &\in K, \qquad \hat{w} \in K^*, \qquad \lambda \cdot \hat{w} = 0,
\qquad \hat{w} = w + \beta\, \mu\, \lVert w_t \rVert\, e_n .
\end{aligned}
$$

Here $W = J M^{-1} J^\top$ is the Delassus operator
[](#chapter15-eq-delassus), $v^*$ is the velocity of the step without contact
impulses, and the index $k$ is omitted. For rigid bodies with Coulomb
friction, the compliance $\Gamma$ is zero and the switch $\beta$ is one, and
Section 3 gives other values a meaning. Below, we compute $v^*$, eliminate the
velocity, and look at how $W$ couples the contacts. Readers who know this
reduction can skip to Section 3.

The free step contains everything except the contacts. It is the constrained
step [](#chapter15-eq-step) with gravity, joints and motors, and it ends at a
configuration $q^*$. The **free velocity** is
$v^* = \psi^{-1}(q_k^{-1} q^*) / h$.

A contact impulse changes the free velocity in proportion to its size:

(chapter21-eq-response)=
$$
v_k = v^* + M^{-1} J^\top \lambda_k + O(h) .
$$

The matrix $M$ is the mass matrix of the bodies. The exact response of the
step differs from $M^{-1}$ by a term of order $h$, because the step of Chapter
9 turns the momentum along with the body. For blocks that turn at about 5
rad/s, the difference is 2 percent at $h = 0.01$ s. If the system has joints
with the Jacobian $J_c$, the response is
$M^{-1} - M^{-1} J_c^\top (J_c M^{-1} J_c^\top)^{-1} J_c M^{-1}$, and an
impulse at the fingertip moves the whole arm.

Substituting this velocity into [](#chapter21-eq-offset) gives the contact
problem with $\Gamma = 0$ and $\beta = 1$. The configuration has disappeared.
The data of the problem are the matrix $W$, the vector $J v^* + b$ and the
friction coefficients.

The matrix $W$ couples the contacts, here the normal components of the four
lower corners of the block:

(chapter21-eq-corners)=
$$
W_n =
\begin{bmatrix}
5.8 & 1 & 1 & -3.8 \\
1 & 5.8 & -3.8 & 1 \\
1 & -3.8 & 5.8 & 1 \\
-3.8 & 1 & 1 & 5.8
\end{bmatrix} \text{kg}^{-1} .
$$

The block has a mass of 1 kg and sides of 0.2 m, 0.2 m and 0.1 m. Entry
$(i, j)$ is the change of the normal velocity at corner $i$ per unit impulse
at corner $j$. The impulse $v / 5.8$ stops the first corner. It slows the
neighbours to $1 - 1 / 5.8 = 0.83$ of the speed of the impact and accelerates
the opposite corner to $1 + 3.8 / 5.8 = 1.66$ ([](#fig-corner-impact)). The
solution of the contact problem stops all four corners at once. For an impact
at 1 m/s and $h = 0.01$ s, its impulses add up to 1.049 N s, the momentum of
the block and half of the impulse of gravity in the step.

:::{figure} figures/CornerImpact.svg
:label: fig-corner-impact
:alt: Two drawings of a flat block that hits a floor with speed v. On the left, one corner receives an impulse and stops, the two neighbouring corners move down at 0.83 v and the opposite corner at 1.66 v. On the right, all four corners receive impulses and stop.

The impulses at the corners of a landing block depend on each other.
:::

Once the impulses are known, the step is solved a second time. The first line
of [](#chapter21-eq-step) then contains $\lambda_k$ as a known vector, and
Newton's method finds $q_{k+1}$ as in Part III. A time step with contact thus
consists of a free step, a contact problem and a final step.

The contact problem is now a system for the impulses with constant data.
Before we solve it, we must know that it has a solution, and rigid contact
makes this question delicate.

## 3. Compliance and the friction correction

Two properties of rigid contact with Coulomb friction trouble a solver. The
matrix $W$ is singular when a body has more contact impulses than degrees of
freedom, as the block with 12 impulses on four corners and 6 degrees of
freedom. The correction $\mu \lVert w_t \rVert$ also depends on the unknown
velocity. We want to include the usual remedies in the contact problem, so
that the results of this chapter and the solvers of [Chapter 22](chapter22.md)
hold for all of them.

Two parameters of the contact problem represent the remedies, the compliance
and the switch:

(chapter21-eq-parameters)=
$$
\Gamma = \mathrm{diag}(\gamma_n, \gamma_t, \gamma_t) \geq 0
\quad \text{for each contact}, \qquad
\beta \in \{0, 1\} .
$$

Rigid contact has $\Gamma = 0$, and Coulomb's law has $\beta = 1$. Below, we
give both parameters a physical and a mathematical meaning. Readers who know
compliant contact and convex contact can skip to Section 4.

The compliance lets a contact yield in proportion to its impulse. In a contact
that neither slides nor separates, $w_n = 0$ and [](#chapter21-eq-gap) give
$\phi(q_{k+1}) = -h\, \gamma_n \lambda_n$. The force $\lambda_n / h$ is then
that of a spring with the stiffness $k = 1 / (h^2 \gamma_n)$, which is the
compliance [](#chapter15-eq-compliance) of a joint divided by $h$. A block of
1 kg on four such corners with $k = 10^5$ N/m sinks by $m g / (4 k)$, or
0.025 mm.

With $\beta = 0$, the contact problem is the optimality condition of a convex
minimization:

(chapter21-eq-convex)=
$$
\min_{\lambda \in K} \;
 \tfrac{1}{2}\, \lambda \cdot (W + \Gamma)\, \lambda
 + \lambda \cdot (J v^* + b) .
$$

The gradient of this function is $w$. At a minimum over a convex cone, no
direction within the cone decreases the function, which means that the
gradient lies in the dual cone and is perpendicular to $\lambda$. These are
the conditions of [](#chapter21-eq-problem) with $\hat{w} = w$. Convex
minimization has reliable solvers, and this is why many simulators accept the
lift that Section 4 of Chapter 19 describes.

The same problem can be stated for the velocity, here for $\Gamma = 0$:

(chapter21-eq-gauss)=
$$
\min_{v} \; \tfrac{1}{2}\, (v - v^*) \cdot M\, (v - v^*)
\qquad \text{subject to} \qquad J v + b \in K^* .
$$

The contacts change the free velocity as little as possible, measured by the
kinetic energy of the change. This is Gauss's principle of least constraint
for one step with friction. The impulses are the multipliers of the condition
$J v + b \in K^*$. The minimum exists for every step size, because the
function grows in every direction and the block at rest satisfies the
condition when no gap is negative.

With $\beta = 1$, the contact problem is **NOT** the optimality condition of
one minimization. The bound $\mu \lambda_n$ on friction depends on the normal
impulse, which the minimization would increase in order to dissipate more. The
correction removes this freedom. If the sliding speeds
$s_i = \lVert w_{t, i} \rVert$ were known, the correction would be a known
offset $\mu\, s_i\, e_n$, and the problem would be convex again. This remark
yields a proof that a solution exists, and [Chapter 22](chapter22.md) turns it
into an algorithm.

## 4. Existence and uniqueness of the impulses

A simulator solves a contact problem at every step and needs an answer each
time. For contact forces and accelerations, the answer can be missing:
Painlevé described a sliding rod for which no force satisfies Coulomb's law
[\[2\]](#ch20-stewart2000). We want to know whether the contact problem of a
time step can fail in the same way.

With a positive compliance, the contact problem has a solution for every free
velocity and both values of $\beta$. Every solution satisfies a bound:

(chapter21-eq-bound)=
$$
\lVert \lambda \rVert \leq \frac{2}{a}\, \lVert J v^* + b \rVert, \qquad
a = \text{the smallest eigenvalue of } W + \Gamma .
$$

For $\beta = 0$, the solution is unique. Below, we explain the argument, and
the proof is in the dropdown. We then show what is lost without compliance and
with $\beta = 1$. Readers who trust the solver can skip to Section 5.

For $\beta = 0$, both statements follow from convexity. The function in
[](#chapter21-eq-convex) grows without bound in every direction if
$W + \Gamma$ is positive definite, so it has exactly one minimizer in the
closed cone $K$.

For $\beta = 1$, a solution is a fixed point of a map between sliding speeds.
Given speeds $s$, the convex problem with the offset $b + \mu\, s\, e_n$ has
one solution $\lambda(s)$, and this solution has sliding speeds of its own. If
they agree with $s$, then $\lambda(s)$ solves the contact problem. The map is
continuous, and the bound keeps its values in a bounded set, so Brouwer's
theorem provides a fixed point. Acary and coauthors introduced this argument
[\[3\]](#ch20-acary2011).

:::{dropdown} Proof that the contact problem has a solution
Let $A = W + \Gamma$ be positive definite and $r = J v^* + b$. For speeds
$s \in \mathbb{R}^m$ with $s_i \geq 0$, let $\mu s$ denote the vector with the
entries $\mu_i s_i e_n$, and let

$$
\lambda(s) = \underset{\lambda \in K}{\arg\min} \;
 \tfrac{1}{2}\, \lambda \cdot A \lambda + \lambda \cdot (r + \beta\, \mu s) .
$$

The minimizer is unique, because the function is strictly convex, and it
depends continuously on $s$. Its optimality conditions are $\lambda \in K$,
$A \lambda + r + \beta\, \mu s \in K^*$ and
$\lambda \cdot (A \lambda + r + \beta\, \mu s) = 0$. With $w = A \lambda + r$,
they are the contact problem if $s_i = \lVert w_{t, i} \rVert$ for every
contact. We therefore look for a fixed point of the map
$T(s)_i = \lVert w_{t, i}(s) \rVert$.

The value of the function at the minimizer is at most its value 0 at
$\lambda = 0$. The normal impulses, the speeds and the friction coefficients
are not negative, so $\lambda \cdot \mu s \geq 0$ and

$$
\tfrac{1}{2}\, a \lVert \lambda \rVert^2
 \leq \tfrac{1}{2}\, \lambda \cdot A \lambda
 \leq -\lambda \cdot r - \beta\, \lambda \cdot \mu s
 \leq \lVert \lambda \rVert \lVert r \rVert .
$$

This is the bound [](#chapter21-eq-bound), and it does not depend on $s$.
Hence $\lVert w \rVert \leq \lVert A \rVert \lVert \lambda \rVert + \lVert r
\rVert \leq
R$ for a number $R$ that does not depend on $s$ either. The map $T$ is continuous and maps the cube $[0,
R]^m$ into itself. By Brouwer's theorem, it has a fixed point.
:::

Without compliance, the impulses are no longer unique. A block of 1 kg that
rests on four corners can load every corner with 2.45 N, or two opposite
corners with 4.91 N each and the other two with none. Both sets of impulses
satisfy the contact problem and lead to the same motion. The matrix $W$ of
these 12 impulses has rank 6. For $\beta = 0$, the velocity remains unique,
since [](#chapter21-eq-gauss) is strictly convex in $v$. A simulation that
needs only the motion can ignore the ambiguity. A controller that reads the
force at a fingertip cannot, and a small compliance resolves it.

With $\beta = 1$, two solutions can also have different velocities. Consider
one contact whose bodies move apart at 0.1 m/s while they slide at 1 m/s, with
$W_{nn} = W_{tt} = 1$/kg, $W_{nt} = 0.8$/kg and $\mu = 1.5$. No impulse is a
solution, because the bodies already separate. An impulse of 1.94 N s along
the normal and $-2.56$ N s along the tangent is also a solution, and it stops
the motion. The second solution is a jam. The contact problem admits both, and
the algorithm determines which one the simulator returns. Such cases need a
large friction coefficient and a strong coupling between the normal and the
tangent. A small compliance does not exclude them: with $\Gamma = 0.01$/kg,
both solutions remain.

The contact problem now has a guaranteed solution whenever $\Gamma > 0$. It
remains to ask what a solution of this simplified problem is worth in the
original step.

## 5. Exact balances and errors of the step

The derivation of the contact problem replaced the gap by a linear function
and the response of the step by $M^{-1}$. Section 5 of Chapter 19 asked for
three properties: an exact balance of momentum, separated bodies with
admissible impulses, and no energy from contacts. We want to know which of
them survive the replacements.

Each property is exact or has an error of known order:

| Property | Error |
|---|---|
| Balance of momentum | none, for any $\lambda_k$ |
| Impulses in the friction cone | none, if the solver projects them |
| Gap of a closed contact at the end of the step | second order in $h$ |
| Energy added by contacts whose gap is not negative | none in the contact problem; order $h$ times the impulse in the step |
| Time of an impact | less than $h$ |
| Position of a contact that sticks on a turning body | first order in $h$ |

Below, we justify the first, the third, the fourth and the last row. Readers
who want to use the step without these details can skip to the summary.

The momentum balance is exact even if the impulses are wrong. The final step
solves the first line of [](#chapter21-eq-step) for $q_{k+1}$ with whatever
impulses it receives. In the notebook, a solver that stops after one pass over
the corners of a tilted block violates the contact law by 0.60 m/s, and the
balance of momentum still holds to $10^{-15}$ N s. An inaccurate solver makes
bodies overlap or slide. It does not create momentum.

The gap misses zero by a term of second order. In 200 landings of a block with
random orientation and spin, the corner with the largest error ends the step
0.69 mm away from the floor at $h = 0.02$ s, 0.19 mm at $h = 0.01$ s and
0.05 mm at $h = 0.005$ s, as a root mean square over the landings. The error
does not accumulate. The next step starts from the actual gap, and its offset
$\phi(q_k) / h$ corrects what the previous step missed.

In the contact problem, contacts remove kinetic energy unless a gap is
negative:

(chapter21-eq-energy)=
$$
T(v_k) - T(v^*) = -\sum_{\text{contacts}} \Big(
 \beta\, \mu\, \lambda_n \lVert w_t \rVert
 + \lambda \cdot \Gamma \lambda
 + \lambda_n \frac{\phi(q_k)}{h} \Big)
 - \tfrac{1}{2}\, \lambda \cdot W \lambda .
$$

The kinetic energies belong to the velocity of the step with and without
contact impulses, as [](#chapter21-eq-response) relates them. The formula
follows from [](#chapter20-eq-energy) and $\lambda \cdot \hat{w} = 0$. The
first term is the friction loss, the second the loss in the compliance, and
the last the loss of an impact without rebound. All terms are nonpositive if
$\phi(q_k) \geq 0$. A contact with a negative gap can add energy, because the
step pushes the bodies apart within the time $h$. Initial configurations with
overlapping bodies therefore start with a burst, and [Chapter
20](chapter21.md) limits it. The step itself responds to an impulse with the
additional term $O(h)$ of [](#chapter21-eq-response). Its energy therefore
differs from the formula by a term of order $h$ times the impulse.

Between contacts, the step is the variational integrator of the previous
parts. If all gaps stay open, every impulse is zero and [](#chapter21-eq-step)
is the step of Chapter 10, with its exact momentum and its bounded energy
error.

A contact that sticks fixes the velocity of the contact point and **NOT** its
position. A joint fixes the position, so its errors do not add up. A body that
swings about a sticking contact slips a little in every step and loses energy
at a rate proportional to $h$. Section 6 of [Chapter 24](chapter24.md)
measures this error for a cube between two fingers, and [Chapter
27](chapter28.md) removes it.

## 6. Summary

Three things carry forward from this chapter.

- A time step with contact consists of a free step, a contact problem and a
  final step. The offset $b = \phi(q_k)\, e_n / h$ lets open contacts close,
  so no contact has to be detected or switched.
- The contact problem [](#chapter21-eq-problem) has the data
  $W = J M^{-1} J^\top$, $J v^* + b$ and $\mu$, and three choices: the cone
  $K$, the compliance $\Gamma$ and the switch $\beta$. For $\beta = 0$, it is
  the convex problem [](#chapter21-eq-convex).
- The balance of momentum is exact for any impulses. For $\Gamma > 0$, the
  contact problem always has a solution, in which contacts add no energy if
  their gaps are not negative. The gap error of a step is of second order.

**Where this leads.** In [Chapter 21](chapter21.md), choices of $K$, $\Gamma$,
$b$ and $\beta$ produce the contact models of current simulators. They range
from exact Coulomb friction to springs and barriers. In [Chapter
21](chapter22.md), four algorithms solve the contact problem, each for the
choices that suit it. In [Chapter 23](chapter23.md), the problem and its
ingredients become code.

(chapter21-references)=
## 7. References

(ch20-stewart1996)=
\[1\] D. E. Stewart and J. C. Trinkle,
[An implicit time-stepping scheme for rigid body dynamics with inelastic
collisions and Coulomb
friction](https://doi.org/10.1002/(SICI)1097-0207(19960815)39:15%3C2673::AID-NME972%3E3.0.CO;2-I),
*International Journal for Numerical Methods in Engineering*,
39(15):2673-2691, 1996. The first time-stepping method that imposes contact
and friction at the end of the step.

(ch20-stewart2000)=
\[2\] D. E. Stewart,
[Rigid-body dynamics with friction and impact](https://doi.org/10.1137/S0036144599360110),
*SIAM Review*, 42(1):3-39, 2000. A survey that explains Painlevé's paradox
and how impulses resolve it.

(ch20-acary2011)=
\[3\] V. Acary, F. Cadoux, C. Lemaréchal, and J. Malick,
[A formulation of the linear discrete Coulomb friction problem via convex optimization](https://doi.org/10.1002/zamm.201000073),
*ZAMM*, 91(2):155-175, 2011. Writes the contact problem as a family of convex
problems with a fixed-point equation and derives an existence criterion.

---

Previous: [Chapter 19: Contact, impulses and Coulomb friction](chapter19.md).
Next: [Chapter 21: Contact models as special cases](chapter21.md).
