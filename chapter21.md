---
numbering:
  enumerator: 21.%s
---
# Chapter 21: Solvers for the contact problem

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A ball of 10 kg lies at rest on a block of 0.1 kg. A simulator that corrects
the nine contacts of this stack one after the other, ten times per step, lets
the block sink 23 mm into the floor within 0.1 s, and soon afterwards the ball
falls off. With 50 passes per step, the block still sinks by 4 mm. The contact
problem describes the stack correctly, and its exact solution keeps the ball
in place. What fails is the solver.

In this chapter, we derive four algorithms for the contact problem from one
equation. The equation states the contact law as a projection onto the
friction cone, and its error tells how wrong a set of impulses is. The
algorithms are projected Gauss-Seidel, Newton's method, operator splitting and
an interior-point method. Each of them exploits a different structure, so each
suits some of the contact models of Chapter 20 and fails for others. We assume
[Chapter 19](chapter19.md), [Chapter 20](chapter20.md) and Newton's method.
Readers who want to use a solver without its derivation can read Section 1 and
Section 6 and proceed to [Chapter 22](chapter22.md).

## 1. The contact law as one equation

The contact problem [](#chapter19-eq-problem) consists of a linear equation
and three conditions per contact, two of which ask a vector to lie in a cone.
An algorithm needs an equation that it can iterate and a number that tells it
when to stop. We want to write the three conditions as one equation.

The impulse of a contact is a fixed point of a projection onto its cone:

(chapter21-eq-projection)=
$$
\lambda = P_K( \lambda - \rho\, \hat{w} ), \qquad \rho > 0 .
$$

Here $P_K(x)$ is the point of the cone $K$ that is nearest to $x$. The number
$\rho$ is arbitrary, and $\lambda$ and $\hat{w}$ belong to one contact. Below,
we derive the equation, compute the projection, define the error and list the
solvers. Readers who know projections onto convex cones can go to the table at
the end of this section. Acary and Brogliato treat the equation and its
solvers in depth [\[1\]](#ch21-acary2008).

Three conditions characterize the nearest point $y$ of a convex cone:

(chapter21-eq-nearest)=
$$
y = P_K(x) \quad \Longleftrightarrow \quad
y \in K, \qquad y - x \in K^*, \qquad y \cdot (y - x) = 0 .
$$

With $x = \lambda - \rho\, \hat{w}$ and $y = \lambda$, the difference $y - x$
is $\rho\, \hat{w}$. The three conditions then become those of the contact
law. The equation covers all states of a contact ([](#fig-projection-cases)).
For separation, the vector $-\rho\, \hat{w}$ points into the cone $-K^*$,
whose points are all nearest to the tip. For sticking, it is zero. For
sliding, it leaves the edge of the friction cone at a right angle, and the
projection returns to the same point. The proof of the characterization is in
the dropdown.

:::{dropdown} Proof of the characterization of the nearest point
Let $y$ be the point of $K$ nearest to $x$. For $z \in K$ and
$0 \leq s \leq 1$, the point $y + s\, (z - y)$ lies in $K$, because $K$ is
convex, and it is not nearer to $x$ than $y$. The derivative of
$\tfrac{1}{2} \lVert y + s\, (z - y) - x \rVert^2$ at $s = 0$ is therefore not
negative, so $(y - x) \cdot (z - y) \geq 0$ for every $z \in K$. The choices
$z = 2 y$ and $z = 0$ give $y \cdot (y - x) = 0$. What remains is
$(y - x) \cdot z \geq 0$ for every $z \in K$, which says that $y - x \in K^*$.

Conversely, let the three conditions hold. For every $z \in K$,

$$
\lVert z - x \rVert^2 = \lVert z - y \rVert^2
 + 2\, (z - y) \cdot (y - x) + \lVert y - x \rVert^2
 \geq \lVert y - x \rVert^2 ,
$$

because $(z - y) \cdot (y - x) = z \cdot (y - x) \geq 0$. Hence $y$ is the
point of $K$ nearest to $x$.
:::

:::{figure} figures/ProjectionCases.svg
:label: fig-projection-cases
:alt: Three drawings of a friction cone K that opens upward and the cone minus K star that opens downward. For separation, the impulse is the tip and the arrow minus rho w hat points into the lower cone. For sticking, the impulse lies inside the friction cone and does not move. For sliding, the impulse lies on the edge and the arrow leaves it at a right angle.

In each state of a contact, the impulse is the point of the friction cone that
is nearest to $\lambda - \rho\, \hat{w}$.
:::

For the friction cone, the projection has a closed form:

(chapter21-eq-cone)=
$$
P_K(x) =
\begin{cases}
x & \text{if } x_n \geq 0 \text{ and } \lVert x_t \rVert \leq \mu\, x_n, \\
0 & \text{if } \mu \lVert x_t \rVert \leq -x_n, \\
a\, \big( 1,\; \mu\, x_t / \lVert x_t \rVert \big) & \text{otherwise},
\end{cases}
\quad
a = \frac{x_n + \mu \lVert x_t \rVert}{1 + \mu^2} .
$$

The three cases are a point inside the cone, a point whose nearest point is
the tip, and a point that moves to the edge. The number $a$ is the normal
component of the nearest point on the edge. A pyramid needs a few more cases.

The distance between the two sides of [](#chapter21-eq-projection) measures
the error of any impulses:

(chapter21-eq-residual)=
$$
r(\lambda) = \max_i \; \frac{1}{\rho_i}\,
 \big\lVert \lambda_i - P_K( \lambda_i - \rho_i\, \hat{w}_i ) \big\rVert,
\qquad \frac{1}{\rho_i} = \lVert W_{ii} + \Gamma \rVert .
$$

The matrix $W_{ii}$ is the $3 \times 3$ block of $W$ that belongs to contact
$i$. The **residual** $r$ is a velocity, because $W_{ii}$ turns impulses into
velocities. The code uses maximum norms, the largest absolute component of a
vector and the largest absolute row sum of a matrix. The residual needs
nothing but the impulses, so it judges every solver in the same way. A
residual of $10^{-6}$ m/s moves a contact by $10^{-8}$ m in a step of 0.01 s.
In this chapter, a problem counts as solved below this value.

The solvers differ in how they treat the coupling between the contacts:

| Solver | One iteration treats | Requirement | Section |
|---|---|---|---|
| Projected Gauss-Seidel | one contact after the other | none | 2 |
| Newton's method | all contacts, by linearization | $\beta = 0$, $\Gamma > 0$ | 3 |
| Operator splitting | all contacts without cones, then the cones | none | 4 |
| Interior point | all contacts, with a smooth contact law | round cones | 5 |

The companion notebook [chapter21_examples.ipynb](chapter21_examples.ipynb)
runs all of them on the ball and the block and on 1,000 landings of a block.

## 2. Projected Gauss-Seidel

The corrected velocity $\hat{w}_i$ of one contact depends on the impulses of
all others. The simplest solver ignores this dependence while it updates a
contact, and repeats the updates until they agree. We want an iteration that
handles one contact at a time and solves no linear system.

A sweep updates the contacts in turn and keeps the velocity current:

(chapter21-eq-sweep)=
$$
\lambda_i \leftarrow P_K( \lambda_i - \rho_i\, \hat{w}_i ), \qquad
v \leftarrow v + M^{-1} J_i^\top \Delta\lambda_i, \qquad
i = 1, \dots, m .
$$

Here $\Delta\lambda_i$ is the change of $\lambda_i$, and $\hat{w}_i$ is
computed from the current $v$, which contains the updates of all previous
contacts. Jourdan, Alart and Jean introduced the method for frictional contact
[\[2\]](#ch21-jourdan1998), and several physics engines use it
[\[3\]](#ch21-lelidec2024). Below, we choose $\rho_i$, relate the sweep to
SHAKE and explain when it is slow. Readers who know the method can skip to
Section 3.

The step size $\rho_i$ comes from the block $W_{ii}$. The update is one step
of projected gradient descent for contact $i$ with all other contacts fixed.
The value $1 / \lVert W_{ii} + \Gamma \rVert$ is safe for every contact. A
smaller one slows the sweeps down, and a much larger one makes the update
diverge.

The sweeps accept every contact model. The projection handles any cone, and
$\hat{w}_i$ contains the friction correction for the current velocity. For
$\beta = 0$, each update lowers the convex function [](#chapter19-eq-convex),
so more sweeps always give a better answer. For $\beta = 1$, this argument
does not hold, and we rely on the residual.

For joints, the sweeps are a damped form of SHAKE. A joint admits every
impulse, so its cone is the whole space, and the projection changes nothing.
What remains is the correction of one joint after the other, as in Section 2
of [Chapter 14](chapter14.md). SHAKE closes each joint by the inverse of its
block $W_{ii}$, whereas the sweep replaces this inverse by the number
$\rho_i$. A hanging chain of eight rods of 0.5 kg takes 1,794 sweeps, or 261
with the inverse. If the last rod weighs 50 kg, the numbers are 46,903 and
6,858. The tree solver of [Chapter 16](chapter16.md) finds the impulses of
such a chain exactly in one pass.

A heavy body on a light one needs many sweeps. For a ball with 1, 10 and 100
times the mass of the block, the sweeps number 62, 311 and 2,778. Each update
stops the light block at one corner and transfers an impulse of the size of
the block's momentum. The impulse that carries the ball is 100 times larger,
and it has to pass through the block in as many small portions. The stack of
the introduction receives 50 sweeps per step and keeps a residual of 0.034 m/s
in its first step, a third of the speed that gravity adds.

Contacts that persist gain from the impulses of the previous step. With a ball
of ten times the mass of the block and 50 sweeps per step, the residual after
one second is 0.018 m/s if every step starts from zero. It is
$2 \cdot 10^{-8}$ m/s if every step starts from the previous impulses. A
collision changes the impulses within one step and gains nothing.

The sweeps learn the coupling between contacts one contact at a time. The next
solver uses the whole coupling at once.

## 3. Newton's method for regularized convex contact

Newton's method treats all contacts together. Its number of iterations hardly
depends on their masses. It needs an equation with a derivative, whereas the
contact law is a set of conditions. We want to turn the law into a function
that returns the impulse for a given velocity, which is possible for
compliant contact without the friction correction.

The balance of momentum then becomes an equation for the velocity alone:

(chapter21-eq-newton)=
$$
M\, (v - v^*) = J^\top \lambda(v), \qquad
\lambda(v) = P_K^\Gamma \big( -\Gamma^{-1} (J v + b) \big) .
$$

Here $\beta = 0$ and $\Gamma > 0$, as in the regularized convex model of
[Chapter 20](chapter20.md), and $P_K^\Gamma(x)$ is the nearest point of $K$ if
the squared length of a vector $x$ is $x \cdot \Gamma x$. Below, we derive
$\lambda(v)$, write the equation as a minimization and explain why Newton's
method needs a line search. Readers who know the solvers of MuJoCo
[\[4\]](#ch21-todorov2014) or Drake [\[5\]](#ch21-castro2023), which solve
this equation, can skip to Section 4.

The compliance makes the impulse a function of the velocity. The conditions
$\lambda \in K$, $w = J v + \Gamma \lambda + b \in K^*$ and
$\lambda \cdot w = 0$ are those of [](#chapter21-eq-nearest) for the new
length, and the point to be projected is $-\Gamma^{-1} (J v + b)$. For a
contact without friction, the result is the force law of a spring that only
pushes, $\lambda_n = \max(0, -(J_n v + b_n) / \gamma_n)$. Rigid contact does
not have such a function, because every positive impulse belongs to the
same velocity $w_n = 0$.

The solution of the balance minimizes a convex function of the velocity:

(chapter21-eq-energy)=
$$
\ell(v) = \tfrac{1}{2}\, (v - v^*) \cdot M\, (v - v^*)
 + \tfrac{1}{2}\, \lambda(v) \cdot \Gamma\, \lambda(v) .
$$

The first term is the kinetic energy of the change that the contacts cause.
The second one is the energy that their compliance takes up. The gradient of
the second term is $-J^\top \lambda(v)$, so the gradient of $\ell$ is the
difference of the two sides of [](#chapter21-eq-newton). The function has as
many variables as the bodies have degrees of freedom. A block has six, however
many contacts it has.

:::{dropdown} Derivation of the gradient of the contact energy
Let $x = J v + b$. For a given $x$, the impulse $\lambda(v)$ maximizes the
function $-\tfrac{1}{2} \lambda \cdot \Gamma \lambda - \lambda \cdot x$ over
$\lambda \in K$, since its optimality conditions are $\lambda \in K$,
$\Gamma \lambda + x \in K^*$ and $\lambda \cdot (\Gamma \lambda + x) = 0$. The
last condition gives $-\lambda \cdot x = \lambda \cdot \Gamma \lambda$, so the
maximum has the value $\tfrac{1}{2} \lambda \cdot \Gamma \lambda$, which is
the second term of $\ell$.

A maximum of functions that are linear in $x$ is convex in $x$, and its
gradient is the gradient of the function that attains it, $-\lambda(v)$. With
$x = J v + b$, the gradient with respect to $v$ is $-J^\top \lambda(v)$.
:::

Newton's method fails without a line search. The derivative of $\lambda(v)$
jumps when a contact opens, sticks or slides. A full Newton step can then
overshoot and return to the same two sets of contact states forever. With full
steps, 133 of 1,000 random landings of a block never converge. The function
$\ell$ decreases along every Newton direction, and a bisection finds its
minimum on this line. With this search, all landings are solved in at most 11
iterations, and half of them in four or fewer.

Neither rigid contact nor exact friction fits this method. For $\Gamma = 0$,
the impulse is not a function of the velocity, and for $\beta = 1$, the
balance is not the gradient of a function. The next two solvers cover both.

## 4. Operator splitting

Rigid contact combines a singular matrix $W$, which couples all impulses, with
a cone for each impulse. Either part alone is easy. Without cones, the problem
is a linear system, and without coupling, it is one projection per contact. We
want an iteration that alternates between the two parts.

The iteration keeps two copies of the impulses and lets them agree in the
limit:

(chapter21-eq-splitting)=
$$
\begin{aligned}
\lambda &\leftarrow (W + \Gamma + \rho I)^{-1}
 \big( \rho z + y - J v^* - b - \beta\, \mu\, \lVert y_t \rVert\, e_n \big), \\
z &\leftarrow P_K( \lambda - y / \rho ), \\
y &\leftarrow y + \rho\, (z - \lambda) .
\end{aligned}
$$

Here $\lambda$ solves the linear system, $z$ lies in the cones, $y$ approaches
the corrected velocity $\hat{w}$, and $\rho > 0$ is a penalty for the
difference between $\lambda$ and $z$. The scheme is known as the alternating
direction method of multipliers [\[6\]](#ch21-boyd2011), and Carpentier and
coauthors developed it for contact [\[7\]](#ch21-carpentier2024). Below, we
verify the limit, discuss the penalty and explain the friction correction.
Readers who know the method can go to the friction correction directly.

A fixed point of the iteration solves the contact problem. If nothing changes,
the third line gives $z = \lambda$. The first line then says that
$y = (W + \Gamma) \lambda + J v^* + b + \beta \mu \lVert y_t \rVert e_n$,
which is $\hat{w}$. The second line becomes
$\lambda = P_K(\lambda - \hat{w} / \rho)$, the contact law in the form
[](#chapter21-eq-projection).

One factorization serves all iterations. The matrix $W + \Gamma$ does not
change within a time step. The code computes its eigenvectors once, and every
iteration then costs two products of a matrix with a vector and one projection
per contact, for any value of $\rho$. The term $\rho I$ makes the matrix
invertible even if $W$ is singular.

The penalty decides how fast the two copies agree. A large $\rho$ keeps
$\lambda$ close to $z$ but lets both move slowly, and a small one does the
opposite. Every 25 iterations, the code compares the distance between
$\lambda$ and $z$ with the change of $z$ and scales $\rho$ to balance them.
For the ball of 100 times the mass of the block, the residual falls below
$10^{-6}$ m/s within 120 iterations. With a constant $\rho$, it is still
$4 \cdot 10^{-3}$ m/s after 1,000 iterations.

The friction correction enters as a known offset. The first line uses the
sliding speed $\lVert y_t \rVert$ of the previous iteration. This is the fixed
point that proves the existence of a solution in Section 4 of [Chapter
19](chapter19.md): for given sliding speeds, the problem is convex, and its
solution provides new speeds. The splitting updates the speeds in every
iteration and does not wait for the convex problem to converge. For
$\beta = 0$, it converges for every $\rho > 0$ [\[6\]](#ch21-boyd2011), and
for $\beta = 1$, we again rely on the residual.

Close to the solution, each iteration reduces the error by a constant factor.
High accuracy therefore takes hundreds of iterations. The next solver combines
the fast convergence of Newton's method with rigid contact.

## 5. The interior-point method

Newton's method does not apply to the contact law of rigid bodies, which has
corners without a derivative. The barrier law of Section 7 of
[Chapter 20](chapter20.md) has no corners. We want to apply Newton's method to
the barrier law and let its parameter $t$ decrease to zero during the
iteration.

The barrier law consists of two equations for each contact:

(chapter21-eq-path)=
$$
\begin{gathered}
x \cdot y = t, \qquad x_0\, y_t + y_0\, x_t = 0, \qquad
x_0 > \lVert x_t \rVert, \quad y_0 > \lVert y_t \rVert, \\[4pt]
x = \begin{bmatrix} \mu\, \lambda_n \\ \lambda_t \end{bmatrix}, \qquad
y = \begin{bmatrix} \hat{w}_n / \mu \\ \hat{w}_t \end{bmatrix} .
\end{gathered}
$$

Here $x_0$ and $y_0$ are the first components of the scaled vectors $x$ and
$y$. Below, we derive the equations and describe one iteration. Readers who
know interior-point methods for second-order cones [\[8\]](#ch21-alizadeh2003)
can skip to Section 6.

The scaling turns the friction cone and its dual into the same cone. The
condition $\lVert \lambda_t \rVert < \mu \lambda_n$ becomes
$x_0 > \lVert x_t \rVert$, and $\hat{w}_n > \mu \lVert \hat{w}_t \rVert$
becomes $y_0 > \lVert y_t \rVert$. The product keeps its value,
$x \cdot y = \lambda \cdot \hat{w}$.

The two equations have a direct meaning for a contact. The first one is
$\lambda \cdot \hat{w} = t$, which replaces the zero of the contact law. The
second one says that friction points against the sliding velocity. Both follow
from the barrier law [](#chapter20-eq-barrier), which in the scaled variables
reads $x = t\, (y_0, -y_t) / (y_0^2 - \lVert y_t \rVert^2)$. As $t$ decreases
to zero, their solutions follow a curve, the **central path**, that ends at a
solution of the contact problem.

Each iteration takes one Newton step toward the central path. The unknowns are
$x$ and $y$ for all contacts, and the equations are [](#chapter21-eq-path) and
the definition of $\hat{w}$ in [](#chapter19-eq-problem). The friction
correction $\beta \mu \lVert w_t \rVert$ is thus part of the linear system and
does not lag behind. At $w_t = 0$, it has no derivative, and the code uses
zero. The code takes 0.9 of the step, or 0.9 of the way to the
boundary of a cone if a boundary comes first.

The parameter $t$ falls as fast as the cones allow. In each iteration, a trial
step with $t = 0$ shows how far the impulses and velocities could move before
one of them meets its boundary. If they can move far, $t$ decreases by up to
four orders of magnitude, and otherwise by at least 20 percent.

The number of iterations does not grow with the ratio of the masses. The stack
of ball and block takes 18 iterations for the ratios 1 and 10, and 15 for the
ratio 100. Each iteration solves two linear systems with $3 m$ unknowns, which
is more work than an iteration of the other solvers. The method also gains
little from the impulses of the previous step, since they lie on the boundary
of the cones, where the barrier is infinite.

A positive final value of $t$ gives a time step with a derivative. The solver
then returns the impulses of the barrier model. For $\beta = 0$, the
derivative of the step with respect to its start exists everywhere. For
$\beta = 1$, it exists unless a contact has no sliding velocity. The simulator
Dojo uses this option to optimize motions with contact
[\[9\]](#ch21-howell2022).

## 6. Choice of a solver and detection of failures

Several of the four solvers apply to the same contact model. Their reliability
matters more than their speed. Training a controller in 4,096 simulations of
1,000 steps poses four million contact problems. A solver that fails once in
1,000 problems then fails 4,000 times. We want to know how often each solver
fails, and how a simulator can notice.

The solvers leave the following number of 1,000 random landings unsolved:

| Solver, iterations | Exact Coulomb | Convex | Spring and damper | Regularized convex |
|---|---|---|---|---|
| Gauss-Seidel, 100 | 133 | 933 | 928 | 980 |
| Gauss-Seidel, 1,000 | 57 | 786 | 100 | 97 |
| Splitting, 300 | 23 | 752 | 0 | 0 |
| Splitting, 1,000 | 1 | 376 | 0 | 0 |
| Interior point, 40 | 5 | 0 | 0 | 0 |
| Newton, 20 | – | – | – | 0 |

A landing is unsolved if its residual exceeds $10^{-6}$ m/s. The block of 1 kg
arrives at about 1 m/s with a random spin. It is flat or tilted by about one
degree, so several corners hit the floor within one step. Below, we choose a
solver for each model, look at the failures and add a check to the time step.
Readers who only need the recommendation can read the next paragraph and skip
to the summary.

The contact model decides which solver to use. For regularized convex contact,
Newton's method solves every landing and has the smallest linear systems. For
rigid convex contact, only the interior-point method solves every landing. For
exact friction, operator splitting and the interior-point method are close,
and splitting also accepts pyramids and has the cheaper iterations. The sweeps
need the least code. After 100 of them, the largest residual is about 0.01
m/s, which moves a contact by 0.1 mm in one step. This suffices for a game and
not for a grasp.

The sweeps gain the first digits quickly and the last ones slowly
([](#fig-solver-residuals)). The figure shows a problem that all four solvers
accept, a block that slides at 1 m/s under the ball. With equal masses, 40
sweeps reduce the residual to about $10^{-4}$ m/s, and it takes 3,600 more to
reach $10^{-6}$ m/s. Operator splitting needs 60 iterations, the
interior-point method 20 and Newton's method 3. For the heavy ball, these
numbers increase to 175, 26 and 5, and 10,000 sweeps are not enough.

:::{figure} figures/SolverResiduals.svg
:label: fig-solver-residuals
:alt: Two plots of the residual against the number of iterations, with logarithmic axes. For a ball as heavy as the block, Newton's method and the interior-point method drop below 1e-6 metres per second within 3 and 20 iterations, operator splitting within 60, and Gauss-Seidel within 3,662. For a ball 100 times as heavy, the numbers are 5, 26 and 175, and Gauss-Seidel stays above 1e-5 after 10,000 iterations.

Newton's method and the interior-point method converge in tens of iterations,
whereas Gauss-Seidel slows down after the first digits.
:::

Rigid contact with exact friction remains the difficult case. The
interior-point method stalls in 5 of the 1,000 landings, with residuals up to
1.2 mm/s. The block then touches the floor with several corners, so its
impulses are not unique, and no convexity helps for $\beta = 1$. A small
compliance removes the failures. With $k = 10^7$ N/m, all 1,000 landings are
solved, and the block sinks by only 0.25 µm when it rests.

Every time step should report its residual. The step of the companion code
returns it with the new state, so that a simulation can repeat a failed step
or discard the trajectory. An unnoticed failure looks like physics, as the
block that sinks under the ball.

The same check protects the Newton iteration of a step without contact. The
double pendulum of Section 5 of [Chapter 17](chapter17.md) with $h = 0.05$ s
satisfies its step equation to $10^{-14}$ N s in 191 steps and violates it by
1.1 N s in the next one. A line search does not help. It ends at a local
minimum of the residual of 0.09 N s, so the equation has no solution nearby.
The remedy is a smaller step: two steps of half the size succeed.

## 7. Summary

Three things carry forward from this chapter.

- The contact law is the equation $\lambda = P_K(\lambda - \rho\, \hat{w})$.
  Its residual [](#chapter21-eq-residual), a velocity, measures the error of
  any impulses, whichever solver produced them.
- Projected Gauss-Seidel treats one contact at a time, and its sweeps increase
  with the ratio of the masses. Newton's method solves regularized convex
  contact in about ten iterations. Operator splitting and the interior-point
  method accept rigid contact and exact friction.
- No solver succeeds on every problem of rigid contact with exact friction. A
  simulator checks the residual in every step, and a small compliance makes
  failures rare.

**Where this leads.** In [Chapter 22](chapter22.md), the cones, contact laws
and solvers become protocols and classes. In [Chapter 23](chapter23.md), they
let a block fall, slide and rock and hold it between two fingers. In
[Chapter 24](chapter24.md), the fixed number of iterations of each solver
allows thousands of contact problems to be solved in parallel.

(chapter21-references)=
## 8. References

(ch21-acary2008)=
\[1\] V. Acary and B. Brogliato, [*Numerical Methods for Nonsmooth Dynamical
Systems*](https://doi.org/10.1007/978-3-540-75392-6), Springer, 2008. Derives
the projection form of contact laws and compares its solvers.

(ch21-jourdan1998)=
\[2\] F. Jourdan, P. Alart, and M. Jean,
[A Gauss-Seidel like algorithm to solve frictional contact
problems](https://doi.org/10.1016/S0045-7825(97)00137-0), *Computer Methods in
Applied Mechanics and Engineering*, 155(1-2):31-47, 1998. The
contact-by-contact iteration for exact Coulomb friction.

(ch21-lelidec2024)=
\[3\] Q. Le Lidec, W. Jallet, L. Montaut, I. Laptev, C. Schmid, and
J. Carpentier, [Contact models in robotics: a comparative
analysis](https://doi.org/10.1109/TRO.2024.3434208), *IEEE Transactions on
Robotics*, 40:3716-3733, 2024. Compares the contact models and solvers of the
common robotics simulators.

(ch21-todorov2014)=
\[4\] E. Todorov, [Convex and analytically-invertible dynamics with contacts
and constraints: theory and implementation in
MuJoCo](https://doi.org/10.1109/ICRA.2014.6907751), *IEEE International
Conference on Robotics and Automation*, 6054-6061, 2014. The regularized
convex contact problem and its solution in MuJoCo.

(ch21-castro2023)=
\[5\] A. M. Castro, F. N. Permenter, and X. Han,
[An unconstrained convex formulation of compliant
contact](https://doi.org/10.1109/TRO.2022.3209077), *IEEE Transactions on
Robotics*, 39(2):1301-1320, 2023. Newton's method with a line search for the
contact problem as a function of the velocity.

(ch21-boyd2011)=
\[6\] S. Boyd, N. Parikh, E. Chu, B. Peleato, and J. Eckstein,
[Distributed optimization and statistical learning via the alternating
direction method of multipliers](https://doi.org/10.1561/2200000016),
*Foundations and Trends in Machine Learning*, 3(1):1-122, 2011. The method,
its convergence for convex problems, and the choice of the penalty.

(ch21-carpentier2024)=
\[7\] J. Carpentier, Q. Le Lidec, and L. Montaut,
[From compliant to rigid contact simulation: a unified and efficient
approach](https://doi.org/10.15607/RSS.2024.XX.108), *Robotics: Science and
Systems*, 2024. Operator splitting for rigid and compliant contact with the
friction correction.

(ch21-alizadeh2003)=
\[8\] F. Alizadeh and D. Goldfarb,
[Second-order cone programming](https://doi.org/10.1007/s10107-002-0339-5),
*Mathematical Programming*, 95(1):3-51, 2003. The algebra of round cones and
their interior-point methods.

(ch21-howell2022)=
\[9\] T. A. Howell, S. Le Cleac'h, J. Brüdigam, Q. Chen, J. Sun, J. Z. Kolter,
M. Schwager, and Z. Manchester, [Dojo: a differentiable physics engine for
robotics](https://arxiv.org/abs/2203.00806), arXiv:2203.00806, 2022. An
interior-point method for a variational integrator with contact.

---

Previous: [Chapter 20: Contact models as special cases](chapter20.md).
Next: [Chapter 22: Contact in code](chapter22.md).
