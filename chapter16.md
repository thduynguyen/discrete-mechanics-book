---
numbering:
  enumerator: 16.%s
---
# Chapter 16: Minimal coordinates and the null-space method

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

To advance a robot arm with seven hinges, the constrained step solves for 77
numbers. Of these, 42 determine the poses of its links and 35 the impulses in
its joints. Seven joint angles describe the same arm. Libraries for robotics
compute with the seven angles, whereas physics engines compute with the poses.
They report different speeds and different failures, and their simulated
motions differ. A user who has to choose a formulation needs to know which of
these differences are essential.

In this chapter, we remove the multipliers of [Chapter 14](chapter14.md) by
describing the constraint set with coordinates. The step in joint angles and
the step in poses turn out to be the same map: for the same discrete
Lagrangian, they produce the same motion to the last digit. Differences appear
only when the two formulations are discretized differently. We also treat
joints without good coordinates, robots with a free base, and closed loops. We
assume Chapter 14 and [Section 5 of Chapter 4](chapter04.md). Readers who want
only the comparison can read the two tables, in Sections 1 and 6, then proceed
to [Chapter 17](chapter17.md).

## 1. The general result and its free choices

Chapter 14 showed that the constrained step is a discrete Euler-Lagrange step
on the set of allowed configurations. The multipliers entered only because the
variations were taken in the larger group $Q$. We recall this result and list
the ways to work on the smaller set directly.

The constrained step makes the discrete action stationary among the paths on
the constraint set:

$$
\begin{aligned}
&\delta \sum_{k=0}^{N-1} L_d(q_k, q_{k+1})
 + \sum_{k=0}^{N-1} \Big( f_d^- \cdot \eta_k + f_d^+ \cdot \eta_{k+1} \Big) = 0, \\
&q_k \in \mathcal{N} = \{\, q \in Q : \phi(q) = 0 \,\},
\qquad J(q_k)\, \eta_k = 0 .
\end{aligned}
$$

This is [](#chapter15-eq-restricted) with the work of the applied impulses
written out. When the $m$ equations are independent, the set $\mathcal{N}$ has
dimension $n = d - m$, the number of degrees of freedom. The free choices are
the description of $\mathcal{N}$ and the moment at which the restriction takes
place.

Each row of the table fixes one choice and names the method that results:

| Choice | Result | Section |
|---|---|---|
| Coordinates $q = \varphi(r)$ on $\mathcal{N}$ | Reduced step in joint angles | 2, 3 |
| $\varphi$ applied to $L$ before discretizing | The step of Part I | 4 |
| A basis of the null space of $J$ instead of coordinates | Discrete null-space method | 5 |
| $\varphi$ with a free base pose | Free-flying and walking robots | 6 |
| $\varphi$ for a tree, one joint kept as a constraint | Closed loops | 6 |

The companion notebook [chapter16_examples.ipynb](chapter16_examples.ipynb)
runs each row beside the constrained step of Chapter 14.

## 2. Forward kinematics as coordinates of the constraint set

To replace poses by joint angles, a simulator needs the poses as functions of
the angles. It also needs the relation between the rates of the two. Robotics
calls the first function forward kinematics. We want to show that it has
exactly the two properties that remove the multipliers.

The forward kinematics of a mechanism satisfies its constraints for all joint
coordinates:

(chapter17-eq-varphi)=
$$
q = \varphi(r), \qquad
\phi\big( \varphi(r) \big) = 0 \ \text{ for all } r, \qquad
J\big( \varphi(r) \big)\, P(r) = 0 .
$$

Here $r \in \mathbb{R}^n$ contains the joint coordinates, such as the angles
of hinges, and $P(r)$ is the $d \times n$ derivative of $\varphi$ along the
group. Below, we give $\varphi$ for hinges, define $P$, and derive the third
equation. Readers who know the body Jacobian of a robot arm can skip to
Section 3.

For a chain of hinges, forward kinematics places one link after the other:

(chapter17-eq-chain)=
$$
R_i = R_{i-1} \exp( r^i\, \hat{s}_i ), \qquad
x_i = x_{i-1} + R_{i-1} a_i - R_i b_i .
$$

Hinge $i$ has the axis $s_i$ and sits at the point $a_i$ of link $i - 1$ and
at the point $b_i$ of link $i$. The first equation turns link $i$ by the angle
$r^i$ about the axis, and the second makes the two points coincide. Both
constraints of a hinge in the table of [Chapter 15](chapter15.md) hold for
every angle.

The derivative of $\varphi$ along the group relates joint rates to body
velocities:

(chapter17-eq-p)=
$$
\varphi(r + \rho) = \varphi(r) \exp\big( P(r)\, \rho + \dots \big), \qquad
v = P(r)\, \dot{r} .
$$

The dots stand for terms of second order in $\rho$. Column $i$ of $P$ contains
the velocities of all bodies when joint $i$ turns at 1 rad/s and the others
rest. The six rows of the last link give its angular velocity in body axes and
the velocity of its centre in world axes. Multiplying the second part by
$R^\top$ turns them into the body Jacobian of the arm in robotics.

The columns of $P$ span the null space of $J$. Differentiating
$\phi(\varphi(r + s \rho)) = 0$ with respect to $s$ gives $J P \rho = 0$ for
every $\rho$. For independent equations, the null space of $J$ has dimension
$d - m = n$, and the $n$ columns of $P$ are independent when different joint
rates produce different velocities. Every velocity that the joints allow is
therefore $P \dot{r}$ for exactly one $\dot{r}$. For an arm of seven links in
the notebook, $J$ is a $35 \times 42$ matrix, $P$ is a $42 \times 7$ matrix,
and the entries of $J P$ are below $10^{-14}$.

An impulse $J^\top \lambda$ produces no work on any velocity $P \dot{r}$.
Multiplying a momentum balance by $P^\top$ hence removes the multipliers from
it, which Section 3 applies to the time step.

## 3. The reduced time step

Section 2 provides coordinates for which the constraint holds automatically.
The constrained step still contains the momentum balance of every body, and
$m$ of its equations only determine the impulses. We want the $n$ equations
that determine the motion.

The reduced step is the step of [Chapter 3](chapter03.md) for the discrete
Lagrangian in joint coordinates:

(chapter17-eq-reduced)=
$$
\begin{aligned}
\tilde{L}_d(r_k, r_{k+1}) &= L_d\big( \varphi(r_k), \varphi(r_{k+1}) \big), \\
\tilde{p}_k &= -D_1 \tilde{L}_d(r_k, r_{k+1}) - \tilde{f}_d^-(r_k, r_{k+1}), \\
\tilde{p}_{k+1} &= D_2 \tilde{L}_d(r_k, r_{k+1}) + \tilde{f}_d^+(r_k, r_{k+1}) .
\end{aligned}
$$

The momentum and the impulses of the applied forces are $\tilde{p} = P^\top p$
and $\tilde{f}_d^\pm = P^\top f_d^\pm$. The second line is a system of $n$
equations for $r_{k+1}$. Below, we derive it from the constrained step,
compare the two numerically, and recover the joint loads from it. Readers who
accept the equivalence can skip to Section 4.

Multiplying the constrained step by $P^\top$ gives the reduced step. The chain
rule yields $D_1 \tilde{L}_d = P(r_k)^\top D_1 L_d$, and the first line of
[](#chapter15-eq-step) becomes

$$
P(r_k)^\top p_k + \underbrace{P(r_k)^\top J(q_k)^\top}_{=\,0} \lambda_k
 = - P(r_k)^\top \big( D_1 L_d + f_d^- \big) .
$$

The second line, $\phi(q_{k+1}) = 0$, holds for every $r_{k+1}$. No
approximation enters, so a configuration $r_{k+1}$ solves the reduced step
exactly when $\varphi(r_{k+1})$ solves the constrained step.

The two steps produce the same motion to rounding error. The arm of seven
links takes one step of 0.01 s with motor torques of up to 8 N m, once with 77
unknowns and once with 7, and the poses differ by less than $10^{-14}$. A
double pendulum of two rods of 1 m and 1 kg differs by $3 \times 10^{-16}$
after one step and by $2 \times 10^{-13}$ after 100 steps. After 1,000 steps,
the difference is $10^{-7}$, because the motion is chaotic and amplifies the
rounding errors of the two computations. A trajectory that differs earlier or
more strongly points to a mistake in one of the two programs.
[Chapter 18](chapter18.md) uses this comparison as a test.

A motor torque becomes the simplest possible force in joint coordinates. The
torque $u_i$ of [](#chapter16-eq-torque) acts on the child and the parent of
joint $i$, and its power is $u_i\, \dot{r}^i$. Pairing $\tilde{f} = P^\top f$
with $\dot{r}$ gives the same power, so $\tilde{f} = u$.

The impulses in the joints follow from a second linear solve:

(chapter17-eq-recover)=
$$
J_k^\top \lambda_k
 = - \big( p_k + D_1 L_d(q_k, q_{k+1}) + f_d^-(q_k, q_{k+1}) \big) .
$$

The right-hand side is known after the step, and the equation has exactly one
solution when $J_k$ has full rank. The momentum $p_k$ of the bodies is
$D_2 L_d(q_{k-1}, q_k)$ plus the applied impulse of the previous step. For the
arm, the largest component of a joint load is 89 N. Since this is the first
step, the load is $2 \lambda_0 / h$, as Chapter 14 explained. The recovered
loads agree with those of the constrained step to $10^{-9}$ N.

The reduced step uses the discrete Lagrangian of the bodies. Part I used
another discrete Lagrangian for the double pendulum, one that knew nothing of
bodies. Section 4 relates the two.

## 4. Restriction before and after discretization

Part I wrote the Lagrangian of the double pendulum in joint angles and then
applied a quadrature rule. The step of Section 3 applies the quadrature rule
to the bodies and then inserts the joint angles. Two simulators that differ in
this order disagree, although both are correct. We want to know how much.

The two orders define two discrete Lagrangians for the same mechanism:

(chapter17-eq-orders)=
$$
\begin{aligned}
&h\, \tilde{L}\Big( r, \frac{r_{k+1} - r_k}{h} \Big)
\quad \text{with} \quad
\tilde{L}(r, \dot{r}) = L\big( \varphi(r), P(r)\, \dot{r} \big), \\
&L_d\big( \varphi(r_k), \varphi(r_{k+1}) \big) .
\end{aligned}
$$

In the first line, $r$ stands for the nodes of the quadrature rule on the
straight line from $r_k$ to $r_{k+1}$. This is the discrete Lagrangian of
[](#chapter06-eq-alpha). The second line is the discrete Lagrangian of Section
3.
Below, we describe the difference and measure it. Readers who need only the
result can take from this section that both have order two.

The two discrete Lagrangians assume different motions between the ends of a
step ([](#fig-step-paths)). When the joint angles move uniformly, each link
swings on an arc about its hinge. When the bodies move uniformly on
$\mathrm{SO}(3) \times \mathbb{R}^3$, each centre of mass follows a straight
line, and the hinge opens slightly inside the step. The hinge is closed at
both ends of every step in either case, which is all that the simulator
reports.

:::{figure} figures/StepPaths.svg
:label: fig-step-paths
:alt: Two drawings of a link that turns about a pivot during one step. Left: the centre of mass moves along an arc and the upper end of the link stays at the pivot. Right: the centre of mass moves along the straight chord, and the upper end of the link leaves the pivot between the two ends of the step.

The two orders of restriction and discretization assume different motions
inside a step and agree on the constraint at its ends.
:::

The two choices have the same order and errors of similar size:

| Double pendulum from (0.5, 0.3) rad, $h = 0.01$ s | Restrict, then discretize | Discretize, then restrict |
|---|---|---|
| Error of the angles after 1 s | $5.3 \times 10^{-5}$ rad | $6.6 \times 10^{-5}$ rad |
| Largest energy error in 60 s | $8.1 \times 10^{-4}$ J | $9.1 \times 10^{-4}$ J |

Halving the step divides the error of the angles by four in both columns, and
the energy error does not grow. Which choice has the smaller error, and by how
much, depends on the motion. A comparison between two simulators should
therefore expect a difference of order $h^2$ unless both use the same discrete
Lagrangian.

The order matters for the structure of the equations. In body coordinates, the
kinetic energy has a constant mass matrix. In joint angles, the mass matrix
$M(r) = P^\top M P$ depends on the configuration, and its derivatives are the
Coriolis terms of [](#chapter05-eq-manipulator). A simulator that discretizes
first never forms them. Both columns assume that joint coordinates exist
everywhere on $\mathcal{N}$, which fails for some joints.

## 5. The discrete null-space method

Some mechanisms have no joint coordinates that a simulator can use everywhere.
No three angles describe all rotations of a ball joint without a singularity,
and a closed loop has no forward kinematics in closed form. The multipliers
can be removed for these mechanisms as well, because Section 3 used only one
property of $P$, that $J P = 0$.

The **discrete null-space method** [\[1\]](#ch16-betsch2006),
[\[2\]](#ch16-leyendecker2008) keeps the poses and removes the impulses:

(chapter17-eq-null-space)=
$$
P_k^\top \Big( p_k + D_1 L_d(q_k, q_{k+1}) + f_d^-(q_k, q_{k+1}) \Big) = 0,
\quad \phi(q_{k+1}) = 0, \quad J(q_k)\, P_k = 0 .
$$

Here $P_k$ is any $d \times n$ matrix whose columns form a basis of the null
space of $J(q_k)$. The first equation has $n$ components and the second has
$m$, so the system has $d$ equations for the $d$ unknowns of $q_{k+1}$. Below,
we explain where $P_k$ comes from and mention a second remedy for ball joints.
Readers who simulate hinges only can skip to Section 6.

The basis is computed once per step at a known configuration. A QR
factorization of $J_k^\top$ yields one: its last $n$ columns are perpendicular
to the rows of $J_k$. No derivative of $P_k$ is needed, because $q_k$ does not
change during the Newton iterations. For the arm of seven links, the
null-space step has 42 unknowns instead of 77 and reproduces the constrained
step to $10^{-14}$. For special mechanisms, $P_k$ is known in closed form, and
Betsch and Leyendecker [\[1\]](#ch16-betsch2006) list it for the common
joints.

A ball joint also has good coordinates when the coordinates form a group. The
relative rotation $R \in \mathrm{SO}(3)$ of the two bodies describes every
position of the joint, and $\varphi(R)$ is defined everywhere. The derivations
of Sections 2 and 3 carry over when $r + \rho$ is replaced by
$r \exp(\hat{\rho})$ and the reduced step is a step on a group, as in
[Chapter 10](chapter10.md). The joint coordinates of a mechanism are then an
element of a product of groups, one factor per joint. Section 6 uses this for
a robot that is not attached to the world.

## 6. Free bases, closed loops and the choice of coordinates

The arm of Section 3 is bolted to a table and forms a chain. A satellite with
an arm floats freely, a humanoid touches the ground only at times, and a
gripper with linkages contains loops. We want to extend the reduced step to
these mechanisms and then decide which formulation the simulator of this book
uses.

A robot with a free base has the pose of the base among its coordinates:

(chapter17-eq-free-base)=
$$
r = (q_{\text{base}},\, r^1, \dots, r^n) \in
\mathrm{SO}(3) \times \mathbb{R}^3 \times \mathbb{R}^n .
$$

Forward kinematics starts from $q_{\text{base}}$ instead of the world, and the
reduced step runs on this product group. In the notebook, a base of 10 kg
carries an arm of two links of 2 kg each in empty space. Motor torques turn
the shoulder by 156 degrees relative to the base, and the base turns back by
59 degrees. The torques are internal and $\tilde{L}_d$ does not change when
the whole robot moves, so the total momentum stays at zero. The simulation
keeps it below $10^{-12}$. The attitude controller of a satellite has to
compensate for this reaction.

A closed loop is a tree with one additional joint ([](#fig-four-bar)):

(chapter17-eq-loop)=
$$
q = \varphi(r) \ \text{ for the tree}, \qquad
\phi_{\text{cut}}\big( \varphi(r) \big) = 0 \ \text{ for the joint that was cut} .
$$

Cutting one joint of the loop leaves a tree, whose joint angles are free
coordinates. The cut joint remains as a constraint on these angles, with the
Jacobian $J_{\text{cut}}\, P$. The step is the constrained step of Chapter 14
for the discrete Lagrangian $\tilde{L}_d$. A four-bar linkage has three angles
and two equations in the plane, compared with 18 pose variables and 17
equations without angles. Over 5 s, the two simulations agree to $10^{-11}$.
Four complete hinges would give 20 equations of rank 17, and the compliance of
[](#chapter15-eq-compliance) would have to resolve the redundancy.

:::{figure} figures/FourBar.svg
:label: fig-four-bar
:alt: Left: crank, coupler and rocker form a closed loop with the ground. Right: the joint between coupler and rocker is cut. The crank carries the coupler and the rocker stands alone, and a dashed red line marks the gap that the constraint has to close.

Cutting one joint turns a closed loop into a tree, and the gap at the cut
becomes a constraint on the joint angles.
:::

The two formulations differ in cost and convenience and not in the motion:

| | Poses and impulses | Joint coordinates |
|---|---|---|
| Unknowns for a chain of $n$ hinges | $11 n$ | $n$ |
| Matrix of a Newton iteration | Sparse, follows the joints | Dense |
| Closed loop | One more joint | One joint kept as a constraint |
| Impulse of a contact | Acts on two bodies | Acts on all joints up to the base |
| Joint loads | Part of the solution | A second linear solve |
| Constraint error | Tolerance of Newton's method | Zero by construction |

Robotics algorithms such as those of Featherstone
[\[3\]](#ch16-featherstone2008) and the variational integrators of Johnson and
Murphey [\[4\]](#ch16-johnson2009) use the right column. The simulator of this
book uses the left column. Its bodies are objects that touch each other,
whereas joints are few, and a contact that acts on two bodies only keeps the
equations uniform. The sparse matrix makes the cost of a chain proportional to
$n$, as [Chapter 17](chapter17.md) shows.

## 7. Summary

Three things carry forward from this chapter.

- Forward kinematics $q = \varphi(r)$ parametrizes the constraint set, and its
  derivative $P(r)$ spans the null space of the constraint Jacobian,
  $J P = 0$. Multiplying the momentum balance by $P^\top$ removes the
  multipliers.
- The reduced step [](#chapter17-eq-reduced), with the discrete Lagrangian
  $L_d(\varphi(r_k), \varphi(r_{k+1}))$, and the constrained step
  [](#chapter15-eq-step) are the same map. Discretizing in joint angles, as in
  Part I, is a different integrator of the same order.
- The discrete null-space method [](#chapter17-eq-null-space) removes the
  multipliers without coordinates. Free bases add a pose to the coordinates,
  and a closed loop keeps one joint as a constraint.

**Where this leads.** In [Chapter 17](chapter17.md), the constrained step
becomes code. It consists of a protocol for constraints, one class per joint,
and a solver that follows the tree of the mechanism. In [Chapter
17](chapter18.md), the double pendulum of Part I runs as two bodies with
hinges, and the equality of Section 3 tests the implementation.

(chapter17-references)=
## 8. References

(ch16-betsch2006)=
\[1\] P. Betsch and S. Leyendecker,
[The discrete null space method for the energy consistent integration of
constrained mechanical systems. Part II: multibody
dynamics](https://doi.org/10.1002/nme.1639), *International Journal for
Numerical Methods in Engineering*, 67(4):499-552, 2006. Null-space matrices
for joints and multibody systems.

(ch16-leyendecker2008)=
\[2\] S. Leyendecker, J. E. Marsden, and M. Ortiz,
[Variational integrators for constrained dynamical
systems](https://doi.org/10.1002/zamm.200700173), *ZAMM*, 88(9):677-708, 2008.
The null-space method for variational integrators.

(ch16-featherstone2008)=
\[3\] R. Featherstone, [*Rigid Body Dynamics
Algorithms*](https://doi.org/10.1007/978-1-4899-7560-7), Springer, 2008.
Recursive algorithms for mechanisms in joint coordinates.

(ch16-johnson2009)=
\[4\] E. R. Johnson and T. D. Murphey,
[Scalable variational integrators for constrained mechanical systems in
generalized coordinates](https://doi.org/10.1109/TRO.2009.2032955), *IEEE
Transactions on Robotics*, 25(6):1249-1261, 2009. Variational integrators for
trees and loops in joint coordinates.

---

Previous: [Chapter 15: Constraint methods and joints as special cases](chapter15.md).
Next: [Chapter 17: Constraints and joints in code](chapter17.md).
