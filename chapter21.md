---
numbering:
  enumerator: 21.%s
---
# Chapter 21: Contact models as special cases

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

The same block slides over the same floor at 1 m/s and behaves differently in
every simulator. In one, it flies 9.7 mm high before it comes down and stops.
In another, it sinks into the floor by 0.025 mm and creeps at 0.075 mm/s under
a push of 3 N, although friction can hold 4.9 N. In a third, its path bends to
the side. None of these is a programming error. Each simulator solves a
different version of the contact problem, and a user who does not know the
version mistakes its artefacts for physics.

In this chapter, we derive the common contact models from the contact problem
of Chapter 20. Each model is a choice of the cone $K$, the compliance
$\Gamma$, the offset $b$ and the switch $\beta$, and for each choice we state
what it gains and what it costs. We begin with exact Coulomb friction and
continue with pyramids, convex contact, springs and dampers, impacts, and
barriers. We assume [Chapter 20](chapter20.md). Readers who have chosen their
contact model can proceed to [Chapter 22](chapter22.md), which solves the
contact problem.

## 1. The general problem and its free choices

Chapter 20 reduced a time step with contact to one problem and proved that it
has a solution. The proof holds for several values of its parameters, and the
parameters decide which physics the solution describes. We want to know which
values the simulators in use have chosen, and why.

The contact problem of one contact, with everything that a model can choose,
reads:

(chapter22-eq-general)=
$$
w = J v + \Gamma \lambda + b, \quad
\hat{w} = w + \beta\, \mu\, \lVert w_t \rVert\, e_n, \quad
\lambda \in K, \quad \hat{w} \in K^*, \quad \lambda \cdot \hat{w} = 0 .
$$

The velocity $v = v^* + M^{-1} J^\top \lambda$ is that of the step
[](#chapter21-eq-response). Unless a section says otherwise, the offset is
$b = \phi(q_k)\, e_n / h$. Below, we list the choices and what they do to one
block. Readers who look for a particular model can go to its section directly.

All models run on the same block. It has a mass of 1 kg and sides of 0.2 m,
0.2 m and 0.1 m, its friction coefficient is 0.5, and the step is 0.01 s. In a
first run, it slides from 1 m/s, and in a second one, it rests and is pushed
with 3 N. In every model, the sliding block stops after 0.102 m, the exact
distance $v^2 / (2 \mu g)$. A test of the stopping distance therefore does not
tell the models apart.

Each model makes one choice and shows one behaviour that rigid bodies with
Coulomb friction do not have:

| Model | $K$ | $\beta$ | $\Gamma$ | Behaviour of the block | Section |
|---|---|---|---|---|---|
| Exact Coulomb friction | $K_\mu$ | 1 | 0 | none of the artefacts below | 2 |
| Friction pyramid | pyramid | 1 | 0 | slides 41 percent too far along the diagonals | 3 |
| Convex contact | $K_\mu$ | 0 | 0 | flies 9.7 mm high while it slides | 4 |
| Spring and damper | $K_\mu$ | 1 | $> 0$ | sinks 0.025 mm, creeps at 0.075 mm/s | 5 |
| Regularized convex contact | $K_\mu$ | 0 | $> 0$ | flies 9.4 mm high, sinks and creeps | 5 |
| Impact with restitution | $K_\mu$ | 1 | 0 | touches the floor one step late | 6 |
| Barrier | $K_\mu$ | 1 | 0 | rests 0.001 mm above the floor, creeps at 0.19 mm/s | 7 |

The companion notebook [chapter21_examples.ipynb](chapter21_examples.ipynb)
asserts these numbers. Which artefact is acceptable depends on the
application. A creeping contact ruins the simulation of a grasp and does not
matter for a tumbling stone. Le Lidec and coauthors compare the models of the
common physics engines [\[1\]](#ch21-lelidec2024).

## 2. Exact Coulomb friction

The first model keeps the contact law of Chapter 19 as it is. It serves as the
reference for the others, since each of them changes one of its choices.

Exact Coulomb friction uses the round friction cone, no compliance and the
friction correction:

(chapter22-eq-exact)=
$$
K = K_\mu, \qquad \Gamma = 0, \qquad \beta = 1, \qquad
b = \frac{\phi(q_k)}{h}\, e_n .
$$

Moreau stated the law for the impulse and the velocity of a whole step, and
Jean developed the method for assemblies of many bodies under the name of
nonsmooth contact dynamics [\[2\]](#ch21-jean1999). The offset is that of
Stewart and Trinkle [\[3\]](#ch21-stewart1996). Below, we state what the model
achieves and what makes it difficult. Readers who know the method can skip to
Section 3.

The block stays on the floor, stops where it should and does not creep. Its
gap is zero to $10^{-9}$ m while it slides. Pushed with 3 N, it does not move.
The friction impulse of the solution balances the push exactly, because a
sticking contact has $w_t = 0$ and no compliance.

The difficulty lies in the solution of the problem. It is not a minimization,
two solutions can exist, and the impulses of a block on four corners are not
unique. Section 4 of Chapter 20 describes these cases. The other models of
this chapter remove one of the difficulties each.

## 3. Friction pyramids and linear complementarity

The round cone is the only curved set in the contact problem of rigid bodies.
With flat faces instead, all conditions become linear inequalities, for which
direct solvers exist that pivot as the simplex method does. The pyramid
obtains this simplicity at the expense of the friction force.

A pyramid with four edges replaces the cone:

(chapter22-eq-pyramid)=
$$
K = \{\, \lambda_n \geq 0, \;
 |\lambda_1| + |\lambda_2| \leq \mu\, \lambda_n \,\}, \qquad
K^* = \{\, w_n \geq \mu \max(|w_1|, |w_2|) \,\} .
$$

The indices 1 and 2 denote the two tangent directions of the contact frame.
The dual cone follows from [](#chapter20-eq-dual): the smallest work
$\lambda \cdot w$ occurs at an edge of $K$. The correction uses the same norm,
so $\hat{w} = w + \mu \max(|w_1|, |w_2|)\, e_n$. Below, we write the problem
as a linear complementarity problem and measure the error of the friction
force. Readers who know such problems can skip to Section 4.

In terms of the impulses along the edges, the contact law consists of
complementary pairs:

(chapter22-eq-lcp)=
$$
\begin{aligned}
0 &\leq \lambda_n \;\perp\; w_n \geq 0, \\
0 &\leq \alpha_j \;\perp\; d_j \cdot w_t + \sigma \geq 0,
 \qquad j = 1, \dots, 4, \\
0 &\leq \sigma \;\perp\; \mu \lambda_n - \textstyle\sum_j \alpha_j \geq 0 .
\end{aligned}
$$

The symbol $\perp$ says that the product of the two sides is zero. The unit
vectors $d_j$ point along the two tangent directions and against them, the
numbers $\alpha_j$ compose the friction impulse
$\lambda_t = \sum_j \alpha_j d_j$, and $\sigma$ is the larger of $|w_1|$ and
$|w_2|$ during sliding. The second line selects the direction that opposes the
motion most, and the third one fixes the size of friction during sliding. The
three lines form a **linear complementarity problem**, since $w$ is a linear
function of the impulses. Stewart and Trinkle solved it with Lemke's pivoting
algorithm [\[3\]](#ch21-stewart1996), and Anitescu and Potra proved that the
algorithm finds a solution [\[4\]](#ch21-anitescu1997).

A pyramid weakens friction between its edges. Along the diagonal, the largest
friction impulse is $\mu \lambda_n / \sqrt{2}$, which is 29 percent too small.
The block that slides in this direction stops after 0.144 m instead of
0.102 m. An inscribed pyramid with $n$ edges loses the fraction
$1 - \cos(\pi / n)$, or 8 percent for eight edges, and needs one unknown per
edge.

The pyramid also turns the friction force. Between two edges, maximum
dissipation selects the nearest edge, so friction acts along one axis until
both components of the velocity are equal. A block that starts at 15 degrees
to the first axis moves on a curve and stops in the direction of 26.6 degrees
([](#fig-pyramid-paths)). The result depends on the orientation of the
tangent directions, which have no physical meaning.

:::{figure} figures/PyramidPaths.svg
:label: fig-pyramid-paths
:alt: Left: sections of three friction cones. A square on its tip with four edges lies inside the circle of Coulomb's law, and a square with four faces contains it. Right: paths of a block that starts at 1 metre per second in four directions. On the cone, all paths are straight and end at 0.102 metres. On the pyramid, the paths between the axes bend toward the diagonal and reach up to 0.144 metres.

A pyramid changes the size and the direction of friction for motions between
its edges.
:::

Some engines use a pyramid with four faces instead. Its conditions
$|\lambda_1| \leq \mu \lambda_n$ and $|\lambda_2| \leq \mu \lambda_n$ describe
a set that contains the cone and overestimates friction by up to 41 percent.
The Open Dynamics Engine offers it and computes the bounds from the normal
forces of a problem without friction [\[5\]](#ch21-ode). Friction then has no
influence on the normal forces that limit it.

## 4. Convex contact

A model that keeps the friction correction is not a minimization. No solver is
then guaranteed to succeed at every step. A simulator that runs for weeks to
train a controller needs this guarantee more than it needs exact friction.

Without the correction, the impulses minimize a convex function:

(chapter22-eq-convex)=
$$
\beta = 0: \qquad
\lambda = \underset{\lambda \in K_\mu}{\arg\min} \;
 \tfrac{1}{2}\, \lambda \cdot W \lambda + \lambda \cdot (J v^* + b) .
$$

This is the problem [](#chapter21-eq-convex) for rigid bodies. Anitescu
proposed it and proved that its solutions converge to those of a measure
differential inclusion as the step size decreases [\[6\]](#ch21-anitescu2006).
Below, we compute the gap that it opens. Readers who know this model can skip
to Section 5.

A sliding contact keeps a gap in proportion to its speed:

(chapter22-eq-hover)=
$$
\phi(q_{k+1}) = h\, \mu\, \lVert w_t \rVert .
$$

The velocity $w$ itself must lie in the dual cone, so
$w_n = \mu \lVert w_t \rVert$ during sliding, and $h\, w_n$ is the gap at the
end of the step. If a force of 4.905 N keeps the block at 1 m/s, it hovers
5 mm above the floor at $h = 0.01$ s and 2.5 mm at $h = 0.005$ s. Friction
acts across this gap.

A sudden start of sliding throws the body upward. The gap opens within one
step, so the body receives an upward velocity that does not depend on the step
size. The block of the first run reaches a height of 9.7 mm before it comes
down ([](#fig-sliding-gap)). The height does not vanish with the step size. It
is 9.0 mm for half of the step, 8.3 mm for a tenth and 8.2 mm in the limit. A
block that slides at $v$ then leaves the floor at $\mu v / (1 + \mu^2)$.

The stopping distance stays correct. Friction is $\mu \lambda_n$, and the
normal impulses add up to the weight times the time, whether they act in the
air or on the floor. The block therefore stops at the right time. Its distance
is also right, because it is back on the floor when it stops.

:::{figure} figures/SlidingGap.svg
:label: fig-sliding-gap
:alt: Left: the gap under a sliding block. With convex contact, the block rises to 9.7 millimetres and returns to the floor after 0.2 seconds, whereas with exact friction the gap stays at zero. Right: a block that starts 10 millimetres inside the floor. Rigid contact throws it 46 millimetres high, and a damper lets it rise slowly to the surface.

Convex contact lifts a sliding block, and rigid contact throws out a block
that starts inside the floor.
:::

A sticking contact is exact in the convex model. For $w_t = 0$, the correction
vanishes, and the two models have the same solution. Grasps and standing
robots consist of sticking contacts, and slow sliding opens only small gaps. A
hand that lets an object slide along the fingers at 0.1 m/s produces a gap of
0.5 mm at $h = 0.01$ s.

## 5. Springs, dampers and regularized friction

Rigid contact, convex or not, has two flaws that a simulator notices. The
impulses of redundant contacts are not unique, and bodies that overlap at the
start are pushed apart within one step. The compliance of Section 3 of
Chapter 20 removes the first flaw, and a damper removes the second.

A spring and a damper along the normal and a damper along the tangent give the
compliance and the offset:

(chapter22-eq-compliant)=
$$
\gamma_n = \frac{1}{h\, (h k + d)}, \qquad
\gamma_t = \frac{1}{h\, d_t}, \qquad
b = \frac{\phi(q_k)}{h + d / k}\, e_n .
$$

Here $k$ is the stiffness and $d$ the damping of the contact along the normal,
and $d_t$ is the damping along the tangent. Below, we derive the parameters
and compute the penetration, the creep and the speed of separation. Readers
who know the soft constraints of [Chapter 15](chapter15.md) can go to the
creep directly.

The parameters follow from the force law at the end of the step. The normal
force is $\lambda_n / h = -k\, \phi(q_{k+1}) - d\, u_n$, where
$u = J v$ and $\phi(q_{k+1}) = \phi(q_k) + h\, u_n$. Solving for the velocity
gives $u_n + \gamma_n \lambda_n + b_n = 0$, which is the condition $w_n = 0$
of a closed contact. The tangential force $\lambda_t / h = -d_t\, u_t$ gives
$u_t + \gamma_t \lambda_t = 0$ in the same way. When this force reaches
$\mu \lambda_n$, the contact slides. The normal part is the soft joint
[](#chapter16-eq-soft), written for the velocity.

The compliance makes a contact sink and creep. With $k = 10^5$ N/m, the block
of 1 kg sinks by $m g / (4 k) = 0.025$ mm on its four corners. With
$d_t = 10^4$ N s/m, the push of 3 N moves it at $3 / (4\, d_t)$, or 0.075
mm/s. An object in a robot hand slides down at a similar rate, which amounts
to 0.27 m in an hour. Larger values of $d_t$ reduce the creep and make the
problem harder to solve.

The damper limits the speed at which overlapping bodies separate. A block that
starts 10 mm inside the floor leaves it within one step of rigid contact, at
1 m/s, and flies 46 mm high. With $d / k = 0.1$ s, the depth decreases by the
factor $1 / (1 + h k / d) = 1 / 1.1$ in each step, and the block comes to the
surface without a jump ([](#fig-sliding-gap)). The ratio $d / k$ is the time
in which an overlap decays.

Compliance and convexity can be combined. With $\Gamma > 0$ and $\beta = 0$,
the contact problem is strictly convex and has exactly one solution. This is
the model of MuJoCo [\[7\]](#ch21-todorov2014), which chooses $\Gamma$ in
proportion to the diagonal of $W$, and of the solver SAP in Drake
[\[8\]](#ch21-castro2023), which takes the stiffness and the damping of the
materials. The block shows the artefacts of both choices: it flies 9.4 mm
high, sinks by 0.025 mm and creeps at 0.075 mm/s.

## 6. Impacts with restitution

All models so far bring colliding bodies to rest against each other. A ball
that should bounce needs the impact law [](#chapter20-eq-restitution), which
contains the velocity before the impact.

The offset carries this velocity into the contact problem:

(chapter22-eq-bounce)=
$$
b = e\, w_n^-\, e_n \quad \text{if } \phi(q_k) \leq 0, \qquad
w_n^- = J_n(q_k)\, M^{-1} p_k .
$$

If $\phi(q_k) > 0$, the contact does not take part in the step. The condition
$w_n \geq 0$ then reads $J_n v + e\, w_n^- \geq 0$, which is Newton's law.
Below, we explain why an open contact must not take part. Readers who simulate
bodies that do not bounce can skip to Section 7.

An impact is computed in the step after the gap has closed. The offset
$\phi(q_k) / h$ of the other models brakes a body so that it arrives at the
surface with zero gap, and this braking consumes the velocity from which it
should rebound. Moreau's scheme lets the body pass the surface first. The ball
of Chapter 19 enters the floor by 5.0 mm at $h = 0.002$ s and then leaves with
0.8 times its speed. The depth is at most $h\, |w_n^-|$, so it decreases with
the step size.

Restitution makes a resting body restless. After the last visible bounce, the
ball keeps hopping between 0.03 mm below the surface and 0.09 mm above it. The
contact force averaged over the steps is the weight. For objects that rest
most of the time, $e = 0$ with the offset $\phi(q_k) / h$ avoids this motion.

## 7. Barriers and smooth contact

Every model above has kinks. The derivative of a step with respect to its
start jumps when a contact opens or begins to slide. An optimizer that
follows derivatives through a simulation then receives no information about
a contact that is about to happen. A smooth contact law needs an impulse that
grows before the bodies touch.

A barrier function replaces the three conditions of contact by one equation:

(chapter22-eq-barrier)=
$$
\lambda = -\nabla B(\hat{w}), \qquad
B(w) = -\frac{t}{2} \ln \Big( \frac{w_n^2}{\mu^2} - \lVert w_t \rVert^2
\Big), \qquad t > 0 .
$$

The argument of the logarithm vanishes on the boundary of the dual cone, where
$B$ becomes infinite. The parameter $t$ has the unit of an energy. Below, we
show how the equation approximates the contact law and what it costs. Readers
who do not need derivatives of a simulation can skip to the summary.

The barrier replaces $\lambda \cdot \hat{w} = 0$ by
$\lambda \cdot \hat{w} = t$. This follows from a multiplication of
$-\nabla B(\hat{w})$ with $\hat{w}$. The impulse lies strictly inside the
friction cone and the velocity strictly inside the dual cone. As $t$ decreases
to zero, the equation approaches the contact law, and its two smooth curves
approach the corners of the rigid law ([](#fig-contact-laws)). For
$\beta = 0$, the step has a derivative everywhere. For $\beta = 1$, the
correction $\mu \lVert w_t \rVert$ keeps a kink at $w_t = 0$.

:::{figure} figures/ContactLaws.svg
:label: fig-contact-laws
:alt: Left: the normal impulse against the gap at the end of the step. The rigid law is a corner, the spring a line for negative gaps, and the barrier a curve for positive gaps. Right: the friction impulse against the sliding velocity. The rigid law jumps between two limits, the damper gives a ramp, and the barrier a smooth transition.

Compliance moves the rigid law to negative gaps, and a barrier moves it to
positive gaps and rounds its corners.
:::

The gap at rest and the creep are proportional to $t$. The contact at rest has
$\lambda_n\, \phi(q_{k+1}) / h = t$, so its gap is $t\, h / \lambda_n$. For
$t = 2.5 \cdot 10^{-6}$ J, the block rests 0.001 mm above the floor and creeps
at 0.19 mm/s under the push. With 100 times this value, both are 100 times
larger, and a creep of 19 mm/s is useless for a grasp. The derivatives become
smoother as $t$ increases, so an optimizer often starts with a large value and
reduces it.

Two simulators use a barrier in different ways. Incremental potential contact
applies it to the distance between deformable bodies and thereby excludes
every overlap, even within a step [\[9\]](#ch21-li2020). Its friction is
smoothed by a separate parameter. The simulator Dojo solves the contact
problem of rigid bodies with an interior-point method and takes the
derivatives at a positive $t$ [\[10\]](#ch21-howell2022). Section 5 of
[Chapter 22](chapter22.md) derives this method.

## 8. Summary

Three things carry forward from this chapter.

- A contact model is a choice of $K$, $\Gamma$, $b$ and $\beta$ in the contact
  problem [](#chapter22-eq-general). Exact Coulomb friction has $K = K_\mu$,
  $\Gamma = 0$ and $\beta = 1$.
- Each simplification has its artefact. A pyramid with four edges weakens
  friction by up to 29 percent. Convex contact opens the gap
  $h \mu \lVert w_t \rVert$ under a sliding body. A tangential damper $d_t$
  creeps at $f_t / d_t$ under the friction force $f_t$.
- A sticking contact has $w_t = 0$, so the convex model and the exact model
  agree for it. In the convex model, a compliance makes the impulses unique,
  and a barrier makes the step differentiable.

**Where this leads.** In [Chapter 22](chapter22.md), we solve the contact
problem. The choices of this chapter determine which algorithms apply. In
[Chapter 23](chapter23.md), each choice becomes a class. In [Chapter
23](chapter24.md), the models hold a block between two fingers, where the
creep decides which of them is usable.

(chapter22-references)=
## 9. References

(ch21-lelidec2024)=
\[1\] Q. Le Lidec, W. Jallet, L. Montaut, I. Laptev, C. Schmid, and
J. Carpentier, [Contact models in robotics: a comparative
analysis](https://doi.org/10.1109/TRO.2024.3434208), *IEEE Transactions on
Robotics*, 40:3716-3733, 2024. Compares the contact models and solvers of the
common robotics simulators.

(ch21-jean1999)=
\[2\] M. Jean,
[The non-smooth contact dynamics
method](https://doi.org/10.1016/S0045-7825(98)00383-1), *Computer Methods in
Applied Mechanics and Engineering*, 177(3-4):235-257, 1999. Time stepping with
exact Coulomb friction for many bodies.

(ch21-stewart1996)=
\[3\] D. E. Stewart and J. C. Trinkle,
[An implicit time-stepping scheme for rigid body dynamics with inelastic
collisions and Coulomb
friction](https://doi.org/10.1002/(SICI)1097-0207(19960815)39:15%3C2673::AID-NME972%3E3.0.CO;2-I),
*International Journal for Numerical Methods in Engineering*,
39(15):2673-2691, 1996. The linear complementarity problem with a friction
pyramid.

(ch21-anitescu1997)=
\[4\] M. Anitescu and F. A. Potra,
[Formulating dynamic multi-rigid-body contact problems with friction as
solvable linear complementarity
problems](https://doi.org/10.1023/A:1008292328909), *Nonlinear Dynamics*,
14(3):231-247, 1997. Proves that the linear complementarity problem has a
solution that Lemke's algorithm finds.

(ch21-ode)=
\[5\] R. Smith,
[Open Dynamics Engine user guide](https://ode.org/ode-latest-userguide.html),
Section 3.11, 2006. Describes the friction pyramid with four faces and its
approximation by constant bounds.

(ch21-anitescu2006)=
\[6\] M. Anitescu,
[Optimization-based simulation of nonsmooth rigid multibody
dynamics](https://doi.org/10.1007/s10107-005-0590-7), *Mathematical
Programming*, 105(1):113-143, 2006. The convex relaxation and a proof that it
converges for small step sizes.

(ch21-todorov2014)=
\[7\] E. Todorov, [Convex and analytically-invertible dynamics with contacts
and constraints: theory and implementation in
MuJoCo](https://doi.org/10.1109/ICRA.2014.6907751), *IEEE International
Conference on Robotics and Automation*, 6054-6061, 2014. The regularized
convex contact model of MuJoCo.

(ch21-castro2023)=
\[8\] A. M. Castro, F. N. Permenter, and X. Han,
[An unconstrained convex formulation of compliant
contact](https://doi.org/10.1109/TRO.2022.3209077), *IEEE Transactions on
Robotics*, 39(2):1301-1320, 2023. Compliant contact with physical stiffness
and damping as a convex problem for the velocity.

(ch21-li2020)=
\[9\] M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo,
C. Jiang, and D. M. Kaufman, [Incremental potential contact: intersection- and
inversion-free, large-deformation
dynamics](https://doi.org/10.1145/3386569.3392425), *ACM Transactions on
Graphics*, 39(4), 2020. A barrier function of the distance that excludes all
overlaps.

(ch21-howell2022)=
\[10\] T. A. Howell, S. Le Cleac'h, J. Brüdigam, Q. Chen, J. Sun,
J. Z. Kolter, M. Schwager, and Z. Manchester,
[Dojo: a differentiable physics engine for robotics](https://arxiv.org/abs/2203.00806),
arXiv:2203.00806, 2022. A variational integrator with contact, solved by an
interior-point method that yields smooth derivatives.

---

Previous: [Chapter 20: The contact problem of one time step](chapter20.md).
Next: [Chapter 22: Solvers for the contact problem](chapter22.md).
