---
numbering:
  enumerator: 10.%s
---
# Chapter 10: Variational integrators on a Lie group

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulated block that tumbles freely gains energy each time it turns over.
The simulation uses the standard update of a rigid-body engine, which advances
the angular velocity by Euler's equations and then turns the block with the
new velocity. With $h = 0.01$ s, the block of [Chapter 9](chapter09.md) has
2.64 times its initial energy after 20 s. On a pendulum, the same order of
updates is the semi-implicit Euler method of [Chapter 1](chapter01.md), and it
keeps the energy bounded. On a rotation, it does not.

In this chapter, we discretize the Lagrange-d'Alembert principle of Chapter 9
instead of its equations. The result is an integrator for any Lie group that
moves the configuration by a product and the momentum of a free body by a
coadjoint action, as the exact motion does. Two choices stay open: the
quadrature rule of [Chapter 5](chapter05.md) and a map from velocities to
group elements. For every choice, the step conserves the momentum in the
world exactly and keeps the energy error bounded. We assume Chapters 2, 4, 7
and 8. Readers who know Lie group variational integrators can proceed to
[Chapter 11](chapter11.md), which lists the special cases.

## 1. Two standard updates of a rotating body

Chapters 7 and 8 identified two properties of a free rotating body that a time
step should reproduce. The rotation matrix stays on the group, and the body
momentum stays on its coadjoint orbit, a sphere. Two updates in common use
violate one or both. Below, we measure what each violation costs over a long
run, because the measurements tell us what the step of this chapter has to do.
Readers who accept that both updates drift can skip to Section 2.

The semi-implicit Euler update stays on the group but leaves the sphere:

(chapter11-eq-semi-implicit)=
$$
\omega_{k+1} = \omega_k
 + h\, \mathcal{I}^{-1} \big( \mathcal{I} \omega_k \times \omega_k \big),
\qquad
R_{k+1} = R_k \exp\big( h\, \hat{\omega}_{k+1} \big) .
$$

The first equation adds $h\, p_k \times \omega_k$ to the momentum
$p_k = \mathcal{I} \omega_k$. This increment is perpendicular to $p_k$, so
the momentum moves along the tangent of the sphere and becomes longer at
every step. The error is largest while the block turns over, where
$p \times \omega$ is large, and the energy rises in steps
([](#fig-tumbling-energy)). After 10 s, the momentum in the world is wrong by
24%.

:::{figure} figures/TumblingEnergy.svg
:label: fig-tumbling-energy
:alt: Two curves of energy against time over 20 seconds. The curve of the semi-implicit Euler update rises in steps to 2.64 times the initial energy. The curve of the variational integrator stays flat at 1.

Under the semi-implicit Euler update, a free block gains energy at each
flip, whereas the variational integrator of this chapter keeps the energy
within 0.06%.
:::

The Runge-Kutta method of order four violates both properties at a slow and
steady rate:

| Update of the free block | $\lVert R^\top R - I \rVert$ | Error of the world momentum | Energy error |
|---|---|---|---|
| Semi-implicit Euler, 20 s at $h = 0.01$ | below $10^{-12}$ | 24% after 10 s | +164%, growing |
| Runge-Kutta, 1,000 s at $h = 0.02$ | 0.072, growing | 0.011%, growing | −0.011%, growing |
| Variational, Cayley map, 1,000 s at $h = 0.02$ | below $10^{-11}$ | below $10^{-9}$ | 0.22%, bounded |

The Runge-Kutta method adds increments to the nine entries of $R$, as the
update in Section 1 of Chapter 8 does. That update stretches the block,
whereas the Runge-Kutta method shrinks it, by 2.6% in two directions at the
end of the run. The defect is 0.036 after half of the run and 0.072 at its
end. Projecting $R$ back onto the group after every step hides this defect and
leaves the energy error, because the equation for $\omega$ does not contain
$R$. The third row belongs to the integrator that we derive now. The companion
notebook [chapter10_examples.ipynb](chapter10_examples.ipynb) asserts these
numbers.

Both updates add an increment where the exact motion applies a group
element. An increment evaluated at the old velocity moves the momentum off
its sphere, and an increment of the entries moves the rotation matrix off the
group. We therefore need a step that multiplies $q$ and transforms $p$.
Section 2 obtains it from the principle that produced both properties in
continuous time.

## 2. The discrete Lagrange-d'Alembert principle on a Lie group

Section 1 asks for a step that multiplies the configuration and transforms
the momentum. In [Chapter 3](chapter03.md), a sum of discrete Lagrangians
replaced the action, and the variation of each configuration gave the step.
The same construction works on a group once each variation is written as
$\delta q_k = q_k\, \eta_k$, as in Chapter 9.

A discrete path on a Lie group satisfies the discrete Lagrange-d'Alembert
principle:

(chapter11-eq-principle)=
$$
\delta \sum_{k=0}^{N-1} L_d(q_k, q_{k+1})
 + \sum_{k=0}^{N-1} \Big( f_d^-(q_k, q_{k+1}) \cdot \eta_k
 + f_d^+(q_k, q_{k+1}) \cdot \eta_{k+1} \Big) = 0 .
$$

Here $\eta_k = q_k^{-1} \delta q_k$ is the variation of $q_k$ in body axes.
The equation holds for all $\eta_1, \dots, \eta_{N-1} \in \mathfrak{g}$, with
$\eta_0 = \eta_N = 0$. The discrete Lagrangian $L_d$ approximates the action
over one step, and the discrete forces $f_d^-$ and $f_d^+$ are impulses in
the body frames at the two ends of the step. Below, we turn the principle
into a step. Readers who know the position-momentum form of Chapter 3 can
skip to Section 3.

The derivatives of the discrete Lagrangian are taken along the group:

(chapter11-eq-derivatives)=
$$
\begin{aligned}
D_1 L_d(q_k, q_{k+1}) \cdot \eta
 &= \left. \frac{d}{ds} L_d\big( q_k \exp(s\, \eta), q_{k+1} \big) \right|_{s=0}, \\
D_2 L_d(q_k, q_{k+1}) \cdot \eta
 &= \left. \frac{d}{ds} L_d\big( q_k, q_{k+1} \exp(s\, \eta) \big) \right|_{s=0} .
\end{aligned}
$$

These are the derivatives [](#chapter09-eq-gradient) with respect to the
first and the second argument. Each is a vector in $\mathbb{R}^d$, expressed
in the body frame of the configuration that moves. On $\mathbb{R}^n$, they
are the derivatives of Chapter 3.

The principle then yields the position-momentum form of Chapter 3 without
any change ([](#fig-group-step)):

(chapter11-eq-step)=
$$
\begin{aligned}
p_k &= -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \\
p_{k+1} &= D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
\end{aligned}
$$

Each interior configuration appears in two terms of the sum, so the
coefficient of $\eta_k$ is $D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1})$
plus the two forces, exactly as in [](#chapter04-eq-del). Defining $p_k$ as
the momentum in the body frame at $q_k$ splits this equation in two. The
simulator solves the first line, $d$ equations in $d$ unknowns, for the
configuration $q_{k+1}$, then evaluates the second. Newton's method updates
the unknown by a product, $q_{k+1} \leftarrow q_{k+1} \exp(e)$ with
$e \in \mathbb{R}^d$, in the same way as an optimizer for factor graphs
updates a pose.

:::{figure} figures/GroupStep.svg
:label: fig-group-step
:alt: Three configurations joined by two curved segments. Each segment is the product of a configuration with the image of a velocity. At the middle configuration, one arrow marks the momentum that arrives and another the momentum that leaves.

The step equates the momentum that arrives at $q_k$ with the momentum that
leaves it, both in the body frame at $q_k$.
:::

The principle applies to any discrete Lagrangian on the group. Marsden,
Pekarsky and Shkoller [\[1\]](#ch10-marsden1999) derived it first for
discrete Lagrangians that depend on $q_k^{-1} q_{k+1}$ alone. To build one
from a given Lagrangian $L(q, v)$, we need the velocity of a step, which the
group does not define by subtraction. Section 3 supplies it.

## 3. The velocity of one step

The quadrature rules of Chapter 5 evaluate the Lagrangian on a straight
line, which a Lie group does not contain. They need the velocity
$(q_{k+1} - q_k)/h$ and a configuration between $q_k$ and $q_{k+1}$. On a
group, neither a difference nor an average of configurations is defined. We
replace the straight line by a curve on the group, which one vector of the
Lie algebra determines.

A map $\psi$ from the Lie algebra to the group defines the velocity of a
step:

(chapter11-eq-velocity)=
$$
q_{k+1} = q_k\, \psi(h\, v_k)
\qquad \Longleftrightarrow \qquad
v_k = \frac{1}{h}\, \psi^{-1}\big( q_k^{-1} q_{k+1} \big) .
$$

The map $\psi : \mathfrak{g} \to Q$ is a **retraction**: it is smooth, sends
zero to the identity, and agrees with $\exp$ to first order. The **discrete
velocity** $v_k$ is the vector that $\psi$ maps to the step, and the curve
from $q_k$ to $q_{k+1}$ is $\tau \mapsto q_k\, \psi(\tau\, v_k)$ for
$0 \le \tau \le h$. For $\psi = \exp$, $v_k$ is the constant body velocity
that covers the step in time $h$; another retraction approximates it. On
$\mathbb{R}^n$, the retraction is the identity map and $v_k$ is the difference
quotient of Chapter 5. Below, we build the discrete Lagrangian from $\psi$,
compare two retractions, and define the derivative of $\psi$ that Section 4
needs. Readers who use retractions and right Jacobians in GTSAM can skip to
Section 4 after reading [](#chapter11-eq-ld).

A quadrature rule evaluates the Lagrangian along the path that $\psi$
defines:

(chapter11-eq-ld)=
$$
L_d(q_k, q_{k+1})
 = h \sum_i b_i\, L\big( q_k\, \psi(c_i\, h\, v_k),\ v_k \big) .
$$

The nodes $c_i \in [0, 1]$ choose the times and the weights $b_i$ sum to
one. One node $c = 0$, $1$ or $\tfrac{1}{2}$ gives the two rectangle rules
and the midpoint rule of Chapter 5. The rest of Part II uses the trapezoidal
rule, with nodes $0$ and $1$ and weights $\tfrac{1}{2}$, because it evaluates
the potential only at $q_k$ and $q_{k+1}$.

Two retractions of rotations are in common use, the exponential map and the
Cayley map:

(chapter11-eq-maps)=
$$
\begin{aligned}
\exp(w) &= I + \frac{\sin \lVert w \rVert}{\lVert w \rVert}\, \hat{w}
 + \frac{1 - \cos \lVert w \rVert}{\lVert w \rVert^2}\, \hat{w}^2, \\
\mathrm{cay}(w) &= \Big( I - \tfrac{1}{2} \hat{w} \Big)^{-1}
 \Big( I + \tfrac{1}{2} \hat{w} \Big) .
\end{aligned}
$$

The exponential map turns by the angle $\lVert w \rVert$ about the axis $w$,
so $v_k$ is the average angular velocity of the step. The **Cayley map**
turns about the same axis by $2 \arctan( \lVert w \rVert / 2 )$, which
differs from $\lVert w \rVert$ by about $\lVert w \rVert^3 / 12$. It contains
no trigonometric function, and [Chapter 11](chapter11.md) uses this to write
the step in polynomials. It cannot represent a half turn, whose
$\lVert w \rVert$ would be infinite.

A change of the velocity displaces the end of the step by the derivative of
the retraction:

(chapter11-eq-tangent)=
$$
\psi(w + \varepsilon)
 = \psi(w)\, \exp\!\big( \mathrm{d}\psi_w\, \varepsilon
 + O(\lVert \varepsilon \rVert^2) \big) .
$$

The $d \times d$ matrix $\mathrm{d}\psi_w$ is the **tangent matrix** of the
retraction. For the exponential map of $\mathrm{SO}(3)$, GTSAM calls it the
right Jacobian. It equals the identity at $w = 0$ and for every $w$ on
$\mathbb{R}^n$. Iserles, Munthe-Kaas, Nørsett and Zanna
[\[2\]](#ch10-iserles2000) derive it for general groups, and
[Appendix B](appendix_b.md) lists it for the two maps in
[](#chapter11-eq-maps).

A computer can now differentiate the discrete Lagrangian [](#chapter11-eq-ld)
as it stands. The formulas do not yet show whether the momentum moves by a
coadjoint action. Section 4 computes the derivatives by hand to find out.

## 4. The discrete Euler-Poincaré equations

Section 1 required that the momentum of a free body move by a coadjoint
action. A free body has a Lagrangian $L(v)$ without $q$, so every node of
[](#chapter11-eq-ld) contributes the same value and
$L_d(q_k, q_{k+1}) = h\, L(v_k)$. We differentiate this function with respect
to both ends of the step and then add a potential and forces.

One step of a free body moves its momentum by the coadjoint action of the
inverse increment $\Delta_k^{-1}$:

(chapter11-eq-dep)=
$$
p_{k+1} = \mathrm{Ad}_{\Delta_k}^\top\, p_k, \qquad
p_{k+1} = \mathrm{d}\psi_{h v_k}^{-\top}\, \frac{\partial L}{\partial v}(v_k),
\qquad \Delta_k = q_k^{-1} q_{k+1} = \psi(h\, v_k) .
$$

The first equation is the **discrete Euler-Poincaré equation**, the
counterpart of $\dot{p} = \mathrm{ad}_v^\top\, p$. The second relates the
momentum to the velocity of the step, as $p = \frac{\partial L}{\partial v}$
does in continuous time. For a rotation, the first equation reads
$p_{k+1} = \Delta_k^\top\, p_k$. The increment $\Delta_k$ is a rotation
matrix, so the length of $p$ cannot change. Below, we derive both equations
and extend them to a potential and forces. Readers who accept them can skip
to [](#chapter11-eq-kick).

Moving the end of the step changes its velocity through the tangent matrix.
Displacing $q_{k+1}$ to $q_{k+1} \exp(\eta)$ turns $\Delta_k$ into
$\Delta_k \exp(\eta)$. By [](#chapter11-eq-tangent), the velocity changes by
the $\delta v$ for which $\mathrm{d}\psi_{h v_k}\, h\, \delta v = \eta$. The
discrete Lagrangian $h\, L(v_k)$ then changes by
$\frac{\partial L}{\partial v} \cdot \mathrm{d}\psi_{h v_k}^{-1}\, \eta$, and
collecting $\eta$ gives
$D_2 L_d = \mathrm{d}\psi_{h v_k}^{-\top} \frac{\partial L}{\partial v}$,
which is $p_{k+1}$.

Moving the start of the step has the same effect as moving the end by an
adjoint action. Displacing $q_k$ to $q_k \exp(\eta)$ turns $\Delta_k$ into
$\exp(-\eta)\, \Delta_k$, which by [](#chapter09-eq-conjugate) equals
$\Delta_k \exp\!\big( -\mathrm{Ad}_{\Delta_k^{-1}}\, \eta \big)$. Hence
$D_1 L_d = -\mathrm{Ad}_{\Delta_k^{-1}}^\top\, D_2 L_d$. The first line of
[](#chapter11-eq-step) reads
$p_k = \mathrm{Ad}_{\Delta_k^{-1}}^\top\, p_{k+1}$, and inverting the matrix
gives [](#chapter11-eq-dep). The derivation never used the form of $\psi$, so
the momentum moves on its orbit for every retraction.

A potential energy under the trapezoidal rule adds half of its impulse at
each end of the step:

(chapter11-eq-kick)=
$$
\begin{aligned}
p_k^+ &= p_k - \tfrac{h}{2}\, \frac{\partial V}{\partial q}(q_k) + f_d^-, \\
p_{k+1}^- &= \mathrm{Ad}_{\Delta_k}^\top\, p_k^+, \qquad
q_{k+1} = q_k\, \Delta_k, \\
p_{k+1} &= p_{k+1}^- - \tfrac{h}{2}\, \frac{\partial V}{\partial q}(q_{k+1})
 + f_d^+ .
\end{aligned}
$$

For $L(q, v) = T(v) - V(q)$, the discrete Lagrangian is
$h\, T(v_k) - \tfrac{h}{2} \big( V(q_k) + V(q_{k+1}) \big)$, so each end of
the step contributes one gradient. The first line applies half of the
impulse at $q_k$, the second moves the body freely for one step, and the
third applies the other half at $q_{k+1}$. On $\mathbb{R}^n$, this is the
Störmer-Verlet method [](#chapter06-eq-verlet). The notebook confirms that
[](#chapter11-eq-kick) and [](#chapter11-eq-step) agree for a heavy top.

The potential does not enter the equation that Newton's method solves. The
momentum $p_k^+$ determines the velocity through $p_k^+ =
\mathrm{Ad}_{\Delta_k^{-1}}^\top\, \mathrm{d}\psi_{h v_k}^{-\top}\,
\frac{\partial T}{\partial
v}(v_k)$, a system of $d$ equations. For a rotation, $d =
3$, and for a pose, $d =
6$. A force that depends on the velocity, such as damping, makes $p_k^+$ depend on the unknown $q_{k+1}$
and stays in the system. The step has the form that Section 1 asked for.
Section 5 derives what this form guarantees.

## 5. Conservation laws, symplecticity and accuracy

Section 4 produced a step of the right form, whereas Section 1 judged steps
by their errors over long runs. We now derive four properties of the step and
check each one on the free block: exact momentum, bounded energy, second
order, and a limit on the angle that one step can turn. Readers who only need
the results can read the displayed equations and the table.

Every step conserves the momentum of a free body in the world exactly:

(chapter11-eq-momentum)=
$$
\mathrm{Ad}_{q_{k+1}^{-1}}^\top\, p_{k+1}
 = \mathrm{Ad}_{q_{k+1}^{-1}}^\top\, \mathrm{Ad}_{\Delta_k}^\top\, p_k
 = \mathrm{Ad}_{\Delta_k q_{k+1}^{-1}}^\top\, p_k
 = \mathrm{Ad}_{q_k^{-1}}^\top\, p_k .
$$

The middle step uses $\mathrm{Ad}_a\, \mathrm{Ad}_b = \mathrm{Ad}_{ab}$ and
the last uses $\Delta_k = q_k^{-1} q_{k+1}$. With a potential and forces, the
world momentum changes in each step by the two impulses of
[](#chapter11-eq-kick) and by nothing else, which is the discrete form of the
balance [](#chapter10-eq-balance). When the potential keeps a symmetry, the
discrete Noether theorem [](#chapter04-eq-noether) conserves the matching
component. The vertical momentum of a heavy top stays constant to
$10^{-10}$ of its value over 20,000 steps.

The step without forces is symplectic because its momenta are derivatives of
one scalar function. Near a configuration $\bar{q}$, the coordinates $x$ with
$q = \bar{q} \exp(x)$ describe the group by vectors in $\mathbb{R}^d$. In
such coordinates, $L_d$ is a function of two vectors, and the proof of
[](#chapter04-eq-symplectic) applies without change, because it uses only the
symmetry of second derivatives. The momentum that belongs to $x$ is
$\mathrm{d}\exp_x^\top\, p$, **NOT** the body momentum $p$ itself. Backward
error analysis then bounds the energy error, as in Chapter 3.

The energy error of the free block stays bounded for both retractions:

| Retraction | $h$ | First half of the run | Second half of the run |
|---|---|---|---|
| Exponential map | 0.02 s | $7.7 \times 10^{-4}$ | $7.7 \times 10^{-4}$ |
| Cayley map | 0.02 s | $2.2 \times 10^{-3}$ | $2.2 \times 10^{-3}$ |

The table lists the largest relative energy error over 50,000 steps. Halving
the time step to 0.01 s divides both errors by four, to $1.9 \times 10^{-4}$
and $5.7 \times 10^{-4}$. The error of the world momentum stays below
$10^{-9}$ in all runs, which is the accumulated round-off of the Newton
solves.

A retraction with $\psi(-w) = \psi(w)^{-1}$ gives a method of order two.
Exchanging the ends of a step replaces $\Delta_k$ by its inverse and $h$ by
$-h$, which leaves $v_k = \psi^{-1}(\Delta_k)/h$ unchanged. The trapezoidal
rule treats the two ends equally, so $L_d$ is symmetric in the sense of
[](#chapter06-eq-symmetric), and its order is even. Both maps in
[](#chapter11-eq-maps) have this property. The measured orders of the
orientation error are 2.00 for both.

The angle that a body turns in one step limits the time step. Rotations by
more than a half turn cannot be told apart from smaller rotations in the
other direction, so $\psi^{-1}$ exists only near the identity. In the
notebook, Newton's method converges for both maps when the block turns by
0.5 rad per step. At 10 rad/s, this allows a time step of 0.05 s.
[Chapter 13](chapter13.md) measures where convergence fails.

A group, a Lagrangian, a retraction and a quadrature rule now define a
simulator. Known methods for rigid bodies differ only in these four choices,
which [Chapter 11](chapter11.md) names.

## 6. Summary

Three things carry forward from this chapter.

- The discrete Lagrange-d'Alembert principle on a Lie group gives the
  position-momentum form [](#chapter11-eq-step) of Chapter 3, with
  derivatives taken along the group ([](#chapter11-eq-derivatives)).
- A retraction $\psi$ defines the velocity of a step by
  $q_{k+1} = q_k\, \psi(h\, v_k)$ ([](#chapter11-eq-velocity)), and with it a
  discrete Lagrangian ([](#chapter11-eq-ld)).
- The step moves the momentum of a free body by
  $p_{k+1} = \mathrm{Ad}_{\Delta_k}^\top\, p_k$ ([](#chapter11-eq-dep)), so it
  conserves the world momentum exactly, and it is symplectic and of order
  two.

**Where this leads.** In [Chapter 11](chapter11.md), choices of the group, the
Lagrangian and the retraction reproduce Euler's equations, the Cayley step
and the Moser-Veselov integrator. In [Chapter 12](chapter12.md), the group
and the retraction become protocols, and one function computes the step for
all of them. Kobilarov, Crane and Desbrun [\[3\]](#ch10-kobilarov2009) use
this family of integrators to animate and control vehicles.

(chapter11-references)=
## 7. References

(ch10-marsden1999)=
\[1\] J. E. Marsden, S. Pekarsky, and S. Shkoller,
[Discrete Euler-Poincaré and Lie-Poisson
equations](https://doi.org/10.1088/0951-7715/12/6/314), *Nonlinearity*,
12(6):1647-1662, 1999. Discrete reduction for Lagrangians that are invariant
under the group.

(ch10-iserles2000)=
\[2\] A. Iserles, H. Z. Munthe-Kaas, S. P. Nørsett, and A. Zanna,
[Lie-group methods](https://doi.org/10.1017/S0962492900002154),
*Acta Numerica*, 9:215-365, 2000. Integrators that stay on a Lie group, with
the exponential and Cayley maps and their derivatives.

(ch10-kobilarov2009)=
\[3\] M. Kobilarov, K. Crane, and M. Desbrun,
[Lie group integrators for animation and control of
vehicles](https://doi.org/10.1145/1516522.1516527), *ACM Transactions on
Graphics*, 28(2):16, 2009. Variational integrators with retractions for bodies
with forces, internal joints and rolling constraints.

---

Previous: [Chapter 9: The Euler-Poincaré equations](chapter09.md).
Next: [Chapter 11: Rigid-body equations and integrators as special cases](chapter11.md).
