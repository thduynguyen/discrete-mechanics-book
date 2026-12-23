---
numbering:
  enumerator: 2.%s
---
# Chapter 2: Hamilton's principle and the Lagrange-d'Alembert principle

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

Lagrange's equations from [Chapter 1](chapter01.md) are the modern
standard in robotics simulators, yet discretizing them directly fails
to preserve conservation laws. Engines such as MuJoCo and Drake build
their dynamics on Lagrange's equations, and as Section 4 of
[Chapter 1](chapter01.md) showed, two first-order schemes of identical
local accuracy—explicit Euler and semi-implicit Euler—produce opposite
long-term behavior on the same frictionless pendulum. Because the
differential equation alone does not encode the structure responsible
for conservation of energy and momentum, discretizing the ODE forces
simulator designers to rely on trial and error, which breaks down for
rotations, joints and contact.

In this book, we fix that problem by building integrators from
Hamilton's variational principle and the Lagrange-d'Alembert principle
rather than from Lagrange's equations. Following
Marsden and West [\[1\]](#ch02-marsden2001), discretizing the action
$S \approx S_d$ and enforcing $\delta S_d = 0$ preserves the variational
structure in discrete time, so the resulting simulator inherits discrete
conservation laws—exact momentum balance, symplecticity and bounded
energy—automatically, as [Chapter 3](chapter03.md) proves. Below,
Section 1 introduces Hamilton's principle and derives semi-implicit Euler
directly from a discrete action; Section 2 adds non-conservative forces
via the Lagrange-d'Alembert principle and verifies coordinate
invariance; and Section 3 derives conjugate momentum, Noether's theorem
and energy balance from the action's boundary term. We assume
[Chapter 1](chapter01.md) and integration by parts. Readers familiar
with Hamilton's principle, the Lagrange-d'Alembert principle and
Noether's theorem can proceed to [Chapter 3](chapter03.md).

## 1. Hamilton's principle

[Chapter 1](chapter01.md) showed that Lagrange's equations hold at a
single instant and cannot distinguish a structure-preserving
discretization from an unstable one. To derive integrators that respect
conservation laws systematically, we need a variational formulation
whose structure survives discretization. Drawing on Fermat's
stationary-time principle in optics, Hamilton formulated that principle
in 1834 for systems with conservative forces only [\[2\]](#ch02-lanczos1970).

Hamilton's principle replaces the instantaneous equation of motion with
a single scalar over an entire trajectory, the **action** $S[q]$:

(chapter02-eq-action)=
$$
S[q] = \int_{t_0}^{t_1} L\big(q(t), \dot{q}(t)\big)\, dt .
$$

The brackets in $S[q]$ emphasize that $S$ takes an entire path $q(t)$ on
$[t_0, t_1]$ as input and returns one number with units of energy times
time. Unlike energy or momentum, the action evaluates a whole trajectory
instead of a state at one instant.

Under **Hamilton's principle**, the true conservative motion makes the
action stationary among paths with fixed endpoints:

(chapter02-eq-hamilton)=
$$
\delta S = 0
\qquad \text{for every variation } \delta q(t)
\text{ with } \delta q(t_0) = \delta q(t_1) = 0 .
$$

A **variation** $\delta q(t)$ is a small smooth change of the path that
vanishes at both ends, and $\delta S$ is the resulting first-order change
in $S[q]$. Just as a ball rests at a stationary point $\delta V = 0$ of
potential energy, a conservative system moves along a stationary path
$\delta S = 0$ of the action. A stationary path is **NOT** necessarily a
minimum; the traditional phrase "principle of least action" holds only
for sufficiently short intervals. Discretizing $S$ into a sum $S_d$ and
enforcing $\delta S_d = 0$ preserves this variational structure in
discrete time. Below, we first prove that [](#chapter02-eq-hamilton)
matches d'Alembert's principle and confirm its flatness numerically, then
discretize [](#chapter02-eq-action) to derive semi-implicit Euler
directly. Readers who already know why [](#chapter02-eq-hamilton)
matches d'Alembert's principle can skip to the next subsection on
building an integrator.

### Equivalence with d'Alembert's principle

To verify that [](#chapter02-eq-hamilton) recovers the conservative
motion of [Chapter 1](chapter01.md), we express $\delta S$ as the time
integral of d'Alembert's expression:

(chapter02-eq-delta-s)=
$$
\delta S
 = \int_{t_0}^{t_1} \sum_i \big( m_i \dot{x}_i \cdot \delta \dot{x}_i
   - \nabla_i V \cdot \delta x_i \big)\, dt
 = \int_{t_0}^{t_1} \sum_i \big( F_i^{\mathrm{c}} - m_i \ddot{x}_i \big)
   \cdot \delta x_i\, dt .
$$

Expanding $S[x + \delta x] = \int_{t_0}^{t_1} \big(\sum_i \tfrac{1}{2} m_i
\lVert \dot{x}_i + \delta \dot{x}_i \rVert^2 - V(x + \delta x)\big)\, dt$
to first order in the allowed variation $\delta x_i$ gives the first
integral. Integrating the kinetic term by parts yields $m_i \dot{x}_i \cdot
\delta \dot{x}_i = \frac{d}{dt}(m_i \dot{x}_i \cdot \delta x_i) - m_i
\ddot{x}_i \cdot \delta x_i$. The boundary term $[\sum_i m_i \dot{x}_i
\cdot \delta x_i]_{t_0}^{t_1}$ vanishes because $\delta x_i(t_0) = \delta
x_i(t_1) = 0$, and substituting $F_i^{\mathrm{c}} = -\nabla_i V$ gives the
second integral.

Because the integrand of [](#chapter02-eq-delta-s) is d'Alembert's
expression, Hamilton's principle matches Newton's law with ideal
constraints at every instant. If $\sum_i (F_i^{\mathrm{c}} - m_i
\ddot{x}_i) \cdot \delta x_i = 0$ at every time for every allowed
$\delta x_i$, then $\delta S = 0$. Conversely, if that sum were nonzero
for some allowed displacement at some time, concentrating the variation
around that instant would make $\delta S$ nonzero. Hamilton's principle
requires only that the projection onto allowed displacements vanish,
leaving $F_i^{\mathrm{c}} - m_i \ddot{x}_i = -N_i$ free to balance the
ideal constraint forces.

Computing the action of varied pendulum trajectories confirms this
first-order flatness directly ([](#fig-stationary-action)). For the
pendulum released from 1 radian over $[0, 1]$ seconds, adding a bump
$\varepsilon \sin(\pi t)$ to the true trajectory changes the action from
9.959 by 0.003 at $\varepsilon = 0.1$ and by 0.00003 at $\varepsilon =
0.01$. Shrinking $\varepsilon$ by ten shrinks the change in action by a
hundred, showing that the linear term $\delta S$ vanishes; the companion
notebook [chapter01_examples.ipynb](chapter01_examples.ipynb) asserts
these numbers.

:::{figure} figures/StationaryAction.svg
:label: fig-stationary-action
:alt: Left: the true motion of a pendulum over one second as a solid curve, with four dashed varied paths that share its two ends. Right: the action of each path plotted against the size of the variation, a curve whose lowest point, at zero, is flat.

Varying the pendulum path between fixed endpoints changes the action only
at second order, so the curve of $S$ against perturbation size $\varepsilon$
is flat at the true trajectory.
:::

### From the action to an integrator

We now derive the semi-implicit Euler update
[](#chapter01-eq-semi-implicit-euler) directly from
[](#chapter02-eq-hamilton) without guessing from the ODE. Instead of
replacing derivatives in Lagrange's equations by finite differences, a
variational integrator replaces the action integral
[](#chapter02-eq-action) by a finite sum $S_d$ over discrete
configurations and sets every interior partial derivative to zero.

Approximating the pendulum's action integral over discrete time steps $h$
gives the discrete action sum $S_d$:

(chapter02-eq-discrete-action)=
$$
S \approx S_d = \sum_{k=0}^{N-1} h \left[ \tfrac{1}{2} m \ell^2
 \left( \frac{\theta_{k+1} - \theta_k}{h} \right)^2
 + m g \ell \cos\theta_k \right] .
$$

A sequence of angles $\theta_0, \dots, \theta_N$ replaces the continuous
path, and each term evaluates $h L$ with the angle at the start of the step
and the velocity replaced by $\omega_{k+1} = (\theta_{k+1} - \theta_k) /
h$.

Making [](#chapter02-eq-discrete-action) stationary with respect to every
interior angle $\theta_k$ delivers the semi-implicit Euler update:

(chapter02-eq-discrete-stationary)=
$$
\frac{\partial S_d}{\partial \theta_k}
 = m \ell^2 \big( \omega_k - \omega_{k+1} \big) - h\, m g \ell \sin\theta_k
 = 0, \qquad k = 1, \dots, N - 1 .
$$

Each interior angle $\theta_k$ appears in two consecutive terms of
[](#chapter02-eq-discrete-action), while the endpoints $\theta_0$ and
$\theta_N$ stay fixed. Solving [](#chapter02-eq-discrete-stationary) for
$\omega_{k+1}$ gives $\omega_{k+1} = \omega_k - h\, (g/\ell) \sin\theta_k$,
and the definition of $\omega_{k+1}$ gives $\theta_{k+1} = \theta_k + h\,
\omega_{k+1}$. That pair is precisely the semi-implicit Euler method
[](#chapter01-eq-semi-implicit-euler). Discretizing the action thus derives
the stable update order directly instead of guessing it from the ODE. In
[Chapter 3](chapter03.md), the same construction applies to any Lagrangian
and proves why the energy error stays bounded, and in
[Chapter 5](chapter05.md), other quadrature rules yield other classical
integrators.

Hamilton's principle solves the discretization problem for conservative
systems, yet leaves out non-conservative forces such as motor torques,
damping and friction. Because those forces have no potential energy, they
cannot sit inside $L = T - V$, so Section 2 restores them alongside
$\delta S$.

## 2. The Lagrange-d'Alembert principle

Section 1 derived an energy-respecting integrator from Hamilton's
principle, yet left out non-conservative forces such as motor torques and
damping. Because non-conservative forces have no potential energy $V$,
they cannot enter the Lagrangian $L = T - V$. A robotics simulator
therefore needs a variational principle that handles both conservative
and non-conservative forces in arbitrary coordinates $q$.

We restore non-conservative forces through the **Lagrange-d'Alembert
principle**, adding the virtual work of generalized forces $f$ to
$\delta S$:

(chapter02-eq-principle)=
$$
\delta S[q] + \int_{t_0}^{t_1} f\big(q(t), \dot{q}(t), t\big)
 \cdot \delta q(t)\, dt = 0
\qquad \text{for every variation } \delta q
\text{ with } \delta q(t_0) = \delta q(t_1) = 0 .
$$

Conservative forces enter through $L(q, \dot{q})$ inside $S[q]$, whereas
non-conservative forces enter through the virtual-work integral
$f \cdot \delta q$; when $f = 0$, [](#chapter02-eq-principle) reduces to
Hamilton's principle [](#chapter02-eq-hamilton). Marsden and Ratiu
[\[3\]](#ch02-marsden1999) state the same principle on general
configuration manifolds. Below, we deliver three results: we derive
[](#chapter02-eq-principle) from d'Alembert's principle, vary $S[q]$ in
coordinates $q$ to obtain both the boundary term for Section 3 and the
forced Euler-Lagrange equations, and verify that those equations keep
their form under any coordinate change. Readers who already know how
[](#chapter02-eq-principle) yields the forced Euler-Lagrange equations
can skip to Section 3.

Carrying non-conservative forces through the time integral of
d'Alembert's principle [](#chapter01-eq-dalembert) yields
[](#chapter02-eq-principle) directly. Splitting the applied force in
[](#chapter01-eq-dalembert) as $F_i = F_i^{\mathrm{c}} +
F_i^{\mathrm{nc}}$ turns the conservative and inertial terms into
$\delta S$ as in [](#chapter02-eq-delta-s), while the non-conservative
term stays as an integral of virtual work: $\delta S + \int_{t_0}^{t_1}
\sum_i F_i^{\mathrm{nc}} \cdot \delta x_i\, dt = 0$. Writing
$\delta x_i = \sum_j \frac{\partial x_i}{\partial q^j}\, \delta q^j$
converts $\sum_i F_i^{\mathrm{nc}} \cdot \delta x_i$ into $f \cdot \delta
q$, where $f = (f_1, \dots, f_n)$ is the generalized force vector of
[](#chapter01-eq-split).

To extract equations of motion in coordinates $q$ and expose the endpoint
term needed in Section 3, we vary $S[q]$ directly:

(chapter02-eq-variation)=
$$
\delta S[q]
 = \int_{t_0}^{t_1} \left( \frac{\partial L}{\partial q}
 - \frac{d}{dt} \frac{\partial L}{\partial \dot{q}} \right)
 \cdot \delta q\, dt
 + \left[ \frac{\partial L}{\partial \dot{q}} \cdot \delta q \right]_{t_0}^{t_1} .
$$

Varying $q(t)$ to $q(t) + \delta q(t)$ shifts the velocity to $\dot{q}(t) +
\delta \dot{q}(t)$, so the chain rule gives $\delta L = \frac{\partial
L}{\partial q} \cdot \delta q + \frac{\partial L}{\partial \dot{q}} \cdot
\delta \dot{q}$. Applying the product rule $\frac{\partial L}{\partial
\dot{q}} \cdot \delta \dot{q} = \frac{d}{dt}\big(\frac{\partial L}{\partial
\dot{q}} \cdot \delta q\big) - \frac{d}{dt}\frac{\partial L}{\partial
\dot{q}} \cdot \delta q$ and integrating from $t_0$ to $t_1$ yields
[](#chapter02-eq-variation). This identity holds for any smooth variation
$\delta q(t)$, even when its endpoints move, which is the key to deriving
momentum and Noether's theorem in Section 3.

Fixing the endpoints drops the boundary term in
[](#chapter02-eq-variation) and turns [](#chapter02-eq-principle) into
the forced **Euler-Lagrange equations**:

(chapter02-eq-el)=
$$
\frac{d}{dt} \frac{\partial L}{\partial \dot{q}}
 - \frac{\partial L}{\partial q} = f .
$$

With $\delta q(t_0) = \delta q(t_1) = 0$, substituting
[](#chapter02-eq-variation) into [](#chapter02-eq-principle) leaves
$\int_{t_0}^{t_1} \big(\frac{\partial L}{\partial q} -
\frac{d}{dt}\frac{\partial L}{\partial \dot{q}} + f\big) \cdot \delta q\,
dt = 0$ for every smooth $\delta q$ vanishing at the ends. Because $\delta
q(t)$ can be chosen arbitrarily at every interior instant, the bracket must
vanish identically, giving [](#chapter02-eq-el). These are Lagrange's
equations [](#chapter01-eq-lagrange) in vector notation; the double name
honors Euler, who derived the same stationarity condition for general
integrals $\int L\, dt$, and the word forced marks the right-hand side $f$.

Because action and virtual work are coordinate-independent scalars,
[](#chapter02-eq-el) keeps the same form under any smooth change of
coordinates. Let $q = \varphi(r)$ be any smooth change of coordinates and
let $D\varphi(r)$ denote its Jacobian matrix at $r$, so velocities and
variations transform as $\dot{q} = D\varphi(r)\, \dot{r}$ and $\delta q =
D\varphi(r)\, \delta r$. Defining the transformed Lagrangian
$\tilde{L}(r, \dot{r}) = L\big(\varphi(r), D\varphi(r)\, \dot{r}\big)$
and force $\tilde{f} = D\varphi(r)^\top f$ preserves both the action and
the virtual work $\tilde{f} \cdot \delta r = f \cdot D\varphi(r)\, \delta
r = f \cdot \delta q$. Hence [](#chapter02-eq-principle) holds in $r$ if
and only if it holds in $q$, and $r(t)$ satisfies [](#chapter02-eq-el)
with $\tilde{L}$ and $\tilde{f}$ [\[4\]](#ch02-goldstein2002). A
simulator can therefore accept any Lagrangian without knowing what its
coordinates represent.

Equation [](#chapter02-eq-principle) establishes the forced variational
principle for Part I, yet we still must derive momentum and energy
conservation from it. In [Chapter 3](chapter03.md), replacing the action
integral by a sum and the virtual-work integral by a discrete force
pairing turns [](#chapter02-eq-principle) into the discrete variational
principle. First, Section 3 uses the boundary term of
[](#chapter02-eq-variation) to derive momentum and energy balance by
steps that the discrete action can repeat.

## 3. Conservation of momentum and energy

Section 2 derived the forced Euler-Lagrange equations by fixing the
endpoints of [](#chapter02-eq-variation), leaving its boundary term
unused. Explicit Euler violated energy conservation by injecting energy
into a free pendulum, and a floating robot that drifts or spins in empty
space violates momentum conservation. To see how variational integrators
prevent both errors in arbitrary coordinates, we must derive both
conservation laws directly from [](#chapter02-eq-variation) and its
boundary term.

A physical simulator must respect two conservation laws, both of which
follow from [](#chapter02-eq-variation) and its boundary term:

| Quantity | Changes by | Conserved when |
|---|---|---|
| Momentum along a symmetry | work of non-conservative forces along that symmetry | the Lagrangian is invariant and those forces do zero work |
| Mechanical energy | power of non-conservative forces | the Lagrangian has no explicit time dependence and $f = 0$ |

Below, we deliver these two laws in three steps: we identify conjugate
momentum as an endpoint derivative of the action, use that boundary term
to prove Noether's momentum balance for any symmetry of $L$, and derive
the energy balance for any time-independent Lagrangian. Readers who
already know conjugate momentum, Noether's theorem and energy balance in
Lagrangian mechanics can skip to Section 4.

### Conjugate momentum and endpoint derivatives

Allowing endpoints to move turns the boundary term of
[](#chapter02-eq-variation) into a velocity-free momentum definition that
[Chapter 3](chapter03.md) reuses. A discrete simulator stores only
configurations $q_k$ and no continuous velocities $\dot{q}_k$, so it
cannot evaluate $m\dot{x}$ directly. Next, we identify
$\frac{\partial L}{\partial \dot{q}}$ as the conjugate momentum $p$ and
show that it equals the endpoint derivatives $\partial S / \partial q_1$
and $-\partial S / \partial q_0$ of the action.

Along a conservative solution, the interior integral of
[](#chapter02-eq-variation) vanishes and leaves only the boundary term:

(chapter02-eq-boundary)=
$$
\delta S = \left[ \frac{\partial L}{\partial \dot{q}}
 \cdot \delta q \right]_{t_0}^{t_1} .
$$

With $f = 0$, the Euler-Lagrange equations [](#chapter02-eq-el) make the
integrand of [](#chapter02-eq-variation) identically zero. What remains is
the boundary pairing of $\frac{\partial L}{\partial \dot{q}}$ with
$\delta q$ at $t_0$ and $t_1$.

The derivative $\frac{\partial L}{\partial \dot{q}}$ appearing in that
boundary term defines the **conjugate momentum** $p$:

(chapter02-eq-momentum)=
$$
p = \frac{\partial L}{\partial \dot{q}}(q, \dot{q}) .
$$

In Cartesian coordinates with $L = \tfrac{1}{2} m \lVert \dot{x} \rVert^2 -
V(x)$, this formula gives the linear momentum $p = m \dot{x}$. For the
pendulum, $L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$
gives the angular momentum $p = m \ell^2 \dot{\theta}$ about the pivot. For
a robot arm with $T = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q}$, it gives
$p = M(q)\, \dot{q}$.

Viewed as a function of endpoint configurations, the action of a
conservative solution has partial derivatives equal to the endpoint
momenta:

(chapter02-eq-endpoints)=
$$
\frac{\partial S}{\partial q_1} = p(t_1), \qquad
\frac{\partial S}{\partial q_0} = -p(t_0) .
$$

For a sufficiently short time interval $[t_0, t_1]$, a unique conservative
solution connects $q_0 = q(t_0)$ to $q_1 = q(t_1)$, so evaluating $S[q]$ on
that solution defines a function $S(q_0, q_1)$. Perturbing the endpoints by
$\delta q_0$ and $\delta q_1$ shifts the trajectory to a neighbouring
solution, and [](#chapter02-eq-boundary) becomes $\delta S = p(t_1) \cdot
\delta q_1 - p(t_0) \cdot \delta q_0$, whose coefficients are
[](#chapter02-eq-endpoints). For a free particle of mass $m$ moving at
constant velocity $v = (x_1 - x_0)/(t_1 - t_0)$, the action is $S(x_0, x_1)
= \tfrac{1}{2} m (x_1 - x_0)^2 / (t_1 - t_0)$, and differentiating gives
$\partial S/\partial x_1 = m v$ and $\partial S/\partial x_0 = -m v$.
Because a discrete path stores only configurations $q_k$ and no velocities,
the discrete theory in [Chapter 3](chapter03.md) defines discrete momentum
by taking the exact same endpoint derivatives of the discrete Lagrangian
$L_d(q_k, q_{k+1})$.

Rewriting [](#chapter02-eq-el) in terms of conjugate momentum separates
physical forces from coordinate curvature:

(chapter02-eq-pdot)=
$$
\dot{p} = \frac{\partial L}{\partial q} + f
 = -\frac{\partial V}{\partial q} + \frac{\partial T}{\partial q} + f .
$$

In Cartesian coordinates, $T$ depends only on velocity, so $\frac{\partial
T}{\partial q} = 0$ and [](#chapter02-eq-pdot) reduces to $\dot{p} =
-\nabla V + f$. In curved coordinates, the coordinate basis vectors turn as
the body moves, producing the extra term $\frac{\partial T}{\partial q}$;
in polar coordinates, $T = \tfrac{1}{2} m (\dot{r}^2 + r^2 \dot{\theta}^2)$
yields the radial centrifugal term $\frac{\partial T}{\partial r} = m r
\dot{\theta}^2$. Although individual components of $p$ depend on the
coordinates, the pairing $p \cdot \delta q$ is coordinate-invariant: under
$q = \varphi(r)$, the chain rule gives $\tilde{p} = \frac{\partial
\tilde{L}}{\partial \dot{r}} = D\varphi(r)^\top p$, so $\tilde{p} \cdot
\delta r = p \cdot D\varphi(r)\, \delta r = p \cdot \delta q$.

### Momentum balance and Noether's theorem

The preceding subsection defined conjugate momentum $p$, yet individual
components $p_j$ are not conserved when forces couple coordinates or
coordinates curve. To identify which momentum combinations stay conserved
in arbitrary coordinates—and how non-conservative forces change them—we
turn to Noether's theorem, which links every continuous symmetry of
$L$ to a momentum balance through the boundary term of
[](#chapter02-eq-variation).

A **symmetry** is a smooth family of maps $\Phi_s$ with infinitesimal
**generator** $\xi(q)$ that leaves the Lagrangian $L$ unchanged:

(chapter02-eq-symmetry)=
$$
L\big(\Phi_s(q), D\Phi_s(q)\, \dot{q}\big) = L(q, \dot{q})
\qquad \text{for all } s \in \mathbb{R} .
$$

Here $s$ parametrizes the transformation with $\Phi_0(q) = q$,
$D\Phi_s(q)\, \dot{q}$ is the transformed velocity, and the generator
$\xi(q) = \left.\frac{d}{ds} \Phi_s(q)\right|_{s=0}$ records the
infinitesimal displacement of each coordinate per unit of $s$. The
simplest symmetry is a coordinate $q^j$ absent from $L$
($\frac{\partial L}{\partial q^j} = 0$), where $\Phi_s$ shifts
$q^j \mapsto q^j + s$ and $\xi$ is the $j$-th unit vector; for a thrown
ball with $L = \tfrac{1}{2} m (\dot{x}^2 + \dot{z}^2) - m g z$,
horizontal translation is a symmetry and vertical translation is not.
Symmetries can also move several coordinates together. Two bodies on ice
interacting through a potential $V(x_1 - x_2)$ that depends only on their
separation have $L = \tfrac{1}{2} m_1 \dot{x}_1^2 + \tfrac{1}{2} m_2
\dot{x}_2^2 - V(x_1 - x_2)$, which is invariant under the joint shift
$\Phi_s(x_1, x_2) = (x_1 + s, x_2 + s)$ with generator $\xi = (1, 1)$
([](#fig-momentum-exchange)). Similarly, a particle in the plane under a
central potential $V(x^2 + y^2)$ is invariant under rotations about the
origin, whose generator is $\xi(x, y) = (-y, x)$.

:::{figure} figures/MomentumExchange.svg
:label: fig-momentum-exchange
:alt: Three drawings of a body of 60 kilograms and a body of 20 kilograms on ice. Before, both are at rest. During the push, equal and opposite forces act on them. After, the heavy body moves left at 1 metre per second and the light body moves right at 3 metres per second, so their momenta are equal and opposite.

When two isolated bodies interact through a potential depending only on
their relative position, translation symmetry keeps their total momentum
$p_1 + p_2$ constant.
:::

Varying a solution along the symmetry generator $\xi(q)$ delivers the
integral form of **Noether's theorem** from the boundary term of
[](#chapter02-eq-variation):

(chapter02-eq-noether-int)=
$$
p(t_1) \cdot \xi\big(q(t_1)\big) - p(t_0) \cdot \xi\big(q(t_0)\big)
 = \int_{t_0}^{t_1} f \cdot \xi(q)\, dt .
$$

Because [](#chapter02-eq-symmetry) keeps $L$ constant along the family of
paths $\Phi_s(q(t))$, the action $S[\Phi_s(q)]$ does not depend on $s$, so
its first-order change $\delta S$ is zero for $\delta q(t) = \xi(q(t))$.
Substituting $\frac{\partial L}{\partial q} - \dot{p} = -f$ from
[](#chapter02-eq-el) into [](#chapter02-eq-variation) therefore gives $0 =
-\int_{t_0}^{t_1} f \cdot \xi(q)\, dt + [p \cdot \xi(q)]_{t_0}^{t_1}$,
which rearranges immediately into [](#chapter02-eq-noether-int). The
endpoints of $\delta q = \xi(q)$ do **NOT** vanish; that nonzero boundary
term is what produces the momentum balance.

Differentiating [](#chapter02-eq-noether-int) with respect to the end
time $t_1$ yields the instantaneous momentum balance:

(chapter02-eq-noether)=
$$
\frac{d}{dt} \big( p \cdot \xi(q) \big) = f \cdot \xi(q) .
$$

The scalar $p \cdot \xi(q)$ is the momentum along the symmetry: $p_1 + p_2$
for the two bodies on ice, $m (x \dot{y} - y \dot{x})$ for planar
rotations, and $p_j$ when $\partial L/\partial q^j = 0$. Whenever no
non-conservative force does work along the symmetry ($f \cdot \xi = 0$),
that momentum is conserved. A robot floating in space has a Lagrangian
invariant under all rigid translations and rotations, and its internal
joint motors do zero work on rigid motions of the whole robot, so both
linear and angular momentum stay constant. By contrast, a pendulum's
Lagrangian depends on $\theta$ through $\cos\theta$, so it has no
rotational symmetry and does not conserve angular momentum. In
[Chapter 3](chapter03.md), repeating this boundary-term derivation on a
discrete action proves the exact discrete counterpart of
[](#chapter02-eq-noether-int) at any time step $h$.

### Energy balance

Noether's theorem derived momentum balance from spatial symmetries, yet a
simulator also needs an energy balance valid for any time-independent
Lagrangian $L(q, \dot{q})$. For a natural system $L = T - V$ whose
kinetic energy $T = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q}$ is
quadratic in $\dot{q}$, the conjugate momentum is $p = M(q)\, \dot{q}$, so
$p \cdot \dot{q} - L = 2T - (T - V) = T + V$. Using
$E = p \cdot \dot{q} - L$, we extend energy balance to any
time-independent Lagrangian in arbitrary coordinates and show that $E$
changes only by the power of non-conservative forces.

Along any solution of [](#chapter02-eq-el), the mechanical energy $E$
changes solely by the power of non-conservative forces:

(chapter02-eq-energy)=
$$
E = p \cdot \dot{q} - L, \qquad \frac{dE}{dt} = f \cdot \dot{q} .
$$

Differentiating $E$ in time gives $\frac{dE}{dt} = \dot{p} \cdot \dot{q} +
p \cdot \ddot{q} - \frac{\partial L}{\partial q} \cdot \dot{q} -
\frac{\partial L}{\partial \dot{q}} \cdot \ddot{q}$. The second and fourth
terms cancel by [](#chapter02-eq-momentum), and substituting $\dot{p} -
\frac{\partial L}{\partial q} = f$ from [](#chapter02-eq-el) leaves
$f \cdot \dot{q}$. When $f = 0$, conservative forces only transfer energy
between $T$ and $V$ and total energy stays constant; motors add energy when
$f \cdot \dot{q} > 0$, while friction and damping remove it when $f \cdot
\dot{q} < 0$. A proof in the dropdown derives [](#chapter02-eq-energy)
directly from time-shift symmetry of the action.

:::{dropdown} Energy balance from time-shift symmetry of the action
When $L(q, \dot{q})$ does not depend explicitly on $t$, shifting a
trajectory $q(t)$ forward in time by a small constant $\varepsilon$ shifts
both the path and the integration interval:

$$
\int_{t_0}^{t_1} L\big(q(t + \varepsilon), \dot{q}(t + \varepsilon)\big)\, dt
 = \int_{t_0 + \varepsilon}^{t_1 + \varepsilon}
   L\big(q(u), \dot{q}(u)\big)\, du .
$$

Differentiating the right-hand side at $\varepsilon = 0$ gives
$[L]_{t_0}^{t_1}$. Differentiating the left-hand side uses the variation
$\delta q = \dot{q}$ in [](#chapter02-eq-variation), which along a solution
of [](#chapter02-eq-el) equals $-\int_{t_0}^{t_1} f \cdot \dot{q}\, dt +
[p \cdot \dot{q}]_{t_0}^{t_1}$. Equating the two derivatives yields

$$
\big[ p \cdot \dot{q} - L \big]_{t_0}^{t_1}
 = \int_{t_0}^{t_1} f \cdot \dot{q}\, dt ,
$$

and differentiating with respect to $t_1$ recovers
[](#chapter02-eq-energy).
:::

## 4. Summary

Three things carry forward from this chapter.

- The Lagrange-d'Alembert principle [](#chapter02-eq-principle) defines the
  motion from a Lagrangian $L = T - V$ and a non-conservative generalized
  force $f$ in any coordinates, and is equivalent to the forced
  Euler-Lagrange equations [](#chapter02-eq-el).
- Along a conservative solution, the conjugate momentum $p =
  \frac{\partial L}{\partial \dot{q}}$ ([](#chapter02-eq-momentum)) equals
  the derivative of the action with respect to its endpoints
  ([](#chapter02-eq-endpoints)).
- A symmetry of $L$ with generator $\xi$ yields Noether's momentum balance
  $\frac{d}{dt}(p \cdot \xi) = f \cdot \xi$ ([](#chapter02-eq-noether)),
  and time-independence yields the energy balance $\frac{dE}{dt} = f \cdot
  \dot{q}$ ([](#chapter02-eq-energy)).

**Where this leads.** In [Chapter 3](chapter03.md), replacing the action
integral by a sum produces the discrete counterpart of every result in this
chapter. In [Chapter 4](chapter04.md), taking the small-step limit $h \to
0$ recovers Newton's second law, the manipulator equation and the
elimination of ideal constraint forces from the discrete equations, and in
[Chapter 5](chapter05.md), quadrature rules for $L_d$ produce classical
symplectic integrators.

(chapter02-references)=
## 5. References

(ch02-marsden2001)=
\[1\] J. E. Marsden and M. West,
["Discrete mechanics and variational
integrators"](https://doi.org/10.1017/S096249290100006X), *Acta Numerica*,
10:357–514, 2001. Derives variational integrators and discrete conservation
laws by discretizing Hamilton's principle directly.

(ch02-lanczos1970)=
\[2\] C. Lanczos, *The Variational Principles of Mechanics*, 4th ed.,
University of Toronto Press, 1970. The principles of virtual work,
d'Alembert, Lagrange and Hamilton, with their history.

(ch02-marsden1999)=
\[3\] J. E. Marsden and T. S. Ratiu,
[*Introduction to Mechanics and Symmetry*](https://doi.org/10.1007/978-0-387-21792-5),
2nd ed., Springer, 1999. Variational principles, momentum and symmetry on
configuration manifolds.

(ch02-goldstein2002)=
\[4\] H. Goldstein, C. Poole, and J. Safko, *Classical Mechanics*, 3rd ed.,
Addison-Wesley, 2002. Derivation of the Euler-Lagrange equations and their
invariance under changes of coordinates.

---

Previous: [Chapter 1: Newton's second law and Lagrange's equations](chapter01.md).
Next: [Chapter 3: The discrete variational principle](chapter03.md).
