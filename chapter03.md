---
numbering:
  enumerator: 3.%s
---
# Chapter 3: The discrete variational principle

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulator must advance a mechanical system over millions of time steps
without creating energy or momentum. Standard numerical methods replace
the time derivatives in the Euler-Lagrange equations with finite
differences, which breaks the variational structure that guarantees those
conservation laws.

This chapter discretizes the Lagrange-d'Alembert principle of
[Chapter 1](chapter01.md) instead of its equations of motion. It defines
the discrete action and discrete forces, derives the forced discrete
Euler-Lagrange equations and their position-momentum update, and
establishes the discrete Noether theorem, symplecticity, bounded long-time
energy error, and order of accuracy. The chapter assumes Chapter 1. Its
result is [](#chapter00-eq-step) without the constraint and contact terms
that Parts III and IV add.

## 1. The discrete Lagrange-d'Alembert principle

Chapter 1 selected physical motion through a continuous action integral
over smooth paths, which a digital computer cannot evaluate directly. In
this section, we replace smooth paths with finite sequences of
configurations, approximate one step of action and virtual work, and state
the discrete variational principle that governs a time-stepping simulator.

The **discrete Lagrange-d'Alembert principle** selects the discrete paths
that a simulator computes:

(chapter04-eq-principle)=
$$
\delta \sum_{k=0}^{N-1} L_d(q_k, q_{k+1})
 + \sum_{k=0}^{N-1} \Big( f_d^-(q_k, q_{k+1}) \cdot \delta q_k
 + f_d^+(q_k, q_{k+1}) \cdot \delta q_{k+1} \Big) = 0 .
$$

Here $q_0, \dots, q_N$ are configurations at times $t_k = kh$, $L_d$
approximates the action over one step, and $f_d^-, f_d^+$ approximate the
virtual work of applied forces over one step. The equation must hold for
all variations $\delta q_1, \dots, \delta q_{N-1}$ of the interior
configurations with fixed endpoints $\delta q_0 = \delta q_N = 0$. Any
method derived from [](#chapter04-eq-principle) is a **variational
integrator** [\[1\]](#ch03-marsden2001). Readers who already know how each
term approximates its continuous counterpart can jump to Section 2.

A **discrete path** replaces the continuous path of Chapter 1 with a
finite sequence of configurations $q_0, q_1, \dots, q_N$ in
$\mathbb{R}^n$. Each entry $q_k$ approximates the configuration at time
$t_k = kh$ for a fixed time step $h$. A discrete path carries no
velocities: two consecutive configurations $(q_k, q_{k+1})$ encode the
same information that a position and a velocity carry in the continuous
theory.

A **discrete Lagrangian** approximates the action integral over a single
time step:

(chapter04-eq-ld)=
$$
L_d(q_k, q_{k+1}) \approx \int_{t_k}^{t_{k+1}} L\big(q(t), \dot{q}(t)\big)\, dt .
$$

The scalar function $L_d$ takes two consecutive configurations and depends
implicitly on the time step $h$. Its gradients with respect to the first
and second arguments are $D_1 L_d$ and $D_2 L_d$. Summing $L_d$ over all
steps gives the **discrete action** $S_d = \sum_{k=0}^{N-1} L_d(q_k,
q_{k+1})$. [Chapter 5](chapter05.md) constructs concrete discrete
Lagrangians from quadrature rules; this chapter requires only that $L_d$
be smooth.

Two **discrete forces** approximate the virtual work of applied forces
over one time step:

(chapter04-eq-fd)=
$$
f_d^-(q_k, q_{k+1}) \cdot \delta q_k + f_d^+(q_k, q_{k+1}) \cdot \delta q_{k+1}
\approx \int_{t_k}^{t_{k+1}} f \cdot \delta q\, dt .
$$

The left discrete force $f_d^-$ multiplies the variation at the start of
the step, and the right discrete force $f_d^+$ multiplies the variation at
the end. Both carry units of force times time (impulse) and may depend on
a control input $u_k$ held constant over the step.

## 2. Discrete Euler-Lagrange equations and discrete momentum

The discrete principle [](#chapter04-eq-principle) constrains an entire
path at once rather than advancing one step at a time. This section
collects the variation at each interior configuration to derive a two-step
update, then introduces discrete momentum to rewrite that update as a
one-step map on states.

Requiring [](#chapter04-eq-principle) to hold for every interior variation
yields the **forced discrete Euler-Lagrange equations**:

(chapter04-eq-del)=
$$
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1})
 + f_d^+(q_{k-1}, q_k) + f_d^-(q_k, q_{k+1}) = 0, \qquad k = 1, \dots, N-1 .
$$

The sum $f_d^+(q_{k-1}, q_k) + f_d^-(q_k, q_{k+1})$ is the discrete force
$f_k$ of [](#chapter00-eq-step). Readers who accept this stationarity
condition and its position-momentum form [](#chapter04-eq-pm) can proceed
to Section 3.

Rearranging a finite sum replaces the integration by parts of Chapter 1.
Each interior configuration $q_k$ appears in two terms of the discrete
action, $L_d(q_{k-1}, q_k)$ and $L_d(q_k, q_{k+1})$, and in the two
matching virtual-work terms. Expanding the variation in
[](#chapter04-eq-principle) and grouping all terms that multiply
$\delta q_k$ produces the left-hand side of [](#chapter04-eq-del). Because
the interior variations $\delta q_1, \dots, \delta q_{N-1}$ are arbitrary
and independent, each coefficient must vanish separately.

Equation [](#chapter04-eq-del) defines a two-step update when the discrete
Lagrangian is regular. Given $q_{k-1}$ and $q_k$, it forms a system of $n$
nonlinear equations for the $n$ unknowns $q_{k+1}$. By the implicit
function theorem, a unique local solution exists near $q_k$ whenever the
mixed second-derivative matrix $D_1 D_2 L_d(q_k, q_{k+1})$ is invertible.
A discrete Lagrangian with an invertible $D_1 D_2 L_d$ is **regular**; the
quadrature-based discrete Lagrangians of [Chapter 5](chapter05.md) are
regular for small $h$ whenever the mass matrix is invertible.

A two-step update cannot start directly from continuous initial
conditions, because a physical problem specifies $(q_0, \dot{q}_0)$ rather
than $(q_0, q_1)$. Defining the **discrete momentum** $p_k$ splits
[](#chapter04-eq-del) into two single-step equations called the
**position-momentum form**:

(chapter04-eq-pm)=
$$
\begin{aligned}
p_k &= -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \\
p_{k+1} &= D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
\end{aligned}
$$

The two lines match the momentum arriving at $q_k$ with the momentum
leaving it. Shifting the second line back by one step defines $p_k$ from
the step ending at $q_k$, while the first line defines $p_k$ from the step
starting at $q_k$. Equation [](#chapter04-eq-del) states that those two
definitions agree. Without forces, [](#chapter04-eq-pm) is the discrete
counterpart of the endpoint momentum formula [](#chapter02-eq-endpoints).

The position-momentum form advances a state $(q_k, p_k)$ to
$(q_{k+1}, p_{k+1})$ in two stages. First, the simulator solves the first
line of [](#chapter04-eq-pm) for $q_{k+1}$ using Newton's method. Second,
it evaluates the second line explicitly to obtain $p_{k+1}$. A simulation
begins from $q_0$ and the initial conjugate momentum $p_0 =
\frac{\partial L}{\partial \dot{q}}(q_0, \dot{q}_0)$ prescribed by the
continuous problem.

:::{dropdown} Example: semi-implicit Euler for a pendulum from [](#chapter04-eq-del)
For a pendulum, evaluating $L$ with the angle at the start of the step and the
velocity replaced by $\omega_{k+1} = (\theta_{k+1} - \theta_k) / h$ gives the
discrete action

$$
S_d = \sum_{k=0}^{N-1} h \left[ \tfrac{1}{2} m \ell^2
 \left( \frac{\theta_{k+1} - \theta_k}{h} \right)^2
 + m g \ell \cos\theta_k \right] .
$$

Setting $\partial S_d / \partial \theta_k = 0$ for each interior angle
$\theta_k$ yields

$$
m \ell^2 \big( \omega_k - \omega_{k+1} \big) - h\, m g \ell \sin\theta_k = 0,
\qquad k = 1, \dots, N - 1 .
$$

Solving for $\omega_{k+1}$ gives
$\omega_{k+1} = \omega_k - h\, (g/\ell) \sin\theta_k$, and the definition of
$\omega_{k+1}$ gives $\theta_{k+1} = \theta_k + h\, \omega_{k+1}$, which is
semi-implicit Euler [](#chapter01-eq-semi-implicit-euler). The rod constraint
force never appears, and [Chapter 5](chapter05.md) recovers other classical
integrators from other quadrature rules.
:::

## 3. Conservation laws, symplecticity, and accuracy

The position-momentum update [](#chapter04-eq-pm) advances a state, yet we
must still verify that it prevents momentum and energy drift. The rest of
this chapter establishes four structural properties of every variational
integrator: exact discrete momentum conservation under symmetries,
preservation of the symplectic form, bounded long-time energy error, and
an accuracy order controlled solely by $L_d$.

### 3.1 Discrete Noether's theorem

A simulator must preserve the conserved momenta that continuous symmetries
produce in Chapter 1 without numerical drift. Here we show that any
symmetry of the discrete Lagrangian controls the change of the
corresponding discrete momentum over every single time step.

A symmetry of $L_d$ yields the **discrete Noether theorem** with forces:

(chapter04-eq-noether)=
$$
p_{k+1} \cdot \xi(q_{k+1}) - p_k \cdot \xi(q_k)
 = f_d^-(q_k, q_{k+1}) \cdot \xi(q_k) + f_d^+(q_k, q_{k+1}) \cdot \xi(q_{k+1}) .
$$

Here $\Phi_s$ is a smooth family of maps satisfying
$L_d\big(\Phi_s(q_k), \Phi_s(q_{k+1})\big) = L_d(q_k, q_{k+1})$, and
$\xi(q) = \left.\frac{d}{ds}\right|_{s=0} \Phi_s(q)$ is its generator, as
in [](#chapter02-eq-noether). Without forces, $p_k \cdot \xi(q_k)$ stays
constant at every step to the accuracy of the nonlinear solve. The
conservation is exact for every time step $h$; it is **NOT** an
approximation of order $h$. A discrete Lagrangian inherits a symmetry of
$L$ whenever its quadrature rule commutes with $\Phi_s$, which holds for
all affine symmetries under the rules of [Chapter 5](chapter05.md).

:::{dropdown} Proof of the discrete Noether theorem with forces
Differentiate the symmetry condition with respect to $s$ at $s = 0$:

$$
D_1 L_d(q_k, q_{k+1}) \cdot \xi(q_k)
 + D_2 L_d(q_k, q_{k+1}) \cdot \xi(q_{k+1}) = 0 .
$$

Substitute $D_1 L_d = -p_k - f_d^-$ and $D_2 L_d = p_{k+1} - f_d^+$ from
[](#chapter04-eq-pm) and rearrange to obtain [](#chapter04-eq-noether).
:::

On the floating robot of [Chapter 2](chapter02.md), a translation-invariant
$L_d$ eliminates the center-of-mass drift entirely. Replacing each link's
velocity by its position change over the step divided by $h$ leaves $L_d$
unchanged under rigid shifts of the whole robot, so [](#chapter04-eq-noether)
conserves total linear momentum at every step. At $h = 0.01\text{ s}$, where
MuJoCo's Euler integrator let the center of mass drift 7.4 cm, this variational
integrator holds it within $10^{-9}\text{ m}$, the accuracy of floating-point
arithmetic and of the nonlinear solve (verified in
[chapter02_examples.ipynb](chapter02_examples.ipynb)).

### 3.2 Symplecticity and bounded energy

Discrete Noether's theorem does not conserve energy directly because a
fixed time step breaks continuous time-translation symmetry. To explain
why variational integrators still avoid secular energy drift, this
subsection shows that every unforced variational step preserves the
symplectic form in phase space.

Without forces, the step [](#chapter04-eq-pm) preserves the **symplectic
form**:

(chapter04-eq-symplectic)=
$$
A^\top \Omega A = \Omega, \qquad
\Omega = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix} .
$$

Here $A$ is the $2n \times 2n$ Jacobian of the step map $(q_k, p_k)
\mapsto (q_{k+1}, p_{k+1})$, and $I$ is the $n \times n$ identity matrix.
A map satisfying [](#chapter04-eq-symplectic) is **symplectic**. The
matrix $\Omega$ defines the bilinear pairing $\omega(a, b) = a^\top
\Omega\, b$ of two state perturbations $a$ and $b$. For $n = 1$,
$\omega(a, b)$ is the oriented area of the parallelogram spanned by $a$
and $b$, so [](#chapter04-eq-symplectic) reduces to $\det A = 1$: the step
preserves area in the $(q, p)$ plane. For any $n$, $\det A = 1$, so the
step preserves phase-space volume. Both the exact flow of the unforced
Euler-Lagrange equations and the discrete step are symplectic because each
is generated by a scalar function: the action for the continuous flow, and
$L_d$ for the discrete step.

:::{dropdown} Proof that the step is symplectic
Let $a = D_1 D_1 L_d$, $b = D_1 D_2 L_d$ and $c = D_2 D_2 L_d$ denote the
blocks of second derivatives of $L_d(q_k, q_{k+1})$. The blocks $a$ and $c$
are symmetric. Perturb the step by $(\delta q_k, \delta q_{k+1})$. Equations
[](#chapter04-eq-pm) without forces give the perturbations of the momenta:

$$
\delta p_k = -a\, \delta q_k - b\, \delta q_{k+1}, \qquad
\delta p_{k+1} = b^\top \delta q_k + c\, \delta q_{k+1} .
$$

Take a second perturbation, marked by a prime. The symplectic form of the
two perturbations at the end of the step is

$$
\delta q_{k+1} \cdot \delta p_{k+1}' - \delta p_{k+1} \cdot \delta q_{k+1}'
 = \delta q_{k+1}^\top b^\top \delta q_k' - \delta q_k^\top b\, \delta q_{k+1}' ,
$$

because the terms with $c$ cancel by symmetry. At the start of the step,

$$
\delta q_k \cdot \delta p_k' - \delta p_k \cdot \delta q_k'
 = -\delta q_k^\top b\, \delta q_{k+1}' + \delta q_{k+1}^\top b^\top \delta q_k' ,
$$

because the terms with $a$ cancel. The two values are equal, which is
[](#chapter04-eq-symplectic).
:::

A symplectic step keeps the energy error bounded over exponentially long
simulations. The step does **NOT** conserve the continuous energy
[](#chapter02-eq-energy) exactly. Backward error analysis shows that a
symplectic integrator of order $r$ follows, up to exponentially small
terms, the exact flow of a modified Hamiltonian system whose energy
differs from $E$ by $O(h^r)$ [\[2\]](#ch03-hairer2006). For an analytic
Lagrangian and a fixed step $h$, the energy error of a bounded trajectory
oscillates with amplitude $O(h^r)$ and exhibits no drift over times that
grow exponentially as $h$ decreases. A non-symplectic method, such as
fourth-order Runge-Kutta, lacks a modified energy and drifts linearly with
the number of steps; [Chapter 7](chapter07.md) measures both behaviours.

### 3.3 Order of accuracy and forced steps

Beyond bounded energy, a simulator needs to know its convergence rate and
how external forces affect conservation. This subsection links the order
of accuracy directly to the accuracy of $L_d$ and states the energy
behaviour of forced steps.

The order of accuracy of a variational integrator equals the order to
which $L_d$ approximates the **exact discrete Lagrangian**. The exact
discrete Lagrangian $L_d^E(q_k, q_{k+1})$ is the continuous action
[](#chapter02-eq-action) evaluated along the true solution of the
Euler-Lagrange equations connecting $q_k$ to $q_{k+1}$ in time $h$. By
[](#chapter02-eq-endpoints), the position-momentum form
[](#chapter04-eq-pm) of $L_d^E$ returns the exact momenta, so its discrete
path samples the exact trajectory. If $L_d = L_d^E + O(h^{r+1})$, the step
has order $r$: the state error $(q_k, p_k)$ at a fixed time is $O(h^r)$
[\[1\]](#ch03-marsden2001). [Chapter 27](chapter27.md) gives a proof. One
scalar function therefore determines the accuracy of the entire integrator.

With external forces, the step is no longer symplectic and the energy
tracks the work of the discrete forces. Because the forces enter through
the variational principle [](#chapter04-eq-principle), the discrete
Noether theorem [](#chapter04-eq-noether) still holds exactly. The
continuous energy balance [](#chapter02-eq-energy) holds to the order of
the method, as [Chapter 7](chapter07.md) verifies on a damped pendulum.

## 4. Summary

Three things carry forward from this chapter.

- The discrete Lagrange-d'Alembert principle [](#chapter04-eq-principle)
  defines a simulator from a discrete Lagrangian $L_d(q_k, q_{k+1})$ and two
  discrete forces. It is equivalent to the forced discrete Euler-Lagrange
  equations [](#chapter04-eq-del).
- The position-momentum form [](#chapter04-eq-pm) advances $(q_k, p_k)$ by
  solving $n$ equations for $q_{k+1}$.
- Without forces, the step conserves the momentum of every symmetry of
  $L_d$ exactly, is symplectic, and has the order to which $L_d$
  approximates the exact discrete Lagrangian.

**Where this leads.** [Chapter 4](chapter04.md) recovers the continuous
equations of motion from [](#chapter04-eq-del) in the limit $h \to 0$.
[Chapter 5](chapter05.md) chooses $L_d$ by quadrature and recovers the
symplectic Euler, Störmer-Verlet and implicit midpoint methods.
[Chapter 6](chapter06.md) implements the step.

(chapter04-references)=
## 5. References

(ch03-marsden2001)=
\[1\] J. E. Marsden and M. West,
[Discrete mechanics and variational integrators](https://doi.org/10.1017/S096249290100006X),
*Acta Numerica*, 10:357-514, 2001. The discrete variational principle,
discrete forces, the discrete Noether theorem and the order of variational
integrators.

(ch03-hairer2006)=
\[2\] E. Hairer, C. Lubich, and G. Wanner,
[*Geometric Numerical Integration*](https://doi.org/10.1007/3-540-30666-8),
2nd ed., Springer, 2006. Symplectic integrators and backward error
analysis.

---

Previous: [Chapter 2: Hamilton's principle and the Lagrange-d'Alembert principle](chapter02.md).
Next: [Chapter 4: Newton's law and the Euler-Lagrange equations](chapter04.md).
