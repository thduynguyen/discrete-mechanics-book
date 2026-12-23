---
numbering:
  enumerator: 28.%s
---
# Chapter 28: Impact times as variables of the action

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

The rocking block of [Chapter 23](chapter23.md) comes to rest too early,
because each impact falls between two nodes of its trajectory. With a step of
10 ms, the block swings back to 0.081 rad after the first impact, whereas the
exact tilt is 0.123 rad. A step of 1.25 ms still leaves an error of 4 percent,
because the error only halves with the step. The better integrators of
[Chapter 26](chapter26.md) do not help. The error comes from the time of the
impact, which no node represents.

In this chapter, we let the action vary over the time of an impact. The
variation gives the missing equation, a balance of energy, and with it the law
of elastic impact. We then place a node at the impact, add friction and the
loss of energy from Part IV, and recover order two for the rocking block. We
assume Chapters 2, 14, 18 to 20, 23 and 27. Every number comes from the
companion notebook [chapter28_examples.ipynb](chapter28_examples.ipynb), which
asserts it. Readers who only want the algorithm can go to Section 4 after
[](#chapter28-eq-impact).

## 1. Variation of the time of an impact

Every variation so far kept the times of the nodes fixed. The configurations
$q_k$ varied, and the times $t_k = k h$ did not. An impact has a time of its
own, which depends on the motion. We want the principle to determine this time
and the velocities after the impact.

A variation of the time of an event gives one more equation, the balance of
energy:

(chapter28-eq-energy)=
$$
\frac{\partial S}{\partial t_c} = E(t_c^{+}) - E(t_c^{-}) = 0 .
$$

Here $S$ is the action of a path that passes through the configuration $q_c$
at the time $t_c$, and the superscripts mark the values just before and just
after this time. Below, we derive the equation and combine it with the
condition for the configuration. Readers who know the Hamilton-Jacobi equation
can skip the next paragraph.

The action of a motion between two fixed configurations decreases with the
available time at the rate $E$. Along the motion itself, the action grows at
the rate $L$. This rate consists of $p \cdot \dot{q}$, because the final
configuration moves, and of $\partial S / \partial T$, because the duration
$T$ grows. Hence $\partial S / \partial T = L - p \cdot \dot{q} = -E$. The
event ends one piece of the path and begins another. A later event lengthens
the first piece and shortens the second, which gives [](#chapter28-eq-energy).

At an impact, the configuration may vary only along the surface of contact:

(chapter28-eq-jump)=
$$
\phi(q_c) = 0, \qquad
p^{+} - p^{-} = J(q_c)^\top \lambda, \qquad E^{+} = E^{-} .
$$

The variation at $t_c$ satisfies $J(q_c)\, \eta_c = 0$, since the path has to
touch the floor. The boundary terms of the two pieces leave
$(p^{-} - p^{+}) \cdot \eta_c = 0$ for all these $\eta_c$, so the momentum
jumps by a multiple of the row $J(q_c)$. The factor $\lambda$ is the impulse
of the impact.

These conditions are the law of elastic impact. With $W = J M^{-1} J^\top$ and
the approach velocity $u^{-} = J M^{-1} p^{-}$, the balance of energy reads
$\lambda\, (u^{-} + \tfrac{1}{2} W \lambda) = 0$. The solution $\lambda = 0$
lets the body pass through the floor, which the gap excludes. The other
solution $\lambda = -2 u^{-} / W$ reverses the normal velocity and leaves the
tangential momentum unchanged. This is the coefficient of restitution $e = 1$
of [Chapter 18](chapter18.md) without friction.

The continuous principle thus contains an impact law. The discrete principle
needs a node at the time $t_c$.

## 2. The discrete action with an impact node

The time of an impact lies strictly inside a step in almost every case. The
step has to be divided there, and the lengths of the two parts are unknown. We
want a discrete action in which this division is a variable like any other.

The step that contains the impact is split into two parts of the lengths
$\alpha h$ and $(1 - \alpha) h$:

(chapter28-eq-action)=
$$
S_d = \dots + L_d(q_k, q_c, \alpha h)
 + L_d\big( q_c, q_{k+1}, (1 - \alpha) h \big) + \dots,
\qquad \phi(q_c) = 0 .
$$

Here the length of the step has become an argument of the discrete Lagrangian,
and $0 < \alpha < 1$. The new variables are the **impact node** $q_c$ and the
fraction $\alpha$. Fetecau, Marsden, Ortiz and West introduced this action
[\[1\]](#ch28-fetecau2003). Below, we derive its equations and then change one
of them. Readers who only need the final method can skip to Section 3.

The equations of the impact node follow from the variations of $q_c$ and
$\alpha$:

(chapter28-eq-discrete-jump)=
$$
\begin{aligned}
D_2 L_d(q_k, q_c, \alpha h) + D_1 L_d\big( q_c, q_{k+1}, (1 - \alpha) h \big)
 + J(q_c)^\top \lambda &= 0, \\
E_d(q_k, q_c, \alpha h) - E_d\big( q_c, q_{k+1}, (1 - \alpha) h \big) &= 0, \\
E_d &= -\frac{\partial L_d}{\partial h} .
\end{aligned}
$$

The momentum balance at $q_k$ and the condition $\phi(q_c) = 0$ determine
$q_c$ and $\alpha$. The first two lines then determine $q_{k+1}$ and
$\lambda$. The **discrete energy** $E_d$ is the discrete counterpart of
$E = -\partial S / \partial T$. The map from $(q_k, p_k)$ to
$(q_{k+1}, p_{k+1})$ is symplectic. The bound on the energy error in Chapter 2
does not follow from this property, because it needs the same smooth map in
every step, and $\alpha$ changes from impact to impact.

The discrete energy lets the true energy wander. It differs from the energy of
the system by a term proportional to the square of the step, and the two parts
have different lengths. Each impact therefore changes the true energy by an
amount of order $h^2$, whose sign depends on where the impact falls within the
step. In the notebook, a pendulum starts at 1.5 rad and hits a wall at $-0.3$
rad elastically. After 6,100 impacts with $h = 20$ ms, its energy is wrong by
3 percent on average.

The momentum at the node gives a better balance of energy. The node knows its
configuration $q_c$ and the arriving momentum
$p_c = D_2 L_d(q_k, q_c, \alpha h)$, and both sides of the impact can be
evaluated there:

(chapter28-eq-node)=
$$
p_c^{+} = p_c + J(q_c)^\top \lambda, \qquad
E(q_c, p_c^{+}) = E(q_c, p_c) .
$$

This is the law of Section 1 with $\lambda = -2 u^{-} / W$. The next part of
the step starts from $(q_c, p_c^{+})$. A step with this law is symplectic only
up to a term of order $h^2$. The energy error of the pendulum still
stays below $8.3 \times 10^{-4}$ during all 15,000 impacts, as in a swing
without a wall. A particle in a plane, which hits a slanted wall 6,900 times,
shows the same difference between the two laws.

The impact at the node has become a separate event with its own equation. This
makes room for other impact laws.

## 3. Impacts with friction and loss of energy

Real impacts lose energy. A robot foot lands without a bounce, and a block
that hits the floor with one edge also meets friction. The balance of energy
[](#chapter28-eq-node) describes neither. Part IV has a law for such impacts,
and we want to apply it at the node.

The contact law of Part IV replaces the balance of energy at the node:

(chapter28-eq-impact)=
$$
\begin{aligned}
p_c^{-} &= p_c + J_{\mathrm{old}}^\top \lambda^{-}, \\
p_c^{+} &= p_c^{-} + J^\top \lambda .
\end{aligned}
$$

Here $J_{\mathrm{old}}$ contains the contacts that were closed before the
impact, and $J$ contains these and the new one. Each impulse solves a contact
problem [](#chapter19-eq-problem) for a single instant, in which $W$ is formed
with $M^{-1}$, all gaps are zero, and the velocities follow from the momentum
$p_c$ or $p_c^{-}$. A coefficient of restitution enters the second problem as
in Section 6 of [Chapter 20](chapter20.md). Below, we explain why two problems
are necessary.

The first impulse completes the motion before the impact. In this book, $p_k$
is the momentum before the impulse at $q_k$. The impulse of a contact that
persists belongs half to the step that ends at $q_k$ and half to the step that
begins there. An impact separates the two halves. The edge that carried the
block before the impact releases it, so the missing half would never act.
Without the first line of [](#chapter28-eq-impact), the block swings back to
0.104 rad instead of 0.124 rad, and the method has order one. The impulse
$\lambda^{-}$ restores the momentum at the instant of the impact, as the last
stage of RATTLE does for a joint [](#chapter14-eq-rattle).

The second impulse is the impact. It makes the new edge stop and lets the old
edge lift off, as the contact problem of Chapter 19 did within a step. The
step that follows starts from $p_c^{+}$ and has the length $(1 - \alpha) h$.

The impact node restores the order two of the smooth motion. The error of
$q_c$ and of the time $\alpha h$ is of order $h^2$, because the step before
the impact has this accuracy. The impact maps the momentum with the same
error, and the step after it is again of order two. One further error has to
be removed. The block turns about an edge that sticks, and the contact step of
Part IV lets this edge slip with order one. The centred contact
[](#chapter27-eq-centred) corrects it.

## 4. Realization

A step with an impact calls functions that Part IV already has. The contact
step moves the block with the closed contacts, and the contact problem gives
the impulses at the node. Only the search for the time of the impact is new.

The function `impact_step` repeats three operations until the step is
complete:

1. Move for the remaining time with the closed contacts only. If no open gap
   becomes negative, the step is complete.
2. Find the fraction at which the first open gap closes, and move to this
   point.
3. Apply the two impulses of [](#chapter28-eq-impact), and update the set of
   closed contacts.

A contact counts as closed as long as its last impulse is positive and the
bodies do not separate after it. The gap is an unreliable sign, because an
edge that has just lifted off is still within a fraction of a millimetre of
the floor. The search in the second operation is a bracketing secant method on
the smallest gap as a function of the time, and each evaluation is a contact
step. For the rocking block with $h = 10$ ms, it finds the time of the first
impact to rounding error with four evaluations.

The core of the function is one loop:

```python
for _ in range(events):
    moved = advance(q, p, left, closed)          # the closed contacts only
    if not (gap(moved[0]) < 0)[~closed].any():
        return moved
    duration = first_closing(q, p, left, closed)
    q, p, _ = advance(q, p, duration, closed)
    p, _ = impulse(q, p, closed)                 # completes the old motion
    p, closed = impulse(q, p, closed | touching(q))  # the impact
    left = left - duration
return contact_step(q, p, left)                  # too many events
```

The functions `advance` and `impulse` return the configuration or the momentum
together with the contacts that remain closed. The listing omits the arguments
that stay the same. The library writes the loop with `jax.lax.while_loop`, so
the function runs under `jax.jit`. The last line hands the rest of the step to
the ordinary contact step if more than `events` impacts occur. Section 7
explains why this is needed.

## 5. An elastic pendulum and the rocking block

Two systems test the impact node. The pendulum of Section 2 has an elastic
wall, so its energy has to stay constant. The rocking block of Chapter 23
loses energy at every impact, and its impact times are known.

An elastic pendulum keeps its energy for thousands of impacts
([](#fig-impact-node), left). The two laws of Section 2 differ only in the
quantity that they balance at the node:

| Balance at the node | Relative energy error, $h = 20$ ms | $h = 10$ ms |
|---|---|---|
| discrete energy [](#chapter28-eq-discrete-jump) | $3 \times 10^{-2}$ | $5 \times 10^{-3}$ |
| energy at the node [](#chapter28-eq-node) | $4.8 \times 10^{-4}$ | $1.2 \times 10^{-4}$ |

Each number is a root mean square over 32 starting angles near 1.5 rad, after
8,000 s of simulated time and 6,100 impacts. The error in the second row falls
by a factor of four when the step is halved, and it does not grow during the
run. The error in the first row grows like the square root of the number of
impacts, as a random walk does.

The rocking block follows the exact solution with a large step
([](#fig-impact-node), right):

| | Exact | Chapter 23, 10 ms | 1.25 ms | Impact node, 20 ms | 10 ms | 5 ms |
|---|---|---|---|---|---|---|
| Second impact | 0.553 s | 0.477 s | 0.545 s | 0.558 s | 0.554 s | 0.553 s |
| Tilt before it | 0.123 rad | 0.081 rad | 0.119 rad | 0.126 rad | 0.124 rad | 0.124 rad |

With impact nodes, a step of 20 ms is more accurate than a step of 1.25 ms
without them. The error of the second impact is 5.7, 1.3 and 0.27 ms for steps
of 20, 10 and 5 ms, so the order is two. The later impacts converge in the
same way.

:::{figure} figures/ImpactNode.svg
:label: fig-impact-node
:alt: Left: the energy error of a pendulum that hits a wall elastically, against time up to 8000 seconds. Eight red curves for the law that keeps the discrete energy wander to errors of about 5 percent, some up and some down. The blue curve for the law that keeps the energy at the node stays at zero. Right: the tilt of the rocking block against time. Blue points for impact nodes with a step of 20 milliseconds lie on the exact black curve, which swings between both sides with falling amplitude. The red curve of the contact step with 10 milliseconds has smaller amplitudes and comes to rest after 0.7 seconds.

An impact node that keeps the energy of the system avoids the random walk of
the energy, and it brings the rocking block close to the exact motion.
:::

The variation of a time has repaired the impacts. It is tempting to treat all
other nodes in the same way.

## 6. Variable time steps

A simulator would like to change its step during a run. A satellite needs
short steps near a planet and long ones far away. A step that is computed from
the current state changes the discrete Lagrangian at every step, and the bound
on the energy error of Chapter 2 is lost. We want to know whether the
variation of all node times provides a better way.

Stationarity with respect to every node time makes the discrete energy
constant:

(chapter28-eq-variable)=
$$
E_d(q_{k-1}, q_k, h_{k-1}) = E_d(q_k, q_{k+1}, h_k) .
$$

The equation determines the length $h_k$ of the next step. Kane, Marsden and
Ortiz derived this method [\[2\]](#ch28-kane1999). It conserves the discrete
energy, the momentum and a symplectic form at the same time. A method with a
constant step cannot do this in general. The Moser-Veselov step of
[Chapter 10](chapter10.md) is an exception, because the motion of a free body
is integrable.

The equation for the length does not always have a solution. For the pendulum
of Chapter 4 with a first step of 20 ms, the length varies between 18 and 25
ms, and after 20 steps no positive length satisfies the equation. The discrete
energy exceeds the energy of the system by $h^2$ times a function of the
state. This function changes its sign during a swing, and near a zero no step
length can keep the product constant. The steps also follow the energy, not
the difficulty of the motion.

Two other methods are in practical use. Hairer multiplies the energy minus its
initial value by a function of the state [\[3\]](#ch28-hairer1997). The result
is again the energy of a Hamiltonian system, which follows the same path in a
new time variable. Constant steps in this variable are variable steps in time.
An asynchronous integrator gives every part of a body its own constant step
[\[4\]](#ch28-lew2003). Harmon and coauthors simulate contact in this way,
with shorter steps for the contacts that are closer [\[5\]](#ch28-harmon2009).

## 7. Limits of event handling

Each impact node costs several contact steps. The examples of this chapter had
one impact at a time, and nothing bounds this number in general. We close with
the situations in which the step of Part IV is the better choice.

Infinitely many impacts can occur within a finite time. The ball of Chapter 18
bounces ever faster and comes to rest after a finite sum of infinitely many
flights. The rocking block does the same. A method that resolves every impact
never reaches the state of rest. The function `impact_step` therefore handles
a limited number of impacts per step and leaves the remaining time to the
contact step, which needs no events.

A pile of blocks has an impact in almost every step. Each event divides the
step for all bodies, because they share one time. With a hundred blocks, the
parts of a step become so short that the advantage of the order two is lost.
The contact step of Part IV advances all contacts at once with one problem.

The two approaches complement each other:

| Situation | Method |
|---|---|
| Few impacts that decide the outcome: a foot that lands, a ball that is struck, a block that rocks | impact nodes |
| Contacts that persist: grasps, stacks, sliding | contact step of Part IV, centred if the contacts stick |
| Many impacts of many bodies | contact step of Part IV |
| Bounces that end at rest | impact nodes with a limit per step, then the contact step |

## 8. Summary

Three things carry forward from this chapter.

- The variation of the time of an impact gives a balance of energy
  [](#chapter28-eq-energy). Together with the jump of the momentum
  [](#chapter28-eq-jump), it is the law of elastic impact.
- An impact node divides the step at the time of the impact. The contact law
  acts there on the completed momentum [](#chapter28-eq-impact), and the
  method keeps the order two.
- Impact nodes suit a few impacts that decide the outcome. The contact step of
  Part IV remains the method for persistent contacts and for many bodies.

**Where the book ends.** One principle has produced every method of this book.
A discrete action is stationary for all admissible variations, up to the work
of the forces. Its variables were configurations in flat space in Part I and
on Lie groups in Part II. The variations respected joints in Part III, the
friction cone supplied the impulses of contacts in Part IV, and Part VI added
inner points, velocity constraints and times. A new kind of system enters the
simulator by the same questions. What is its configuration, what is its
Lagrangian, and which variations does it admit? The classes of the companion
code answer these questions one at a time, and [Appendix C](appendix_c.md)
lists them.

(chapter28-references)=
## 9. References

(ch28-fetecau2003)=
\[1\] R. C. Fetecau, J. E. Marsden, M. Ortiz, and M. West, [Nonsmooth
Lagrangian mechanics and variational collision
integrators](https://doi.org/10.1137/S1111111102406038), *SIAM Journal on
Applied Dynamical Systems*, 2(3):381-416, 2003. The impact time as a variable
of the discrete action.

(ch28-kane1999)=
\[2\] C. Kane, J. E. Marsden, and M. Ortiz, [Symplectic-energy-momentum
preserving variational integrators](https://doi.org/10.1063/1.532892),
*Journal of Mathematical Physics*, 40(7):3353-3371, 1999. Time steps that
conserve the discrete energy.

(ch28-hairer1997)=
\[3\] E. Hairer, [Variable time step integration with symplectic
methods](https://doi.org/10.1016/S0168-9274(97)00061-5), *Applied Numerical
Mathematics*, 25(2-3):219-227, 1997. Variable steps through a change of the
time variable.

(ch28-lew2003)=
\[4\] A. Lew, J. E. Marsden, M. Ortiz, and M. West, [Asynchronous variational
integrators](https://doi.org/10.1007/s00205-002-0212-y), *Archive for Rational
Mechanics and Analysis*, 167(2):85-146, 2003. A separate time step for every
element of a body.

(ch28-harmon2009)=
\[5\] D. Harmon, E. Vouga, B. Smith, R. Tamstorf, and E. Grinspun,
[Asynchronous contact mechanics](https://doi.org/10.1145/1531326.1531393),
*ACM Transactions on Graphics*, 28(3), 2009. Contact with a hierarchy of time
steps.

---

Previous: [Chapter 27: Rolling without slipping](chapter27.md).
Next: [Appendix A: Notation](appendix_a.md).
