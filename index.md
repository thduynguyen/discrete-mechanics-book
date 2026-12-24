# Discrete Mechanics and Variational Integrators

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

This book derives a rigid-body simulator from one statement, the discrete
variational principle. A time step is the stationarity condition of a
discrete action, with forces, joint impulses and contact impulses added
through the discrete Lagrange-d'Alembert principle.

Known integrators, constraint methods and contact models appear as special
cases of that statement. Every part of the book gives the general theory
first, then the special cases, then Python protocols that express the theory
in code, then examples.

Start with [Chapter 0](chapter00.md): it states the principle, lists its special
cases, maps the parts of the book, and explains how to leave margin comments.

0. [The discrete variational principle](chapter00.md). The discrete variational principle, the methods it contains as special cases, the parts of the book, and the mapping from mathematics to code.

## Part I: The variational principle in flat coordinates

Lagrange's equations, Hamilton's principle and the Lagrange-d'Alembert principle, their discrete counterparts, and the classical symplectic integrators as special cases.

1. [Newton's second law and Lagrange's equations](chapter01.md). Newton's second law, virtual work, Lagrange's equations, and the conservation problem of direct ODE discretization. [Run the examples](chapter01_examples.ipynb).
2. [Hamilton's principle and the Lagrange-d'Alembert principle](chapter02.md). Hamilton's principle, the Lagrange-d'Alembert principle, conjugate momentum, Noether's theorem and energy balance. [Run the examples](chapter02_examples.ipynb).
3. [The discrete variational principle](chapter03.md). The discrete action, the forced discrete Euler-Lagrange equations, discrete momentum, discrete Noether's theorem and symplecticity.
4. [Newton's law and the Euler-Lagrange equations](chapter04.md). The continuous limit of the discrete principle, and why constraint forces drop out of the Euler-Lagrange equations.
5. [Integrators as choices of discrete Lagrangian](chapter05.md). Symplectic Euler, Störmer-Verlet, implicit midpoint and Newmark methods, each from one choice of discrete Lagrangian. [Run the examples](chapter05_examples.ipynb).
6. [The action as a factor graph](chapter06.md). The protocols Lagrangian, Quadrature, DiscreteLagrangian and DiscreteForce, and a time step solved by Newton's method. [Run the examples](chapter06_examples.ipynb).
7. [Pendulum and double pendulum](chapter07.md). Energy and momentum of the simple and double pendulum, compared with the Euler and Runge-Kutta methods. [Run the examples](chapter07_examples.ipynb).

## Part II: Symmetry and Lie groups

The principle on a Lie group, adjoint and coadjoint actions, Euler-Poincaré reduction, and Lie group variational integrators, with the rigid body as a special case.

8. [Velocity and momentum on a Lie group](chapter08.md). The body velocity and its momentum, and the adjoint and coadjoint actions that move them between frames. [Run the examples](chapter08_examples.ipynb).
9. [The Euler-Poincaré equations](chapter09.md). The principle on a Lie group, the equations of motion that follow from it, and the conservation laws of a rotating body. [Run the examples](chapter09_examples.ipynb).
10. [Variational integrators on a Lie group](chapter10.md). One time step for every Lie group and every map from its Lie algebra, with its conservation laws and its accuracy. [Run the examples](chapter10_examples.ipynb).
11. [Rigid-body equations and integrators as special cases](chapter11.md). Euler's equations, the Newton-Euler equations, the heavy top, the Cayley map and the Moser-Veselov integrator. [Run the examples](chapter11_examples.ipynb).
12. [Lie groups and retractions in code](chapter12.md). The protocols LieGroup and Retraction, and one step function for every group. [Run the examples](chapter12_examples.ipynb).
13. [A tumbling block and a body with thrust](chapter13.md). Energy and momentum of a tumbling block over 100,000 steps, and a body with gravity and thrust. [Run the examples](chapter13_examples.ipynb).

## Part III: Constraints

Holonomic constraints through Lagrange multipliers, with SHAKE, RATTLE, joints and minimal coordinates as special cases.

14. [Constraints and Lagrange multipliers](chapter14.md). Lagrange multipliers in the discrete principle, the constrained time step, and the linear system of the impulses. [Run the examples](chapter14_examples.ipynb).
15. [Constraint methods and joints as special cases](chapter15.md). SHAKE, RATTLE and position-based dynamics, joints between bodies, motors and soft constraints. [Run the examples](chapter15_examples.ipynb).
16. [Minimal coordinates and the null-space method](chapter16.md). Joint angles as coordinates of the constraint set, and a step without multipliers. [Run the examples](chapter16_examples.ipynb).
17. [Constraints and joints in code](chapter17.md). The protocols Constraint and Joint, and elimination along the tree of a mechanism. [Run the examples](chapter17_examples.ipynb).
18. [A double pendulum with hinges, a robot arm and a linkage](chapter18.md). A double pendulum as two hinged bodies, a robot arm with motors, and a linkage with redundant hinges. [Run the examples](chapter18_examples.ipynb).

## Part IV: Contact

The one-step contact law of nonsmooth mechanics, with exact Coulomb friction, convex relaxations and compliant contact as special cases.

19. [Contact, impulses and Coulomb friction](chapter19.md). Impulses, the gap, Coulomb's law of friction, and contact as a cone problem. [Run the examples](chapter19_examples.ipynb).
20. [The contact problem of one time step](chapter20.md). The contact problem of one time step with its compliance and its friction correction. [Run the examples](chapter20_examples.ipynb).
21. [Contact models as special cases](chapter21.md). Exact Coulomb friction, friction pyramids, convex contact, springs and dampers, restitution and barriers. [Run the examples](chapter21_examples.ipynb).
22. [Solvers for the contact problem](chapter22.md). Projected Gauss-Seidel, Newton's method, operator splitting and an interior-point method on the same contact problems. [Run the examples](chapter22_examples.ipynb).
23. [Contact in code](chapter23.md). The protocols ContactGeometry, Cone, ContactLaw and ContactSolver, and a time step with joints and contacts. [Run the examples](chapter23_examples.ipynb).
24. [A falling block, a rocking block and a two-finger grasp](chapter24.md). A block that falls, slides and rocks on a floor, and a cube held between two fingers. [Run the examples](chapter24_examples.ipynb).

## Part V: Batched simulation

The simulator restructured for parallel rollouts, and its step as the dynamics model of sampling-based control and reinforcement learning.

25. [Many simulations at once](chapter25.md). Unit quaternions, a step in closed form, and fixed numbers of contacts and iterations for hundreds of thousands of steps per second. [Run the examples](chapter25_examples.ipynb).
26. [Turning a cube in the hand](chapter26.md). A controller that plans by simulation turns a cube with four fingertips, and a study of the model that it needs. [Run the examples](chapter26_examples.ipynb).

## Part VI: Extensions

Higher-order discrete Lagrangians, nonholonomic constraints and variational collision integrators.

27. [Integrators of higher order](chapter27.md). Discrete Lagrangians of higher order from polynomial paths and quadrature rules, and from compositions of steps. [Run the examples](chapter27_examples.ipynb).
28. [Rolling without slipping](chapter28.md). Constraints on velocities: a skate, a rolling ball, and sticking contact as a special case. [Run the examples](chapter28_examples.ipynb).
29. [Impact times as variables of the action](chapter29.md). Impact times as variables of the discrete action, and steps that adapt their length. [Run the examples](chapter29_examples.ipynb).

## Appendices

- [Appendix A: Notation](appendix_a.md). Every symbol of the book, its meaning, and where it is first introduced.
- [Appendix B: Formulas for SO(3) and SE(3)](appendix_b.md). Reference formulas for rotations and rigid motions: exponential, logarithm, Cayley map, adjoint and their derivatives.
- [Appendix C: Protocols and classes of the code](appendix_c.md). Every protocol of the companion code, the mathematical object it stands for, and the classes that satisfy it.

## Companion code

The companion code is Python on JAX. Each part defines protocols for its
mathematical objects and runs them on physical systems in a notebook that
asserts every number quoted in the text. The notebooks open in Google Colab
from the badge at the top of each chapter.

The sources of the chapters, figures, code and tools are at
[`thduynguyen/discrete-mechanics-book`](https://github.com/thduynguyen/discrete-mechanics-book).

## Author and license

Copyright © 2026 Duy Ta. The text and figures are licensed under CC BY 4.0, and the
example code and tools are under the BSD 3-Clause license. See
[License and authorship](LICENSE.md).
