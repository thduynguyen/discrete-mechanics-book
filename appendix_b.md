---
numbering:
  enumerator: B.%s
---
# Appendix B: Formulas for SO(3) and SE(3)

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

This appendix collects the formulas for rotations and rigid motions that the
book uses. The chapters derive most of them and are linked below. The notebook
[chapter11_examples.ipynb](chapter11_examples.ipynb) compares each formula
with automatic differentiation or with a matrix exponential at random
arguments, and the differences stay below $10^{-13}$. Solà, Deray and
Atchuthan give a tutorial with the same conventions [\[1\]](#appb-sola2018).

## 1. Conventions

Every velocity, variation and momentum is written in the body frame, with the
rotational part first. A configuration $q$ changes by multiplication from the
right:

$$
\dot{q} = q\, v, \qquad \delta q = q\, \eta, \qquad
\psi(w + \varepsilon) = \psi(w)\, \exp\!\big( \mathrm{d}\psi_w\, \varepsilon
 + O(\lVert \varepsilon \rVert^2) \big) .
$$

GTSAM uses the same convention and calls $\mathrm{d}\exp_w$ the right
Jacobian. A text that multiplies from the left obtains the left Jacobian,
which is $\mathrm{d}\exp_{-w}$. The letter $\theta = \lVert w \rVert$ denotes
the angle of a rotation vector $w$.

## 2. Rotations

The hat map turns the cross product into a matrix product:

(appendix-b-eq-hat)=
$$
\hat{w} = \begin{bmatrix} 0 & -w_3 & w_2 \\ w_3 & 0 & -w_1 \\
 -w_2 & w_1 & 0 \end{bmatrix}, \qquad
\hat{w}\, u = w \times u .
$$

Its inverse is written $W^\vee$. Four identities appear in the derivations of
the book:

$$
R\, \hat{w}\, R^\top = \widehat{R w}, \quad
\hat{w}^2 = w w^\top - \theta^2 I, \quad
\hat{w}^3 = -\theta^2\, \hat{w}, \quad
\hat{w} \hat{u} - \hat{u} \hat{w} = \widehat{w \times u} .
$$

The exponential map and the logarithm have closed forms:

(appendix-b-eq-exp)=
$$
\begin{aligned}
\exp(w) &= I + \frac{\sin\theta}{\theta}\, \hat{w}
 + \frac{1 - \cos\theta}{\theta^2}\, \hat{w}^2, \\
\log(R) &= \frac{\theta}{2 \sin\theta}\, \big( R - R^\top \big)^\vee, \qquad
\theta = \operatorname{atan2}\!\Big( \tfrac{1}{2} \big\lVert (R - R^\top)^\vee
 \big\rVert,\ \tfrac{1}{2} (\operatorname{tr} R - 1) \Big) .
\end{aligned}
$$

The logarithm is not defined for a half turn, $\theta = \pi$, where two
rotation vectors describe the same rotation.

The tangent of the exponential map relates a change of the vector to a change
of the rotation:

(appendix-b-eq-dexp)=
$$
\begin{aligned}
\mathrm{d}\exp_w &= I - \frac{1 - \cos\theta}{\theta^2}\, \hat{w}
 + \frac{\theta - \sin\theta}{\theta^3}\, \hat{w}^2, \\
\mathrm{d}\exp_w^{-1} &= I + \tfrac{1}{2}\, \hat{w}
 + \Big( \frac{1}{\theta^2} - \frac{1 + \cos\theta}{2\, \theta \sin\theta}
 \Big)\, \hat{w}^2 .
\end{aligned}
$$

The adjoint action rotates a vector:

$$
\mathrm{Ad}_R = R, \qquad \mathrm{ad}_\omega = \hat{\omega}, \qquad
\mathrm{Ad}_R^\top\, p = R^\top p, \qquad
\mathrm{ad}_\omega^\top\, p = p \times \omega .
$$

[Chapter 7](chapter07.md) introduces the four actions. The last one is the
frame term in Euler's equations [](#chapter10-eq-euler).

## 3. The Cayley map and unit quaternions

The Cayley map replaces trigonometric functions by a division:

(appendix-b-eq-cayley)=
$$
\begin{aligned}
\mathrm{cay}(w) &= \big( I - \tfrac{1}{2} \hat{w} \big)^{-1}
 \big( I + \tfrac{1}{2} \hat{w} \big)
 = I + \frac{1}{1 + \frac{1}{4} \theta^2}
 \big( \hat{w} + \tfrac{1}{2} \hat{w}^2 \big), \\
\mathrm{cay}^{-1}(R) &= \frac{2}{1 + \operatorname{tr} R}\,
 \big( R - R^\top \big)^\vee .
\end{aligned}
$$

It turns by the angle $2 \arctan(\theta / 2)$ about the axis $w$.

The inverse of its tangent is a polynomial:

(appendix-b-eq-dcay)=
$$
\mathrm{d}\mathrm{cay}_w = \frac{1}{1 + \frac{1}{4} \theta^2}
 \big( I - \tfrac{1}{2} \hat{w} \big), \qquad
\mathrm{d}\mathrm{cay}_w^{-1} = I + \tfrac{1}{2} \hat{w}
 + \tfrac{1}{4}\, w w^\top .
$$

[Chapter 10](chapter10.md) uses the second formula to write the step of a
rigid body in polynomials.

:::{dropdown} Derivation of the tangent of the Cayley map
Let $R = \mathrm{cay}(w)$, so
$(I - \tfrac{1}{2} \hat{w})\, R = I + \tfrac{1}{2} \hat{w}$. A change
$\varepsilon$ of $w$ changes $R$ by $\delta R$, with

$$
\big( I - \tfrac{1}{2} \hat{w} \big)\, \delta R
 = \tfrac{1}{2}\, \hat{\varepsilon}\, (I + R), \qquad
I + R = 2\, \big( I - \tfrac{1}{2} \hat{w} \big)^{-1} .
$$

The matrices $I \pm \tfrac{1}{2} \hat{w}$ and their inverses commute, so
$R^\top (I - \tfrac{1}{2} \hat{w})^{-1} = (I + \tfrac{1}{2} \hat{w})^{-1}$.
With $A = (I + \tfrac{1}{2} \hat{w})^{-1}$ and
$A^\top = (I - \tfrac{1}{2} \hat{w})^{-1}$,

$$
R^\top \delta R = A\, \hat{\varepsilon}\, A^\top
 = \widehat{\det(A)\, A^{-\top} \varepsilon} .
$$

The last equality holds for every invertible matrix $A$. Here
$A^{-\top} = I - \tfrac{1}{2} \hat{w}$ and
$1 / \det(A) = \det(I + \tfrac{1}{2} \hat{w}) = 1 + \tfrac{1}{4} \theta^2$,
which gives $\mathrm{d}\mathrm{cay}_w$. The product with the claimed inverse
is

$$
\big( I - \tfrac{1}{2} \hat{w} \big)
\big( I + \tfrac{1}{2} \hat{w} + \tfrac{1}{4} w w^\top \big)
 = I - \tfrac{1}{4} \hat{w}^2 + \tfrac{1}{4} w w^\top
 = \big( 1 + \tfrac{1}{4} \theta^2 \big)\, I ,
$$

because $\hat{w}\, w = 0$ and $\hat{w}^2 = w w^\top - \theta^2 I$.
:::

A unit quaternion $a = (a_0, a_v)$ stores a rotation in four numbers:

$$
\exp(w) = \begin{bmatrix} \cos\frac{\theta}{2} \\[2pt]
 \frac{\sin(\theta / 2)}{\theta}\, w \end{bmatrix}, \qquad
\log(a) = \frac{2 \operatorname{atan2}(\lVert a_v \rVert, a_0)}
 {\lVert a_v \rVert}\, a_v, \qquad
\dot{a} = \tfrac{1}{2}\, a \begin{bmatrix} 0 \\ \omega \end{bmatrix} .
$$

The logarithm requires $a_0 \geq 0$, which a change of the sign of $a$
achieves. The product, the rotation matrix and the Cayley map of a quaternion
are in Section 2 of [Chapter 24](chapter24.md).

## 4. Rigid motions

A rigid motion acts on points by a rotation and a translation:

$$
\begin{aligned}
T &= (R, x), & T\, r &= R\, r + x, \\
T_1 T_2 &= (R_1 R_2,\ R_1 x_2 + x_1), & T^{-1} &= (R^\top, -R^\top x) .
\end{aligned}
$$

The body velocity $v = (\omega, \nu)$ consists of
$\hat{\omega} = R^\top \dot{R}$ and $\nu = R^\top \dot{x}$.

The exponential map of $\mathrm{SE}(3)$ uses the tangent of $\mathrm{SO}(3)$:

(appendix-b-eq-se3)=
$$
\begin{aligned}
\exp(w, \rho) &= \big( \exp(w),\ \mathrm{d}\exp_{-w}\, \rho \big), \\
\log(R, x) &= \big( w,\ \mathrm{d}\exp_{-w}^{-1}\, x \big), \qquad
w = \log(R) .
\end{aligned}
$$

The matrices are those of [](#appendix-b-eq-dexp) with the sign of $\hat{w}$
reversed.

The adjoint action couples rotation and translation:

$$
\mathrm{Ad}_T = \begin{bmatrix} R & 0 \\ \hat{x} R & R \end{bmatrix},
\qquad
\mathrm{ad}_v = \begin{bmatrix} \hat{\omega} & 0 \\ \hat{\nu} & \hat{\omega}
 \end{bmatrix} .
$$

Its transposes act on a momentum that consists of an angular part $\pi$ and a
linear part $P$:

$$
\mathrm{Ad}_T^\top \begin{bmatrix} \pi \\ P \end{bmatrix}
 = \begin{bmatrix} R^\top (\pi - x \times P) \\ R^\top P \end{bmatrix},
\qquad
\mathrm{ad}_v^\top \begin{bmatrix} \pi \\ P \end{bmatrix}
 = \begin{bmatrix} \pi \times \omega + P \times \nu \\ P \times \omega
 \end{bmatrix} .
$$

The tangent of the exponential map has one more block:

(appendix-b-eq-dexp-se3)=
$$
\begin{aligned}
\mathrm{d}\exp_{(w, \rho)} &= \begin{bmatrix} \mathrm{d}\exp_w & 0 \\
 B(-w, -\rho) & \mathrm{d}\exp_w \end{bmatrix}, \\
B(w, \rho) &= \tfrac{1}{2} \hat{\rho}
 + \beta_1\, ( \hat{w} \hat{\rho} + \hat{\rho} \hat{w}
 + \hat{w} \hat{\rho} \hat{w} )
 - \beta_2\, ( \hat{w}^2 \hat{\rho} + \hat{\rho} \hat{w}^2
 - 3\, \hat{w} \hat{\rho} \hat{w} ) \\
 &\quad - \tfrac{1}{2} (\beta_2 - 3 \beta_3)\,
 ( \hat{w} \hat{\rho} \hat{w}^2 + \hat{w}^2 \hat{\rho} \hat{w} ) .
\end{aligned}
$$

The coefficients are $\beta_1 = (\theta - \sin\theta) / \theta^3$,
$\beta_2 = (1 - \tfrac{1}{2} \theta^2 - \cos\theta) / \theta^4$ and
$\beta_3 = (\theta - \sin\theta - \tfrac{1}{6} \theta^3) / \theta^5$. The
formula is due to Barfoot and Furgale [\[2\]](#appb-barfoot2014), who write
the translation first. The code of the book computes this matrix by automatic
differentiation and does not need the formula.

## 5. The product of rotations and translations

Parts III to V describe a body by a rotation and a position that multiply
independently. The group is $\mathrm{SO}(3) \times \mathbb{R}^3$, and the
translational velocity $\nu = \dot{x}$ is written in the world frame:

$$
(R_1, x_1)(R_2, x_2) = (R_1 R_2,\ x_1 + x_2), \quad
\mathrm{Ad}_{(R, x)} = \begin{bmatrix} R & 0 \\ 0 & I \end{bmatrix}, \quad
\mathrm{ad}_v = \begin{bmatrix} \hat{\omega} & 0 \\ 0 & 0 \end{bmatrix} .
$$

The translation then has a constant mass and no frame term. Gravity and
springs act in world axes.

The velocity of a point $c$ of the body is a linear function of $v$:

$$
\dot{c} = \begin{bmatrix} -\widehat{(c - x)}\, R & I \end{bmatrix}
\begin{bmatrix} \omega \\ \nu \end{bmatrix} .
$$

Every joint and every contact of Parts III and IV builds its Jacobian from
this matrix.

## 6. Small angles

Each closed form divides by the angle and fails near zero. The numerators lose
their digits before the angle reaches zero. In 64-bit numbers,
$(\theta - \sin\theta) / \theta^3$ has a relative error of up to
$7 \times 10^{-4}$ near $\theta = 10^{-6}$, and it evaluates to $0$ instead of
$\tfrac{1}{6}$ for $\theta = 10^{-8}$.

Power series replace the closed forms for small angles:

| Function | Series |
|---|---|
| $\sin\theta / \theta$ | $1 - \frac{1}{6} \theta^2 + \frac{1}{120} \theta^4 - \dots$ |
| $(1 - \cos\theta) / \theta^2$ | $\frac{1}{2} - \frac{1}{24} \theta^2 + \frac{1}{720} \theta^4 - \dots$ |
| $(\theta - \sin\theta) / \theta^3$ | $\frac{1}{6} - \frac{1}{120} \theta^2 + \frac{1}{5040} \theta^4 - \dots$ |
| $1 / \theta^2 - (1 + \cos\theta) / (2\, \theta \sin\theta)$ | $\frac{1}{12} + \frac{1}{720} \theta^2 + \frac{1}{30240} \theta^4 + \dots$ |
| $\theta / (2 \sin\theta)$ | $\frac{1}{2} + \frac{1}{12} \theta^2 + \frac{7}{720} \theta^4 + \dots$ |

All of them are functions of $\theta^2$, so the code computes $w \cdot w$ and
never the square root, whose derivative does not exist at zero.

Automatic differentiation needs one more precaution. The function `jnp.where`
evaluates both branches, and an infinite derivative in the branch that is not
selected becomes a value that is not a number. The code therefore replaces the
argument of the closed form as well:

```python
def _even(s, series, closed):                    # s is the squared angle
    small = s < 1e-2
    value = 0.0
    for coefficient in reversed(series):
        value = value * s + coefficient
    safe = jnp.where(small, 1.0, s)
    return jnp.where(small, value, closed(jnp.sqrt(safe)))
```

The Cayley map and its tangent divide by $1 + \tfrac{1}{4} \theta^2$ only and
need no series.

(appendix-b-references)=
## 7. References

(appb-sola2018)=
\[1\] J. Solà, J. Deray, and D. Atchuthan, [A micro Lie theory for state estimation in robotics](https://arxiv.org/abs/1812.01537), arXiv:1812.01537, 2018. Exponential maps, Jacobians and adjoint matrices of the groups used in robotics.

(appb-barfoot2014)=
\[2\] T. D. Barfoot and P. T. Furgale, [Associating uncertainty with
three-dimensional poses for use in estimation
problems](https://doi.org/10.1109/TRO.2014.2298059), *IEEE Transactions on
Robotics*, 30(3):679-693, 2014. The closed form of the tangent matrix of
$\mathrm{SE}(3)$.

---

Previous: [Appendix A: Notation](appendix_a.md).
Next: [Appendix C: Protocols and classes of the code](appendix_c.md).
