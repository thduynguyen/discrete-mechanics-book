# %% [markdown]
# # Chapter 1 examples: two discretizations of the pendulum equation
#
# This notebook runs the numerical experiments of Sections 3 and 4 of
# [Chapter 1](https://thduynguyen.github.io/discrete-mechanics-book/chapter01):
# the explicit and semi-implicit Euler methods on a pendulum, and first-order
# stationarity of the action. It asserts every number that Chapter 1 quotes.

# %%
import numpy as np
import plotly.graph_objects as go

# %% [markdown]
# ## 1. The pendulum equation
#
# Lagrange's equation of the pendulum is
# $\ddot{\theta} = -(g/\ell) \sin\theta$. With the angular velocity
# $\omega = \dot{\theta}$ it is a pair of first-order equations,
# $\dot{\theta} = \omega$ and $\dot{\omega} = -(g/\ell) \sin\theta$.

# %%
g, length = 9.81, 1.0
h, steps = 0.01, 2000          # 20 seconds
theta0, omega0 = 1.0, 0.0      # released at rest at 1 radian


def acceleration(theta):
    return -(g / length) * np.sin(theta)


def energy(theta, omega):
    """Energy per unit of m l^2: kinetic plus potential."""
    return 0.5 * omega ** 2 - (g / length) * np.cos(theta)

# %% [markdown]
# ## 2. The two methods
#
# Both replace the derivatives by differences over one step. They differ in
# one line: the explicit method moves the angle with the old velocity, the
# semi-implicit method with the new one.

# %%
def explicit_euler(theta, omega):
    theta_new = theta + h * omega
    omega_new = omega + h * acceleration(theta)
    return theta_new, omega_new


def semi_implicit_euler(theta, omega):
    omega_new = omega + h * acceleration(theta)
    theta_new = theta + h * omega_new          # the one changed line
    return theta_new, omega_new


def simulate(method):
    theta, omega = theta0, omega0
    thetas, omegas = [theta], [omega]
    for _ in range(steps):
        theta, omega = method(theta, omega)
        thetas.append(theta)
        omegas.append(omega)
    return np.array(thetas), np.array(omegas)


explicit = simulate(explicit_euler)
semi = simulate(semi_implicit_euler)

# %% [markdown]
# ## 3. Swing and energy after 20 seconds
#
# A frictionless pendulum released at 1 radian swings to 1 radian forever.

# %%
window = int(2.2 / h)      # a little more than one period


def largest_swing(thetas):
    return np.abs(thetas[-window:]).max()


E0 = energy(theta0, omega0)
for name, (thetas, omegas) in (("explicit Euler", explicit),
                               ("semi-implicit Euler", semi)):
    error = np.abs(energy(thetas, omegas) - E0).max()
    print(f"{name:20s} largest swing in the last period: "
          f"{largest_swing(thetas):.3f} rad, largest energy error: {error:.3f}")

assert np.isclose(largest_swing(explicit[0]), 2.22, atol=0.01)
assert np.isclose(largest_swing(semi[0]), 1.000, atol=0.001)
assert np.isclose(np.abs(energy(*explicit) - E0).max(), 12.0, atol=0.05)
assert np.isclose(np.abs(energy(*semi) - E0).max(), 0.067, atol=0.001)

# The energy of the explicit method increases at every single step.
assert np.all(np.diff(energy(*explicit)) > 0)

# %%
time = h * np.arange(steps + 1)
figure = go.Figure()
figure.add_scatter(x=time, y=explicit[0], name="explicit Euler")
figure.add_scatter(x=time, y=semi[0], name="semi-implicit Euler")
figure.update_layout(xaxis_title="time (s)", yaxis_title="angle (rad)",
                     title="The same pendulum under two discretizations")
figure.show()

# Data of the figure in Section 3, read by tools/src/fig_chapter01.py.
np.savez("tools/src/fig_chapter01.npz", time=time[::4],
         explicit=explicit[0][::4], semi=semi[0][::4])

# %% [markdown]
# ## 4. The action is stationary at the true motion
#
# The action of a path $\theta(t)$ of the pendulum is the integral of
# $L = T - V = \tfrac{1}{2}\dot{\theta}^2 + (g/\ell)\cos\theta$ over time
# (per unit of $m\ell^2$). The true motion is computed here with small
# Runge-Kutta steps. Varied paths add $\varepsilon \sin(\pi t / t_1)$ to it,
# which changes the path between its ends and leaves the ends in place.

# %%
T_end, n = 1.0, 2000
dt = T_end / n
t = dt * np.arange(n + 1)


def rate(state):
    return np.array([state[1], acceleration(state[0])])


state = np.array([theta0, omega0])
true_theta, true_omega = [state[0]], [state[1]]
for _ in range(n):
    k1 = rate(state)
    k2 = rate(state + 0.5 * dt * k1)
    k3 = rate(state + 0.5 * dt * k2)
    k4 = rate(state + dt * k3)
    state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    true_theta.append(state[0])
    true_omega.append(state[1])
true_theta, true_omega = np.array(true_theta), np.array(true_omega)


def action(epsilon):
    """The action of the true path plus epsilon times a bump."""
    theta = true_theta + epsilon * np.sin(np.pi * t / T_end)
    omega = true_omega + epsilon * (np.pi / T_end) * np.cos(np.pi * t / T_end)
    lagrangian = 0.5 * omega ** 2 + (g / length) * np.cos(theta)
    return np.sum(0.5 * (lagrangian[:-1] + lagrangian[1:])) * dt


S0 = action(0.0)
print(f"action of the true motion: {S0:.4f}")
for epsilon in (0.2, 0.1, 0.01):
    print(f"epsilon = {epsilon:5.2f}: change of the action "
          f"{action(epsilon) - S0:+.6f} and {action(-epsilon) - S0:+.6f}")

# A varied path of size 0.1 changes the action by about 0.003; one of size
# 0.01 changes it about 100 times less. The change is of second order: the action
# is stationary at the true motion.
assert np.isclose(S0, 9.959, atol=0.001)
assert np.isclose(action(0.1) - S0, 0.0030, atol=0.0001)
assert np.isclose(action(-0.1) - S0, 0.0029, atol=0.0001)
assert np.isclose(action(0.01) - S0, 0.000029, atol=0.000001)
ratio = (action(0.1) - S0) / (action(0.01) - S0)
print(f"ratio of the changes for epsilon = 0.1 and 0.01: {ratio:.1f}")
assert np.isclose(ratio, 100, rtol=0.05)
# The slope of the action at epsilon = 0 vanishes.
slope = (action(1e-4) - action(-1e-4)) / 2e-4
assert abs(slope) < 1e-6

epsilons = np.linspace(-0.3, 0.3, 61)
np.savez("tools/src/fig_chapter01_action.npz", t=t[::20],
         true=true_theta[::20], bump=np.sin(np.pi * t[::20] / T_end),
         epsilons=epsilons,
         change=np.array([action(e) - S0 for e in epsilons]))
