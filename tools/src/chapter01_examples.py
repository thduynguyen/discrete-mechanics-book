# %% [markdown]
# # Chapter 1 examples: why ordinary integrators drift
#
# This notebook runs the numerical experiments of
# [Chapter 1](https://thduynguyen.github.io/discrete-mechanics-book/chapter01)
# on the unit harmonic oscillator and the nonlinear pendulum, comparing
# explicit Euler, implicit Euler, and Störmer–Verlet. Every number quoted in
# the chapter is checked by an assertion.

# %%
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# %% [markdown]
# ## 1. Harmonic oscillator: exact energy laws (Section 2)
#
# With unit mass $m = 1$, stiffness $k = 1$, step size $h = 0.2$, and initial
# state $(q_0, p_0) = (1, 0)$, the true energy is $H_0 = 0.5$.

# %%
def run_harmonic(method, h=0.2, steps=100):
    q = np.zeros(steps + 1)
    p = np.zeros(steps + 1)
    q[0], p[0] = 1.0, 0.0
    denom = 1.0 + h * h
    for k in range(steps):
        if method == "explicit_euler":
            q[k + 1] = q[k] + h * p[k]
            p[k + 1] = p[k] - h * q[k]
        elif method == "implicit_euler":
            q[k + 1] = (q[k] + h * p[k]) / denom
            p[k + 1] = (p[k] - h * q[k]) / denom
        elif method == "verlet":
            p_half = p[k] - 0.5 * h * q[k]
            q[k + 1] = q[k] + h * p_half
            p[k + 1] = p_half - 0.5 * h * q[k + 1]
        else:
            raise ValueError(f"Unknown method: {method}")
    energy = 0.5 * (p ** 2 + q ** 2)
    return q, p, energy


h = 0.2
steps = 100
q_ee, p_ee, H_ee = run_harmonic("explicit_euler", h, steps)
q_ie, p_ie, H_ie = run_harmonic("implicit_euler", h, steps)
q_sv, p_sv, H_sv = run_harmonic("verlet", h, steps)

# Verify exact single-step amplification and damping factors
assert np.allclose(H_ee, 0.5 * (1.0 + h ** 2) ** np.arange(steps + 1))
assert np.allclose(H_ie, 0.5 / (1.0 + h ** 2) ** np.arange(steps + 1))

# Verify the modified Hamiltonian invariant of Störmer–Verlet
H_tilde = 0.5 * p_sv ** 2 + 0.5 * (1.0 - h ** 2 / 4.0) * q_sv ** 2
assert np.allclose(H_tilde, H_tilde[0], atol=1e-14)
assert np.max(np.abs(H_sv - 0.5)) <= h ** 2 / 8.0 + 1e-14

print(f"After {steps} steps (h = {h}):")
print(f"  Explicit Euler H_100  = {H_ee[-1]:.4f}")
print(f"  Implicit Euler H_100  = {H_ie[-1]:.5f}")
print(f"  Störmer-Verlet max|H - 0.5| = {np.max(np.abs(H_sv - 0.5)):.5f}")

assert np.isclose(H_ee[-1], 25.252474, rtol=1e-5)
assert np.isclose(H_ie[-1], 0.0099000, rtol=1e-4)

# %% [markdown]
# ## 2. Energy over 10,000 steps and interactive phase portrait (Section 3)

# %%
_, _, H_sv_long = run_harmonic("verlet", h=0.2, steps=10000)
max_err_long = np.max(np.abs(H_sv_long - 0.5))
assert max_err_long <= h ** 2 / 8.0 + 1e-12
print(f"Störmer-Verlet over 10,000 steps: max|H - 0.5| = {max_err_long:.5f}")

t = np.arange(steps + 1) * h
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=("Phase portrait (first 30 steps)", "Energy H(q_k, p_k)"),
)
n_show = 31
fig.add_trace(go.Scatter(x=q_ee[:n_show], y=p_ee[:n_show], name="Explicit Euler"), row=1, col=1)
fig.add_trace(go.Scatter(x=q_ie[:n_show], y=p_ie[:n_show], name="Implicit Euler"), row=1, col=1)
fig.add_trace(go.Scatter(x=q_sv[:n_show], y=p_sv[:n_show], name="Störmer–Verlet"), row=1, col=1)
fig.add_trace(go.Scatter(x=t, y=H_ee, name="Explicit Euler (H)", showlegend=False), row=1, col=2)
fig.add_trace(go.Scatter(x=t, y=H_ie, name="Implicit Euler (H)", showlegend=False), row=1, col=2)
fig.add_trace(go.Scatter(x=t, y=H_sv, name="Störmer–Verlet (H)", showlegend=False), row=1, col=2)
fig.update_yaxes(type="log", row=1, col=2, title_text="H (log scale)")
fig.update_xaxes(title_text="q", row=1, col=1)
fig.update_yaxes(title_text="p", row=1, col=1)
fig.update_xaxes(title_text="time t", row=1, col=2)
fig.update_layout(height=380, title_text="Harmonic oscillator (h = 0.2)")
fig.show()

# %% [markdown]
# ## 3. Nonlinear pendulum check (Section 4)
#
# For $m = 1$, $\ell = 1$, $g = 9.81$, starting from rest at $\theta_0 = 1.0$
# rad, the true energy is $H_0 = -m g \ell \cos(\theta_0)$.

# %%
g = 9.81


def pendulum_energy(theta, omega):
    return 0.5 * omega ** 2 - g * np.cos(theta)


def run_pendulum_verlet(theta0=1.0, omega0=0.0, h=0.05, steps=2000):
    theta = np.zeros(steps + 1)
    omega = np.zeros(steps + 1)
    theta[0], omega[0] = theta0, omega0
    for k in range(steps):
        omega_half = omega[k] - 0.5 * h * g * np.sin(theta[k])
        theta[k + 1] = theta[k] + h * omega_half
        omega[k + 1] = omega_half - 0.5 * h * g * np.sin(theta[k + 1])
    return theta, omega, pendulum_energy(theta, omega)


th_sv, om_sv, H_pend = run_pendulum_verlet(theta0=1.0, h=0.05, steps=2000)
H0_pend = pendulum_energy(1.0, 0.0)
pend_err = np.max(np.abs(H_pend - H0_pend))
assert np.isclose(H0_pend, -5.300366, atol=1e-5)
assert np.isclose(pend_err, 0.025534, atol=1e-5)
print(f"Nonlinear pendulum (h = 0.05, 2000 steps): H_0 = {H0_pend:.4f}, max|H - H_0| = {pend_err:.5f}")
