"""Generate Figure 6.1: energy error of the double pendulum over time.

Reads tools/src/fig_chapter06.npz, which the notebook of Chapter 6 writes:
    python3 tools/nb.py chapter06_examples
    python3 tools/src/fig_chapter06.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bookfig import Figure, BLUE, RED, INK, MUTED, GRID


def main():
    data = np.load(os.path.join(HERE, "fig_chapter06.npz"))
    time, midpoint, rk4 = data["time"], data["midpoint"], data["rk4"]

    fig = Figure(820, 340)
    left, right, top, bottom = 70, 790, 30, 280
    t_max, e_max = 1000.0, 0.30

    def to_px(t, e):
        return (left + (right - left) * t / t_max,
                bottom - (bottom - top) * e / e_max)

    fig.rect(left, top, right - left, bottom - top, fill="#fafbfc",
             stroke=GRID, width=1.0)
    for e in (0.0, 0.1, 0.2, 0.3):
        y = to_px(0, e)[1]
        fig.line((left, y), (right, y), stroke=GRID, width=1.0)
        fig.text((left - 8, y + 4), f"{e:.1f}", fill=MUTED, size=12,
                 anchor="end")
    for t in (0, 200, 400, 600, 800, 1000):
        x = to_px(t, 0)[0]
        fig.line((x, bottom), (x, bottom + 5), stroke=MUTED, width=1.0)
        fig.text((x, bottom + 20), str(t), fill=MUTED, size=12)

    fig.polyline([to_px(t, e) for t, e in zip(time, midpoint)], stroke=BLUE,
                 width=2.2)
    fig.polyline([to_px(t, e) for t, e in zip(time, rk4)], stroke=RED,
                 width=2.2)

    fig.text(((left + right) / 2, bottom + 44), "time", fill=INK, size=13)
    fig.text((left, top - 10), "largest energy error per window", fill=INK,
             size=13, anchor="start")
    x, y = to_px(20, 0.255)
    fig.text((x, y), "midpoint discrete Lagrangian", fill=BLUE, size=13,
             anchor="start")
    fig.text((right - 150, to_px(850, 0.24)[1] - 24), "Runge-Kutta", fill=RED,
             size=13, anchor="end")

    fig.save(
        "DoublePendulumEnergy.svg",
        "Energy error of the double pendulum under two integrators",
        "The energy error of the variational integrator stays near 0.21 for "
        "the whole run, while the error of the fourth-order Runge-Kutta "
        "method grows linearly from 0 to 0.28 and exceeds it after about "
        "three quarters of the run.",
    )


if __name__ == "__main__":
    main()
