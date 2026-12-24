"""Generate the figures of Chapter 2: nudged paths and the constant nudge.

    python3 tools/src/fig_chapter02.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bookfig import Figure, Axes, BLUE, RED, GREEN, INK, MUTED, GRID


def path_variation():
    """The time derivative follows one path; the variation crosses paths."""
    fig = Figure(780, 390)
    axes = Axes(fig, (50, 40, 600, 335), (0.0, 1.0), (0.0, 2.4))
    left, top, right, bottom = axes.box
    fig.rect(left, top, right - left, bottom - top, fill="#fafbfc",
             stroke=GRID, width=1.0)
    times = [i / 80 for i in range(81)]

    def x(t, s):
        """Position on the path whose nudge is the fraction s of the largest."""
        return 0.4 + 1.2 * t - 0.8 * t**2 + s * (0.5 + 0.9 * t)

    def velocity(t, s):
        return 1.2 - 1.6 * t + 0.9 * s

    for s in (1 / 3, 2 / 3, 1.0):
        axes.curve(times, [x(t, s) for t in times], stroke=MUTED, width=1.6,
                   dash="6 4")
    axes.curve(times, [x(t, 0) for t in times], stroke=BLUE, width=3.2)

    t0, dt = 0.4, 0.24
    fig.line(axes.px(t0, 0), axes.px(t0, x(t0, 0)), stroke=MUTED, width=1.2,
             dash="2 4")
    p, q = axes.px(t0, x(t0, 0)), axes.px(t0, x(t0, 1))
    for s in (0, 1):
        fig.arrow(axes.px(t0, x(t0, s)),
                  axes.px(t0 + dt, x(t0, s) + dt * velocity(t0, s)),
                  stroke=INK, width=2.4)
    fig.arrow(p, (q[0], q[1] + 6), stroke=RED, width=3.0, head=12)
    fig.circle(p, 5.5, fill=BLUE, stroke=BLUE)
    fig.circle(q, 5.5, fill="#ffffff", stroke=MUTED, width=2)

    fig.text((p[0] + 8, p[1] + 24), "x(t)", fill=BLUE, size=16,
             anchor="start", weight="bold")
    fig.text((q[0] - 8, q[1] - 14), "x_ε(t)", fill=MUTED, size=16,
             anchor="end", weight="bold")
    fig.text((p[0] - 12, (p[1] + q[1]) / 2 + 5), "ε δx", fill=RED, size=17,
             anchor="end", weight="bold")
    end = axes.px(t0 + dt, x(t0, 0) + dt * velocity(t0, 0))
    fig.text((end[0] + 6, end[1] - 8), "ẋ", size=17, anchor="start",
             weight="bold")
    end = axes.px(t0 + dt, x(t0, 1) + dt * velocity(t0, 1))
    fig.text((end[0] - 8, end[1] - 14), "ẋ + ε δẋ", size=17, anchor="end",
             weight="bold")

    y = axes.px(1, x(1, 0))[1]
    fig.text((right + 12, y - 2), "actual path x", fill=BLUE, size=14,
             anchor="start", weight="bold")
    fig.text((right + 12, y + 17), "(ε = 0)", fill=BLUE, size=13,
             anchor="start")
    y = axes.px(1, x(1, 1))[1]
    fig.text((right + 12, y + 5), "nudged path x_ε", fill=MUTED, size=14,
             anchor="start", weight="bold")
    fig.text((p[0], bottom + 20), "t", fill=INK, size=14)
    fig.text(((left + right) / 2, bottom + 44), "time", fill=INK, size=13)
    fig.text((left, top - 10), "position", fill=INK, size=13, anchor="start")

    fig.save(
        "PathVariation.svg",
        "The time derivative follows one path and the variation crosses "
        "paths",
        "Position against time for an actual path, drawn solid, and three "
        "nudged paths, drawn dashed above it. At one time t, a vertical "
        "arrow labelled epsilon delta x leads from the actual path to the "
        "outermost nudged path. Arrows along the two paths show their "
        "velocities; the nudged path is steeper.",
    )


def vector_label(fig, pos):
    """The label "ε a" with a small arrow over the a."""
    x, y = pos
    fig.text((x, y), "ε", fill=RED, size=17, anchor="start", weight="bold")
    fig.text((x + 13, y), "a", fill=RED, size=17, anchor="start",
             weight="bold")
    fig.arrow((x + 12, y - 14), (x + 25, y - 14), stroke=RED, width=1.4,
              head=5)


def spring(p, q, coils=6, half_width=7):
    """The corner points of a zigzag spring from p to q."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    length = (dx * dx + dy * dy) ** 0.5
    nx, ny = -dy / length, dx / length
    points = [p]
    for i in range(2 * coils):
        s = 0.15 + 0.7 * (i + 0.5) / (2 * coils)
        side = half_width if i % 2 else -half_width
        points.append((p[0] + s * dx + side * nx, p[1] + s * dy + side * ny))
    return points + [q]


def constant_nudge():
    """A constant nudge changes neither the velocities nor the shape."""
    fig = Figure(860, 390)

    axes = Axes(fig, (30, 60, 410, 335), (0.0, 1.0), (0.0, 2.0))
    left, top, right, bottom = axes.box
    fig.rect(left, top, right - left, bottom - top, fill="#fafbfc",
             stroke=GRID, width=1.0)
    fig.text(((left + right) / 2, 24), "One particle over time", size=15,
             weight="bold")
    times = [i / 80 for i in range(81)]
    shift = 0.75

    def x(t):
        return 0.3 + 1.5 * t - 1.0 * t**2

    axes.curve(times, [x(t) + shift for t in times], stroke=MUTED, width=2.0,
               dash="6 4")
    axes.curve(times, [x(t) for t in times], stroke=BLUE, width=3.2)
    for t in (0.1, 0.35, 0.85):
        p, q = axes.px(t, x(t)), axes.px(t, x(t) + shift)
        fig.arrow(p, (q[0], q[1] + 1), stroke=RED, width=2.6, head=11)
    t0, dt = 0.35, 0.26
    for s in (0, shift):
        end = axes.px(t0 + dt, x(t0) + s + dt * (1.5 - 2.0 * t0))
        fig.arrow(axes.px(t0, x(t0) + s), end, stroke=INK, width=2.4)
        fig.text((end[0] + 4, end[1] - 8), "ẋ_i", size=16, anchor="start",
                 weight="bold")
    p = axes.px(0.1, x(0.1) + shift / 2)
    vector_label(fig, (p[0] + 9, p[1] + 5))
    p = axes.px(0.62, x(0.62))
    fig.text((p[0], p[1] + 30), "actual path", fill=BLUE, size=14,
             weight="bold")
    p = axes.px(0.8, x(0.8) + shift)
    fig.text((p[0], p[1] - 14), "nudged path", fill=MUTED, size=14,
             weight="bold")
    fig.text((left, top - 10), "position", size=13, anchor="start")
    fig.text(((left + right) / 2, bottom + 24), "time", size=13)

    fig.rect(450, top, 380, bottom - top, fill="#fafbfc", stroke=GRID,
             width=1.0)
    fig.text((640, 24), "The whole robot at one time", size=15,
             weight="bold")
    joints = [(540, 305), (505, 235), (590, 205), (690, 270)]
    offset = (110, -105)
    moved = [(px + offset[0], py + offset[1]) for px, py in joints]
    for points, color, dash in ((moved, MUTED, "6 4"), (joints, BLUE, None)):
        fig.polyline(spring(points[0], points[3]), stroke=GREEN, width=2.0)
        fig.polyline(points, stroke=color, width=5 if dash is None else 3,
                     dash=dash)
    for p, q in zip(joints, moved):
        fig.arrow(p, q, stroke=RED, width=2.4, head=11)
    for p, q in zip(joints, moved):
        fig.circle(p, 6, fill=BLUE, stroke=BLUE)
        fig.circle(q, 6, fill="#ffffff", stroke=MUTED, width=2)
    vector_label(fig, (518, 172))
    fig.text((625, 322), "actual robot", fill=BLUE, size=14, weight="bold")
    fig.text((765, 100), "nudged robot", fill=MUTED, size=14, weight="bold")
    fig.text((640, bottom + 24), "space", size=13)

    fig.save(
        "ConstantNudge.svg",
        "A constant nudge changes neither the velocities nor the shape",
        "Left: position against time for one particle; the nudged path is "
        "the actual path shifted by the same amount at every time, and the "
        "velocity arrows on both are equal. Right: a robot of three links "
        "with a spring, and a dashed copy shifted by the same arrow at every "
        "joint; the spring has the same length in both.",
    )


if __name__ == "__main__":
    path_variation()
    constant_nudge()
