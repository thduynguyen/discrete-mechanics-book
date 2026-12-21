"""Generate the figures of Chapter 1, Section 1: the pendulum under
Newton's second law.

    python3 tools/src/fig_chapter01.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bookfig import Figure, BLUE, RED, GREEN, INK, MUTED, GRID

ANGLE = math.radians(38)
LENGTH = 170


def arrow(fig, p0, p1, stroke, width=2.4, head=10, dash=None):
    """A line from p0 to p1 with a filled arrow head at p1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    norm = math.hypot(dx, dy)
    ux, uy = dx / norm, dy / norm
    base = (p1[0] - head * ux, p1[1] - head * uy)
    fig.line(p0, base, stroke=stroke, width=width, dash=dash)
    left = (base[0] - 0.45 * head * uy, base[1] + 0.45 * head * ux)
    right = (base[0] + 0.45 * head * uy, base[1] - 0.45 * head * ux)
    fig.add(f'<polygon points="{p1[0]:.2f},{p1[1]:.2f} {left[0]:.2f},'
            f'{left[1]:.2f} {right[0]:.2f},{right[1]:.2f}" fill="{stroke}"/>')


def arc(fig, center, radius, start, end, stroke, width=1.5, dash=None):
    """An arc of a circle; angles in radians from the downward vertical."""
    steps = 40
    points = []
    for i in range(steps + 1):
        a = start + (end - start) * i / steps
        points.append((center[0] + radius * math.sin(a),
                       center[1] + radius * math.cos(a)))
    fig.polyline(points, stroke=stroke, width=width, dash=dash)


def pendulum(fig, pivot):
    """Ceiling, rod and mass; returns the position of the mass."""
    mass = (pivot[0] + LENGTH * math.sin(ANGLE),
            pivot[1] + LENGTH * math.cos(ANGLE))
    fig.line((pivot[0] - 45, pivot[1]), (pivot[0] + 45, pivot[1]),
             stroke=INK, width=3)
    for i in range(-4, 5):
        x = pivot[0] + 10 * i
        fig.line((x, pivot[1]), (x + 7, pivot[1] - 8), stroke=MUTED, width=1)
    fig.line(pivot, mass, stroke=INK, width=3)
    fig.circle(pivot, 4, fill=INK)
    return mass


def forces():
    fig = Figure(640, 340)
    pivot = (250, 50)
    arc(fig, pivot, LENGTH, -0.9, 0.95, stroke=GRID, width=1.5, dash="5 5")
    mass = pendulum(fig, pivot)

    # Tension: along the rod, toward the pivot.
    ux, uy = -math.sin(ANGLE), -math.cos(ANGLE)
    arrow(fig, mass, (mass[0] + 85 * ux, mass[1] + 85 * uy), RED, width=3.5)
    # Gravity: straight down.
    arrow(fig, mass, (mass[0], mass[1] + 85), BLUE, width=3.5)
    fig.circle(mass, 13, fill="#f6f8fa", stroke=INK, width=2)
    fig.text((mass[0], mass[1] + 5), "m", size=14)

    fig.text((mass[0] + 22, mass[1] + 60), "gravity  m g", fill=BLUE, size=15,
             anchor="start", weight="bold")
    fig.text((mass[0] + 22, mass[1] + 80), "known", fill=BLUE, size=14,
             anchor="start")
    fig.text((mass[0] + 12, mass[1] - 70), "tension  τ", fill=RED, size=15,
             anchor="start", weight="bold")
    fig.text((mass[0] + 12, mass[1] - 50), "unknown", fill=RED, size=14,
             anchor="start")
    fig.text((pivot[0] + 30, pivot[1] + 80), "rod, length ℓ", fill=MUTED,
             size=13, anchor="end")
    fig.text((pivot[0] - 130, pivot[1] + 205), "the rod keeps the mass",
             fill=MUTED, size=13)
    fig.text((pivot[0] - 130, pivot[1] + 223), "on this circle", fill=MUTED,
             size=13)
    fig.save(
        "PendulumForces.svg",
        "Forces on the mass of a pendulum",
        "A mass hangs on a rod from a pivot. Gravity pulls it straight down "
        "and is known. The rod pulls it toward the pivot with a tension that "
        "is unknown. A dashed circle marks the positions that the rod allows.",
    )


def coordinates():
    fig = Figure(760, 330)

    # Left panel: Cartesian coordinates.
    pivot = (170, 60)
    fig.text((170, 24), "Cartesian: two numbers and a constraint", size=15,
             weight="bold")
    arrow(fig, (pivot[0] - 110, pivot[1]), (pivot[0] + 160, pivot[1]), MUTED,
          width=1.5, head=8)
    arrow(fig, (pivot[0], pivot[1] + 215), (pivot[0], pivot[1] - 28), MUTED,
          width=1.5, head=8)
    fig.text((pivot[0] + 168, pivot[1] + 5), "x", fill=MUTED, size=14,
             anchor="start")
    fig.text((pivot[0] + 10, pivot[1] - 22), "y", fill=MUTED, size=14,
             anchor="start")
    mass = pendulum(fig, pivot)
    fig.line(mass, (mass[0], pivot[1]), stroke=BLUE, width=1.8, dash="5 4")
    fig.line(mass, (pivot[0], mass[1]), stroke=BLUE, width=1.8, dash="5 4")
    fig.circle(mass, 11, fill="#f6f8fa", stroke=INK, width=2)
    fig.text((mass[0] + 18, mass[1] + 5), "(x, y)", fill=BLUE, size=15,
             anchor="start", weight="bold")
    fig.text((170, 310), "x² + y² = ℓ²  must hold at all times", fill=MUTED,
             size=14)

    fig.line((380, 20), (380, 315), stroke=GRID, width=1.2)

    # Right panel: the angle.
    pivot = (570, 60)
    fig.text((570, 24), "Angle: one number, no constraint", size=15,
             weight="bold")
    fig.line(pivot, (pivot[0], pivot[1] + 200), stroke=MUTED, width=1.5,
             dash="5 4")
    mass = pendulum(fig, pivot)
    arc(fig, pivot, 70, 0.0, ANGLE, stroke=GREEN, width=2.5)
    fig.circle(mass, 11, fill="#f6f8fa", stroke=INK, width=2)
    fig.text((pivot[0] + 26, pivot[1] + 92), "θ", fill=GREEN, size=18,
             weight="bold")
    fig.text((570, 310), "every θ is an allowed position", fill=MUTED,
             size=14)

    fig.save(
        "PendulumCoordinates.svg",
        "Two descriptions of the position of a pendulum",
        "Left: the position of the mass as two Cartesian coordinates x and "
        "y, which must stay on a circle. Right: the same position as one "
        "angle from the downward vertical.",
    )


def bowl_panel(fig, origin, x0, title, verdict, verdict_color):
    """A ball in a parabolic bowl at horizontal offset x0 from the bottom."""
    curve = 0.0042
    width = 150

    def surface(x):
        return (origin[0] + x, origin[1] - curve * x * x)

    fig.text((origin[0], origin[1] - 215), title, size=15, weight="bold")
    fig.polyline([surface(x) for x in range(-width, width + 1, 5)],
                 stroke=INK, width=3)
    # Unit tangent and inward normal of the surface at x0 (screen y is down).
    slope = -2 * curve * x0
    norm = math.hypot(1.0, slope)
    tangent = (1 / norm, slope / norm)
    normal = (tangent[1], -tangent[0])
    if normal[1] > 0:
        normal = (-normal[0], -normal[1])
    radius = 14
    contact = surface(x0)
    center = (contact[0] + radius * normal[0], contact[1] + radius * normal[1])

    # Allowed displacement: along the surface, both ways.
    reach = 62
    for sign in (1, -1):
        arrow(fig, center, (center[0] + sign * reach * tangent[0],
                            center[1] + sign * reach * tangent[1]),
              GREEN, width=2.5, head=9)
    arrow(fig, center, (center[0] + 80 * normal[0], center[1] + 80 * normal[1]),
          RED, width=3.5)
    arrow(fig, center, (center[0], center[1] + 80), BLUE, width=3.5)
    fig.circle(center, radius, fill="#f6f8fa", stroke=INK, width=2)

    tip = (center[0] + 80 * normal[0], center[1] + 80 * normal[1])
    fig.text((tip[0] + 10, tip[1] - 4), "push of the bowl", fill=RED, size=14,
             anchor="start", weight="bold")
    fig.text((center[0] + 12, center[1] + 78), "gravity", fill=BLUE, size=14,
             anchor="start", weight="bold")
    end = (center[0] - reach * tangent[0], center[1] - reach * tangent[1])
    fig.text((end[0] + 6, end[1] - 16), "δx", fill=GREEN, size=16, anchor="end",
             weight="bold")
    fig.text((origin[0], origin[1] + 125), verdict, fill=verdict_color,
             size=14)


def ball_in_bowl():
    fig = Figure(780, 380)
    bowl_panel(fig, (195, 235), 95, "On the slope",
               "gravity does work along δx: no rest", MUTED)
    fig.line((390, 20), (390, 365), stroke=GRID, width=1.2)
    bowl_panel(fig, (585, 235), 0, "At the bottom",
               "gravity is at a right angle to δx: rest", MUTED)
    fig.save(
        "BallInBowl.svg",
        "A ball in a bowl, on the slope and at the bottom",
        "Two drawings of a ball in a bowl with gravity pointing down, the "
        "push of the bowl at a right angle to the surface, and an allowed "
        "displacement along the surface. On the slope, gravity has a "
        "component along the displacement. At the bottom it has none.",
    )


def potential_landscape():
    fig = Figure(800, 400)

    # Left panel: a potential energy V(x) in one dimension.
    fig.text((200, 26), "One dimension: V(x) as a landscape", size=15,
             weight="bold")
    left, right, base, top = 45, 355, 300, 70

    def V(u):
        return u ** 4 - 2 * u ** 2

    def dV(u):
        return 4 * u ** 3 - 4 * u

    def to_px(u):
        x = left + (right - left) * (u + 1.6) / 3.2
        y = base - (base - top) * (V(u) + 1.0) / 2.6
        return (x, y)

    arrow(fig, (left - 10, base + 28), (right + 15, base + 28), MUTED,
          width=1.5, head=8)
    fig.text((right + 20, base + 33), "x", fill=MUTED, size=14,
             anchor="start")
    arrow(fig, (left - 10, base + 28), (left - 10, top - 15), MUTED,
          width=1.5, head=8)
    fig.text((left - 4, top - 14), "V", fill=MUTED, size=14, anchor="start")
    fig.polyline([to_px(-1.6 + 3.2 * i / 160) for i in range(161)],
                 stroke=INK, width=3)
    for u in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        point = to_px(u)
        force = -dV(u)
        if abs(force) > 1e-9:
            length = max(-70, min(70, 16 * force))
            arrow(fig, point, (point[0] + length, point[1]), BLUE, width=3,
                  head=9)
        fig.circle(point, 5.5, fill="#f6f8fa", stroke=INK, width=1.8)
    fig.text((to_px(-1.0)[0], to_px(-1.0)[1] + 24), "flat: no force",
             fill=MUTED, size=13)
    fig.text((to_px(0.0)[0], to_px(0.0)[1] - 14), "flat: no force",
             fill=MUTED, size=13)
    fig.text((to_px(1.5)[0] - 78, to_px(1.5)[1] - 12), "steep: large force",
             fill=BLUE, size=13)
    fig.text((200, 372), "force = −dV/dx, pointing downhill", fill=BLUE,
             size=14, weight="bold")

    fig.line((400, 20), (400, 385), stroke=GRID, width=1.2)

    # Right panel: level lines of V(x, y) and the force -grad V.
    fig.text((600, 26), "Two dimensions: V(x, y) seen from above", size=15,
             weight="bold")
    center = (600, 195)
    a, b = 1.5, 1.0   # V = (x / a)^2 + (y / b)^2
    for level, shade in ((30, "#8c959f"), (55, "#a6aeb7"), (80, "#bfc6cd"),
                         (105, "#d0d7de")):
        fig.polyline([(center[0] + a * level * math.cos(t * math.pi / 40),
                       center[1] + b * level * math.sin(t * math.pi / 40))
                      for t in range(81)], stroke=shade, width=1.6)
    for level in (55, 105):
        for k in range(8):
            t = k * math.pi / 4 + 0.3
            x, y = a * level * math.cos(t), b * level * math.sin(t)
            gx, gy = 2 * x / a ** 2, 2 * y / b ** 2
            scale = 0.23
            start = (center[0] + x, center[1] + y)
            arrow(fig, start, (start[0] - scale * gx, start[1] - scale * gy),
                  BLUE, width=2.4, head=8)
    fig.circle(center, 4, fill=INK)
    fig.text((center[0], center[1] - 10), "lowest V", fill=INK, size=13)
    fig.text((center[0] + 118, center[1] - 118), "lines of equal V",
             fill=MUTED, size=13)
    fig.text((600, 372), "force = −∇V, across the lines, toward lower V",
             fill=BLUE, size=14, weight="bold")

    fig.save(
        "PotentialLandscape.svg",
        "A potential energy and the force as its negative gradient",
        "Left: a curve of potential energy against position with two "
        "valleys and a hill; arrows show the force pointing downhill, "
        "longer where the curve is steeper and absent where it is flat. "
        "Right: closed level lines of a potential energy in the plane, "
        "with force arrows crossing the lines toward the lowest point.",
    )


def two_eulers():
    """The pendulum angle over time under the two Euler methods."""
    import numpy as np
    data = np.load(os.path.join(HERE, "fig_chapter01.npz"))
    fig = Figure(820, 360)
    left, right, top, bottom = 70, 790, 40, 300
    t_max, a_max = 20.0, 2.5

    def to_px(t, a):
        return (left + (right - left) * t / t_max,
                (top + bottom) / 2 - (bottom - top) / 2 * a / a_max)

    fig.rect(left, top, right - left, bottom - top, fill="#fafbfc",
             stroke=GRID, width=1.0)
    for a in (-2, -1, 0, 1, 2):
        y = to_px(0, a)[1]
        fig.line((left, y), (right, y), stroke=GRID, width=1.0,
                 dash=None if a == 0 else "4 4")
        fig.text((left - 8, y + 4), str(a), fill=MUTED, size=12, anchor="end")
    for t in (0, 5, 10, 15, 20):
        x = to_px(t, 0)[0]
        fig.line((x, bottom), (x, bottom + 5), stroke=MUTED, width=1.0)
        fig.text((x, bottom + 20), str(t), fill=MUTED, size=12)
    fig.polyline([to_px(t, a) for t, a in zip(data["time"], data["explicit"])],
                 stroke=RED, width=2.0)
    fig.polyline([to_px(t, a) for t, a in zip(data["time"], data["semi"])],
                 stroke=BLUE, width=2.0)
    fig.text(((left + right) / 2, bottom + 44), "time (s)", fill=INK, size=13)
    fig.text((left, top - 12), "angle (rad)", fill=INK, size=13,
             anchor="start")
    fig.text((left + 12, top + 18), "explicit Euler: the swing grows",
             fill=RED, size=14, anchor="start", weight="bold")
    fig.text((left + 12, bottom - 10),
             "semi-implicit Euler: the swing stays at 1 rad", fill=BLUE,
             size=14, anchor="start", weight="bold")
    fig.save(
        "TwoEulerMethods.svg",
        "The angle of a pendulum under two discretizations",
        "Two oscillating curves of angle against time over 20 seconds. The "
        "curve of the explicit Euler method grows from a swing of 1 radian "
        "to more than 2 radians. The curve of the semi-implicit Euler "
        "method keeps a swing of 1 radian.",
    )


def stationary_action():
    """True and varied paths of the pendulum, and the action against the
    size of the variation."""
    import numpy as np
    data = np.load(os.path.join(HERE, "fig_chapter01_action.npz"))
    fig = Figure(820, 380)

    # Left panel: paths between the same two ends.
    fig.text((205, 26), "Paths between the same two ends", size=15,
             weight="bold")
    left, right, top, bottom = 55, 365, 55, 300

    def to_px(t, a):
        return (left + (right - left) * t,
                bottom - (bottom - top) * (a + 1.1) / 2.6)

    fig.rect(left, top, right - left, bottom - top, fill="#fafbfc",
             stroke=GRID, width=1.0)
    for eps in (0.3, 0.15, -0.15, -0.3):
        fig.polyline([to_px(t, a + eps * b) for t, a, b in
                      zip(data["t"], data["true"], data["bump"])],
                     stroke=MUTED, width=1.4, dash="5 4")
    fig.polyline([to_px(t, a) for t, a in zip(data["t"], data["true"])],
                 stroke=BLUE, width=3.2)
    for t, a in ((data["t"][0], data["true"][0]),
                 (data["t"][-1], data["true"][-1])):
        fig.circle(to_px(t, a), 5.5, fill=INK)
    fig.text(to_px(0.45, 0.62), "varied paths", fill=MUTED, size=13,
             anchor="start")
    fig.text(to_px(0.30, -0.42), "true motion", fill=BLUE, size=14,
             anchor="end", weight="bold")
    fig.text(((left + right) / 2, bottom + 24), "time", fill=INK, size=13)
    fig.text((left, top - 8), "angle", fill=INK, size=13, anchor="start")

    fig.line((410, 20), (410, 365), stroke=GRID, width=1.2)

    # Right panel: the change of the action against the size of the variation.
    fig.text((615, 26), "Action of each path", size=15, weight="bold")
    left, right = 465, 775
    c_max = float(data["change"].max())

    def to_px2(e, c):
        return (left + (right - left) * (e + 0.3) / 0.6,
                bottom - 25 - (bottom - top - 45) * c / c_max)

    fig.rect(left, top, right - left, bottom - top, fill="#fafbfc",
             stroke=GRID, width=1.0)
    fig.polyline([to_px2(e, c) for e, c in
                  zip(data["epsilons"], data["change"])], stroke=INK,
                 width=3)
    zero = to_px2(0.0, 0.0)
    fig.line((zero[0] - 55, zero[1]), (zero[0] + 55, zero[1]), stroke=BLUE,
             width=2.2, dash="5 4")
    fig.circle(zero, 6, fill=BLUE, stroke=BLUE)
    fig.line((zero[0], zero[1] - 10), (zero[0], top + 44), stroke=BLUE,
             width=1.2)
    fig.text((zero[0], top + 34), "true motion: the curve is flat",
             fill=BLUE, size=14, weight="bold")
    fig.text(((left + right) / 2, bottom + 24),
             "size of the variation (0 = true motion)", fill=INK, size=13)
    fig.text((left, top - 8), "action", fill=INK, size=13, anchor="start")

    fig.save(
        "StationaryAction.svg",
        "The action is stationary at the true motion",
        "Left: the true motion of a pendulum over one second as a solid "
        "curve, and four dashed varied paths with the same two ends. "
        "Right: the action of each path against the size of the variation, "
        "a curve that is flat at zero, the true motion.",
    )

def momentum_exchange():
    """Two bodies at rest push each other apart: the momenta cancel."""
    fig = Figure(780, 330)
    big, small = 34, 20
    y = 150
    titles = ["Before: both at rest", "During the push", "After"]
    centers = [130, 390, 650]
    for cx, title in zip(centers, titles):
        fig.text((cx, 34), title, size=15, weight="bold")
        fig.line((cx - 115, y + big + 2), (cx + 115, y + big + 2),
                 stroke=GRID, width=2)
    for cx in (260, 520):
        fig.line((cx, 20), (cx, 315), stroke=GRID, width=1.2)

    def bodies(xb, xs):
        fig.circle((xb, y), big, fill="#f6f8fa", stroke=INK, width=2)
        fig.text((xb, y + 5), "60 kg", size=13)
        fig.circle((xs, y + big - small), small, fill="#f6f8fa", stroke=INK,
                   width=2)
        fig.text((xs, y + big - small + 5), "20", size=13)

    # Before.
    bodies(centers[0] - 20, centers[0] + 34)
    fig.text((centers[0], 262), "total momentum: 0", fill=MUTED, size=14)

    # During: equal and opposite forces.
    xb, xs = centers[1] - 20, centers[1] + 34
    bodies(xb, xs)
    arrow(fig, (xb, y - 52), (xb - 70, y - 52), RED, width=3.5)
    arrow(fig, (xs, y - 52), (xs + 70, y - 52), RED, width=3.5)
    fig.text((centers[1] + 7, y - 70), "equal and opposite pushes", fill=RED,
             size=14, weight="bold")
    fig.text((centers[1], 262), "for the same time", fill=MUTED, size=14)

    # After: equal and opposite momenta.
    xb, xs = centers[2] - 40, centers[2] + 40
    bodies(xb, xs)
    arrow(fig, (xb, y - 52), (xb - 60, y - 52), BLUE, width=3.5)
    arrow(fig, (xs, y - 52), (xs + 60, y - 52), BLUE, width=3.5)
    fig.text((xb - 20, y - 66), "1 m/s", fill=BLUE, size=14, weight="bold")
    fig.text((xs + 22, y - 66), "3 m/s", fill=BLUE, size=14, weight="bold")
    fig.text((centers[2], 262), "momenta: −60 and +60 kg·m/s", fill=BLUE,
             size=14, weight="bold")
    fig.text((centers[2], 284), "total momentum: 0", fill=MUTED, size=14)
    fig.save(
        "MomentumExchange.svg",
        "Two bodies push each other apart and their momenta cancel",
        "Three drawings of a body of 60 kilograms and a body of 20 kilograms "
        "on ice. Before, both are at rest. During the push, equal and "
        "opposite forces act on them. After, the heavy body moves left at 1 "
        "metre per second and the light body moves right at 3 metres per "
        "second, so their momenta are equal and opposite.",
    )


if __name__ == "__main__":
    forces()
    coordinates()
    ball_in_bowl()
    potential_landscape()
    two_eulers()
    stationary_action()
    momentum_exchange()
