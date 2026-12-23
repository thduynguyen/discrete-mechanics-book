"""Generate the figures of Part II (Chapters 7 to 12).

Reads the data files that the notebooks of Chapters 8, 9 and 12 write:
    python3 tools/nb.py chapter08_examples chapter09_examples chapter12_examples
    python3 tools/src/fig_part2.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bookfig import Axes, Figure, BLUE, RED, GREEN, INK, MUTED, GRID


def box_points(center, sides, angle):
    """The corners of a rectangle turned by `angle` (screen y down)."""
    c, s = math.cos(angle), math.sin(angle)
    a, b = sides[0] / 2, sides[1] / 2
    return [(center[0] + c * x + s * y, center[1] - s * x + c * y)
            for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))]


def body_frame():
    """The same motion described in the world frame and in the body frame."""
    fig = Figure(780, 350)
    # Left panel: world frame, three successive poses.
    fig.text((195, 28), "World frame: velocity turns with the block",
             size=15, weight="bold")
    origin = (32, 322)
    fig.arrow(origin, (82, 322), MUTED, width=1.6, head=8)
    fig.arrow(origin, (32, 272), MUTED, width=1.6, head=8)
    fig.text((90, 326), "world axes", fill=MUTED, size=13, anchor="start")
    center = (195, 300)
    for k, phi in enumerate((-0.75, 0.0, 0.75)):
        spot = (center[0] + 170 * math.sin(phi), center[1] - 170 * math.cos(phi))
        fig.polygon(box_points(spot, (86, 40), -phi), fill="#eef2f7",
                    stroke=INK, width=1.8)
        d = (math.cos(phi), math.sin(phi))
        fig.arrow(spot, (spot[0] + 72 * d[0], spot[1] + 72 * d[1]), BLUE,
                  width=3.2)
        fig.circle(spot, 3.5, fill=INK)
    fig.text((195, 98), "q̇", fill=BLUE, size=16, weight="bold")
    fig.lines((195, 240), ["three times, three directions"], fill=MUTED,
              size=13)

    fig.line((390, 20), (390, 335), stroke=GRID, width=1.2)

    # Right panel: body frame, one block and one constant velocity.
    fig.text((585, 28), "Body frame: velocity stays constant", size=15,
             weight="bold")
    spot = (570, 175)
    fig.polygon(box_points(spot, (150, 70), 0.0), fill="#eef2f7", stroke=INK,
                width=1.8)
    fig.arrow(spot, (spot[0], spot[1] - 78), MUTED, width=1.6, head=8)
    fig.arrow(spot, (spot[0] + 128, spot[1]), BLUE, width=3.2)
    fig.circle(spot, 3.5, fill=INK)
    fig.text((spot[0] + 86, spot[1] - 12), "v = q^{-1} q̇", fill=BLUE,
             size=16, weight="bold", anchor="start")
    fig.text((spot[0] + 10, spot[1] - 68), "body axes", fill=MUTED, size=13,
             anchor="start")
    fig.lines((585, 262), ["three times, one vector"], fill=MUTED, size=13)
    fig.save(
        "BodyFrameVelocity.svg",
        "The velocity of a turning block in the world and in the body frame",
        "Left: a block shown at three times along a circular path; its "
        "velocity arrow points in a different direction each time. Right: "
        "the same block drawn in its own axes, where the velocity is one "
        "constant arrow.",
    )


def momentum_sphere():
    """Paths of the body momentum on the sphere |p| = const."""
    data = np.load(os.path.join(HERE, "fig_chapter08.npz"))
    fig = Figure(780, 400)
    center, radius = (215, 210), 165
    # View direction and the two screen axes.
    view = np.array([0.62, 0.55, 0.56])
    view /= np.linalg.norm(view)
    right = np.cross([0.0, 0.0, 1.0], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)

    def px(p):
        return (center[0] + radius * float(p @ right),
                center[1] - radius * float(p @ up))

    fig.circle(center, radius, fill="#f6f8fa", stroke=MUTED, width=1.4)
    groups = {}
    for i, curve in enumerate(data["curves"]):
        kind = i % 6
        color = {0: BLUE, 1: BLUE, 2: GREEN, 3: GREEN, 4: RED, 5: BLUE}[kind]
        depth = curve @ view
        groups.setdefault(color, []).append((curve, depth))
    for hidden in (True, False):
        for color, curves in groups.items():
            for curve, depth in curves:
                segment = []
                for point, d in zip(curve, depth):
                    if (d < 0) == hidden:
                        segment.append(px(point))
                    elif segment:
                        if len(segment) > 1:
                            fig.polyline(
                                segment, stroke=GRID if hidden else color,
                                width=1.2 if hidden else 2.2)
                        segment = []
                if len(segment) > 1:
                    fig.polyline(segment, stroke=GRID if hidden else color,
                                 width=1.2 if hidden else 2.2)
    for axis, name, color in ((np.array([1.0, 0, 0]), "long axis", BLUE),
                              (np.array([0, 1.0, 0]), "middle axis", RED),
                              (np.array([0, 0, 1.0]), "short axis", GREEN)):
        tip, base = px(1.32 * axis), px(axis)
        fig.arrow(base, tip, color, width=2.4, head=9)
        fig.circle(base, 4, fill=color, stroke=color)
        dx = 8 if tip[0] > center[0] else -8
        fig.text((tip[0] + (dx if name != "short axis" else 8), tip[1] + 4),
                 name, fill=color, size=14, weight="bold",
                 anchor="end" if dx < 0 and name != "short axis" else "start")
    x = 470
    fig.text((x, 110), "Every path is a level curve of the energy",
             size=15, weight="bold", anchor="start")
    rows = ((BLUE, "around the long axis: a steady tumble"),
            (GREEN, "around the short axis: a steady tumble"),
            (RED, "past the middle axis: the momentum runs"),
            (None, "to the opposite pole and back,"),
            (None, "so the block turns over"))
    for i, (color, label) in enumerate(rows):
        y = 145 + 26 * i - (6 * (i - 2) if i > 2 else 0)
        if color:
            fig.line((x, y - 4), (x + 26, y - 4), stroke=color, width=3)
        fig.text((x + 36, y), label, size=13, anchor="start")
    fig.save(
        "MomentumSphere.svg",
        "Paths of the body momentum of a free block on a sphere",
        "A sphere with three marked axes. Closed curves circle the long axis "
        "and the short axis. One curve starts next to the middle axis, runs "
        "across the sphere to the opposite pole and returns.",
    )


def tumbling_energy():
    """Energy of a free block under two updates."""
    data = np.load(os.path.join(HERE, "fig_chapter09.npz"))
    fig = Figure(820, 340)
    axes = Axes(fig, (70, 40, 790, 270), (0, 20), (0, 3))
    axes.frame((0, 5, 10, 15, 20), (0, 1, 2, 3), "time (s)",
               "energy, as a multiple of the initial energy")
    axes.curve(data["time"], data["semi"], stroke=RED, width=2.6)
    axes.curve(data["time"], data["group"], stroke=BLUE, width=2.6)
    axes.label(8.2, 1.62, "semi-implicit Euler: 2.64 times after 20 s",
               fill=RED, anchor="end")
    axes.label(19.6, 1.0, "variational integrator on the group: within 0.06%",
               fill=BLUE, dy=24, anchor="end")
    fig.save(
        "TumblingEnergy.svg",
        "Energy of a free tumbling block under two updates",
        "Two curves of energy against time over 20 seconds. The curve of the "
        "semi-implicit Euler update rises steadily to 2.64 times the initial "
        "energy. The curve of the variational integrator stays flat at 1.",
    )


def group_step():
    """One step on the group and the momenta at its two ends."""
    fig = Figure(780, 300)
    a, b, c = (110, 205), (390, 120), (670, 205)

    def bow(p, q, lift):
        points = []
        for i in range(41):
            s = i / 40
            x = p[0] + (q[0] - p[0]) * s
            y = p[1] + (q[1] - p[1]) * s - lift * 4 * s * (1 - s)
            points.append((x, y))
        return points

    fig.polyline(bow(a, b, 34), stroke=INK, width=2.4)
    fig.polyline(bow(b, c, 34), stroke=INK, width=2.4)
    for point, name in ((a, "q_{k-1}"), (b, "q_k"), (c, "q_{k+1}")):
        fig.circle(point, 8, fill=INK)
        fig.text((point[0], point[1] + 32), name, size=16, weight="bold")
    fig.text((225, 106), "q_k = q_{k-1} ψ(h v_{k-1})", fill=MUTED, size=14)
    fig.text((560, 106), "q_{k+1} = q_k ψ(h v_k)", fill=MUTED, size=14)
    fig.arrow((318, 84), (372, 97), BLUE, width=3.2)
    fig.arrow((408, 97), (462, 84), GREEN, width=3.2)
    fig.lines((300, 48), ["momentum arriving", "D_2 L_d(q_{k-1}, q_k)"],
              fill=BLUE, size=14, weight="bold")
    fig.lines((492, 48), ["momentum leaving", "−D_1 L_d(q_k, q_{k+1})"],
              fill=GREEN, size=14, weight="bold")
    fig.text((390, 272), "The step equates the two momenta in the body frame "
             "at q_k, plus the impulse of the forces.", size=14)
    fig.save(
        "GroupStep.svg",
        "Two steps on a Lie group and the momenta at their common end",
        "Three configurations joined by two curved segments. Each segment is "
        "the product of a configuration with the image of a velocity. At the "
        "middle configuration, one arrow marks the momentum that arrives and "
        "another the momentum that leaves.",
    )


def varied_path():
    """A displacement that is constant in body axes turns with the body."""
    fig = Figure(780, 330)
    center, inner, outer = (260, 330), 140, 245

    def spot(phi, radius):
        return (center[0] + radius * math.sin(phi),
                center[1] - radius * math.cos(phi))

    def arc(radius, color):
        fig.polyline([spot(-0.72 + 0.036 * i, radius) for i in range(41)],
                     stroke=color, width=1.6, dash="6 5")

    arc(inner, INK)
    arc(outer, RED)
    for phi in (-0.72, 0.72):
        body, varied = spot(phi, inner), spot(phi, outer)
        fig.polygon(box_points(body, (62, 34), -phi), fill="#eef2f7",
                    stroke=INK, width=1.8)
        fig.polygon(box_points(varied, (62, 34), -phi), fill="#ffffff",
                    stroke=RED, width=1.8)
        fig.arrow(body, varied, GREEN, width=2.8)
        fig.circle(body, 3.5, fill=INK)
        side = 14 if phi > 0 else -14
        middle = spot(phi, 0.5 * (inner + outer))
        fig.text((middle[0] + side, middle[1] + 14), "η", fill=GREEN, size=17,
                 weight="bold")
    fig.text((260, 240), "path of the body", size=14, weight="bold")
    fig.text((260, 72), "path of the varied body", fill=RED, size=14,
             weight="bold")
    fig.text((148, 300), "time t", fill=MUTED, size=13)
    fig.text((372, 300), "time t + dt", fill=MUTED, size=13)
    fig.lines((520, 118), ["The offset η is constant in",
                           "the axes of the body, but the",
                           "axes turn. The varied body",
                           "travels a longer path, so its",
                           "velocity differs by ω × η."],
              size=14, anchor="start", leading=23)
    fig.save(
        "VariedPath.svg",
        "A turning body and a varied body at a constant offset",
        "A block moves along an arc and turns with it. A second block stays "
        "at a fixed offset in the axes of the first and moves along a longer "
        "arc.",
    )


def two_groups():
    """The path of the centre of mass in a step on SE(3) and on SO(3) x R^3."""
    fig = Figure(780, 300)
    chord, angle, steps = 108, 1.1, 4
    x0 = 60

    def block(center, turn, color):
        fig.polygon(box_points(center, (44, 24), turn), fill="#eef2f7",
                    stroke=color, width=1.6)

    # A step on SE(3): an arc whose direction turns by `angle`.
    for row, (y, color) in enumerate(((105, RED), (225, BLUE))):
        turn = 0.0
        for k in range(steps):
            start = (x0 + k * chord, y)
            if row == 0:
                radius = chord / (2 * math.sin(angle / 2))
                points = []
                for i in range(31):
                    a = -angle / 2 + angle * i / 30
                    points.append(
                        (start[0] + chord / 2 + radius * math.sin(a),
                         y + radius * (math.cos(angle / 2) - math.cos(a))))
                fig.polyline(points, stroke=color, width=2.6)
            else:
                fig.line(start, (start[0] + chord, y), stroke=color,
                         width=2.6)
        for k in range(steps + 1):
            center = (x0 + k * chord, y)
            block(center, -k * angle, color)
            fig.circle(center, 3.5, fill=INK)
    x = x0 + steps * chord + 60
    fig.lines((x, 84), ["SE(3)", "Each step turns the direction",
                        "of travel with the block."], fill=RED, size=14,
              anchor="start", weight="bold", leading=21)
    fig.lines((x, 214), ["SO(3) × R³", "The centre of mass moves",
                         "in a straight line."], fill=BLUE, size=14,
              anchor="start", weight="bold", leading=21)
    fig.save(
        "TwoGroups.svg",
        "Path of the centre of mass of a spinning block on two groups",
        "Two rows of a block that turns while it moves to the right. In the "
        "upper row, for SE(3), the centre of mass follows an arc in every "
        "step. In the lower row, for the product of SO(3) and R^3, it moves "
        "along a straight line.",
    )


def block_energy_error():
    """Largest energy error of a free block against time, on log axes."""
    data = np.load(os.path.join(HERE, "fig_chapter12.npz"))
    fig = Figure(820, 360)
    axes = Axes(fig, (80, 40, 610, 290), (1, 2000), (1e-7, 1e-2),
                xlog=True, ylog=True)
    axes.frame((1, 10, 100, 1000), (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
               "time (s)", "largest relative energy error so far",
               xnames=("1", "10", "100", "1,000"),
               ynames=("10^{-7}", "10^{-6}", "10^{-5}", "10^{-4}", "10^{-3}",
                       "10^{-2}"))
    rows = (("Cayley", BLUE, None, ("variational,", "Cayley map")),
            ("exponential", GREEN, "7 4", ("variational,",
                                           "exponential map")),
            ("Runge_Kutta", RED, None, ("Runge-Kutta,", "order 4")))
    for (name, color, dash, label), dy in zip(rows, (-8, 0, 6)):
        shown = (data["time"] >= 1) & (data[name] >= 1e-7)
        axes.curve(data["time"][shown], data[name][shown], stroke=color,
                   width=2.6, dash=dash)
        x, y = axes.px(2000, data[name][-1])
        fig.lines((x + 10, y + dy), label, fill=color, size=13,
                  anchor="start", weight="bold", leading=16)
    fig.save(
        "BlockEnergyError.svg",
        "Energy error of a free block over 100,000 steps",
        "Three curves on logarithmic axes. The curves of the two variational "
        "integrators become flat after the first flips. The curve of the "
        "Runge-Kutta method starts lower and rises without end.",
    )


def thrust_flight():
    """Path of a block with a thruster fixed in its body."""
    data = np.load(os.path.join(HERE, "fig_chapter12.npz"))
    fig = Figure(700, 400)
    scale, origin = 138, (110, 352)

    def px(x, z):
        return origin[0] + scale * x, origin[1] - scale * z

    path = data["x"]
    fig.arrow(origin, px(2.1, 0), MUTED, width=1.4, head=8)
    fig.arrow(origin, px(0, 2.45), MUTED, width=1.4, head=8)
    fig.text((px(2.1, 0)[0] + 8, origin[1] + 5), "x", fill=MUTED, size=14,
             anchor="start")
    fig.text((origin[0] - 14, px(0, 2.4)[1] + 4), "z", fill=MUTED, size=14)
    fig.polyline([px(p[0], p[2]) for p in path], stroke=INK, width=1.8,
                 dash="6 5")
    for k, (R, p) in enumerate(zip(data["R"], path[::10])):
        if k == 1:          # overlaps the first pose
            continue
        spot = px(p[0], p[2])
        up = (R[0, 2], R[2, 2])
        angle = math.atan2(R[2, 0], R[0, 0])
        tip = (spot[0] + 44 * up[0], spot[1] - 44 * up[1])
        fig.arrow(spot, tip, RED, width=2.8)
        fig.polygon(box_points(spot, (52, 18), angle), fill="#eef2f7",
                    stroke=INK, width=1.6)
        fig.circle(spot, 3, fill=INK)
    fig.lines((430, 120), ["The thrust (red) is constant in the",
                           "axes of the block. A small torque",
                           "turns the block by 1 rad in 1 s,",
                           "and the thrust turns with it."],
              size=14, anchor="start", leading=22)
    fig.text((430, 236), "drawn at 0, 0.4, 0.6, 0.8 and 1 s", size=13,
             fill=MUTED, anchor="start")
    fig.save(
        "ThrustFlight.svg",
        "Flight of a block with a thruster",
        "A block drawn at five times along a curved path that rises and bends "
        "to the right. A red arrow along the short axis of the block shows "
        "the thrust and turns with the block.",
    )


if __name__ == "__main__":
    block_energy_error()
    thrust_flight()
    two_groups()
    body_frame()
    varied_path()
    momentum_sphere()
    tumbling_energy()
    group_step()
