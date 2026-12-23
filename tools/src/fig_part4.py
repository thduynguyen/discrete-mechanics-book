"""Generate the figures of Part IV (Chapters 18 to 23).

Reads the data files that the notebooks of Chapters 18, 20, 21 and 23 write:
    python3 tools/nb.py chapter18_examples chapter20_examples \\
        chapter21_examples chapter23_examples
    python3 tools/src/fig_part4.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bookfig import (Axes, Figure, BLUE, RED, GREEN, ORANGE, PURPLE, INK,
                     MUTED, GRID)

PALE_RED, PALE_BLUE, PALE_GREY = "#fbe4e6", "#e2eaf6", "#f0f2f5"


def load(chapter):
    return np.load(os.path.join(HERE, f"fig_chapter{chapter}.npz"))


def ground(fig, x0, x1, y, depth=9):
    """A horizontal floor with hatching below it."""
    fig.rect(x0, y, x1 - x0, depth, fill=PALE_GREY, stroke="none")
    fig.line((x0, y), (x1, y), stroke=INK, width=1.6)


def bouncing_ball():
    """Two events that a force law cannot pass: impacts, the end of sliding."""
    fig = Figure(780, 330)
    fig.text((205, 26), "Height of a ball", size=15, weight="bold")
    axes = Axes(fig, (62, 46, 375, 265), (0, 4.6), (0, 1.12))
    axes.frame([0, 1, 2, 3, 4], [0, 0.5, 1.0], "time (s)", "height (m)")
    g, e = 9.81, 0.8
    first = math.sqrt(2 / g)
    last = first * (1 + e) / (1 - e)
    fig.line(axes.px(last, 0), axes.px(last, 0.62), stroke=RED, width=1.6,
             dash="5 4")
    ts, zs = [0.0], [1.0]
    for t in np.linspace(0, first, 40)[1:]:
        ts.append(t)
        zs.append(1 - 0.5 * g * t * t)
    start, speed = first, e * g * first
    for _ in range(45):
        flight = 2 * speed / g
        for s in np.linspace(0, flight, 24)[1:]:
            ts.append(start + s)
            zs.append(max(speed * s - 0.5 * g * s * s, 0.0))
        fig.line(axes.px(start, 0), axes.px(start, -0.035), stroke=RED,
                 width=1.0)
        start, speed = start + flight, e * speed
    axes.curve(ts + [4.6], zs + [0.0], stroke=BLUE, width=2.2)
    axes.label(last, 0.62, "infinitely many impacts", fill=RED, dx=8, dy=-24,
               anchor="end")
    axes.label(last, 0.62, "before 4.06 s", fill=RED, dx=8, dy=-7,
               anchor="end")
    data = load(18)
    fig.text((655, 26), "Velocity of a sliding block", size=15, weight="bold")
    axes = Axes(fig, (475, 46, 750, 265), (0, 0.4), (-0.12, 1.05))
    axes.frame([0, 0.1, 0.2, 0.3, 0.4], [0, 0.5, 1.0], "time (s)",
               "velocity (m/s)")
    time = 0.01 * np.arange(41)
    axes.curve(time, data["speeds"], stroke=RED, width=2.0)
    axes.curve(time[1:], data["steps"], stroke=BLUE, width=2.6)
    axes.label(0.4, 0.2, "force from the sign of v", fill=RED, dx=-2, dy=0,
               anchor="end")
    axes.label(0.4, -0.05, "impulse as an unknown", fill=BLUE, dx=-2, dy=9,
               anchor="end")
    fig.save(
        "BouncingBall.svg",
        "A bouncing ball and a sliding block",
        "Left: the height of a ball against time. The bounces become shorter "
        "and lower, and red ticks mark the impacts, which accumulate at a "
        "dashed line at 4.06 seconds. Right: the velocity of a sliding block "
        "falls from 1 metre per second to zero in 0.2 seconds. The red curve "
        "then keeps jumping between plus 0.02 and minus 0.03 metres per "
        "second, whereas the blue curve stays at zero.",
    )


def cone_polygon(tip, reach, mu, up=-1):
    """The section of a friction cone with its tip at `tip`."""
    x, y = tip
    return [(x, y), (x - mu * reach, y + up * reach),
            (x + mu * reach, y + up * reach)]


def contact_cases():
    """Separation, sticking and sliding of one contact."""
    fig = Figure(780, 262)
    mu, reach = 0.6, 96
    names = ("Separation", "Sticking", "Sliding")
    for k, name in enumerate(names):
        cx = 135 + 255 * k
        fig.text((cx, 26), name, size=15, weight="bold")
        floor = 196
        base = floor - (30 if k == 0 else 0)
        ground(fig, cx - 108, cx + 108, floor)
        if k:
            fig.polygon(cone_polygon((cx, base), reach, mu), fill=PALE_RED,
                        stroke=RED, width=1.0)
        fig.rect(cx - 62, base - 52, 124, 52, fill="none", stroke=INK,
                 width=1.8, rx=2)
        if k == 0:
            fig.arrow((cx, base), (cx + 34, base - 62), BLUE, width=3.0)
            fig.text((cx + 40, base - 60), "w", fill=BLUE, size=17,
                     weight="bold", anchor="start")
            fig.lines((cx, 226), ["w_{n} > 0, no impulse"], size=14)
        elif k == 1:
            fig.arrow((cx, base), (cx + 26, base - 84), RED, width=3.0)
            fig.text((cx + 34, base - 82), "λ", fill=RED, size=17,
                     weight="bold", anchor="start")
            fig.lines((cx, 226), ["w = 0, λ inside the cone"], size=14)
        else:
            fig.arrow((cx, base), (cx - mu * 84, base - 84), RED, width=3.0)
            fig.text((cx - mu * 84 - 8, base - 84), "λ", fill=RED, size=17,
                     weight="bold", anchor="end")
            fig.arrow((cx, base), (cx + 88, base), BLUE, width=3.0)
            fig.text((cx + 84, base - 10), "w", fill=BLUE, size=17,
                     weight="bold", anchor="start")
            fig.lines((cx, 226), ["w_{n} = 0, λ on the boundary,",
                                  "opposite to w_{t}"], size=14)
        fig.circle((cx, base), 4, fill=INK)
    fig.save(
        "ContactCases.svg",
        "The three states of a contact with friction",
        "Three blocks near a floor. In the first, the block is above the "
        "floor and its velocity w points up. In the second, it rests on the "
        "floor, and the red impulse lambda lies inside the friction cone. In "
        "the third, it slides to the right, and the impulse lies on the left "
        "boundary of the cone.",
    )


def dual_cones():
    """The friction cone, its dual, and the correction of the velocity."""
    fig = Figure(780, 300)
    mu, scale = 0.6, 120
    tip = (265, 235)
    # The dual cone {w_n >= mu |w_t|} is wide, the friction cone is narrow.
    wide = [tip, (tip[0] - 205, tip[1] - mu * 205),
            (tip[0] - 205, 40), (tip[0] + 205, 40),
            (tip[0] + 205, tip[1] - mu * 205)]
    fig.polygon(wide, fill=PALE_BLUE, stroke="none")
    for side in (-1, 1):
        fig.line(tip, (tip[0] + side * 205, tip[1] - mu * 205), stroke=BLUE,
                 width=1.4)
    height = tip[1] - 40
    fig.polygon([tip, (tip[0] - mu * height, 40), (tip[0] + mu * height, 40)],
                fill=PALE_RED, stroke="none")
    for side in (-1, 1):
        fig.line(tip, (tip[0] + side * mu * height, 40), stroke=RED,
                 width=1.4)
    fig.line((tip[0] - 225, tip[1]), (tip[0] + 225, tip[1]), stroke=GRID,
             width=1.2)
    fig.text((tip[0], 66), "K", fill=RED, size=19, weight="bold")
    fig.text((tip[0] - 176, 66), "K^{*}", fill=BLUE, size=19, weight="bold")
    lam = (tip[0] - mu * 130, tip[1] - 130)
    fig.arrow(tip, lam, RED, width=3.2)
    fig.text((lam[0] - 10, lam[1] + 4), "λ", fill=RED, size=18, weight="bold",
             anchor="end")
    slide = 165
    fig.arrow(tip, (tip[0] + slide, tip[1]), INK, width=3.0)
    fig.text((tip[0] + slide - 26, tip[1] + 24), "w", fill=INK, size=18,
             weight="bold", anchor="start")
    high = (tip[0] + slide, tip[1] - mu * slide)
    fig.arrow(tip, high, BLUE, width=3.2)
    fig.arrow((tip[0] + slide, tip[1]), high, GREEN, width=2.4, dash="5 4")
    # The right angle between lambda and the corrected velocity.
    n = math.hypot(1, mu)
    a, b = (-mu / n * 17, -1 / n * 17), (1 / n * 17, -mu / n * 17)
    fig.polyline([(tip[0] + a[0], tip[1] + a[1]),
                  (tip[0] + a[0] + b[0], tip[1] + a[1] + b[1]),
                  (tip[0] + b[0], tip[1] + b[1])], stroke=INK, width=1.4)
    fig.circle(tip, 4, fill=INK)
    x = 505
    fig.lines((x, 66), ["λ: impulse of a sliding contact"], fill=RED,
              size=14, anchor="start")
    fig.lines((x, 96), ["w: velocity along the surface"], size=14,
              anchor="start")
    fig.lines((x, 126), ["correction μ|w_{t}| along the normal"],
              fill=GREEN, size=14, anchor="start")
    fig.lines((x, 156), ["corrected velocity: on the boundary",
                         "of K^{*} and perpendicular to λ"], fill=BLUE,
              size=14, anchor="start")
    fig.text((tip[0] + 232, tip[1] + 5), "tangent", fill=MUTED, size=13,
             anchor="start")
    fig.save(
        "DualCones.svg",
        "The friction cone, its dual cone, and the correction of the velocity",
        "A narrow red cone K and a wide blue cone K star share their tip. "
        "The impulse lambda lies on the left boundary of K. The velocity w "
        "points along the surface to the right, outside of K star. A green "
        "dashed arrow along the normal lifts it onto the boundary of K star, "
        "where it is perpendicular to lambda.",
    )


def contact_step():
    """The free step decides whether a contact receives an impulse."""
    fig = Figure(780, 236)
    for k in range(2):
        x0 = 40 + 385 * k
        floor = 168
        ground(fig, x0, x0 + 330, floor)
        start = (x0 + 50, 64)
        end = (x0 + 240, 122 if k == 0 else 206)
        fig.arrow(start, end, BLUE if k == 0 else MUTED,
                  width=3.0 if k == 0 else 2.2, dash=None if k == 0 else
                  "7 5")
        fig.line(start, (start[0], floor), stroke=GREEN, width=1.6,
                 dash="4 4")
        fig.text((start[0] - 9, 121), "φ_{k}", fill=GREEN, size=16,
                 weight="bold", anchor="end")
        if k:
            landed = (end[0], floor)
            fig.arrow(end, (end[0], floor + 3), RED, width=3.0)
            fig.arrow(start, landed, BLUE, width=3.0)
            fig.circle(end, 5, fill="#ffffff", stroke=MUTED)
            fig.circle(landed, 5, fill=INK)
            fig.text((end[0] + 12, end[1] + 6), "free step", fill=MUTED,
                     size=14, anchor="start")
            fig.text((landed[0] + 12, landed[1] - 9), "q_{k+1}", size=16,
                     weight="bold", anchor="start")
        else:
            fig.circle(end, 5, fill=INK)
            fig.text((end[0] + 12, end[1] + 6), "q_{k+1}", size=16,
                     weight="bold", anchor="start")
        fig.circle(start, 5, fill=INK)
        fig.text((start[0] + 10, start[1] - 8), "q_{k}", size=16,
                 weight="bold", anchor="start")
        fig.text((x0 + 165, 24), "The free step keeps the gap open: λ = 0"
                 if k == 0 else "The free step closes the gap: λ_{n} > 0",
                 size=14, weight="bold")
    fig.save(
        "ContactStep.svg",
        "A contact receives an impulse only if the free step closes its gap",
        "Two drawings of a point above a floor. On the left, the step ends "
        "above the floor and there is no impulse. On the right, the dashed "
        "free step ends below the floor, and a red impulse along the normal "
        "moves the end of the step onto the floor.",
    )


def corner_impact():
    """One corner impulse drives the opposite corner into the floor."""
    fig = Figure(780, 272)
    # The four lower corners in a perspective drawing.
    def corners(cx, cy, tilt):
        offsets = [(-105, 22), (-15, -22), (15, 38), (105, -6)]
        return [(cx + dx, cy + dy + tilt * dx * 0.0) for dx, dy in offsets]
    # 1 - W_1i / W_11 with the row (5.8, 1, 1, -3.8) of Chapter 19.
    speeds = {0: (0.0, 1 - 1 / 5.8, 1 - 1 / 5.8, 1 + 3.8 / 5.8),
              1: (0.0, 0.0, 0.0, 0.0)}
    titles = ("An impulse at one corner", "Impulses at all four corners")
    for k in range(2):
        cx, cy = 200 + 385 * k, 128
        fig.text((cx, 26), titles[k], size=15, weight="bold")
        p = corners(cx, cy, 0)
        order = [p[0], p[1], p[3], p[2]]
        top = [(x, y - 46) for x, y in order]
        fig.polygon(order, fill=PALE_GREY, stroke=MUTED, width=1.2)
        fig.polygon(top, fill="#ffffff", stroke=INK, width=1.8)
        for a, b in zip(order, top):
            fig.line(a, b, stroke=INK if a != p[1] else MUTED, width=1.8
                     if a != p[1] else 1.0)
        fig.line(p[0], p[2], stroke=INK, width=1.8)
        fig.line(p[2], p[3], stroke=INK, width=1.8)
        for i, corner in enumerate(p):
            push = (k == 0 and i == 0) or k == 1
            if push:
                size = 58 if k == 0 else 26
                fig.arrow((corner[0], corner[1] + size),
                          (corner[0], corner[1] + 3), RED, width=3.2)
            speed = speeds[k][i]
            if speed:
                length = 44 * speed
                fig.arrow(corner, (corner[0], corner[1] + length), BLUE,
                          width=3.0)
                side = -1 if i == 1 else 1
                fig.text((corner[0] + 9 * side, corner[1] + length),
                         f"{speed:.2f} v", fill=BLUE, size=14, weight="bold",
                         anchor="end" if side < 0 else "start")
            fig.circle(corner, 4, fill=INK)
        if k == 0:
            fig.text((p[0][0] - 10, p[0][1] + 50), "stopped", fill=RED,
                     size=14, weight="bold", anchor="end")
        else:
            fig.text((cx, 226), "all corners stop", fill=RED, size=14,
                     weight="bold")
    fig.save(
        "CornerImpact.svg",
        "The impulses at the corners of a landing block depend on each other",
        "Two drawings of a flat block that hits a floor with speed v. On the "
        "left, one corner receives an impulse and stops, the two neighbouring "
        "corners move down at 0.83 v and the opposite corner at 1.66 v. On "
        "the right, all four corners receive impulses and stop.",
    )


def contact_laws():
    """The normal and the tangential law of four contact models."""
    fig = Figure(780, 318)
    fig.text((200, 26), "Normal impulse", size=15, weight="bold")
    x0, y0 = 110, 250
    fig.arrow((x0 - 60, y0), (x0 + 240, y0), MUTED, width=1.4)
    fig.arrow((x0, y0 + 14), (x0, 48), MUTED, width=1.4)
    fig.text((x0 + 240, y0 + 22), "gap at the end of the step", fill=MUTED,
             size=13, anchor="end")
    fig.text((x0 - 8, 62), "λ_{n}", fill=MUTED, size=15, anchor="end")
    fig.polyline([(x0, 60), (x0, y0), (x0 + 225, y0)], stroke=BLUE, width=3.2)
    fig.polyline([(x0 - 52, 60), (x0, y0)], stroke=GREEN, width=2.4)
    curve = [(x0 + s, y0 - 2300 / s) for s in np.linspace(12.2, 225, 90)]
    fig.polyline(curve, stroke=ORANGE, width=2.4)
    fig.text((x0 + 6, y0 + 22), "rigid", fill=BLUE, size=14, weight="bold",
             anchor="start")
    fig.text((x0 - 38, 160), "spring", fill=GREEN, size=14, weight="bold",
             anchor="end")
    fig.text((x0 + 34, 128), "barrier", fill=ORANGE, size=14, weight="bold",
             anchor="start")
    fig.text((590, 26), "Friction impulse", size=15, weight="bold")
    x0, y0, half, top = 580, 150, 165, 80
    fig.arrow((x0 - half - 12, y0), (x0 + half + 18, y0), MUTED, width=1.4)
    fig.arrow((x0, y0 + top + 22), (x0, 48), MUTED, width=1.4)
    fig.text((x0 + half + 14, y0 + 22), "w_{t}", fill=MUTED, size=15,
             anchor="end")
    fig.text((x0 - 10, 58), "−λ_{t}", fill=MUTED, size=15, anchor="end")
    fig.polyline([(x0 - half, y0 + top), (x0, y0 + top), (x0, y0 - top),
                  (x0 + half, y0 - top)], stroke=BLUE, width=3.2)
    ramp = 34
    fig.polyline([(x0 - half, y0 + top), (x0 - ramp, y0 + top),
                  (x0 + ramp, y0 - top), (x0 + half, y0 - top)],
                 stroke=GREEN, width=2.4, dash="7 4")
    smooth = [(x0 + s, y0 - top * s / math.hypot(s, 34))
              for s in np.linspace(-half, half, 100)]
    fig.polyline(smooth, stroke=ORANGE, width=2.4)
    fig.text((x0 + half, y0 - top - 9), "μλ_{n}", size=15, anchor="end")
    fig.text((x0 - half, y0 + top + 21), "−μλ_{n}", size=15, anchor="start")
    for i, (name, color, dash) in enumerate((
            ("rigid", BLUE, None), ("damper", GREEN, "7 4"),
            ("barrier", ORANGE, None))):
        fig.line((450 + 112 * i, 288), (478 + 112 * i, 288), stroke=color,
                 width=3, dash=dash)
        fig.text((484 + 112 * i, 293), name, size=14, anchor="start")
    fig.save(
        "ContactLaws.svg",
        "The normal law and the friction law of three contact models",
        "Left: the normal impulse against the gap at the end of the step. "
        "The rigid law is a corner, the spring a straight line for negative "
        "gaps, and the barrier a curve for positive gaps. Right: the "
        "friction impulse against the sliding velocity. The rigid law jumps "
        "between two limits, the damper gives a steep ramp, and the barrier "
        "a smooth transition.",
    )


def sliding_gap():
    """The convex model lifts a sliding block; overlap causes a burst."""
    data = load(20)
    fig = Figure(780, 318)
    time = 0.01 * np.arange(101)
    fig.text((235, 26), "A block slides from 1 m/s", size=15, weight="bold")
    axes = Axes(fig, (62, 48, 375, 252), (0, 0.4), (-1, 11))
    axes.frame([0, 0.1, 0.2, 0.3, 0.4], [0, 5, 10], "time (s)", "gap (mm)")
    axes.curve(time[:41], data["convex"][:41], stroke=RED, width=2.4)
    axes.curve(time[:41], data["exact"][:41], stroke=BLUE, width=2.8)
    axes.label(0.075, 9.6, "convex contact", fill=RED, dx=8, dy=0)
    axes.label(0.4, 0, "exact friction", fill=BLUE, dx=-4, dy=-9,
               anchor="end")
    fig.text((640, 26), "A block starts 10 mm deep", size=15, weight="bold")
    axes = Axes(fig, (475, 48, 750, 252), (0, 0.4), (-12, 56))
    axes.frame([0, 0.1, 0.2, 0.3, 0.4], [0, 25, 50], "time (s)", "gap (mm)")
    axes.curve(time[:41], 1e3 * data["burst"][:41], stroke=BLUE, width=2.4)
    axes.curve(time[:41], 1e3 * data["calm"][:41], stroke=GREEN, width=2.6)
    axes.label(0.18, 42, "rigid", fill=BLUE, dx=8, dy=0)
    axes.label(0.4, -2, "damper", fill=GREEN, dx=-4, dy=-9, anchor="end")
    fig.save(
        "SlidingGap.svg",
        "Two artifacts of contact models",
        "Left: the gap under a sliding block. With convex contact, the block "
        "rises to 9.7 millimetres and returns to the floor after 0.2 seconds, "
        "whereas with exact friction the gap stays at zero. Right: a block "
        "that starts 10 millimetres inside the floor. Rigid contact throws it "
        "46 millimetres high, and a damper lets it rise slowly to the "
        "surface.",
    )


def pyramid_paths():
    """Sections of cone and pyramids, and paths of sliding blocks."""
    data = load(20)
    fig = Figure(780, 330)
    fig.text((165, 26), "Friction at λ_{n} = 1", size=15, weight="bold")
    c, r = (165, 178), 88
    fig.line((c[0] - 118, c[1]), (c[0] + 118, c[1]), stroke=GRID, width=1.2)
    fig.line((c[0], c[1] - 118), (c[0], c[1] + 118), stroke=GRID, width=1.2)
    fig.rect(c[0] - r, c[1] - r, 2 * r, 2 * r, stroke=PURPLE, width=1.8)
    fig.circle(c, r, fill="none", stroke=BLUE, width=2.8)
    fig.polygon([(c[0] + r, c[1]), (c[0], c[1] - r), (c[0] - r, c[1]),
                 (c[0], c[1] + r)], stroke=RED, width=2.4)
    fig.text((c[0] + 122, c[1] + 5), "λ_{1}", fill=MUTED, size=15,
             anchor="start")
    fig.text((c[0] + 10, c[1] - 108), "λ_{2}", fill=MUTED, size=15,
             anchor="start")
    fig.text((c[0] - 30, c[1] + 40), "four edges", fill=RED, size=13,
             weight="bold", anchor="start")
    fig.text((c[0], c[1] + 108), "four faces", fill=PURPLE, size=13,
             weight="bold", anchor="start")
    fig.text((c[0] - 84, c[1] - 98), "cone", fill=BLUE, size=13,
             weight="bold", anchor="start")
    fig.text((585, 26), "Paths of a sliding block, seen from above", size=15,
             weight="bold")
    origin, scale = (420, 278), 2060
    px = lambda p: (origin[0] + scale * p[0], origin[1] - scale * p[1])
    fig.arrow(origin, (origin[0] + 268, origin[1]), MUTED, width=1.3)
    fig.arrow(origin, (origin[0], origin[1] - 226), MUTED, width=1.3)
    fig.text((origin[0] + 268, origin[1] + 20), "x", fill=MUTED, size=14)
    fig.text((origin[0] - 13, origin[1] - 216), "y", fill=MUTED, size=14)
    arc = [px((0.10194 * math.cos(a), 0.10194 * math.sin(a)))
           for a in np.linspace(0, math.pi / 4 + 0.12, 40)]
    fig.polyline(arc, stroke=GRID, width=1.6, dash="4 4")
    for i in range(4):
        a, b = data["cone"][i, :, :2], data["pyramid"][i, :, :2]
        fig.polyline([px(p) for p in b], stroke=RED, width=2.4)
        fig.polyline([px(p) for p in a], stroke=BLUE, width=2.6)
        fig.circle(px(b[-1]), 4.5, fill=RED, stroke=RED)
        fig.circle(px(a[-1]), 4.5, fill=BLUE, stroke=BLUE)
    tip = px((0.10194, 0))
    fig.text((tip[0] + 2, tip[1] - 12), "0.102 m", fill=MUTED, size=13,
             anchor="start")
    end = px(data["pyramid"][3, -1, :2])
    fig.text((end[0] + 10, end[1] + 5), "0.144 m", fill=RED, size=13,
             anchor="start")
    fig.save(
        "PyramidPaths.svg",
        "A friction pyramid changes the size and the direction of friction",
        "Left: sections of three friction cones. The circle of Coulomb's law "
        "contains a square on its tip with four edges and lies inside a "
        "square with four faces. Right: paths of a block that starts at 1 "
        "metre per second in four directions. On the cone, all paths are "
        "straight and end on an arc of radius 0.102 metres. On the pyramid "
        "with four edges, the paths between the axes bend toward the "
        "diagonal and reach up to 0.144 metres.",
    )


def projection_cases():
    """The contact law as a projection, in the three states of a contact."""
    fig = Figure(780, 292)
    mu, reach = 0.6, 128
    down = 62
    for k, name in enumerate(("Separation", "Sticking", "Sliding")):
        cx, tip = 135 + 255 * k, 184
        fig.text((cx, 26), name, size=15, weight="bold")
        wide = down / mu
        fig.polygon([(cx, tip), (cx - wide, tip + down),
                     (cx + wide, tip + down)], fill=PALE_BLUE, stroke="none")
        fig.polygon(cone_polygon((cx, tip), reach, mu), fill=PALE_RED,
                    stroke="none")
        for side in (-1, 1):
            fig.line((cx, tip), (cx + side * mu * reach, tip - reach),
                     stroke=RED, width=1.8)
            fig.line((cx, tip), (cx + side * wide, tip + down), stroke=BLUE,
                     width=1.2)
        fig.text((cx - 40, tip - reach + 22), "K", fill=RED, size=15,
                 weight="bold")
        fig.text((cx - 62, tip + down - 8), "−K*", fill=BLUE, size=15,
                 weight="bold")
        if k == 0:
            lam, moved = (cx, tip), (cx + 16, tip + 50)
            fig.arrow(lam, moved, BLUE, width=2.6)
            fig.text((cx + 24, tip + 47), "−ρŵ", fill=BLUE, size=15,
                     weight="bold", anchor="start")
            fig.text((cx + 14, tip - 2), "λ = 0", fill=INK, size=15,
                     weight="bold", anchor="start")
            note = "the tip is the nearest point"
        elif k == 1:
            lam = (cx + 10, tip - 74)
            fig.text((lam[0] + 11, lam[1] + 5), "λ", fill=INK, size=16,
                     weight="bold", anchor="start")
            note = "ŵ = 0, nothing moves"
        else:
            a = 78
            lam = (cx + mu * a, tip - a)
            norm = math.hypot(1, mu)
            moved = (lam[0] + 60 / norm, lam[1] + 60 * mu / norm)
            fig.arrow(lam, moved, BLUE, width=2.6)
            fig.text((moved[0] - 6, moved[1] + 21), "−ρŵ", fill=BLUE, size=15,
                     weight="bold", anchor="start")
            corner = 9
            u, v = (1 / norm, mu / norm), (mu / norm, -1 / norm)
            fig.polyline([
                (lam[0] + corner * u[0], lam[1] + corner * u[1]),
                (lam[0] + corner * (u[0] + v[0]),
                 lam[1] + corner * (u[1] + v[1])),
                (lam[0] + corner * v[0], lam[1] + corner * v[1])],
                stroke=MUTED, width=1.2)
            fig.text((lam[0] - 20, lam[1] + 2), "λ", fill=INK, size=16,
                     weight="bold", anchor="start")
            note = "ŵ is perpendicular to the edge"
        fig.circle(lam, 5, fill=INK, stroke=INK)
        fig.text((cx, 276), note, size=14)
    fig.save(
        "ProjectionCases.svg",
        "The contact law as a projection onto the friction cone",
        "Three drawings of a friction cone K that opens upward and of the "
        "cone minus K star that opens downward. For separation, the impulse "
        "is the tip and the arrow minus rho w hat points into the lower cone, "
        "whose points are all nearest to the tip. For sticking, the impulse "
        "lies inside the friction cone and does not move. For sliding, the "
        "impulse lies on the edge and the arrow leaves it at a right angle, "
        "so the nearest point is the impulse itself.",
    )


def solver_residuals():
    """The residual of four solvers against the number of iterations."""
    data = load(21)
    fig = Figure(780, 350)
    rows = (("Gauss_Seidel", RED), ("splitting", GREEN),
            ("interior_point", BLUE), ("Newton", PURPLE))
    for k, title in enumerate(("Ball as heavy as the block",
                               "Ball 100 times as heavy")):
        left = 66 + 382 * k
        fig.text((left + 152, 26), title, size=15, weight="bold")
        axes = Axes(fig, (left, 50, left + 305, 286), (1, 1e4), (1e-10, 100),
                    xlog=True, ylog=True)
        axes.frame([1, 10, 100, 1000, 10000],
                   [1, 1e-3, 1e-6, 1e-9], "iterations",
                   "residual (m/s)",
                   ynames=["1", "10^{−3}", "10^{−6}", "10^{−9}"],
                   xnames=["1", "10", "10^{2}", "10^{3}", "10^{4}"])
        for name, color in rows:
            n, e = data[name + "_n"], data[name + "_e"][k]
            xs, ys = [], []
            for i in range(len(n)):
                if name == "Gauss_Seidel" and i > 20 and i % max(
                        1, i // 40):
                    continue
                y = max(float(e[i]), 1e-300)
                if y < 1e-10:           # cut the curve at the lower edge
                    a, b = math.log10(ys[-1]), math.log10(y)
                    s = (a + 10) / (a - b)
                    xs.append(xs[-1] * (n[i] / xs[-1]) ** s)
                    ys.append(1e-10)
                    break
                xs.append(float(n[i]))
                ys.append(y)
            axes.curve(xs, ys, stroke=color, width=2.4)
        tags = ((("Gauss-Seidel", 9000, 3e-4, "end"),
                 ("splitting", 140, 3e-7, "start"),
                 ("interior point", 4.0, 14, "start"),
                 ("Newton", 3.2, 1e-7, "start")),
                (("Gauss-Seidel", 9000, 1.2e-3, "end"),
                 ("splitting", 300, 3e-7, "start"),
                 ("interior point", 4.2, 14, "start"),
                 ("Newton", 4.9, 1e-7, "start")))
        for (label, x, y, anchor), (_, color) in zip(tags[k], rows):
            axes.label(x, y, label, fill=color, anchor=anchor)
    fig.save(
        "SolverResiduals.svg",
        "Residual of four contact solvers",
        "Two plots of the residual in metres per second against the number "
        "of iterations, both with logarithmic axes. Left: ball and block have "
        "the same mass. Newton's method and the interior-point method drop "
        "below 1e-6 within 3 and 20 iterations, operator splitting needs 60, "
        "and Gauss-Seidel 3,662. Right: the ball is 100 times as heavy. The "
        "first two need 5 and 26 iterations, operator splitting 175, and "
        "Gauss-Seidel stays above 1e-5 for 10,000 iterations.",
    )


def contact_flow():
    """The data of one time step with contact, from object to object."""
    fig = Figure(780, 274)

    def box(x, y, w, lines, chosen):
        h = 44
        fig.rect(x, y - h / 2, w, h, rx=6, width=1.6,
                 fill=PALE_BLUE if chosen else PALE_GREY,
                 stroke=BLUE if chosen else MUTED)
        for i, line in enumerate(lines):
            fig.text((x + w / 2, y + 5 + 17 * (i - (len(lines) - 1) / 2)),
                     line, size=13, weight="bold",
                     fill=BLUE if chosen else INK)

    def flow(points, label=None, at=None, anchor="middle"):
        if len(points) > 2:
            fig.polyline(points[:-1], stroke=INK, width=1.5)
        fig.arrow(points[-2], points[-1], INK, width=1.5, head=8)
        if label:
            fig.text(at, label, size=14, anchor=anchor)

    top, low, end = 48, 130, 218
    mid = (top + low) / 2
    fig.text((34, mid + 5), "q_{k} , p_{k}", size=15, weight="bold")
    box(102, top, 100, ["free step"], False)
    box(102, low, 100, ["Contact-", "Geometry"], True)
    box(284, low, 96, ["Contact-", "Law"], True)
    box(452, mid, 104, ["Contact-", "Problem"], False)
    box(612, mid, 100, ["Contact-", "Solver"], True)
    box(612, end, 100, ["final step"], False)
    flow([(62, mid), (80, mid), (80, top), (100, top)])
    flow([(80, mid), (80, low), (100, low)])
    flow([(202, top), (430, top), (430, mid - 10), (450, mid - 10)], "v*",
         (316, top - 9))
    flow([(202, low), (282, low)], "φ, J, μ", (242, low - 9))
    flow([(380, low), (430, low), (430, mid + 10), (450, mid + 10)],
         "Γ, b, β, K", (420, low + 21))
    flow([(556, mid), (610, mid)])
    flow([(662, mid + 22), (662, end - 24)], "λ_{k}", (680, 158))
    flow([(34, mid + 14), (34, end), (610, end)], "q_{k} , p_{k}",
         (330, end - 9))
    fig.arrow((712, end), (742, end), INK, width=1.5, head=8)
    fig.text((712, end + 36), "q_{k+1} , p_{k+1}", size=15, weight="bold")
    fig.save(
        "ContactFlow.svg",
        "The data of one time step with contact",
        "A flow chart. The state q k, p k enters a free step, which gives the "
        "velocity v star, and the contact geometry, which gives the gaps, the "
        "Jacobian and the friction coefficients. The contact law turns these "
        "into the compliance, the offset, the switch and the cone. The "
        "contact problem combines both, the solver returns the impulses, and "
        "a final step with these impulses gives the new state. Geometry, law "
        "and solver are the parts that a user chooses.",
    )


def sphere_contact():
    """Nearest point, normal and gap between a sphere and a box."""
    fig = Figure(780, 250)
    r, w, h, y0 = 34, 150, 72, 150
    for k, name in enumerate(("Face", "Edge or corner", "Centre inside")):
        cx = 140 + 250 * k
        fig.text((cx, 26), name, size=15, weight="bold")
        fig.rect(cx - w / 2, y0, w, h, fill=PALE_GREY, stroke=INK, width=1.8)
        # Center, nearest point, unit normal and start of the arrow n.
        center, near, n, start = (
            ((cx + 14, y0 - 62), (cx + 14, y0), (0, -1), (cx - 34, y0)),
            ((cx + 109, y0 - 48), (cx + 75, y0), (0.578, -0.816),
             (cx + 14, y0 - 8)),
            ((cx - 18, y0 + 12), (cx - 18, y0), (0, -1), (cx - 18, y0)))[k]
        fig.circle(center, r, fill="none", stroke=INK, width=1.8)
        if k < 2:
            surface = (center[0] - r * n[0], center[1] - r * n[1])
            fig.line(center, surface, stroke=MUTED, width=1.2, dash="3 3")
            fig.line(near, surface, stroke=GREEN, width=3.4)
            fig.text((near[0] - 11, near[1] - 9), "φ", fill=GREEN, size=17,
                     weight="bold", anchor="end")
        else:
            bottom = center[1] + r
            fig.line((cx + 26, y0), (cx + 26, bottom), stroke=GREEN,
                     width=3.4)
            fig.line((cx - 18, bottom), (cx + 32, bottom), stroke=GREEN,
                     width=1.0, dash="3 3")
            fig.text((cx + 34, y0 + 28), "−φ", fill=GREEN, size=16,
                     weight="bold", anchor="start")
        tip = (start[0] + 48 * n[0], start[1] + 48 * n[1])
        fig.arrow(start, tip, RED, width=2.6)
        fig.text((tip[0] - 11, tip[1] + 8), "n", fill=RED, size=16,
                 weight="bold", anchor="end")
        fig.circle(center, 3.2, fill=INK, stroke=INK)
        fig.circle(near, 4.6, fill=BLUE, stroke=BLUE)
    fig.save(
        "SphereContact.svg",
        "The contact between a sphere and a box",
        "Three drawings of a circle and a rectangle. In the first, the "
        "centre of the circle is above a face, and the nearest point lies "
        "straight below it. In the second, the nearest point is a corner, "
        "and the normal points from the corner to the centre. In the third, "
        "the centre lies inside the rectangle, and the normal points out "
        "through the closest face. The gap is the distance from the "
        "rectangle to the circle, and it is negative in the third drawing.",
    )


def draw_box(fig, project, R, x, half, tints, edge=INK, width=1.3):
    """The visible faces of a box with attitude R and center x."""
    view = project.view
    for axis in range(3):
        for sign in (-1.0, 1.0):
            if sign * (R[:, axis] @ view) <= 1e-9:
                continue
            others = [k for k in range(3) if k != axis]
            corners = []
            for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                c = np.zeros(3)
                c[axis], c[others[0]], c[others[1]] = sign, a, b
                corners.append(project(x + R @ (c * half)))
            fig.polygon(corners, fill=tints[axis], stroke=edge, width=width)


class Camera:
    """An orthographic view with the given azimuth and elevation."""

    def __init__(self, origin, scale, azimuth=-1.15, elevation=0.22):
        ca, sa = math.cos(azimuth), math.sin(azimuth)
        ce, se = math.cos(elevation), math.sin(elevation)
        self.view = np.array([ca * ce, sa * ce, se])      # toward the viewer
        self.right = np.array([-sa, ca, 0.0])
        self.up = np.array([-ca * se, -sa * se, ce])
        self.origin, self.scale = origin, scale

    def __call__(self, p):
        return (self.origin[0] + self.scale * float(self.right @ p),
                self.origin[1] - self.scale * float(self.up @ p))


def hull(points):
    """Convex hull of points in the plane (monotone chain)."""
    points = sorted(set((round(a, 6), round(b, 6)) for a, b in points))
    def half(seq):
        out = []
        for p in seq:
            while len(out) > 1 and (
                    (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    return half(points) + half(points[::-1])


def falling_block():
    """A falling block: poses with a step of 5 ms, energy for two steps."""
    data = load(23)
    fig = Figure(780, 470)
    tints = ("#dfe3ea", "#c9d0db", "#a9c1e6")
    half = np.array([0.1, 0.1, 0.05])
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1)
                        for k in (-1, 1)]) * half
    floor_y = 190
    fig.rect(20, floor_y - 22, 740, 44, fill=PALE_GREY, stroke="none")
    for n, time in enumerate((0.0, 0.3, 0.4, 0.55, 0.75, 1.1)):
        k = int(round(time / 0.005))
        R, x = data["fall_R"][k], data["fall_x"][k].copy()
        x[:2] = 0.0                               # each pose in its own column
        camera = Camera((85 + 122 * n, floor_y), 225)
        shadow = [camera(np.array([c[0], c[1], 0.0]))
                  for c in (x + corners @ R.T)]
        fig.polygon(hull(shadow), fill="#d5d9e0", stroke="none")
        draw_box(fig, camera, R, x, half, tints)
        fig.text((85 + 122 * n, floor_y + 46), f"{time:.2f} s", fill=MUTED,
                 size=13)
    axes = Axes(fig, (62, 278, 740, 415), (0, 1.5), (-1.1, 6.6))
    axes.frame([0, 0.3, 0.6, 0.9, 1.2, 1.5], [0, 2, 4, 6], "time (s)",
               "kinetic and potential energy (J)")
    axes.curve(data["other_t"], data["other_E"], stroke=RED, width=2.2)
    axes.curve(data["fall_t"], data["fall_E"], stroke=BLUE, width=2.2)
    axes.label(1.5, 0.98, "h = 10 ms: at rest on a narrow side", fill=RED,
               dx=-6, dy=-9, anchor="end")
    axes.label(1.5, 0.49, "h = 5 ms: on a square face", fill=BLUE, dx=-6,
               dy=17, anchor="end")
    fig.save(
        "FallingBlock.svg",
        "A falling block and its energy",
        "Top: six poses of a flat block at 0, 0.3, 0.4, 0.55, 0.75 and 1.1 "
        "seconds. It turns in the air, lands on a corner at 0.3 seconds, "
        "tumbles and comes to rest on a square face. Bottom: the energy is "
        "constant at 6 joules until 0.3 seconds, falls in steps at the "
        "impacts and stays constant at the end, at 1 joule for the step of "
        "10 milliseconds and at 0.5 joule for the step of 5 milliseconds.",
    )


def rocking_block():
    """The rocking block: geometry, and tilt against time for two steps."""
    data = load(23)
    fig = Figure(780, 330)
    fig.text((120, 26), "The block turns about an edge", size=15,
             weight="bold")
    ground(fig, 12, 222, 280)
    scale, tilt, wide, tall = 620.0, 0.15, 0.17, 0.3
    pivot = np.array([172.0, 280.0])

    def at(u, v):
        """Pixel of a point of the block; u to the left, v up from the edge."""
        c, s = math.cos(tilt), math.sin(tilt)
        return (pivot[0] - scale * (u * c - v * s),
                pivot[1] - scale * (u * s + v * c))

    fig.polygon([at(0, 0), at(wide, 0), at(wide, tall), at(0, tall)],
                fill=PALE_BLUE, stroke=INK, width=1.8)
    center = at(wide / 2, tall / 2)
    fig.line(pivot, center, stroke=MUTED, width=1.6, dash="4 3")
    fig.circle(center, 4.6, fill=INK, stroke=INK)
    fig.circle(pivot, 4.6, fill=RED, stroke=RED)
    fig.arrow(center, (center[0], center[1] + 62), RED, width=2.4)
    fig.text((center[0] - 8, center[1] + 58), "mg", fill=RED, size=15,
             anchor="end")
    fig.text((0.28 * pivot[0] + 0.72 * center[0] + 15,
              0.28 * pivot[1] + 0.72 * center[1]), "R", size=15,
             weight="bold")
    fig.text((pivot[0] - 5, pivot[1] - 38), "α", fill=GREEN, size=16,
             weight="bold")
    arc = [(pivot[0] - 124 * math.cos(a), pivot[1] - 124 * math.sin(a))
           for a in np.linspace(0, tilt, 12)]
    corner = at(wide, 0)
    fig.line(corner, arc[-1], stroke=BLUE, width=1.2, dash="3 3")
    fig.polyline(arc, stroke=BLUE, width=2.0)
    fig.text((arc[6][0] - 11, arc[6][1] + 4), "θ", fill=BLUE, size=16,
             weight="bold")
    axes = Axes(fig, (292, 46, 750, 265), (0, 1.5), (-0.23, 0.23))
    axes.frame([0, 0.3, 0.6, 0.9, 1.2, 1.5], [-0.2, -0.1, 0, 0.1, 0.2],
               "time (s)", "tilt θ (rad)")
    alpha, rate = float(data["alpha"]), float(data["rate"])
    ratio, dt = float(data["ratio"]), 1e-4
    ts, thetas, tilt, speed, side = [0.0], [0.2], 0.2, 0.0, 1.0
    for k in range(1, 15001):                     # semi-implicit Euler
        speed -= dt * rate ** 2 * math.sin(alpha - tilt)
        tilt += dt * speed
        if tilt < 0:                              # the edge changes
            tilt, speed, side = -tilt, -ratio * speed, -side
        if k % 40 == 0:
            ts.append(k * dt)
            thetas.append(side * tilt)
    axes.curve(ts, thetas, stroke=INK, width=2.4)
    axes.curve(*data["rock0"], stroke=RED, width=2.0)
    axes.curve(*data["rock2"], stroke=BLUE, width=2.0, dash="7 4")
    axes.label(0.53, 0.17, "exact", fill=INK, dx=28, dy=0)
    fig.line(axes.px(0.53, 0.177), axes.px(0.60, 0.177), stroke=INK,
             width=2.4)
    axes.label(0.77, 0.17, "h = 2.5 ms", fill=BLUE, dx=28, dy=0)
    fig.line(axes.px(0.77, 0.177), axes.px(0.84, 0.177), stroke=BLUE,
             width=2.0, dash="7 4")
    axes.label(1.14, 0.17, "h = 10 ms", fill=RED, dx=28, dy=0)
    fig.line(axes.px(1.14, 0.177), axes.px(1.21, 0.177), stroke=RED,
             width=2.0)
    fig.save(
        "RockingBlock.svg",
        "A rocking block",
        "Left: a tall block leans over its lower right edge by the angle "
        "theta. Its weight acts at the centre, at the distance R from the "
        "edge, and the line to the centre makes the angle alpha with the "
        "side of the block. Right: the tilt against time. The exact curve swings between "
        "both sides with falling amplitude, 0.2, 0.12, 0.08 and 0.06 "
        "radians. The curve for a step of 2.5 milliseconds stays close to "
        "it. The curve for 10 milliseconds has smaller amplitudes and comes "
        "to rest after 0.7 seconds.",
    )


def finger_grasp():
    """A cube between two fingers, and the drift of the contact points."""
    data = load(23)
    fig = Figure(780, 330)
    fig.text((180, 26), "Two fingers press on a cube", size=15,
             weight="bold")
    cx, cy, s = 180, 165, 1500.0
    fig.rect(cx - 0.03 * s, cy - 0.03 * s, 0.06 * s, 0.06 * s,
             fill=PALE_BLUE, stroke=INK, width=1.8)
    for sign in (-1, 1):
        ball = (cx + sign * 0.04 * s, cy)
        fig.line((cx + sign * 62, cy + 26), (cx + sign * 160, cy + 26),
                 stroke=MUTED, width=1.4)
        fig.line((ball[0] + sign * 12, cy + 26), (ball[0] + sign * 4, cy + 12),
                 stroke=INK, width=1.6)
        fig.rect(ball[0] + sign * 12 - 10, cy + 21, 20, 10, fill=PALE_GREY,
                 stroke=INK, width=1.4)
        fig.circle(ball, 0.01 * s, fill=PALE_GREY, stroke=INK, width=1.8)
        fig.arrow((cx + sign * 142, cy), (ball[0] + sign * 18, cy), RED)
        fig.text((cx + sign * 132, cy - 11), "N", fill=RED, size=16,
                 weight="bold")
        edge = cx + sign * 0.03 * s
        fig.arrow((edge, cy - 2), (edge, cy - 44), GREEN)
        fig.circle((edge, cy), 3.6, fill=GREEN, stroke=GREEN)
        fig.text((edge + sign * 8, cy - 52), "f_{t} = mg/2", fill=GREEN,
                 size=14, weight="bold",
                 anchor="end" if sign < 0 else "start")
    fig.circle((cx, cy), 3.6, fill=INK, stroke=INK)
    fig.arrow((cx, cy), (cx, cy + 74), INK)
    fig.text((cx + 10, cy + 72), "mg", size=15, anchor="start",
             weight="bold")
    axes = Axes(fig, (432, 46, 750, 265), (0, 2), (18, 36))
    axes.frame([0, 0.5, 1, 1.5, 2], [20, 25, 30, 35], "time (s)",
               "distance from the fingers to the centre (mm)")
    fig.line(axes.px(0, 30), axes.px(2, 30), stroke=INK, width=1.4,
             dash="5 4")
    axes.label(0, 30, "edge of the cube", dx=8, dy=-8)
    for i, (step, color) in enumerate(((0.01, RED), (0.005, PURPLE),
                                       (0.0025, BLUE))):
        apart = data[f"drift{i}"][0]
        t = step * np.arange(len(apart))
        keep = apart < 36
        keep[np.argmax(~keep) if (~keep).any() else len(keep):] = False
        axes.curve(t[keep], apart[keep], stroke=color, width=2.4)
    axes.label(0.62, 26.6, "h = 10 ms", fill=RED, anchor="end")
    axes.label(1.72, 25.4, "5 ms", fill=PURPLE)
    axes.label(1.72, 21.9, "2.5 ms", fill=BLUE)
    fig.save(
        "FingerGrasp.svg",
        "A cube between two fingers",
        "Left: a cube between two balls on rails. A force N pushes each ball "
        "toward the cube. The weight mg acts at the centre, and the friction "
        "force at each contact is half of the weight. Right: the distance "
        "from the fingers to the centre of a swinging cube against time. It "
        "starts at 20 millimetres. With a step of 10 milliseconds, it "
        "reaches the edge of the cube at 30 millimetres after 1.3 seconds, "
        "and the cube falls. After 2 seconds, it is 28 millimetres with 5 milliseconds "
        "and 24 millimetres with 2.5 milliseconds.",
    )


CHAPTERS = {f.__name__: f for f in (
    bouncing_ball, contact_cases, dual_cones, contact_step, corner_impact,
    contact_laws, sliding_gap, pyramid_paths, projection_cases,
    solver_residuals, contact_flow, sphere_contact, falling_block,
    rocking_block, finger_grasp)}

if __name__ == "__main__":
    for name in sys.argv[1:] or CHAPTERS:
        CHAPTERS[name]()
