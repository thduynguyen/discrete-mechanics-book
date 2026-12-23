"""Generate the figures of Part III (Chapters 13 to 17).

Reads the data files that the notebooks of Chapters 13, 14 and 17 write:
    python3 tools/nb.py chapter13_examples chapter14_examples chapter17_examples
    python3 tools/src/fig_part3.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bookfig import (Axes, Figure, BLUE, RED, GREEN, ORANGE, INK, MUTED,
                     GRID)


def rod_length():
    """The path of a bob whose rod is held on the acceleration only."""
    data = np.load(os.path.join(HERE, "fig_chapter13.npz"))
    path, length = data["drift"], data["length"]
    fig = Figure(780, 330)
    fig.text((190, 26), "Path of the mass over 20 s", size=15, weight="bold")
    pivot, scale = (190, 58), 128
    px = lambda p: (pivot[0] + scale * p[0], pivot[1] - scale * p[1])
    fig.polyline([px(p) for p in path], stroke=RED, width=0.9)
    arc = [(math.sin(a), -math.cos(a)) for a in np.linspace(-1.05, 1.05, 60)]
    fig.polyline([px(p) for p in arc], stroke=BLUE, width=3.0)
    for p, color in ((arc[-1], INK),):
        fig.line(pivot, px(p), stroke=MUTED, width=1.6)
    fig.circle(pivot, 4, fill=INK)
    fig.text((pivot[0] - 12, pivot[1] + 5), "pivot", fill=MUTED, size=13,
             anchor="end")
    fig.text((px((0.42, -0.24))[0] + 14, px((0.42, -0.24))[1] - 2), "1 m",
             fill=MUTED, size=13, anchor="start")
    axes = Axes(fig, (445, 50, 750, 265), (0, 20), (0.9, 1.8))
    axes.frame([0, 5, 10, 15, 20], [1.0, 1.2, 1.4, 1.6, 1.8], "time (s)",
               "rod length (m)")
    time = 0.01 * np.arange(1, len(length) + 1)
    axes.curve(time[::5], length[::5], stroke=RED, width=2.4)
    axes.curve([0, 20], [1, 1], stroke=BLUE, width=3.0)
    axes.label(0.8, 1.49, "constraint on the acceleration", fill=RED)
    axes.label(20, 1.0, "constraint on the configuration", fill=BLUE, dx=-6,
               dy=-10, anchor="end")
    fig.save(
        "RodLength.svg",
        "The rod of a simulated pendulum grows when only its acceleration is "
        "constrained",
        "Left: the path of the mass over 20 seconds. Swing after swing, the "
        "red path moves outward from the blue arc of radius 1 metre. Right: "
        "the rod length against time rises from 1 to 1.68 metres for the "
        "constraint on the acceleration and stays at 1 metre for the "
        "constraint on the configuration.",
    )


def constraint_step():
    """The impulse acts along the normal at the start of the step."""
    fig = Figure(780, 215)
    center, radius = (330, 560), 460

    def on(angle, r=radius):
        return (center[0] + r * math.sin(angle),
                center[1] - r * math.cos(angle))

    arc = [on(a) for a in np.linspace(-0.62, 0.62, 80)]
    fig.polyline(arc, stroke=GREEN, width=2.6)
    fig.text((on(0.60)[0] + 12, on(0.60)[1] + 6), "φ(q) = 0", fill=GREEN,
             size=16, weight="bold", anchor="start")
    a0 = -0.36
    q0 = on(a0)
    normal = (math.sin(a0), -math.cos(a0))
    free = (q0[0] + 285, q0[1] - 78)
    # Move back along the normal at q0 until the arc is reached.
    s = 0.0
    while math.hypot(free[0] - s * normal[0] - center[0],
                     free[1] - s * normal[1] - center[1]) > radius:
        s += 0.05
    q1 = (free[0] - s * normal[0], free[1] - s * normal[1])
    fig.line((q0[0] + 62 * normal[0], q0[1] + 62 * normal[1]),
             (q0[0] - 62 * normal[0], q0[1] - 62 * normal[1]),
             stroke=MUTED, width=1.4, dash="5 4")
    fig.arrow(q0, free, MUTED, width=2.2, dash="7 5")
    fig.arrow(free, q1, RED, width=3.0)
    fig.arrow(q0, q1, BLUE, width=3.0)
    fig.circle(q0, 5, fill=INK)
    fig.circle(q1, 5, fill=INK)
    fig.circle(free, 5, fill="#ffffff", stroke=MUTED)
    fig.text((q0[0] - 12, q0[1] + 22), "q_{k}", size=17, weight="bold",
             anchor="end")
    fig.text((q1[0] + 8, q1[1] + 26), "q_{k+1}", size=17, weight="bold",
             anchor="start")
    fig.text((free[0] + 12, free[1] - 6), "without the constraint",
             fill=MUTED, size=14, anchor="start")
    mid = ((free[0] + q1[0]) / 2, (free[1] + q1[1]) / 2)
    fig.text((mid[0] + 16, mid[1] + 6), "displacement by the impulse J_{k}^{⊤}λ_{k}",
             fill=RED, size=14, weight="bold", anchor="start")
    fig.text((q0[0] - 38, q0[1] - 50), "normal at q_{k}", fill=MUTED, size=13,
             anchor="end")
    fig.save(
        "ConstraintStep.svg",
        "One constrained step: an impulse along the constraint normal",
        "A green curve marks the configurations that satisfy the constraint. "
        "From the point q k on the curve, a dashed grey arrow shows the step "
        "without the constraint, which ends above the curve. A red arrow "
        "parallel to the normal at q k leads from there back to the curve, "
        "to the point q k plus 1.",
    )


def impulse_direction():
    """Pendulum angle for the two directions of the constraint impulse."""
    data = np.load(os.path.join(HERE, "fig_chapter14.npz"))
    fig = Figure(780, 300)
    axes = Axes(fig, (62, 44, 560, 240), (0, 20), (-65, 65))
    axes.frame([0, 5, 10, 15, 20], [-60, -30, 0, 30, 60], "time (s)",
               "pendulum angle (degrees)")
    time = 0.01 * np.arange(1, 2001)
    axes.curve(time[::4], data["start"][::4], stroke=BLUE, width=1.6)
    axes.curve(time[::4], data["end"][::4], stroke=RED, width=2.2)
    fig.line((585, 82), (613, 82), stroke=BLUE, width=3)
    fig.lines((621, 86), ["direction at the start", "of the step: SHAKE"],
              size=13, anchor="start")
    fig.line((585, 150), (613, 150), stroke=RED, width=3)
    fig.lines((621, 154), ["direction at the end", "of the step: implicit",
                           "Euler"], size=13, anchor="start")
    fig.save(
        "ImpulseDirection.svg",
        "A pendulum on a rod, simulated with two directions of the impulse",
        "The angle of a pendulum over 20 seconds. The blue curve, for the "
        "impulse direction at the start of the step, swings between plus and "
        "minus 57 degrees throughout. The red curve, for the direction at "
        "the end of the step, decays to 19 degrees.",
    )


def joint_types():
    """The five joints between two bodies and their equations."""
    fig = Figure(780, 262)
    parent, child, joint = "#e6eaf0", "#dbe7f7", "#ffffff"
    names = (("Rod", "1", "5"), ("Ball joint", "3", "3"), ("Hinge", "5", "1"),
             ("Slider", "5", "1"), ("Weld", "6", "0"))
    for i, (name, equations, free) in enumerate(names):
        x = 78 + 156 * i
        fig.text((x, 26), name, size=15, weight="bold")
        if name != "Slider":
            low, high = (x - 42, 150, 84, 34), (x - 42, 62, 84, 34)
            fig.rect(*low, fill=parent, rx=5)
            fig.rect(*high, fill=child, stroke=BLUE, rx=5)
        if name == "Rod":
            fig.line((x - 18, 140), (x + 16, 106), stroke=INK, width=3.2)
            for spot in ((x - 18, 142), (x + 16, 104)):
                fig.line((spot[0], spot[1]),
                         (spot[0], 150 if spot[1] > 120 else 96),
                         stroke=INK, width=2.0)
                fig.circle(spot, 4.5, fill=joint, width=2.0)
        elif name == "Ball joint":
            fig.line((x, 96), (x, 116), stroke=BLUE, width=3.0)
            fig.polyline([(x - 13, 124), (x - 11, 134), (x, 139),
                          (x + 11, 134), (x + 13, 124)], stroke=INK, width=3.0)
            fig.line((x, 139), (x, 150), stroke=INK, width=3.0)
            fig.circle((x, 124), 9.5, fill=child, stroke=BLUE, width=2.4)
        elif name == "Hinge":
            fig.line((x - 58, 123), (x + 58, 123), stroke=GREEN, width=1.8,
                     dash="7 4")
            fig.rect(x - 30, 115, 18, 16, fill=parent, width=1.8)
            fig.rect(x + 12, 115, 18, 16, fill=parent, width=1.8)
            fig.rect(x - 11, 115, 22, 16, fill=child, stroke=BLUE, width=1.8)
            fig.line((x - 21, 131), (x - 21, 150), stroke=INK, width=3.0)
            fig.line((x + 21, 131), (x + 21, 150), stroke=INK, width=3.0)
            fig.line((x, 96), (x, 115), stroke=BLUE, width=3.0)
        elif name == "Slider":
            fig.rect(x - 60, 150, 120, 16, fill=parent, rx=3)
            fig.rect(x - 60, 134, 120, 8, fill=parent, rx=2)
            fig.rect(x - 34, 88, 60, 36, fill=child, stroke=BLUE, rx=5)
            fig.rect(x - 24, 124, 40, 26, fill=child, stroke=BLUE)
            fig.arrow((x + 32, 106), (x + 62, 106), GREEN, width=2.6)
            fig.arrow((x - 40, 106), (x - 66, 106), GREEN, width=2.6)
        else:
            fig.polygon([(x - 42, 150), (x - 42, 96), (x + 42, 96),
                         (x + 42, 150)], fill="#8c959f", stroke=INK)
        fig.text((x, 212), equations + (" equation" if equations == "1"
                                        else " equations"), size=14)
        fig.text((x, 233), free + (" free motion" if free == "1"
                                   else " free motions"), fill=GREEN, size=14)
        if i:
            fig.line((x - 78, 14), (x - 78, 246), stroke=GRID, width=1.0)
    fig.save(
        "JointTypes.svg",
        "Five joints between two bodies, with their equations and free "
        "motions",
        "Five drawings of a grey parent body and a blue child body. Rod: two "
        "points at a fixed distance, 1 equation, 5 free motions. Ball "
        "joint: 3 equations, 3 free motions. Hinge: rotation about one "
        "axis, 5 equations, 1 free motion. Slider: translation along one "
        "axis, 5 equations, 1 free motion. Weld: 6 equations, no free "
        "motion.",
    )


def link_at(fig, joint, angle, length, scale, fill, stroke, width=13,
            line=1.6):
    """A link that hangs from `joint` and is turned by `angle`."""
    d = (math.sin(angle), math.cos(angle))
    n = (d[1], -d[0])
    end = (joint[0] + scale * length * d[0], joint[1] + scale * length * d[1])
    w = width / 2
    fig.polygon([(joint[0] + w * n[0], joint[1] + w * n[1]),
                 (end[0] + w * n[0], end[1] + w * n[1]),
                 (end[0] - w * n[0], end[1] - w * n[1]),
                 (joint[0] - w * n[0], joint[1] - w * n[1])],
                fill=fill, stroke=stroke, width=line)
    return end


def step_paths():
    """One time step of a link: on the constraint, or straight for the body."""
    fig = Figure(780, 330)
    half, scale = 0.72, 182
    titles = ("Restrict, then discretize", "Discretize, then restrict")
    notes = (("The joint angle moves uniformly,", "and the hinge stays "
              "closed"),
             ("The body moves uniformly, and the", "hinge opens between the "
              "ends of the step"))
    for panel, x0 in enumerate((195, 585)):
        pivot = (x0, 78)
        fig.text((x0, 26), titles[panel], size=15, weight="bold")
        middle = lambda a: (pivot[0] + 0.5 * scale * math.sin(a),
                            pivot[1] + 0.5 * scale * math.cos(a))
        start, stop = middle(-half), middle(half)
        for s in (0.25, 0.5, 0.75):
            angle = -half + 2 * half * s
            if panel == 0:
                joint = pivot
            else:
                com = (start[0] + s * (stop[0] - start[0]),
                       start[1] + s * (stop[1] - start[1]))
                joint = (com[0] - 0.5 * scale * math.sin(angle),
                         com[1] - 0.5 * scale * math.cos(angle))
            link_at(fig, joint, angle, 1.0, scale, "#f6f8fa", "#afb8c1",
                    line=1.2)
            if panel == 1:
                fig.circle(joint, 3.0, fill=RED, stroke=RED)
        for angle in (-half, half):
            link_at(fig, pivot, angle, 1.0, scale, "#dbe7f7", BLUE)
        if panel == 0:
            path = [middle(a) for a in np.linspace(-half, half, 40)]
        else:
            path = [start, stop]
        fig.polyline(path, stroke=RED, width=2.6)
        for spot in (start, stop):
            fig.circle(spot, 4.5, fill=RED, stroke="#ffffff")
        fig.circle(pivot, 5, fill=INK)
        fig.lines((x0, 292), notes[panel], fill=MUTED, size=13)
    fig.line((390, 16), (390, 316), stroke=GRID, width=1.2)
    fig.save(
        "StepPaths.svg",
        "The path of one link during a time step in two discretizations",
        "Two drawings of a link that turns about a pivot during one step. "
        "Left: the centre of mass moves along an arc and the upper end of "
        "the link stays at the pivot. Right: the centre of mass moves along "
        "the straight chord, and the upper end of the link leaves the pivot "
        "between the two ends of the step.",
    )


def four_bar():
    """The four-bar linkage and the tree that results from one cut."""
    fig = Figure(780, 300)
    lengths, scale = (0.3, 0.8, 0.6), 235
    angles = (2.2, 2.2 + 2.0244, 2.7374)
    loose = (2.2, 2.2 + 1.76, 2.7374 + 0.17)
    titles = ("Closed loop", "Tree with a cut joint")
    for panel, (x0, pose) in enumerate(((95, angles), (485, loose))):
        pivot = (x0 + 42, 212)
        ground = (pivot[0] + 0.7 * scale, pivot[1])
        # The hanging direction is -z and the angle turns it toward -x.
        crank = link_at(fig, pivot, -pose[0], lengths[0], scale, "#e6eaf0",
                        INK)
        coupler = link_at(fig, crank, -pose[1], lengths[1], scale, "#dbe7f7",
                          BLUE)
        rocker = link_at(fig, ground, -pose[2], lengths[2], scale, "#e6eaf0",
                         INK)
        for spot in (pivot, ground, crank):
            fig.circle(spot, 4.5, fill="#ffffff", width=2.0)
        if panel == 0:
            fig.circle(rocker, 4.5, fill="#ffffff", width=2.0)
        else:
            fig.line(coupler, rocker, stroke=RED, width=2.2, dash="4 4")
            for spot in (coupler, rocker):
                fig.circle(spot, 5, fill=RED, stroke="#ffffff")
            fig.text(((coupler[0] + rocker[0]) / 2 - 14,
                      (coupler[1] + rocker[1]) / 2 + 26), "gap φ",
                     fill=RED, size=15, weight="bold", anchor="end")
        for spot in (pivot, ground):
            fig.line((spot[0] - 16, spot[1] + 12), (spot[0] + 16,
                                                    spot[1] + 12), width=2.4)
        middle = lambda p, q: ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        spot = middle(pivot, crank)
        fig.text((spot[0] - 14, spot[1] + 12), "crank", size=13,
                 fill=MUTED, anchor="end")
        spot = middle(crank, coupler)
        fig.text((spot[0] - 10, spot[1] - 16), "coupler", size=13,
                 fill=MUTED, anchor="end")
        spot = middle(ground, rocker)
        fig.text((spot[0] + 16, spot[1] + 8), "rocker", size=13,
                 fill=MUTED, anchor="start")
        fig.text((x0 + 125, 26), titles[panel], size=15, weight="bold")
    fig.text((220, 268), "one free motion", fill=MUTED, size=13)
    fig.text((610, 268), "three joint angles, two equations φ = 0",
             fill=MUTED, size=13)
    fig.line((390, 16), (390, 284), stroke=GRID, width=1.2)
    fig.save(
        "FourBar.svg",
        "A four-bar linkage and the tree obtained by cutting one joint",
        "Left: crank, coupler and rocker form a closed loop with the ground. "
        "Right: the joint between coupler and rocker is cut. The crank "
        "carries the coupler and the rocker stands alone, and a dashed red "
        "line marks the gap that the constraint has to close.",
    )


def joint_graph():
    """The factor graph of a branched mechanism and its block matrix."""
    fig = Figure(780, 330)
    fig.text((190, 26), "Factor graph of the mechanism", size=15,
             weight="bold")
    bodies = {0: (190, 78), 1: (96, 162), 2: (96, 268), 3: (284, 162),
              4: (284, 268)}
    joints = {1: (0, 1), 2: (1, 2), 3: (0, 3), 4: (3, 4)}
    for j, (a, b) in joints.items():
        fig.line(bodies[a], bodies[b], stroke=MUTED, width=1.8)
        mid = ((bodies[a][0] + bodies[b][0]) / 2,
               (bodies[a][1] + bodies[b][1]) / 2)
        fig.rect(mid[0] - 8, mid[1] - 8, 16, 16, fill=ORANGE, stroke=ORANGE)
        side = 1 if j in (3, 4) else -1
        fig.text((mid[0] + 16 * side, mid[1] + (5 if j in (2, 4) else -4)),
                 f"λ_{j}", fill=ORANGE, size=15, weight="bold",
                 anchor="start" if side > 0 else "end")
    for b, spot in bodies.items():
        side = {0: (0, -1), 1: (-1, 0), 2: (-1, 0), 3: (1, 0), 4: (1, 0)}[b]
        tip = (spot[0] + 38 * side[0], spot[1] + 34 * side[1])
        if b:
            fig.line(spot, tip, stroke=MUTED, width=1.8)
            fig.rect(tip[0] - 6, tip[1] - 6, 12, 12, fill=BLUE, stroke=BLUE)
        else:
            tip = (spot[0] + 44, spot[1])
            fig.line(spot, tip, stroke=MUTED, width=1.8)
            fig.rect(tip[0] - 6, tip[1] - 6, 12, 12, fill=BLUE, stroke=BLUE)
        fig.circle(spot, 19, fill="#ffffff", stroke=INK, width=2.0)
        fig.text((spot[0], spot[1] + 5), f"e_{b}", size=16)
    fig.line((390, 16), (390, 314), stroke=GRID, width=1.2)

    fig.text((588, 26), "Matrix in the order of elimination", size=15,
             weight="bold")
    order = (("e", 2), ("λ", 2), ("e", 1), ("λ", 1), ("e", 4), ("λ", 4),
             ("e", 3), ("λ", 3), ("e", 0))
    parent = {1: 0, 2: 1, 3: 0, 4: 3}
    left, top, cell = 470, 62, 25
    for i, (kind, b) in enumerate(order):
        y = top + cell * i
        fig.text((left - 10, y + 17), f"{kind}_{b}", size=14, anchor="end")
        fig.text((left + cell * i + 12, top - 8), f"{kind}_{b}", size=14)
        for k, (other, c) in enumerate(order):
            x = left + cell * k
            color = "#ffffff"
            if i == k:
                color = BLUE if kind == "e" else "#d8dee4"
            elif kind != other:
                joint, body = (b, c) if kind == "λ" else (c, b)
                if body in (joint, parent.get(joint)):
                    color = ORANGE
            fig.rect(x, y, cell, cell, fill=color, stroke=GRID, width=1.0)
    for y, color, label in ((302, BLUE, "momentum balance"),
                            (302, ORANGE, "joint")):
        x = 470 if color == BLUE else 625
        fig.rect(x, y, 13, 13, fill=color, stroke=color)
        fig.text((x + 20, y + 11), label, size=13, anchor="start")
    fig.save(
        "JointGraph.svg",
        "The factor graph of a mechanism with two arms and its Newton matrix",
        "Left: five circles for the displacements of five bodies form a tree "
        "with body 0 at the top. A square on each edge stands for a joint, "
        "and a square beside each circle for the momentum balance of the "
        "body. Right: the block matrix with rows and columns in the order "
        "e2, λ2, e1, λ1, e4, λ4, e3, λ3, e0. Blocks on the diagonal belong "
        "to bodies, and a joint fills only the blocks of its two bodies.",
    )


def separation():
    """The distance between simulations of one double pendulum."""
    data = np.load(os.path.join(HERE, "fig_chapter17.npz"))["separation"]
    fig = Figure(780, 330)
    axes = Axes(fig, (78, 46, 560, 268), (0, 25), (1e-17, 1e2), ylog=True)
    ticks = [1e-16, 1e-12, 1e-8, 1e-4, 1]
    axes.frame([0, 5, 10, 15, 20, 25], ticks, "time (s)",
               "distance to the hinged bodies (m)",
               ynames=["10^{-16}", "10^{-12}", "10^{-8}", "10^{-4}", "1"])
    time = 0.01 * np.arange(1, len(data) + 1)
    keep = slice(0, None, 6)
    axes.curve(time[keep], np.maximum(data[keep, 1], 1e-17), stroke=ORANGE,
               width=2.0)
    axes.curve(time[keep], np.maximum(data[keep, 0], 1e-17), stroke=BLUE,
               width=2.0)
    fig.line((585, 92), (613, 92), stroke=ORANGE, width=3)
    fig.lines((621, 96), ["another discrete", "Lagrangian: the rule",
                          "of Part I in angles"], size=13, anchor="start")
    fig.line((585, 182), (613, 182), stroke=BLUE, width=3)
    fig.lines((621, 186), ["the same discrete", "Lagrangian in joint",
                           "coordinates"], size=13, anchor="start")
    fig.save(
        "TwoFormulations.svg",
        "Distance between simulations of a double pendulum with hinges and "
        "in joint coordinates",
        "Two curves on a logarithmic axis over 25 seconds. The curve for the "
        "same discrete Lagrangian starts at 1e-16 metres, grows "
        "exponentially, and reaches the size of the pendulum after about 20 "
        "seconds. The curve for the discrete Lagrangian of Part I rises to "
        "about 0.01 metres within the first second.",
    )


def arm_motion():
    """The arm of seven links in three poses, and two motor torques."""
    data = np.load(os.path.join(HERE, "fig_chapter17.npz"))
    x, R, torques = data["arm"], data["arm_R"], data["torques"]
    lengths = np.array([0.17, 0.17, 0.2, 0.2, 0.2, 0.2, 0.1])
    fig = Figure(780, 350)
    fig.text((170, 26), "The arm at 0, 0.5 and 1 s", size=15, weight="bold")
    base, scale = (170, 62), 200
    view = np.array([0.80, 0.55, 0.0])
    px = lambda p: (base[0] + scale * float(p @ view),
                    base[1] - scale * float(p[2]
                                            + 0.12 * (p[0] - p[1])))
    fig.line((96, 56), (244, 56), stroke=INK, width=5)
    colors = {0: "#afb8c1", 49: "#6e9bd1", 99: BLUE}
    for k, color in colors.items():
        spots = [np.zeros(3)]
        for i in range(7):
            half = R[k, i] @ np.array([0, 0, -0.5 * lengths[i]])
            spots.append(x[k, i] + half)
        fig.polyline([px(p) for p in spots], stroke=color, width=7)
        for p in spots[1:-1]:
            fig.circle(px(p), 3.6, fill="#ffffff", stroke=INK, width=1.2)
        tip = px(spots[-1])
        fig.text((tip[0] + 14, tip[1] + 8),
                 {0: "0 s", 49: "0.5 s", 99: "1 s"}[k], fill=INK, size=13,
                 anchor="start")
    axes = Axes(fig, (430, 50, 752, 286), (0, 1.5), (-20, 45))
    axes.frame([0, 0.5, 1.0, 1.5], [-20, 0, 20, 40], "time (s)",
               "motor torque (N m)")
    time = 0.01 * np.arange(len(torques))
    for j, color in ((1, BLUE), (3, ORANGE), (5, GREEN)):
        axes.curve(time, torques[:, j], stroke=color, width=2.4)
        axes.label(1.5, torques[-1, j], f"joint {j + 1}", fill=color,
                   dx=-8, dy=18 if j == 5 else -9, anchor="end")
    fig.save(
        "ArmMotion.svg",
        "A ceiling-mounted arm of seven links and its motor torques",
        "Left: the arm at three times. It hangs straight down at 0 seconds "
        "and folds into a bent pose at 1 second. Right: the torques of "
        "joints 2, 4 and 6 over 1.5 seconds rise during the motion and stay "
        "constant while the arm holds its final pose.",
    )


FIGURES = [rod_length, constraint_step, impulse_direction, joint_types,
           step_paths, four_bar, joint_graph, separation, arm_motion]

if __name__ == "__main__":
    names = sys.argv[1:]
    for figure in FIGURES:
        if not names or figure.__name__ in names:
            figure()
