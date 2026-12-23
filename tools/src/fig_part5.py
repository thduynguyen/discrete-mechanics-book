"""Generate the figures of Parts V and VI (Chapters 24 to 28).

Reads the data files that the notebooks of Chapters 23 to 28 write:
    for n in 23 24 25 26 27 28; do python3 tools/nb.py chapter${n}_examples; done
    python3 tools/src/fig_part5.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from bookfig import (Axes, Figure, BG, BLUE, RED, GREEN, ORANGE, PURPLE, INK,
                     MUTED, GRID)
from fig_part4 import PALE_GREY, Camera, draw_box, load

TINTS = ("#d3dff1", "#c3d3ea", "#e8effa")


def matrix(a):
    """The rotation matrix of a unit quaternion."""
    w, x, y, z = a
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def palm(fig, view, reach=0.075, height=0.0):
    """A square patch of the plane z = 0."""
    corners = [np.array([a * reach, b * reach, height])
               for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    fig.polygon([view(c) for c in corners], fill=PALE_GREY, stroke=GRID,
                width=1.2)


def hand_scene(fig, view, R, x, tips, half=0.03, radius=0.01, tints=TINTS,
               patch=True):
    """A cube and spherical fingertips, drawn from back to front."""
    if patch:
        palm(fig, view)
    depth = [(float(view.view @ t), i) for i, t in enumerate(tips)]
    center = float(view.view @ x)
    for back in (True, False):
        for d, i in sorted(depth):
            if (d < center) == back:
                fig.circle(view(tips[i]), radius * view.scale, fill="#f6d9b8",
                           stroke=ORANGE, width=1.6)
        if back:
            draw_box(fig, view, R, x, np.full(3, half), tints)


def contact_slots():
    """Three simulations of a batch and their contact slots."""
    data = load(24)
    fig = Figure(780, 372)
    names = ("Resting on the palm", "Tipping over an edge", "Held in the air")
    for column, (k, name) in enumerate(zip((0, 4, 11), names)):
        cx = 138 + 252 * column
        fig.text((cx, 26), name, size=15, weight="bold")
        view = Camera((cx, 178), 1150.0, azimuth=-1.05, elevation=0.42)
        hand_scene(fig, view, matrix(data["quat"][k, 0]), data["x"][k, 0],
                   data["x"][k, 1:])
        left, y, cell = cx - 114, 262, 19
        for i in range(12):
            x0 = left + i * cell
            on = data["slots"][k, i] > 1e-9
            color = BLUE if i < 8 else ORANGE
            fig.rect(x0, y, cell, cell, fill=color if on else BG,
                     stroke=MUTED, width=1.1)
            if not on:
                fig.text((x0 + cell / 2, y + 14), "0", fill=MUTED, size=12)
        fig.text((left + 4 * cell, y + 40), "eight corners", fill=BLUE,
                 size=13, weight="bold")
        fig.text((left + 10 * cell, y + 40), "fingers", fill=ORANGE,
                 size=13, weight="bold")
    fig.rect(214, 338, 15, 15, fill=BLUE, stroke=MUTED, width=1.1)
    fig.rect(233, 338, 15, 15, fill=ORANGE, stroke=MUTED, width=1.1)
    fig.text((256, 350), "positive impulse", size=13, anchor="start")
    fig.rect(404, 338, 15, 15, fill=BG, stroke=MUTED, width=1.1)
    fig.text((411.5, 350), "0", fill=MUTED, size=11)
    fig.text((427, 350), "no contact, impulse zero", size=13, anchor="start")
    fig.save(
        "ContactSlots.svg",
        "The contact slots of three simulations",
        "Three scenes with a cube, a palm and four fingertips, and a row of "
        "twelve cells below each. The first eight cells belong to the corners "
        "of the cube and the last four to the fingertips. In the first scene, "
        "the cube rests on the palm, and four corner cells are filled. In the "
        "second, the cube tips over an edge, and two corner cells and three "
        "finger cells are filled. In the third, the fingers hold the cube in "
        "the air, and only the four finger cells are filled.",
    )


def throughput():
    """Time steps per second against the size of the batch."""
    data = load(24)
    fig = Figure(780, 340)
    axes = Axes(fig, (84, 44, 560, 270), (0.8, 5200), (0, 360), xlog=True)
    axes.frame([1, 8, 64, 512, 4096], [0, 100, 200, 300],
               "simulations in the batch", "time steps per second (thousands)")
    fig.line(axes.px(0.8, 200), axes.px(5200, 200), stroke=INK, width=1.6,
             dash="6 5")
    axes.label(5200, 200, "goal of the controller", dx=10, dy=5)
    for size, color, name, dy in ((1, MUTED, "one device", 5),
                                  (8, BLUE, "eight devices", 5)):
        x, y = data[f"sizes{size}"], 1e-3 * data[f"speeds{size}"]
        axes.curve(x, y, stroke=color, width=2.4)
        axes.markers(x, y, fill=color)
        axes.label(x[-1], y[-1], name, fill=color, dx=22, dy=dy)
    fig.save(
        "Throughput.svg",
        "Throughput of batches of simulations",
        "Two curves of time steps per second against the number of "
        "simulations, on a logarithmic axis from 1 to 4096. One device rises "
        "from about 60 thousand to 90 thousand and stays flat. Eight devices "
        "cross the dashed goal of 200 thousand at 64 simulations and reach "
        "about 300 thousand at 512.",
    )


def work_precision():
    """Accuracy against work, and the energy error of a long run."""
    data = load(26)
    fig = Figure(780, 400)
    fig.text((205, 26), "Error after one second", size=15, weight="bold")
    axes = Axes(fig, (66, 60, 345, 335), (0.25, 32), (3e-11, 3e-2),
                xlog=True, ylog=True)
    decades = [10.0 ** -k for k in (2, 4, 6, 8, 10)]
    names = [f"10^{{−{k}}}" for k in (2, 4, 6, 8, 10)]
    axes.frame([0.3, 1, 3, 10, 30], decades, "computing time (ms)",
               "error of the rotation (rad)", ynames=names)
    fig.rect(74, 224, 128, 102, fill="#fafbfc", stroke="none")
    for row, (label, color) in enumerate((     # from the top to the bottom
            ("order 2", MUTED), ("quadratic path", GREEN),
            ("three steps", ORANGE), ("five steps", BLUE),
            ("cubic path", PURPLE))):
        _, seconds, errors = data[f"work {label}"].T
        keep = errors > 5e-11                     # above the reference error
        x, y = 1e3 * seconds[keep], errors[keep]
        axes.curve(x, y, stroke=color, width=2.2)
        axes.markers(x, y, fill=color, r=3.8)
        height = 236 + 20 * row
        fig.line((78, height), (98, height), stroke=color, width=2.2)
        fig.circle((88, height), 3.8, fill=color, stroke=BG, width=1.5)
        fig.text((105, height + 4), label, fill=color, size=13,
                 anchor="start", weight="bold")
    fig.text((565, 26), "Energy error over 1,000 seconds", size=15,
             weight="bold")
    axes = Axes(fig, (440, 60, 656, 335), (0, 1000), (5e-9, 2e-3), ylog=True)
    axes.frame([0, 250, 500, 750, 1000], [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8],
               "simulated time (s)", "largest relative error in 10 s",
               ynames=[f"10^{{−{k}}}" for k in (3, 4, 5, 6, 7, 8)])
    for label, color, name, dy in (
            ("order 2", MUTED, "order 2", 5),
            ("Runge-Kutta 4", RED, "Runge-Kutta 4", 5),
            ("three steps", ORANGE, "three steps", 5),
            ("quadratic path", GREEN, "quadratic path", 0),
            ("five steps", BLUE, "five steps", 9)):
        errors = data[f"energy {label}"]
        axes.curve(data["times"], errors, stroke=color, width=2.4)
        axes.label(1000, errors[-1], name, fill=color, dx=9, dy=dy)
    fig.save(
        "WorkPrecision.svg",
        "Work, accuracy and energy of methods of order two, four and six",
        "Left: the error of the rotation of a tumbling block after one second "
        "against the computing time, both on logarithmic axes. The curve of "
        "order two falls slowly from 0.01 at 0.3 milliseconds to 0.000003 at "
        "19 milliseconds. The curves of the compositions of three and five "
        "steps cross it near 0.003 and 0.002 and fall twice as steeply. The "
        "quadratic path lies to the right of both compositions. The cubic "
        "path is the steepest and passes the five steps near 0.000001. Right: "
        "the largest relative energy error in every 10 seconds over 1000 "
        "seconds. Order two, three steps, the quadratic path and five steps "
        "are horizontal lines at 0.0005, 0.000005, 0.00000006 and "
        "0.00000003. The curve of the Runge-Kutta method of order four "
        "rises from 0.0000006 to 0.00005.",
    )


def marked_box(fig, view, R, x, half, marks, plain="#e2eaf6"):
    """A box whose faces have fixed colours, so that a turn is visible.

    `marks` maps (axis, sign) to a colour.
    """
    for axis in range(3):
        for sign in (-1.0, 1.0):
            if sign * (R[:, axis] @ view.view) <= 1e-9:
                continue
            others = [k for k in range(3) if k != axis]
            corners = []
            for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                c = np.zeros(3)
                c[axis], c[others[0]], c[others[1]] = sign, a, b
                corners.append(view(x + R @ (c * half)))
            fig.polygon(corners, fill=marks.get((axis, sign), plain),
                        stroke=INK, width=1.3)


def cube_turns():
    """Snapshots of the two tasks, and the angle to the goal."""
    data = load(25)
    fig = Figure(780, 420)
    marks = {(1, -1.0): "#f0a7ad", (2, 1.0): "#f3e3a8"}
    times = {"turn": (0.002, 0.08, 0.16, 0.3), "tip": (0.002, 0.2, 0.24, 0.4)}
    for row, (name, title) in enumerate((("turn", "Turn about the vertical"),
                                         ("tip", "Tip over an edge"))):
        top = 26 + 198 * row
        fig.text((18, top), title, size=15, weight="bold", anchor="start")
        for k, t in enumerate(times[name]):
            i = int(round(t / 0.002)) - 1
            cx, cy = 74 + 122 * k, top + 118
            view = Camera((cx, cy), 780.0, azimuth=-1.05, elevation=0.42)
            palm(fig, view, reach=0.066)
            R = matrix(data[f"quat_{name}"][i])
            x, tips = data[f"x_{name}"][i, 0], data[f"x_{name}"][i, 1:]
            push = data[f"push_{name}"][i]
            center = float(view.view @ x)
            order = np.argsort([view.view @ tip for tip in tips])
            for back in (True, False):
                for j in order:
                    if (view.view @ tips[j] < center) == back:
                        fig.circle(view(tips[j]), 7.8, fill="#f6d9b8",
                                   stroke=ORANGE if push[j] > 0.05 else MUTED,
                                   width=2.4 if push[j] > 0.05 else 1.2)
                if back:
                    marked_box(fig, view, R, x, np.full(3, 0.03), marks)
            fig.text((cx, top + 172), f"{t:.2f} s" if t > 0.01 else "0 s",
                     size=13, fill=MUTED)
        axes = Axes(fig, (570, top + 14, 760, top + 128), (0, 1), (0, 1.7))
        axes.frame([0, 0.5, 1], [0, 0.5, 1, 1.5], "time (s)",
                   "angle to the goal (rad)")
        for angles in data[f"angle_{name}"]:
            axes.curve(0.002 * np.arange(1, 501), np.minimum(
                angles[:500], 1.7), stroke=BLUE, width=1.4)
    fig.save(
        "CubeTurns.svg",
        "A cube that four fingertips turn and tip",
        "Two rows of four pictures of a cube with a red and a yellow face and "
        "four fingertips. In the first row, the cube turns about the vertical "
        "by 90 degrees within 0.3 seconds, and the red face moves from the "
        "left to the right. In the second row, the cube tips over its front "
        "edge within 0.4 seconds, and the yellow face moves from the top to "
        "the front. Next to each row, five curves show the angle to the goal, "
        "which falls from 1.57 radians to nearly zero within half a second.",
    )


def skate_and_ball():
    """A skate on a slope, and a ball on a turntable."""
    data = load(27)
    fig = Figure(780, 330)
    fig.text((205, 26), "Skate on a slope", size=15, weight="bold")
    axes = Axes(fig, (62, 60, 350, 265), (0, 8), (1.3, 0))
    axes.frame([0, 2, 4, 6, 8], [0, 0.5, 1.0], "across the slope (m)",
               "down the slope (m)")
    for name, color in (("start", RED), ("middle", BLUE)):
        path = data[name]
        keep = path[:, 1] < 8
        axes.curve(np.concatenate([[0], path[keep, 1]]),
                   np.concatenate([[0], path[keep, 0]]), stroke=color,
                   width=2.4)
    axes.label(0, 1.3, "constraint in the middle of the step", fill=BLUE,
               dx=10, dy=-26)
    axes.label(0, 1.3, "constraint at the start of the step", fill=RED,
               dx=10, dy=-9)
    fig.text((590, 26), "Ball on a turntable", size=15, weight="bold")
    axes = Axes(fig, (445, 60, 750, 265), (0, 22), (0.345, 0.366))
    axes.frame([0, 5.5, 11, 16.5, 22], [0.35, 0.355, 0.36, 0.365], "time (s)",
               "radius of its circle (m)")
    centre = np.array([0.3 - 0.35, 0.0])
    for name, color, dash in (("contact", RED, None), ("centred", BLUE, None),
                              ("constraint", INK, "2 7")):
        r = np.linalg.norm(data[name][:, :2] - centre, axis=1)
        t = 0.01 * np.arange(len(r))
        axes.curve(t[::20], r[::20], stroke=color, width=2.6, dash=dash)
    axes.label(9.5, 0.3585, "contact, velocity", fill=RED, dx=-6, dy=-13,
               anchor="end")
    axes.label(9.5, 0.3585, "at the start", fill=RED, dx=-6, dy=4,
               anchor="end")
    axes.label(22, 0.35, "contact, velocity in the middle", fill=BLUE, dx=-8,
               dy=-10, anchor="end")
    axes.label(22, 0.35, "velocity constraint (dotted)", fill=INK, dx=-8,
               dy=22, anchor="end")
    fig.save(
        "SkateAndBall.svg",
        "A skate on a slope and a ball on a turntable",
        "Left: two paths of a skate, seen from above the slope. The blue path "
        "consists of equal arches that return to the upper edge. The red path "
        "has the same arches but moves down the slope by about 0.3 metres "
        "within 8 metres. Right: the radius of the circle of a ball against "
        "time. With the contact velocity at the start of the step, it grows "
        "from 0.350 to 0.363 metres in 22 seconds. With the velocity in the "
        "middle and with the velocity constraint, it stays at 0.350 metres.",
    )


def impact_node():
    """Energy errors of two impact laws, and the tilt of the block."""
    data, block = load(28), load(23)
    fig = Figure(780, 330)
    fig.text((205, 26), "Energy of an elastic pendulum", size=15,
             weight="bold")
    axes = Axes(fig, (62, 60, 350, 265), (0, 8), (-12, 12))
    axes.frame([0, 2, 4, 6, 8], [-10, -5, 0, 5, 10], "time (1000 s)",
               "energy error (percent)")
    t = np.linspace(0, 8, data["discrete"].shape[1] + 1)
    for row in data["discrete"]:
        axes.curve(t, np.clip(np.concatenate([[0], 100 * row]), -12, 12),
                   stroke="#d98a92", width=1.2)
    axes.curve(t, np.concatenate([[0], 100 * data["node"][0]]), stroke=BLUE,
               width=2.8)
    axes.label(0, -12, "discrete energy kept", fill=RED, dx=10, dy=-26)
    axes.label(0, -12, "energy at the node kept", fill=BLUE, dx=10, dy=-9)
    fig.text((590, 26), "Tilt of the rocking block", size=15, weight="bold")
    axes = Axes(fig, (445, 60, 750, 265), (0, 1.2), (-0.23, 0.23))
    axes.frame([0, 0.3, 0.6, 0.9, 1.2], [-0.2, -0.1, 0, 0.1, 0.2], "time (s)",
               "tilt (rad)")
    alpha, rate = float(block["alpha"]), float(block["rate"])
    ratio, dt = float(block["ratio"]), 1e-4
    ts, thetas, tilt, speed, side = [0.0], [0.2], 0.2, 0.0, 1.0
    for k in range(1, 12001):                     # semi-implicit Euler
        speed -= dt * rate ** 2 * math.sin(alpha - tilt)
        tilt += dt * speed
        if tilt < 0:                              # the edge changes
            tilt, speed, side = -tilt, -ratio * speed, -side
        if k % 40 == 0:
            ts.append(k * dt)
            thetas.append(side * tilt)
    axes.curve(ts, thetas, stroke=INK, width=2.4)
    keep = block["rock0"][0] <= 1.2
    axes.curve(block["rock0"][0][keep], block["rock0"][1][keep], stroke=RED,
               width=2.0)
    n = len(data["tilt20"])
    axes.markers(np.concatenate([[0], 0.02 * np.arange(1, n + 1)]),
                 np.concatenate([[0.2], data["tilt20"]]), fill=BLUE, r=3.6)
    axes.label(0.36, 0.2, "exact", fill=INK, dy=2)
    axes.label(0.36, 0.2, "impact nodes, h = 20 ms", fill=BLUE, dy=19)
    axes.label(0.36, 0.2, "Chapter 23, h = 10 ms", fill=RED, dy=36)
    fig.save(
        "ImpactNode.svg",
        "Impact nodes: energy and tilt",
        "Left: the energy error of a pendulum that hits a wall elastically, "
        "against time up to 8000 seconds. Eight red curves for the law that "
        "keeps the discrete energy wander to errors of about 5 percent, some "
        "up and some down. The blue curve for the law that keeps the energy "
        "at the node stays at zero. Right: the tilt of the rocking block "
        "against time. Blue points for impact nodes with a step of 20 "
        "milliseconds lie on the exact black curve, which swings between both "
        "sides with falling amplitude. The red curve of the contact step with "
        "10 milliseconds has smaller amplitudes and comes to rest after 0.7 "
        "seconds.",
    )


CHAPTERS = {f.__name__: f for f in (
    contact_slots, throughput, cube_turns, work_precision, skate_and_ball,
    impact_node)}

if __name__ == "__main__":
    for name in sys.argv[1:] or CHAPTERS:
        CHAPTERS[name]()
