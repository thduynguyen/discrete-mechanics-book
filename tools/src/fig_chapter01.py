"""Generate Figure 1.1: phase-space trajectories of the harmonic oscillator."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bookfig import Figure, BLUE, RED, GREEN, ORANGE, INK, MUTED, GRID


def simulate_explicit_euler(h, steps):
    q, p = 1.0, 0.0
    pts = [(q, p)]
    for _ in range(steps):
        q_next = q + h * p
        p_next = p - h * q
        q, p = q_next, p_next
        pts.append((q, p))
    return pts


def simulate_implicit_euler(h, steps):
    q, p = 1.0, 0.0
    pts = [(q, p)]
    denom = 1.0 + h * h
    for _ in range(steps):
        q_next = (q + h * p) / denom
        p_next = (p - h * q) / denom
        q, p = q_next, p_next
        pts.append((q, p))
    return pts


def simulate_verlet(h, steps):
    q, p = 1.0, 0.0
    pts = [(q, p)]
    for _ in range(steps):
        p_half = p - 0.5 * h * q
        q_next = q + h * p_half
        p_next = p_half - 0.5 * h * q_next
        q, p = q_next, p_next
        pts.append((q, p))
    return pts


def main():
    fig = Figure(820, 320)
    h = 0.25
    steps = 32
    panels = [
        ("Explicit Euler", RED, simulate_explicit_euler(h, steps)),
        ("Implicit Euler", ORANGE, simulate_implicit_euler(h, steps)),
        ("Störmer–Verlet", GREEN, simulate_verlet(h, steps)),
    ]

    exact = [
        (math.cos(2 * math.pi * i / 180), -math.sin(2 * math.pi * i / 180))
        for i in range(181)
    ]

    panel_w = 240
    gap = 25
    left0 = 40
    top = 48
    size = 220
    lim = 2.0

    for idx, (label, color, traj) in enumerate(panels):
        x0 = left0 + idx * (panel_w + gap)
        cx = x0 + size / 2
        cy = top + size / 2
        scale = (size / 2) / lim

        def to_px(pt):
            return (cx + pt[0] * scale, cy - pt[1] * scale)

        fig.rect(x0, top, size, size, fill="#fafbfc", stroke=GRID, width=1.0, rx=4)
        fig.line((x0, cy), (x0 + size, cy), stroke=GRID, width=1.0)
        fig.line((cx, top), (cx, top + size), stroke=GRID, width=1.0)

        # Exact unit circle in dashed blue
        fig.polyline([to_px(pt) for pt in exact], stroke=BLUE, width=1.6, dash="5,4")

        # Clip trajectory to panel bounds for clean rendering
        clipped = [
            to_px(pt) for pt in traj
            if abs(pt[0]) <= lim and abs(pt[1]) <= lim
        ]
        fig.polyline(clipped, stroke=color, width=2.2)

        # Start marker (1, 0)
        fig.circle(to_px((1.0, 0.0)), 4.0, fill=INK, stroke="#ffffff", width=1.2)

        fig.text((cx, top - 14), label, fill=INK, size=14, weight="600")
        fig.text((x0 + size - 10, cy - 6), "q", fill=MUTED, size=12, anchor="end")
        fig.text((cx + 8, top + 14), "p", fill=MUTED, size=12, anchor="start")

    # Legend at bottom
    ly = top + size + 28
    fig.line((230, ly - 4), (260, ly - 4), stroke=BLUE, width=1.8, dash="5,4")
    fig.text((268, ly), "Exact orbit (H = 0.5)", fill=MUTED, size=12, anchor="start")
    fig.circle((445, ly - 4), 4.0, fill=INK, stroke="#ffffff", width=1.2)
    fig.text((455, ly), "Initial state (q_0, p_0) = (1, 0)", fill=MUTED, size=12, anchor="start")

    out = fig.save(
        "HarmonicPhasePortrait.svg",
        "Harmonic oscillator phase-space trajectories under three integrators",
        "Three panels comparing explicit Euler (spiraling outward), implicit "
        "Euler (spiraling inward), and Störmer–Verlet (staying on a closed "
        "ellipse near the exact unit circle) for the unit harmonic oscillator.",
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
