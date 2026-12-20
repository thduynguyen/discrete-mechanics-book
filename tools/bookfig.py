"""Helpers for writing crisp SVG figures for the book and previewing them.

Usage:
    from bookfig import Figure, BLUE, RED, GREEN, INK
    fig = Figure(820, 320)
    fig.polyline([(40, 260), (200, 100)], stroke=BLUE, width=2.2)
    fig.text((200, 90), "q_{k+1}", fill=INK)
    fig.save("Example.svg", "Title", "Accessible description.")

save() writes the SVG into figures/ and, if rsvg-convert (directly or via pixi)
is available, writes a PNG preview into tools/png/ (ignored by git) for visual
inspection.
"""
import html
import os
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "figures")
PNG = os.path.join(HERE, "png")

INK = "#24292f"
MUTED = "#57606a"
GRID = "#d0d7de"
BG = "#ffffff"
BLUE = "#1a4fa0"
RED = "#cf222e"
GREEN = "#1e7b34"
ORANGE = "#d9730d"
PURPLE = "#6639ba"

SCRIPT_RE = re.compile(r"([_^])(?:\{([^}]+)\}|([^{}\s]))")


def format_math_label(text):
    """Convert _x / _{k+1} / ^2 / ^{n} into SVG <tspan> elements."""
    parts, pos = [], 0
    for match in SCRIPT_RE.finditer(text):
        if match.start() > pos:
            parts.append(html.escape(text[pos:match.start()]))
        kind = match.group(1)
        inner = html.escape(match.group(2) or match.group(3))
        dy = "4" if kind == "_" else "-5"
        reset = "-4" if kind == "_" else "5"
        parts.append(
            f'<tspan font-size="72%" dy="{dy}">{inner}</tspan>'
            f'<tspan dy="{reset}">&#8203;</tspan>'
        )
        pos = match.end()
    if pos < len(text):
        parts.append(html.escape(text[pos:]))
    return "".join(parts)


class Figure:
    def __init__(self, width, height, background=BG):
        self.width = width
        self.height = height
        self.background = background
        self.defs = []
        self.elements = []

    def add(self, svg_fragment):
        self.elements.append(svg_fragment)

    def line(self, p0, p1, stroke=INK, width=1.5, dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{p0[0]:.2f}" y1="{p0[1]:.2f}" '
            f'x2="{p1[0]:.2f}" y2="{p1[1]:.2f}" '
            f'stroke="{stroke}" stroke-width="{width}"{extra}/>'
        )

    def rect(self, x, y, w, h, fill="none", stroke=INK, width=1.2, rx=0):
        rx_attr = f' rx="{rx}"' if rx else ""
        self.add(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{rx_attr}/>'
        )

    def circle(self, center, r, fill=BG, stroke=INK, width=1.5, dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<circle cx="{center[0]:.2f}" cy="{center[1]:.2f}" r="{r:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{extra}/>'
        )

    def polyline(self, points, stroke=BLUE, width=2.0, fill="none", dash=None):
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<polyline points="{pts}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linejoin="round" '
            f'stroke-linecap="round"{extra}/>'
        )

    def text(self, pos, label, fill=INK, size=14, anchor="middle", weight="normal"):
        content = format_math_label(label)
        self.add(
            f'<text x="{pos[0]:.2f}" y="{pos[1]:.2f}" fill="{fill}" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{content}</text>'
        )

    def save(self, filename, title, desc):
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, filename)
        defs_block = (
            f"  <defs>\n    " + "\n    ".join(self.defs) + "\n  </defs>\n"
            if self.defs else ""
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}" '
            f'role="img" aria-labelledby="title desc">\n'
            f'  <title id="title">{html.escape(title)}</title>\n'
            f'  <desc id="desc">{html.escape(desc)}</desc>\n'
            f'{defs_block}'
            f'  <rect width="{self.width}" height="{self.height}" '
            f'fill="{self.background}"/>\n'
            + "\n".join("  " + el for el in self.elements)
            + "\n</svg>\n"
        )
        with open(path, "w") as f:
            f.write(svg)
        self._preview(path, filename)
        return path

    def _preview(self, svg_path, filename):
        rsvg = shutil.which("rsvg-convert")
        if not rsvg:
            return
        os.makedirs(PNG, exist_ok=True)
        png_path = os.path.join(PNG, os.path.splitext(filename)[0] + ".png")
        subprocess.run([rsvg, "-z", "2", svg_path, "-o", png_path], check=False)
