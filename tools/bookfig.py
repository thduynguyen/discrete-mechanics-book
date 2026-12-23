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
import math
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

    def arrow(self, p0, p1, stroke=INK, width=2.4, head=10, dash=None):
        """A line from p0 to p1 with a filled arrow head at p1."""
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        norm = math.hypot(dx, dy)
        ux, uy = dx / norm, dy / norm
        base = (p1[0] - head * ux, p1[1] - head * uy)
        self.line(p0, base, stroke=stroke, width=width, dash=dash)
        side = 0.45 * head
        self.polygon([p1, (base[0] - side * uy, base[1] + side * ux),
                      (base[0] + side * uy, base[1] - side * ux)],
                     fill=stroke, stroke=stroke, width=0.5)

    def polygon(self, points, fill="none", stroke=INK, width=1.5,
                opacity=None):
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        extra = f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.add(
            f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linejoin="round"{extra}/>'
        )

    def lines(self, pos, labels, leading=18, **style):
        """Several lines of text, one below the other."""
        for i, label in enumerate(labels):
            self.text((pos[0], pos[1] + i * leading), label, **style)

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


class Axes:
    """A plotting area of a figure, with linear or logarithmic axes.

    `box` is (left, top, right, bottom) in pixels.
    """

    def __init__(self, fig, box, xlim, ylim, xlog=False, ylog=False):
        self.fig, self.box = fig, box
        self.xlog, self.ylog = xlog, ylog
        self.xlim = [math.log10(x) for x in xlim] if xlog else list(xlim)
        self.ylim = [math.log10(y) for y in ylim] if ylog else list(ylim)

    def px(self, x, y):
        """The pixel position of a data point."""
        left, top, right, bottom = self.box
        x = math.log10(x) if self.xlog else x
        y = math.log10(y) if self.ylog else y
        (x0, x1), (y0, y1) = self.xlim, self.ylim
        return (left + (right - left) * (x - x0) / (x1 - x0),
                bottom - (bottom - top) * (y - y0) / (y1 - y0))

    def frame(self, xticks, yticks, xlabel, ylabel, xnames=None, ynames=None):
        """Background, grid lines, tick labels and axis labels."""
        fig, (left, top, right, bottom) = self.fig, self.box
        fig.rect(left, top, right - left, bottom - top, fill="#fafbfc",
                 stroke=GRID, width=1.0)
        x_ref = 10 ** self.xlim[0] if self.xlog else self.xlim[0]
        y_ref = 10 ** self.ylim[0] if self.ylog else self.ylim[0]
        for i, y in enumerate(yticks):
            py = self.px(x_ref, y)[1]
            fig.line((left, py), (right, py), stroke=GRID, width=1.0)
            fig.text((left - 8, py + 4), ynames[i] if ynames else f"{y:g}",
                     fill=MUTED, size=12, anchor="end")
        for i, x in enumerate(xticks):
            px = self.px(x, y_ref)[0]
            fig.line((px, bottom), (px, bottom + 5), stroke=MUTED, width=1.0)
            fig.text((px, bottom + 20), xnames[i] if xnames else f"{x:g}",
                     fill=MUTED, size=12)
        fig.text(((left + right) / 2, bottom + 42), xlabel, fill=INK, size=13)
        fig.text((left, top - 10), ylabel, fill=INK, size=13, anchor="start")

    def curve(self, xs, ys, stroke=BLUE, width=2.0, dash=None):
        self.fig.polyline([self.px(x, y) for x, y in zip(xs, ys)],
                          stroke=stroke, width=width, dash=dash)

    def markers(self, xs, ys, fill=BLUE, r=4.5):
        for x, y in zip(xs, ys):
            self.fig.circle(self.px(x, y), r, fill=fill, stroke=BG, width=1.5)

    def label(self, x, y, text, fill=INK, dx=0, dy=0, size=13,
              anchor="start", weight="bold"):
        px, py = self.px(x, y)
        self.fig.text((px + dx, py + dy), text, fill=fill, size=size,
                      anchor=anchor, weight=weight)
