"""Assemble the discrete mechanics book: table of contents, landing page, footers.

Run after chapters change:  python3 tools/assemble.py

It reads the title of every chapter from its first heading and rewrites
  - myst.yml (the table of contents, grouped in parts),
  - index.md (the landing page),
  - footer.md (the site-wide footer),
  - the front matter of every chapter and appendix, which makes the numbers
    of its figures and equations start with its own number (Figure 1.2,
    equation (1.4), Figure A.1),
  - the work-in-progress notice under the title of every page,
  - the "Previous / Next" footer of every chapter and appendix,
  - the chapter list of README.md (between two markers).
Chapters that do not exist yet are left out.

The authors, the copyright line, the site URL and the work-in-progress notice
are constants at the top of this file. To remove the notice from every page,
set NOTICE to None and run this script.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.dirname(HERE) + "/"
README = os.path.join(os.path.dirname(HERE), "README.md")

TITLE = "Discrete Mechanics and Variational Integrators"
DESCRIPTION = (
    "Physics simulation from discrete variational principles: symplectic "
    "integrators, Lie groups, constraints, contact, and differentiable "
    "simulation."
)
REPO = "thduynguyen/discrete-mechanics-book"
GITHUB = f"https://github.com/{REPO}"
SITE = "https://thduynguyen.github.io/discrete-mechanics-book/"

PARTS = [
    ("Part I: Foundations of Discrete Mechanics", range(1, 6),
     "Why standard ODE solvers drift in energy, how Hamilton's principle "
     "discretizes directly into the discrete Euler-Lagrange equations, and "
     "why variational integrators preserve symplectic structure and momentum."),
    ("Part II: Higher-Order and Forced Systems", range(6, 10),
     "Quadrature-based higher-order schemes, external forces and damping via "
     "the discrete Lagrange-d'Alembert principle, adaptive steps, and "
     "multirate splitting for stiff dynamics."),
    ("Part III: Geometry, Rigid Bodies, and Constraints", range(10, 14),
     "Holonomic constraints, Lie-group variational integrators on SO(3) and "
     "SE(3), articulated multibody systems, and nonholonomic constraints."),
    ("Part IV: Contact, Impact, and Friction", range(14, 18),
     "Unilateral constraints, variational impact integrators, complementarity "
     "formulations, Coulomb friction, and assembling a rigid-body contact "
     "simulator."),
    ("Part V: Control, Estimation, and Differentiable Simulation", range(18, 21),
     "Implicit differentiation through variational steps, direct trajectory "
     "optimization with discrete mechanics, and robotics case studies."),
]
APPENDICES = ["appendix_a.md", "appendix_b.md", "appendix_c.md"]
LICENSE = "LICENSE.md"

AUTHORS = ["Duy Ta"]
COPYRIGHT = f"Copyright © 2026 {' and '.join(AUTHORS)}."
# Shown in bold red under the title of every page (see custom.css).
NOTICE = ("**This book is a work in progress.** It is still being written "
          "and revised: its content is incomplete and may contain errors.")
NOTICE_BLOCK = re.compile(r"\n:::\{div\}\n:class: in-progress\n.*?\n:::\n", re.S)


def notice():
    return f"\n:::{{div}}\n:class: in-progress\n{NOTICE}\n:::\n"


INTRO = 0  # chapter00.md, listed before Part I

SUMMARY = {
    0: "Why discrete mechanics matters for simulation, how the book is "
       "organized, the running examples, and how to read and comment.",
    1: "How explicit and implicit Euler distort energy and phase-space volume "
       "on the harmonic oscillator and pendulum, and why Störmer-Verlet "
       "avoids long-term drift.",
    2: "Configuration manifolds, Lagrangians, Hamilton's principle, and the "
       "continuous Euler-Lagrange equations.",
    3: "Discretizing the action integral instead of the ODE, the discrete "
       "Lagrangian, and the discrete Euler-Lagrange equations.",
    4: "Symplectic maps, discrete Noether's theorem for momentum "
       "conservation, and backward error analysis for bounded energy error.",
    5: "Discrete Legendre transforms, position-momentum updates, and the "
       "connection to partitioned Runge-Kutta methods.",
    6: "Constructing high-order variational integrators from quadrature rules "
       "and polynomial function spaces.",
    7: "Incorporating actuators, damping, and external forces through the "
       "discrete Lagrange-d'Alembert principle.",
    8: "Time-reparameterized actions and variable step sizes that preserve "
       "symplectic geometry.",
    9: "Separating fast and slow forces with multirate and splitting "
       "variational schemes.",
    10: "Enforcing holonomic constraints with discrete Lagrange multipliers "
        "and projection-free updates (RATTLE and SHAKE).",
    11: "Variational integrators directly on rotation and pose manifolds "
        "SO(3) and SE(3) without coordinate singularities.",
    12: "Articulated rigid-body chains in maximal and minimal coordinates.",
    13: "Velocity-level nonholonomic constraints such as rolling wheels and "
        "skates in discrete mechanics.",
    14: "Unilateral constraints, impact times, and energy-momentum consistent "
        "variational collision integrators.",
    15: "Multi-contact simulation through linear and nonlinear "
        "complementarity problems.",
    16: "Friction cones, maximum dissipation, and time-stepping with "
        "Coulomb friction.",
    17: "Putting geometry, constraints, contact, and friction together into a "
        "complete rigid-body simulator.",
    18: "Computing exact gradients through variational steps via the implicit "
        "function theorem and discrete adjoints.",
    19: "Discrete mechanics and optimal control (DMOC): direct trajectory "
        "optimization with variational defects.",
    20: "System identification, state estimation, and robotics simulation "
        "case studies.",
}
APPENDIX_SUMMARY = {
    "appendix_a.md": "Every symbol of the book, its meaning, and where it is "
                     "first introduced.",
    "appendix_b.md": "Reference formulas for Lie groups SO(3) and SE(3), "
                     "exponential maps, and Cayley maps.",
    "appendix_c.md": "Summary table of variational integrators, their "
                     "discrete Lagrangians, order, and preserved invariants.",
}


FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)


def front_matter(name):
    """The numbering prefix of a page: 1 for chapter01.md, A for appendix_a.md."""
    prefix = (str(int(name[7:9])) if name.startswith("chapter")
              else name[len("appendix_")].upper())
    return f"---\nnumbering:\n  enumerator: {prefix}.%s\n---\n"


def title_of(name):
    text = FRONT_MATTER.sub("", open(DOC + name).read(), count=1)
    return text.split("\n", 1)[0].strip().lstrip("# ").strip()


def chapter(n):
    return f"chapter{n:02d}.md"


def exists(name):
    return os.path.exists(DOC + name)


def notebook(n):
    name = f"chapter{n:02d}_examples.ipynb"
    return name if exists(name) else None


def write_toc():
    lines = [
        f"# {TITLE}: build with",
        "#   myst build --html     (or: myst start)",
        "# The table of contents below is generated by",
        "# tools/assemble.py from the chapter headings.",
        "version: 1",
        "project:",
        f'  title: "{TITLE}"',
        f'  description: "{DESCRIPTION}"',
        f"  github: {GITHUB}",
        "  authors:",
        *[f"    - name: {author}" for author in AUTHORS],
        "  # Every figure and every display formula is numbered. The front",
        "  # matter of each chapter puts the chapter number in front.",
        "  numbering:",
        "    figure:",
        "      enabled: true",
        "    equation:",
        "      enabled: true",
        "  # Readers' comments: loads the public Hypothesis client on every page.",
        "  plugins:",
        "    - plugins/hypothesis.mjs",
        "  toc:",
        "    - file: index.md",
    ]
    if exists(chapter(INTRO)):
        lines.append(f"    - file: {chapter(INTRO)}")
    for part, numbers, _ in PARTS:
        present = [n for n in numbers if exists(chapter(n))]
        if not present:
            continue
        lines += [f'    - title: "{part}"', "      children:"]
        for n in present:
            lines.append(f"        - file: {chapter(n)}")
            if notebook(n):
                lines += ["          children:",
                          f"            - file: {notebook(n)}"]
    present = [name for name in APPENDICES if exists(name)]
    if present:
        lines += ["    - title: Appendices", "      children:"]
        lines += [f"        - file: {name}" for name in present]
    if exists(LICENSE):
        lines.append(f"    - file: {LICENSE}")
    lines += [
        "site:",
        "  template: book-theme",
        f"  title: {TITLE}",
        "  options:",
        "    style: custom.css",
        "  parts:",
        "    footer: footer.md",
        "",
    ]
    with open(DOC + "footer.md", "w") as f:
        f.write(
            f"{COPYRIGHT} Text and figures are licensed under CC BY 4.0; "
            f"example code is under the BSD 3-Clause license. "
            f"See [License and authorship]({LICENSE}).\n"
        )
    with open(DOC + "myst.yml", "w") as f:
        f.write("\n".join(lines))


def short(title):
    """'Chapter 1: Why ordinary integrators drift' -> 'Why ordinary integrators drift'."""
    return re.sub(r"^(Chapter \d+|Appendix [A-Z]): ", "", title)


def write_index():
    out = [f"# {TITLE}", ""]
    if NOTICE:
        out += notice().strip("\n").split("\n") + [""]
    out += [
        "This book builds physics simulators from discrete mechanics and "
        "variational\nintegrators. Instead of discretizing Newton's or "
        "Lagrange's equations of\nmotion directly, a variational integrator "
        "discretizes Hamilton's action\nprinciple and derives the time-stepping "
        "map from stationarity of the discrete\naction.", "",
        "That shift yields simulators that preserve momentum exactly, keep "
        "energy\nerror bounded over long horizons, respect Lie-group geometry "
        "such as\nrotations and rigid-body poses, and handle constraints, "
        "impacts, and\ndifferentiation cleanly.", "",
        f"Start with the [introduction]({chapter(INTRO)}): it motivates the "
        "variational\napproach, maps out the chapters, introduces the running "
        "examples, and\nexplains how to leave margin comments."
        if exists(chapter(INTRO)) else "", "",
    ]
    if exists(chapter(INTRO)):
        out += [
            f"0. [{short(title_of(chapter(INTRO)))}]({chapter(INTRO)}). "
            f"{SUMMARY[INTRO]}", "",
        ]
    for part, numbers, blurb in PARTS:
        present = [n for n in numbers if exists(chapter(n))]
        if not present:
            continue
        out += [f"## {part}", "", blurb, ""]
        for n in present:
            line = (f"{n}. [{short(title_of(chapter(n)))}]({chapter(n)}). "
                    f"{SUMMARY[n]}")
            if notebook(n):
                line += f" [Run the examples]({notebook(n)})."
            out.append(line)
        out.append("")
    present = [name for name in APPENDICES if exists(name)]
    if present:
        out += ["## Appendices", ""]
        for name in present:
            out.append(f"- [{title_of(name)}]({name}). "
                       f"{APPENDIX_SUMMARY[name]}")
        out.append("")
    out += [
        "## Running the examples", "",
        "Each chapter has a companion notebook with the code of its examples,\n"
        "executed, with every number quoted in the chapter checked by an "
        "assertion.\nThe notebooks open in Google Colab from the badge at the "
        "top of each\nchapter and require only `numpy`, `scipy`, and `plotly`.",
        "",
        f"The sources of the chapters, figures, notebooks, and tools are at\n"
        f"[`{REPO}`]({GITHUB}).", "",
        "## Author and license", "",
        f"{COPYRIGHT} The text and figures are licensed under CC BY 4.0, and "
        "the\nexample code and tools are under the BSD 3-Clause license. "
        f"See\n[License and authorship]({LICENSE}).", "",
    ]
    with open(DOC + "index.md", "w") as f:
        f.write("\n".join(out))


FOOTER = re.compile(r"\n+---\n+(Previous|Next): .*\Z", re.S)


def write_footers():
    pages = [chapter(INTRO)] if exists(chapter(INTRO)) else []
    pages += [chapter(n) for _, numbers, _ in PARTS for n in numbers
              if exists(chapter(n))]
    pages += [name for name in APPENDICES if exists(name)]
    for i, name in enumerate(pages):
        text = FRONT_MATTER.sub("", open(DOC + name).read(), count=1)
        # The work-in-progress notice, directly under the title.
        text = NOTICE_BLOCK.sub("", text, count=1)
        if NOTICE:
            title, rest = text.split("\n", 1)
            text = title + "\n" + notice() + rest
        text = FOOTER.sub("", text).rstrip("\n")
        links = []
        if i > 0:
            links.append(f"Previous: [{title_of(pages[i - 1])}]"
                         f"({pages[i - 1]}).")
        if i + 1 < len(pages):
            links.append(f"Next: [{title_of(pages[i + 1])}]({pages[i + 1]}).")
        with open(DOC + name, "w") as f:
            f.write(front_matter(name) + text + "\n\n---\n\n"
                    + "\n".join(links) + "\n")


BEGIN, END = "<!-- chapters:begin -->", "<!-- chapters:end -->"


def write_readme():
    if not os.path.exists(README):
        return
    text = open(README).read()
    if BEGIN not in text:
        return
    rows = []
    if exists(chapter(INTRO)):
        rows += [f"- 0. [{short(title_of(chapter(INTRO)))}]"
                 f"({chapter(INTRO)})", ""]
    for part, numbers, _ in PARTS:
        present = [n for n in numbers if exists(chapter(n))]
        if not present:
            continue
        rows.append(f"**{part}**\n")
        for n in present:
            row = f"- {n}. [{short(title_of(chapter(n)))}]({chapter(n)})"
            if notebook(n):
                row += f" ([notebook]({notebook(n)}))"
            rows.append(row)
        rows.append("")
    present = [name for name in APPENDICES if exists(name)]
    if present:
        rows.append("**Appendices**\n")
        rows += [f"- [{short(title_of(name))}]({name})"
                 for name in present]
        rows.append("")
    head, rest = text.split(BEGIN)
    tail = rest.split(END)[1]
    with open(README, "w") as f:
        f.write(head + BEGIN + "\n" + "\n".join(rows) + END + tail)


if __name__ == "__main__":
    write_toc()
    write_index()
    write_footers()
    write_readme()
    chapter_numbers = [n for _, numbers, _ in PARTS for n in numbers]
    print("assembled:", sum(exists(chapter(n)) for n in chapter_numbers),
          "chapters,", sum(exists(a) for a in APPENDICES), "appendices")
