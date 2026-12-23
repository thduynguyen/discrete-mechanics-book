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
    "Rigid-body simulation from one discrete variational principle: "
    "variational integrators, Lie groups, constraints and contact as "
    "special cases, realized as Python protocols in JAX."
)
REPO = "thduynguyen/discrete-mechanics-book"
GITHUB = f"https://github.com/{REPO}"
SITE = "https://thduynguyen.github.io/discrete-mechanics-book/"

PARTS = [
    ("Part I: The variational principle in flat coordinates", range(1, 8),
     "Lagrange's equations, Hamilton's principle and the Lagrange-d'Alembert "
     "principle, their discrete counterparts, and the classical symplectic "
     "integrators as special cases."),
    ("Part II: Symmetry and Lie groups", range(8, 14),
     "The principle on a Lie group, adjoint and coadjoint actions, "
     "Euler-Poincaré reduction, and Lie group variational integrators, with "
     "the rigid body as a special case."),
    ("Part III: Constraints", range(14, 19),
     "Holonomic constraints through Lagrange multipliers, with SHAKE, "
     "RATTLE, joints and minimal coordinates as special cases."),
    ("Part IV: Contact", range(19, 25),
     "The one-step contact law of nonsmooth mechanics, with exact Coulomb "
     "friction, convex relaxations and compliant contact as special cases."),
    ("Part V: Batched simulation", range(25, 27),
     "The simulator restructured for parallel rollouts, and its step as the "
     "dynamics model of sampling-based control and reinforcement learning."),
    ("Part VI: Extensions", range(27, 30),
     "Higher-order discrete Lagrangians, nonholonomic constraints and "
     "variational collision integrators."),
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
    0: "The discrete variational principle, the methods it contains as "
       "special cases, the parts of the book, and the mapping from "
       "mathematics to code.",
    1: "Newton's second law, virtual work, Lagrange's equations, and the "
       "conservation problem of direct ODE discretization.",
    2: "Hamilton's principle, the Lagrange-d'Alembert principle, conjugate "
       "momentum, Noether's theorem and energy balance.",
    3: "The discrete action, the forced discrete Euler-Lagrange equations, "
       "discrete momentum, discrete Noether's theorem and symplecticity.",
    4: "The continuous limit of the discrete principle, and why constraint "
       "forces drop out of the Euler-Lagrange equations.",
    5: "Symplectic Euler, Störmer-Verlet, implicit midpoint and Newmark "
       "methods, each from one choice of discrete Lagrangian.",
    6: "The protocols Lagrangian, Quadrature, DiscreteLagrangian and "
       "DiscreteForce, and a time step solved by Newton's method.",
    7: "Energy and momentum of the simple and double pendulum, compared "
       "with the Euler and Runge-Kutta methods.",
    8: "The body velocity and its momentum, and the adjoint and coadjoint "
       "actions that move them between frames.",
    9: "The principle on a Lie group, the equations of motion that follow "
       "from it, and the conservation laws of a rotating body.",
    10: "One time step for every Lie group and every map from its Lie algebra, "
        "with its conservation laws and its accuracy.",
    11: "Euler's equations, the Newton-Euler equations, the heavy top, the "
        "Cayley map and the Moser-Veselov integrator.",
    12: "The protocols LieGroup and Retraction, and one step function for "
        "every group.",
    13: "Energy and momentum of a tumbling block over 100,000 steps, and a "
        "body with gravity and thrust.",
    14: "Lagrange multipliers in the discrete principle, the constrained time "
        "step, and the linear system of the impulses.",
    15: "SHAKE, RATTLE and position-based dynamics, joints between bodies, "
        "motors and soft constraints.",
    16: "Joint angles as coordinates of the constraint set, and a step "
        "without multipliers.",
    17: "The protocols Constraint and Joint, and elimination along the tree "
        "of a mechanism.",
    18: "A double pendulum as two hinged bodies, a robot arm with motors, and "
        "a linkage with redundant hinges.",
    19: "Impulses, the gap, Coulomb's law of friction, and contact as a cone "
        "problem.",
    20: "The contact problem of one time step with its compliance and its "
        "friction correction.",
    21: "Exact Coulomb friction, friction pyramids, convex contact, springs "
        "and dampers, restitution and barriers.",
    22: "Projected Gauss-Seidel, Newton's method, operator splitting and an "
        "interior-point method on the same contact problems.",
    23: "The protocols ContactGeometry, Cone, ContactLaw and ContactSolver, "
        "and a time step with joints and contacts.",
    24: "A block that falls, slides and rocks on a floor, and a cube held "
        "between two fingers.",
    25: "Unit quaternions, a step in closed form, and fixed numbers of "
        "contacts and iterations for hundreds of thousands of steps per "
        "second.",
    26: "A controller that plans by simulation turns a cube with four "
        "fingertips, and a study of the model that it needs.",
    27: "Discrete Lagrangians of higher order from polynomial paths and "
        "quadrature rules, and from compositions of steps.",
    28: "Constraints on velocities: a skate, a rolling ball, and sticking "
        "contact as a special case.",
    29: "Impact times as variables of the discrete action, and steps that "
        "adapt their length.",
}
APPENDIX_SUMMARY = {
    "appendix_a.md": "Every symbol of the book, its meaning, and where it is "
                     "first introduced.",
    "appendix_b.md": "Reference formulas for rotations and rigid motions: "
                     "exponential, logarithm, Cayley map, adjoint and their "
                     "derivatives.",
    "appendix_c.md": "Every protocol of the companion code, the mathematical "
                     "object it stands for, and the classes that satisfy it.",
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
        "    - plugins/outline-highlight.mjs",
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
        "This book derives a rigid-body simulator from one statement, the "
        "discrete\nvariational principle. A time step is the stationarity "
        "condition of a\ndiscrete action, with forces, joint impulses and "
        "contact impulses added\nthrough the discrete Lagrange-d'Alembert "
        "principle.", "",
        "Known integrators, constraint methods and contact models appear as "
        "special\ncases of that statement. Every part of the book gives the "
        "general theory\nfirst, then the special cases, then Python protocols "
        "that express the theory\nin code, then examples.", "",
        f"Start with [Chapter 0]({chapter(INTRO)}): it states the principle, "
        "lists its special\ncases, maps the parts of the book, and explains "
        "how to leave margin comments."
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
        "## Companion code", "",
        "The companion code is Python on JAX. Each part defines protocols for "
        "its\nmathematical objects and runs them on physical systems in a "
        "notebook that\nasserts every number quoted in the text. The notebooks "
        "open in Google Colab\nfrom the badge at the top of each chapter.",
        "",
        f"The sources of the chapters, figures, code and tools are at\n"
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
