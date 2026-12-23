# Guide for writing chapters

This guide records the conventions of *Discrete Mechanics and Variational
Integrators*, so that new and edited chapters read consistently. Before
writing, read `CLAUDE.md` for the prose principles and `appendix_a.md` for
the shared notation.

Paths below are relative to the repository root; `tools/README.md` explains
how to run the tools.

## 1. Reader and style

The reader is a graduate student or researcher who knows numerical
optimization, Lie groups at the level of GTSAM, and Python with NumPy, and who
wants to build a rigid-body simulator and understand why it is correct.
`CLAUDE.md` lists what the reader does and does not know.

- State the general formulation first, then its special cases, then its
  realization in code, then examples (`CLAUDE.md`, "Order of exposition").
- Give the answer first, then the derivation. Open each section and
  subsection by stating the problem it solves (connecting to the
  preceding section's unresolved obstacle), its goal and promise, and
  its deliverable equation or result up front with a skip cue; then make
  every remaining paragraph deliver on that promise (`CLAUDE.md`, "Section
  openings and skimming"). Do **NOT** add a redundant italic summary
  sentence under section or subsection headings.
- Read `python3 tools/skeleton.py chapterNN.md` without the paragraph
  bodies. The topic sentences alone must explain why each new concept is
  needed and what it achieves. See `CLAUDE.md`, "Section openings and
  skimming".
- Keep topic sentences short (at most 25 words) and single-claim. Check
  with `python3 tools/skeleton.py --flagged chapterNN.md`.
- Introduce a concept in the theory chapter whose general statement needs
  it. Hint at generalizations in the **Where this leads** paragraph of the
  Summary.
- Name a special case by the choice that produces it: "the trapezoidal
  discrete Lagrangian gives the Störmer-Verlet method".
- Name a protocol after the mathematical object it stands for, and
  introduce it only after the mathematics that defines it.
- Back every mathematical claim with a formula, and assert every quoted
  numerical value in the chapter's companion notebook.
- Define every symbol before using it and register shared symbols in
  `appendix_a.md`.
- Put optional proofs, lengthy algebra or side remarks inside collapsible
  MyST dropdowns:

      :::{dropdown} Proof that the midpoint map is symplectic
      ...
      :::

  Never use raw HTML (`<details>`, `<br>`, `<div>`): MyST does not typeset
  maths inside raw HTML.
- Maths is plain TeX in `$...$` and `$$...$$`; multi-line displays use
  `\begin{aligned}` inside `$$`. In table cells write `\mid`, never `|`.
- The site numbers every displayed formula and every figure by chapter
  (`(1.3)`, `Figure 1.1`). `tools/assemble.py` writes the numbering into
  `myst.yml` and chapter front matter; never number by hand.
- Refer to a formula or figure by number, never by position ("above",
  "below"). Label a formula with `(chapterNN-eq-name)=` directly above its
  `$$` after a blank line, and refer to it as `[](#chapterNN-eq-name)`.
- The site draws a vertical rule after the first column of every table
  (`custom.css`). Wrap tables with two key columns in `:::{div}` /
  `:class: keys-2` / `:::` and tables with no key column in `:class: keys-0`.
- Cross-reference chapters as `[Chapter 3](chapter03.md)`.
- Wrap prose at about 78 columns.

## 2. Chapter skeletons

Every chapter opens with a topic paragraph: the question left open by the
previous chapter, what this chapter establishes, what it assumes, and who
can skip it. Every chapter ends with a Summary and a References section.
The sections between them depend on the kind of chapter.

**Theory chapter.**

    # Chapter NN: Title

    The topic paragraph, opening with the simulation problem that the
    general statement solves.

    ## 1. Motivation (titled by its content)
    ## 2. Statement
    ## 3. Derivation
    ## 4. Consequences
    ## 5. Summary
    (chapterNN-references)=
    ## 6. References

Section 1 answers "where does the general statement come from?" before the
statement appears. It starts from what the reader already knows (Newton's
law, the previous part) and arrives at the form that Section 2 states in
general. A Theory chapter whose statement follows directly from the
previous chapter may fold the motivation into the first paragraphs of
Statement.

**Special cases chapter.**

    ## 1. The general result and its free choices
    ## 2. to N-2. One section per special case, titled by the method's name
    ## N-1. Summary
    ## N. References

Section 1 ends with a table: one row per special case, with the choice
that produces it and the section that derives it.

**Realization chapter.**

    ## 1. From mathematical objects to protocols
    ## 2. to N-3. One section per protocol, with the classes that satisfy it
    ## N-2. Solving a step
    ## N-1. Summary
    ## N. References

Section 1 ends with a table: one row per mathematical object, with its
protocol and the classes that satisfy it.

**Examples chapter.**

    ## 1. Systems and parameters
    ## 2. to N-3. One section per experiment
    ## N-2. Failure modes and trade-offs
    ## N-1. Summary
    ## N. References

The **Summary** opens with "Three things carry forward from this chapter."
followed by three bullet points with their key formulas, and ends with a
paragraph titled **Where this leads** linking to upcoming chapters.

Do not write a "Previous / Next" footer or front matter by hand;
`tools/assemble.py` adds and updates both.

## 3. Running examples

Each part realizes its theory on the same few systems, so that special
cases can be compared directly:

1. **Part I, flat coordinates.** Simple pendulum ($m = 1$, $\ell = 1$,
   $g = 9.81$, $L(\theta, \dot{\theta}) = \frac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$)
   and planar double pendulum in joint angles, with and without a motor
   torque and joint damping.
2. **Part II, Lie groups.** Free rigid body with three distinct moments of
   inertia on $\mathrm{SO}(3)$; rigid body with gravity and thrust on
   $\mathrm{SE}(3)$.
3. **Part III, constraints.** The double pendulum of Part I as two rigid
   bodies joined by hinges; a serial robot arm.
4. **Part IV, contact.** Block on a floor: falling, sliding to rest, and
   rocking on a face; block held between two fingers.
5. **Part V, batched simulation.** In-hand reorientation of a block.
6. **Part VI, extensions.** The pendulum and the free rigid body for higher
   order; a skate on a slope and a ball on a turntable for velocity
   constraints; a pendulum that hits a wall and the rocking block for impact
   times.

Every Examples chapter states the parameters of the systems it runs.

## 4. Companion code and notebooks

The companion code is Python on JAX. A Realization chapter defines
protocols and classes; an Examples chapter runs them in its notebook.

- Give every mathematical object one `typing.Protocol`, named after the
  object: `Lagrangian`, `DiscreteLagrangian`, `LieGroup`, `Constraint`,
  `ContactLaw`. Give every special case one class that satisfies the
  protocol. Write each algorithm once, against protocols only.
- Make every class a dataclass that JAX treats as a tree of arrays, so
  that `jit`, `grad` and `vmap` apply to functions of it.
- Obtain derivatives with `jax.grad` and `jax.jacfwd`. Derive a derivative
  by hand in the text only where the derivation teaches the mathematics,
  and assert that it equals the automatic one.
- Enable 64-bit floats (`jax.config.update("jax_enable_x64", True)`) in
  every notebook; the energy and momentum tests need them.
- Give every array a fixed shape. Represent a set of varying size, such as
  the active contacts, by a fixed-capacity array with a mask, and bound
  every iteration by a fixed count.
- Quote code in the text only to show a protocol or the class of a special
  case; refer to the source file for the rest.

Write `tools/src/chapterNN_examples.py` in percent format (see `tools/nb.py`)
and generate the `.ipynb` with:

    python3 tools/nb.py chapterNN_examples

- First cell: markdown title `# Chapter NN examples: ...` linking to
  `https://thduynguyen.github.io/discrete-mechanics-book/chapterNN`.
- Second cell: imports (`jax`, `numpy`, `plotly`).
- Prefer Plotly for interactive figures inside notebooks.
- Fix random seeds (`jax.random.key(0)`).
- Pin every numerical value quoted in the chapter text with `assert`
  (`np.isclose` / `np.allclose`).

## 5. Figures

Write `tools/src/fig_chapterNN.py`, or one script for a whole part such as
`tools/src/fig_part4.py`, using `tools/bookfig.py` to generate clean SVGs in
`figures/`. A notebook that computes data for a figure writes them to
`tools/src/fig_chapterNN.npz`. Embed every figure using a MyST `{figure}`
directive with `:label:`, `:alt:`, and a one-sentence caption:

    :::{figure} figures/Name.svg
    :label: fig-name
    :alt: Concise description for readers who cannot see the figure.

    One-sentence caption.
    :::

Refer to every figure at least once in the text as `[](#fig-name)`.

## 6. Checking

Before committing a chapter:

1. `python3 tools/skeleton.py --flagged chapterNN.md`
2. `python3 tools/lint.py chapterNN.md`
3. `python3 tools/assemble.py`
4. `myst build --html && python3 tools/check_site.py`

## 7. References

Label the section `(chapterNN-references)=`. Cite by number in order of
first citation, linking each number to its labelled entry:

    (chapterNN-references)=
    ## 7. References

    (chNN-marsden2001)=
    \[1\] J. E. Marsden and M. West, "Discrete mechanics and variational
    integrators", *Acta Numerica*, 2001. Foundational survey of discrete
    Lagrangians, discrete Euler-Lagrange equations, and symplectic properties.

In running text write `Marsden and West [\[1\]](#chNN-marsden2001)`, never
`Marsden and West (2001)`. `tools/lint.py` enforces numbering, labels and
citations automatically.
