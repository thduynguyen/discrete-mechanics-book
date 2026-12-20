# Guide for writing chapters

This guide records the conventions of *Discrete Mechanics and Variational
Integrators*, so that new and edited chapters read consistently. Before
writing, read `CLAUDE.md` for the prose principles and `appendix_a.md` for
the shared notation.

Paths below are relative to the repository root; `tools/README.md` explains
how to run the tools.

## 1. Reader and style

The reader knows multivariable calculus, linear algebra and basic ODEs, and
wants to understand and implement physically faithful simulators.

- Give the answer first, then the derivation. Under each section heading,
  one italic sentence states what the section establishes; the first
  paragraph explains why the reader needs it.
- Keep topic sentences short (at most 25 words) and single-claim. Check
  with `python3 tools/skeleton.py --flagged chapterNN.md`.
- Introduce a concept only where it is first used. Hint at generalizations
  in the **Where this leads** paragraph of the Summary.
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

## 2. Chapter skeleton

    # Chapter NN: Title

    The topic paragraph: the simulation question left open by the previous
    chapter, what this chapter establishes, what it assumes, and who can
    skip it.

    **Run the examples.** The code of this chapter's examples is in the
    companion notebook [chapterNN_examples.ipynb](chapterNN_examples.ipynb),
    which runs online:
    [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thduynguyen/discrete-mechanics-book/blob/main/chapterNN_examples.ipynb)

    ## 1. Motivation and physical example
    ## 2. Variational formulation
    ## 3. Update map and conserved quantities
    ## 4. Implementation and numerical verification
    ## 5. Failure modes and trade-offs
    ## 6. Summary
    (chapterNN-references)=
    ## 7. References

The **Summary** opens with "Three things carry forward from this chapter."
followed by three bullet points with their key formulas, and ends with a
paragraph titled **Where this leads** linking to upcoming chapters.

Do not write a "Previous / Next" footer or front matter by hand;
`tools/assemble.py` adds and updates both.

## 3. Running examples

Reuse a small family of concrete physical systems across chapters so that
methods can be compared directly:

1. **Harmonic oscillator** (Chapter 1): unit mass $m = 1$, stiffness
   $k = 1$, natural frequency $\omega = 1$, initial state
   $(q_0, p_0) = (1, 0)$, energy $H(q, p) = \frac{1}{2}(p^2 + q^2) = 0.5$.
2. **Simple nonlinear pendulum** (Chapter 1): $m = 1$, length $\ell = 1$,
   gravity $g = 9.81$, $L(\theta, \dot{\theta}) = \frac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$.
3. **Planar double pendulum** (Part I–III): coupled nonlinear inertia matrix
   $M(q)$, chaotic trajectories, holonomic constraint formulation.
4. **Free and actuated 3D rigid body** (Part III): rotation matrix
   $R \in \mathrm{SO}(3)$ and pose $(R, x) \in \mathrm{SE}(3)$.
5. **Bouncing and sliding block** (Part IV): unilateral floor constraint
   $\phi(q) \ge 0$, impact restitution, and Coulomb friction.

Every companion notebook defines the system it runs so it executes
standalone in Colab.

## 4. Companion notebooks

Write `tools/src/chapterNN_examples.py` in percent format (see `tools/nb.py`)
and generate the `.ipynb` with:

    python3 tools/nb.py chapterNN_examples

- First cell: markdown title `# Chapter NN examples: ...` linking to
  `https://thduynguyen.github.io/discrete-mechanics-book/chapterNN`.
- Second cell: imports (`numpy`, `scipy`, `plotly`).
- Prefer Plotly for interactive figures inside notebooks.
- Fix random seeds (`np.random.default_rng(0)`).
- Pin every numerical value quoted in the chapter text with `assert`
  (`np.isclose` / `np.allclose`).

## 5. Figures

Write `tools/src/fig_chapterNN.py` using `tools/bookfig.py` to generate
clean SVGs in `figures/`. Embed every figure using a MyST `{figure}`
directive with `:label:`, `:alt:`, and a one-sentence caption:

    :::{figure} figures/Name.svg
    :label: chapterNN-fig-name
    :alt: Concise description for readers who cannot see the figure.

    One-sentence caption.
    :::

Refer to every figure at least once in the text as `[](#chapterNN-fig-name)`.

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
