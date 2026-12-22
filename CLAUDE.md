# Writing the discrete mechanics book

This repository holds the book *Discrete Mechanics and Variational
Integrators*. Before writing or editing any chapter, apply the principles
below; `tools/WRITING_GUIDE.md` gives the conventions, the chapter skeletons
and the running examples, and `tools/README.md` explains the tools.

## Order of exposition

The book states a general formulation first and derives everything else from
it. `chapter00.md` states the discrete variational principle; each part
states the form the principle takes for its class of systems; known
integrators, constraint methods and contact models then appear as special
cases. Every part has four kinds of chapter, in this order:

1. **Theory.** State the general formulation of the part and derive its
   consequences.
2. **Special cases.** Recover each known method from the general result by
   naming the choice that produces it.
3. **Realization.** Give every mathematical object of the theory a Python
   protocol with the same name, and every special case a class that
   satisfies the protocol. The code is written in JAX, which specializes
   each generic function for the classes it is called with.
4. **Examples.** Run the code on the running examples of the part; the
   companion notebook asserts every number that the text quotes.

Never derive a result on an example and generalize afterwards. An example
may illustrate a general statement in one sentence beside it; a worked
example belongs in an Examples chapter.

## Principles

1. **Care about the cognitive load and the motivation of the reader.**
   Everything that follows a topic sentence must answer the reader's
   question "why do I care?" before it answers "what is it?". Write
   demand-driven: introduce nothing before the sentence that needs it, and
   precede every new object with the problem it solves (goal, obstacle,
   resolution). The reader does not need to remember anything; they need a
   story, and whether they remember depends on how it is told. So a chapter
   never opens with a list of things to remember; the summary at its end
   restates what to carry forward, when the reader has the story. When a
   concept is not needed yet, hint that it exists and link to where it is
   introduced; do not define it.
2. **Use topic sentences, topic paragraphs and topic chapters everywhere.**
   The first paragraph of a chapter says what question it takes up, why the
   reader has that question, what it assumes and who can skip it. The first
   sentence of every paragraph makes the paragraph's claim, and the rest of
   the paragraph grounds it. A reader who reads only headings, first
   paragraphs and first sentences must get a correct outline of the book.
3. **Be direct.** No slogans, no rhetorical contrast, no suspense. State a
   claim once, then show it. Bold **NOT** only where a wrong reading is
   likely. A slogan is a phrase made to be remembered instead of to inform:
   an aphorism, a teaser, a formula squeezed into words. Slogans are
   forbidden everywhere, and above all in section titles and topic
   sentences, which are all that a skimming reader reads. A title names
   what its section contains, in the terms of the field: "Discrete
   Euler-Lagrange equations", "Discrete Noether's theorem"; not "Discretize
   the action, not the ODE". A topic sentence states a claim that its
   paragraph can ground.
4. **Ethos, logos, pathos.** The opening of every chapter and of every
   section needs all three, and a reader who misses one of them stops
   reading.
   - *Ethos* is the reader's trust in the author. State the formal object
     of the field under the field's own name, promise what will be
     explained, and deliver all of it.
   - *Logos* is the argument. Every claim follows from what the reader
     already has, and its grounds follow it: a derivation, a proof in a
     dropdown, or numbers that a notebook asserts. Nothing is used before it
     is defined.
   - *Pathos* is the reader's wish to know. Open with the simulation
     problem that the general statement solves ("advance a grasped object
     by one time step without letting it creep"), in one paragraph, then
     state the general formulation. The problem motivates the statement;
     it is not a worked example.
   - Never open a chapter or the book with its full general equation. Show
     the problem first, with a number or a figure, then state the idea in
     words, then give the simplest form of the equation, and add one term
     at a time, each with the reason it is needed.

**Write the skeleton first.** Before expanding or editing a chapter, write
its topic sentences alone, one per paragraph, and read them as a sequence:
they must tell the story and connect without the bodies. Run
`python3 tools/skeleton.py chapterNN.md` to inspect a chapter's skeleton
and `python3 tools/skeleton.py --flagged chapterNN.md` to catch long or
compound topic sentences.

## Section openings and skimming

Open every section and subsection with a clear problem-goal-promise-deliverable
structure before giving any derivation:

1. **Problem (connection).** Connect the opening sentence directly to what the
   preceding section or subsection achieved and what obstacle remains
   unsolved.
2. **Goal and promise.** State what the section sets out to achieve and name
   the steps or ideas it will use to get there.
3. **Deliverable.** State the target equation or result up front, with a brief
   explanation of its symbols and a skip cue so readers who already know the
   derivation can jump ahead.
4. **Delivery.** Every remaining paragraph and subsection must serve and
   deliver on that promise: each step states what the previous equation
   achieved, what obstacle remains, and how the new step removes it, leaving
   no redundant detours and no central identity buried at the end of a
   paragraph.

When two ideas solve different problems, name each idea alongside the problem
it solves, and give each its own subsection if the arguments are substantial.

Read the headings and topic sentences with all paragraph bodies
hidden. Before each new concept, ask: Why does the reader need it now?
What would they be unable to do without it? The topic sentences alone
must supply the motivation and the conclusion. If either appears only in
a paragraph body or an example, revise the skeleton. Use the bodies to
justify the claims, not to supply missing steps in the argument.

## Topic sentences

Assume that the reader reads the topic sentences and skips every body. Each
topic sentence obeys these rules:

- **One idea, in a short sentence.** State one claim in about twenty words.
  Do not join a second claim with ", and", ", but", ", so", a colon or a
  semicolon; put the second claim in the body or in its own paragraph.
- **Connect to the previous topic sentence, never to its body.** Every term
  in a topic sentence was introduced by an earlier topic sentence, comes
  from the chapter's named prerequisites, or is introduced by the sentence
  itself.
- **The formula immediately follows its topic sentence.** When a paragraph
  is about a formula, a table or a figure, the topic sentence says in words
  what it shows and ends with a colon, and the formula comes next. Explain
  the symbols after the formula.
- **Do not presuppose what the paragraph establishes.** State the result;
  do not refer to the result as already known.
- **Name what the paragraph lists.** A topic sentence that announces a
  number of things names them: "forces of two kinds, constraint forces and
  applied forces", not "forces of two kinds".

**Bold a term where it is defined**, once, in the sentence that defines it.
Bold nothing else in running text, except **NOT**.

**Prefer a few large paragraphs to many small ones.** Gather all sentences
that support one claim under one topic sentence, and start a new paragraph
only for a new claim.

## Sentences: the rules of Strunk and White

- **Omit needless words.** Cut "it is worth noting", "in order to", "the
  fact that", "very", "rather", "quite", "simply", "of course".
- **One thought per sentence.** Split compound sentences where each clause
  carries independent information.
- **Keep related words together.** Subject next to verb, modifier next to
  what it modifies, citation or formula next to the noun it belongs to.
- **Use definite, specific, concrete language.** Name the physical system,
  integrator, coordinate or invariant rather than using vague pronouns.
- **Use the active voice**, with the actor as subject: "the Störmer-Verlet
  update preserves", "explicit Euler amplifies", "the simulator solves".
- **The subject must be able to do what the verb says.** A chapter,
  section or dropdown does not prove or compute; write "the proof is in the
  dropdown" or "in Chapter 3, the discrete action yields".
- **Put a comma after an introductory phrase or clause.**
- **Put statements in positive form.**
- **Express coordinate ideas in similar form.**
- **Do not overstate or inject opinion.** Avoid "huge", "powerful",
  "elegant", "remarkably"; let the derivation and numerical checks speak.

## Audience

Graduate students and researchers in robotics, computer graphics and
computational mechanics who want to build a rigid-body simulator and to
understand why it is correct.

The reader knows multivariable calculus, linear algebra, ordinary
differential equations, Newtonian mechanics, and numerical optimization at
the level of Newton's method and nonlinear least squares. The reader also
knows Lie groups as a factor graph library such as GTSAM uses them:
$\mathrm{SO}(3)$, $\mathrm{SE}(3)$, tangent spaces, the exponential map and
retractions. The reader programs in Python with NumPy.

Of Newtonian mechanics, assume only $F = ma$. Review potential energy, the
gradient as a force, work and virtual displacements where they are first
used, starting from an everyday case (gravity, a spring, a ball in a bowl).

The reader is **NOT** assumed to know Lagrangian or Hamiltonian mechanics,
adjoint and coadjoint actions, symplectic geometry, convex analysis or
nonsmooth mechanics. The book builds each of these where a general
statement first needs it.
