# Writing the discrete mechanics book

This repository holds the book *Discrete Mechanics and Variational
Integrators*. Before writing or editing any chapter, apply the principles
below; `tools/WRITING_GUIDE.md` gives the conventions, the chapter skeleton
and the running examples, and `tools/README.md` explains the tools.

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
   reader has that question, what it assumes and who can skip it. Under
   every section heading, one italic sentence states what the section
   establishes. The first sentence of every paragraph makes the paragraph's
   claim, and the rest of the paragraph grounds it. A reader who reads only
   first paragraphs and first sentences must get a correct outline of the
   book.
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
     dropdown, or numbers that the notebook asserts. Nothing is used
     before it is defined.
   - *Pathos* is the reader's wish to know. Start from the simulation
     problem the reader wants to solve ("keep a simulated pendulum from
     gaining energy over ten thousand steps"), not from an abstract
     definition.

**Write the skeleton first.** Before expanding or editing a chapter, write
its topic sentences alone, one per paragraph, and read them as a sequence:
they must tell the story and connect without the bodies. Run
`python3 tools/skeleton.py chapterNN.md` to inspect a chapter's skeleton
and `python3 tools/skeleton.py --flagged chapterNN.md` to catch long or
compound topic sentences.

## Topic sentences

Assume that the reader reads the topic sentences and skips every body. Each
topic sentence obeys four rules:

- **One idea, in a short sentence.** State one claim in about twenty words.
  Do not join a second claim with ", and", ", but", ", so", a colon or a
  semicolon; put the second claim in the body or in its own paragraph.
- **Connect to the previous topic sentence, never to its body.** Every term
  in a topic sentence was introduced by an earlier topic sentence or
  section thesis, comes from the chapter's named prerequisites, or is
  introduced by the sentence itself.
- **The formula immediately follows its topic sentence.** When a paragraph
  is about a formula, a table or a figure, the topic sentence says in words
  what it shows and ends with a colon, and the formula comes next. Explain
  the symbols after the formula.
- **Do not presuppose what the paragraph establishes.** State the result;
  do not refer to the result as already known.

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

Robotics engineers, physicists, computer graphics practitioners and
advanced undergraduates who know multivariable calculus, linear algebra and
basic ordinary differential equations. No prior exposure to differential
geometry or symplectic mechanics is assumed; geometric ideas are built
from concrete simulation problems.
