#!/usr/bin/env python3
"""Print the topic-sentence skeleton of a chapter.

The skeleton is the chapter title, every section heading with its italic
thesis line, and the first sentence of every paragraph. Read it alone before
expanding or editing a chapter: if it does not tell the story by itself, the
paragraphs are wrong, not the sentences inside them.

A topic sentence states one claim in a short sentence. One that is longer
than WORDS words, or that joins two claims with ", and", ", but", ", so", a
semicolon or a colon, is printed with a flag. A colon at the end of the
sentence, which introduces the formula or the list that follows, is fine.

Text that resumes a paragraph after its formula, table or list is printed
with "..." and is not a topic sentence: the story must hold without it. Text
resumes a paragraph when the paragraph so far is one sentence that runs into
the formula, or when the text starts in lower case. One sentence that itself
runs into a formula is a topic sentence.

    python3 tools/skeleton.py chapter00.md [chapter01.md ...]
    python3 tools/skeleton.py --flagged chapter00.md [chapter01.md ...]

With --flagged, only the flagged topic sentences are printed, each with its
file and line.
"""

import re
import sys

SKIP = ("(", "![", "- ", "\\[", "---", "**Run", "Next:", "Previous:", "|")
WORDS = 25
JOINTS = (", and ", ", but ", ", so ", "; ", ": ")


def flags(sentence, topic=True):
    """Return the reasons why a sentence is too long or holds two claims."""
    found = []
    count = len(sentence.split())
    if count > WORDS:
        found.append(f"{count} words")
    if topic:
        plain = re.sub(r"\$[^$]*\$|\[[^\]]*\]\([^)]*\)", "x", sentence)
        found += [f'"{joint.strip()}"' for joint in JOINTS if joint in plain]
    return f"   <-- {', '.join(found)}" if found else ""


def skeleton(path, flagged=False):
    text = open(path).read()
    source = text.split("\n")
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)  # front matter
    # Longest fences first, so that a directive goes with what it contains.
    for colons in ("::::", ":::"):
        text = re.sub(rf"^{colons}\{{dropdown\}} ([^\n]*).*?\n{colons}\n",
                      r"[dropdown: \1]\n", text, flags=re.S | re.M)
        text = re.sub(rf"^{colons}\{{(div|figure)\}}.*?\n{colons}\n", "", text,
                      flags=re.S | re.M)
    text = re.sub(r"^\([\w-]+\)=\n", "", text, flags=re.M)
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    # A footnote definition is not a paragraph of the chapter.
    text = re.sub(r"^\[\^[^\]]+\]:.*(?:\n[ \t]+.*)*", "", text, flags=re.M)
    text = re.sub(r"\n\|[^\n]*", "", text)
    resumes = False  # the previous text ran into a formula, table or list
    for paragraph in re.split(r"\n\s*\n", text):
        p = paragraph.strip().replace("\n", " ")
        if not p or p.startswith(SKIP) or re.match(r"\d+\. ", p):
            continue
        if p.startswith("#"):
            resumes = False
            if not flagged:
                print("\n" + p)
        elif p.startswith("[dropdown"):
            if not flagged:
                print("      " + p)
        elif p.startswith("*") and p.endswith("*") and not p.startswith("**"):
            if not flagged:
                print("  > " + p.strip("*"))
        else:
            # A colon ends the sentence only where a formula or a list follows.
            lead = re.match(r"\*\*[^*]+\*\* ", p)  # "**Where this leads.** "
            body = p[lead.end():] if lead else p
            m = re.match(r"(.*?(?:[.!?](?=\s|$)|:$))", body)
            sentence = m.group(1) if m else body
            single = sentence == body
            resumed = sentence[0].islower() or resumes and not (
                single and sentence.endswith(":"))
            resumes = single and not re.search(r"[.!?][)*]*$", p)
            if flagged:
                if not resumed and flags(sentence):
                    first = paragraph.strip().split("\n")[0]
                    line = next((i + 1 for i, text_line in enumerate(source)
                                 if first in text_line), 0)
                    print(f"{path}:{line}: {sentence}{flags(sentence)}")
            elif resumed:
                print("      ... " + sentence + flags(sentence, topic=False))
            else:
                print("  - " + sentence + flags(sentence))


if __name__ == "__main__":
    flagged = "--flagged" in sys.argv
    for path in sys.argv[1:]:
        if path == "--flagged":
            continue
        if not flagged:
            print("=" * 10, path)
        skeleton(path, flagged)
