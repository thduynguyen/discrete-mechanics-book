"""Check chapters of the book without building the site.

Usage:  python3 tools/lint.py chapter01.md [more.md ...]

Needs KaTeX next to this script, installed once with
    npm install --prefix tools
(or with pixi: pixi exec --spec nodejs -- npm install --prefix tools katex).

Checks, for each Markdown file at the book root:
  - the title is the first line after the front matter;
  - every formula ($...$ and $$...$$) typesets in KaTeX without an error;
  - no line inside $...$ starts with a list marker such as "+";
  - dropdowns (:::{dropdown} ... :::) and code fences are closed;
  - no raw HTML (<details>, <br>, <div>), which MyST does not typeset;
  - every figure and every linked chapter or notebook exists, and every
    link to a label, `[text](#label)` or `[text](chapter01.md#label)`, points
    at a label that exists;
  - every figure is a `:::{figure}` with a `:label:` and a caption, and the
    text refers to it at least once by number, `[](#label)`;
  - a labelled formula is a `(label)=` line directly above its `$$`, not a
    `{math}` directive, whose formula this script would not check;
  - no "|" inside inline maths in a table row (it would split the cell;
    write \\mid instead);
  - references are numbered in order of first citation, every entry is
    labelled `(chNN-key)=` and cited as `[\\[n\\]](#chNN-key)` at least once,
    and the text cites by number rather than by "Author (year)" or by a link
    to the whole reference section.
Prints "OK" or the problems with line numbers. Exit status 1 on problems.
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.dirname(HERE) + "/"
REPO = os.path.dirname(HERE)

KATEX_JS = r"""
const katex = require(process.argv[2] + '/node_modules/katex');
const items = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));
const errors = [];
for (const [line, display, tex] of items) {
  try {
    katex.renderToString(tex, {displayMode: display, throwOnError: true, strict: false});
  } catch (e) { errors.push([line, tex.slice(0, 90), String(e.message).slice(0, 160)]); }
}
console.log(JSON.stringify(errors));
"""


def formulas(lines):
    """Yield (line number, display, tex) for every formula outside code."""
    text, fenced, out = [], False, []
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            text.append((number, ""))
            continue
        text.append((number, "" if fenced else re.sub(r"`[^`]*`", "", line)))
    joined = "\n".join(line for _, line in text)
    starts = [0]
    for _, line in text:
        starts.append(starts[-1] + len(line) + 1)

    def line_of(offset):
        low = 0
        while low + 1 < len(starts) and starts[low + 1] <= offset:
            low += 1
        return low + 1

    spans = []
    for match in re.finditer(r"\$\$(.+?)\$\$", joined, re.S):
        out.append((line_of(match.start()), True, match.group(1)))
        spans.append(match.span())
    blanked = list(joined)
    for a, b in spans:
        for i in range(a, b):
            if blanked[i] != "\n":
                blanked[i] = " "
    blanked = "".join(blanked)
    inline = r"(?<![\\$])\$((?:[^$\n]|\n(?!\s*\n))+?)\$"
    for match in re.finditer(inline, blanked):
        out.append((line_of(match.start()), False, match.group(1)))
    leftover = re.sub(inline, lambda m: re.sub(r"[^\n]", " ", m.group(0)),
                      blanked)
    stray = [line_of(m.start()) for m in re.finditer(r"(?<!\\)\$", leftover)]
    return out, stray


def citations(lines):
    """Problems with the numbered references of a chapter, as (line, text)."""
    problems = []
    section = next((i for i, line in enumerate(lines)
                    if re.match(r"^\(chapter\d\d-references\)=$", line)), None)
    if section is None:
        return problems
    entries, cited, first = {}, {}, {}
    for number, line in enumerate(lines, 1):
        for n, key in re.findall(r"\[\\\[(\d+)\\\]\]\(#(ch\d\d-[a-z0-9]+)\)", line):
            cited.setdefault(key, []).append((number, int(n)))
            first.setdefault(key, len(first) + 1)
        if re.search(r"\[references\]\(#chapter\d\d-references\)", line):
            problems.append((number, "cite the specific entries, not the "
                             "reference section"))
        if number <= section and re.search(
                r"\b[A-Z][a-z]+(?: et al\.| and [A-Z][a-z]+)? \((?:19|20)\d\d\)",
                line):
            problems.append((number, "author (year): cite by number instead"))
    for index in range(section, len(lines) - 1):
        label = re.match(r"^\((ch\d\d-[a-z0-9]+)\)=$", lines[index])
        if label:
            entry = re.match(r"^\\\[(\d+)\\\] ", lines[index + 1])
            if entry:
                entries[label.group(1)] = (index + 1, int(entry.group(1)))
            else:
                problems.append((index + 2, "reference entry must start with "
                                 "\\[n\\]"))
        elif lines[index].startswith("- "):
            problems.append((index + 1, "reference entry as a bullet: label "
                             "it and number it"))
    numbers = [n for _, n in entries.values()]
    if numbers != list(range(1, len(numbers) + 1)):
        problems.append((section + 1, f"reference numbers are {numbers}, "
                         f"not 1..{len(numbers)}"))
    for key, uses in cited.items():
        if key not in entries:
            problems.append((uses[0][0], f"citation of unknown entry {key}"))
            continue
        line, n = entries[key]
        for use_line, use_n in uses:
            if use_n != n:
                problems.append((use_line, f"{key} is entry {n}, cited as {use_n}"))
        if first[key] != n:
            problems.append((line, f"{key} is entry {n} but the {first[key]}"
                             "th to be cited: number in order of first citation"))
    for key, (line, _) in entries.items():
        if key not in cited:
            problems.append((line, f"{key} is never cited"))
    return problems


def labels():
    """Every label of the book: `(label)=` lines and `:label:` options."""
    found = set()
    for name in os.listdir(DOC):
        if name.endswith(".md"):
            text = open(os.path.join(DOC, name)).read()
            found.update(re.findall(r"^\(([\w.-]+)\)=$", text, re.M))
            found.update(re.findall(r"^:label: ([\w.-]+)$", text, re.M))
    return found


def figures(lines, problems):
    """Check the figures of a chapter; return the labels they define."""
    defined = {}
    for number, line in enumerate(lines, 1):
        if re.match(r"^!\[.*\]\(figures/", line):
            problems.append((number, "plain image: use :::{figure} with a "
                             ":label: and a caption"))
        match = re.match(r"^:::+\{figure\} (\S+)$", line)
        if not match:
            continue
        if not os.path.exists(os.path.join(DOC, match.group(1))):
            problems.append((number, f"missing file: {match.group(1)}"))
        end = next(i for i in range(number, len(lines))
                   if re.match(r"^:::+$", lines[i]))
        body = lines[number:end]
        label = next((b[8:] for b in body if b.startswith(":label: ")), None)
        if label is None:
            problems.append((number, "figure without a :label:"))
        else:
            defined[label] = number
        if not any(b and not b.startswith(":") for b in body):
            problems.append((number, "figure without a caption"))
    text = "\n".join(lines)
    for label, number in defined.items():
        if f"](#{label})" not in text:
            problems.append((number, f"figure {label} is never referred to "
                             "in the text: write [](#" + label + ")"))
    return defined


def split_formulas(lines):
    """Lines inside an inline formula that Markdown would read as a list."""
    problems, dollars, block = [], 0, False
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith(("```", "$$")):
            block, dollars = not block, 0
        elif block or not stripped:
            dollars = 0
        else:
            if dollars % 2 and re.match(r"([-+*]|\d+[.)])\s", stripped):
                problems.append((number, "a formula continues with a list "
                                 "marker: move the sign to the line before"))
            dollars += len(re.findall(r"(?<!\\)\$",
                                      re.sub(r"`[^`]*`", "", line)))
    return problems


def node_command(script, items):
    node = shutil.which("node")
    if node:
        return [node, script, HERE, items]
    pixi = shutil.which("pixi") or os.path.expanduser("~/.pixi/bin/pixi")
    return [pixi, "exec", "--spec", "nodejs", "--", "node", script, HERE, items]


def check(name, known=None):
    path = os.path.join(DOC, name)
    lines = open(path).read().split("\n")
    known = labels() if known is None else known
    problems, pending = citations(lines), set()
    first = lines.index("---", 1) + 1 if lines[0] == "---" else 0
    if not lines[first].startswith("# "):
        problems.append((first + 1, "the page must start with its title"))
    figures(lines, problems)
    problems += split_formulas(lines)
    maths, stray = formulas(lines)
    for number in stray:
        problems.append((number, "unpaired $"))
    depth, fenced = 0, False
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
            if "{math}" in stripped:
                problems.append((number, "{math} directive: write the "
                                 "formula in $$ under a (label)= line"))
            continue
        if fenced:
            continue
        for label in re.findall(r"\]\((?:[\w.]+\.md)?#([^)\s]+)\)", line):
            if label not in known:
                problems.append((number, f"link to unknown label: {label}"))
        if re.match(r"^:::+\{", stripped):
            depth += 1
        elif re.match(r"^:::+$", stripped):
            depth -= 1
            if depth < 0:
                problems.append((number, "closing ::: without an opening"))
                depth = 0
        if re.search(r"<(details|summary|br|div|span)\b", line):
            problems.append((number, "raw HTML: use MyST syntax"))
        if "\t" in line:
            problems.append((number, "tab character"))
        if stripped.startswith("|"):
            for tex in re.findall(r"(?<![\\$])\$([^$\n]+?)\$", line):
                if "|" in tex.replace(r"\|", ""):
                    problems.append((number, f"'|' in table maths: ${tex}$ "
                                     "(write \\mid or \\vert)"))
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", line):
            if re.match(r"^(https?:|mailto:)", target):
                continue
            if not os.path.exists(os.path.join(DOC, target)):
                planned = re.fullmatch(
                    r"(chapter\d\d(_examples\.ipynb|\.md)"
                    r"|appendix_[a-z]\.md)", target)
                if planned:
                    pending.add(target)
                else:
                    problems.append((number, f"missing file: {target}"))
    if depth:
        problems.append((len(lines), f"{depth} dropdown(s) not closed"))
    if fenced:
        problems.append((len(lines), "code fence not closed"))

    items = os.path.join(HERE, f".lint_{os.path.basename(name)}.json")
    script = os.path.join(HERE, "katex_check.js")
    with open(items, "w") as f:
        json.dump(maths, f)
    if not os.path.exists(script):
        with open(script, "w") as f:
            f.write(KATEX_JS)
    result = subprocess.run(
        node_command(script, items),
        cwd=REPO, capture_output=True, text=True)
    os.remove(items)
    try:
        for number, tex, message in json.loads(result.stdout.strip().split("\n")[-1]):
            problems.append((number, f"KaTeX: {message} in: {tex}"))
    except Exception:
        problems.append((0, "could not run KaTeX: " + result.stderr[-300:]))

    display = sum(1 for _, d, _ in maths if d)
    print(f"{name}: {len(lines)} lines, {len(maths)} formulas "
          f"({display} display)", "OK" if not problems else "",
          f"| links to files not written yet: {len(pending)}" if pending else "")
    for number, message in sorted(problems):
        print(f"  line {number}: {message}")
    return bool(problems)


if __name__ == "__main__":
    KNOWN = labels()
    sys.exit(1 if any([check(name, KNOWN) for name in sys.argv[1:]]) else 0)
