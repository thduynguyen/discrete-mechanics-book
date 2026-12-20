#!/usr/bin/env python3
"""List the readers' public Hypothesis comments on the book, page by page.

The comments are public Hypothesis annotations (https://hypothes.is) attached
to pages under the published GitHub Pages site. An API token in
HYPOTHESIS_TOKEN is optional for public reads.

    python3 tools/comments.py                 # the open comments
    python3 tools/comments.py --all           # the closed ones as well
    python3 tools/comments.py chapter01       # one page, or several

Hypothesis has no "resolved" status, so the convention is: a comment is
closed when a reply to it starts with "done", "fixed" or "resolved", or when
the comment or a reply has one of those words as a tag.
"""

import argparse
import json
import os
import re
import sys
import textwrap
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent
API = "https://hypothes.is/api"
SITE_PREFIX = "https://thduynguyen.github.io/discrete-mechanics-book/"
CLOSED = ("done", "fixed", "resolved")
WIDTH = 78


def pages():
    """The pages of the book in reading order, as {name: title}."""
    result = {}
    for file in re.findall(r"file: (\S+)", (DOC / "myst.yml").read_text()):
        stem, extension = os.path.splitext(file)
        title = None
        if extension == ".md":
            heading = re.search(r"^# (.*)", (DOC / file).read_text(), re.M)
            title = heading and heading.group(1)
        result[page_name(stem)] = title
    return result


def page_name(path):
    """The name MyST gives a page: 'chapter01_examples' is at
    /chapter01-examples, and the front page is 'index'."""
    cleaned = path.rstrip("/")
    prefix_path = urllib.parse.urlparse(SITE_PREFIX).path.rstrip("/")
    if prefix_path and cleaned.startswith(prefix_path):
        cleaned = cleaned[len(prefix_path):]
    last = cleaned.rstrip("/").rsplit("/", 1)[-1]
    return last.lower().replace("_", "-") or "index"


def get(endpoint, token=None, **query):
    """One call of the Hypothesis API."""
    headers = {"Authorization": "Bearer " + token} if token else {}
    request = urllib.request.Request(
        f"{API}/{endpoint}?{urllib.parse.urlencode(query)}",
        headers=headers)
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def fetch(token=None):
    """Every public annotation under SITE_PREFIX, the oldest first."""
    rows, after = [], {}
    while True:
        batch = get("search", token, wildcard_uri=SITE_PREFIX + "*",
                    limit=200, sort="created", order="asc", **after)["rows"]
        if not batch:
            return rows
        rows += batch
        after = {"search_after": batch[-1]["created"]}


def threads(rows):
    """Group the annotations as (comment, replies), in the order given."""
    replies = {}
    for row in rows:
        if row.get("references"):
            replies.setdefault(row["references"][0], []).append(row)
    return [(row, replies.get(row["id"], [])) for row in rows
            if not row.get("references")]


def is_closed(comment, replies):
    tags = {tag.lower() for row in [comment] + replies for tag in row["tags"]}
    return bool(tags & set(CLOSED)) or any(
        reply["text"].strip().lower().startswith(CLOSED) for reply in replies)


def author(row):
    name = (row.get("user_info") or {}).get("display_name")
    return name or re.sub(r"^acct:|@.*$", "", row["user"])


def quote(comment):
    """The passage a comment is attached to, or None for a page note."""
    for target in comment.get("target", []):
        for selector in target.get("selector", []):
            if selector.get("type") == "TextQuoteSelector":
                return " ".join(selector["exact"].split())
    return None


def wrap(text, indent):
    """Wrap every paragraph of a text, keeping the paragraphs apart."""
    lines = []
    for paragraph in text.strip().split("\n"):
        lines += textwrap.wrap(paragraph, WIDTH, initial_indent=indent,
                               subsequent_indent=indent) or [""]
    return "\n".join(lines)


def show(comment, replies, closed):
    passage = quote(comment)
    if passage:
        passage = textwrap.shorten(passage, 2 * WIDTH, placeholder=" …")
        passage = f'"{passage}"'
    else:
        passage = "(note on the page)"
    state = " [closed]" if closed else ""
    print(f"\n  {author(comment)}, {comment['created'][:10]}{state}")
    print(wrap(passage, "    > "))
    if comment["text"].strip():
        print(wrap(comment["text"], "    "))
    if comment["tags"]:
        print("    tags: " + ", ".join(comment["tags"]))
    for reply in replies:
        print(f"      {author(reply)}, {reply['created'][:10]}:")
        print(wrap(reply["text"], "        "))
    print("    " + comment["links"]["incontext"])


def report(rows, show_closed=False, only=()):
    """Print the comments by page, in the reading order of the book."""
    titles = pages()
    order = {name: index for index, name in enumerate(titles)}
    by_page, open_count, closed_count = {}, 0, 0
    for comment, replies in threads(rows):
        # A highlight without a note is a reader's own mark, not a comment.
        if not comment["text"].strip() and not comment["tags"] and not replies:
            continue
        name = page_name(urllib.parse.urlparse(comment["uri"]).path)
        if only and name not in only:
            continue
        closed = is_closed(comment, replies)
        open_count += not closed
        closed_count += closed
        if closed and not show_closed:
            continue
        by_page.setdefault(name, []).append((comment, replies, closed))

    for name in sorted(by_page, key=lambda name: order.get(name, len(order))):
        entries = by_page[name]
        title = titles.get(name) or entries[0][0].get(
            "document", {}).get("title", [name])[0]
        print(f"\n{'=' * 10} {title} ({name}): {len(entries)}")
        for entry in entries:
            show(*entry)

    hint = " (--all shows them)" if closed_count and not show_closed else ""
    print(f"\n{open_count} open, {closed_count} closed{hint}")


def main():
    parser = argparse.ArgumentParser(
        description="List the readers' public Hypothesis comments on the book.")
    parser.add_argument("pages", nargs="*", metavar="page",
                        help="page names such as chapter01 or appendix_a; "
                        "all pages when omitted")
    parser.add_argument("--all", action="store_true",
                        help="show the closed comments as well")
    arguments = parser.parse_args()

    token = os.environ.get("HYPOTHESIS_TOKEN")
    try:
        rows = fetch(token)
    except urllib.error.URLError as error:
        sys.exit(f"Hypothesis could not be reached: {error}")
    only = {page_name(os.path.splitext(page)[0]) for page in arguments.pages}
    report(rows, arguments.all, only)


if __name__ == "__main__":
    main()
