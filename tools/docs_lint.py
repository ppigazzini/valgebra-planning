r"""Hold every text the tree writes to the rules of `docs/dev/writing.md`.

    uv run --no-sync python tools/docs_lint.py                    # every tracked file
    uv run --no-sync python tools/docs_lint.py README.md          # the named files
    uv run --no-sync python tools/docs_lint.py --commits [REV]    # every message REV reaches
    uv run --no-sync python tools/docs_lint.py --commit-msg FILE  # one message, as a hook

The rules, and what each costs a reader when it breaks:

* **Markdown GitHub renders wrongly.** Its inline math renderer fails silently:
  `$^{238}$U` dangles a superscript, `\\!` inside inline `$...$` prints a literal `!`, and
  a range split across two spans renders the second as source text. Read on every tracked
  `.md`, outside fenced blocks and inline code spans, since a page documenting the rules
  quotes the broken forms.
* **A dead link,** on every tracked `.md`: a relative one, an address of this tree's `main`
  naming a path it does not hold, or an address on the site naming no page it publishes or no
  anchor that page's headings render to. **A relative link in the README**, which is also
  the package's page on PyPI, where none resolves.
* **A link from the site into the developer set.** `mkdocs.yml` excludes `docs/dev/`, so a
  published page linking there resolves in the tree and answers 404 on the site; a published
  page links such a page by its GitHub address instead.
* **A link whose text is a page's file name,** `[method.md](method.md)`, in every tracked
  `.md`: a link says what the page holds.
* **The llms.txt manifest.** A page in the site's `nav` that the `llmstxt` sections of
  `mkdocs.yml` do not name fails, and the reverse, and so does a manifest out of the nav's
  order or a line whose summary is not its page's `description:`.
* **A British spelling,** in every tracked text file and its path, prose, code and names
  alike, and in a commit message. A name the standard library publishes keeps its spelling:
  `CancelledError`, asyncio's and `concurrent.futures`', is read as no word, and neither is a
  task's `.cancelling`.
* **A word stating what the tree was,** on every tracked page, in every comment and
  docstring of a Python source, on every comment line of a TOML or YAML file, and in a
  commit message. A text states what holds now, and the history is git's. `CHANGELOG.md`
  is a record of releases and is exempt.
* **A reference into the untracked working area,** its directory or the names of the
  notes it holds, in every tracked file but `.gitignore`, and in a commit message: it
  dangles for every reader but its author.
* **A package built on this one,** or the word for whoever wrote one, in every tracked file,
  and in the message of every commit past the last release tag: a claim rests on the sets, a
  specification or a published result, which a reader can check. An older message is
  published, and rewriting it is no repair.
* **A citation the references page does not list,** or a work it lists that no tracked
  text cites. A key of one surname is read where a place, a semicolon or a parenthesis
  follows it.
* **A citation in the package or on the theory page with no place,** the section or the
  numbered statement after the key.
* **A place outside a citation,** in every tracked page, source, manifest and workflow: a
  section or a statement whose work is not named before it, a section spelled out, an
  `et al.` with no year after it, or a label in brackets.
* **A place its paper does not print,** in those files and in each entry of the references
  page, and a row of the shelf's index naming a copy the shelf lacks or named by another
  row. The papers are in no clone, so this is read where the working area is at hand, and
  there a missing shelf is refused.
* **The theory page and the package apart:** an `IMPLEMENTED-BY:` entry naming no item of
  the package, or an item citing none of the works its claim cites; an item citing a work
  that no claim naming it cites; a claim with no `IMPLEMENTED-BY:` or `HELD-BY:` line; and a
  `HELD-BY:` name that is no test.
* **A commit message off the form** `docs/dev/writing.md` gives, or carrying a trailer:
  any line git parses as one, and an attribution line anywhere.

This script and its test spell the words to forbid them, and are exempt from the rules
that read words. What no rule here reads: a real symbol attributed to the wrong file, a
list with the wrong count, and a sentence that is false.

Exit status is 1 if anything is found, so each mode works as a hook.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "valgebra_planning"
REFERENCES = "docs/references.md"
THEORY = "docs/dev/theory.md"
#: The text renderings of the paper shelf, which only the author's clone holds.
SHELF = ROOT / "__DEV" / "shelf" / "text"
#: The shelf's index, beside it: a row a copy, its stem first and the key the tree cites it by
#: second, empty for a copy the tree does not cite.
SHELF_INDEX = ROOT / "__DEV" / "REFERENCES.md"
#: A prefix of the copies' names, as `VER_`, has a row saying what it groups, and names no copy.
SHELVED = re.compile(r"^\| `(?P<copy>\w+[^\W_])` \|(?P<key>[^|]*)\|", re.MULTILINE)

# Each rule is (pattern, description). Applied outside fenced blocks and outside
# inline code spans.
RULES: tuple[tuple[str, str], ...] = (
    (r"\$\{?\^", "bare superscript span -- write the whole symbol in one span"),
    (r"\$\{?_", "bare subscript span -- write the whole symbol in one span"),
    (r"\}\$[A-Za-z]", "math span glued to a following letter (split token)"),
    (r"[A-Za-z]\$\{?[A-Za-z^_]", "letter glued to an opening math span"),
    (r"\\text\{[^}]*\\[_^]", r"escaped \_ or \^ inside \text{} -- use n_{\mathrm{in}}"),
    (r"[~\-\u2013]\$", "opening $ glued to a preceding ~, - or en dash"),
    (r"\$[^$\n]*\\[!,;][^$\n]*\$", r"spacing macro (\! \, \;) in inline math"),
)
FENCE = re.compile(r"^\s*(```|~~~)")
LINK = re.compile(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)\s]*)?\)")
#: The README is also the package's page on PyPI, which resolves no relative link: it links a
#: published page by its address on the site, and any other file by the address of `main`. Each
#: address names a page the site publishes, or a path the tree holds.
README = ROOT / "README.md"
TREE = re.compile(r"https://github\.com/ppigazzini/valgebra-planning/(?:blob|tree)/main/(.+)")
SITE = "https://ppigazzini.github.io/valgebra-planning/"
SITE_LINK = re.compile(re.escape(SITE) + r"([^)#\s]*)(?:#([^)\s]*))?\)")
#: What the site's build writes, which no page in the tree stands for.
SITE_GENERATED = frozenset({"llms.txt", "llms-full.txt"})
HEADING = re.compile(r"^#{1,6} (.+?) *#*$")

#: A British word, by family: `-our`, `-ise` with its inflections and nouns, `-yse`,
#: `-re`, `-ence`, `-ogue`, `-ement`, a doubled `l` before a suffix, and a few words of
#: their own. Matched against one whole word, after any prefix: `unrecognised` and
#: `relabelled` are words of it. valgebra's lint holds the same families.
BRITISH = re.compile(
    r"[a-z]*(?:"
    r"(?:behavio|colo|endeavo|favo|flavo|harbo|hono|humo|labo|neighbo|rumo"
    r"|vapo)ur(?:s|ed|ing|er|ers|al|ally|able|ably|ite|ites|ful|less|hood)?"
    r"|(?:amorti|authori|canonicali|capitali|categori|characteri|customi"
    r"|determini|emphasi|finali|formali|generali|initiali|lineari|locali|materiali|maximi"
    r"|memoi|minimi|moderni|normali|optimi|organi|parameteri|parametri"
    r"|parenthesi|prioriti|randomi|rationali|reali|recogni|saniti|seriali|speciali|stabili"
    r"|standardi|summari|symboli|synthesi|tokeni|utili|vectori|visuali)"
    r"s(?:e|es|ed|er|ers|ing|ation|ations|able)"
    r"|(?:analy|cataly|paraly)s(?:e|ed|er|ers|ing)"
    r"|(?:cent|fib|lit|met|theat)re[sd]?"
    r"|(?:defen|licen|offen|preten)ces?"
    r"|(?:analog|catalog)ue[sd]?"
    r"|(?:acknowledg|judg)ements?"
    r"|(?:cancel|channel|dial|fuel|label|level|marshal|model|signal|total"
    r"|travel|tunnel)l(?:ed|ing|er|ers)"
    r"|artefacts?|whilst|amongst|programmes?|grey|learnt|spelt|fulfils?"
    r"|fulfilment)",
    re.IGNORECASE,
)
#: The standard library's names spelled the British way, which code must spell as published.
PUBLISHED = re.compile(r"\bCancelledError\b|\.cancelling\b")
#: One word of prose, or one word of a name: `build_unrecognised` is two, and
#: `NonNegativeMetres` three.
WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
#: A sentence about what the tree was. Narrow on purpose: `no longer` states a rule a
#: reader applies, and a sweep refusing it would be one nobody could keep.
HISTORY = re.compile(
    r"\b(previously|formerly|historically|originally|used to|at one point"
    r"|in the past|back then|before this change|this was fixed in"
    r"|the old behaviou?r|we had|until now|was tried|went red)\b",
    re.IGNORECASE,
)
#: The untracked working area, and the notes it holds: the plan, the paper shelf's list,
#: and the plan's milestones, `P` and a number.
INTERNAL = re.compile(r"__DEV|\bPLAN\.md\b|\bREFERENCES\.md\b|\bP[0-9]+\b")
#: A package built on this one or beside it on valgebra, and the word for whoever wrote one.
BUILT_ON = re.compile(r"\bvalgebra[-_]vtjson\b|\badopters?\b", re.IGNORECASE)
RESTS = (
    "names a package built on this one; state the contracts, and the inclusion or the result that "
    "settles it"
)
#: A commit message that describes itself rather than the system.
META = re.compile(r"\bthis (?:commit|change|patch)\b", re.IGNORECASE)
#: An attribution line, wherever it stands in a message.
ATTRIBUTION = re.compile(
    r"^\s*(?:co-authored-by|signed-off-by|\W*generated (?:with|by)\b)", re.IGNORECASE
)

#: A surname: `Feng`, `D'Antoni`, `Zanella-Béguelin`, `De Giacomo`.
NAME = r"(?:De )?[A-Z][\w'\u2019-]*[a-z]"
#: A line break inside prose, a comment or a docstring, with what continues it.
BREAK = re.compile(r"\s*\n\s*(?:#+:?\s*)?")
#: One place in a work: a section, or a numbered statement of a form the writing rule lists.
ONE_PLACE = r"§[0-9]+(?:\.[0-9]+)*|(?:Def|Thm|Lem|Prop|Cor|Ex|Alg|Fig|Eq)\. [0-9]+(?:\.[0-9]+)*"
#: The places after a key: a comma, then one place or more, a comma between two.
PLACES = re.compile(rf", (?:{ONE_PLACE})(?:, (?:{ONE_PLACE}))*")
#: One place, read into its parts.
PLACE = re.compile(
    r"§(?P<section>[0-9]+(?:\.[0-9]+)*)"
    r"|(?P<form>Def|Thm|Lem|Prop|Cor|Ex|Alg|Fig|Eq)\. (?P<number>[0-9]+(?:\.[0-9]+)*)"
)
YEAR = r"(?:19|20)[0-9]{2}"
#: A citation key read anywhere: two surnames, or one with `et al.`, and the year. A key of one
#: surname reads as a month and its year does, so it is one where what follows a key follows it.
CITATION = re.compile(
    rf"\b{NAME}(?:(?: et al\.| and {NAME}) {YEAR}\b| {YEAR}(?=, (?:{ONE_PLACE})|[;)]))"
)
#: An entry of the references page, its key bold and opening a list item.
ENTRY = re.compile(rf"^- \*\*({NAME}(?: et al\.| and {NAME})? {YEAR})\.\*\*", re.MULTILINE)
#: A document cited by its name in place of a key, its sections read in no copy.
STANDARD = (
    r"(?:RFC [0-9]{4}|JSON Schema 2020-12 (?:Core|Validation)"
    r"|The Python Language Reference, [0-9.]+)"
)
#: A citation whole, as the writing rule gives it.
WHOLE = re.compile(rf"(?:{CITATION.pattern}|{STANDARD})(?:{PLACES.pattern})?")
#: What a citation in another form leaves where each whole one is taken out.
STRAY = re.compile(
    rf"(?:{ONE_PLACE})|§ [0-9]+|\b(?:Defs|Thms|Lems|Props|Cors|Exs|Algs|Figs|Eqs)\. [0-9]+"
    r"|\b[Ss]ection [0-9]+(?:\.[0-9]+)*"
    r"|\b(?:Definition|Theorem|Lemma|Proposition|Corollary|Algorithm|Figure|Equation) [0-9]+"
    rf"|\bet al\b(?!\. {YEAR}\b)"
    r"|\[[A-Z][A-Za-z]{0,3}\+?[0-9]{2}[a-z]?, [^\]]+\]"
)
#: The kinds of tracked file whose citations are read. Name a kind and never a path: a list of
#: paths misses the next page, whose citations go unread with the lint green.
CITING = (".md", ".py", ".toml", ".yml", ".yaml")
#: What a statement's form reads as where a paper prints it.
STATEMENT = {
    "Def": "Definition",
    "Thm": "Theorem",
    "Lem": "Lemma",
    "Prop": "Proposition",
    "Cor": "Corollary",
    "Ex": "Example",
    "Alg": "Algorithm",
    "Fig": "Fig(?:ure|\\.)",
}
#: A claim's tag on the theory page.
TAG = re.compile(r"\*\*\[(LOAD-BEARING|DEVIATION): ([a-z][a-z0-9-]*)\]\*\*")

#: The scopes a subject may name beside each module's stem: a study with its example and
#: driver, and the parts of the tree no module owns.
SCOPES = frozenset({"study", "docs", "tools", "tests", "build", "ci", "repo"})
SUBJECT = re.compile(r"(?P<scope>[a-z]+): (?P<text>.+)")
SUBJECT_WIDTH = 72
BODY_WIDTH = 88

#: The files that spell the words to forbid them.
SPELLERS = frozenset({"tools/docs_lint.py", "tests/test_docs_lint.py"})
#: The changelog names a work to a reader who has no list of keys.
CITING_EXEMPT = SPELLERS | {"CHANGELOG.md"}
HISTORY_EXEMPT = SPELLERS | {"CHANGELOG.md", "docs/dev/writing.md"}
INTERNAL_EXEMPT = SPELLERS | {".gitignore"}


def strip_code_spans(line: str) -> str:
    """Blank out inline code spans, by the CommonMark backtick-run rule.

    A run of N backticks opens a span and the next run of *exactly* N closes it.
    A regex cannot express that, and a greedy match splits an inline
    ``` ```math ``` span in the middle, exposing an unrelated ``$`` further along
    the line as unbalanced.
    """
    out: list[str] = []
    i = 0
    while i < len(line):
        if line[i] != "`":
            out.append(line[i])
            i += 1
            continue
        n = 0
        while i + n < len(line) and line[i + n] == "`":
            n += 1
        j = i + n
        while j < len(line):
            if line[j] != "`":
                j += 1
                continue
            m = 0
            while j + m < len(line) and line[j + m] == "`":
                m += 1
            if m == n:
                break
            j += m
        if j >= len(line):  # unclosed run: leave the rest as prose
            out.append(line[i:])
            break
        out.append("``")
        i = j + n
    return "".join(out)


#: A link whose text is a file name or a path to a Markdown page, as `[method.md](method.md)`.
FILE_NAMED = re.compile(r"\[`?([\w./-]+\.md)`?\]\(")


def link_text_problems(line: str) -> list[str]:
    """Return one message per link whose text is a page's file name rather than its topic."""
    return [
        f"link text names a file; say what the page holds -> [{name}]"
        for name in FILE_NAMED.findall(line)
    ]


def _slug(heading: str) -> str:
    """Give the anchor MkDocs renders a heading to, as Python-Markdown's `toc` slugifies it."""
    text = re.sub(r"[^\w\s-]", "", heading).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


def _anchors(page: Path) -> set[str]:
    """Return the anchors of the headings of ``page``, outside its code blocks."""
    anchors, in_fence = set(), False
    for line in page.read_text(encoding="utf-8").splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and (match := HEADING.match(line)):
            anchors.add(_slug(match[1]))
    return anchors


def site_link_problems(line: str) -> list[str]:
    """Return one message per link to the site naming no page it publishes, or no anchor of it."""
    problems: list[str] = []
    for address, anchor in SITE_LINK.findall(line):
        name = address.rstrip("/")
        if name in SITE_GENERATED:
            continue
        page = ROOT / "docs" / f"{name or 'index'}.md"
        if not page.is_file() or not _on_the_site(page):
            problems.append(f"dead link -> {SITE}{address}")
        elif anchor and anchor not in _anchors(page):
            problems.append(f"dead anchor -> {SITE}{address}#{anchor}")
    return problems


def link_problems(path: Path, line: str) -> list[str]:
    """Return one message per dead link on ``line``, and per relative one in the README."""
    problems: list[str] = []
    for target in LINK.findall(line):
        if target.startswith(("http://", "https://", "mailto:")):
            own = TREE.match(target)
            if own and not (ROOT / own[1]).exists():
                problems.append(f"dead link -> {target}")
        elif path.resolve() == README:
            problems.append(f"relative link in the README, which PyPI cannot follow -> {target}")
        elif not (path.parent / target).exists():
            problems.append(f"dead link -> {target}")
        elif _on_the_site(path) and _unpublished(path.parent / target):
            problems.append(
                f"link leaves the site, where docs/dev/ is not published; link the page by its"
                f" GitHub address -> {target}"
            )
    return problems


def _parts(path: Path) -> tuple[str, ...]:
    try:
        return path.resolve().relative_to(ROOT).parts
    except ValueError:
        return ()


def _on_the_site(path: Path) -> bool:
    """Answer whether mkdocs renders the page: under `docs/`, outside `docs/dev/`."""
    parts = _parts(path)
    return len(parts) > 1 and parts[0] == "docs" and parts[1] != "dev"


def _unpublished(path: Path) -> bool:
    """Answer whether the page is in the developer set `mkdocs.yml` excludes."""
    return _parts(path)[:2] == ("docs", "dev")


DESCRIPTION = re.compile(r"^description: (.+)$", re.MULTILINE)


def manifest_problems(config: str, pages: Path) -> list[str]:
    """Hold the llms.txt manifest of ``config`` to its nav, in its order, and to each description.

    `mkdocs.yml` names every user page twice: in `nav`, which builds the site, and in the
    `llmstxt` sections, which build `/llms.txt` for a reader that is not a browser. A page added
    to one alone is missing from the half no person opens; a summary is a copy of the page's
    `description:`, and a copy that moves apart describes a page the site no longer has. The
    manifest lists the pages in the nav's order, so the two lists are one list written twice.
    """
    head, marker, tail = config.partition("  - llmstxt:")
    if not marker:
        return ["mkdocs.yml: no llmstxt plugin"]
    order = re.findall(r"^ +- [^:\n]+: ([A-Za-z0-9-]+\.md)$", head, re.MULTILINE)
    nav = set(order)
    lines = dict(re.findall(r"^ +- ([A-Za-z0-9-]+\.md): (.+)$", tail, re.MULTILINE))
    if not nav or not lines:
        return ["mkdocs.yml: the nav or the llms.txt manifest reads as empty"]
    problems = [
        f"mkdocs.yml: {page} is in the {here} but not the {there}"
        for pages_named, here, there in (
            (nav - lines.keys(), "nav", "llms.txt manifest"),
            (lines.keys() - nav, "llms.txt manifest", "nav"),
        )
        for page in sorted(pages_named)
    ]
    if not problems and order != list(lines):
        problems.append("mkdocs.yml: the llms.txt manifest lists the pages in another order")
    for page, summary in sorted(lines.items()):
        source = pages / page
        described = (
            DESCRIPTION.search(source.read_text(encoding="utf-8")) if source.exists() else None
        )
        if described is None or described.group(1).strip() != summary.strip():
            problems.append(f"mkdocs.yml: the llms.txt line for {page} is not its description")
    return problems


def check_markdown(path: Path, text: str) -> list[str]:
    """Return one message per rendering problem or link problem in a page."""
    problems: list[str] = []
    in_fence = False
    for n, raw in enumerate(text.splitlines(), 1):
        if FENCE.match(raw):
            in_fence = not in_fence
            continue
        problems.extend(f"{n}: {why}" for why in link_problems(path, raw))
        problems.extend(f"{n}: {why}" for why in site_link_problems(raw))
        if in_fence:
            continue
        problems.extend(f"{n}: {why}" for why in link_text_problems(raw))
        line = strip_code_spans(raw)
        if line.count("$") % 2:
            problems.append(f"{n}: odd number of $ -- the whole line stops rendering")
        problems.extend(
            f"{n}: {why}\n    {raw.strip()[:100]}"
            for pattern, why in RULES
            if re.search(pattern, line)
        )
    return problems


def british_words(line: str) -> list[str]:
    """Give each British word of a line, a name read a word at a time."""
    return [found for found in WORD.findall(PUBLISHED.sub("", line)) if BRITISH.fullmatch(found)]


def check_words(text: str, pattern: re.Pattern[str], why: str) -> list[str]:
    """Return one message per match of ``pattern`` in ``text``, by line."""
    return [
        f"{n}: {found.group(0)!r} {why}"
        for n, line in enumerate(text.splitlines(), 1)
        for found in pattern.finditer(line)
    ]


def check_spelling(text: str) -> list[str]:
    """Return one message per British word of ``text``."""
    return [
        f"{n}: spells {word!r} the British way; write the American form"
        for n, line in enumerate(text.splitlines(), 1)
        for word in british_words(line)
    ]


def python_prose(text: str) -> str:
    """Keep the comments and docstrings of a Python source, line for line, blanking the rest.

    A comment and a docstring are prose about the tree that no page carries, and they age
    as a page does. A source that does not parse has none to read; the suite reports it.
    """
    lines = text.splitlines()
    kept: dict[int, str] = {}
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT:
                kept[token.start[0]] = token.string
        tree = ast.parse(text)
    except (SyntaxError, tokenize.TokenError):
        return ""
    documented = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, documented) and ast.get_docstring(node) is not None:
            first = node.body[0]
            for n in range(first.lineno, (first.end_lineno or first.lineno) + 1):
                kept[n] = lines[n - 1]
    return "\n".join(kept.get(n, "") for n in range(1, len(lines) + 1))


def prose(relative: str, text: str) -> str:
    """Return the part of a tracked file that is prose about the tree, line for line."""
    suffix = Path(relative).suffix
    if suffix == ".md":
        return text
    if suffix == ".py":
        return python_prose(text)
    if suffix in {".toml", ".yml", ".yaml"}:
        return "\n".join(
            line if line.lstrip().startswith("#") else "" for line in text.splitlines()
        )
    return ""


def check_file(relative: str, text: str) -> list[str]:
    """Return every problem one tracked file carries, its path among them."""
    problems: list[str] = []
    if relative not in SPELLERS:
        problems += [f" the path spells {w!r} the British way" for w in british_words(relative)]
        problems += check_spelling(text)
    if relative not in HISTORY_EXEMPT:
        problems += check_words(
            prose(relative, text),
            HISTORY,
            "states what this tree was; state the rule a reader applies instead",
        )
    if relative not in INTERNAL_EXEMPT:
        problems += check_words(
            text, INTERNAL, "names the untracked working area; state the fact itself"
        )
    if relative not in SPELLERS:
        problems += check_words(text, BUILT_ON, RESTS)
    if relative.endswith(".md"):
        problems += check_markdown(ROOT / relative, text)
    return [f"{relative}:{problem}" for problem in problems]


def citations(text: str) -> set[str]:
    """Return every citation key ``text`` writes, a key broken across lines included."""
    return set(CITATION.findall(BREAK.sub(" ", text)))


def check_citations(texts: dict[str, str]) -> list[str]:
    """Hold the citation keys of the tree and the entries of the references page equal."""
    listed = set(ENTRY.findall(texts.get(REFERENCES, "")))
    cited: dict[str, str] = {}
    for relative, text in sorted(texts.items()):
        if relative in SPELLERS or relative == REFERENCES:
            continue
        if relative.endswith((".md", ".py")):
            flat = BREAK.sub(" ", text)
            for key in sorted(citations(text) | {key for key in listed if key in flat}):
                cited.setdefault(key, relative)
    unlisted = [
        f"{relative}: cites {key!r}, which {REFERENCES} does not list"
        for key, relative in sorted(cited.items())
        if key not in listed
    ]
    uncited = [
        f"{REFERENCES}: lists {key!r}, which no tracked text cites"
        for key in sorted(listed - set(cited))
    ]
    return unlisted + uncited


def located(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return each citation ``text`` writes with the places after its key, none if it names none."""
    flat = BREAK.sub(" ", text)
    found = []
    for match in CITATION.finditer(flat):
        tail = PLACES.match(flat, match.end())
        found.append((match.group(), tuple(re.findall(ONE_PLACE, tail.group()) if tail else ())))
    return found


def _page_prose(text: str) -> str:
    """Return a page with its code spans blanked: an example of the form cites nothing."""
    return "\n".join(strip_code_spans(line) for line in text.splitlines())


def _package(texts: dict[str, str]) -> dict[str, str]:
    return {
        relative: text
        for relative, text in texts.items()
        if relative.startswith(f"{PACKAGE.name}/") and relative.endswith(".py")
    }


def items(module: str, text: str) -> dict[str, str]:
    """Return each item of a package module the theory page may name, with the prose it cites in.

    An item is the module, as `cells.py`, or a class or a function in it, as
    `_search.py::_Search.solve`. Its prose is its docstring, and each comment inside it and in no
    item nested in it.
    """
    tree = ast.parse(text)
    found = {module: ast.get_docstring(tree) or ""}
    spans: list[tuple[int, int, str]] = []

    def walk(node: ast.AST, owner: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                qualified = f"{owner}{child.name}"
                name = f"{module}::{qualified}"
                found[name] = ast.get_docstring(child) or ""
                spans.append((child.lineno, child.end_lineno or child.lineno, name))
                walk(child, f"{qualified}.")

    walk(tree, "")
    blocks: list[tuple[int, int, str]] = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type != tokenize.COMMENT:
            continue
        line = token.start[0]
        if blocks and blocks[-1][1] == line - 1:
            blocks[-1] = (blocks[-1][0], line, f"{blocks[-1][2]}\n{token.string}")
        else:
            blocks.append((line, line, token.string))
    for line, _, comment in blocks:
        owners = [name for start, end, name in spans if start <= line <= end]
        owner = owners[-1] if owners else module
        found[owner] = f"{found[owner]}\n{comment}"
    return found


@dataclass
class Claim:
    """A claim of the theory page: its tag and id, its works, and the items and tests it names."""

    tag: str
    ident: str
    cites: set[str]
    places: set[tuple[str, str]] = field(default_factory=set)
    implemented: list[str] = field(default_factory=list)
    held: list[str] = field(default_factory=list)


IMPLEMENTED = "IMPLEMENTED-BY"
HELD = "HELD-BY"


def claims(page: str) -> list[Claim]:
    """Read the claims of the theory page, each with the lines that follow it."""
    found: list[Claim] = []
    prose: list[str] = []
    for paragraph in re.split(r"\n\s*\n", page):
        text = paragraph.strip()
        label, colon, names = text.partition(": ")
        if text.startswith("#"):
            prose = []
        elif colon and label in (IMPLEMENTED, HELD) and found:
            listed = [name.strip() for name in names.split(",") if name.strip()]
            (found[-1].implemented if label == IMPLEMENTED else found[-1].held).extend(listed)
        elif tag := TAG.search(text):
            body = _page_prose("\n".join([*prose, text]))
            placed = {(key, place) for key, places in located(body) for place in places}
            found.append(Claim(tag[1], tag[2], citations(body), placed))
            prose = []
        else:
            prose.append(text)
    return found


def check_theory(texts: dict[str, str]) -> list[str]:
    """Hold the theory page and the package to each other, as `docs/dev/writing.md` says."""
    page = texts.get(THEORY)
    if page is None:
        return [f"{THEORY}: missing, so no claim names the code citing a result"]
    package = _package(texts)
    sources = {relative: python_prose(text) for relative, text in package.items()}
    sources[THEORY] = _page_prose(page)
    problems = [
        f"{relative}: cites {key!r} with no place in it"
        for relative, text in sorted(sources.items())
        for key, places in located(text)
        if not places
    ]
    prose: dict[str, str] = {}
    for relative, text in package.items():
        prose.update(items(Path(relative).name, text))
    cited = {name: citations(text) for name, text in prose.items()}
    tests = {
        name
        for relative, text in texts.items()
        if relative.startswith("tests/") and relative.endswith(".py")
        for name in re.findall(r"^(?:async )?def (test_\w+)", text, re.MULTILINE)
    }
    read = claims(page)
    seen: set[str] = set()
    for claim in read:
        where = f"{THEORY}: [{claim.ident}]"
        if claim.ident in seen:
            problems.append(f"{where} is a second claim of that id")
        seen.add(claim.ident)
        problems += [
            f"{where} has no {line}: line"
            for line, names in ((IMPLEMENTED, claim.implemented), (HELD, claim.held))
            if not names
        ]
        for name in claim.implemented:
            if name not in cited:
                problems.append(f"{where} names {name!r}, which is no item of the package")
            elif not cited[name] & claim.cites:
                problems.append(f"{where} names {name!r}, which cites none of its works")
        problems += [
            f"{where} is held by {name!r}, which is no test"
            for name in claim.held
            if name not in tests
        ]
    for name, keys in sorted(cited.items()):
        naming = [claim for claim in read if name in claim.implemented]
        if keys and not naming:
            problems.append(f"{name}: cites {', '.join(sorted(keys))}, and no claim names it")
        problems += [
            f"{name}: cites {key!r}, which no claim naming it cites"
            for key in sorted(keys)
            if naming and not any(key in claim.cites for claim in naming)
        ]
        problems += _misplaced(name, prose[name], naming)
    return problems


def _misplaced(name: str, prose: str, naming: list[Claim]) -> list[str]:
    """Refuse a place an item cites for a work that no claim naming it cites there.

    An item implements its claim's result, so where it cites a work its claim cites, it cites a
    place the claim does: an item citing another place of the same work states a result the
    page does not, or the same result at the wrong place.
    """
    works = {key for claim in naming for key in claim.cites}
    places = {pair for claim in naming for pair in claim.places}
    return [
        f"{name}: cites ({key}, {place}), a place no claim naming it cites for that work"
        for key, found in located(prose)
        if key in works
        for place in found
        if (key, place) not in places
    ]


def shelved(index: str) -> dict[str, list[str]]:
    """Return the copies the shelf's index names for each key the tree cites.

    A copy is found by the key its row names, never by a surname and a year: two works of one
    author and year, or a preprint beside its published version, would each answer a search by
    name, and a place would pass where either prints it.
    """
    found: dict[str, list[str]] = {}
    for row in SHELVED.finditer(index):
        if key := row["key"].strip():
            found.setdefault(key, []).append(row["copy"])
    return found


def states(text: str, place: str) -> bool:
    """Answer whether a paper's text prints a place: the section's heading, or the statement.

    Each opens a line: a heading by its number and then its title, a statement by its word and
    its number and then a stop or its name in parentheses. An equation ends its line with its
    number in parentheses. A mention inside a sentence is
    neither, also where the text breaks a line before it. Some papers print no stop, and the
    statement's first word is then a capital past the work it is from, `Theorem 4 [5] Let`. A
    line of an algorithm is numbered as a whole section is, and is told from its heading by the
    code it holds.
    """
    part = PLACE.fullmatch(place)
    if part is None:
        return False
    if part["section"]:
        code = "" if "." in part["section"] else r"(?!.*(?::=|\(| : ))"
        pattern = rf"^[ \t]*{re.escape(part['section'])}\.?\s+{code}[A-Z]"
    elif part["form"] == "Eq":
        pattern = rf"=[^\n]*\({re.escape(part['number'])}\)[ \t]*$"
    else:
        opening = rf"^[ \t]*(?i:{STATEMENT[part['form']]})[ \t]+{re.escape(part['number'])}"
        pattern = rf"{opening}(?:[ \t]*(?:[.:](?![0-9])|\(|$)|(?:[ \t]+\[[0-9, ]+\])?[ \t]+[A-Z])"
    return re.search(pattern, text, re.MULTILINE) is not None


def citing(texts: dict[str, str]) -> dict[str, str]:
    """Return the prose a file may cite in, of each tracked file of the kinds `CITING` names.

    A source is read by its comments and docstrings, and a page with its code blanked, which
    spells a citation and makes none. Any other file is read whole.
    """
    return {
        relative: python_prose(text)
        if relative.endswith(".py")
        else _page_prose(text)
        if relative.endswith(".md")
        else text
        for relative, text in sorted(texts.items())
        if relative.endswith(CITING) and relative not in CITING_EXEMPT
    }


def check_form(texts: dict[str, str]) -> list[str]:
    """Refuse a place whose work is not named before it, as the writing rule writes one.

    An entry of the references page names the work its own places are in, so a place in the
    form stands alone there, and one in another form is refused as anywhere.
    """
    problems = []
    for relative, text in citing(texts).items():
        rest = WHOLE.sub("", BREAK.sub(" ", text))
        if relative == REFERENCES:
            rest = re.sub(ONE_PLACE, "", rest)
        problems += [
            f"{relative}: {found[0]!r} is in no citation; name its work before it, as"
            " `docs/dev/writing.md` says"
            for found in STRAY.finditer(rest)
        ]
    return problems


def entries(page: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return each work the references page lists by its key, with the places its entry names.

    A place after another work's key is that work's, and is returned under it.
    """
    starts = [*re.finditer(r"^(?:- |## )", page, re.MULTILINE)]
    ends = [*(start.start() for start in starts[1:]), len(page)]
    found = []
    for start, end in zip(starts, ends, strict=True):
        entry = page[start.start() : end]
        if key := ENTRY.match(entry):
            prose = BREAK.sub(" ", _page_prose(entry))
            own = re.findall(ONE_PLACE, WHOLE.sub("", prose))
            found += [(key[1], tuple(own)), *(cited for cited in located(prose) if cited[1])]
    return found


def check_places(
    texts: dict[str, str], shelf: Path = SHELF, index: Path = SHELF_INDEX
) -> list[str]:
    """Refuse a place the copy of its work the shelf's index names does not print.

    Nothing is read in a clone, which holds no working area, as on a runner. Where the area
    is at hand and the shelf is not, the shelf was moved or renamed, and the check would pass
    there as in a clone, so its absence is a problem.
    """
    if not index.parent.is_dir():
        return []
    if not shelf.is_dir():
        return [f"{shelf.parent.name}/{shelf.name}: missing, so no cited place is read"]
    if not index.is_file():
        return [f"{index.name}: missing beside the shelf, so no citation finds its copy"]
    listed = index.read_text("utf-8")
    named = shelved(listed)
    read: dict[Path, str] = {}
    problems = _unheld(listed, shelf.parent)
    for relative, text in citing(texts).items():
        for key, places in entries(text) if relative == REFERENCES else located(text):
            found = [shelf / f"{copy}.txt" for copy in named.get(key, ())]
            if not found or not all(copy.is_file() for copy in found):
                if places:
                    problems.append(
                        f"{relative}: {key!r} has no copy the shelf's index names to read it in"
                    )
                continue
            for copy in found:
                read.setdefault(copy, copy.read_text("utf-8", errors="replace"))
            problems += [
                f"{relative}: ({key}, {place}) is a place no copy of the work prints"
                for place in places
                if not any(states(read[copy], place) for copy in found)
            ]
    return problems


def _unheld(index: str, shelf: Path) -> list[str]:
    """Refuse a row of the shelf's index whose copy the shelf lacks, or that another row names.

    The shelf holds other projects' papers too, so a copy with no row is no fault of the index.
    """
    rows = [row["copy"] for row in SHELVED.finditer(index)]
    return [
        f"the shelf's index: {copy} {why}"
        for copy in sorted(set(rows))
        for why, wrong in (
            ("is a copy the shelf does not hold", not (shelf / "pdf" / f"{copy}.pdf").is_file()),
            ("is named by two rows", rows.count(copy) > 1),
        )
        if wrong
    ]


def git(*arguments: str, given: str | None = None) -> str:
    """Return what a git command prints, run at the root."""
    return subprocess.run(  # noqa: S603
        ["git", *arguments],  # noqa: S607
        input=given,
        capture_output=True,
        text=True,
        encoding="locale",
        check=True,
        cwd=ROOT,
    ).stdout


def read(relative: str) -> str | None:
    """Return a tracked file's text, or ``None`` for a binary file, which spells nothing."""
    try:
        return (ROOT / relative).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def check_tree(named: list[str]) -> list[str]:
    """Check the named files, or every tracked file and the citations across them."""
    texts = {
        relative: text
        for relative in named or git("ls-files").splitlines()
        if (text := read(relative)) is not None
    }
    problems = [p for relative, text in texts.items() for p in check_file(relative, text)]
    if not named:
        problems += check_citations(texts)
        problems += check_theory(texts)
        problems += check_form(texts)
        problems += check_places(texts)
        problems += manifest_problems((ROOT / "mkdocs.yml").read_text("utf-8"), ROOT / "docs")
    return problems


def scopes() -> frozenset[str]:
    """Return every scope a subject may name: each module's stem, and `SCOPES`."""
    return SCOPES | {path.stem for path in PACKAGE.glob("[!_]*.py")}


def check_subject(subject: str) -> list[str]:
    """Return what the subject line breaks of the commit form."""
    found = SUBJECT.fullmatch(subject)
    if found is None:
        return ["the subject is not `scope: what the change does`"]
    problems = []
    if found["scope"] not in scopes():
        problems.append(f"scope {found['scope']!r} is no module and none of SCOPES")
    if found["text"][0].isupper():
        problems.append("the subject starts with a capital; it is lowercase after the scope")
    if subject.endswith("."):
        problems.append("the subject ends in a period; it takes none")
    if len(subject) > SUBJECT_WIDTH:
        problems.append(f"the subject is {len(subject)} characters, past {SUBJECT_WIDTH}")
    return problems


def trailers(message: str) -> list[str]:
    """Return every trailer git parses in a message, and every attribution line in it."""
    parsed = git("interpret-trailers", "--parse", given=message).splitlines()
    return [f"carries the trailer {line!r}" for line in parsed] + [
        f"line {n}: carries the attribution {line.strip()!r}"
        for n, line in enumerate(message.splitlines(), 1)
        if ATTRIBUTION.match(line)
    ]


def check_message(message: str, *, published: bool = False) -> list[str]:
    """Return what a commit message breaks of the form and of the rules every text keeps.

    One a release tag reaches is ``published``, and is read for no name in `BUILT_ON`.
    """
    subject, _, body = message.strip("\n").partition("\n")
    problems = check_subject(subject)
    if body and not body.startswith("\n"):
        problems.append("no blank line after the subject")
    problems += [
        f"line {n}: {len(line)} columns, past {BODY_WIDTH}"
        for n, line in enumerate(body.splitlines(), 2)
        if len(line) > BODY_WIDTH and " " in line.strip()
    ]
    problems += trailers(message)
    words = (
        (HISTORY, "states what the tree was; state the property instead"),
        (INTERNAL, "names the untracked working area"),
        (META, "describes the change; state the system instead"),
        *(() if published else ((BUILT_ON, RESTS),)),
    )
    problems += [f"line {p}" for p in check_spelling(message)]
    problems += [f"line {p}" for pattern, why in words for p in check_words(message, pattern, why)]
    return problems


def message_file(path: Path) -> str:
    """Read a message as git hands it to the hook: comment lines dropped, the cut honored."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# ------------------------ >8 ------------------------"):
            break
        if not line.startswith("#"):
            lines.append(line)
    return "\n".join(lines).strip("\n") + "\n"


def released() -> set[str]:
    """Return the full hash of every commit a release tag reaches."""
    return set(git("rev-list", "--tags=v*").split())


def check_commits(rev: str) -> list[str]:
    """Check the message of every commit ``rev`` reaches."""
    fields = git("log", "--format=%H%x00%B%x00", rev).split("\0")
    published = released()
    return [
        f"{commit.strip()[:9]}: {problem}"
        for commit, message in zip(fields[0::2], fields[1::2], strict=False)
        for problem in check_message(message, published=commit.strip() in published)
    ]


def main(argv: list[str]) -> int:
    """Run the mode the arguments name, print each problem, and count them."""
    parser = argparse.ArgumentParser(description="Hold every text the tree writes to its rules.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--commits", nargs="?", const="HEAD", metavar="REV")
    mode.add_argument("--commit-msg", type=Path, metavar="FILE")
    parser.add_argument("files", nargs="*")
    args = parser.parse_args(argv)
    if args.commits:
        problems = check_commits(args.commits)
        scanned = f"the commits {args.commits} reaches"
    elif args.commit_msg:
        problems = [f"message: {p}" for p in check_message(message_file(args.commit_msg))]
        scanned = "one commit message"
    else:
        problems = check_tree(args.files)
        scanned = f"{len(args.files)} file(s)" if args.files else "every tracked file"
    for problem in problems:
        print(problem)
    print(f"\n{len(problems)} problem(s) in {scanned}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
