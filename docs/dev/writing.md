# Writing rules

These govern every text the tree carries, the README, `AGENTS.md`, the pages under `docs/`,
the comments and docstrings in the sources, and every commit message. One standard: state
what is true, with the evidence, in as few words as carry it.

The working notes, the paper shelf and any analysis asked for stay out of the tree. **Do not
converge the two surfaces.** A page carries no campaign history, a note is never the only
place a shipped fact lives, and nothing tracked names where the notes are: the reference
dangles for every reader but its author. `tools/docs_lint.py` sweeps every tracked file and
every commit message for one.

## The rules

**State the page contract first.** The shortest accurate sentence saying what the page
covers. A reader on the wrong page learns it in one line.

**Say what a program means as inclusions.** A program, a link or a rule appears with the
sets it rests on: which value lies inside which argument, which record inside which input
set, which path reaches which state of a policy. "The planner handles errors" is not a
meaning; "a call is retried only where the tool's annotations say it is read-only or
idempotent" is.

**Separate a verified fact from a decision made here.** "valgebra proves the record inside
the input set" is checkable against valgebra. "A retry trusts the annotations" is a choice
this package makes. Blur them and nobody can tell what they are allowed to change.

**Describe a gap as a gap, never as a design.** Say undecided, say what it costs, cells kept
or a program refused, and say where it belongs: valgebra, the companion, or here. Framing a
hole as a decision is what keeps it alive.

**Never rationalize a defect into a convention.** When you find yourself writing the sentence
that makes the odd thing sound intended, stop and check whether it is.

**Name the owner and the invariant, not just the mechanism.** "The planner drops a call whose
result no later step reads" is accurate; what a reader needs is that a call can act on the
world, so a call a policy needs is kept even where nothing reads its result. Write the
sentence a reader needs before they delete your line.

**Verify the claim against the tree; run it when it is behavioral.** `git grep -n` for the
symbol, the study's `--check` for a count, `uv run --no-sync pytest -k` for a behavior.

**A run is not a proof, and a proof is not a run.**

| the claim is about | check it against |
|---|---|
| what a program does on some values | a run, `valgebra_planning/run.py`, a test |
| whether a program holds for every value its contracts admit | the verifier's links, `valgebra_planning/verify.py` |
| what a set holds, or whether two sets meet | valgebra's decision, never a sample |

A run that breaks no contract on 40 draws shows 40 values. A sentence claiming more rests on
the verifier, and says so.

**Every published number is a study row.** A count on a page is a row of a file under
`docs/studies/` that a command's `--check` reproduces, and the command stands beside it.
Never pin a number no study holds, a test count, a line count, a timing: a stale number tells
a reader to hold the wrong invariant.

**Never pin a list a gate owns.** The commands of the gate are `AGENTS.md`'s, the steps of a
CI job the workflow's, the commit scopes `SCOPES` in `tools/docs_lint.py`. Name the file that
owns the list beside it.

**State the limit.** A page that omits its boundary invites over-trust. Say what the thing
does not cover: the search bounds, the side effects no policy reads, a field the output
schema does not guarantee.

**Show the command.** A claim ships with what produced it, so the next reader re-runs it
instead of trusting you.

**No history.** "It used to be X", "this was fixed in Y", "we tried Z" is out of date the day
after it is written. A text states what is, not what was or how it came to be known; where a
past defect is load-bearing, state the property that prevents it. `HISTORY` in
`tools/docs_lint.py` holds a narrow list of those words over every page, every comment and
docstring, and every commit message. `CHANGELOG.md` is a record of releases and is exempt,
as is this page, which spells the words to forbid them.

**No meta.** Do not describe the text, the process, or who did what. No "this section
covers", no "as mentioned above", no agent, tool or author names.

**No marketing.** No "powerful", "robust", "seamless", "comprehensive", "state of the art". A
property either has a number or is not claimed.

**American English.** Every text is American English: pages, comments, docstrings, messages,
names and file names. `-ize` and `-yze` (`serialize`, `analyze`), `-or` (`behavior`), `-er`
(`center`), `-ense` (`license`, `defense`), one `l` before a suffix (`modeled`, `labeled`),
`toward` and `afterward`, `while` and `among`, and a date month first (`Oct 29, 2026`) or as
ISO 8601 (`2026-10-29`). A quotation, a published title and a third party's name keep the
spelling they were published with. `tools/docs_lint.py` refuses a British word in every
tracked file, its path and every commit message.

**One example beats three paragraphs**, and **pair every prohibition with an alternative.**
"Do not pin the count" leaves a reader stuck; "do not pin the count, name the study file that
holds it" does not.

**Cut anything that does not help implement or verify.** Every sentence carries a fact, a
number, or a consequence. Add no section that exists to look complete: a summary restating
the section above it, a recap of what a command prints, a next-steps list nobody asked for.

## Claims

A claim needs evidence in the same sentence or the next one.

- **Measured**: give the number and the command that prints it, with the study file its
  `--check` holds.
- **Inferred**: say so first, not in a trailing caveat. "The mechanism is X" and "X is
  consistent with the data" are different claims.
- **Untested**: say the gap and what would close it. A gap described as a gap is
  information; a gap left implicit is a defect.

Never write a comparative result from one seed without the words "seed N, one sample" in the
same sentence as the number.

## What a claim rests on

**The theory and the specifications, never a package built on this one.** What a program means is
the inclusions it rests on, decided by valgebra. What a schema admits is valgebra-jsonschema's
reading of its draft. How a program is searched for, proven and run is the published result
[the theory page](theory.md) states and cites, and what a server may do is the Model Context
Protocol's revision. A count is read on a library this tree holds, under `examples/` or in a
study's driver.

No page, comment, docstring, test, changelog entry or commit message names a package built on this
one, a program using it or whoever wrote one, or takes its tools, its needs or its figures as
evidence. A gap or a defect found through one is written as what it is here: the contracts, the
program, the answer given, and the inclusion or the result that states the right one. An example
states its own tools, and says what their shapes exercise rather than who has them. A reader can
check a contract in the tree, and cannot check what another program asked for.

The packages this one reads through, valgebra, valgebra-jsonschema and the MCP SDK, are named. So
are a published system whose result is cited, a test oracle and a tool compared with this one.
valplan is named, and cited by its DOI,
[doi:10.5281/zenodo.23686600](https://doi.org/10.5281/zenodo.23686600): it is the prior work, whose
method grew into this package, though it reads its contracts through this one.

`BUILT_ON` in `tools/docs_lint.py` refuses the words it can hold, in every tracked file and every
unreleased message. No list there names each program using this package, and none sees a claim that
rests on one and leaves its name out: both are a reviewer's to refuse.

## Numbers

Every published number needs a committed command. If a number cannot be grepped out of a
command's output, it is not a result.

Quote a rate with its denominator: 14 of 14 links proven, not "100 %".

A study records counts; a ratio is computed where it is printed, to one decimal place of a
percentage. The counts are the record, and they compare exactly.

## Hot and cold

A page is **hot** when it describes code that moves, **cold** when what it describes barely
does. **Change hot code, fix its page in the same commit.** A page is wrong from the moment
the code lands, and nobody knows which claim broke better than the person who broke it.

A page is hot when its examples run in the suite, when it lists what the code defines (a
public name, a command, an option, a rule of the method), or when it carries a count a study
reproduces. `README.md`, `AGENTS.md`, `mkdocs.yml`, the site's home and the release notes are
warm: they move with a module, a gate command, a page or a release. The works cited and this
page are cold.

Cold does not mean unowned. It means the claim outlives a release, so when it is wrong it has
usually been wrong for a long time.

## Markdown that GitHub renders

The renderer is strict and the failures are silent. `tools/docs_lint.py` catches these.

- Never split a token across the math boundary: write the whole symbol in one span, or plain
  text.
- No bare sub- or superscript spans.
- No spacing macros in inline `$...$`. They render literally.
- Keep a numeric range in one span. `$\sim10^4\text{ to }10^5$`, or plain text.
- Do not glue an opening `$` to a preceding `~` or `-`.
- When wrapping prose, never start a continuation line with `+ `, `- ` or `* `.
- No images, anywhere. A committed plot stops tracking the code that produced it and cannot
  be grepped against a study row.
- A diagram is a `mermaid` block instead: text the page carries, which the site and GitHub
  draw alike and grep reads. It shows which part asks which question, or what a program holds
  on each path, never a number, and each node names a module, a set or a line of a program the
  text beside it states. No colors of its own: the site draws it in its palette, light or dark.
  Parse it with Mermaid 11, the version the site loads, before it lands; a block that does not
  parse is drawn as an error box.

The nav of `mkdocs.yml` is the one list of the site's pages and their order. A page's file is
named for its topic, never numbered, and no other page keeps a table of the pages: the sidebar
and `llms.txt` are the index. The manifest's sections repeat the nav in its order, which
`tools/docs_lint.py` holds, and `tests/test_doc_examples.py` runs every `python` block it finds
under `docs/`, so a page added to the nav needs no other edit. A page that moves leaves an
entry under `redirects` in `mkdocs.yml`, so every address the site has served still answers.

A link's text says what the page holds, as "the method" does for the method page, and never
the page's file name, which the lint refuses as link text. Link with relative paths, except in
`README.md` and `CHANGELOG.md`. The README is also the package's page on PyPI, which resolves
no relative link, and the site includes the changelog from outside `docs/`, so both link a
published page by its address on the site, `https://ppigazzini.github.io/valgebra-planning/`
and the page's name, and any other file by the address of `main`,
`https://github.com/ppigazzini/valgebra-planning/blob/main/` and the path. A GitHub address
breaks when its file moves, and a site address leaves a redirect. The lint fails on a dead
link of either kind, on an anchor no heading of the page renders to, and on a relative link in
the README. The site build checks
the published pages again: `mkdocs.yml` raises each of the builder's link and nav checks to a
warning, which `--strict` fails on. It reports a link from a published page into `docs/dev/`
only as information, so that rule is the lint's.

## Code comments

**The default is no comment.** Code states what it does; a comment is for what the code
cannot state.

Comment when the reason is not recoverable from the line:

- a value that looks arbitrary and is not
- an ordering that matters
- a library default being overridden
- an invariant a later edit would silently break
- a cheaper-looking alternative that is wrong

**Imperative mood, leading with a verb.** "Keep the cell", not "This keeps the cell" or
"Keeps the cell". The same for docstring summaries, which ruff enforces.

**Name the invariant, and what breaks without it:**

```python
# Keep the cell. Dropping one valgebra cannot prove empty would let a program skip values a
# tool may return, and every strong program found over the cells would be unsound.
```

That names the action, what breaks without it, and how far the damage reaches.
`# keep it to be safe` carries none of it.

**No history, no meta.** Not "was a list", not "added for the policy work", not "the
following block does". A comment describes the code as it is, to someone who has never seen
it. Do not restate the signature, narrate the obvious, or leave commented-out code.

Docstrings follow the numpy convention. A module docstring states what the module is
responsible for and what it must not do. A function docstring states the contract, not the
implementation.

## Citing a paper

**Cite a work by its key**: the surnames of its one or two authors, or its first author's
with `et al.`, then the year, as in `Graf and Saidi 1997` and `Cimatti et al. 2003`. The
system a work names may lead the key, as in `(SyPet, Feng et al. 2017)`. The key is the bold
lead of an entry on [the works cited](../references.md), the one place a work's authors,
title, venue and identifier are written.

**In the package, a citation names the result by its place.** After the key comes the place
in the work: `(Cimatti et al. 2003, Def. 2.10)`, `(Shi et al. 2025, §4.2, Alg. 2)`. A place is
`§` and a section number, or `Def.`, `Thm.`, `Lem.`, `Prop.`, `Cor.`, `Ex.`, `Alg.`, `Fig.` or
`Eq.` and a number, several separated by commas, and the number is the one the copy the references
page lists prints: a conference version and its journal version can number a result apart, so
the entry names the copy read. A key alone leaves a reader to search a whole work for the line
a step rests on. A user page may cite a work whole.

**A place never stands alone.** The work is named before it in every file, the changelog aside,
a second time as the first: a section spelled out, a theorem named in running text, an `et al.`
with no year and a label in brackets are each a place no check finds its paper for. A document
with a name in place of authors is cited by that name: `(RFC 8259, §6)`, `(The Python Language
Reference, 3.15, §8.3)`, `(JSON Schema 2020-12 Core, §4.2.2)`, `(JSON Schema 2020-12
Validation, §6.4.3)`.

**Every item implementing a published result cites it**, in its docstring, a module or a
function alike, at the clause the result supports and before its punctuation. A step that
departs from the result cites it and names the departure beside it.

**The theory page names the item.** [It](theory.md) states each result the package
rests on as a claim: an `IMPLEMENTED-BY:` line names the items citing it and a `HELD-BY:` line
the tests that fail when it is false. A citation written into the package is written into that
page in the same change.

`tools/docs_lint.py` refuses a key the page does not list, and an entry no tracked text
cites. A key of one surname reads as a month and its year does, so it is read where a
place, a semicolon or a closing parenthesis follows it. It refuses a place standing alone
in any tracked page, source, manifest or workflow, read by the kind of the file and from no
list of names. In the package and on the theory page it refuses a citation with no place;
an `IMPLEMENTED-BY:` entry naming no item, or an item citing none of the works its claim
cites; an item citing a work that no claim naming it cites, or citing a work its claim
cites at a place the claim does not; and a `HELD-BY:` name that is no test. Where the
papers are at hand, only in the author's clone, it refuses a place the copy of its paper
does not print, in each of those files and in an entry of the works cited, the copy the
shelf's index names for the key, never one found by a surname and a year. A section is its
heading and a statement the line it opens, so a mention of either is none. There it refuses
a missing shelf, which would otherwise pass as a clone does, and a row of the index whose
copy the shelf lacks or another row names. A place the copy prints may still not say the
sentence: what it says is read, by the author, before the citation goes in.

## Commit messages

A commit states what the change does and what it measures. Same standard as everything else:
fact, no history, no meta. `AGENTS.md` states the rule on trailers, and the commit-msg hook
and `tools/docs_lint.py --commits` hold it with the form below.

```
scope: what the change does

The defect, stated as a property of the code. What the change does about it. The
measurement. What remains open.
```

- **Subject**: `scope: ` and a lowercase summary, no trailing period, 72 characters at most.
  The scope is the module touched, by its file stem, as `planner` for
  `valgebra_planning/planner.py`; a change across modules takes the module whose contract it
  changes. Beside the modules, `SCOPES` in `tools/docs_lint.py` names the others: `study` for
  an example with its driver and counts, `docs`, `tools`, `tests`, `build`, `ci`, `repo`.
- **Body**: wrapped at 88 columns, in authoritative present tense. Give the numbers.
- One logical change per commit. A subject needing "and" is usually two commits.
- No provenance: not who found it, not how, not what was tried first, not how long it stood.
- No package built on this one, as [what a claim rests on](#what-a-claim-rests-on) says: the
  message argues from the sets, the specification and the result.
- No references to untracked files, external trackers, or the tooling that produced the
  change.

A defect is described in the present tense as a property:

```
A binding is accepted on each argument alone, so a tool whose input schema relates two
arguments can be called with a pair it refuses. Such a call is accepted only once the whole
argument record is proven inside the input schema; `tests/test_verify.py` pins the refusal.
```

Not: "this was introduced by the previous fix", "found while investigating X", "had been
wrong for four milestones". If a cause is not established, state what is established and
what is open. Do not narrate the search.

## The lint, and what it cannot see

```bash
uv run --no-sync python tools/docs_lint.py
uv run --no-sync python tools/docs_lint.py --commits
```

It fails on the mechanical half of documentation rot: a page GitHub renders wrongly, a
dead link, a British spelling, a history word, a reference into the untracked notes, a
package built on this one, a citation and the references page disagreeing, and a commit
message off its form or carrying a trailer. The script's docstring holds every rule; a
second copy here would drift.

**Three classes stay out of its reach, and they are the common ones:**

- a real symbol attributed to the **wrong file**;
- a list with the wrong **count or order**, each entry real;
- a behavior described as absent from code that has it.

It cannot tell you a sentence is false. A page can link cleanly, spell every word the
American way and cite every work it names, and still describe code replaced three commits
ago. Prefer the claim that stays true: name the owner and the invariant, name the file that
owns the number, and say what the thing does not cover.

## What not to write

| avoid | write |
|---|---|
| "significantly faster" | "2.68x, 917.2 ms to 342.2 ms" |
| "should work correctly" | the test that shows it does |
| "we discovered that" | the fact |
| "this was broken for months" | the property that makes it correct |
| "obviously", "simply", "just" | nothing; delete |
| "comprehensive", "robust" | the coverage, as a number |
| "note that", "it is worth mentioning" | the note |
