from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import docs_lint
import pytest

GOOD = (
    "planner: cut cells only for tools a program can reach the goal through\n"
    "\n"
    "A tool is kept only if it can be called and it matters, so the cells stay at 12 from 5\n"
    "predicates at every size.\n"
)


def test_a_british_word_is_refused_in_prose_and_in_a_name() -> None:
    assert docs_lint.british_words("the behaviour is normalised") == ["behaviour", "normalised"]
    assert docs_lint.british_words("build_unrecognised = NonNegativeMetres") == [
        "unrecognised",
        "Metres",
    ]
    assert docs_lint.british_words("the behavior is normalized, modeled and labeled") == []


def test_a_name_the_standard_library_publishes_keeps_its_spelling() -> None:
    assert docs_lint.british_words("except asyncio.CancelledError:") == []
    assert docs_lint.british_words("task.cancelling() > asked") == []
    assert docs_lint.british_words("a task cancelling its run") == ["cancelling"]
    assert docs_lint.british_words("concurrent.futures.CancelledError, a cancelled call") == [
        "cancelled"
    ]


def test_a_history_word_is_read_in_comments_and_docstrings_only() -> None:
    source = (
        '"""Return the cells, as they previously were."""\nWORDS = "used to"  # formerly a list\n'
    )
    problems = docs_lint.check_file("valgebra_planning/example.py", source)
    assert [p.split("'")[1] for p in problems] == ["previously", "formerly"]


def test_the_untracked_area_is_named_nowhere_but_the_ignore_file() -> None:
    assert docs_lint.check_file("README.md", "see __DEV/PLAN.md, step P7\n")
    assert docs_lint.check_file(".gitignore", "__DEV/\n") == []


@pytest.mark.parametrize("named", ["an adopter's report", "Two adopters ask", "valgebra-vtjson"])
def test_a_package_built_on_this_one_is_refused_in_a_file_and_a_message(named: str) -> None:
    for relative in ("docs/results.md", "tests/test_example.py", "CHANGELOG.md"):
        (problem,) = docs_lint.check_file(relative, f"X = 1\n# {named}\n")
        assert problem.startswith(f"{relative}:2: ")
        assert problem.endswith(docs_lint.RESTS)
    assert docs_lint.check_file("tests/test_docs_lint.py", f"# {named}\n") == []
    message = f"{GOOD}\nIt holds for {named}.\n"
    assert [p.endswith(docs_lint.RESTS) for p in docs_lint.check_message(message)] == [True]
    assert docs_lint.check_message(message, published=True) == []


def test_a_package_this_one_reads_through_and_an_oracle_are_named() -> None:
    free = "valgebra, valgebra-jsonschema and valgebra-planning; the jsonschema package; pydantic"
    assert docs_lint.check_file("docs/example.py", f"# {free}, adopted by a draft\n") == []


def test_only_a_message_no_release_tag_reaches_is_read_for_such_a_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = f"{GOOD}\nAn adopter asks for it.\n"
    old, new = "a" * 40, "b" * 40

    def git(*arguments: str, **_: str | None) -> str:
        if arguments[0] == "log":
            return "".join(f"{commit}\0{message}\0\n" for commit in (new, old))
        return f"{old}\n" if arguments[0] == "rev-list" else ""

    monkeypatch.setattr(docs_lint, "git", git)
    (problem,) = docs_lint.check_commits("HEAD")
    assert problem.startswith(f"{new[:9]}: ")


def test_a_citation_reads_across_a_line_break_and_a_comment_marker() -> None:
    text = "# planning (Cimatti et\n# al. 2003) and D'Antoni\n# and Veanes 2017"
    assert docs_lint.citations(text) == {"Cimatti et al. 2003", "D'Antoni and Veanes 2017"}
    noted = "#: The cells (Graf and\n#: Saidi 1997,\n#: §2.2)."
    assert docs_lint.located(noted) == [("Graf and Saidi 1997", ("§2.2",))]
    particles = "a goal (De Giacomo et al. 2025, Def. 4) and De Giacomo\nand Vardi 2013"
    assert docs_lint.citations(particles) == {"De Giacomo et al. 2025", "De Giacomo and Vardi 2013"}


def test_citations_and_the_references_page_are_held_equal() -> None:
    page = "- **Graf and Saidi 1997.** S. Graf, H. Saidi.\n- **Feng et al. 2017.** Y. Feng.\n"
    texts = {
        docs_lint.REFERENCES: page,
        "docs/method.md": "abstraction (Graf and Saidi 1997), as in Guo et al. 2022\n",
    }
    problems = docs_lint.check_citations(texts)
    assert len(problems) == 2
    assert "'Guo et al. 2022', which" in problems[0]
    assert "lists 'Feng et al. 2017'" in problems[1]


def test_a_key_of_one_surname_is_read_where_a_place_or_a_bracket_follows() -> None:
    """A month and its year read as such a key does, so a key in running prose is none, and an
    entry is cited where its key stands anywhere."""
    text = "(Castagna 2023, §3.2), (Xiao 2026), (Godefroid 2014; Graf and Saidi 1997), May 2026 is"
    assert docs_lint.citations(text) == {
        "Castagna 2023",
        "Xiao 2026",
        "Godefroid 2014",
        "Graf and Saidi 1997",
    }
    page = "- **Castagna 2023.** G. Castagna.\n- **Xiao 2026.** X. Xiao.\n"
    texts = {docs_lint.REFERENCES: page, "docs/method.md": "as Castagna 2023 selects\n"}
    (problem,) = docs_lint.check_citations(texts)
    assert "lists 'Xiao 2026'" in problem


def test_a_citation_names_its_place_across_a_line_break() -> None:
    text = (
        "planning (Cimatti et al.\n    2003, Def. 2.11), the order (Shi et al. 2025, §4.2,"
        " Alg. 2), and pruning (Feng et al. 2017)"
    )
    assert docs_lint.located(text) == [
        ("Cimatti et al. 2003", ("Def. 2.11",)),
        ("Shi et al. 2025", ("§4.2", "Alg. 2")),
        ("Feng et al. 2017", ()),
    ]


MODULE = '''"""The cells (Graf and Saidi 1997, §2.2), and vacuity (Kupferman and Vardi 1999)."""


def cut() -> None:
    """Prune what reaches nothing (Feng et al. 2017, §6.3)."""


def plain() -> None:
    # a prefix decides nothing (Bauer et al. 2011, Def. 3.4)
    return None
'''
PAGE = """# The theory

`(Cimatti et al. 2003)` is an example, and cites nothing.

## The cells

**Cells.** Minterms (Graf and Saidi 1997, §2.2). **[LOAD-BEARING: cells]**

IMPLEMENTED-BY: cells.py, cells.py::cut, cells.py::gone

HELD-BY: test_cells, test_gone

**Vacuity.** (Kupferman and Vardi 1999, Def. 2). **[DEVIATION: vacuity]**

IMPLEMENTED-BY: cells.py
"""


def test_the_theory_page_and_the_package_name_each_other() -> None:
    texts = {
        docs_lint.THEORY: PAGE,
        "valgebra_planning/cells.py": MODULE,
        "tests/test_cells.py": "def test_cells() -> None:\n    pass\n",
    }
    where = f"{docs_lint.THEORY}: "
    assert docs_lint.check_theory(texts) == [
        "valgebra_planning/cells.py: cites 'Kupferman and Vardi 1999' with no place in it",
        f"{where}[cells] names 'cells.py::cut', which cites none of its works",
        f"{where}[cells] names 'cells.py::gone', which is no item of the package",
        f"{where}[cells] is held by 'test_gone', which is no test",
        f"{where}[vacuity] has no HELD-BY: line",
        "cells.py::cut: cites 'Feng et al. 2017', which no claim naming it cites",
        "cells.py::plain: cites Bauer et al. 2011, and no claim names it",
    ]


def test_a_place_is_read_in_the_copy_the_shelf_s_index_names(tmp_path: Path) -> None:
    shelf, index = _shelf(
        tmp_path,
        "| file | cited | why |\n|---|---|---|\n"
        "| `PLN_Cimatti2003_Plans` | Cimatti et al. 2003 | plans |\n"
        "| `PLN_Cimatti2003_Other` | | another work, of the same author and year |\n"
        "| `VER_Rosu2012_Monitoring` | Roşu and Chen 2012 | monitors |\n",
        PLN_Cimatti2003_Plans="Definition 2.11 (Solutions). Let\n2.2 Domains\n",
        PLN_Cimatti2003_Other="Definition 2.1. Let\n",
        VER_Rosu2012_Monitoring="Definition 12. Let X be\n",
    )
    page = (
        "(Cimatti et al. 2003, Def. 2.11, §2.2), (Cimatti et al. 2003, Def. 2.1),"
        " (Roşu and Chen 2012, Def. 12), (Guo et al. 2022, §4)"
    )
    texts = {docs_lint.THEORY: page}
    where = f"{docs_lint.THEORY}: "
    assert docs_lint.check_places(texts, shelf, index) == [
        f"{where}(Cimatti et al. 2003, Def. 2.1) is a place no copy of the work prints",
        f"{where}'Guo et al. 2022' has no copy the shelf's index names to read it in",
    ]
    assert docs_lint.check_places(texts, shelf, tmp_path / "absent.md") == [
        "absent.md: missing beside the shelf, so no citation finds its copy"
    ]


#: One citation in each kind of file the lint reads, the place in it left to fill.
CITING = {
    "docs/method.md": "Plans ({}).\n",
    "docs/dev/architecture.md": "Plans ({}).\n",
    "tests/test_planner.py": "#: Plans\n#: ({}).\nA = 1\n",
    "tools/perf.py": '"""Plans ({})."""\n',
    "valgebra_planning/planner.py": "# Plans ({}).\n",
    "pyproject.toml": "# Plans ({}).\n",
    ".github/workflows/ci.yml": "# Plans ({}).\n",
    docs_lint.REFERENCES: "- **Cimatti et al. 2003.** Plans ({}).\n",
}


def _shelf(area: Path, rows: str, **copies: str) -> tuple[Path, Path]:
    """Write a shelf holding each copy's text and PDF, and the index naming them by ``rows``."""
    for kind in ("text", "pdf"):
        (area / "shelf" / kind).mkdir(parents=True)
    for copy, text in copies.items():
        (area / "shelf" / "text" / f"{copy}.txt").write_text(text, encoding="utf-8")
        (area / "shelf" / "pdf" / f"{copy}.pdf").touch()
    index = area / "REFERENCES.md"
    index.write_text(rows, encoding="utf-8")
    return area / "shelf" / "text", index


@pytest.mark.parametrize("relative", CITING)
def test_a_place_no_copy_prints_is_refused_in_each_kind_of_file(
    relative: str, tmp_path: Path
) -> None:
    rows = "| `PLN_Plans` | Cimatti et al. 2003 |\n"
    shelf, index = _shelf(tmp_path, rows, PLN_Plans="Definition 2.11 (Solutions). Let\n")
    right, wrong = (
        {relative: CITING[relative].format(f"Cimatti et al. 2003, {place}")}
        for place in ("Def. 2.11", "Def. 2.12")
    )
    assert docs_lint.check_places(right, shelf, index) == []
    assert docs_lint.check_places(wrong, shelf, index) == [
        f"{relative}: (Cimatti et al. 2003, Def. 2.12) is a place no copy of the work prints"
    ]


@pytest.mark.parametrize("relative", sorted(CITING.keys() - {docs_lint.REFERENCES}))
def test_a_place_standing_alone_is_refused_in_each_kind_of_file(relative: str) -> None:
    (problem,) = docs_lint.check_form({relative: CITING[relative].format("§4.2")})
    assert problem.startswith(f"{relative}: '§4.2' is in no citation")


@pytest.mark.parametrize(
    "written",
    [
        "(Def. 2.11)",
        "section 4.2",
        "Theorem 12",
        "Algorithm 2",
        "Figs. 23",
        "§ 4",
        "Cimatti et al. show",
        "[CPRT03, Def. 2.11]",
        "(RFC 8259 §6)",
        "(Cimatti et al. 2003 §4)",
        "(JSON Schema Core 2020-12, §4.2.2)",
    ],
)
def test_a_citation_in_another_form_is_refused(written: str) -> None:
    (problem,) = docs_lint.check_form({"docs/method.md": f"Plans {written}.\n"})
    assert "is in no citation" in problem


def test_a_place_after_its_work_or_in_a_code_span_is_in_a_citation() -> None:
    text = (
        "(Cimatti et al. 2003, Def. 2.10,\nDef. 2.11; Castagna 2023, §3.2), (RFC 8259, §6), (The"
        " Python Language\nReference, 3.15, §8.3, §6.10.1), (JSON Schema 2020-12 Core, §4.2.2),"
        " (JSON Schema 2020-12 Validation, §9), and `§4.2` in code\n"
    )
    assert docs_lint.check_form({"docs/method.md": text}) == []
    assert docs_lint.check_form({"CHANGELOG.md": "Theorem 12\n"}) == []


def test_an_entry_names_its_own_places_and_another_work_s() -> None:
    page = (
        "## Works\n\n- **Castagna 2023.** Selection (§3.2.2,\n  Thm. 4.2), as in (Graf and Saidi"
        " 1997, §1).\n- a page with no key (§9)\n- **Graf and Saidi 1997.** Graphs.\n"
    )
    assert docs_lint.entries(page) == [
        ("Castagna 2023", ("§3.2.2", "Thm. 4.2")),
        ("Graf and Saidi 1997", ("§1",)),
        ("Graf and Saidi 1997", ()),
    ]
    assert docs_lint.check_form({docs_lint.REFERENCES: page}) == []
    assert docs_lint.check_form({docs_lint.REFERENCES: "- **Castagna 2023.** Theorem 12\n"})


@pytest.mark.parametrize(
    ("text", "place", "printed"),
    [
        ("3.2 Types\n", "§3.2", True),
        ("3.2\nTypes\n", "§3.2", True),
        ("3.2. Types\n", "§3.2", True),
        ("3.21 Types\n", "§3.2", False),
        ("see 3.2 Types\n", "§3.2", False),
        ("3.2 of the rows\n", "§3.2", False),
        ("7 Conclusions\n", "§7", True),
        ("7 X := Pre(X)\n", "§7", False),
        ("7 Union(X, Y)\n", "§7", False),
        ("Theorem 12. Let\n", "Thm. 12", True),
        ("THEOREM 12 (Soundness)\n", "Thm. 12", True),
        ("Theorem 12\nLet\n", "Thm. 12", True),
        ("Theorem 12 Let\n", "Thm. 12", True),
        ("Theorem 12 [3, 5] Let\n", "Thm. 12", True),
        ("Theorem 12 shows\n", "Thm. 12", False),
        ("Theorem 12, with\n", "Thm. 12", False),
        ("Theorem 12.3. Let\n", "Thm. 12", False),
        ("by Theorem 12. Let\n", "Thm. 12", False),
        ("Fig. 9. Rules\n", "Fig. 9", True),
        ("P = (1 - q)^d. (17)\n", "Eq. 17", True),
        ("P = (1 - q)^d. (16)\n", "Eq. 17", False),
        ("sides of eq. (17)\n", "Eq. 17", False),
        ("P = q as (17) says\n", "Eq. 17", False),
        ("Types\n", "Types", False),
    ],
)
def test_a_place_is_printed_where_its_heading_or_statement_opens_a_line(
    text: str, place: str, *, printed: bool
) -> None:
    assert docs_lint.states(f"Before\n{text}", place) is printed


def test_the_index_names_each_copy_the_shelf_holds_once(tmp_path: Path) -> None:
    rows = (
        "| `PLN_Plans` | Cimatti et al. 2003 |\n| `PLN_Plans` | |\n| `PLN_Gone` | |\n"
        "| `PLN_` | planning |\n"
    )
    shelf, index = _shelf(tmp_path, rows, PLN_Plans="2 Plans\n", PLN_Other="1 Others\n")
    assert docs_lint.check_places({}, shelf, index) == [
        "the shelf's index: PLN_Gone is a copy the shelf does not hold",
        "the shelf's index: PLN_Plans is named by two rows",
    ]


def test_a_shelf_is_missed_where_the_working_area_is_and_not_in_a_clone(tmp_path: Path) -> None:
    area = tmp_path / "area"
    shelf, index = area / "shelf" / "text", area / "REFERENCES.md"
    texts = {docs_lint.THEORY: "(Cimatti et al. 2003, Def. 2.11)"}
    assert docs_lint.check_places(texts, shelf, index) == []
    area.mkdir()
    index.write_text("| `PLN_Cimatti2003_Plans` | Cimatti et al. 2003 |\n", encoding="utf-8")
    assert docs_lint.check_places(texts, shelf, index) == [
        "shelf/text: missing, so no cited place is read"
    ]


PLACED = """\
**Strong.** A strong solution (Cimatti et al. 2003, Def. 2.10). **[LOAD-BEARING: strong]**

IMPLEMENTED-BY: planner.py, planner.py::plan

HELD-BY: test_plan
"""


def test_an_item_cites_its_claim_s_place_for_a_work_its_claim_cites() -> None:
    module = (
        '"""Plans (Cimatti et al. 2003, Def. 2.10)."""\n\n\n'
        "def plan() -> None:\n"
        '    """Return a strong plan (Cimatti et al. 2003, Def. 2.11; Feng et al. 2017, §4)."""\n'
    )
    texts = {
        docs_lint.THEORY: PLACED,
        "valgebra_planning/planner.py": module,
        "tests/test_planner.py": "def test_plan() -> None:\n    pass\n",
    }
    assert docs_lint.check_theory(texts) == [
        "planner.py::plan: cites 'Feng et al. 2017', which no claim naming it cites",
        (
            "planner.py::plan: cites (Cimatti et al. 2003, Def. 2.11), a place no claim naming"
            " it cites for that work"
        ),
    ]


def test_the_readme_links_into_the_tree_by_address() -> None:
    readme = docs_lint.ROOT / "README.md"
    main = "https://github.com/ppigazzini/valgebra-planning/blob/main/"
    assert docs_lint.check_markdown(readme, f"[m]({main}docs/method.md)\n") == []
    [dead] = docs_lint.check_markdown(readme, f"[m]({main}docs/99-none.md)\n")
    assert "dead link" in dead
    [relative] = docs_lint.check_markdown(readme, "[m](docs/method.md)\n")
    assert "PyPI" in relative
    page = docs_lint.ROOT / "docs" / "README.md"
    assert docs_lint.check_markdown(page, "[m](method.md)\n") == []


def test_a_message_in_the_form_passes() -> None:
    assert docs_lint.check_message(GOOD) == []


def test_every_trailer_and_attribution_is_refused() -> None:
    for line in (
        "Co-Authored-By: Someone <someone@example.com>",
        "Signed-off-by: Someone <someone@example.com>",
        "Reviewed-by: Someone",
    ):
        problems = docs_lint.check_message(f"{GOOD}\n{line}\n")
        assert any("trailer" in p for p in problems), line
    problems = docs_lint.check_message(f"{GOOD}\nGenerated with a tool\n")
    assert any("attribution" in p for p in problems)


def test_the_subject_and_the_body_keep_the_form() -> None:
    long = "planner: " + "x" * 64
    assert any("past 72" in p for p in docs_lint.check_message(long + "\n"))
    assert any("no module" in p for p in docs_lint.check_message("outcomes: a retry\n"))
    assert any("lowercase" in p for p in docs_lint.check_message("planner: A retry\n"))
    assert any("period" in p for p in docs_lint.check_message("planner: a retry.\n"))
    assert any("blank line" in p for p in docs_lint.check_message("planner: a\nbody\n"))
    wide = "planner: a retry\n\n" + "word " * 18 + "\n"
    assert any("past 88" in p for p in docs_lint.check_message(wide))
    assert any("British" in p for p in docs_lint.check_message("planner: a colour\n"))
    assert any("this commit" in p for p in docs_lint.check_message("planner: a\n\nthis commit\n"))


def test_the_hook_reads_the_message_git_keeps(tmp_path: Path) -> None:
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(
        GOOD + "# Please enter the commit message.\n"
        "# ------------------------ >8 ------------------------\n"
        "diff --git a/x b/x\n",
        encoding="utf-8",
    )
    assert docs_lint.message_file(path) == GOOD


def test_a_published_page_does_not_link_into_the_developer_set() -> None:
    page = docs_lint.ROOT / "docs" / "command-line.md"
    assert docs_lint.link_problems(page, "see [the release](dev/releasing.md)")
    assert not docs_lint.link_problems(page, "see [the method](method.md)")
    developer = docs_lint.ROOT / "docs" / "dev" / "README.md"
    assert not docs_lint.link_problems(developer, "see [the release](releasing.md)")


def test_a_link_to_the_site_names_a_published_page_and_anchor() -> None:
    site = docs_lint.SITE
    for good in ("", "method/", "method/#limits", "llms.txt"):
        assert not docs_lint.site_link_problems(f"[x]({site}{good})"), good
    for bad in ("nowhere/", "method/#nowhere", "dev/writing/", "01-method/"):
        assert docs_lint.site_link_problems(f"[x]({site}{bad})"), bad


def test_a_link_says_what_the_page_holds() -> None:
    assert docs_lint.link_text_problems("see [method.md](method.md#limits)")
    assert docs_lint.link_text_problems("see [`docs/dev/writing.md`](docs/dev/writing.md)")
    assert not docs_lint.link_text_problems("see [the method](method.md)")
    assert not docs_lint.link_text_problems("see [`llms.txt`](https://example.com/llms.txt)")


def test_the_llms_manifest_is_held_to_the_nav_and_the_descriptions(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("---\ndescription: The first page.\n---\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("---\ndescription: The second page.\n---\n", encoding="utf-8")
    config = (
        "nav:\n  - A: a.md\n  - B: b.md\n"
        "plugins:\n  - llmstxt:\n      sections:\n        S:\n"
        "          - a.md: The first page.\n          - b.md: The second page.\n"
    )
    assert docs_lint.manifest_problems(config, tmp_path) == []
    missing = config.replace("          - b.md: The second page.\n", "")
    assert docs_lint.manifest_problems(missing, tmp_path) == [
        "mkdocs.yml: b.md is in the nav but not the llms.txt manifest"
    ]
    swapped = config.replace(
        "          - a.md: The first page.\n          - b.md: The second page.\n",
        "          - b.md: The second page.\n          - a.md: The first page.\n",
    )
    assert docs_lint.manifest_problems(swapped, tmp_path) == [
        "mkdocs.yml: the llms.txt manifest lists the pages in another order"
    ]
    moved = config.replace("The second page.\n", "Another page.\n", 1).replace(
        "- b.md: The second page.", "- b.md: Another page."
    )
    assert "the llms.txt line for b.md is not its description" in " ".join(
        docs_lint.manifest_problems(moved, tmp_path)
    )
