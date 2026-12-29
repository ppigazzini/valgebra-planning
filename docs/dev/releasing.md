# Releasing

How a version reaches PyPI: where it is declared, how it is built, what stands between a
dispatch and an upload, the release order it is part of, what the repository and the indexes
hold for it, what is made ready before the bump, the order of the steps, the checks on what an
index serves, and the advisory. `.github/workflows/release.yml` owns the build, the tests of the
built artifacts and the upload; this page owns the order and the checks outside it.

## The version is declared once

`version` in `pyproject.toml` is the only declaration, and `uv.lock` records it for the project,
so a bump runs `uv lock`. The wheel's file name and its metadata carry what `pyproject.toml`
says.

## The build runs locked code

The build job makes the files the publish job uploads, so every Python package it runs comes
from `uv.lock`, each hash required: the backend `[build-system]` names is the group `build`, and
the job passes that group's export to `uv build` as build constraints, with `--require-hashes`.
A backend release reaches the artifacts only through a lock update, which pip-audit reads as it
reads every group. twine, which resolves fresh, checks the metadata in the first Linux smoke
job, on copies of the artifacts, where nothing it writes reaches the upload. hatchling fixes every timestamp, and two builds of one commit give the
same bytes.

## Both dependencies come from PyPI

valgebra and valgebra-jsonschema are each required from the release the studies were read on,
with no ceiling. A ceiling cannot be lifted from a published version, so a capped package would
owe a release of its own to every release of the two, and no resolver would install them
together before that release. A user installs both from PyPI, and the smoke resolves them from
PyPI as a user does, at their newest releases and at the floors `pyproject.toml` names.

A release commit's `pyproject.toml` names no `[tool.uv.sources]`: a source there holds the lock
and the push lanes to a build no user installs, while the smoke reads PyPI's.

## The release order

No package caps the one before it, so a valgebra release installs beside valgebra-jsonschema and
this package the day it is published, and asks no release of either. A release that needs what
an upstream release adds follows it, in this order:

1. valgebra's cut reaches PyPI.
2. valgebra-jsonschema moves its floor to it where it needs it, relocks, reruns its studies and
   releases.
3. This package moves the floors it needs, relocks, reruns its studies and releases.

The `Upstream` workflow of valgebra-jsonschema and of this repository runs each suite and study
on the `main` of what it depends on, each Monday and on a dispatch, so a change that moves a
count shows before valgebra's cut, where a user installing the newest releases would meet it.

## Publishing is a dispatch, and a tag publishes nothing

`release.yml` runs on `workflow_dispatch` alone. Its `publish_target` input selects the index,
`none`, `testpypi` or `pypi`, and `none` builds and tests the artifacts without uploading them:
the dry run, which a dispatch from any branch can make. No workflow listens for a tag; the tag
records a release that happened.

Six conditions stand between a dispatch and an upload, each a job, a step or a job condition in
`release.yml`:

- **The metadata reads as the index reads it.** `twine check --strict` passes on both artifacts.
- **The smoke passes.** Each artifact is installed in a fresh environment, its dependencies
  resolved from PyPI. The wheel installs on every CPython the classifiers name, 3.11 through
  3.15, on x86_64 Linux, Apple silicon macOS and x64 Windows, and on the free-threaded 3.14t and
  3.15t on Linux: an install pulls the valgebra wheel of its interpreter and platform, and each
  of those is a build of its own. The sdist
  installs on 3.11 and 3.15 on Linux, and the wheel installs on 3.11 and 3.15 once more with
  each dependency at the floor `pyproject.toml` names (`--resolution lowest-direct`), where
  every other leg installs the newest release each admits. Without the `mcp` extra, every module
  but `servers` and `proxy` imports with every warning an error, from `site-packages`, and the
  command line answers `--help`; with it, every module imports. The suite the sdist carries runs
  on each with the group `test` at the lock's versions, so a file the suite reads and the sdist
  leaves out fails there. A version cannot be replaced on an index once uploaded, only yanked,
  so a broken artifact has to fail before the upload.
- **`confirm_version` equals the built version**, and an empty input aborts.
- **The ref is `main`**, and each environment admits `main` alone
  ([below](#what-the-repository-and-the-indexes-hold)).
- **`ci.yml` passed on the commit.** A push run of it at this very commit concluded in success; a
  failed, canceled or unfinished run, none at all, or an API that does not answer refuses. A run
  on `github_ci` counts, since the commit, and the copy of `ci.yml` its run read, is the same. So
  step 3 waits for the push of step 2 to go green.
- **The version is absent from the index.** Only a definitive 404 for it proceeds: a 200 is a
  re-publish, and any other answer leaves the question open. A version the index names as its
  latest is refused as well.

The upload is trusted publishing: PyPI and TestPyPI each hold a publisher naming this repository,
`release.yml` and the deployment environment named after the index, and the publish job runs in
that environment, so no token is stored anywhere. Each upload carries PEP 740 attestations,
signed with the same token.

## What the repository and the indexes hold

The condition on the ref is a line of `release.yml`, and a dispatch from a branch runs that
branch's copy of the file, which can drop it. Each environment therefore admits a deployment from
`main` alone, a rule of the repository's settings that no branch edits, and the publisher on the
index names the environment, so the rule holds for every copy of the workflow:

```bash
for env in testpypi pypi; do
  gh api -X PUT repos/ppigazzini/valgebra-planning/environments/$env \
    -F 'deployment_branch_policy[protected_branches]=false' \
    -F 'deployment_branch_policy[custom_branch_policies]=true'
  gh api -X POST repos/ppigazzini/valgebra-planning/environments/$env/deployment-branch-policies \
    -f name=main -f type=branch
done
```

The first upload of the name creates the project from a pending publisher, entered on each index
under the account's publishing settings, with the same four fields: the project name, the owner
and repository, `release.yml` and the environment.

## Before the bump

Everything the version carries is committed before the bump, one concern to a commit, so the
bump holds the version and the changelog alone. `LAST` is the version PyPI serves, and the
window is `git log --oneline "v$LAST"..HEAD`.

**A push, a dispatch, a tag and an advisory each wait for the maintainer's word.** A word given
for one is not given for the next, and a request to run the tests is a word for `github_ci`,
never for `main`: a push to `main` deploys the site and puts the changelog's `Security` entries in
public. A push to `github_ci` runs the same jobs on a branch, and a dispatch of `ci.yml` runs them
with the night's mutation sweep in place of the push's, or with none where `nightly` is cleared.

**Dependencies, tools and actions**, in one `build` commit. Each moves to its latest tagged
release; the commit names each one held back, and why, and each one younger than the week
Dependabot waits.

| What moves | By | Read after |
|---|---|---|
| `uv.lock`, a floor in `pyproject.toml`, `constraints.txt` | `uv lock --upgrade`, then the export `constraints.txt` names in its header | the two commands of the `checks` job's dependency audit |
| an action | its tag in each `uses:`, then `gh actions-lock` | `gh actions-lock --verify`, and the `checks` job's zizmor command |
| a tool a job runs: uv, zizmor, pip-audit, griffe, twine | its pin in `.github/workflows/` | that job's own command |
| the pre-commit hooks | `uv run --no-sync pre-commit autoupdate` | `uv run --no-sync pre-commit run --all-files` |

A dependency bump is tested at the call sites it changes, and by the lanes.

**A floor the release needs**, in a commit of its own. A release that needs what an upstream
release adds moves that floor in `pyproject.toml` to it, once PyPI serves it, with the lock and
every study, and [the gate](../../AGENTS.md#the-gate) passes. `constraints.txt` moves with the
lock, exported again by the command its header names, and `test_the_tested_set_is_the_lock_s`
holds its pins to the lock's: at a release's tag it is the set the release was tested with, which
the README tells a deployment to pin. A valgebra that decides more answers a question a test needs
left open, and the test errors under its mark `left_open` (`tests/conftest.py`): its set is written
again as one the new floor leaves open and a value lies in, so the code past that answer still runs.

**Performance, of the code that changed and of no other.** The window's diff names it:

```bash
git diff --stat "v$LAST" -- valgebra_planning
```

**Every figure of a release is read before its bump, and none after it**: nothing is counted or
timed once the index serves the wheel, which holds the tree's Python files and nothing compiled.
Where the diff moves no code, step 1 is skipped and the bump's message says so. Elsewhere, name
the functions the diff changes, then the cases of `tools/perf.py` that reach them, and read
those; a case the window's change is about joins `CASES` there, in the change. A figure a page
states is taken again where the code behind it changed, by the command its section names. The
counts of a study are the gate's, whose `--check` holds each, and one that moves is regenerated
in the commit that moves it.

**Every version is faster than the last one.** On par is accepted, and a rise is work before the
bump, whatever its size. The repair is folded into the commit of the window that made it. Where
the rise itself cannot go, the path it stands on is made cheaper elsewhere, until the sum is no
higher. A rise stays on two conditions together: **six repairs were built and measured**, each a
technique of [the performance page](../performance.md) or a published result that bears on the
path, and **the version does much more work there** than the last one did. The version's section
names it with that work, and the commit's message lists the six with what each measured.

**A time is read with no other work of yours running; a count needs no such care.**
`tools/perf.py` counts under cachegrind, which load does not move, and which reads no cache and no
branch. So where a page or a section states a time, the time is read as well, in two environments
of the last release, each made as [step 1](#the-order) makes one, and in the tree:

```bash
tree="$PWD"; cd /
for round in 1 2 3 4 5; do
  for env in /tmp/last1 /tmp/last2 "$tree/.venv"; do
    echo "$env $(taskset -c 2 "$env/bin/python" -m timeit -s "$SETUP" "$CALL")"
  done
done
cd "$tree"
```

The three run from `/`, since `python -m` puts the working directory first on the path. A figure
is the median of its rounds, and the last release's second environment is the control: a
difference inside the spread of the two is none. No build, suite, sweep or second reading runs
beside it. Start it as soon as those end, and wait for no load average, which stays high for
minutes on an idle machine. `taskset` keeps each run on one core, and the environments take turns,
so a drift of the machine falls on each alike. A driver written for a reading runs in a shell that
bounds it, `ulimit -u` the processes and `ulimit -v` the memory of each, and its file takes no
standard library module's name: `python bisect.py` puts its folder first on the path, where
`random` imports it as `bisect`.

**Documentation.** Each page that states what the diff changes states the tree as it stands, by
the table in [the agent instructions](../../AGENTS.md#read-first): the developer page, the guide,
the README, `SECURITY.md`, `llms.txt`'s sections, the docstrings. `tools/docs_lint.py` passes, and
so does the site's strict build, `uv run --no-sync zensical build --strict` after
`uv sync --locked --group docs`.
A commit that changes what a call costs states its technique, its owner and its reading on
[the performance page](../performance.md), and what it measured and did not take.

**Papers and theorems.** Every item the diff adds or changes that implements a numbered result
cites it by key and place, and [the theory page](theory.md) names the item under the claim, as
[citing a paper](writing.md#citing-a-paper) says. No check sees a citation that is missing, so
the diff is read for one. `tools/docs_lint.py` holds the citations to the page, and is run where
the papers are at hand, which is on no runner, since it reads there each place any tracked file
cites, in its paper:

```bash
git diff "v$LAST" -- valgebra_planning
uv run --no-sync python tools/docs_lint.py
```

**Security.** Each defect of `LAST` that is one
[the security policy](../../SECURITY.md#what-is-a-security-issue) names stands under `Security`
in `Unreleased`, and [its advisory](#an-advisory) is drafted before the dispatch to PyPI.

**The changelog.** Each change a user meets has its entry under `Unreleased`, and each public
name removed or changed is one under Changed or Removed: `tools/api_changes.py` lists them. An
entry under Fixed or Security says what `LAST` does as well, and `LAST` is asked: the fix adds the
entry's probe to `tests/entry_probes.py`, one question of the public names both releases hold, with
the answer the entry gives for each and a control both answer alike. The suite asks the tree, and
`tools/entries.py --against` asks `LAST`. An entry `LAST` does not answer as worded is worded
again, or, where the defect came in the window, the fix folds into the commit that made it and the
entry goes.

## The order

1. **Read the changed code against the last release**, on the CPython release `.venv` holds and
   on no other: the tree, and an environment holding the version PyPI serves with every
   dependency at the lock's version, so the two differ in this package's sources alone.
   [Before the bump](#before-the-bump) says which cases, `CASES` their names, and when none is
   read:

   ```bash
   uv sync --locked
   uv venv --python .venv/bin/python /tmp/last1
   VIRTUAL_ENV=/tmp/last1 uv pip install "valgebra-planning[mcp]==$LAST" -c constraints.txt
   git archive "v$LAST" examples | tar -x -C /tmp/last1
   uv run --no-sync python tools/perf.py --against /tmp/last1 $CASES
   uv run --no-sync python tools/perf.py --against /tmp/last1 --first $CASES
   uv run --no-sync python tools/regressions.py --against /tmp/last1
   uv run --no-sync python tools/entries.py --against /tmp/last1
   ```

   `tools/perf.py` counts the instructions of a call among many on one library, and with `--first`
   of the first on contracts just read. `tools/regressions.py` plans, verifies and runs the corpus
   in both, and exits 1 on a task losing its program or a world it returned on, or leaving more
   links unproven. `tools/entries.py` exits 1 on an entry whose account of the last release is not
   what it answers. A case that reads dearer is fixed before the bump, or named in the version's
   section with what it buys, and a task the tree reads worse or an entry the last release belies
   stops the bump.

   The last release caps no dependency, so one released since can end every call that reads a
   library in it, and `tools/perf.py` then exits 2. The counts and the corpus are then read against
   the last release at the versions it was tested with, installed with `-c` the `constraints.txt`
   its tag holds, `git show "v$LAST:constraints.txt"`: a difference is then the dependencies' as
   well, and the version's section says so. `tools/entries.py` still asks `/tmp/last1`, which
   answers as an install of the last release does.
2. **Bump, in one commit, the tip of the window.** `version` in `pyproject.toml`, `uv lock`, the
   README's install pin, and the changelog: the `Unreleased` entries roll into a section for the
   version, dated the day of the commit and opened by a paragraph saying what a user gets, with
   its compare and tag links. The message says which checks ran, what they read, and what was not
   measured. Push it to `main`, on the maintainer's word: the `ci.yml` run of that push gates the
   tree that is about to be published, and is the one the publish job asks for. A job a commit of
   the window broke is repaired by amending that commit, and the bump stays the tip, so the repair
   is a push that replaces unreleased commits and waits for a word of its own.

   The dispatches wait until that run passes. Its `checks` job lists each public name removed or
   changed since the last tag and fails on one no entry under Changed or Removed names, so the
   bump commit records each before any dispatch: `uv run --no-sync python tools/api_changes.py`
   runs it locally.
3. **Dispatch to TestPyPI**, with the version confirmed:

   ```bash
   gh workflow run release.yml -f publish_target=testpypi -f confirm_version=X.Y.Z
   ```

4. **Check what TestPyPI serves** ([the fast test](#checking-an-index)).
5. **Dispatch to PyPI**, `-f publish_target=pypi`, the same version.
6. **Check what PyPI serves**, and publish [the advisory](#an-advisory) of a section with
   `Security` entries.
7. **Tag the published commit**, annotated:

   ```bash
   git tag -a vX.Y.Z -m "valgebra-planning X.Y.Z" <commit>
   git push origin vX.Y.Z
   ```

   `tools/api_changes.py` reads the public names against the last tag, so until this one lands a
   name the release adds and a later commit removes is listed nowhere. The tag closes the release.

## Checking an index

The smoke proves each artifact. It cannot prove what the index serves: the resolution, the file an
installer picks and the metadata it reads all come after the upload, and steps 4 and 6 are the only
ones that read them.

**The fast test**, in minutes and from outside the tree:

1. The release run is green on the commit that will be tagged, and the index lists the version,
   its wheel and its sdist.
2. Each file has the sha256 the index states, and a provenance naming this repository,
   `release.yml` and the index's environment
   (`https://pypi.org/integrity/valgebra-planning/X.Y.Z/<file>/provenance`). Two builds of one
   commit give the same bytes, so PyPI's hashes are TestPyPI's.
3. Every file of the wheel and the sdist that is in the tree equals the commit's.
4. The wheel installs on the floor and on the newest CPython, the sdist on the newest, and the
   wheel on the floor with `--resolution lowest-direct`; `uv pip check` passes on each.
5. The package imports with every warning an error, from `site-packages`, the command line
   answers `--help`, and one recipe the release touched prints what its page shows.
6. Each `Security` and `Fixed` entry of the version is what it does: `uv run --no-sync python
   tools/entries.py --served /tmp/vp` asks the install each entry's probe and its control, the
   questions step 1 asked of the last release. It exits 1 on an answer the entry does not give.

The suite is not part of it: the release's smoke ran it on the files it uploaded. Where the fast
test leaves an artifact in doubt, the install and the suite below are run on it.

TestPyPI serves whatever anyone uploaded under a name, so only this package comes from it, without
its dependencies, and those come from PyPI at the lock's versions, the `mcp` extra's among them, in
an install of their own. From the repository root:

```bash
uv venv /tmp/vp
uv export --locked --no-dev --extra mcp --no-emit-project -o /tmp/vp-deps.txt
VIRTUAL_ENV=/tmp/vp uv pip install -r /tmp/vp-deps.txt
VIRTUAL_ENV=/tmp/vp uv pip install --no-deps --index-url https://test.pypi.org/simple/ "valgebra-planning[mcp]==X.Y.Z"
VIRTUAL_ENV=/tmp/vp uv pip check
```

The sdist is built where it installs, and an install from TestPyPI's index resolves the build
backend there too: TestPyPI holds no `hatchling`, so it fails before the build. The sdist step 2
downloaded and hashed, the index's own bytes, installs in an environment of its own beside the
same dependencies, built by the lock's backend from PyPI, as the release builds it:

```bash
uv venv /tmp/vp-sdist
VIRTUAL_ENV=/tmp/vp-sdist uv pip install -r /tmp/vp-deps.txt
uv export --locked --only-group build --no-emit-project -o /tmp/vp-build.txt
VIRTUAL_ENV=/tmp/vp-sdist uv pip install --no-deps --build-constraints /tmp/vp-build.txt valgebra_planning-X.Y.Z.tar.gz
VIRTUAL_ENV=/tmp/vp-sdist uv pip check
```

`uv pip check` holds what was installed to the uploaded metadata's requirements. From PyPI the
install is the user's, `VIRTUAL_ENV=/tmp/vp uv pip install "valgebra-planning[mcp]==X.Y.Z"`, in a
fresh environment, and the sdist's adds `--no-binary valgebra-planning`, its backend resolved
from PyPI as a user's is. Then the import, the command line and the suite, with the test group at the
lock's versions, all from outside the tree:

```bash
uv export --locked --only-group test --no-emit-project -o /tmp/vp-test.txt
VIRTUAL_ENV=/tmp/vp uv pip install -r /tmp/vp-test.txt
tree="$PWD"; cd /tmp
/tmp/vp/bin/python -W error -c 'import valgebra_planning as m, valgebra_planning.servers, valgebra_planning.verify; assert "site-packages" in m.__file__, m.__file__'
/tmp/vp/bin/valgebra-planning --help
/tmp/vp/bin/pytest -p no:cacheprovider "$tree/tests"
cd "$tree"
```

`python -c` and `python -m pytest` put the working directory first on the path, and from the
repository root either imports the checkout's package in place of the installed one; so does each
command line test, which starts the command line with `python -c` in a process of its own. The
import asserts where it read the package from, and the suite runs through the environment's
`pytest` script, which puts no directory of the tree on the path.

**The layout stays flat, as valgebra-jsonschema's is.** A src layout keeps a test from importing
the checkout in place of the installed package, which the paragraph above already rules out for
every check of an artifact. It would move every path of the tree for no check left open, and set
this package's layout apart from the companion released beside it.

**An index's answers lag the upload, and the simple index is what an installer reads.** The
simple index and the JSON API are each served from a cache of their own, and either can lag
the other: a version the simple index lists can still read 404 from the JSON API, and a first
install can read a simple page from before the upload. A same-day check passes
`--refresh-package valgebra-planning`, since uv caches an index's answers too, and "no such
version" is read against the index itself, and asked again a minute later, before it is
believed:

```bash
curl -sS https://test.pypi.org/simple/valgebra-planning/ \
  -H "Accept: application/vnd.pypi.simple.v1+json" \
  | python3 -c "import json, sys; print(json.load(sys.stdin)['versions'])"
```

## An advisory

A section with `Security` entries has one advisory, published when PyPI serves the fix, as
`SECURITY.md` says: a fix and its advisory go out together. It is a row for each way through,
with what went through and the releases affected.

**A range is what the published releases answer.** Each one is installed from PyPI and asked the
case, beside a control that release handles, so a release without the feature does not read as
one unaffected. A case an earlier advisory covers names that advisory.

**Each sentence is probed before it is published.** The draft is made, read back and corrected,
then published:

```bash
gh api -X POST repos/ppigazzini/valgebra-planning/security-advisories --input advisory.json
gh api repos/ppigazzini/valgebra-planning/security-advisories/$GHSA --jq .description
gh api -X PATCH repos/ppigazzini/valgebra-planning/security-advisories/$GHSA -f state=published
```

`advisory.json` holds `summary`, `description`, `cvss_vector_string`, `cwe_ids` and one of
`vulnerabilities`, the `pip` package with `vulnerable_version_range` and `patched_versions`. It
names no person and no address.

## What this does not cover

- **The push lanes past the newest interpreter on macOS and Windows.** The push runs the suite
  on every interpreter the classifiers name on Linux, with the free-threaded 3.14t and 3.15t,
  and on the newest alone on macOS and Windows; the older interpreters there are read by the
  smoke alone, when a release is dispatched.
- **Free-threaded CPython off Linux, and the package across threads.** The push and the smoke
  run 3.14t and 3.15t on Linux alone, and the suite runs in one thread there: they hold that the
  package imports, plans and verifies with the GIL off, not that one planner or one server
  answers two threads at once. No classifier claims free threading.
- **PyPy.** No job runs it and no classifier claims it.
- **valgebra's other wheels.** Linux on aarch64 and musl, macOS on x86_64 and Windows on arm64
  run no leg here: valgebra's own release smoke installs each of those wheels on its platform and
  runs valgebra's suite on it.
- **A call the window's diff does not reach.** Step 1 reads the changed code alone, on one
  CPython release and with each dependency at one version, so a call no change reaches, or one a
  dependency's own release moves, can read otherwise than in the last release with no reading
  here to name it.
- **The floors between releases.** The smoke's floor legs install them when a release is
  dispatched; the push lanes run the lock's versions, which a lock update can move past them.
- **A published version that is wrong.** It cannot be replaced, only yanked, and the workflow
  refuses a version the index serves. The remedy is the next version, which is why step 4 comes
  before step 5, and step 1 before the bump.
