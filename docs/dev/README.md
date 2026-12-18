# valgebra-planning developer documentation

How the tree is released and written, for a contributor or an agent reading it cold. This set is
not published; [the user guide](../index.md) is the site.

| page | what it holds |
|---|---|
| [Code](code.md) | how the package's modules are cut, what stays whole, and the idioms taken and refused, each with the count or the test refusing it |
| [CI lanes](ci.md) | what each job of `ci.yml` runs, and the mutation lanes: the sweep, its baseline, its rig faults and its test selection |
| [Releasing](releasing.md) | how a version reaches PyPI: the release order, the dispatch, what stands between it and the upload, the settings it rests on, the order, and the checks on what the index serves |
| [Theory](theory.md) | the results the package rests on: each claim, the paper and the place it cites, the items implementing it and the tests holding it |
| [Writing](writing.md) | the rules for every text: pages, comments, docstrings, citations and commit messages |
