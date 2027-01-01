---
description: Plan a library's tasks, critique a program, run one against a live server, or serve the proxy, from the command line.
---

# Using valgebra-planning

How to plan the tasks of a tool library, or check a program written for one, from the command
line. What each answer means is [the method](method.md)'s.

## A library

A library is a directory (`valgebra_planning/library.py` reads it):

| file | holds |
|---|---|
| `tools.json` | a server's `tools/list` result as it answers it, `{"tools": [...]}` beside MCP's own keys, the whole listing and no page of it, each tool its `name`, `inputSchema`, and the `outputSchema` and `annotations` it declares, each hint of MCP's there `true` or `false` and any other key no hint, as the mcp SDK reads a live server's; `"trusted": true` where the server's annotations are trusted, `"assertFormat": true` where `format` is read as an assertion, as valgebra-jsonschema reads it on request, in every contract, task, guard, endorsed set and named set the library holds, `"closedResults": true` where each whole result is read closed, holding no key its schema does not declare, an assumption every link and binding over it names, and `"postconditions": [...]`, each what a call that returned, or with `"when": "acted"` one that acted at all, leaves a later read showing, an assumption every link resting on it names (the method's rules), and `"afterViolation": [...]`, the tools a proxy calls once a result has taken a policy to a bad state, as a robot's stop, each one no policy reads, `"preempts": [...]`, the tools a proxy sends at once, past the order the calls a policy reads hold, as a stop a policy may read, each `"afterViolation"` tool among them, `"settles": {tool: [...]}`, the tools whose calls no answer came for a call to each ends once it answers with a result, as `{"stop": ["walk_to"]}` for a robot whose stop ends its walk, none a read-only tool, or in the list's place an object naming the arguments the two calls agree on, as `{"stop_arm": {"move_arm": ["arm"]}}`, each one both take, and `"nonTextBlocks"`, the blocks other than text a proxy answers beside the checked value, a list of tools whose image and audio pass, as a camera's, or an object mapping a tool to the block types it passes, of `image`, `audio`, `resource` and `resource_link`, an embedded resource's or a link's text reaching an agent only where named, a tool named here that declares no output schema answering those blocks alone, and `"errorTexts": {tool: schema}`, the JSON Schema each tool's error text lies in to reach an agent as the server wrote it, any other answered with a fixed text, `"forwardsElicitation": {tool: {"form": schema, "url": schema}}`, what each tool's server may ask a person through a proxy, the answers a form may ask for, the URLs it may send them to, or both, `"refuses": [...]`, the tools that refuse some arguments their contract admits, whose error a plan and a verification read as an outcome, a retry of one accepted only inside a `try` (the method's rules), and `"refusalTexts": {tool: schema}`, the JSON Schema each of those tools' refusal text lies in, at which a run makes the call no more, and `"mints": {tool: [field, ...]}`, the fields of each tool's result where no two of its calls return one value, each named as a program reads it off the result, as `{"request_access": ["request_id"]}`, an assumption each link resting on it names, a run and a proxy refusing a value returned there twice (the method's rules), and `"idempotencyKeys": {tool: argument}`, the argument of a tool naming the operation a call asks for, for each value of which its server acts once whatever number of times the call is sent, as `{"pay": "order"}`, a required argument of a tool annotated idempotent, the attempts of its `retry` being one call to a policy and a `fresh` rule, an assumption the retry's link names (the method's rules), and `"echoes": {tool: {field: argument}}`, the fields of each tool's result that repeat an argument of the call, each named as a program reads it off the result, as `{"days": {"van": "van"}}`, and a field of a list's items past `[]`, as `"trips[].van"`, a run and a proxy refusing a result that repeats another value (the method's rules), and `"instructions"`, a text a proxy gives an agent on the server in place of the server's own, which it passes on to none |
| `tasks.json` | `{"tasks": [...]}`, each task a `name`, the JSON Schema of each value the agent starts with in `inputs`, the JSON Schema of the `goal`, or `goals`, a list of them in the order the task prefers them, and the rules it is held to: `errors` (any tool may fail), `policies` and `flows` by name, `types`, the file of observed calls its semantic types are mined from; `depth`, the calls and tests a path may take where the task sets its own bound; `stops`, for a tool or an input, the JSON Schema of the whole value a path may stop on there, an outcome the task accepts as an end; `constants`, for each tool, the JSON value the task's intent fixes each of its arguments to, as `{"confirm_with_user": {"action": "grasp"}}`, which the planner writes there and the verifier holds every call to; `fresh`, for each tool, the arguments whose value is read after the last call before them that may act, as `{"grasp": ["distance_m"]}`, none of them one `constants` fixes, since a constant is read at no time; and `reads`, the inputs the value a program returns must be read from, through the calls that returned it, as the run whose events the task asks, which the planner writes into an optional argument where nothing else reads them |
| `policies.json` | `{"policies": [...]}`, each an automaton over calls (`valgebra_planning/policy.py`): `initial`, the `bad` states no path may reach, the `pending` states no path may end in, and the `transitions`, one of `from`, `after_s` and `to` alone a lapse, taken where the state has been held that many seconds, and one of `from`, `event` and `to` an event [the proxy's host reports](code-mode.md#a-stop-no-call-makes); and `reason`, a text saying why the policy holds, which a refusal under it carries |
| `flows.json` | `{"flows": [...]}`, each a flow rule (`valgebra_planning/flows.py`), its `sink` the tool and the argument it guards, `{"tool": "notify", "argument": "email"}`, its `fresh` true or the tools and hints whose calls withdraw what its sources returned, which `check` holds to every tool that may act it leaves out, and its `cleanedBy` the tools whose results are trusted whatever they were handed: any other tool's result carries the sources of its arguments |
| `sets.json` | `{"sets": {name: schema}}`, the JSON Schema of each set a program tests a value against by name, `if c1 in sets.within_reach:`, a name Python does not spell written `sets["within reach"]`; `plan` tests a result against one where that decides a policy's guard, and a proxy lists none |
| a file `types` names | `{"calls": [...]}`, each an observed call: `tool`, `arguments`, `result`, and `"planned": true` where a planned program made it, whose arguments then link nothing; or `{"inputs": {...}}`, the values a run started with, which types each task input it shows; a tool listed without an `outputSchema` gets one shaped from its results there, an assumption every binding resting on it names |

A tool without an `outputSchema` can be called, and nothing it returns can fill another call's
argument: its result is a set no argument is proven to hold. A tool whose name Python does not
spell, as MCP allows a dotted or hyphened one, is called in a program by its alias, each
character outside `[A-Za-z0-9_]` written `_`: `g1.grasp` is `g1_grasp`. A name the program
language or the stubs bind beside the tools, `stop`, `retry`, `ToolError`, `Any`, `Literal`, and
the builtins a stub's hints read, `str`, `int`, `float`, `bool`, `list` and `dict`, takes a trailing
`_`, as a keyword does: a tool named `stop` is called `stop_`. Two tools one alias spells are
refused naming both, by the library, the stubs, the planner and the critic alike. An argument Python does not spell, as `from`, is passed by its name
in a dictionary, `send(**{"from": sender})`. `examples/parcels` is a library holding every file.

A library naming a set and listing a tool named `sets` is refused naming both, since
`sets.near` would be the tool's argument and the library's set.

A library holds its `tools.json`, so a path misspelled is refused. An absent `tasks.json`,
`policies.json` or `flows.json` reads as empty for the commands that hold a program to the rules
its task names, since a task naming a rule the library lacks is refused, and an absent `sets.json`
names no set, so a program testing one is refuted. `proxy` holds a call to
every rule, so its library holds `policies.json` and `flows.json` too, with `{"policies": []}` or
`{"flows": []}` where it has none: one misnamed, moved or not mounted stops the proxy before it
serves a call. A file that is there and unread, as a link to no file, one holding a key twice in
one object, of which JSON readers keep one, one holding `Infinity`, `-Infinity` or `NaN`, which
Python reads and JSON has none of (RFC 8259, §6), one but `tools.json` without its list, and a
file `types` names that is not there are refused naming the file. A number past the float range,
as `1e999`, is JSON, and Python reads it as an infinity: a bound of it admits every finite number,
and a task fixing an argument to one is refused, since no program writes it.

A rule means what its keys say. A key no reader reads, in a file, a task, a policy, a transition or
a flow rule, is refused by name, as a misspelled `only` or `arguments` would leave a rule weaker
than the one written, and so is a rule naming what the library lacks: a transition's tool, a hint
that is none of MCP's and no tool sets, a flow's sink, its argument, or a source that is no tool
and no task's input, each of which reads no call, as a proxy refuses one naming what its server
lists, a policy's `per` no tool it reads takes, a tool named for its calls or its answers that is
none, as a misspelled `"afterViolation"`, a `stops` that is no tool and no input, and two policies, two
flow rules or two tasks of one name, since a task and a proxy know a rule by its name and
`critique --task` a task by its own; `errors`, `trusted`, `assertFormat`, `closedResults`, `only` and
`implicit` are `true` or `false`, a `depth`
is a positive integer, and a transition names a `tool` or a `hint`, one of the two; `per`, an argument's name, gives the policy an instance for each value of it, a list of names one for each tuple of their values, and `null` states that it has one for them all, and `scope`, on a policy or a flow rule, is `"shared"`, every client of a proxy together and the default, or `"principal"`, each principal a token names apart. A file holds the shape the table gives,
each task, state, rule, tool and source, and a sink's tool and argument, named by a string: a list
where an object is read, a
string where a list is, which would read as its letters, or a key lacking that a tool, a policy, a
transition, a flow rule or an observed call is read by, is refused naming the place it first
fails, as valgebra names it, `flows.json: at flows[0]: expected dict, got 'x' [dict_type]`. A file
that is no JSON text is refused naming it, and a task naming a rule the library lacks naming the
rule. A command reading such a library exits 2 naming the key or the place.

## Plan

```bash
uv run valgebra-planning plan examples/parcels --task "return a parcel"
```

prints the program for each task (every task when no `--task` is given; `--task` repeats), whether
it is strong or weak, how many of its links valgebra proves, each link not proven, each value a
weak program's stops leave uncovered, each binding resting on a mined type, and each choice among the
task's inputs that nothing the task is held to makes, on a line starting `alike:`. A stop on the side
of a key test a result's key is missing from names the key and a value of the result without it,
`uncovered at else: c1 lacking 'name', [{'customer_id': 'cus_8jtgev49', 'tier': 'free'}]`, and
the row's `lacks` gives the key. With `--json` it
prints one JSON document, a list holding a row per task. The exit status is 1 when a task gets no
program, and the row says why: the depth bound cut a path short of the goal, and whether a deeper
search finds one is not known, or no path reached it; and each argument no tool returns a value
for, which a task input fills only under a test, or which no value the task holds meets. `--depth` sets the calls and tests a path may take, for every task planned, a
positive integer as a task's `depth` is, and the command exits 2 on any other; a task with a `depth` of its own is planned to it
otherwise, and any other to six. `--expand` ends the search toward each goal once it expanded that many
states, a count that is the same on every machine ([search bounds](method.md#limits)).

## Critique a program written elsewhere

```bash
uv run valgebra-planning critique examples/parcels --task "return a parcel" program.py
```

reads `program.py`, the Python an agent writes against typed tool APIs (`valgebra_planning/critic.py`
states what it reads), verifies every link under the rules the task names, and prints each link not
proven with the value that refutes it and what to change: the test that makes a call safe, the call
a policy needs first, the source a flow rule trusts, the error block a call needs. A binding crossing
two types the task's observed calls tell apart is a note, and decides nothing. The exit status is 0 when the program is
accepted, 1 when it is not, and 2 when the reader refuses its text.

## Stubs for a model

```bash
uv run valgebra-planning stubs examples/parcels
```

prints the library's tools as Python stubs, after a preamble stating the language a program
uses: one function a tool, every argument by name and typed by its kind or the `Literal` of the
values its schema lists, its docstring holding the tool's input and output schemas. The sets a
`sets.json` names come before the tools, each with the test a program writes of it and its JSON
Schema. Hand them to a model to write a program against, then `critique` it; in Python,
`valgebra_planning.codemode.repair` runs that loop with any callable as the model.

## Check a library

```bash
uv run valgebra-planning check examples/parcels
```

lists every specification in the library that holds vacuously, as
[the method](method.md#specifications-that-hold-vacuously) defines them: a goal no value or
every value meets, a named set likewise or one no test parts, a policy transition that never fires, as
one from a state entered only past a guard no record meets, a policy that can never be violated, a pending state no program can leave, a flow rule that lets nothing or everything through, a result the closed reading empties, a
postcondition that covers no read or narrows none, a rule no task is held to. A finding valgebra
leaves undecided is marked so. The exit status is 1 when it finds one. After them, each line
starting `note:` names a contract wider than its keywords suggest
([the method](method.md#specifications-that-hold-vacuously)), which the exit status does not
read, among them each place in a result that may hold any string, or any text on the lines
around one of its strings, as a `pattern` with no anchor lets it, read wherever the output
schema puts a value, required or not, at any depth, in an item or under a key no property names,
and named by its path, each name as a program writes it, `["a.b"]` for a name holding a dot,
`[]` for an item and `*` for an unnamed key, each number an argument holds with no bound on a side, at
any depth too, each name a schema requires that nothing beside it describes, the tools whose results
hold any text under a key no schema names, or that declare no output schema, each on one line, each lapse that leaves a
pending state for one that is not, an obligation ended by the time, and each policy with no
`per` two of whose tools take an argument of one name, which reads a call on one value of it as
a call on any other: `"per": null` states that reading, and `"per"` the argument the other, each second argument that a call a
policy refuses and one that admits it both take, which `"per"` listing both holds the rule per, and
the arguments of one tool that take the same two inputs of a task, as two dates, with no flow rule of
the task saying which each is given ([recipe](recipes.md#two-dates-of-one-period)), and
each task's input that a test of it for an argument leaves inside the goal, where a program may
answer with it ([recipe](recipes.md#an-answer-held-to-the-tool-that-made-it)). With
`--server`
([A live server](#a-live-server)) the notes end with each way the server's listing parts from
`tools.json`: a tool one of them lists alone, other words or annotations, a place in a schema the two
give other words, as a speed "in cm/s" for one "in m/s", a call the server
admits and the library refuses, or a result it may return outside the library's output, which a
proxy given the library refuses, and a call the library admits that the server may refuse, each
with a value showing it where one is found. With `--json` each entry carries its `kind`,
`vacuous`, `wide` or `drift`.

## Compare two privilege policies

```bash
uv run valgebra-planning privileges old.json new.json
```

reads two privilege policies written as Progent's code writes them, `{"tool": [[priority,
effect, condition, fallback], ...]}` (Shi et al. 2025, whose paper names the same four fields
in an object), and prints for each tool the new one names whether it narrows the old one,
expands it, with a call it newly allows for each argument it widens, or is left undecided; an expansion
no call was found for says so. The exit status is 0 only when
every tool narrows, and 2 where a policy is refused, as one holding a pattern
valgebra-jsonschema does not read, naming it. Under them it notes each call the new policy allows that its author likely
does not mean: a value an allowing rule's pattern matches only in part, a string restriction
being matched from its start alone, so `kitchen|hall` allows `kitchenx`; and, with
`--library LIBRARY`, a call leaving out an argument an allowing rule restricts, which the
library's tool takes without it, as a condition reads only the arguments a call passes. A note
changes no exit status, and with `--json` each tool's entry carries its `notes`. A narrowing
holds where each pattern is read in ECMA-262's dialect and in Python's, which Progent's runtime
reads: an expansion only Python's shows names that dialect, `python` in `--json`, and a pattern
holding `\d`, `\w`, `\s`, `\b`, or a `$` something may follow, leaves a narrowing undecided and is
named, under `unread` in `--json` ([a privilege policy update](recipes.md#a-privilege-policy-update)). In Python,
`valgebra_planning.privilege.as_policy` turns a policy into one the planner, the verifier and
the runner hold a program to.

## A live server

With the `mcp` extra (`uv sync --extra mcp`, or `pip install "valgebra-planning[mcp]"`), `--server`
reads the tools from a live MCP server instead of `tools.json`: a URL connects over Streamable
HTTP, anything else is a command starting a server over stdio. The command is split as a POSIX
shell splits it, on Windows as well: a backslash escapes the character after it, so a path
holding one, or a space, goes in single quotes, as `shlex.quote` writes it.

A command is started with the few variables the mcp client passes on, `PATH` and `HOME` among them,
and no other of the shell's. `--server-env NAME` passes one on and `--server-env NAME=VALUE` sets
one, each repeatable: a ROS 2 server started without `ROS_DOMAIN_ID` joins domain 0, another robot's
perhaps, and tells no one. A URL is asked with the bearer token the variable `--server-token-env`
names holds, since every user of a host reads its command lines. The token goes over HTTPS, or to
this host. A variable named and not set stops the command before it asks the server. Each command
that takes `--server` takes both.

A server that is not there, refuses the client, or lists what the library's rules cannot hold is told
in one line, `--server no-such-robot: [Errno 2] No such file or directory: 'no-such-robot'`, and the
command exits 2, as it does for a file it cannot read. The line names the command's first word or the
URL without its user and query, since what follows may be a secret. A server has 60 seconds to open and
60 for each page of its listing. `--timeout` sets the seconds of each answer.

```bash
uv run valgebra-planning proxy --server "ros2 run arm mcp_server" --server-env ROS_DOMAIN_ID
uv run valgebra-planning proxy --server https://robot.example/mcp --server-token-env ROBOT_TOKEN
```

```bash
uv run valgebra-planning plan examples/parcels --task "return a parcel" \
  --server "uv run python tests/parcel_server.py"
uv run valgebra-planning run examples/parcels --task "settle a parcel" \
  --inputs '{"tracking": "AB123456789IT"}' --server "uv run python tests/parcel_server.py"
```

Each command that reads a server's tools names, on the standard error, each way they part from those
`tools.json` lists, as `check --server` notes it: a plan a person read over the library's bound may be
another over the server's. A library that lists no tool is compared with none. A character no screen
prints, in a name or a text of the server's, is printed as its escape.

`run` plans the task over the server's tools and runs the program against the server
(`valgebra_planning/servers.py`): each call is a `tools/call`, its `structuredContent` the value it
returns, an `isError` result, a protocol error or a request for input a tool error, and the run
fails closed on any argument record, policy step or result outside its contract. A call whose
arguments hold a number Python reads as an infinity, as `1e999`, is not sent, since the SDK writes
it as `null` and the server would read another call: the run ends refusing its arguments, naming
where. A result holding one is refused too, as a proxy refuses it, and so are such `--inputs`, before
the server is started. It prints how the
run ended, each obligation a policy may hold open there, the text of an error no block handled where it
lies in the set `"errorTexts"` names for
the tool, as a proxy passes one on, and the cause of a break (the server, an assumption, or the
program), and exits 1 unless it returned a value with no break. Ctrl-C, or SIGTERM where the system has
it, cancels the run: the command prints the same, `canceled at place: a grasp is released may hold
holding`, and exits 130 or 143. A second signal ends the process at once. With `--timeout`, `run` and `proxy`
give each call that many seconds to be answered, after which it fails as a tool error, one no
result answered, so each policy of a run holds every state the call may have reached, and each of a
proxy holds it as one that may act at any later time; with none, a call waits for its answer. A call a policy reads holds the proxy's gate until it is answered or fails, so the
timeout bounds how long it keeps the next such call waiting. With `--max-timeout` too, each report of
progress the server makes begins the `--timeout` again, up to that many seconds in all: `--timeout 10
--max-timeout 600` waits ten minutes for a walk that reports, and ten seconds for a server gone
silent (MCP 2026-07-28, cancellation, Timeouts). A report counts where its number is greater than the
last. A server may also answer a long walk at once, with its state alone, and have the call sent again
until the walk is done (MCP 2026-07-28, the multi round-trip pattern). `--max-timeout` bounds such rounds
by time, counted from the first, and a person's time to answer a question is not counted. Without it
they end after the ten the mcp client makes, about two seconds of a server that answers at once. A call whose server was not reached, or that took no token the command holds, was not sent, so
it is held as one that answered with an error, and one whose connection closed after it was sent as
one no answer came for. No call is sent again, and the next one opens another connection. `--depth` and
`--expand` bound the search of the planned program, as for `plan`. A canceled run sends no call after the cancel, and `--json` holds what it left pending under
`pending`. `tests/parcel_server.py` serves the example's
tools over stdio.

## A proxy in front of a server

```bash
uv run valgebra-planning proxy --server "uv run python tests/parcel_server.py" --library examples/parcels
```

serves an MCP server over stdio, in front of `--server`, that lists its tools and answers a call
only after holding it to the tool's contract, to every policy and flow rule the library defines,
and, the call made, its result to the output schema (`valgebra_planning/proxy.py`). The tools and
contracts are the library's, as every plan and check of it read them: each tool `tools.json` and
the server both list is listed with the library's schemas, title, description and annotations,
and one either lists alone is not served, so a server changing a tool after its library was
read, a rug pull (Shaikh and Montaruli 2026, §7.3), moves no set a plan was proven on and no
word the agent reads. The rest of a server's entry, its icons and its `_meta`, is listed to none. Each way the server's listing parts from the library is a warning when the
proxy starts, as `check --server` notes it. Each line `check` prints on a policy or a flow rule of
the library is printed as the proxy starts too, to the standard error: a rule no call can break, as
one on a hint no tool sets, refuses nothing, and no agent would hear of it. The proxy serves all the
same.

The proxy names its rules by a digest, 16 hexadecimal digits of the SHA-256 of the library's `tools.json`,
`policies.json`, `flows.json` and `sets.json`, and of each file of observed calls a task names. It prints
`rules` and the digest as it starts, and its client reads the digest in its version, past a `+`.
`check` prints the same line, so an operator who edited a library sees which proxies still hold the rules
they were started with. A file laid out anew keeps its digest.

A call that ends in anything but its result, or a question to a person, is a line on the standard error,
`send_mail refused: policy nothing is sent after a read`. It holds the tool, the rule and the place in it,
and no value of the call ([the outcomes](code-mode.md#a-record-of-each-call)).

A proxy ends with its client. Ctrl-C and SIGTERM end it too, with 130 and 143: it cancels each call it
has out, so its server hears MCP's cancel, and closes at once, waiting for no line of its client. A
second signal ends the process there. A robot does what its server does on a cancel, so a server whose
walk must not go on stops it there. The proxy ends with its server as well, with 1 and a line that says
so: where the process it started ends, or where a server at a URL forgets the session, as one of a
protocol before 2026-07-28 does as it starts again. Each policy's state ends with the proxy. A server at
a URL that is only out of reach ends nothing, and the next call is sent over another connection.

Without `--library` the proxy lists the server's
tools as they are and holds their published schemas. A broken check answers the call with a tool error naming it, and
the call never reaches the server, or its result the agent. The server's tools are read as the
library reads its own listing, with its `assertFormat` and `closedResults`, each tool apart: one
valgebra does not read, as one whose schema names a document the listing does not hold, is left
out of the proxy's listing and named in a warning with the reason, and a call to it is refused as
one to no tool the proxy holds. So is a tool whose schema, the server's or the library's, holds a
number past the float range, as `"maximum": 1e999`: Python reads it as an infinity, which the SDK
writes as `null`, so the client would read `"maximum": null`, no schema; the warning names where,
as a JSON pointer, `walk is left out: its input schema holds a number the wire writes as null, at
/properties/speed/maximum`. The error names the
path of the value's first three failures, at most, each with the JSON Schema keyword that
refuses the value there, as `run_id: pattern`, or valgebra's code where no keyword is found, each
line once, and never the value. A bound, a type, a format, a `const` and an `enum` follow their keyword
where they take 80 characters or fewer, `days: maximum 31`, `status: enum ["open", "paid"]`, so an agent
mends its call without the listing. They are the tool's own, which the proxy lists, and a refusal under
a policy or a flow rule names no value the rule admits. A path writes each name as a program writes it, quoted where it
is no identifier, as python-jsonschema writes one: `["a.b"]`, `[""]` and `["*"]` are three
names, `a.b` two. A key the tool's schemas do not declare is a bare `*`, apart from every name,
so no part of a refused result reaches the agent through the error. `contracts.failed` gives
each failure apart, its path, a withheld key there None, its keyword, the keyword's location,
valgebra's code and the keyword's own value, for a caller writing its own.
A policy's lapses are read at each call by a clock that counts the time the host is suspended,
where the platform has one, so a yes held for two minutes admits no call after them, a lid closed
over them included, and a proxy started again holds none of it.
This command's proxy reports no event, and warns of each a policy reads: a host that has one to
report [serves the proxy itself](code-mode.md#a-stop-no-call-makes).
A refusal under a policy or a flow rule gives its `reason`, the author's words in `policies.json`
or `flows.json`. A policy's then names the calls that admit the refused one, by the arguments and
the test of the result a program writes: `from seated, set_posture(posture='stand') with status
'done' leads to standing`. Where none admits it at once, it names those the fewest steps short of
one that does, and where no call ever does, as for a shipment of an order once canceled, it names
none: an agent may take a call named in a denial as another route to what was denied (Lian et al.
2026). For the same reason a proxy that offers each caller tools of its own (`offers`) writes `a tool
you are not offered` for any other a refusal would name. The refused tool is named only by other arguments than the refused ones, as
`arm(action='release') leads to free` where a gesture is refused while the arm holds a pose, and
only where they lead to a state that admits the refused call. Write in a `reason` why the rule
holds, and no other tool that reaches what it refuses: the calls that lead on are named from the
policy, and a tool named beside them is a route no transition holds.
With `--spell-out`, each tool is listed with its input schema spelled out for a model's chat
template, which may drop a `const` or a `pattern`: each `const` is written as its value's
`type`, a one-value `enum` and a `description`, `{"type": "string", "enum": ["delivered"],
"description": "always \"delivered\""}`, and each `pattern` is named in the `description`, an
upstream description kept before it. A tool is listed so only where valgebra proves the
arguments the spelling admits equal, both ways, to the published ones; any other is listed as
published, and a warning names it. The gate holds every call to the published schemas.
The client the command builds checks no result against the schema its server lists: the proxy holds
each to its contract, in time linear in its text, and the server's own pattern, as `^(a+)+$`, could
keep a backtracking engine at a label for hours, no stop sent meanwhile. A result with no
structured content where the tool declares an output schema is refused, and one a caller's own client
refuses is refused naming the tool alone, since that client's message holds the value.
A client that asks for a call's progress is told its numbers, as the server reports them, and never
the server's message, text no contract bounds. The SDK reads `1e999` as
an infinity, which a schema's `number` holds, and writes it as `null`, so a call whose arguments
hold one never reaches the server, a result holding one is refused as one the gate does not read,
and a person's answer holding one is refused: `move refuses its arguments (speed: a number its
server reads as null)`.
A refused call leaves every policy
where it was, and a call the server answers with an error leaves each in the states before and
after it, since the call may have acted or not. A call answered whose outcome the gate does not
read, its result refused or a fault of the gate itself met as it reads it, such as no memory left,
leaves each in every state it may have reached, a transition reading its result taken possibly. One no
answer came for, timed out, canceled or ended by an exception the client raises, may still act, so
each policy holds from then on every state it may reach, until a call to a tool `"settles"` maps to
it, sent since, with the value of each argument named there, answers with a result; a later call it
leads to refuse says `a call to walk_to no answer came for may act yet: stop ends it`. Either is answered with a fixed text naming
the tool, or a cancel raised again, once the policies hold those states. A transition reading the result steps when the
result arrives; once a result takes a policy to a bad state, the call having been made, every
later call is refused but one to a tool `tools.json` names under `"afterViolation"`, which no
policy may read. A flow rule reads provenance from values: an argument that is or holds a value a
source tool returned is taken as that tool's, an assumption, and so is what another tool returns to a
call handed one. Under `only` an argument equal to no value its sources returned, and to no list of
them, is refused, and so is a value from a task input, since a proxy sees no
task. A rule holds 65,536 values as they are, for each principal under `"scope": "principal"`. An
`only` rule refuses an older one, and any other still refuses it, and one value in 2,300 no source
returned once a million are dropped. A call the server answers by asking for input is answered with a tool error, but for a
tool `tools.json` maps under `"forwardsElicitation"` to what its server may ask a person:
`{"confirm_with_user": {"form": {"type": "object", "properties": {"confirmed": {"type":
"boolean"}}, "required": ["confirmed"]}}}` forwards a form only where valgebra proves every answer
it admits inside `form`, both read closed, since a form asks only the fields it names, and
`{"url": {...}}` a URL only where it lies in `url`, each with its `format` asserted. A form asking
for an auth key, beside the yes or in its place, is answered with a tool error and never reaches
the person. A forwarded request's message opens with `The server behind this proxy asks, through
confirm_with_user: `, since the person's client names the proxy as the server asking. Its state
is sealed by the mcp SDK's request-state boundary, bound to the call and the principal its token
names, and the answers that resume it reach the server only inside the schema each form asked
under, read closed, its `format` asserted, a decline or a cancel carrying no content, the rounds one call to each policy, out until its result. A server asks only a client that declares it can be asked
(MCP 2026-07-28, Basic), so each call to such a tool declares the modes, form or URL, that the
library names and the agent's client declares, and a request of a mode that client leaves out is
answered with error `-32021`, naming it. No one is asked through a client or a server of an older
protocol, whose results hold no request. An agent connects to the proxy as to any stdio server, and
no agent changes. One whose client speaks a revision before 2026-07-28 reads each tool's result as an
object, as that revision has it: a tool whose output schema does not say `"type": "object"` at its root,
one that returns a list among them, is listed with that schema at a property `result`, and its value is
answered there, as the mcp SDK's own server does. The text it is answered with is the value alone.

The command serves over stdio alone. The proxy `read_proxy` returns is a server of the mcp SDK, whose
own app serves it over HTTP to clients holding a token ([the proxy over
HTTP](code-mode.md#the-proxy-over-http)).

## Limits

- The proxy holds the calls made through it. A server that answers whoever reaches its port is
  called past it, so a robot's server listens where the proxy alone reaches it, over stdio or on
  this host, or takes a token the proxy alone holds.
- With `--server`, the tasks, policies, flow rules and observed calls are still the library's files,
  and so are `trusted`, `assertFormat` and `closedResults`: the server's tools are read with them.
  For `plan` and `run`, a `tools.json` holding those alone needs no listing. `proxy` reads its
  library before it starts the server, so its `tools.json` lists each tool a policy, a flow rule or
  another key of the file names, and one that does not stops it at the start.
