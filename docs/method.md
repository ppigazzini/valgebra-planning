---
description: Contracts, the cells, the planner, the verifier, the rules a program is held to, the critic, and the limits.
---

# Method

What each part holds a program to, in full: the contracts a program is read against, the
verifier, the cells and the planner, the rules beside the types, the critic, a run, and the
limits. [How it works](how-it-works.md) covers the same ground in brief, with a diagram for
each step.

## Contracts as slots

An agent fills each argument of a call from a value it holds, so a tool is read as slots
(`valgebra_planning/contracts.py`): one per name its MCP `inputSchema` lists, and one per field
its `outputSchema` guarantees, nested to three levels, beside the whole result. A root of
`type`, `properties`, `required` and `additionalProperties` alone, beside annotations and
definitions, is plain, and lists each name itself, a required name no property declares in the
set `additionalProperties` gives it (JSON Schema 2020-12 Core, §10.3.2.3). Any other root is read through
valgebra-jsonschema's `Compiler.properties`: each key a branch of the root names, through a
`$ref` beside `type: "object"`, an `allOf`, a `oneOf` or a dependency, in the set every branch
gives it there, so a branch narrowing a key the root declares narrows the argument, and a root
valgebra proves no object meets lists none, its tool taking no call. An argument is required
where every record the root admits holds it, as each branch of a `oneOf` may require a name the
root leaves optional. A root that does not state `type: "object"` itself, a bare `$ref` or
`type: ["object"]`, is refused, as the MCP SDK client refuses a listing holding one (MCP
2026-07-28, `Tool.inputSchema`). valgebra-jsonschema compiles each slot against the tool's own
schema as root, and an older draft reads as it means, the one a resource inside the schema declares among them (JSON
Schema 2020-12 Core, §9.3.2). A slot past valgebra's limit on a set's
nodes, as a definition used at thousands of places is when each use is a copy, is read as the
companion reads a whole document past it (`compile_with_fallbacks`): the same set, held as a
predicate, so a link into it reads refuted where the value is of another kind and undecided
otherwise. A call names a tool by its name alone, so a library listing two tools of one name is
refused naming it, and a server's listing that does is read without the name, with a warning.
The walk listing the slots reads
`properties`, `required` and `items` itself, of every object holding of every value: the schema
and what its `allOf` and its `$ref` apply in place, each reference resolved against the base of
the object holding it. A field one of them declares and one requires is a slot, in the meet of
every declaration of it, and so is an item. So is a field every branch of a union among them
requires, an `anyOf`'s, a `oneOf`'s, or the `then` and the `else` of an `if` holding both, in the
union of the sets the branches give it: every value meets a branch, so every value carries the
field (Castagna 2023, §4.2). A slot the walk yields is kept only where valgebra proves the whole
schema's set inside it; a field it reads otherwise takes any value, and so does
an item of an array it reads otherwise or not at all, a question on the item then asked of the
array. The verifier reads any field below a value the program holds, at any depth, where
valgebra proves every value held there an object holding its key (Castagna 2023): the record's
schema requires it, or a test showing the key, `if "note" in c1.parcel:`, narrows the record to
the values holding it, or the schema of the record's root requires it, as an `allOf` may of a
key its object leaves optional. The field read lies in what its record's schema declares for
the key, an upper bound of its values. A field valgebra proves some value lacks, with no test
narrowing a field on the way, reads refuted, and one whose presence valgebra leaves undecided
reads undecided. A task holds the slots of each value the agent
starts with, read as a result's are, a field kept only where valgebra proves every value of the
input carrying it inside its slot, and the set its goal is; inputs written as one schema are
read as a tool's arguments are, a root that is a bare `$ref` or `type: ["object"]` among them,
each name every record holds an input. A value's
source is read by its name, as a flow rule names its sources by input or by tool alike, an
input in either form, so a task names no input as a tool: `verify`, `critique`, `plan`, `run` and `read_library` raise `ValueError` on one.
A program holds an input by its name, so `read_task` raises `ValueError` on an input it holds
whose name no program spells: a keyword, as `class`; no identifier, as `a-b`; `__debug__`,
which Python reads as its constant; or a name Python reads in another NFKC form, as `ﬁx`,
which it reads as `fix` (The Python Language Reference, 3.15, §2.3.4). Nor does it hold an
input named as a name of the program's language, `stop`, `retry` or `ToolError`, which a program
has no other spelling of: Python would call the input's value, or test an error against it, where
the program writes the language's own. An input the task does not require is held by no program,
and is read whatever its name.

A library with `"closedResults": true` in its `tools.json` reads each whole result closed at its
root, through the companion's `closed`: an output schema writing no `additionalProperties` is
an open record, which takes any value at a key no field names, so a detection's result meets a
distance argument wherever a detection may carry a distance's keys. Read closed, a result holds
no key no keyword of its schema evaluates, a key an `allOf` or a `$ref` declares included, and
a nested record stays as written. It is an assumption about the server, which MCP holds only to
the published, open set: each link and binding over such a result names it, a result inside the
declared set and outside the closed one is blamed on it, a result it empties is vacuous, and a
result the companion cannot close is refused naming its tool.

Where the input schema relates its arguments, through `oneOf`, `dependentRequired` or any
keyword beside `type`, `properties`, `required` and `additionalProperties`, a call is accepted
only once the whole argument record is proven inside the input set, each argument under its
name as written, a trailing `?` included. The record is asked as the product of its arguments'
sets, which holds every record the call can make, so a proof stands. Two arguments read from
one value may move together, so the product refutes only where each argument is a constant or
a whole result or input, no two the same, with no field of it tested on the way; otherwise a
record refutes only where valgebra proves the values the program holds carry it jointly, and
the link is undecided where none does.

## The verifier

A program is calls, then one ending: a return, a stop, or a branch on whether a value lies in a
tool's argument, in a set the library names or in listed constants, or holds a key
(`valgebra_planning/program.py`), each
test also written negated, `not in` or `!=`; Python reads `not` before a test as the negated
test, so `not v in (...)` is `v not in (...)`. A call binds each
argument to a value the program holds or to a JSON constant written into it, and a test lists
JSON constants, each the literal `render` writes, `-1` and `[1, 2]` among them. Its text reads as
Python. The planner names each call's result `c` and a number, numbered past every input the task
holds and every tool named so, as `c2` after an input `c1`: no result rebinds an input a later
call reads, or a tool the program calls.

A library names a set in `sets.json` for a condition no tool's argument states, as a pose at most
5 m away and inside a fence, `if c1 in sets.within_reach:`. The name denotes the set its JSON
Schema does, so a test of it is read and run as the test of an argument of that schema is. The
set and a policy's guard are two texts, and nothing takes one for the other: valgebra is asked
whether the side the test holds on lies inside the guard, so a set wider than the guard leaves the
policy refuted. A test of a name the library does not give is refuted. The planner tests a result, or
a field of it, against a named set where the test decides a policy's guard listing no members: valgebra
proves the results on one side all inside the guard, or all outside it. It tries the test deciding
the widest side first, and goes on from the side the policy allows, so a set of what a guard leaves
serves as the guard's own does. It tests a value into the set a flow rule endorses by a named set too.

The verifier (`valgebra_planning/verify.py`) walks a program with the set each value lies in,
narrowed by intersection or complement at every branch, and asks valgebra each inclusion the
program rests on: a value inside the argument it fills, the record where the arguments are
related, the returned value inside the goal, and the value a return or a stop names one the
program holds there, a field the result may lack refuted at either. A stop under a test that left a
value the program holds no member, valgebra proving its narrowed set empty, is reached on no
execution and leaves nothing uncovered: a key test on a key the result requires, or a test of the
one member a field lists, has no `else` a run takes, since the runner refuses a result outside its
output set before any test reads it. A side only two tests empty together, each on its own
field, keeps its stop. Each link reads proven, refuted or undecided, and a
refuted or undecided one carries a value outside the inclusion where the examples given, the
constants a test on the way narrowed the value to, or the values drawn from its own schema hold
one, shrunk before it is shown, shorter and then nearer zero, while it stays a value the
program may hold and outside the inclusion. A concrete
member is a proof, so such a value refutes an undecided link. A range of at most 1024 integers is
asked by its numbers where none is found so: valgebra's integers hold each instance of a subclass
of `int`, which no JSON text writes, and such an instance lies between 1 and 3 and equals none of
them. So the integers from 1 to 3 lie in a list of the three, and the `else` of a test of all three is
taken by no run. A field's declared schema may admit more than its record allows, as
where an `allOf` narrows it, so a link on a field its declared set does not prove is asked of
the value the field belongs to: whether the field lies inside on every such value carrying it.
That value is asked in its belief, its own set met with each field of it a test on the way
narrowed, so its answer is exact both ways, and a value drawn for the field is reported only
where a value of that belief carries it there. One is looked for before valgebra is asked the
whole belief: a value built of the contract's fields, holding the one drawn and a member of
each tested field's set carrying each field tested below it inside its own, shows it where
valgebra holds it in the value's own set, and a value the tests on the field refuse is carried
by none. A loop's item and the value its array is read from are one value read in two beliefs,
and a test on the item narrows nothing of the value: where a test narrowed an item read from
it, at any depth, a link on the value is proven as before and is otherwise undecided, and so
is a record reading both. A constant's link is decided by membership
alone, the constant being its own counterexample where it lies outside. The verifier reads
neither the cells nor the search.

A loop, `for item in ref:` over an array, is walked once for an arbitrary item of the array's
item set, the item and its fields read as a result's are, a test showing a key included. The
item's name holds the item alone, never a field of a value the program held under that name
before. The item set is what the array declares in `items`, which another keyword of the array
may narrow, so a question it leaves open is asked of the value holding the array: whether every
item the body's tests admit carries the field, or lies inside. Where the walk reads no single
`items`, as under `prefixItems`, an `allOf` or a `$ref` beside another keyword, the item set is
every value, and each question is asked of the array so; the loop's body and every step after it
are walked either way. An item and the value holding its array are one value: a test on
either narrows both, the holder holding at some position of the array an item of the item's
belief, read whole, so two tests on one item, `in (1, 2)` then `in (2, 3)`, leave a holder of a
2, which `[1, 3]` is not. A value refutes a link on an item, or on its holder, only where it is
shown a value the program may hold: a value made from the innermost item out, each level's
array holding one made below beside its own items, and checked by membership, or one valgebra
proves the belief holds.
No value crosses iterations: Python scopes no name to an iteration, so the reader refuses a loop
whose item, or a name its body binds, is read past the iteration binding it, by the body before
it binds the name again or by what follows the loop, and the one walk holds for every item. An effect does: a
call that answered with an error, its handler running out, may have acted before the next
iteration's calls, as the errors rule below reads, and a body holding an error block is walked
once more, silently, for the attempts an iteration leaves. A `return` in the
body ends the program at the first item reaching it: the array is finite, so the iterations are
acyclic, and each return is a terminal state its link proves in the goal, a strong solution's
structure (Cimatti et al. 2003) with no fairness assumed. The block after the loop runs where no
iteration returned or stopped, so it runs under every test such a path made, and a policy's
obligation at a return in the body is read in the states any number of iterations may leave. A
loop is a test on whether its array holds an item: the block after it is walked from the states
before the loop where the array may be empty, and from the states once the body ran where it
may hold one, each ending in its own links, so an act the body surely takes is refuted on the
side holding an item rather than undecided over both; a side the array's set rules out, as the
empty one under `minItems: 1`, is not walked. Each side narrows the array to what it says of it, as
a test's side narrows the value tested, so a second loop on the array, after the first or inside its
body, takes the side the first one took: a program approving each door in one loop and opening each
in the next opens none on an empty array, and no path holds a door opened and none approved.

What each iteration tested holds after the loop too. The block after it runs only where every
iteration took a path of the body that ends no run, so every item of the array lies in what one of
those paths leaves the item in: past a loop returning at the first item outside a set, a second loop
on the array reads items of the set alone. A value held before the loop lies in what one of those
paths leaves it in where the array holds an item, and is read so on that side; on the empty side no
iteration tested it. A path whose tests leave a value no member ends no iteration. Past a loop none
of whose iterations goes on, the array holds no item, so the body of a second loop on it is on no
path: it has no link, and a return in it is unreached.

A loop over `range(10)` reads an array the program writes, the numbers from 0 to 9 in their order. Its
item is any of them, and no two iterations hold one. The body runs as often as the count says, so a
policy is stepped through each iteration and not to a fixpoint: what follows the loop holds the states
the last one left, and a policy that allows three calls is kept by a loop of three. The states are
finite, so the walk stops where an iteration starts from states an earlier one started from, and a
loop of 1,000 costs what a short one does. The count is read from no value, so under an `implicit` rule
the loop is a test of none.

Each value's set is read apart, so what ties two arrays is read of neither: an outer item tested in
a loop on a second array was tested only where that array held an item, and a link past both may be
refuted on arrays no run reaches it with. Nor is an item's place read: two loops on one array both
start at its first item, and the walk reads an item of each.

## The cells

Every slot, input and goal is a predicate on JSON values, and the cells are their minterms
within each of the seven kinds of JSON value (`valgebra_planning/cells.py`): predicate
abstraction (Graf and Saidi 1997) over the minterms of an effective Boolean algebra (D'Antoni
and Veanes 2017). Each predicate is exactly a union of cells, so an inclusion between cells
implies the inclusion between predicates.

A part of a cell is dropped only where valgebra proves it empty, inhabited where a concrete value
lies in it or valgebra refutes its emptiness, and kept as undecided otherwise: an undecided cell
can cost a program, never admit a wrong one. A part is asked first as the meet its cell holds
with the new predicate or its complement. Where valgebra leaves that open, the part is asked as
an inclusion: the values of its kind that every predicate it is inside holds lie in the union of
the predicates it is outside exactly where the part is empty (Frisch et al. 2008). A predicate
that shares no value with one the part is inside is left out of the union. No object lies outside
both `{"required": ["title"]}` and `{"properties": {"title": {"type": "string"}}}`, which
valgebra proves as an inclusion and leaves open as a meet. Some parts it decides only as the
meet, which holds no predicate but those the cell was cut by. Schemas valgebra compiles to one
validator, a description or a default apart, are one predicate, since equal validators denote one
set. Relations between two predicates settle most cuts, each read once: a candidate value refutes
one, and valgebra is asked where none does. The concrete values are the edges of common bounds,
every listed value, a string one character past each bound a schema sets on a string's length,
and draws from each schema. The long string lies where no draw goes: a name of any length meets a
subject of at most 200 characters, and the names longer than every subject and no email are a
cell valgebra leaves undecided where no value shows it inhabited. A part inside a range of integers
that none of these values lies in is asked by the range's numbers, as a link is. An open record meets another
where a value carries both their keys, which no draw from one schema does, so a part that holds
none of these values is given one: a record drawn from each predicate it lies inside, all merged,
or an array of one such record, where the part holds it. The predicates are cut in the order of
their names: which meets valgebra leaves undecided depends on the order the cut splits by and
draws in, so a fixed order makes a library's cells the same however it lists its tools.

Before any cell is cut, the planner keeps only the tools a program can reach the goal through:
callable, every required argument meeting a value the agent may hold, and mattering, a result
meeting the goal or an argument of a tool that matters (SyPet, Feng et al. 2017). A value no
argument and no goal can hold is left out, with its reference.

## The planner

A state maps each value the agent holds to its cells (`valgebra_planning/_search.py`). A call is
enabled when each required argument has a value whose cells lie inside the argument's. An optional
argument is written where the task fixes it, its constant alone filling it, and where an input the
task requires read, and no call has read yet, fills it: an argument whose set holds the input's
before one whose set only meets it, and of those holding it the narrowest, so a run's id fills
`run_id` and not a `username` any string fills, whatever order the tool lists them in. Two arguments
holding it alike, a `username` and a `branch` of one set, are a choice no set makes: the first
listed is written and the plan names the choice in `alike`. That argument then takes any value the
program holds that fills it, as a required one does. Any other optional argument is left to the
tool's default, so a call whose optional argument must take a value a result holds, a search by the
user a run names, is a program written elsewhere and checked like any other. A guarded call branches
on a value that only overlaps an argument, calls the tool on the narrowed value in one branch and
goes on in the other; a second overlapping argument is guarded inside it. A field of a call's result
that meets the goal without lying inside it is tested on the members its schema lists, in an `enum`
or a `const`, or by a type of `null` or `boolean`, and through a `$ref`. Where the schema lists them
all, the test names those the goal holds, `if c1.status in ('spoken',):`. Where it lists some beside
a set the goal holds whole, as an identifier a tool returns or a `null`, the test names those the
goal does not hold, `if c1.order not in (None,):`. The branch the goal holds returns the field, and
the other takes a strong program from there or stops. A goal written as a record, as `{"properties":
{"status": {"const": "arrived"}}, "required": ["status"]}`, is met by part of a result: each field of
the result that lists members is tested on those the goal holds it with, and the program
returns the whole, `return c1`, past the tests. It does where valgebra proves that every result past
them lies in the goal, so a goal asking two fields to agree, one reading a field of free text or one
with `additionalProperties: false` beside an open result is reached by no such test, and the reason
names the whole result. A weak search writes that test before
searching past the call. It reads a field a record may lack under a test of its key, on the result
or on any record inside it: past `if "parcel" in c1:` the program holds `c1.parcel` and each field
every parcel carries, and reads another a parcel may lack under a second test. The other side takes
a strong program from there, or tests another key the record may hold toward the goal or a later
one, `else: if "b" in c1:`, or stops on the record, and the plan names the key it lacks, on an example
lacking each key tested on the way. Of three keys a `oneOf` requires one of, the side lacking two
reads the third, and the program is strong. A record
written beside a `null`, as `{"anyOf": [{"$ref": "#/$defs/Parcel"}, {"type": "null"}]}` or
`"type": ["object", "null"]`, is tested on the null, `if c1.parcel not in (None,):`, and past it the
program holds each field every parcel carries and passes `c1.parcel` where a parcel is asked; the
other side stops on `c1.parcel`, uncovered at `None`, or passes it where a `null` is asked, and a
strong search writes the test there. A `false` or an empty list standing for no record is tested so,
an object the schema lists stays on the record's side, a record beside a string is tested on no
member, and past a test of one beside a second record no field is read. A key
valgebra proves no value carries, as one a `not` requires, is tested on no path. A field a test
opens fills an argument as one guaranteed does, `c2 = approve_freight(parcel_id=c1.parcel.id)`,
searched for where no program reads one into the goal, and where valgebra proves that no value
carries two keys at once, as a `oneOf` requiring one or the other, no path tests both. The side
lacking a key holds what the schema says of the others there: where valgebra proves that every value
lacking `mail` carries `phone`, as an `anyOf` requiring one or the other, that side reads
`c1.phone`, and a strong search writes `if "mail" in c1:` where no program is strong without it. A
result's own keys are read through each branch of its schema, as a tool's arguments are: past a test
showing a key one branch alone names, its value lies in a branch letting a value carry it, so it is
read in the union of what those branches give it, met across the unions (Castagna 2023, §4.2), and
the program reads the fields below it and tests its members as it does a key the record declares,
`if "u" in c1: if "y" in c1.u: return c1.u.y`. The planner writes no test into the goal of a task
input, a constant or a field no members tell the goal's values of, since a free-text value equal to
the goal's member is no outcome a tool reported, and a plan with no program names each such field
that meets the goal. A test for a tool's argument may leave such a value inside the goal, and the
planner returns it on no path for that: `if label in release.grasp_id:` shows a text spelled as a
grasp's identifier, and no grasp made it. The value fills the argument, and the path returns what a
tool returned or what lay inside the goal before the test. A plan with no program names each input
such a test would have put there.
A program is strong when every path returns a value whose cells lie inside the goal's: strong
planning under nondeterministic outcomes (Cimatti et al. 2003), a branch being an observation
(Bertoli et al. 2006). The search deepens on the calls and tests along a path, so the first strong
program is a shallowest one. A state that fails is remembered by what every rule reads of it, each
value's cells, under a flow rule its origin, under mined types its slot's type or, where no
observation typed it, whether it is a task input or a result, and, where a fresh argument or a fresh
flow rule reads it, the cells of the values no call that may act has left stale, so a failure
through one origin is never taken for a state another origin reaches. A call that answered with an
error is not made again on the values it took, so a failure past one answers a state only where its
path made that call too. Under a policy, a failure answers a state alike only where that state can
make no call it could not, as a call made is not made again: of each class of call to a tool the
policy reads, it may still make no more than the failure's state could, up to the steps left and,
once the bound cut a path, of those some path returns past. A class is the tool and what it reads of
each value, the value's cells, and which value it is where a policy with `per` holds an instance for
it, since a call on that value steps that instance and a call on another value of its cells steps
another, or the tool and field that minted it, which tell it from each value minted there before. A
call to a tool that mints is never made already, since made again it returns another value. The cells of each value an instance is held for are remembered too, as another value is
told from it where the cells of the two meet in none. A state that has tagged one value is not taken for one that tagged another and may still
make the call the policy needs, nor one holding two values of a set, one tagged, for one holding
one, tagged. Once the bound cut a path, the search makes no call past which no path returns within
the steps left: it counts the fewest any path takes, over the sets the values lie in and the
policies' states, reading no rule that only refuses a call, so the count is an admissible heuristic
(Canonaco et al. 2026, §5.4) and no program is lost to it. Where none exists, one search at the full
bound lets a branch stop once its sibling returns, and each stop names the values it leaves
uncovered. The tools are tried in their names' order, so a server listing them in another order gets
the same program; a weak program is searched for each tool the start may call first, then for each
test of a value the task holds that splits its cells, an observation each side of which goes on for
itself or, where nothing reaches the goal from it, stops (Bertoli et al. 2006, Def. 3.6), until
`RANKING` (`valgebra_planning/_ranking.py`) expansions past the first found. A value of a set no one
argument names is tested so, as one lying in the sets of two arguments at once, and a value that
fails one tool's test goes to another. No program a test opens returns a value the task gave. The
search returns the first program it finds, and past a call it searches on before it tests a guard a
policy reads off the result, so the first program may ask a question again on the answer before it,
once for each step of the bound, and take every step of it. Where a program takes every step of its
bound, it is searched for again within its steps less one, and the shorter kept where it ranks no
worse, until none is found, one ranks worse or one takes fewer steps than its bound. Of the program
each keeps, the one stopping on the smallest share of its outcomes is returned. A
program counts only where its verification proves some execution reaches one of its returns
(`Verification.returns`): the cells keep each part of a set valgebra does not prove empty, so a
path through them to a return shows no execution (Godefroid 2014, §7), and a test of a field into
a member its record rules out, as `"b"` where the record's `not` forbids it, makes no weak
program. A
test for an argument parts a value's cells, and its sides take the outcomes in the shares of the
cells each holds; a test of a result's key or members parts them in half. So a program that looks a
value up where another stops on it leaves less than the other, whatever its own second stop names.
The share no error leads to is compared first, as the odds of a stop, a call more where no tool errs
having to take a hundredth off them, since a count of cells is an estimate; where the task names
goals in an order, then, for each goal but the last, the odds of a stop or of a value returned in a
goal after it, a call more taking a hundredth off them alike; then those calls, then the share one
error leads to, the one two lead to, and so on, each with the share it returns past each goal, and a
tie goes to the earlier name. A
strong program is searched for each tool the start may call first, within the bound the first is
found in and until `RANKING` expansions are spent. The one returned makes the fewest calls that may
act on its worst path (Aineto and Scala 2025, Def. 6), so a value a tool marked `readOnlyHint` gives
is read, not acted for, and the names' order decides between two that act as much. A side of a test
below the start is weighed against a program from each tool it may call first there, within the
steps it had, and one takes its place where the plan, tidied, then costs less: fewer calls that may
act on its worst path, or as many there and fewer on its next dearest, and so on. The plan names in
`ties` the tool each other one calls first, read below the tests it opens with, so a caller sees the
choice made. Of a weak program they are the tools the others call first that stop on as small a share
in as few calls: three motions that answer `done` or `blocked` tie for a task whose goal is `done`, and
the names' order picks. The command line's `plan` prints them, `another weak program calls first:
walk_to, wave`, under `"openings"` with `--json`. A plan reaches a value, not an effect: where the effect is the task, a policy with a
`pending` state holds the program to the call that makes it.

An input is a choice of the same kind. Two dates have one set, so a plan giving a period backwards,
or its first date twice, is proven as the right one is. A symmetry of a task exchanges what it holds
alike, and what a program reaches is reached by its image (Messa and Pereira 2026). `Plan.alike`, a
critique's notes and the command line name each such choice: two inputs the program with them
exchanged is proven for too, and each input passed to no call, with the arguments another takes
where it would do. The other program is walked where the task, its stops or a flow rule tells the
two apart, and is named only where every link of it is proven, it returns where this one does and it
stops nowhere this one does not. An input whose name the program binds anew is not read. A flow rule
with `only` for each argument, naming its input, settles the choice, as [a
recipe](recipes.md#two-dates-of-one-period) shows, and `check` notes the arguments of one tool that
no such rule tells apart.

The fields a program's calls return are read as the inputs are. A plan may send the first of three
coordinates to each axis of an arm, and its `alike` names the other two, proven in its place; two
fields passed are named where the program with them exchanged is proven, and one field given to two
arguments of a call is named where no other takes its place. A flow rule names a tool and no field of
its result, so types mined from a few calls of both tools settle this choice, in the task's `types`
([mined types](#rules-a-program-is-held-to)): the plan then gives each axis its own field and names
none. `check` notes the arguments of one tool that take the same fields of a result where a task
names no `types`. An input is not compared with a result.

An argument a call leaves out is a choice as well. The tool takes the `default` its schema gives (JSON
Schema 2020-12 Validation, §9.2), so a call that may act, or that a policy of the task reads, is named
with each default it leaves, `walk_to leaves speed to its default, 1.2`: a person asked about a walk by
default has said no yes to a grasp. A task's `constants` name another value.

A return is the first value held inside the goal, by the order the values were read, so `verify(...,
ties=True)` names in `Verification.tied` each other value held there that valgebra proves inside the
goal, a field counted only where it is shown present, and the command line's `plan` prints each such
tie. A task may name its `goals` in the order it prefers them, as "grasp, else say why not": its
goal is their union, which every return is verified in, and the planner searches a strong program
for the first, else a weak one whose stops a program toward the next fills, and where a goal has
neither the one after it takes its place. So "grasp or say" grasps where the object is in reach and
says where it would have stopped, where a search toward the union returns the shallowest, `say`
alone. A program that search leaves no stop in is strong for the
union, and `plan(..., weak=False)` returns it too. Where a policy lets no `say` follow a grasp that
failed, trying the first goal rules the second out: `plan` returns the grasp and its stop, and
`plan(..., weak=False)` the `say`, strong for the union. `Plan.preferred` names where each return
inside the first goal lies.

A call whose result no later step reads is dropped, since a call can act on the world, and a branch
whose two sides then read the same is collapsed. A read made again where no call left between the
two may act is the first one's: its result stands for both, and a test the path took already has one
side, so a program that looks an order up and finds none stops there. A test one side of which does for both is left out,
where that side alone proves as many links, stops on no larger a share of the outcomes and makes no
more calls than a side that returns: a program good wherever the value lies needs no test of it.
Where a task names `goals` in an order, no side that returns is left out. A test written for a call
left out is named for another call it gives the value to, where the two arguments take the same set.
A call before a test that only one of its branches needs, as a confirmation the grasp on one side
requires, moves into that branch, so the test is made first and the call only where it is needed. One
that some paths of both branches need, and some do not, is made in each branch and moves on down: a
robot asked to grasp a cup or else say why not says so once the grasp has missed or a person has said
no, and never before it grasps. The program is verified again and the move kept only where every link and every stop read as before.

## Rules a program is held to

Each rule is checked the same way by the planner, which makes no call breaking it, and by the
verifier, which adds a link for it.

- **Errors** (`errors`). Any tool may answer with an error. A call may be retried only where the
  tool's annotations say it is read-only or idempotent, a strong cyclic solution (Daniele et al.
  2000) ending under fairness (Cimatti et al. 2003); any other call needs an error block,
  `try:`/`except ToolError:`, since retrying it may act twice. A call to the tool in its error
  block on values that may be the ones it was given is a retry written out, and held as one:
  the values are read as sets, so another name for the same value, or one read again after the
  error, repeats the call, and only an argument whose set valgebra proves disjoint from the
  failed call's shows the two apart. A test made since narrows what the failed call took: past
  `if hand == "left":`, a grasp by the right hand repeats no failed `grasp(hand=hand)`. A handler that runs out runs on into the rest of the body,
  so in a loop the failed call comes before the next iteration's calls, and before what follows
  the loop where an item ran: one on the same arguments is the same operation wherever it is
  written (Mansoor et al. 2026, §4.5). Two iterations read two items, so a call reading the whole
  item is no repeat where valgebra proves the array holds no item twice (`uniqueItems`), and an
  array of one item at most runs no second iteration. A repeat across iterations is refuted only
  where the program may hold an array of two items repeating it, two equal ones where the call
  reads the item, and is undecided otherwise. The planner's error block makes no such call, and
  reads again what the failed call may have changed. A retry's link
  lists what it rests on: the tool's errors transient within the runner's 8 attempts, and the
  annotations, a hint the server gives, unless the library marks the server trusted. Each attempt
  is a call, since one that answered with an error may have acted: under a policy a yes given for one
  payment admits one attempt, not eight, and an argument a rule or the task reads fresh is outdated
  by the attempt before. A retry breaking either is refuted, and the planner makes the call once, in
  a `try` block. A server that takes an idempotency key acts once for each value of it, whatever
  number of times the call is sent (Liu et al. 2026, §3.2). No schema says so, so a library names the
  argument, `"idempotencyKeys": {"pay": "order"}` in `tools.json`, or `read_contract(...,
  idempotency_key="order")` and `read_server(..., idempotency_keys=...)`: a required argument of a
  tool annotated idempotent. The attempts are then one call to every rule but a lapse, which each is
  held to at its time, and the link names the assumption, `pay acts once for each order`. A multi
  round-trip request is the client's loop around one call and leaves the plan unchanged.
- **Refusals** (`Contract.refuses`, set for each tool a library's `tools.json` lists under
  `"refuses"`, by `read_contract(..., refuses=True)` or for the tools `read_server(...,
  refuses=...)` names). A tool that refuses some arguments its contract admits, as a tool reading an
  order's refund refuses an order that has none, has an outcome its contract does not state. A
  strong solution is strong of the model it is planned in (Cimatti et al. 2003, Def. 2.1, Def.
  2.10), and a contract holding only argument schemas puts no such refusal there, so a plan over the
  tool reads strong where the server refuses. Where its contract `refuses`, the tool's error is an
  outcome whatever `errors` says: a program is strong over it only where an error block reaches the
  goal too, and a bare retry of it is refuted, since the same arguments are refused again. Inside a
  `try` the attempts end in the block, which takes the refusal, and the retry rests on the
  annotations alone. A run given the set a tool's refusal text lies in (`refusal_texts`, a library's
  `"refusalTexts"`) makes the call no more once it answers one. A path ends in a return, a stop
  naming a value the program holds, or an error nothing handles, which ends the run (Cimatti et al.
  2003, Def. 2.10). An error binds nothing, so after a refusal the planner stops on the value the
  call was given, else on the last result the path holds, else on the task's first input by name,
  never on a constant the task fixes. Where the path holds none, the call is left bare, `c1 =
  count()`, the run ends in its error, and the plan names the gap `an error of count`, unless a
  later goal is reached instead, or a policy holds an obligation open there: the path then stops on
  what the last call that settles it returned. `stop(count)` names no
  value the program holds and is refuted, and `stop()` and `stop(None)` are no program the reader
  reads. Each such program is weak, so `weak=False` plans none; a caller gives the task an input
  whose `stops` tolerate a stop on it. The critic's note on such a gap offers only what can be
  written there: a block stopping on a value where the program holds one, a bare retry of a tool
  that does not refuse, and a block calling on toward the goal.
- **Policies** (`valgebra_planning/policy.py`). An automaton over a program's calls whose guards
  are valgebra sets over the argument record. Along each path a guard is taken surely, possibly or
  never, and a path surely reaching a bad state is refuted, possibly undecided. A policy is read
  only where each bad or pending state it names, and each state a transition or a lapse leaves,
  is reached from its initial state by some path of them, guards aside, as a protocol is well
  formed (Sikaroudi 2026, Def. 1): the reader names each it does not reach beside the nearest it
  does, `'refusd' ('refused'?)`, so a misspelled state is refused by every command, the proxy
  among them, which runs no `check`. One a transition leads to is reached, misspelled or not, and
  one reached only past a guard no record meets is reached by no run: both are `check`'s to name. A state's
  transitions on one call are read in file order, the first whose guards hold taken, before the
  run as at it: a transition is read on what the earlier ones leave, of the records and, for one
  reading the result, of the pairs of a record and a result, and one they leave no record for is
  reported vacuous. Those on the call are taken as it is made, wherever the file lists them, and
  those on its result from the state they leave: beside a plain `empty -> tried` on a grasp, one on
  the grasp's result from `empty` is read for none, and is reported so. The results the first leaves
  are written as a guard of the second, `"result": {"not": ...}`. A guard's `properties` holds of a key only where the record carries it
  (JSON Schema 2020-12 Core, §10.3.2.1), so a record lacking the key meets the guard, and an answer `{"note": "nobody spoke"}` is read as a yes; a guard into
  a state that allows a call fails closed with the key in `required` too, as the robot example's
  `{"properties": {"confirmed": {"const": true}}, "required": ["confirmed"]}`, and one into a bad
  state fails closed without it. A guard that refuses a speed over 0.5 and requires `speed` lets a walk
  that names none pass, at the tool's default of 1.2, and `check` notes one that an argument's `default`
  meets. A loop's body may
  run any number of times, so the states a policy may be in when it starts are taken to a
  fixpoint, the states being finite. A state may lapse: a transition of `from`, `after_s` and `to`
  alone is taken where the state has been held that many seconds with no call leaving it, the time
  since the event that entered it last (Bauer et al. 2011, Def. 4.2), so a yes is held for two
  minutes and no longer. A monitor reads it exactly at each event by a clock; no lapse leaves a bad
  state, and no chain of them leads back where it began. The walk reads no
  time and takes no lapse: a policy's link that would not be proven with each taken possibly names,
  as an assumption, that the run reaches each call within the seconds of entering the state held
  there, or its result where a transition reads it, and a plan names the same. A wait on a result
  is named only where the proof rests on it: one whose lapse leads where the result would lead
  anyway, with no lapse of its own and nothing bad or pending past it, is held vacuously and not
  named. A transition of `from`, `event` and `to` is taken as the host of a proxy reports the event,
  a person's stop, which a gate observes and cannot refuse (Hublet et al. 2026, §2.3), so none leads
  to a bad state. It is one event of every instance's (Roşu and Chen 2012, Def. 11), one no call has
  begun yet among them, and a call out acts before it or after. The walk takes none, and names it
  as it does a lapse: `the run is told of no stopped before it reaches walk_to`. A policy reads one
  program's calls in order, whatever values they carry; with `per`, it is
  read for each value of the argument, or for each tuple of values where it lists several, by the
  verifier and the planner as by a run. The runner holds one instance per value, and drops one holding the states a new one starts in as the next call is read, so an
  object asked of and answered no holds none, and one whose yes lapsed holds none past the lapse. A call breaking the
  policy for several values moves each, and its refusal names the first by its JSON text. Two values
  a program passes may be one, and no test of a program compares two. Where a policy with `per`
  holds for a value where it is one with another passed and may not where it is none, or the
  reverse, its link is undecided and `Verification.sameness` names the values. The critic's note
  then gives the edit that decides it: pass each call the same value or make the call the policy
  requires for this one too, or test the values into sets holding none in common. Past six values on
  a path the policy is read as one set of states, and the note offers a loop over an array, whose
  items are read one at a time. A transition may read an annotation hint, `destructiveHint` or
  another, on any tool giving it, MCP's default read where a tool sets none: a tool setting no
  annotation is destructive and open-world, and read-only only where it says so; the policy's link
  then lists the hints it reads as an assumption. A transition may read the call's result, a set it
  must lie in, instead of its arguments or with them: the runner and the proxy step it when the result
  arrives, a call answering with an error taking none. One that reads both, `"arguments":
  {"properties": {"action": {"const": "pick"}}, "required": ["action"]}` beside `"result":
  {"properties": {"yes": {"const": true}}, "required": ["yes"]}`, takes a yes to a pick and none to a
  walk. The verifier splits the path at such a call, one case for each cell
  of the guards and their complements that valgebra leaves inhabited, the result held in that
  cell and the policy stepped on it, and a branch no value of a case reaches is no path: a program
  walking only under a yes is proven, and one walking after a no is refuted on that case. The
  planner writes the same split as a test where the guard lists the members of each field it reads,
  `if c3.confirmed in (True,):`, each side stepped on its own set, so it plans a grasp only under
  the yes, and a weak program goes on from whichever side reaches the goal: past a guard a policy
  refuses after, as a door read `shut`, it stops there and goes on where the guard fails. A guard
  of several fields, a yes and the question it answers, is a test of each inside
  the one before, each a step of the bound; a guard of another form is tested by a set the library names that decides it, `if c1 in sets.within_reach:`. With none, it takes the guard where every result of the tool meets it, leaves it where none does, and takes it possibly at most elsewhere. A pending state is an obligation: a path may pass through it and must
  not end in it, as a booking owes a notice. Every path of a program ends, a loop's after any
  number of items, so a pending state is decided before the run, where a monitor reading a prefix
  cannot decide it (Bauer et al. 2011); the runner reads it when the run ends. A path ends at a
  return, at a stop and at an error no block handles: the verifier names that error as a gap, and
  adds the policy's link there where an obligation may be open, the failed call read as made and
  as not made. So the planner writes the calls that settle an obligation before the stop, past a
  grasp that failed a `release` and then `stop(object)`, and first the read of what such a call
  requires. Where no calls it writes settle it there is no plan, and the reason names the policy:
  "policy a grasp is followed by a release holds holding where a path would stop, and no calls the
  search writes settle it". A bad state is never left.
- **Minted values** (`Contract.mints`, the result fields a library's `tools.json` lists for a tool
  under `"mints"`, or `read_contract(..., mints=...)` and `read_server(..., mints=...)` name). A tool
  that keeps something across calls returns a handle for it, an ordinary string whose newness no
  schema and no part of the protocol states (MCP 2026-07-28, server/tools, Stateful Tools). So two
  requests' ids may be one value, and under a policy with `per`, that a request opens one door, a
  program opening a door on each of the two is undecided. The library says it instead: `"mints":
  {"request_access": ["request_id"]}` reads no two calls of `request_access` returning one
  `request_id`. The verifier and the planner then tell the two values apart, an iteration's from
  those of the iterations before it too, and the planner makes such a call again where a policy
  needs a second value. The claim tells a field's values from each other alone, not from an input's
  or another tool's. It is an assumption: a link the verifier would read otherwise without it names
  it, "a new request_access.request_id at each call", a link that needs none does not, and
  `Plan.assumed` lists those the plan's links name. A run, and a proxy over every call any agent
  makes through it, refuse a result holding a value the tool returned there before, and `blame` lays
  it on the declaration. A field some result may lack is refused, as is one of a tool whose
  annotations say it is read-only or idempotent, since calling that again may return the same
  handle.
- **Echoed arguments** (`Contract.echoes`). A reply about another van lies inside the output schema as well
  as the right one does, since no schema of a result reads the call. The library names the fields that
  repeat an argument, `"echoes": {"days": {"van": "van"}}` in `tools.json`, a field first and the argument
  it repeats after it, or `read_contract(..., echoes=...)` and `read_server(..., echoes=...)` do. A run and
  a proxy then refuse a result whose field is another JSON value than the call's argument, and the text
  names the field and neither value. A field of a list's items is named past `[]`, `"trips[].van"`: each
  item holds the argument, and where the argument is a list the items hold its members between them, one
  set, so a reply that leaves a van out is refused as one about another van is. A result is read to three
  levels, an item one of them. An argument the call leaves out is compared with nothing. A field some
  result may lack is refused when the library is read, and so is one no value of which the argument may
  hold. No proof rests on the claim: a goal that needs the van asked for names it with `"reads"`.
- **Flows** (`valgebra_planning/flows.py`). A value from an untrusted source reaches a sink
  argument only inside the rule's endorsed set, and so does what any tool returns to a call handed
  one, but for a tool the rule names under `cleanedBy` and for a yes, a no or a null no source gave
  that tool to repeat; an `implicit` rule lets no such answer pass. With `implicit` no sink call
  runs under a
  test on such a value, in a loop over an array from such a source, or after a path of a loop's
  body that may end the run under such a test, what follows the loop and the body from its
  second item on alike, since how many times a call is made tells what the body tested; a stop
  under a test that left a value no member ends none. This is the integrity half of CaMeL
  (Debenedetti et al. 2025) and FIDES (Costa et al. 2025), and Progent's restriction of a tool's
  arguments (Shi et al. 2025), decided over sets. With `only`, the rule holds every origin but its sources, so a sink takes
  a value from a named tool or input on every path, and a literal or another tool's value only
  inside the endorsed set: an identifier the program did not retrieve, the integrity leak of
  Sah et al. 2026, is refuted before the run. An `only` rule with `fresh` refutes a value its
  sources returned before a call that may act, as a task's `fresh` refutes an argument read
  then, or before a call it names where `fresh` lists the tools and hints that withdraw it, the
  author's claim that no other call changes what the sources read, which each link it decides
  names; with `key`, an argument's name, a value from a source reaches the sink only from a call
  that took at that argument the value the sink's call takes, so a distance measured for one
  object is refuted where it is passed for another. Both read the value a name holds on the
  path, not the name: each call's result, loop item and task input is a version of its own, so
  an error's block reads the value from before the call that failed, stale if it was, a name
  bound again holds another value, a branch's bindings stay on its side, a loop's body that may
  act reads what was held before the loop as stale unless its array holds one item at most, and a
  key holds where
  both calls read one version at one path, or one literal, read as the JSON value it writes, so
  `1` and `1.0` are one, as the runner compares them. A source's value failing either
  reaches the sink only inside the endorsed set, as a value from elsewhere does. The planner writes
  the test that puts a value there, `if c1.place in ('kitchen', 'hall',):`, by the endorsed members
  the rule, the sink, a set of `sets.json` or a tool the rule holds lists, or by a set of `sets.json`
  whose every value is endorsed, the one the sink takes most of. A set of neither, a pattern no name
  is given to, has no such test. Where every link of an `implicit` rule is proven, two runs whose sources answer apart and whose other
  tools each answer by what they are handed make the same calls to the sink, each run ending
  without an error. The
  guarantee is termination-insensitive: a call failing in a loop's body with no error block or
  retry to take it ends the run, and whether a sink after it is called then tells how many
  items the array held. With `errors`, the verifier names each such call as a gap.
- **Fresh reads** (a task's `fresh`). A call whose annotations do not say it is read-only may
  act, and an action may change what a reading before it reported: a distance read before a walk
  is no reading of the distance after it. A task names the arguments it reads fresh, as
  `grasp.distance`; a binding of a value held before the last call that may act before the one
  it fills is refuted, a constant is refuted as no reading, and the planner gives such an argument
  no such value and makes a read-only call again after an action, so a pick that walks first
  estimates the pose after the walk. A loop whose body may act runs after its own action from
  its second item on, so each value held before the loop, the item among them, is held before
  such a call in the body and after the loop. An action on a path that returns or stops comes
  before no later item and before nothing after the loop, and one under a test on a value held
  before the loop comes before what runs under that test alone, so a scan that grasps the first
  object in reach and returns is proven. The annotations are the server's word, so a link
  proven over them lists that assumption unless every server is trusted. Only the program's own
  calls are read: what another process changes between a reading and the call relying on it
  (Lilienthal and Hong 2025, §3.1) is ruled out by no link and listed by none. A tool that checks
  and acts in one call leaves no such gap.
- **Postconditions** (`postconditions` in `tools.json`). What a call leaves a later read
  showing is no contract's and none implies it (Mansoor et al. 2026), so a library declares it:
  `{"after": "walk_to", "when": {...}, "read": "estimate_pose", "with": {"object_id":
  "object_id"}, "shows": {...}}` says that whenever `walk_to` returns a result in `when`, a call
  to `estimate_pose` made after it, before any other call that may act, on the value `walk_to`
  was given as `object_id`, returns a value in `shows`. The verifier meets that read with
  `shows`, its fields with the sets `shows` gives them, only where valgebra proves every result
  `walk_to` may have returned there inside `when`, and every link over the read names "the
  postcondition of walk_to on estimate_pose". The pair is matched by reference, so a name it
  reads that is bound again in between leaves the read uncovered. The runner refuses a read
  outside `shows`, and `blame` lays it on the declaration. A proxy given the library refuses one too,
  where no other call that may act was out or sent from the call's send to the read's answer. The claim
  has no time limit, so where a person or another program may move what the read shows, declare none.
  `check` reports as vacuous a `when`
  meeting no result of its call, and a `shows` meeting no result of its read or holding every
  one.
- **Verify before retry** (`"when": "acted"`). The postcondition then says what the read shows
  whenever the call acted at all, an error answered or not, so `shows` is the weakest trace any
  effect of it leaves, a partial one included, never the full effect a success leaves. After
  the call answers with an error, a read on its values outside `shows` says it did not act, so
  the call made again on the same values is no retry where valgebra proves the read, under the
  tests on the way, outside `shows`, as `if "label_id" in c2:` and its else branch prove it:
  "book is made again where find_booking shows it did not act", naming the declaration and that
  the read sees the effect at once. Another call that may act, a new value under the read's
  name, or the call made again a second time asks again: Mansoor et al. 2026's verify before
  retry, no retry before a read says the effect is absent.
- **Mined types** (`valgebra_planning/mining.py`). Slots holding one observed value are one
  semantic type (APIphany, Guo et al. 2022), and a value fills an argument only where their
  types agree. An integer of 1000 or less links nothing, as APIphany merges strings and large
  integers alone: a page and a limit both holding 1 are no evidence of one meaning, and the slot
  seen with such a value is typed alone. A decimal is read by its digits, so 0.4137 links as 4137
  does, and a shorter one, a speed of 0.5, links an argument to a result it was taken from alone:
  after it in the run, and each time with a value the result had returned. An empty text, list or
  object links nothing. A call a planned program made, marked `"planned": true` in the log, shares a
  value with the result it was bound from by construction, so its arguments link nothing and a
  wrong binding a plan made is never read back as observed. A task input a log records,
  `{"inputs": {...}}`, is typed as any slot; one it never records fills no argument whose type
  a tool's result was seen in. A mined type is an assumption: the verifier reads none, and a
  plan names each binding that rests on one, and each into or out of a slot no observation
  typed, `resting on no observation`: such a slot agrees with every argument, so the binding
  rests on the absence of one. An agent that rounds what it read before it passes it on, 0.3117 to
  0.31, leaves a log with no value in both slots, so the two are of two types and a plan binding them
  is lost: its reason names the two. One call that passes a value on as it was read joins them, as do
  results rounded alike before the mining.
- **Inferred outputs** (`valgebra_planning/mining.py`). A tool listed without an `outputSchema`
  gets one shaped from its results in the observed calls: each kind seen, an object's keys every
  observed one holds required, nothing narrower guessed. It is an assumption as a mined type is:
  every link resting on it lists it beside valgebra's verdict, the plan names each binding that
  rests on it, and a run refuses a result outside it, naming it.
- **Privileges** (`valgebra_planning/privilege.py`). A privilege policy in Progent's format
  (Shi et al. 2025) is a set of calls per tool: each allowing rule's condition, minus every rule
  tried before it, the first rule matching deciding and every other call denied. Whether an update
  narrows a policy is an inclusion between two such sets, which valgebra decides or refutes with a
  call one allows and the other does not, every rule and argument at once, each pattern read in
  ECMA-262's dialect and again in Python's, which Progent's runtime reads. As an automaton whose
  bad state a call outside its tool's set reaches, the policy holds a program like any other.
  `notes` names a call a policy allows that its author likely does not mean: a value an
  allowing rule's pattern matches only in part, and a call leaving out an argument an allowing
  rule restricts, which the tool takes without it.

## The critic

`valgebra_planning/critic.py` reads a program written elsewhere, in the Python an agent writes
against typed tool APIs, verifies it under the rules the task is held to and returns a critique:
each link not proven, the value refuting it, and what the author can change, the test that makes a
call safe for a binding, the call a policy needs first, the source a flow rule trusts, the error
block a call needs. A language model proposes, a sound critic checks (Kambhampati et al. 2024).
The text reads as Python runs it: what follows an `if` runs after each side that runs out, an
absent `else` among them, and what follows a `try` after a handler that runs out, in a loop's body
as outside one, each side carrying the rest, which is read once and shared. A test of `in` against
a string, a substring test in Python, is refused, naming the tuple to write, and so is one against
any value but a tuple or a list display of constants: Python tests `in` a dict by its keys, and a
set display hashes. A bare value, `if c2.arrived:`, is refused naming the test to write,
`c2.arrived == True`, since Python reads it by its truth, which `0`, `""` and `[]` lack beside
`False`, and a program says which of them it looks for. Two tests joined by `and` or `or`, a `break`, a
name given a type and a name bound inside a test are each refused naming what to write, and a call
of no tool, as `print`, is told to be left out. A test compares as a run does, by JSON's
equality, under which a boolean is no number (JSON Schema 2020-12 Core, §4.2.2), and Python holds `True` equal to `1` and `False` to
`0` at any depth, so a test is refused at its line where the value may hold a boolean where the
test lists the number it behaves as, or the number where it lists the boolean, and listing both
reads. So is what Python would run otherwise: a decorated function, which Python replaces by what the decorator returns; a
call to a name the program binds, as `f = h()` then `f(...)`, where Python calls the value, a test
of `in` or `not in` against that name's field, `if v not in f.a:` or `if v in f["from"]:`, which
Python reads off the value, and, in a program of no function, a call to a task input's name, which a tool's alias may
be, as an input `a_b` beside a tool `a.b`, the names compared in the NFKC form Python reads an
identifier in; and a function whose parameters are not the task's inputs, since Python passes it
nothing else. Such a tool is called off the tools module, `tools.a_b(...)`, and `render` writes it
so where its alias is a name the program binds or reads, or one of `held`, the task's inputs the
command line and the studies give it. Python reads that spelling off the name `tools`, so a
program holding a value under `tools`, bound, a parameter or an input, is refused where it reads
a tool off it. A key test
`"key" in value` is a link that the value is an object and a loop `for item in value` one that it
is an array: Python reads `in` on an array as membership and on a string as a substring test, and
walks a string's characters and an object's keys, where a run reads a key and an array's items, so
a program is proven where the two agree and refuted, with the value, where they do not.
Mined types decide nothing here either: a binding crossing two types the observed calls tell apart
is a note, and the program is accepted on its links alone.

A note names its place by the walk to it, the program's own block being `top` and each step
joined to the one before by a dot: `then` is a test's `if` body and `else` what runs where the
test fails, as the program writes the test, so the body of `if v != "a":` is `then`; `for:item`
is a loop's body; `empty:item` and `items:item` are what follows the loop, walked apart where
the array may hold no item and where it holds some, and only where the two differ;
`case:c2:0` is a case the result `c2` is split into, one cell of a policy's guards; and
`error:tool` is the block taking a call's error. Each read of a field a record may lack is a link
of its own, and one key test holds every read of it at one place, so those reads take one note,
naming the key test, each read and the line of each statement reading them: `refuted: r.tag is a
value the program holds (at for:r, lines 3, 4 and 5)`. Where the record's schema lists no such
field and lists one near it, the note names that one first, `c1 lists no "distance": read
`c1.distance_m` for it`, and the key test only where a value of the record may hold the key after
all; where none does and no name is near, it lists the fields there are. Python reads an attribute's
name in the normal form NFKC (The Python Language Reference, 3.15, §2.3.4), so a field written with the micro
sign, `force_µN`, is one only a subscript names, and the note writes it. Each link carries the line of the
statement the walk read when it made it (`Link.line`), and each statement of a program read from
text its own (`line`), neither a part of what the link or the program says.

A policy a program does not keep is told by what breaks it (`Verification.broken`): the call that
first reaches a bad state on the path, or one that surely does where the first only may, with its
line and the state it reaches; or, where no call does, the end of the path with the pending state
it leaves. The note goes on with the policy's `reason`, then with each call the policy takes from
where the program stood to a state that lets the refused call by, as a refusal of the proxy names
it, `refuted: policy a walk needs a yes (line 2): walk reaches refused: ask first; from unasked,
confirm with status 'yes' leads to asked`. Where the policy has no such call, it says to leave the
refused one out. A bad state is never left, so one call breaks the policy at every end past it, and
those ends take one note naming each.

`valgebra_planning/codemode.py` gives the tools as typed Python stubs for a model to write
against, each docstring holding the tool's own input and output schemas, since a pattern or a
bound has no Python type; and `repair` hands each critique back to the model for the next
proposal, until a program is accepted or the rounds run out, any callable being the model.

## Specifications that hold vacuously

A check that passes without testing what its author meant is vacuous (Kupferman and Vardi 1999),
and `valgebra_planning/vacuity.py` finds each kind a library can hold, every one a set question:
a goal or a named set no value meets or every value meets, and a named set each place a tool's output
schema or a task's input declares a value at lies inside or outside of, so a program's test of it has
one answer whichever it reads; an input, an argument record or a result no value
meets, a result the closed reading empties named as such; a policy transition naming no tool, or
whose guard no argument record of its tool meets or whose guard on the result no result of it does,
or every one does where some JSON value fails it, each naming a key the guard reads that the
schema's `properties` do not list, beside the nearest they do, as `statu (status?)`, or that the
transitions taken before it leave nothing of, or from a state no transition that can fire reaches, as one entered only past a guard no record meets, or from a bad one; a policy
no transition that can fire takes to a bad state, and a pending state nothing leads on from to one
a run may end in, which no program may enter; a flow rule naming no tool or
argument, or whose endorsed set meets nothing its sink takes, or holds all of it; a postcondition
whose `when` meets no result of its call, or whose `shows` meets no result of its read or holds
every one; a policy or rule no task is held to. A program's own test is one more: a return or a
stop under tests valgebra proves no value meets holds its link of no value, as a property of every
request holds where none is sent (Kupferman and Vardi 1999, §1), and the critique notes it beside the
verdict, which it leaves as it is (`Verification.unreached`). A stop so noted stands past a test
every value meets, which guards nothing, or closes a chain of tests that cover every value. Every link on the values held there
holds so too, a call's, a policy's and a flow rule's, since an action is applicable in a belief where
it is in each of its states (Bertoli et al. 2006, Def. 3.1) and that one holds none; a name the
library or the program lacks is refuted there as anywhere. So is a return past a call of a tool
whose result no value meets: the call is followed by no state but its error (Cimatti et al. 2003,
Def. 2.1), and where the program reads no error there, its link `h returns a value` is refuted.
The planner calls such a tool on no path, as its error reaches nothing a program does not reach
without the call: a test of a value for one of its arguments goes on without it, and a reason with
no program names it. Whether a return is reached is
asked the other way too: that some execution returns is existential, which a belief holding
more values than any run establishes nowhere (Godefroid 2014, §7), so a return counts toward a
weak program only where each value a test on the way narrowed is proven to hold one meeting
its tests, a loop's item with its holder, whose own tests are read with it. A value the contract
shows proves one, and so does valgebra proving the belief not empty; where it leaves the belief
open, a value drawn from the value's schema, met with the tests and checked by membership,
proves one too, as a key only one side of an exclusive union requires is one no value shown
carries. The fields a test narrowed are met deepest first, each taking a value its schema names
or, where none meets the tests, one drawn from its own schema: a record whose keys are all
optional names no record but the empty one, and keeps what its field below took. A return under tests on an item "a" and on a holder no result with an item "a" holds
is reached on no execution, read as one value. A return proven neither way is noted unproven, counts toward no
weak program, and leaves every link's verdict as it is (`Verification.unproven`). Values drawn from a schema are tried first, a member found proving a set
inhabited; valgebra is asked only where none is, and a question it leaves undecided is reported
as undecided. A list of ids passed where `"uniqueItems": true` is asked is refuted by one holding an
id twice, `["obj_41", "obj_41"]`: no draw repeats an item but by chance, so where valgebra leaves the
link open each value drawn is tried with one repeated.

A contract may also be wider than its keywords suggest, and `valgebra_planning/meaning.py`
notes these readings: an argument a `format` alone types, which takes every string where the
library does not assert `format`, written in the argument's schema or in one it applies, as a
`$ref` to a type of its own and an `anyOf` with a `null` do, asked there of valgebra: the argument
takes every string and the same schema asserting `format` is not proven to; a number a side of which no bound closes, in
an argument or anywhere inside it, as `move.joints[]` for each item of an array, read by
the companion's `interval` once each keyword outside its vocabularies is dropped as the annotation
it is, a `type` list by its numbers, an `anyOf` by its branches, as pydantic writes an optional
number, and a `$ref` and an `allOf` with the keywords beside them, so a bound of either closes the
side, but beside a `$ref` up to draft 7, which hides it, and claimed open only where nothing else
the value is held to may close it, as a `not`, a list of members or a `oneOf` two of whose branches
share a value (JSON Schema 2020-12 Core, §10.2.1.3); a name a schema requires that no keyword beside
it describes, as `sped` beside a property `speed`, a key that holds any value; a keyword that asserts nothing where its
author likely means it to, in each schema a library writes, a tool's, a task's inputs, goals and
stops, a guard's, a postcondition's, an endorsed set's and a named set's, as the companion's
`ignored_keywords` lists it from the schema as written: a guard whose `enum` is written `enun`
admits every result, and `check` names the place, `/transitions/0/result/properties/status`. One
its draft ignores there is noted so: `prefixItems` in draft 7, `additionalItems` in draft 2020-12 where no `items` stands
beside it, each keyword beside a `$ref` in drafts 4 to 7, where a schema is its `$ref` alone, a
`format` among them where the library asserts it, and a `then` beside no `if`. One no draft names is an annotation (JSON Schema 2020-12 Core,
§4.3.1), and is noted where it comes near one that asserts, named beside it: `"maximun": 0.5` caps
nothing, and `check` says `maximun ... (maximum?)`, where a keyword far from every one, as
pydantic's `discriminator`, or spelled `x-`, as MCP's `x-mcp-header`, is an annotation its author
means; a `const` with no `type` beside it in an input schema; and a tool
marked destructive, or left unmarked, whose results meet only arguments taking one value or a
boolean and no task's goal, which a plan calls only to fill a gate; and a whole result, read as
declared, that meets an argument or a goal only through keys its output schema does not
declare, asked of it as declared and read closed; and a result, or a field it guarantees, that
any string fills, or that holds any text on the lines around one of its strings, which a proxy
answers to an agent inside the checked value: a `pattern` is a search, not anchored (JSON Schema
2020-12 Validation, §6.3.3), so `obj_[0-9]+` holds `obj_1` with any instruction on a line after
it, and `check` says `may return any text on the lines around 'obj_892'`, where `^obj_[0-9]+$`
holds one line; and a result, or a record inside one, that holds any text under a key its schema
does not name, since omitting `additionalProperties` admits every value there (JSON Schema 2020-12
Core, §10.3.2.3), one line naming every such tool; and a lapse out of a
pending state into one that is not, which ends an obligation with the time and not with the call
that meets it; and a policy's guard that some values of a record read as declared meet and others
fail, and every value or none read closed: only a key the schema does not declare decides it, as
`statu` for `status` over an open result; and a policy naming no `per` two of whose tools take an
argument of one name, which is one instance, so a call on one value of the argument steps it for
a call on any other, as the parcels' freight approval of one parcel admits the booking of another
(Roşu and Chen 2012, Def. 12), unless its `"per": null` states that it is; and a second argument that a call a policy refuses and one that
admits it both take, where `per` is the first alone, as a yes to hand Anna the mug then admits
handing it to Bo, unless a list states every argument the rule is held per; and a tool of a policy that does
not take an argument its `per` names, a call to which is an event of every instance (Roşu and Chen 2012, Def. 11),
as a stop that withdraws every yes is meant to be and a question that names its object otherwise is
not; and a state no transition leaves whose name is one letter from that of a state one does, past
which the policy refuses nothing, as a walk that leads back to `unaskd`; and a guard met by a record
that lacks its key, where the tool's schema leaves the key optional and the guard leads nearer to a
state that takes a refused call, or out of a pending one; and a task's input that
lies outside the goal and that a test of it for an argument leaves inside, which a program may
return where no tool returned it; and a goal, one of a task's `goals` or a set under `stops` that no
result meets, each member it lists beside the nearest the tools list, `hold (held?)`. A tool's places are read up to 8,192, past which `check` says so
of the tool and notes none of them. A note decides nothing: the plan, the proof and the run read the
contracts as written.

## Running a program

`valgebra_planning/run.py` calls the tools a program names and checks each step as it is made: the
argument record against the tool's input set, each flow rule, the task's rules, each policy's step,
the result against the output set, or against the JSON values where the tool declares none, and the
returned value against the goal. A task's rules are the verifier's, held on the values: each
argument a task fixes holds its constant, as JSON values; each argument it reads fresh holds a value
returned after every call before it that may act, a constant being no reading; and the returned
value was read from each input it names in `reads`, a call's result from every input its arguments
were, a loop's item from its array's. A run of a program the critic refuted on one of them refuses
it at that call or at the return, as `Run.why`'s check `task`. A run binds each name to the call that returned its value, on the path it
runs, a loop's item to the call that returned the array, so it holds a flow rule on values where
the verifier holds it on the sets a program's references may bind: a value from an origin the
rule holds reaches the sink only inside the endorsed set; under `fresh` a source's value is one no
call that may act was made after, an error of that call included, and a source that acts answers
with a fresh one; under `key` its call took the value the sink's call takes at the key, compared as
JSON values; under `implicit` the sink's call runs under no test on a value the rule holds, what
follows a loop, and its body from the second item on, under the tests of the paths of its body
that may end the run, read from the verifier's walk, made once before the run (`exit_tests`), in
the case the run is in: where a policy reads a call's result, the walk reads each cell of its
guards as a case of its own, and a run is in the cell its result lies in. A
coroutine an async tool hands back unawaited is no JSON value: it is refused and closed, never run.
`arun` awaits it instead: one interpreter walks the program and asks for each call, doing no I/O
of its own, `run` making each call and `arun` awaiting it, so the two make the same checks in the
same order. A retried call is made again at most `ATTEMPTS` times, each attempt held to every rule as
a call of its own, or all as one where the library names the tool's idempotency key. The run waits
before each,
0.1 s doubling to a cap of 5 s (`paced`), slept by `run` and awaited by `arun`: a server rate limits
its tools' calls, and calls made again at once keep true the refusal they answer. `pause`, a rule
of the run, replaces the schedule, a function from the attempt to its seconds, zero for none. A
cancel ends an `arun`, and a tool that catches it and answers keeps no later call. The call awaited
may have acted and
returned anything, its outcome unread, so each policy holds every state the call may have
reached, a transition reading its result taken possibly, as a proxy holds a call it canceled; in the
wait before a retry the attempt before it is over, and no call is out. The `CanceledRunError` it
raises, an
`asyncio.CancelledError` a timeout reads as its own, carries the run, its outcome `canceled`
naming the call and each obligation a policy may leave pending. Python 3.11's and 3.12's
timeouts read only the exact class as their cancel and let a subclass through, so there `arun`
raises the cancel it received, with what the run left as its note and a `CanceledRunError` as its
`__cause__`. `run_on_server` is `arun` over an MCP client, and its cancel is the same.
`Run.pending` names each obligation a policy may hold open where a run ended short of its return,
whatever ended it, `a grasp is released may hold holding`: no gate makes the call an obligation
waits for, so what is left to do is named for whoever does it. A call refused, or not sent, leaves
what was held before it.
It fails closed: the first broken check ends the run before the call is made, the result bound or
the value returned, and `Run.refused` names it. Before the first call each input the task names is
held to its set. A tool raising anything but a tool error ends the run, neither retried nor handed
to an error block, its message naming the exception's class alone, since its text may hold a value;
an interrupt propagates. A call to a tool the run was not given ends the run at that call. A call
that answers with an error may have acted or not, so each policy is held in the states before and
after it, as the verifier reads the error's block. A call no result answered, a timeout or a
protocol error, which `run_on_server` raises as `UnansweredError`, may also have returned
anything, so each policy holds every state the call may have reached, a transition reading its
result taken possibly, as the error's block holds it; a bad state among them ends the run. One no
answer came for may act at any later time too: the run holds it out beside each call it makes from
then on, and refuses a call that some order of the two takes to a bad state, a value a `fresh` rule
or the task holds fresh that was read before the lost call may have acted, and the run's own end
where an order leaves a policy broken past it. The refusal says so, `a call to walk_to no answer
came for may act yet`, and `Refusal.lost` names the tool. A call to a tool `tools.json` maps to it
under `"settles"`, as `{"stop": ["walk_to"]}`, ends it once it answers with a result; mapped with an
argument, as `{"stop_arm": {"move_arm": ["arm"]}}`, a stop of the same arm does, or one that names
none. So does a later attempt that answers where the library names the tool's idempotency key. A tool
of `"preempts"` is called whatever the lost call may do after it. `run_on_server` raises `UnansweredError` with `over` true where the server answered the
call and its outcome is not read, and such a call acts no more. A
call a server answers with its state alone is sent again by the client that made it, a call of
several rounds (MCP 2026-07-28, Multi Round-Trip Requests): the run and the proxy hold each later
round to the policies, as they hold the first, and send none once a policy refuses it. The state says
that the server works on, so the call may act between two rounds, and one whose rounds run out, or
whose caller leaves, is a call no answer came for. A call
its caller does not send, as `run_on_server` sends none whose arguments hold a number the SDK
writes as `null`, is raised as `UnsentCallError` and ends the run refusing its arguments, enforced
or not, since no call was made. A run holds values, never the objects a tool or a caller keeps. Each
input and each result is copied before it is checked, and each call is given a copy of its
arguments, so a tool or a caller that writes in such an object after the check changes nothing the
run sends, tests or returns. The copy takes what the object stores, as valgebra reads it, into
Python's own `dict`, `list`, `str`, `int` and `float`, so no method of a subclass answers for it. A proof of a program holds over the contracts, so
a tool answering outside its own contract is the case a run must not pass on. With `enforce=False`
the runner records every break and goes on, a diagnosis rather than a guard. `blame` names why a run
broke: a proven program breaks only where something it rests on fails, a server returning outside
the output schema it declares, a schema inferred from observed calls not holding, an error
outlasting a retry's attempts, a policy's state lapsed before the call that needed it, which is the
caller's timing, or a call no answer came for that may act yet, which the proof takes as answered;
an argument record, a flow rule, a policy its calls break, a rule of the task or a
returned value breaking in a proven program is a defect to report, and in an unproven one its own unproven link. A run reads a
policy's lapses by a clock, at each call, each result and its end: the one it is given, or one
counting the time the host is suspended where the platform has one. A lying annotation and
a wrong mined type break no check a run can see. `valgebra_planning/proxy.py` holds the same checks
as an MCP server in front of another, for an agent no program governs: each call is answered with a
tool error naming the check it breaks, a policy's refusal with the calls that move it on from where
it leaves the run, and the paths of the value's first three failures, at most, each with the keyword it
breaks and what the contract asks for there, but never
the value or a key the schemas do not declare, so a refused result reaches the agent through no
error. A result that passes is answered with the checked value as its text, its JSON where the
server answered with structured content, each letter as itself, and with a block other than text only for a tool
`tools.json` names under `"nonTextBlocks"`, since a client hands a model the text and the gate
checks the value. A tool named there that declares no output schema, as the mcp SDK writes one that
returns an `Image`, answers the blocks named for it and nothing else. An error
the server answers reaches the agent with a fixed text naming the tool, or as written where its
text lies in the set `tools.json` names for the tool under `"errorTexts"`, and a protocol error
with the tool and the error's code, never its message. The proxy and `run_on_server` hold each result
to its contract, whose patterns read a text in time linear in it, and `servers.connect` builds a client that holds none to the schema its server lists. The SDK's own check
backtracks over a pattern the server wrote, on the loop that sends a stop: 24 characters under
`^(a+)+$` hold it 0.4 s, and each one more doubles that. A result with no structured content where the tool declares an
output schema is refused, as that check refuses it (MCP 2026-07-28, Tools), and where a caller's
own client makes the check, its refusal holds the value, so it is answered naming the tool alone. The SDK reads a number past the float range, as `1e999`, as
an infinity, which every set holding a number holds, and writes it as `null`: a call whose
arguments hold one is refused before it is sent, by the proxy and by `run_on_server`, naming where
as a failure's path is named, a result holding one is refused as one the gate does not read, and
a person's answer holding one is refused, so a server and an agent read only values held to the
checks. A call a policy reads holds the gate from its check to its
result, so each policy reads such calls in the order they act, and a call no policy reads waits on
none. A call to a tool of `"preempts"` or `"afterViolation"`, as a robot's stop, is sent at once,
past that order, since it must act while the call it ends is in flight, and no policy refuses it: a
stop refused stops nothing. A policy that reads both holds every state some order of the two
leaves, each call acting at a moment between its send and its answer, its result reached after it
(`valgebra_planning/_orders.py`). It does so wherever calls are out at once: a call no answer came
for, one that timed out, was canceled or whose connection closed, may act at any later time, until a
call `"settles"` says ends it, sent since, is answered. One whose server asks a person is out until
the answer, and acts no more before it; one answered with a state alone is out and may act, until its
next round is answered or such a call is. A call sent in order is refused where one of
those orders takes it to a bad state, or while one is held. A result is refused where the order the
gate saw, each call acting as it was sent, reaches a bad state by it. A bad state another order alone
reaches refuses no result: it is held until the calls are answered, and then dropped with a warning
in the log, `sequence may have been broken: in an order no answer rules out, calls that overlapped
reached bad`. A state that
lapses into a bad one while a call is out refuses the call's result, as a run refuses it, whatever
call was sent or answered since, and not that of a tool of `"afterViolation"`, which no policy reads.
A stop sent once the time ran out is answered. A call that
may act and waited in that order while a preempting call was made is refused, not made: it was
sent before the stop, which is the later word on it, as a robot's action server cancels every goal
accepted at or before a cancel's stamp
([ROS 2, `action_msgs/srv/CancelGoal`](https://github.com/ros2/rcl_interfaces/blob/rolling/action_msgs/srv/CancelGoal.srv)),
and the refusal says to send it again if it is still wanted; a read-only call is made. A fresh rule
keeps no value whose reading was out beside a call that withdraws it, between two rounds of it or
in one, since a server may have taken it in the first, and none read after such a
call no answer came for until one that ends it is answered. A refused call steps no policy, a call the server answers with
an error leaves each policy in the states before and after it, and one answered whose outcome the
gate does not read, its result refused or a fault met as it is read, leaves each in every state the
call may have reached, a transition reading its result taken possibly, before anything else reads the
call. One no answer came for leaves each there from then on, since it may act yet, and a call one
of those states would take to a bad one is refused, the refusal naming the call and each tool that
ends it. A flow rule reads a value's
source from equality with what a source tool returned, an assumption, and what another tool answers to a
call handed that value is of the same source, but for [a small number](#limits). With `only` that is the
grounding gate of Sah et al. 2026: an argument equal to no value its sources returned is refused,
and a value from a task input with it, since a proxy sees no task. An `only` rule with `fresh`
admits only a value its sources returned since the last call that may act, and one with `key` only
the latest value a source returned for a call taking the sink's call's value at the key. Of two such
calls out at once, as where one asks a person between its rounds, either may have read last, so the
rule admits a value both returned, and no other until the key is read again. Its listing is the server's, read once for the tools it lists and the
contracts its gate holds, a cursor the server names twice and a listing past `MAX_PAGES` pages
refused,
or, with `spell_out`, each input schema written with `type` and a one-value `enum` for each
`const` and a description for each `pattern`, for a chat template that drops either: a tool is
listed so only where valgebra proves the two input sets equal, and the gate reads the published
ones. Given a library, as `proxy --library` gives it, the proxy lists and holds the library's
tools instead, each one the server lists too, with the library's schemas, words and annotations:
the library is the copy of each tool a defense against a rug pull stores to compare a later
listing with (Shaikh and Montaruli 2026, §7.3), and where the server's parts from it, the proxy
holds the copy and names each difference when it starts, compared as sets
(`valgebra_planning.meaning.drifts`), so a schema spelled anew around the same set is no
difference. The words a schema gives a value are compared apart, at each place one may sit: a
description, a default, an example and a key no dialect names, as `x-unit`. A speed in cm/s and one in
m/s lie in one set, so no set tells of a unit the server changed.

## Limits

- **No record or list is built from held values.** `search_actions(filter={'username':
  r.username})` is refused where it is read: an argument is a held value whole or a JSON
  constant (`_argument` in `valgebra_planning/critic.py`). A flow rule reads one origin a
  binding (`flowed` in `valgebra_planning/verify.py`), so a record holding several values
  would need each held to the argument's rules, or a `sources` rule on the argument would be
  proven while an untrusted value passes inside it. Where the tool takes the field as an
  argument of its own, the held value is passed there: `search_actions(username=r.username)`.
- **A `try` holds one call.** Python sends a run of calls under one `try` to the handler from any
  of them, each binding before it held, so the reader would read one error block per call. Every
  program read so far has a plain spelling: a `return` after the `try` is the same program, and two
  calls are two blocks where the handler ends its path. One shape has none, a handler that runs
  out over two calls; the reader waits for a program that needs it before reading it.
- **A program runs at most 4096 paths** (`MAX_PATHS`). Each `if` whose sides run on into what
  follows doubles the paths, and the verifier may walk each, so twelve in a row are the most a
  program holds and a thirteenth is refused, naming the count; the planner's programs over the
  examples take at most five.
- **A verification reads at most 65,536 blocks** (`MAX_WALKED`). A call whose result a policy reads
  parts each path in cases, and a loop in a loop is read again for each state the outer one may be in,
  neither of which the text shows. Two paths that hold the same values, states and instances past a
  place are read on once, so twelve such calls in a row are 47 blocks and six loops nested about 230;
  paths that differ in what is read later are each read, since a join of the two could hold a value
  neither does. A program past the bound is refused, naming the line it stood at.
- **A path takes at most 128 tests, loops and handlers** (`MAX_DEPTH`). Each in a row holds
  what follows it, and the reader reads each block inside the one holding it, so a run of 331
  tests, each returning on one side and far inside `MAX_PATHS`, overflowed Python's recursion
  where it should have been read or refused; a program past the bound is refused, naming the
  count. Reading and verifying take about four of Python's frames a level, so 128 take about 530
  of the default limit, 1000. A reading from deeper in the stack than the rest leaves is refused, and
  so is a verification there, naming the line it stood at. Each call whose result a policy reads holds
  what follows it as a test does, so a path of about 300 such calls is refused at that line too.
- **A value is read at most 24 fields below a variable** (`MAX_FIELDS`), as `c1.order.lines`, and a
  deeper read is refused at its line. valgebra gives up a question on a JSON value nested 26 objects
  deep, a third of a second after it was asked, and the verifier asks several for a field no schema
  declares.
- **A path nests at most 8 loops and handlers one inside another** (`MAX_BLOCKS`). Python's
  compiler refuses blocks nested past a limit of its own, "too many statically nested blocks",
  and documents none: CPython 3.11 to 3.16 compile 20 loops nested in a function and 10
  handlers, a handler holding two of its blocks, and the reader read 22 nested loops, which
  none of them compiles. Eight hold at most 16 blocks, an `async def` one more, and a loop or a
  handler past them is refused at its line.
- **A program counts to at most 1000** (`MAX_ROUNDS`), the counts of loops over `range` one inside
  another multiplied. The count is all that bounds how long a run of the program goes on, and a run
  makes each call; past it a program is refused, naming the count its loops come to.
- **A program writes at most 1024 calls** (`MAX_CALLS`), counted in its text.
  The verifier holds what a path returned at each call it walks and copies it there, so its walk
  grows with the square of a path's calls; a program past the bound is refused, naming the count.
- **A constant nests at most 32 levels** (`MAX_NESTING`), and **a program's constants hold at most
  10,000 JSON values and keys** (`MAX_VALUES`). valgebra compiles no set past 128 levels or
  100,000 nodes, an array two levels a level and a value two or three nodes, and the verifier
  meets a constant with the set of the value it is tested against and joins a call's constants
  into one record; past either bound, a 64-deep array or 40,000 values, the compiler's own error
  escaped the critic. A constant past the depth is refused at its line, and a program past the
  count naming it, so `repair` hands either back as any program error.
- **A proxy reads no text a tool declaring no output schema answers.** Such a tool's result is
  answered as the server wrote it, but where `"nonTextBlocks"` names the tool, so its text reaches an
  agent held to no contract, and a
  result field any string fills reaches it inside the checked value: enums, and patterns anchored
  at both ends, on the output schema bound what an agent reads, as they bound what a plan means.
- **A flow rule follows a value through calls, not through a server's store.** A tool that saves a
  text and one that reads it back share no argument, so what the second returns carries nothing of
  the first's: name the reader among the rule's sources. An error a tool answers with is no value,
  so a branch taken on one tests nothing. Under `only`, a source that returns what it was handed
  makes that value its own: name as a source a tool that looks a value up, not one that repeats it.
  `check` notes a source that returns an argument it takes, proven where `"echoes"` names the field and
  undecided where the two have one name, unless a second `only` rule says what the source may be asked
  about.
- **A proxy follows no small number through another tool.** Two small numbers are equal by chance, a
  page and a limit of 1 (Guo et al. 2022, §7.4), so what a tool answers is of a rule's source where
  the call hands it a value of that source that is a text, an integer past 1000, or a decimal whose
  digits, read as an integer, pass 1000. A marker anyone may stick on a box reads 17, and the box's ID
  that a second tool answers for 17 reaches the grasp. Name that tool among the rule's sources, or
  write the rule with `only` and the tools that may name an object. The critic and a run follow the
  reference, whatever the number.
- **A call that asks a person is taken to act no more until the answer is sent.** Each round of a call
  is a request of its own (MCP 2026-07-28, Multi Round-Trip Requests), and the protocol says nothing of
  the work between two. So a distance measured while a walk asks whether to go on is a fresh one, and
  the grasp that takes it is admitted. A tool that still moves the robot answers with its state alone,
  which the gate holds as a call that may act, and asks once the robot stands.
- **A privilege update holding `\d`, `\w`, `\s` or `\b` is undecided.** Progent's runtime reads a
  string restriction and a schema's `pattern` in Python's dialect, which parts from ECMA-262's at
  `$`, `.`, `\d`, `\w`, `\s` and `\b` without a refusal. An update is a narrowing only where it
  is one read both ways, `.` and a `$` ending a branch written with Python's meaning; Python reads
  the other four over the Unicode tables of the interpreter running it, which no pattern written
  in ECMA-262's carries, so a pattern holding one, or a `$` something may follow, leaves a
  narrowing undecided. A set, a note and a program held to a policy are ECMA-262's, so a program
  held inside a policy here may be refused a call by Progent's runtime.
- **A range of integers inside an array, a record or a policy's guard lies in no list of its
  numbers.** valgebra decides such a set over the values Python holds, an instance of a subclass of
  `int` among them, so an array of integers from 1 to 3 is refuted where an array of 1, 2 and 3 is
  taken, and the note says that no JSON value tried lies outside. A loop passing each item is proven.
- **A privilege update from listed numbers to a range of them reads as an expansion.** Progent's
  runtime reads JSON calls, and valgebra-jsonschema reads an instance of a subclass of `int` or
  `float`, which no JSON call holds, as `minimum`, `maximum` and `multipleOf` hold it and as
  `enum` and `const` do not. So the integers from 1 to 1 in place of 1 and 2 narrow the calls a
  runtime reads, and read as an expansion with no call shown: an approval asked for a narrowing,
  never a call admitted. It belongs to the companion's reading of `const` and `enum`. A pattern
  of listed strings in place of the list reads as the narrowing it is.
- **Types are the specification.** A slot whose schema admits any string, as an unasserted
  `format` does, takes any string, and a library with `"assertFormat": true` reads `format` as an
  assertion, so a `uuid` slot takes a UUID and free text reaches it only under a test. A validator
  may be told to assert it (JSON Schema 2020-12 Validation, §7.2.1), so a server may refuse what an
  unasserted slot takes. Where a link would not be proven with each `format` asserted, the value's
  own among them, `Link.assumed` names it, `Plan.assumed` lists it and a critique notes it: "no
  validator asserts the `format` of grant.loan, which 'open' does not hold". A format the companion
  asserts by no set is named nowhere. Distinct schemas, patterns, enums and ranges are what make a
  plan mean what it should, and mined types narrow what observations support.
- **A plan tests a guard by one named set.** It joins no two of them, so a guard they decide only
  together, a distance and a fence each under its own name, is one its reason names: name the set of
  both, or write the program, which `critique` proves on two tests.
- **What is not modeled.** Side effects beyond the calls a policy reads, the readings a task's
  `fresh` holds stale after a call that may act, and the reads a library's postconditions declare; a field or an item inside a resource with an `$id` of its own that refers into that resource,
  which the walk resolves from the document's root and so reads as any value, a gap the
  companion's reader of the whole schema closes; a field whose record's `properties` do not declare it, which takes any JSON
  value, as one an `anyOf` below a result's root alone declares; and a program the planner writes
  holds no constant but those its task fixes, reads a result to three levels, tests a key only
  toward a field that meets the goal or an argument, on the side lacking a key tests another of the
  result toward a goal and none toward an argument, and holds one only where every value lacking the
  keys tested carries it, writes no loop, over an array or a count, and
  writes an optional argument only where its task fixes it or an input the task requires read fills
  it, its reason naming one a policy's guard waits for, and keeps the first program each opening of its search reaches only where valgebra proves a
  return of it reached, so an opening whose program valgebra leaves open past its tests has none.
  A program written elsewhere may do
  each, and each is checked like any value. Where the search finds no program and a field past those
  levels meets the goal, the reason names it. It tests a key only of a value valgebra proves an
  object, since `in` reads an array's items, a string's text and no null, and of a value whose schema
  lists members beside an object, the members alone, where valgebra proves every other value an
  object: a value that may be a record or a string is tested on neither, and the reason names a
  field of it that meets the goal. A task fixes the constants its
  intent gives in `constants`, as the action a confirmation asks about: the planner writes each
  where its argument is, required or not, the verifier holds every call to the tool to it as
  JSON values, a literal `1.0` holding a constant `1`, and refutes one leaving it out, since the
  tool then reads its own default, and a flow rule judges it as the literal it is. A constant
  holding a number Python reads as an infinity, as `1e999`, is refused, since no program writes it
  and the critic refutes `inf` where one does. A choice the
  planner should not make, as which hand grasps, is a task input, typed by its enum.
- **No Python door.** A tool is read from the JSON Schema its server publishes, never from a
  Python function's annotations. Where a call travels as JSON, the MCP SDK, FastMCP and the
  OpenAI Agents SDK publish that schema from the same annotations, so a second reading adds no
  tool, and it disagrees with the published one where Python's equality is kept: valgebra's
  `Literal[1]` refuses `1.0`, which `{"const": 1}` holds, so a program proven over one reading
  can be refuted over the other. A tool called with Python values, a tuple, a dataclass or a
  `datetime`, lies outside the seven kinds of value `json.loads` returns that the cells
  partition (`KINDS` in `valgebra_planning/cells.py`), and would need an abstraction over
  valgebra's whole universe, not a reader. Refused until a consumer calls tools with Python
  values under no published JSON Schema.
- **Verify before retry reads the declaration, never the world.** Whether a call acted is never
  seen, so the runner checks no `"when": "acted"` postcondition, and under delayed visibility,
  where the read reports an effect absent that holds, the call is made twice: the assumption
  the proof names. On the path where the read rules the effect out, each policy is still read
  in the states of both sides, so a policy a second call would break there is reported possibly
  broken.
- **An idempotency key is read in a `retry` alone.** A call written again in its own error block with
  the same key is a second call to every rule, and so is one a client makes again through a proxy,
  which steps each call it is sent.
- **The planner writes the block for one key alone.** Where an acted postcondition's `shows`
  requires one key, `{"required": ["label_id"]}`, and the read may lack it, a weak program
  answers the call's error with the read, retried on its own error or handled where its tool
  refuses, `if "label_id" in c1:`, the field it opens returned or passed on, and on the other
  side the call made once more with a stop on its error, within the calls and tests the failed
  call's own step leaves, as any error block. The read and the second call are held to what any
  call is, so none is written where the read's arguments do not take the call's values, the
  task fixes one of them to another constant, or a flow rule refuses either. Any other `shows`
  gets no block, since the language writes no other test whose side valgebra proves outside it.
- **The planner reads no postcondition on a call that returned.** Its search holds each value
  in cells of sets fixed before it starts, among which no postcondition's `shows` is, so a
  program resting on one, a read after a walk that arrived, is written, by hand or by a model in
  code mode, and proven by the critic.
- **The ranking weighs one program a first call and a bound.** From each tool the start may call
  first, the first weak program the search finds within the bound is compared, and where it takes
  every step of the bound, the first within each fewer steps while that ranks no worse, so another
  within the same bound whose stops leave fewer cells uncovered is never weighed, nor a shorter
  one where the program takes fewer steps than its bound: the order the search tries calls and
  tests in decides it, as it decides which strong program comes first: one program a first call is
  weighed at the start and at each side of a test, one side is swapped at a time, and what follows a
  call, a block run on its error among them, is the first the search finds. A program stopping on
  fewer values, written by hand or in code mode, is checked by the critic like any other.
- **A side a test leaves stops where a weak program could go on.** Past a test of a key or of a
  field's members, the side lacking the key or outside the members takes a strong program, a test
  of another key, or the stop, and calls on toward the goal only where a policy holds an obligation
  open. Going on would reach the goal wherever the stop does and more (Aminof et al. 2026, §2.2),
  but the search returns the first program each opening finds, and a side going on makes a program
  of a branch tried first, which stands before one the ranking puts first: past a read of a
  shipment, a plan would read it before shipping and ship where it finds none, three calls where no
  tool errs where shipping at once makes two. A program going on there, written by hand or in code
  mode, is checked by the critic like any other.
- **A stop is not a question.** Each weak plan of the parcel library stops on a value a tool
  returned, a parcel's state or country. Asking the user for one inside the set the next call
  takes would put a value they make up where the tool's must be: the integrity leak a flow rule
  with `only` refutes. A stop on a task input says the task admits inputs no tool takes, which
  its input schema fixes before any run; after an error of a call given no value, it says only
  that the call erred, as the error of a call left bare does.
- **A stop is not replanned.** The cells are exact for every argument set, so a run's value in
  a stopped cell meets no argument the search did not try: a plan from the run's values gains
  only past the depth bound, which a larger bound gives, or where valgebra left a cell
  undecided. From every stop of the parcel library, its values held as constants, no plan exists
  at depth 8. A resumed segment would also have to start from the run's policy states and keep
  each held value's origin, or a flow rule would no longer see it.
- **A policy carries a value from one call to another by `per` alone.** With none, a rule about one
  parcel across two calls is read as one about any two, so a program approving one parcel and
  booking another passes a rule that a booking follows its own parcel's approval. That one call
  takes the value another returned is a flow rule with `only`. A policy naming an argument in `per`
  holds an instance for each value of it, the parametric monitoring of Roşu and Chen 2012, so
  the runner and the proxy refuse a booking of a parcel no approval was for. One naming several,
  `["object_id", "person_id"]`, holds an instance for each tuple of their values, and a call giving some of
  them is an event of each instance holding those: a mug put down takes back each yes for it, whoever it
  was for. The walk holds the
  instances too, told apart by the names holding each value: a grasp of the object a yes
  was for is proven, one no yes came before refuted, and one of an object read after the yes,
  which may be another, undecided, as two names of one set may hold one value. A test tells two
  names apart on its own side alone. A loop's items are told from one another where its array's schema
  says `"uniqueItems": true`, so opening each of them once is proven under a rule that each opens
  once; a field of the items is not, as two of them may share it. Past six names, and
  in the copy whose lapses come due, it holds the policy as one set of states. The planner holds
  the instances alike, so it asks for the yes on the object it then grasps. `per` reads the
  arguments of a call alone, so a call returning the value, as a grasp returns the `grasp_id` a
  release takes, is a call on every value: a rule that nothing is released that was not grasped,
  with `"per": "grasp_id"`, passes the releases of two grasps held at once, where the same rule with
  no `per` refuses the second. It passes the release of an id no grasp returned too, which a flow
  rule with `only` refuses, and a second release of one id while another is held, which neither
  refuses. A proxy reads no
  pending state: MCP 2026-07-28 has no session, and a proxy sees no
  end of a task. `check` notes a policy with no `per` two of whose tools take an argument of
  one name, and not one whose `per` is `null`, which states that one instance reads every call. A second argument
  the refused call and the one that admits it share is noted beside a name, and not beside a list.
- **A set does not say where a value came from.** A value is passed wherever its set lies inside
  an argument's, or past a test where the two meet, so a label a task takes as any text fills a
  grasp taking any text, and a label of an object's form passes a test into a confirmation's
  object: a program may grasp the label where it confirmed the object it detected, or confirm
  and grasp the label before it detects anything, every link proven. A flow rule with `only`
  holds the argument to the tool that retrieves it, and the plan then grasps the object it
  detected at every bound. `check` names no input so: an input is as often the value an argument
  is meant to take, as a parcel's tracking number is. A goal says as little: a program that
  returns the label past a test leaving it inside the goal is proven, the planner writes none, and
  `check` names the input. No rule reads a return, so a last tool the answer is handed to holds
  it ([recipe](recipes.md#an-answer-held-to-the-tool-that-made-it)).
- **A proof reads no time.** A program is walked before it runs, so a policy's lapse is taken by no
  walk and no search: a link that needs one not to come due is proven under the timing it names,
  which a run and a proxy hold by their clocks, and a late call is refused there. A lapse is a
  time in the world, so where none is given the clock counts the time the host is suspended:
  Linux's `CLOCK_BOOTTIME`, as its `CLOCK_MONOTONIC`, `time.monotonic`, counts none of it
  (clock_gettime(2)), and macOS's `CLOCK_MONOTONIC`, which goes on while the system is asleep.
  Elsewhere it is `time.monotonic`, which on Windows reads QueryPerformanceCounter from Python
  3.13 and GetTickCount64 before it; whether the first counts a sleep is not established here.
  No option names another clock: a host's others count less of the world's time, or jump. A
  proxy's clock is its process's, so one started again holds no state of the last; a lapse is
  read at each call, and
  one that comes due while a call is under way withdraws nothing from it; and where calls out at once leave open when a state was entered, every state they may leave held is held.
- **A call is given no input, and a person's answer is forwarded only where a library says.** A
  server may answer a call by asking for input: an elicitation, a sampling, its roots, or an
  interaction it waits on, MCP 2026-07-28's `input_required`. The runner gives none, so the call
  fails as a tool error, which an error block takes or which ends the run: a value a user or a
  model supplied there would reach the call held to no contract the program was proven against,
  the leak a stop answered by a user would be. The proxy forwards to its client a request for a
  person's answer, a form or a URL, for a tool `tools.json` maps under
  `"forwardsElicitation"` to the answers a form may ask for and the URLs a person may be sent to,
  as a robot's confirmation asks the user a yes or a no. A form is forwarded only where valgebra
  proves every answer it admits inside the library's, both read closed: read open, a form asking
  for a key beside the yes would lie inside a library's yes or no, and so would one asking for
  that key alone that admits no other key, since `properties` holds of a key only where a record
  carries it (JSON Schema 2020-12 Core, §10.3.2.1). A URL is forwarded only where the library's set holds it; the page it opens may
  send the person on, which no check here reads. MCP types a form as asking for non-sensitive information
  (MCP 2026-07-28, `ElicitRequestFormParams`) and nothing else holds an upstream to it, and the
  person's client names the proxy as the server asking, so each forwarded message opens with a
  sentence naming the server behind the proxy and the tool. A server relies on no capability a
  client leaves undeclared (MCP 2026-07-28, Basic, the per-request protocol fields), and the
  proxy is a client of the one side and a server of the other: each call it sends declares the
  modes the library forwards among those the agent's client declares for that call, so the
  server learns before it acts that no person can be asked, and a request of a mode that client
  leaves out is answered with error -32021 naming it, never forwarded. A server of an older
  protocol asks by a request of its own, which names no call the proxy holds: it is told that no
  one can be asked. The round may have acted and heard what the call returns, so each policy holds the states before
  and after it; the server's state travels unread inside the proxy's,
  which the mcp SDK's request-state boundary seals under a key the process alone holds and binds
  to the call, the principal the token names, its client, issuer and subject, and an expiry; and
  the answers that resume it reach the server only inside the schema each form asked under, read
  closed, its `format` asserted, and a decline or a cancel only with no content. The round that resumes it retries the request its first round made (MCP 2026-07-28), so the
rounds are one call to every policy, out from the first to its result. Asking, it acts no more until
the round that answers is sent, and what it returns past a stop may be a yes it heard before one, in a
round its state carries or from the person asked: each policy holds every order the call and its result
may take beside the calls made since, so such a yes admits no act after the stop, and one asked for
after it does. That round is held to the contract, the flow rules and those orders, and
it is refused past a stop made since, which ends the call. A request is answered once, within the ten
minutes its state is sealed for, after which the call ends as one that answered with an error. Any other request is answered with a tool
  error. A form's answer is the client's to give, and no text of MCP keeps a client's model from
  giving it; a URL keeps the answer off the client and the proxy alike, so a consent no steered
  model may give is asked by URL.
- **A proxy given a library holds the library's input alone.** A call the library admits and
  the server's listing refuses is sent, and the server, which MCP has validate every tool input
  (MCP 2026-07-28, Tools, Security Considerations), answers it with an error, which leaves each
  policy in the states before and after the call. Holding the meet of the two inputs would
  refuse such a call at the gate, with a reason naming a keyword of a document no plan read, and
  would let a listing read at the start, the thing a rug pull changes, shape what the gate
  admits. The proxy names each such tool when it starts, with a value the server's listing
  refuses, and so does `check --server`.
- **A gate served to many clients is one gate.** `valgebra-planning proxy` serves the agent that
  starts it over stdio. The mcp SDK serves the same proxy over HTTP to every client its settings
  admit ([the proxy over HTTP](code-mode.md#the-proxy-over-http)), through one gate: a policy reads
  the calls of all of them, and a flow rule pools what each was returned
  ([one gate](code-mode.md#the-proxy-for-an-agent-whose-program-is-not-seen)). `GateMiddleware` puts
  that gate inside a server ([the gate inside a
  server](code-mode.md#the-gate-inside-a-server)), where it reads the tool calls alone: the
  server's resources and prompts pass it by, and so does what a tool asks through its session. A policy or a flow
  rule naming `"scope": "principal"` holds each principal apart, the client, issuer and subject
  its token names as the mcp SDK reads them, a subject among its claims read there: two operators'
  consents do not mix, and nor do two agents' of one operator, since each agent is a client of its
  own. A token names its subject (RFC 9068, §2.2), and an introspection may leave it out (RFC 7662,
  §2.2). Two people signed in through one client would then be one principal, so under such a rule
  a call whose token names no subject is refused, and so is a call over HTTP that nothing names: a
  host that reads its tokens before the SDK does leaves every client nobody. Such a host names the
  caller itself, by the `principal` of `read_proxy`, and so does one whose customer is more than the
  person a token names. The answers to a forwarded question are taken from the caller it was asked of. A principal is held while a later call could tell:
  one whose policies hold what a new principal's would, as one who said yes and walked, is dropped,
  since the instance a new one starts reads every later call alike (Roşu and Chen 2012, Cor. 4), and
  one who read a customer's record and waited is still refused the mail. Every principal's calls
  reach the one server, so a bad state any principal's instance holds still stops every call, and
  a call that may act withdraws every principal's fresh values. A host whose server treats each
  principal apart says so by `apart`, and each has a gate of its own: a rule of theirs reads their
  slice of the calls alone (Roşu and Chen 2012, Def. 11), so one is stopped, delayed and outdated by
  their own calls and by no other's ([a gate for each](code-mode.md#a-gate-for-each-customer)). No proxy
  can check that the server does. No session keys
  either: MCP 2026-07-28 leaves state across calls to handles a server mints as tool arguments,
  which would change the signatures the proxy lists. A gate lives in one process, and its rules read
  the calls made there, so a server run as several processes sends one principal's calls to one of
  them, or holds contracts alone, which read one call each. The proxy serves tools alone: the
  server's resources and prompts reach no client, and nor do its instructions, a text it may change
  at any opening. A library writes the agent's own under `"instructions"`, and a server that gives
  some where the library gives none is named as the proxy starts. Authorization is the server's that
  serves the proxy, as MCP 2026-07-28 has an HTTP server authorize: a token's audience and expiry,
  and the Host and the Origin of a request. Which client holds a value is read by no rule, so a
  value one client was returned grounds another's call.
- **Search bounds.** Six calls and tests a path by default, and the first 16 bindings of a call,
  those that exchange two values of one result nothing but their names tells apart counting as one.
  `plan` takes another depth, and so do a task's `depth` and the command line's `--depth`; `plan`'s
  may be 0, which plans a return of a value the task holds or no program. The states a search
  expands grow with each step of the depth, about fourfold for the robot's confirmed grasp, and with
  each tool whose result may fill an argument of another or the goal; `plan(..., expand=20_000)`, the
  command line's `--expand 20000`, stops the search toward each goal the task names once it expanded
  that many, the same ones on every machine. A program found by then is returned, and with none the reason says the states were spent and what was being sought, and
  nothing of whether a program exists. A strong program is sought up to the whole depth before a
  weak one is, so a smaller depth may find a weak program where a larger one spends the states. A plan with no program
  says why in `Plan.reason`, which claims no program but of those the search writes, `no program the
  search writes`, and under `weak=False` no strong one, `no strong program the search writes`: one
  looping over an array, which the search does not write, may reach the goal. Where each program
  the search writes returns on no execution valgebra proves, it says none of them `returns on an
  execution valgebra proves`, and names one's return, the values tested on the way, and whether
  valgebra proves no value meets those tests or leaves that open. Where the count of steps to a
  return the search reads is none from the start, on every pass toward each goal the task accepts,
  no path the search writes returns at any bound (Canonaco et al. 2026, §5.4), and the reason says
  no deeper search finds one, whatever the bindings. Otherwise the bound cut a path short of the
  goal, and whether a deeper search finds one is not known, or no path reached it, so none does
  from the bindings the search tries. `Plan.cut` counts the paths cut, which follows the
  calls the search tries and what its memo keys on, and so moves with its speed; the reason's words
  do not. It also names each argument of a tool the goal needs that no tool's result guarantees a
  value for, which a task input fills only under a test, as a free-text name tested into
  `left|right`, or which no value the task holds meets, naming apart the two: the planner writes no
  constant, so such an argument wants a task input of its own. The goal needs a tool whose result
  meets it, callable or not, and one whose result fills a required argument of such a tool that no
  input fills, so an argument of a tool that could only fill what an input already fills is not
  named. It names apart those of a tool only a policy names, whose results lead to no goal, and each
  result field that meets the goal and lies outside it, and lists no members a test into the goal
  could name, and each whole result that does and that no test of its fields puts inside. It names each flow rule that refuses all a required argument may take, with those values,
  and why no test puts one in the rule's endorsed set. Where a policy waits for a call to one of its tools, as a yes before a grasp, it names
  that call's arguments no value fills too, and that the task may fix one among its `constants` or
  take an input that fills it. It names each form a program written elsewhere may take and the search does not
  write, a claim of the library at every bound: a field of an item of an array a callable tool's
  result holds that meets the goal, `f.items[].label`, since the search writes no loop; a guard on
  a result that lists no members, that some results of its tool alone meet and that no set the
  library names proves met, past which a policy allows a tool the goal needs that it refuses before,
  or proves unmet, where it refuses one it allowed, as `{"required": ["approved"]}`, which the search takes possibly at most; and an
  optional argument of a tool the goal needs that takes no call without one, which only an input
  the task does not read fills, naming the input, since the search writes an optional argument
  from an input the task reads alone.
