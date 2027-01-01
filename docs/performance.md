---
description: What verifying and planning cost, how to count it, how to spend less, how the speed is made, and what is measured and not taken.
---

# Performance

What a verification, a plan or a critique spends is the questions it asks valgebra, so a call is
made cheaper by asking fewer, cheaper or already answered ones. A count moves with the machine,
the interpreter and valgebra's release, so none is written here: one command prints each, and the
release notes give a version's beside the one before. The times a limit is stated by, under
[Limits](#limits), name the versions they were read with.

## Counting a call

```bash
uv run --no-sync python tools/perf.py
uv run --no-sync python tools/perf.py verify:parcels:1 mistakes:parcels:1
uv run --no-sync python tools/perf.py --first
uv run --no-sync python tools/perf.py --against /tmp/last1
```

`tools/perf.py` counts the instructions of one call under cachegrind, so it needs valgrind, and a
loaded machine reads the same count as an idle one. A case names a function, an example and one
of its tasks: `verify:parcels:1` verifies the program the planner finds for the second task of
`examples/parcels`. `--against` counts the same case in an environment holding a release, made as
[the releasing page](https://github.com/ppigazzini/valgebra-planning/blob/main/docs/dev/releasing.md#the-order)
makes one, and each count is then read against the first environment named.

Seven readings tell different things:

- **A call among many** on one library, the default: what an agent's loop or a critic in its
  repair rounds spends on each program.
- **The first call** on contracts just read, with `--first`: what a command spends on the first
  program it reads.
- **Programs with mistakes**, the case `mistakes`: the planned program with a line's fields and a
  line's test edited, most of them refuted. A proof asks one inclusion a link, and a refutation
  looks for a value besides, so a library whose programs verify cheaply may refute dearly.
- **A call held to its policies**, the case `gate`: what the proxy checks of a call and its result
  once a session named a thousand objects, so a check that reads each of them shows.
- **A call refused**, the case `refused`: a call whose arguments are each null, which the proxy
  answers with the keyword each breaks. A model that repeats a malformed call pays it each time.
- **A program run**, the case `run`: the planned program on tools that answer at once, so the
  count is what `run` adds to the tools' own work, its copies and its checks.
- **A module imported**, the case `import`: a module of the package and each it loads, from their
  bytecode. A command pays it at every start, and no count of a call shows it.

A count is the difference of two runs, of 5 and 15 calls where `CALLS` in `tools/perf.py` names no
other pair, so start-up and the reading of the library cancel. Both runs are given their call count
in six digits, `DIGITS`: a count in fewer is a string of another size, so the two runs lay the heap
out apart, and the work before the first call, the gate's thousand objects above all, costs each
run its own. On CPython 3.15.2, with each count in its own digits, the same tree started five ways
(perf.py's worker, and `runpy` alone, after one import, after two, and after building 5,000
strings) reads the gate's call at 0.72 M to 0.91 M instructions, and a call verifying no program at
-372 to 4,748; in six digits it reads 0.746 M to 0.747 M, and 740 each time
(`test_the_two_runs_of_a_count_differ_in_their_call_count_alone_in_as_many_digits`).

Two more things would cost the two runs apart, and the tool takes both out:

- **Bytecode.** An environment just installed holds none, and a program running in it writes some.
  Where one starts between the two runs, `tools/regressions.py` say, the first compiles the modules
  the second reads: `render:parcels:0` counts -18 M instructions, where it takes 0.10 M. A run of the
  case before the two writes what both read
  (`test_both_runs_of_a_count_read_the_bytecode_a_run_before_them_wrote`).
- **The collector.** A collection inside a first call walks the young objects of start-up, which are
  more in an environment holding more: the first plan of `plan:bookings:0` counts 23.4 M beside the
  documentation's packages and 22.9 M beside the lock's alone, from the same sources. Each run
  collects before its first call, and the two then count within 0.01 of each other, the package
  installed or editable (`test_a_run_collects_what_the_setup_left_before_its_first_call`).

A run of more calls that executes no more instructions is refused, with exit 2, as every count the
tool cannot take is.

A count reads no cache and no branch. Where a time is the claim, it is read in environments
taking turns, as the releasing page says.

## What a call spends

valgebra decides an inclusion in one of two ways, and
[its own page](https://ppigazzini.github.io/valgebra/guides/performance/#what-a-relation-between-two-validators-costs)
gives both costs: by a rule, read off the two schemas' shapes, or by the set representation,
which builds automata and costs orders of magnitude more. Membership of one value walks the value
and enters neither. The questions of this package fall so:

| The question | Asked of valgebra as | What decides it |
|---|---|---|
| a value inside an argument | an inclusion of two schemas | a rule, mostly |
| a value inside a target after a test left it out of a set | an inclusion of a difference | the sets |
| whether a path past its tests is reached | a meet of a whole record and each tested field, not empty | the sets |
| whether a drawn value is a witness | the same meet, with the value at its field | the sets |
| whether two sets share a value | a meet, not empty | a rule or the sets |
| whether a tool returns | its result's set, not empty | a member valgebra builds, mostly |
| a listed constant inside an argument | membership | one value |

So the recipe is the same everywhere below: a concrete value before a set, a rule before the
sets, and an answer once.

## Spending less

- **Read a library once and hold it.** A contract keeps what is found in it, the slots of its
  declared fields, the values its schema lists, some members of each slot and the values a seed
  draws first, and a second reading of the same listing finds each again. A process that answers
  many programs calls `read_library` or `read_contract` at its start.
- **Verify a program in hand rather than plan one.** A plan cuts the library's predicates into
  cells and searches, then verifies what it finds. Where a model wrote a program, `critique` or
  `verify` reads it, and a repair round costs one more of the same.
- **Pass only the rules a program is held to.** A policy makes the walk build each call's argument
  record, a flow rule or a task's `reads` makes it keep what each call was given, and
  postconditions make it read what each result shows. With none, it does none of it.
- **List a field's values where they are few.** The members of an `enum` or a `const` and the ends
  of a range are read off the schema, and a value for a `pattern` is drawn from it and checked
  against its set at the first call that needs one.
- **Give a task its `depth`.** The search deepens until a program is strong, so a task no strong
  program meets is searched to its bound, and then once more for a weak one.

## How the speed is made

Each technique below changes how an answer is reached and never an answer valgebra gives. Where
valgebra leaves a question undecided, a value found may answer it, since a value is a proof. A
test holds the cheap reading to the one it stands beside, or counts the questions it leaves
unasked, and is named with the code that owns it.

### Sets and contracts

- **A question is asked once, by its sets.** `meet`, `inside` and `sides` in
  `valgebra_planning/contracts.py` keep their answers by the validators they were asked of, up to
  a bound: valgebra compares validators by value and equal ones denote one set, so the search,
  the cells, the verifier and the notes of `check` share an answer, and so do two readings of one
  listing (`test_a_test_s_sides_and_an_inclusion_are_those_asked_afresh`,
  `test_a_library_planned_over_again_asks_no_pair_of_sets_again`,
  `test_a_program_verified_again_asks_no_difference_again`).
- **A slot keeps what is read off it.** The slot of a declared field, the values a schema lists,
  the keys it declares, some of its members and the first values a seed draws are found once
  (`Slot.below`, `listed`, `declared`, `members`, `stream`). An undeclared key keeps nothing, so
  the schema bounds what a program can make a slot hold
  (`test_a_declared_field_s_slot_is_read_once_and_an_undeclared_one_is_not_kept`,
  `test_a_slot_s_kept_draws_are_those_a_seeded_stream_draws`).
- **A constant's set is kept by its text.** `listed` keeps the set of a program's constants by
  their JSON text, in which `1`, `1.0` and `true` are three texts, where Python finds one equal to
  another (`test_a_listed_set_is_the_enum_s_whether_its_text_was_read_or_not`).
- **A contract's schemas are read once.** What each place of a tool may hold that no contract
  bounds, and each keyword a schema's draft ignores, which `check` notes, are kept with the
  contract by its identity, the contract held, up to a bound (`_said` in
  `valgebra_planning/meaning.py`), so a `findings` call past the first draws no string and asks no
  set again: it takes 0.07 of the instructions on the parcels, 0.05 on the bookings and 0.18 on the
  robot's library of one reading both schemas
  (`test_a_contract_s_result_is_read_once_and_kept_with_the_contract`). A side of a place one
  probe string lies outside of is settled by membership, with no pattern compiled and no
  question asked (`test_a_side_a_probe_lies_outside_of_is_settled_without_asking`).

- **One scan of a document says which walks it needs.** `_scan` in `valgebra_planning/meaning.py`
  reads each schema object of a document once, for the names it holds and the keywords it writes. A
  document of keywords draft 2020-12 always reads has none its draft ignores, so the companion is not
  asked for them; one that writes no `format`, no `const` or no number, or requires no name but those
  it describes, is not walked for that note; and a first `findings` call takes 0.94 of the
  instructions on the parcels, 0.92 on the bookings and 0.88 on the robot's library of one that asks
  the companion for each
  (`test_the_keywords_read_whatever_stands_beside_them_are_those_no_draft_ignores`,
  `test_a_schema_read_from_its_keywords_is_neither_walked_nor_drawn_from`).
- **A schema a library writes is read once.** The names and the ignored keywords of a goal, a guard or
  a named set are kept by the schema's identity, the schema held, up to a bound (`_wrote` in
  `valgebra_planning/meaning.py`): a `findings` call past the first takes 0.75 of the instructions on
  the parcels, 0.60 on the bookings and 0.64 on the robot's library of one that reads each again
  (`test_a_schema_the_library_writes_is_read_once_and_the_kept_are_bounded`).
- **A target is asked once what no result can change.** A result meets a target through a key its
  schema does not declare only where the target holds a record, and most arguments are a string or a
  number. So `findings` asks each target that once, and each result only of the targets that do: a
  first call takes 0.90 of the instructions on the parcels and 0.92 on the robot's library of one that
  asks every pair, and one past the first 0.53 and 0.87
  (`test_a_target_that_holds_no_record_is_asked_of_no_result`).

- **A document is walked once for its draft.** `upgrade` walks a document for each schema inside it
  that declares an older draft, and a `Compiler` walks it again unless it is told that walk is made.
  `_reader` and `_document` in `valgebra_planning/contracts.py` tell it (its `nesting_read`),
  for a tool's schemas, a task's inputs and goals and a named set: reading a library takes 0.97 of
  the instructions of one walking each document twice, on the parcels, the bookings and the robot's
  alike (`test_a_document_is_walked_once_for_a_draft_named_inside_it`).
- **A pair of sets is asked once in a reading.** The tasks of a library hold inputs of a few sets and
  return a few goals, and the arguments that name one object take one set, so what a test of an
  input for an argument leaves inside the goal is kept by those sets while `findings` reads the
  library (`_given_back` and `_tested_inside` in `valgebra_planning/meaning.py`): 31 pairs on the
  robot's library are 5, and a `findings` call takes 0.27 of the instructions of one that asks each
  (`test_a_test_of_an_input_is_asked_once_for_each_set_arguments_and_tasks_share`).
- **A test is asked its sides only where it has two.** A set that shares no value with another, or
  lies inside it, is whole on one side of a test for the other, and the side is the set itself. So
  `_tested_inside` asks the two sides of an input only for an argument whose set parts it, 3 of the
  12 pairs left on the robot's library, and a first `findings` call takes 0.96 of the instructions
  of one that asks both sides of each
  (`test_a_test_of_an_input_is_noted_where_a_side_it_leaves_lies_in_the_goal`).
- **What only `check` reads is listed when it asks.** A library keeps the entries of its files, and
  `Library.written` in `valgebra_planning/library.py` lists the schemas they write beside the tools'
  as `findings` reads them, each with the steps to it; `Written.at` writes those as a JSON Pointer
  (RFC 6901, §3) for a schema a note is on. Reading a library, which every command does, takes 0.95
  of the instructions on the robot's library and 0.98 on the other two of one that lists them, and
  a first `findings` call 0.96 to 0.99 of one that writes each pointer
  (`test_a_misspelled_keyword_is_noted_wherever_a_library_writes_a_schema`).
- **A schema that holds no place is not walked.** Most schemas in a result are a `type` and a bound,
  and hold no field and no item, so `_places` in `valgebra_planning/meaning.py` passes over one that
  writes none of the keywords a place is read through: a first `findings` call takes 0.98 of the
  instructions on the robot's library and 0.99 on the other two of one that reads each of the nine
  (`test_the_note_reads_each_keyword_that_places_a_value`).
- **A set that holds a value meets itself.** `check` asks whether a destructive tool's results meet a
  goal or an argument that is no gate, and most tools return a value of one's own set, so
  `_gate_only` in `valgebra_planning/meaning.py` asks each of those whether it holds a value, before
  any pair of two sets (`test_a_result_of_another_s_own_set_meets_it_and_is_asked_of_no_other`): of
  the 13 destructive tools of the three example libraries it settles 8 at one question, where the
  pairs took 2 to 19.
- **Inputs of one set are asked as one.** The inputs of a task lie in an argument together where their
  sets are equal, and an argument is asked of no more once two can no longer lie in it (`_fitting` in
  `valgebra_planning/meaning.py`, `test_an_argument_is_asked_of_the_sets_that_may_make_two`): the
  first `findings` call on the robot's library takes 0.94 of the instructions of one that asks each.
- **A walk leaves a scalar where it stands.** `declared` in `valgebra_planning/contracts.py` pushes the
  records and lists of a document alone, since nothing else holds a schema or a name: a first
  refusal takes 0.91 of the instructions on the parcels and 0.95 on the robot's library of one that
  pushes each value, a `type` and a description among them.
- **A result is closed only where it meets a target.** A note that a result meets a target through
  undeclared keys alone needs the result read closed, which is a schema to compile, and most results
  meet no target, so `_undeclared_only` asks that first: a `findings` call takes 0.52 of the
  instructions on the parcels, 0.43 on the bookings and 0.67 on the robot's library of one that
  closes each open result (`test_a_result_meeting_no_target_is_not_closed`).
- **A refusal reads three failures.** A refusal's text writes the first three, so `failures` in
  `valgebra_planning/contracts.py` asks valgebra for no more, and a value that fails everywhere
  is not walked to its end to count the rest
  (`test_a_refusal_lists_the_first_three_failures_the_full_report_holds`). The whole report is read
  only of a schema with sides, an `if`, an `anyOf` or a `oneOf`, whose failures say which side the
  value picks, and a contract is searched for those keywords in the text Python writes it as: a first
  refusal takes 0.97 of the instructions on the parcels and 0.95 on the robot's library of one that
  writes it as JSON. On a filter of 1,800 rows that each lie outside a bound, a refusal past the
  first (`Contract.refused`) costs 0.019 ms, its three keywords named, where valgebra's whole report
  costs 1.3, with valgebra 0.0.46 on CPython 3.15 on a quiet machine.

### Verifying a program

- **Two paths that hold the same are read on once.** A call whose result a policy reads parts a path in
  cases, and a loop nested in another has its body read three times for each reading of the outer one.
  A path's facts are what the rest of the program reads of it, `facts` in
  `valgebra_planning/_facts.py`, each value named by its place among them, so two paths that differ
  in how they came and in nothing read later compare equal
  (`test_a_walk_reading_equal_facts_once_says_what_one_reading_each_path_says`). Twelve such calls in
  a row are read as 47 blocks against 8,191, and six loops nested under a policy as 228 against 2,916.
- **Paths are compared where the rest is long to read.** To compare two paths costs what a few blocks
  do, and most paths of a small program meet a line before its end. So a place is compared once its
  rest was read in eight blocks or more; what tells most paths apart, the states and the sets held, is
  compared first; and one path alone has no facts read (`Places` in `valgebra_planning/_facts.py`).
  A place's name, the nodes from it on, is built once some walk was long, so a program with none
  names no place (`test_a_program_with_no_long_walk_has_no_place_named`): the robot-skills program
  that asks for a yes takes 0.993 of the instructions naming each place takes.
  Forty drawn programs of up to 14 lines take 1.00 of the instructions reading each path takes, and
  fifty of 15 to 26 lines 0.87. Comparing at every place takes 1.28 on the small ones.
- **What breaks a policy is read back, not carried forward.** Each call of a path is kept
  as one plain tuple of what it was sent with and what it left, linked to the one before it.
  The call that broke a policy is found by stepping back over them, only where a link is not proven, and
  once for each however many paths hold it. Judging each call as it is walked takes 1.015 of the
  instructions on `verify:robot-skills:9`, which proves every link (`_Trail`, `_Walk.call` and
  `_Walk.breaking` in `valgebra_planning/verify.py`,
  `test_each_trail_is_read_once_however_many_loops_come_before_the_breach`).
- **An end no value reaches is told once the walk is over.** Another case of a result may reach what one
  leaves, so a side not walked is kept as the block and its place, and its returns and stops are read and
  named only where no walk reached them. Naming each as its side is left takes 1.016 of the instructions
  on `verify:robot-skills:9` (`_unreached` in `valgebra_planning/verify.py`,
  `test_a_return_a_policy_case_reaches_is_noted_only_where_no_case_does`).
- **One value shows a path reached.** A return past tests on several fields is reached where the
  meet of the whole result and each tested field holds a value. `_Walk.holds` in
  `valgebra_planning/verify.py` builds a value of the contract's fields, `Contract.shown`, moves
  each tested field into its set, and asks valgebra one membership in the result's own set; the
  meet is asked where no value built lies inside
  (`test_the_returns_reached_are_the_ones_the_whole_belief_shows`,
  `test_a_return_its_fields_show_asks_no_whole_belief`).
- **One value shows a witness.** A value drawn for a field refutes its link only where the program
  may hold it there, the same question with the value given. A value the field's own set refuses
  needs none (`test_a_member_is_shown_by_a_value_found_and_refused_by_its_field`).
- **A member shows a set holds one.** A stop is no gap where a test on the way left a value the
  program holds no member, and a known member the test left in its set shows the set holds one,
  so valgebra is asked the emptiness only where none lies there, and the answer is kept by the
  set (`_proven_empty` in `valgebra_planning/verify.py`,
  `test_a_stop_a_member_reaches_asks_no_emptiness`).
- **The first draws are kept.** Every verification of a contract draws the same first values from
  its seed, so a slot keeps them with the state they leave the stream in, and a walk's later draws
  go on from that state (`test_a_witness_is_the_one_a_walk_s_stream_draws`). A link's witness is
  copied, since a caller may write one.
- **A draw is kept by the path that led to it.** A stream's state is its seed's and the draws made
  from it since, so the cells' candidates, a walk's templates and later draws, a slot's first
  values and those `vacuities` reads are each kept by where their stream began and what it drew
  before them, met a second time, and read again after (`Stream` in
  `valgebra_planning/contracts.py`,
  `test_a_draw_kept_is_the_draw_and_leaves_the_stream_where_it_left_it`). The state is read only to
  keep a draw, so a first call reads none but where a walk draws past a slot's first values. A
  string bounded at 5,120 characters draws thousands of characters, which each read drew again
  before.
- **A walk's later draws are kept the first time.** A walk draws past a slot's first values only
  where it searches a link's refutation, forty values a draw, and only a program verified again
  meets the same path again, so the walk's stream keeps each draw the first time its path is met,
  where reading the stream's state costs little beside the draw (`keep_first` of `Stream`,
  `_Walk.draw` in `valgebra_planning/verify.py`,
  `test_a_slot_keeps_the_values_a_seed_draws_first`). Over 1 against 2 calls, sixty programs with
  mistakes take 0.62 of the instructions they took keeping each such draw at its second meeting,
  and 0.95 on a first call, which meets some paths twice; no other case counted draws past a
  slot's first values, and each reads 1.00.
- **What a rule reads is built where it reads it.** The record of a call's arguments, the key each
  argument was read by, the state an error's block starts from, the sets a retry is told apart by and
  the stream of draws are each built by the rule or the witness asking
  (`test_a_program_no_rule_reads_builds_no_record_and_draws_once_a_contract`).
- **A path is built by its place.** A call leaves two paths, one past its result and one past its
  error, and each is written `_Path(...)`: a named tuple's own replacing maps every field through a dictionary, and a
  function closing over the call makes each read of it go through a cell. Written so,
  `verify:parcels:3` takes 1.04 of the instructions. A third path, a retried call's past an attempt
  that may have acted, is built only where a flow rule, a fresh argument or a postcondition reads one,
  and a policy is stepped on a later attempt only where the one before moved it (`_Walk.call` and
  `_Walk.again` in `valgebra_planning/verify.py`,
  `test_a_program_is_proven_exactly_where_no_run_of_it_breaks`).
- **What came before an action is one number.** Each value takes the next version as it is
  returned, so the values an action makes stale are those of no version past the last given out,
  and a rule compares two integers (`_Path.stale` in `valgebra_planning/verify.py`,
  `test_a_drawn_loop_is_refuted_exactly_where_a_run_breaks_the_rule`). Held as a set of the
  versions, listed again at each acting call, a scan with a grasp of each item takes 1.07 of the
  instructions.
- **A loop's body is walked once.** What an iteration's calls make stale is known where its walk
  ends, and a question of it met in the body is left in its place among the links until then
  (`_Walk.later` and `_Walk.found` in `valgebra_planning/verify.py`,
  `test_what_a_loop_s_calls_age_is_told_by_one_walk_of_its_body`). Walked once in silence to learn
  it and once aloud, a scan with a grasp under a test of the item takes 1.29 of the instructions.
- **A walk whose links nothing reads asks nothing.** The states a policy is in after an iteration
  are found by walking the body in silence, and such a walk skips each link, whose question of
  valgebra and whose witness are most of what a walk costs (`_Walk.quiet`,
  `test_a_walk_whose_links_nothing_reads_asks_for_no_witness`).
- **A path is copied where something of it changes.** A copy of a named tuple takes longer than
  building one, 0.41 µs against 0.26 for the walk's path, so a test no flow rule follows hands on
  the path it was reached on, and the value it narrows is built field by field (`_Walk.branch` in
  `valgebra_planning/verify.py`).
- **A type written with its parameters is built at each call.** `set[str]()` inside a function
  takes 221 ns where `set()` takes 27, so an empty collection's type is an annotation, which costs
  nothing there (`_going` in `valgebra_planning/verify.py`,
  `test_no_function_builds_a_parametrized_type`).
- **The fields a program may read of a result are listed once a contract.** What feeds the goal, what
  can be called, the predicates and a reason each read them, on every plan of a library
  (`Contract.returned` in `valgebra_planning/contracts.py`,
  `test_the_fields_a_program_may_read_are_listed_once`). Listed at each reading, `plan:robot-skills:0`
  takes 1.012 of the instructions and `plan:parcels:0` 1.008.
- **What a value carries is read back from the sink.** Few results reach a flow rule's sink, so what
  one carries is worked out there, through the calls that made it and no further than a tool that
  answers by itself. Worked out at each call, `verify:parcels:6` takes 1.13 of the instructions
  (`_Walk.labeling` in `valgebra_planning/verify.py`,
  `test_a_chain_of_any_length_is_read_back_from_its_sink`).
- **Whether a tool returns is asked of valgebra, once a contract.** A walk asks of each call
  whether valgebra proves no value is a result of the tool (`Contract.empty` in
  `valgebra_planning/contracts.py`), and valgebra answers for most sets by a member it builds, for
  less than a string of each patterned field costs to draw
  (`test_a_result_is_empty_where_valgebra_proves_no_value_returned`). Of 1,705 real object schemas
  the question takes a quarter of the time in all of drawing a value first, and more of it on 41,
  at most 60 ms. On a first call, verifying the parcels' programs takes 0.32 to 0.95 of the
  instructions of a walk drawing one, the bookings' 0.84, and a critique 0.89 and 0.93; a call
  among many reads 1.00.
- **A field read is asked once, by its sets.** Whether every value of a record holds a key,
  whether the slot read for the key holds every value of it the record carries, and whether the
  belief a test leaves lies inside a question, are asked through `inside`, so a program verified
  again, as a repair round verifies it, asks none of them again (`resolve`, `_Walk.field` and
  `asked` in `valgebra_planning/verify.py`,
  `test_a_field_a_record_may_lack_read_again_asks_no_inclusion_again`,
  `test_a_question_is_asked_of_each_set_in_turn_until_one_settles_it`). Over 1 against 2 calls,
  sixty programs with mistakes take 0.94 of the instructions they took asking the slot's question
  each time, and 0.99 on a first call.
- **Whether a belief holds a value is asked once, by its set.** Whether a value a test narrowed
  may still hold one, whether a case a policy's guards cut holds one, and whether a value placed
  in a belief is one the program may hold are asked through `emptiness` in
  `valgebra_planning/contracts.py`, kept as `meet`'s answers are, and whether a case lies inside
  a guard, or a stop inside the set a task tolerates, through `inside`, so a program verified
  again asks none of them again (`reach`, `reached`, `member`, `built`, `tolerated` and `_cells`
  in `valgebra_planning/verify.py`,
  `test_a_program_verified_again_asks_no_emptiness_and_no_inclusion_again`). Over 5 against 15
  calls, verifying the robot's confirmed grasp takes 0.14 of the instructions it took asking
  valgebra each time, sixty programs with mistakes 0.71 over 1 against 2, and every other
  verification and critique 0.99 to 1.00; a first call reads 1.00.
- **A belief is built once, by its sets.** A value's belief, its set met with each field a test
  narrowed, is built for each question asked of it, a shrink asks it of each value it tries, and a
  program verified again builds an equal one, so `_met` in `valgebra_planning/verify.py` keeps it
  by the sets it is built of, as `sides` keeps what a test leaves, and a question kept by the
  belief reads it as the same object (`test_a_belief_asked_again_is_the_one_built_before`). Over 1
  against 2 calls, sixty programs with mistakes take 0.88 of the instructions they took building
  each belief afresh, and 0.96 on a first call; over 5 against 15, verifying the robot's confirmed
  grasp 0.90, and every other verification and critique 0.99 to 1.00; a first call reads 1.00.
- **A value drawn is asked into its set as it is read.** A read a record may lack is refuted by a
  record drawn lacking the field, which the walk looks for among forty values drawn at once, as its
  stream moves on, and `_Walk.candidates` in `valgebra_planning/verify.py` asks each into the
  record's set only as `lacking` reads it, so a read the first value refutes asks nothing of the
  other thirty-nine (`test_a_record_lacking_a_field_is_sought_only_as_far_as_the_first_found`).
  Over 1 against 2 calls, sixty programs with mistakes take 0.96 of the instructions they took
  asking each value first, and 0.99 on a first call; every other case reads 1.00.
- **A record tried is written as text once.** `lacking` tells each record it tries from those tried
  before by its JSON text, its keys sorted at every depth, and wrote the text twice for each record
  not tried before, to look it up and to keep it: it is written once
  (`test_a_record_lacking_a_field_is_sought_only_as_far_as_the_first_found`). Over 1 against 2
  calls, sixty programs with mistakes take 0.96 of the instructions they took writing it twice, and
  0.99 on a first call; every other case reads 1.00.
- **A value found lacking a key answers for the key.** Whether every value of a result holds a key is
  refuted by one that does not, and `_Walk.holds` in `valgebra_planning/verify.py` builds a few
  values of the belief from the members a contract shows, so `_Walk.present` looks for one lacking the
  key and asks valgebra only where none does (Bertoli et al. 2006, Def. 3.4). The answer is kept with
  the contract, by the value's set, the fields a test narrowed and the key's path (`_Walk.kept`), so
  the programs written over a library ask it once
  (`test_a_key_is_sought_in_the_values_a_contract_shows_once_a_path`). Sixty programs with mistakes
  take 0.98 of the instructions on a first call of asking valgebra each, and 1.00 over 1 against 2.
- **A record shrunk is kept with its contract.** Programs with mistakes read a few keys a result may
  lack, and each such read shrinks the same record, a membership at a time, so
  `_Walk.lacking_shrunk` keeps the record by all its shrinking reads (`_Walk.kept`, `repr` of the
  record drawn), and none where a loop holds an item, whose belief a later test moves
  (`test_a_record_kept_is_the_one_a_contract_never_asked_before_gives`). Sixty programs with mistakes
  take 0.92 of the instructions on a first call of shrinking each, and 0.52 over 1 against 2.
- **A read that may lack a key is made once.** Past such a read a program is walked with the key
  taken as there, so `_Walk.reading` hands the read it made to `_Walk.with_keys`, which goes on from
  the record it stopped at; and a record met with the objects holding a key lies in them, so
  `_Walk.below` asks no inclusion of it
  (`test_a_field_a_record_may_lack_read_again_asks_no_inclusion_again`). Sixty programs with mistakes
  take 0.98 over 1 against 2 calls of the instructions of reading it again, and 1.00 on a first.
- **A cut's lengths are kept by the length.** A shrink cuts each text and array of a value at each
  step it tries, to empty, one, then by halves, and the lengths are its length's alone: `_lengths`
  keeps them by the length, up to `_REFS`, where `_cut` listed them for each text and array
  (`test_a_cut_s_lengths_are_read_once_for_each_length`). Over 1 against 2 calls, sixty programs
  with mistakes take 0.96 of the instructions they took listing them each time, and 0.99 on a
  first call; every other case reads 1.00. `_lengths`, as every function a cache wraps, is outside
  the mutation sweep, which mutates no decorated function, and its tests hold its lengths.
- **A shrink builds each value it tries with less work.** A record with a key fewer is the record
  copied and the key taken out, where a comprehension read every item for each key, and `_smaller`
  tells a text or an array by a tuple of the two, where a union of them was built at each call
  (`test_a_record_shrinks_with_its_items_read_once_and_no_union_built`). Over 1 against 2 calls,
  sixty programs with mistakes take 0.94 of the instructions, and 0.99 on a first call; every
  other case reads 1.00.
- **A call's cases are cut once, by its set and its guards.** A policy's guards on a call's result
  cut it into cases, each part asked of valgebra through `inside` and `emptiness`, and a program
  verified again, as a repair round verifies it, cut equal ones afresh: `_cut_by` in
  `valgebra_planning/verify.py` keeps the cases by the result's set and the guards, so it builds no
  part again (`test_a_call_s_cases_are_cut_once_by_its_set_and_its_guards`). Over 5 against 15
  calls, verifying the robot's confirmed grasp takes 0.90 of the instructions it took cutting each
  call's cases afresh; every other case reads 1.00, and a first call 1.00.
- **A field narrowed by its own set alone is asked of valgebra directly.** A value found carries
  each field a test narrowed inside its set, a member put in where it does not (`_meeting` in
  `valgebra_planning/verify.py`); where the field's own set is the only one, as most tests leave
  it, each member is asked by the set's `is_valid`, with no Python frame between them. Over 5
  against 15 calls of `verify:parcels:0`, a frame for each member took 1.08 of the instructions
  before it, and the set asked directly takes 1.02
  (`test_a_value_found_carries_a_field_tested_inside_a_tested_record`).
- **What a remedy needs is kept by the link's place.** The path to the first key a record may
  lack, and a binding no test could narrow in, concern few links, so a verification holds them
  beside its links, by place (`Verification.lacking` and `Verification.apart` in
  `valgebra_planning/verify.py`). Two fields on every link take 1.04 to 1.06 of the
  instructions a verification keeping them by place does.
- **A name is known bound by its root.** A name is bound at its root before a field of it is
  held, so `_unbound` in `valgebra_planning/verify.py` looks the root up, and reads every
  reference held only where the name is bound again
  (`test_a_name_is_held_at_its_root_wherever_a_field_of_it_is`). 1,000 calls of a read-only
  tool are critiqued in 0.023 s, where reading every reference held at each takes 0.067.
- **A link is built once.** `_Walk.add` builds each link from its parts with the line of the
  statement the walk reads, where a link built and then copied to carry the line cost as much
  again. Over 5 against 15 calls of `verify:parcels:0`, the copy took 1.38 of the instructions
  before it, and the link built once takes 1.03
  (`test_a_test_on_a_field_the_program_may_not_hold_walks_its_sides_with_the_key_shown`).
- **Which values hold an item is read where a return is left unproven.** A return counts
  toward weak where each value a test narrowed is proven to meet it, and a value holding a
  narrowed item is proven with the item; which values hold one is read only where some value is
  left unproven, which most ends leave none. Read at every end, it cost 1% more of a
  verification of the parcels' first program (`_Walk.reach` in `valgebra_planning/verify.py`,
  `test_a_return_counts_only_where_each_value_a_test_narrowed_is_proven_to_meet_it`).
- **The walk's records are named tuples.** A held value and a path are made at every call and every
  branch, and a named tuple is built and replaced in fewer steps than a frozen dataclass; a
  reference the walk looks up is made once (`_ref`).
- **A test of text asks no set where the two equalities part.** Each test against constants asks
  whether its value may hold one Python's equality and a run's part on (`parting` in
  `valgebra_planning/contracts.py`). A test listing only text or null, a key test among them, is
  answered before its values are written, and the set of any other is built once for its JSON
  text, in which `1` and `true` are two
  (`test_no_parting_set_is_built_where_no_listed_value_holds_a_boolean_0_or_1`).

### Planning

- **Cells are cut only for tools a program can use.** A tool is kept where every required
  argument meets a value the agent may hold, and where a result of it meets the goal or an
  argument of a kept tool; one a policy reads is kept wherever it can be called (`_reachable` in
  `valgebra_planning/_reach.py`, `test_the_cells_stay_fixed_as_distractors_are_added`). The cells
  of a planted chain of four stay at 12 as the library around it grows from 8 tools to 256.
- **A reach is read from the goal back first, each pair of sets asked once.** Most sets of a large
  library share no value, and valgebra proves that a pair at a time. `_feeding` in
  `valgebra_planning/_reach.py` finds the tools that feed the goal, and `_callable` asks only
  those which a program may call, so no argument of another tool is asked of the values held. Each
  pass asks the sets the pass before found (`_unasked`), and `_meets` keeps each answer for the
  next plan over the library
  (`test_a_library_s_reach_asks_each_pair_of_sets_once_and_none_the_goal_is_not_fed_by`,
  `test_a_set_found_again_by_a_later_pass_is_asked_of_no_tool_again`). A plan of the planted chain
  among 256 tools asks 2,594 pairs and the plan after it none, where asking every tool of every
  value held, pass after pass, asks 137,657 and 137,647. On a first call, the plan of the parcels'
  third task takes 0.77 of the instructions, and on a repeated one 0.92.
- **A policy's transitions are grouped once by the call that reads them.** Each is found by the tool, its
  hints and the state it leaves, those read as the call is made apart from those read of its answer, so a
  step asks nothing of a call no transition reads (`Policy.reading` in `valgebra_planning/policy.py`,
  `test_a_transition_is_asked_of_no_call_it_does_not_read`). Verifying the robot's ninth plan takes 0.97 of
  the instructions, where reading every transition at every state takes 1.02.
- **A policy is stepped only on a call that may move it.** One each transition of which reads no such call,
  or leads back to its own state, is left as it was by every record and result, so none is asked, and the
  objects a policy with `per` tells apart are not split by a value it never reads (`_Search.movers` in
  `valgebra_planning/_search.py`, `test_a_search_steps_a_policy_only_on_a_call_that_may_move_it`). The
  robot's confirmed grasp is found in 603 states, where stepping each policy on each call takes 1,471 and
  2.6 times the instructions.
- **The attempts of a retried call are stepped to their fixpoint.** A step is the union of each state's, so
  an attempt that adds no state to those the one before was made from is every later one
  (`_Search.retried` in `valgebra_planning/_search.py`,
  `test_a_plan_reads_a_call_s_attempts_error_and_answer_as_the_walk_does`). Of the 1,236 retries the
  search for that grasp tries with errors on, none steps a third.
- **Schemas that compile to one validator are one predicate.** `gather` in
  `valgebra_planning/cells.py` merges the named sets by their validators, where two texts may
  differ by a title alone (`test_two_spellings_of_one_set_are_one_predicate`). The MCP
  reference servers' 106 predicates are 37 sets, and their cut asks valgebra 507 relations,
  where a predicate for each text asks 3,044.
- **A part is asked in the spelling most often decided, then in the other.** `_cut` asks first
  the meet a cell holds with the new predicate or its complement, and the meet of every predicate
  only where that is undecided, so a part either proves empty is dropped when it is cut
  (`test_a_cell_of_many_overlapping_ranges_is_decided`). The same servers' cut keeps 64 cells,
  where the first spelling alone keeps 127, and each part kept would be cut again by every later
  predicate.
- **A member is built before an emptiness is asked.** Open records meet in every combination, so
  tools each returning one cut a cell for every set of them, and a value in such a cell is a
  record of each, merged: `_Relations.built` merges one, or puts it in an array, and one
  membership test settles the cell
  (`test_every_way_of_lying_in_open_records_has_a_member_built_and_asks_nothing`). Twelve open
  records cut 4,102 cells and ask valgebra whether none is empty, where drawn records merged in
  pairs and in 64 random subsets leave it 7,509 questions. Of arrays of them, they leave 8,100
  questions and 4,082 cells undecided, where a member built leaves no question and no such cell.
- **An emptiness is kept between plans.** Whether a cell is empty is its set's alone, so the cut
  asks through `emptiness` in `valgebra_planning/contracts.py`, as a verification does
  (`test_an_abstraction_read_again_asks_valgebra_no_emptiness`).
- **A candidate refutes a relation first.** The cells ask whether one predicate lies in another,
  or apart from it, for every pair. `_Relations` in `valgebra_planning/cells.py` reads each
  predicate's members of the candidate pool once, a bit each, and a candidate in one and not the
  other, or in both, settles the pair; valgebra is asked the rest
  (`test_a_relation_read_off_the_candidates_is_the_one_valgebra_answers`).
- **What a search reads of a tool is read once.** The cells an argument takes and a result gives
  are read off the abstraction at the first call tried, and the arguments a task fixes are set
  aside once (`taken`, `given` in `valgebra_planning/_search.py`,
  `test_a_constant_the_task_fixes_fills_no_other_argument`). A search under no withdrawing rule,
  or with no failed call, reads neither. Which arguments a call fills, with the cells each takes
  and whether it asks a fresh value, are read once for a tool too, and a call no value held fills an
  argument of is left at that argument (`_Search.required`,
  `test_the_arguments_a_call_fills_are_read_once_a_search`): `plan:parcels:3` takes 0.91 of the
  instructions of a search reading them in each state, and `plan:robot-skills:6` 0.97.

- **A search leaves out a call past which no return fits the bound.** Once a path was cut, a state
  asks how few steps any path from it takes to a return, read over the sets its values lie in and
  the states its policies are in, with what each call adds and nothing it takes away
  (`Distances` in `valgebra_planning/_distance.py`). That count is no higher than any path's, so
  a call past which it is more than the steps left is on no program, and the search neither makes
  it nor tests a value for it (`_Search.reaching` in `valgebra_planning/_search.py`,
  `test_a_search_leaving_out_the_calls_its_bound_cuts_finds_what_one_making_them_does`). It is
  kept by what the state holds, a set of bits, so states alike in it ask it once. Against a search
  trying every tool at every step, `plan:robot-skills:9`, the robot's confirmed grasp, takes 0.18
  of the instructions, and `plan:robot-skills:2`, which no program of four calls answers, 0.23. A
  plan whose search cuts few paths pays for the bound and saves little: `plan:parcels:3` takes
  0.99.
- **One of the values a state tells apart by their names alone is tried.** A result giving five ids
  in one set gives five calls to every tool taking one, each past the same search where the first
  has no program. Two values of one result that no call was given, no instance of a policy is held
  for and nothing else reads apart are twins, and the search tries the first of them alone
  (`_Search.twins` in `valgebra_planning/_search.py`): it expands as many states whatever ids a
  request gives beside the one a door needs, where one trying each expands more than twice as many
  with four beside it (`test_the_values_a_result_gives_beside_the_one_used_cost_no_search`). The
  program found is the same (`test_a_plan_is_the_one_a_search_trying_every_value_finds`). The twins
  are read past a first value that failed, and only where one result, or one input, gave two values
  of the same cells
  (`test_a_search_no_two_values_of_which_are_alike_reads_no_twins`).
- **The union of the goals is searched before each goal.** A program strong for one of a task's
  goals, or for the first with its stops filled toward the next, is strong for their union within
  the same bound, so where a strong program alone is asked for, a union with none has answered for
  every goal, and one with a program gives the least bound another may be in. `_sought` in
  `valgebra_planning/planner.py` searches the union first, ranks no weak program where it has
  none, and starts the first goal at its bound, and the searches share what no goal moves, the
  cells of each field and a policy's steps (`_united`,
  `test_a_strong_search_returns_the_program_strong_for_the_union_of_the_goals`,
  `test_a_strong_program_is_found_wherever_a_goal_or_a_filled_stop_has_one`). On the pick that no
  say may take the place of, within eight calls and tests, it expands 97 states where ranking the
  weak programs too expands 142. A plan that finds a program toward the first goal pays for the
  union's search, up to the bound its program is in.
- **The depth is what a search costs, and `expand` caps it.** `robot-skills`' confirmed grasp has a
  weak program and no strong one, so each bound up to the depth is searched whole: it expands 95
  states at a depth of 4, 337 at 5, 1,461 at 6 and 6,739 at 7. A task with a strong program stops at
  the bound that holds it: `parcels`' settled parcel expands 30 states at a depth of 6 and of 10.
  `plan(..., expand=N)` compares one integer a state (`_Search.most` in
  `valgebra_planning/_search.py`).
- **A failure is compared by the calls that may lead to a return.** Under a policy a failure
  answers a state only where the state can make no call the failure could not. A call past which no
  return fits the bound is one neither makes, so once a path was cut the two are compared by the
  calls to the tools some path of the steps left makes (`_Search.leading` and `_Search.answered`
  in `valgebra_planning/_search.py`,
  `test_the_tools_a_path_calls_are_those_of_every_path_of_as_many_steps`). `plan:robot-skills:9`
  expands 1,558 states where a comparison of every call expands 1,830, in 0.94 of the
  instructions.
- **A policy's step asks each guard once, by its sets.** A call steps a policy from each state
  it may be in, and each asks the call's record of the same guards, so `_taken` in
  `valgebra_planning/policy.py` asks them through `inside` and `meet`
  (`test_a_step_asked_again_asks_valgebra_nothing_again`), and whether the record holds a value
  through `emptiness`, which the walk asks of the same record. A state's transitions are read in turn,
  each on what the guards before it leave, so that answer is kept by the guards and the record too
  (`_taken_after`): a step of three guards in turn on a record holding a pattern, asked again, takes
  0.02 of the instructions of one that builds it.
- **What earlier guards leave is asked of with no complement.** What a set holds past the earlier
  guards lies in a guard exactly where the set lies in all of them together, and shares nothing with
  it exactly where they hold what the set shares with it, so `_taken_after` asks two inclusions in
  a union: the first step of those three guards takes 0.89 of the instructions of one that builds
  what they leave, and valgebra decides unions where it leaves a complement open. Guards on a call
  and its result are asked of the pairs of the two (`_answered_after`), 4.6 M instructions the
  first time for three patterns, and of the results alone where each guard holds every record or
  none, which decides more.
- **A call's record is built for the first step that asks it.** A policy with `per` steps each
  instance once for a call's cells and keeps the step, so most calls a search tries step every
  instance from a kept one and build no record of their arguments (`_Search.argued` in
  `valgebra_planning/_search.py`, `test_a_search_asks_an_instance_s_step_on_one_call_once`,
  `test_a_search_builds_a_call_s_record_only_for_a_step_it_asks`).
- **What a result was read from is kept with it.** A task that requires its inputs read asks of
  each value held which of them it was read from, for the memo's key and for the return. The state
  keeps the answer for each result as the call returns, the union of its arguments' (`sources`, in
  `_Search.after` in `valgebra_planning/_search.py`,
  `test_a_state_reads_a_value_s_inputs_through_every_argument_of_its_call`), where reading it back
  through the calls made walks the path again for each value of each state. Under a task requiring
  each of its inputs read, `plan:robot-skills:2` then takes 0.84 of the instructions. Which values
  were read from every input is found once a state, off what each result was read from
  (`_State.feeding`), and the memo's key holds each value's inputs, which say it, and no second
  part derived from them. With their input required, `plan:robot-skills:6` and
  `plan:robot-skills:9` take 0.91 and 0.92 of the instructions of a search asking it of each value
  in turn.
- **A program is verified once while it is tidied.** Each change the planner makes to a program it
  found, a call left out, a test left out or a call moved past a test, stands only where the
  verifier reads the changed program as it read the one before. `plan` keeps each verification by
  the program's text, so the program one change leaves alone is not verified again for the next, and
  neither is one two openings of a weak plan come to (`_once` in `valgebra_planning/_tidying.py`,
  `test_a_plan_verifies_each_program_it_weighs_once`). The text is the key, since a test may list
  an array, which Python does not hash. A program no change moved is not tidied again either
  (`test_a_program_is_tidied_again_only_after_a_change`). Verifying and tidying at each change takes
  1.28 times the instructions of `plan:bookings:0`, and 1.09 to 1.12 times those of the parcels'
  plans. A read made again is left out both before and after a test moves, and the second pass is
  spared where the first left the program alone (`_improved`,
  `test_a_change_listed_twice_is_made_again_only_of_another_program`), as a call it changes nothing
  of is kept as it is (`_read_once`): the plans of the bookings and of `plan:parcels:0` take 0.93
  and 0.96 of the instructions of two passes.
- **A change the cells refuse is not verified.** A test goes where one side of it does for both, and
  most sides rest on their test: they give the value to a tool that takes part of it, or read the
  key tested. The search holds the cells of every value, so `_fits` in
  `valgebra_planning/_ranking.py` walks the program without the test and asks whether each call and
  each return takes every cell of what it is given, and the verifier is asked only of a program that
  fits (`test_a_test_each_side_rests_on_is_kept_with_no_verification`,
  `test_a_program_fits_where_the_cells_hold_each_value_it_uses`). The plans of the bookings and of
  the parcels then ask it nothing. Asking it of each such program takes 1.14 times the instructions
  of `plan:bookings:0`, and 1.36 times on a first call, where each refusal draws a witness; of
  `plan:parcels:3`, 1.10 and 1.15 times.
- **What tells a field's values apart is read once a search.** Which members a test into the goal
  names, and which cells each test of a policy's guard parts, are the field's alone, so a search
  keeps them by the tool and the field (`_Search.telling` and `_Search.cuts` in
  `valgebra_planning/_search.py`, `test_a_field_is_tested_into_the_goal_on_the_members_beside_it`,
  `test_a_guard_of_two_fields_is_a_test_of_each_the_second_where_the_first_holds`). A guard several
  transitions read is one guard, searched once.
- **A flow rule reads an origin once a search.** Under a flow rule the memo's key
  holds, of each value, whether each rule holds its origin to it, and every field of one result has
  one origin: the key sets it beside the cells of each field, and each rule reads an origin once a
  search (`_Search.ruled` in `valgebra_planning/_search.py`,
  `test_a_flow_rule_reads_each_origin_once_a_search`). Read again for each field of each state, they
  take `plan:robot-skills:2` 1.20 times the instructions, over tools returning two fields at most.
  What the rules read of a result, by its tool, what its call was given and the required inputs it
  was read from, is kept by those three (`_Search.sourced`), since each state past the call holds
  it: `plan:robot-skills:2` takes 0.91 of the instructions of a search reading it at each state.
- **A binding a flow rule refuses by its origin is left out before it is built.** A rule with no
  endorsed set refuses at its sink every value whose origin it holds, whatever the call's other
  arguments take, so a search reads those values once for the bindings of a call and tries none
  that takes one, where the rule asked of each binding in turn finds the call built, looked up
  among those made and its policies stepped (`_Search.unrefused` in `valgebra_planning/_search.py`,
  `test_a_binding_a_flow_rule_refuses_by_its_origin_is_left_out_before_its_step`).
  `plan:robot-skills:2` tries 5,363 bindings where a search leaving none out tries 20,715, in
  0.84 of the instructions. Only the arguments a rule names are looked up: each argument of a
  binding looked up with its value takes 1.07 times as many. A search with no flow rule draws its
  bindings unread, since a test of each, or a local a generator expression closes over, costs
  `plan:robot-skills:6` 1.003 times the instructions.
- **The state an error leaves is built where a block reads it.** A call that answered with an
  error may have acted, so the block run then starts from either set of policy states, before
  the call and after it, each instance joined. `_Search.failure` builds it once it knows a block
  is searched, so a task allowing no error, and a tool retried that withdraws nothing, build none
  (`test_a_search_builds_the_state_an_error_leaves_only_for_a_block_it_searches`).
- **A step from what was read before is read back.** A policy's step after a call reads the
  states and instances held, the call's values and their cells, and the cells of each key an
  instance is told apart by, so a step asked again of all of them is kept, and the instances
  are stepped once for it (`_Search.policed` in `valgebra_planning/_search.py`,
  `test_a_policy_s_step_from_the_states_and_the_call_it_read_before_is_read_back`,
  `test_a_step_read_back_is_the_step_a_search_reading_none_back_takes`). A search asks a step of
  each binding of a call from one state in turn, so the cells of the state's keys are read once
  for the run (`_Search.keyed`,
  `test_a_search_reads_a_state_s_keys_once_for_the_steps_it_asks_of_it_in_turn`). A side of a
  test on a result is one set at each call of the tool, so the step on it is kept as the step on
  every result is (`test_a_search_steps_each_step_it_stores_once_and_keeps_one_copy_of_it`):
  `plan:robot-skills:9` then steps its policy 362 times where a search keeping no side's step does
  so 1,444 times, in 0.93 of the instructions.
- **Whether a test parts is asked once a search.** The search writes no test Python's equality
  and a run's part on, and asks it of the same cells and values at each state it tries a test
  in, so `_Search.parts` keeps each answer by the cells, the values and each value's type, since
  Python holds `(True,) == (1,)`, and a list or an object among the values takes no key
  (`test_the_search_tells_a_test_of_true_from_a_test_of_1`).
- **A step kept is kept once.** Most steps a search keeps equal one kept before from another
  state, and each stays kept to the search's end, so the search holds one copy of each step, and
  of each call, binding and key cells one is kept under (`_Search.shared`,
  `test_a_search_steps_each_step_it_stores_once_and_keeps_one_copy_of_it`). Each copy is an
  object the interpreter's garbage collector walks: kept apart, the copies the robot's confirmed
  grasp makes grow the heap until the collector walks all of it, once a plan.
- **The failure memo keys a state by what a rule reads.** Which values are stale is in the key
  only under a rule that asks for fresh ones, which `_Search.reads_staleness` answers once a
  search, and the calls made are read only where the memo holds a failure under the key
  (`_State.signature` in `valgebra_planning/_search.py`,
  `test_the_planner_reads_again_after_a_call_that_may_act_under_a_fresh_rule`). On a listing
  whose every call may act, a search reads 593 states, where a key that always holds the stale
  values reads 1,148.
- **A test asks the cells of its own field, once a search.** A tool's field holds the same cells
  after every call, so which of them lie inside the members a test names, a policy's guard or the
  goal, is the tool's and the field's alone: `_Search.inside_of` asks of those cells and keeps the
  answer (`test_a_search_asks_the_cells_of_a_tested_field_alone_and_each_once`). A guard that needs
  a test is passed over unasked where the depth left holds none
  (`test_a_guard_every_result_meets_is_taken_surely_with_no_test`). The plans of the robot's tasks
  ask 4 cells, where asking every cell of the plan asks 148, and counted by `tools/perf.py
  plan:robot-skills:6`, the plan with the most tests takes 0.36 of the instructions.
- **A reference is made once a search.** A search names a call's result by its place on a
  path, so it reads one field of one name in many states: `_Search.ref` and the references
  `_Search.after` gives a result are made once, and each later state shares them
  (`test_a_search_makes_each_reference_to_a_result_s_field_once`).
- **A reference is a named tuple.** A search hashes and compares references in the keys it
  reads at every step. The interpreter hashes and compares a tuple without calling Python code,
  where a frozen dataclass calls the hash and the equality it generates, each Python code (`Ref`
  in `valgebra_planning/program.py`, `test_a_reference_is_hashed_and_compared_as_a_tuple`). A named
  tuple's field read by its name takes more steps than a dataclass slot, so `Ref.__str__` reads
  both off the tuple at once, and the text of each path is kept (`_written`).
- **A record a hot path builds is no frozen dataclass.** A frozen class sets each field through
  `object.__setattr__`, so one of four fields takes 3.7 times the instructions of the same class left
  open and twice those of a named tuple. Where a value came from in a run is a named tuple, and a call
  that may act again in a walk is an open class compared by identity, which a set of them needs. Frozen,
  `run:bookings:0` takes 1.06 of the instructions and `verify:bookings:0` 1.01 (`_Origin` in
  `valgebra_planning/run.py`, `_Attempt` in `valgebra_planning/verify.py`). A public record stays frozen,
  since a caller holds it.
- **A state holds what a rule reads.** Which values a call that may act makes stale, and which a rule
  withdraws, are found from every value a state holds, so they are found only in a search under a rule
  that reads one (`_Search.after` in `valgebra_planning/_search.py`). Found in every search,
  `plan:robot-skills:9` takes 1.01 of the instructions.
- **A state after a call is built whole.** `_Search.after` builds the state a call leaves, its
  policies stepped, in one construction, where replacing fields of a named tuple reads each by
  name, and a policy's instances are stepped with their keys, which a step does not move, as
  they stand (`stepped` in `valgebra_planning/_instances.py`).
- **The program that acts least is read off the ties.** To name each other tool a strong program
  may call first, the search finds that program, so the one that makes the fewest calls that may act
  is chosen by one walk over each, and no search is made for it (`_sought` in
  `valgebra_planning/planner.py` and `_Search.acting` in `valgebra_planning/_search.py`,
  `test_a_strong_program_reads_where_another_acts`).
- **The calls a failure could still make are read where it is compared.** A failure under a
  policy answers a later state by the calls of each tool the policy reads both may still make;
  most failures are never compared, so each reads its own at its first comparison. A state's
  values are counted once for each kind a call reads (`_State.kinds`), which arguments a set of
  cells meets is read once a search, and the counts are plain maps a lookup reads with its default
  (`_Search.available`,
  `test_the_calls_a_state_may_still_make_are_the_bindings_its_values_allow_less_those_made`).
  States alike in how many values of each kind they hold and how many calls of each they made share
  one count, kept by those (`_Search.counting`,
  `test_the_calls_left_are_counted_once_for_states_alike_in_what_they_are_counted_of`): the search of
  `plan:robot-skills:9` asks 3,609 times and counts 1,274, in 0.93 of the instructions.
- **A strong search tests no key whose absence shows nothing.** The side of a test lacking a key
  holds what the path held before it, unless the schema relates the key to another, so a program
  strong past the test is strong without it, and a strong search makes none
  (`_Search.rest` in `valgebra_planning/_search.py`,
  `test_a_strong_search_tests_no_key_whose_absence_shows_nothing`).
  `plan:robot-skills:9`, the robot's confirmed grasp, expands 1,426 states where a strong search
  testing them expands 1,558, in 0.90 of the instructions, and `plan:bookings:0` takes 0.94.
- **One search answers for every choice of keys.** What a path knows of a result stays known, so a
  program past some tests of its keys is one past all of them. `_Search.shown` in
  `valgebra_planning/_search.py` searches once with the fields of each shown, and writes the tests
  of those its program reads
  (`test_the_keys_of_a_result_are_searched_once_however_many_it_may_lack`), where a search past each
  choice of keys in turn grows with their number of subsets.
- **A result's key tests are read once.** Which keys a record may lack and what a test of each opens
  are the contract's alone, so `Contract.optional` in `valgebra_planning/contracts.py` keeps them
  (`test_the_key_tests_of_a_result_are_read_once`). Read again for each plan, they take
  `plan:bookings:0` 1.05 times the instructions and `plan:parcels:0` 1.03 times.
- **Whether a result carries a key is asked of a key about to be tested.** A key no value of a
  result carries is tested on no path, and each answer is a decision valgebra makes, so a search
  asks only of a test it is about to write, and `Contract.carries` in
  `valgebra_planning/contracts.py` keeps each answer
  (`test_whether_a_result_carries_a_key_is_kept_and_asked_only_of_a_key_a_program_tests`). Asked of
  every key a record may lack, the question takes planning and verifying 150 drawn libraries whose
  results are unions 1.74 times the instructions past the import.
- **What a key's absence shows is asked of a side the search reaches.** A strong search tests a key
  of a record whose schema relates its keys only where the side holding it has a program, and only
  then asks valgebra what the side lacking it holds, each answer kept by the search and by
  `Contract.absence` in `valgebra_planning/contracts.py`
  (`test_what_a_key_s_absence_shows_is_asked_once_a_search_and_of_the_other_keys`). Asked of each
  key test when a contract's tests are read, the questions take planning and verifying 150 drawn
  libraries whose results are unions 1.42 times the instructions past the import.
- **A result's fields are read where the call left them.** A guard's test and a test into the goal
  read a field of the result of the call just made, so `cuts` and `observed` read it from the cells
  the search keeps for that tool's fields (`_Search.given` and `_Search.slots`), where a map of
  every value the state holds would be built to find two or three
  (`test_a_test_of_a_guard_is_written_where_two_steps_are_left`,
  `test_a_listed_field_is_tested_into_the_goal_on_the_members_it_lists`).
- **Instances holding one set of states are stepped once a call.** Within one call's step each
  state is stepped once and each set of states joined once, so instances in the same states read
  the joined set back (`stepped` in `valgebra_planning/_instances.py`,
  `test_a_search_asks_an_instance_s_step_on_one_call_once`).
- **A set built for every state is built from a list.** The memo's key (`_State.signature`) and
  the key a step is read back by (`_Search.policed`) are built for each state and each call
  tried, and so is each class of call a compared state may still make (`_Search.available`), from
  list comprehensions, which CPython fills in fewer steps than it runs a generator. The two sides'
  classes are compared in one pass, which stops at the first the failure could not make.
- **Two paths join by the keys one of them lacks.** `joined` in
  `valgebra_planning/_instances.py` tells apart on each side only the keys the other side told
  apart, since a key both told apart is told apart on each
  (`test_two_sides_that_told_the_same_keys_apart_tell_none_apart_again`).

### Mining types

- **A log is read once, and each pair of slots is joined once.** A tool's slots are named the first time a
  call of it is read, each value is keyed once, and a pair two calls or a thousand show is one join
  (`mine` in `valgebra_planning/mining.py`, `test_slots_holding_one_observed_value_are_one_type`). Read a
  value and a slot at a time, a log of 2,000 calls takes 1.7 to 2.6 times the instructions.

### Reading and writing programs

- **A program's text is shared where it runs on.** A statement after an `if` is read once for both
  of its sides, and the paths are counted, only where some statement runs on into one or the text
  is longer than the paths allowed, since without sharing each path ends in text of its own
  (`_block` and `_statements` in `valgebra_planning/critic.py`,
  `test_what_follows_each_side_that_runs_on_is_read_once`,
  `test_a_reading_leaves_nothing_shared_to_the_next`).
- **A block's names are read once a reading.** Each loop asks what its body and the program past
  it read before binding, and a block shared by two loops, or by a loop and the one inside it,
  is read once, its answer kept by the block for the reading (`_scope` and `_SCOPES` in
  `valgebra_planning/critic.py`, `test_loops_in_a_row_are_read_in_work_linear_in_their_count`).
- **What Python refuses, asked where it may stand.** A loop's header and a handler's end in a
  colon, so a text writing no more colons than `MAX_BLOCKS` is not walked for its nesting; an
  `await`, and a name `_bindable` refuses, are tested where the reader reads a call, a function
  called only where one stands; and a text of ASCII alone, which `str.isascii` answers without
  reading it, is not encoded to find a surrogate. Over 20 against 60 calls of
  `read_program:parcels:0`, the reading took 1.020 of the instructions before them and takes 1.009
  (`read_program`, `_call` and `_parsed` in `valgebra_planning/critic.py`).
- **A test's operators are asked of one set.** An operator is an instance of its class alone, so
  `issuperset` over the classes a test holds says in one call whether a program may write it, and
  the reason is worked out for the one refused. What ends a block is asked for a test first, the
  end most blocks have. Over 5 against 15 calls of `read_program:parcels:0`, a generator for each
  kind of operator refused took 1.019 of the instructions (`_comparison` and `_names` in
  `valgebra_planning/critic.py`).
- **A name is read once.** Whether Python spells a name, and how a program writes it as a member,
  are kept by the name, and an ASCII name is in NFKC as it stands (`spelled`, `member` and
  `alias` in `valgebra_planning/program.py`).
- **A program naming every tool as Python spells it is kept as it is**
  (`test_a_program_of_tools_each_called_by_its_name_is_kept_as_it_is`), and its stubs ask no
  two tools whether one alias spells both: two collide only where an alias differs from its
  tool's name (`stubs` in `valgebra_planning/codemode.py`,
  `test_a_library_one_alias_spells_twice_is_refused_by_stubs_and_by_plan`).
- **A place is compiled once.** The notes `check` makes read a place below a result in the set its
  slot compiled (`_Read.set_of` in `valgebra_planning/meaning.py`,
  `test_a_place_s_set_is_the_one_its_slot_compiled`).
- **A program is written in one walk.** `render` writes each block and reads, as it goes, the
  names it binds and reads and the aliases it calls, and writes the program again, each call off
  the tools module, only where an alias meets one of those names. Over 20 against 60 calls of
  `render:parcels:0`, a walk for the names ahead of the writer took 1.53 of the instructions
  before it, and the one walk takes 1.22 (`_rendered` and `_ending` in
  `valgebra_planning/program.py`,
  `test_a_tool_whose_alias_the_program_holds_is_called_off_the_tools_module`).
- **A branch is rebuilt by position.** The planner's rewrites and `renumber` give a branch new
  sides through `sided`, which builds it from its fields in order, where `dataclasses.replace`
  reads each by name (`sided` in `valgebra_planning/program.py`,
  `test_a_negated_test_renders_as_written_and_reads_back`).
- **A docstring's words pass as they stand where a screen prints each.** What a stub's docstring
  cannot hold is a character no screen prints, or three quotes, so a text is asked for the one by
  `str.isprintable` and for the other by a substring test, and is written again only where it
  holds either. Over 5 against 15 calls of `stubs:parcels:0`, a pattern searching each text for
  both takes 1.065 of the instructions (`_docstring` in `valgebra_planning/codemode.py`,
  `test_a_description_is_escaped_and_its_later_lines_indented_in_a_docstring`).

### Holding a call

- **A record a run copies is copied by calls to its fourth level.** A run copies each value a tool
  returns and each argument it gives one, most of them records of a few fields. An array or an
  object is copied whole and only what is no scalar in it is copied in turn, with no list of what is
  left and no walk of the rest: a record of two texts takes 0.47 of the instructions of the walk
  that reads a value of any depth, and one holding an object of two numbers 0.56. Each object is
  still copied once, however many places hold it (`_copy` in `valgebra_planning/run.py`,
  `test_the_levels_a_record_opens_with_are_copied_with_no_list_of_what_is_left`,
  `test_an_object_at_many_places_is_copied_once`).
- **A call copies the one instance it moves.** A policy with `per` holds an instance for each value
  a session named, and a call carrying one steps that value's alone, so what a refusal takes back is
  that instance, where no lapse moves the others with the time. In a session that named a thousand objects, copying every instance takes about 30 times the
  instructions of `gate:robot-skills:9` (`Monitor.snapshot`, `Monitor.undo` and `Monitor.alone` in
  `valgebra_planning/policy.py`,
  `test_a_call_s_checks_copy_one_instance_however_many_the_policy_holds`).
- **A call that gives one of two arguments reads the pairs that hold its value.** A policy `per` an
  object and a person holds an instance for each pair, and a mug put down is a call on every pair of
  that mug. An index from each value to the tuples holding it bounds the search for those the call
  agrees with (Roşu and Chen 2012, Fig. 4), and what a refusal takes back is those alone. With 4,000 pairs
  held such a call takes 9.9 µs, where reading each pair takes 1.1 ms. The index is made at the first
  such call, so a policy whose calls all give both keeps none (`Tuples` and `Monitor.agreeing` in
  `valgebra_planning/policy.py`, `test_a_call_giving_one_value_reads_the_tuples_it_agrees_with_alone`,
  `test_the_index_reads_the_name_fewest_tuples_hold_and_keeps_none_dropped`).
- **A choice between two inputs a task holds alike is named with no proof of the other program.** An
  exchange of two inputs of one schema that no flow rule parts is a symmetry of the task (Messa and
  Pereira 2026, §5.1), so the program exchanging them is proven as the first is. The inputs fall
  into kinds once a task, and those lying in an argument's set are found once an argument, so a
  critique asks a lookup for each place where it would walk a program for each two inputs. A
  critique of the robot's grasp that names three objects beside the one it takes is 1.14 of one that
  names none, and 1.37 with both asked at every pair. An exchange a rule or a set may refuse is
  walked (`Task.kinds` and `Task.inside` in `valgebra_planning/contracts.py`, `_Choices` in
  `valgebra_planning/_alike.py`, `test_a_symmetry_is_asked_of_no_walk`,
  `test_a_program_is_walked_again_only_where_the_sets_let_an_input_in`).
- **The fields an argument takes are found once, and most by a member it refuses.** A field stands
  for another only where its set lies in the argument's, and a library's arguments are few sets, so
  each result keeps the fields that lie in each. A field of one JSON type is not asked of an
  argument of another, and a member the argument refuses refutes the inclusion: a verification
  drew one of most fields, where valgebra builds the automata of two patterns to tell them apart.
  A critique counts 0.89 to 0.99 of the instructions of one asking valgebra of each field and place,
  and the first of a process 0.60 to 1.00 (`Contract.fitting` in `valgebra_planning/contracts.py`,
  `_Fields` in `valgebra_planning/_alike.py`,
  `test_a_field_lies_in_an_argument_by_its_type_and_its_members_before_valgebra_is_asked`,
  `test_no_member_is_drawn_of_a_field_of_another_type_than_the_argument_s`).
- **What `check` asks of a library is gathered once.** The sets no gate takes are found for all its
  destructive tools together, a goal is asked of the fields its tools return before the places below
  them are read, and the arguments of a tool read the fields they take where a critique reads them.
  Its findings count 0.52 to 0.75 of the instructions of each gathering its own (`findings`,
  `_ungated` and `_unmet` in `valgebra_planning/meaning.py`,
  `test_a_goal_or_a_stop_no_result_meets_is_named_with_the_nearest_member`).
- **A state under a lapse is read as it is until the first lapse is due.** A state leaves by its lapse
  no sooner than its seconds past its earliest entry, so holding one works out that time, and each
  reader before it asks no lapse. The robot's gate under a yes that lasts takes 0.43 of the
  instructions of looking for a lapse at every reading, and 0.12 where each of a hundred objects has
  a yes of its own (`Monitor.hold` in `valgebra_planning/policy.py`, the `timed` cases of
  `tools/perf.py`, `test_of_two_states_held_the_first_to_lapse_is_read_as_it_does`). Calls out at
  once may each enter a state anew, so nothing is read from that time while they are
  (`test_a_yes_lapses_from_its_first_entry_in_any_order_the_calls_out_acted_in`).
- **What each check reads together is paired once.** A run steps a policy's monitor and one with its
  lapses left out at each call, each result and its end, so `_runner` in `valgebra_planning/run.py`
  pairs the two as it builds the run, where a `zip` at each check pairs them anew: a run of three
  calls under one policy takes 0.93 of the instructions, and one of four 0.95
  (`test_a_lapse_only_the_run_s_clock_reads_is_its_timing_however_short`).
- **What few runs hold is one object made when it is needed.** The calls no answer came for, the
  tools that end them and the call out beside them are fields of `_Late` in
  `valgebra_planning/run.py`, made by the first call held beside another: a run each call of which is
  answered reads one field for None, where four fields of the run cost it 1.02 to 1.01
  (`test_a_run_holds_a_walk_that_timed_out_until_a_stop_that_ends_it_is_answered`).
- **Orders are followed only while calls overlap.** A policy holds the states every order of the
  calls out at once leaves, by the moment each has reached. A call alone acts in one order, so it is
  stepped at once, and the calls out are told apart only when a second is sent beside it. A walk, a
  stop sent past it and a second stop take 3.0 times the instructions of the same three calls one
  after another, 3.5 under a lapse (`Gate.stepped` in `valgebra_planning/proxy.py`, `Race` in
  `valgebra_planning/_orders.py`,
  `test_a_gate_holds_every_state_an_order_of_the_calls_moments_leaves`).
- **What is closed is not closed again.** The states held hold each one a call out may move another
  to. A call sent adds what its own moves lead to, and the time that passes adds a lapse come due and
  a later entry into a state that lapses, so each step asks those alone. Asking every move of every
  state at each step takes 1.2 times the instructions for the three calls above (`Race.spread` and
  `Race.closed` in `valgebra_planning/_orders.py`).
- **How a policy reads a call is kept by the transitions the call meets.** Two calls meeting the same
  ones are read alike, so the moves of one are looked up for the next, and a policy keeps 256 of
  them (`Reading.of` in `valgebra_planning/_orders.py`,
  `test_a_policy_keeps_so_many_readings_and_reads_a_call_past_them_alike`).
- **An instance is left unread until a state of its may lapse.** Under a lapse each call moves every
  instance by the time that passed, and an instance is as it was until the first of its states is
  due. In a session that named 1,000 values, three calls take 0.08 of the instructions they take
  reading each instance (`Monitor.elapse` in `valgebra_planning/policy.py`,
  `test_an_instance_lapses_from_its_first_entry_however_many_calls_were_of_others`).
- **The instances are read together only once a lapse moved one.** A call moves its value's instance, so
  that one alone is asked, as the next call is read, whether it holds what a new one would. A lapse moves
  others, and only then is each asked. With a yes every other second that lapses after 30, a
  monitor holds 16 instances however many values were asked of, where keeping each it holds 1,000 after
  1,000 and reads the time of all of them at each call (`Monitor.forget` in
  `valgebra_planning/policy.py`, `test_a_yes_that_lapsed_leaves_no_instance_past_the_next_call`).
- **A function sets what a refusal holds beside its text.** The agent reads the refusal as a text, and the
  record reads the rule and the place it holds. Built by its class it costs 4,110
  instructions, and by a function that builds the text and sets the two slots 2,927 (`_refusal` in
  `valgebra_planning/proxy.py`).
- **What names a refusal's keyword is kept by the contract.** A refusal names the keyword each
  failure breaks, which reads a part of the schema compiled, and withholds each key the schemas do
  not declare, whose names are read off both. `Contract.refused` in
  `valgebra_planning/contracts.py` keeps the names, and the compiler for the next refusal of the
  arguments or of the result. A compiler answers one thread at a time, so a refusal beside one
  under way takes another, and a contract holds as many as it refused at once
  (`test_a_contract_s_refusals_keep_the_compiler_that_names_their_keywords`). What a keyword asks for
  is kept beside the compiler by its location, 64 of them, since a recursive schema has no end of
  locations: written anew at each refusal it takes 8% of one
  (`test_a_contract_keeps_what_its_keywords_ask_for_and_so_many_of_a_recursive_schema`). Over 5 against 15
  calls, `refused:parcels:0` takes 0.43 of the instructions it takes reading both afresh and
  `refused:robot-skills:9` 0.61, and a first refusal 1.02 of either. Over 66,000 refusals of
  values each its own, a contract grows by at most 3 kB.
- **An instance a new one would be is not held.** A gate reads every instance at each call, so an
  instance holding the states a new one starts in is dropped as the next call is read, and a
  session of 2,000 objects answered no takes 0.229 of the instructions it took keeping each. The
  check of a value's call builds no tuple: comparing pairs took that session, answered yes, 2.5 M
  instructions more, its collector run more often over the instances it holds (`Monitor.forget`
  in `valgebra_planning/policy.py`,
  `test_a_value_answered_no_leaves_no_instance_past_the_next_call`).
- **A call reads the principals who called since the last.** A bad state any client reached stops
  every call, so a gate read each client's instances at each. An instance moves by a call of its own
  client's, and by a lapse, so one read to hold no bad state is read again once its client calls, or at
  each call where a lapse may take it to one. The last to call is left for the next call to read. After
  200 clients who each said yes, a call takes 0.05 of the instructions it takes reading each, and
  one client's calls 0.94 (`Gate.stopped` and `Gate.rest` in `valgebra_planning/proxy.py`,
  `test_a_gate_reads_each_principal_as_one_that_drops_none`). A gate of each client's own is dropped
  the same way, two read at each call, so a call after 4,000 clients takes as long as after one
  (`_Callers.rest`, `test_a_customer_whose_gate_holds_nothing_is_kept_no_more`).
- **A result is held to one schema.** The SDK's client checks each result against the schema its
  server lists, before a run or a proxy holds it to the contract, and on the loop that sends a stop.
  `connect` in `valgebra_planning/servers.py` builds a client that makes no such check: a result of
  40,000 points of three numbers holds the loop 17 ms, and 396 ms with the SDK's check beside the
  contract's (`test_a_stop_is_sent_while_a_result_a_server_s_pattern_backtracks_over_is_read`).
- **A number the wire writes as null is found in valgebra's algebra.** The gate holds each call's
  arguments, each result and each person's answer to the JSON values whose every number is
  finite, written as valgebra-jsonschema writes its JSON values, each float bounded: a record of
  two strings is read in 1,426 instructions where the set compiled from a schema takes 2,506, and
  one of a thousand rows in 0.43 M where that takes 2.9 M and the rows' own contract 0.91 M. A
  session of 2,000 objects answered yes takes 0.35% more instructions than with no such check
  (`FINITE` in `valgebra_planning/contracts.py`,
  `test_the_finite_values_are_those_holding_no_number_that_is_not_finite`).
- **A text that repeats an argument is compared as it is.** Two JSON values are one where their JSON
  texts are, which tells 1 from `true` and joins it to 1.0, and a string equals no value of another
  kind. So a field holding a string is compared with the argument and neither is written: a call
  through a gate that holds two such fields to their arguments takes 0.96 of the instructions of one
  that writes the four texts (`Contract.about_another` in `valgebra_planning/contracts.py`,
  `test_a_reply_passes_where_its_field_is_the_argument_as_one_json_value`).

### Importing the package

- **A command loads what it reads.** `check` plans nothing, `plan` reads no meaning, and neither
  compares privileges, so `valgebra_planning/cli.py` imports the planner, the critic, the notes, the
  stubs and the privileges in the command that calls each. `import:cli` takes 0.41 of the
  instructions of one that imports them all at its top. `valgebra_planning/library.py` imports the
  module that reads types and results off seen calls where a library holds some, which takes 0.97 of
  those of one that imports it at its top (`test_a_command_imports_no_module_another_alone_reads`).
- **A run loads no verifier.** A run walks its program only under an implicit flow rule, for the
  tests what follows each loop runs under, so `_runner` in `valgebra_planning/run.py` imports
  `exit_tests` there. `import:run` takes 0.68 of the instructions of one that imports it at its top,
  and `import:proxy`, which runs no program, 0.74
  (`test_a_module_that_runs_a_program_imports_no_verifier`).
- **An error's class is read where something loaded it.** The module of the mcp client that names
  `OAuthError` loads 30 more, SQLite's among them, and only a client that asks for a token loads it.
  No error is of a class nothing has loaded, so a handler asks `sys.modules` first (`_unauthorized`
  in `valgebra_planning/servers.py`,
  `test_a_server_is_read_with_no_authorization_loaded`). `servers` and what it loads take 1.7 times
  the instructions with the class imported at its top.
- **A record nothing compares generates no method.** Python writes a dataclass's methods as source
  and compiles it, at each import: a frozen one of six fields takes 3.4 M instructions to define, one
  with no equality and no `repr` 0.9 M, a named tuple 1.4 M and a plain class 0.06 M. The plain one
  of four fields is built in 0.64 of the instructions of a named tuple too, and read in 0.35. A private
  record is a plain class where it has few fields, as `_Given` and `_Read` in
  `valgebra_planning/verify.py`, and a dataclass with `eq=False` and `repr=False` where it has many,
  as `_Walk` and `_Search`. A subclass of a dataclass that adds two fields is a plain class too: the
  decorator would write a method over all it inherits, 65 fields in `_Ending`. A compared class of few
  fields may have its methods written out: `Next`, which holds nothing, takes 0.05 M instructions to
  define so, where a frozen dataclass of no field takes 2.2 M.
- **asyncio is imported where a server is asked.** A session with a server needs asyncio, and the
  run of a program, which imports it; planning, critiquing and checking a library's own tools need
  neither. `_served` and `_run` in `valgebra_planning/cli.py` import them for the command that opens
  a session, as they do the `mcp` extra
  (`test_a_command_asking_no_server_imports_nothing_a_session_needs`). On CPython 3.15.2 with
  valgebra 0.0.46, under cachegrind, a process that imports `valgebra_planning.cli` takes 351 M
  instructions, 0.73 of the 479 M it takes with asyncio and the run.

## Measured and not taken

Each of these is read beside the code above by `tools/perf.py`, or by an answer it would change,
and stays out.

- **A run's copy of a value made by recursion alone.** `_copy` in `valgebra_planning/run.py` makes a
  call for each array and object of the first four levels, and `_below` copies what is deeper off a
  list of what is left. Calls at every level go as deep as the value does. A schema naming itself
  admits values nested 300 levels deep, so a caller that has spent most of Python's stack would see
  a value its set admits end the run in a `RecursionError`
  (`test_a_result_as_deep_as_its_set_admits_is_the_run_s_own`).
- **The fields a test into the goal may part, kept by the tool.** `_Search.observed` passes over the
  others after each call. Kept once a search, they take `plan:robot-skills:6` 0.992 of the
  instructions, and `plan:parcels:3` and `plan:bookings:0` as many as before.
- **The tools that only read tried first at each step of the search.** Where no strong program
  exists, that order moves which weak one is found first, and one may open with a read a rule names
  and nothing after it needs. Choosing among the strong programs found leaves each weak one as it
  is.
- **One question for many sets.** Whether a set shares a value with any of many is one question of
  valgebra's, the set against their union. Over 512 sets, each a `pattern` of its own, the union
  takes 16 times as long as a question for each set, with valgebra 0.0.39 on CPython 3.15, and is
  left undecided, where each question alone proves its set apart.
- **A field-by-field proof that a return is reached.** The record of the fields' sets inside the
  result, each field not empty, proves what one value shows. The emptiness of a `pattern` builds
  its automaton, so the first call costs more, where the value costs a draw.
- **`is_empty` for a meet, in place of `relation_to(nothing)`.** It reads no lower on a repeated
  call, whose meets are kept, and a little lower on a first, and it says only whether a set is
  proven empty, which leaves a set valgebra proves inhabited and one it does not decide alike.
- **A reference's hash kept with it.** Kept at its first hashing, the robot's confirmed grasp
  counts 3% fewer instructions, and the smallest verifications 7% more on a first call, which
  make references and hash each about once.
- **How many values hold each set of cells, in the failure memo's key.** Counted into the key,
  each count apart, for the values an argument of a tool a policy reads takes, the memo answers
  a failed state only where the counts agree, even capped at the depth left: the robot's
  confirmed grasp expands 22% more states than with the calls each state may still make read
  beside the key, a failure answering every state that can make no call it could not.
- **A failure searched to a depth answering a shallower one.** A state with no program within
  some steps has none within fewer, so a failure could answer it at any smaller depth, as a
  transposition table's entry does; the robot's tasks expand no fewer states, and each answer
  would count a cut a search at the smaller depth might not make.
- **The last step searched without the failure memo.** With one step left few tools are called, so
  a state could be searched again in place of being looked up: the robot's confirmed grasp counts
  4% more instructions, and its pick under tools that may fail half as many again.
- **One kept step for a policy's call.** The step of a whole call, kept by the states, instances,
  call and keys it read, is asked again less often than the step of one instance, kept by its
  states and the call alone: without the second, the robot's confirmed grasp counts 21% more
  instructions. Without the cells of the last state's keys kept, it counts 10% more, and 4% more
  with those cells read off the state's references directly.
- **Each binding's cells read by the identity of the state's references.** A map of the last
  state's references by identity spares `_State.cells` a scan per binding, and counts no fewer
  instructions.
- **A failure's state released once its calls are read.** It frees memory and no instruction,
  and no test can read it.
- **`Verification.returns` built when it is read.** It would hold validators until then, and a
  validator does not pickle, so a verification would not.
- **A string with a line break asked of a set, in place of one drawn from it.** A set that holds no
  such string holds no text on the lines beside any of its strings, so one question would spare
  `_around` in `valgebra_planning/meaning.py` its draw. On a first call, the one `check` makes, the
  question builds the automaton of each `pattern`, and the notes on the results' texts take 1.8 to
  2.0 times the instructions; asked again, 0.3 to 0.6.
- **Python's own compiler asked whether a program is well formed.** Compiling a program costs
  half a reading again, and 12% to 19% of a small critique, so the reader refuses what the
  compiler refuses where it reads each node, and a test compiles every text it draws to hold the
  two to one answer.
- **A random stream for each predicate.** A pool's draws come off one stream in the order of the
  predicates' names, so another stream draws other candidates, and other cells and witnesses.
- **Every draw kept the first time its path is met.** The cells' pool, a slot's first values and
  the member a slot draws are drawn by most first calls, and each is small beside the stream's
  state, which keeping it reads: kept at its first meeting, the smallest verifications and
  critiques count 4% to 5% more instructions on a first call, and the bookings plan 2%.
- **A key every record holds left out of a shrink's tries.** A refuted record lacking a field is
  shrunk a key at a time, and a key valgebra proves every record of its set holds is never
  dropped; leaving it untried counts 0.4% fewer instructions on sixty programs with mistakes,
  where the membership each kept try asks is the cost.
- **The reader's names walked off one stack.** What a program binds, calls and reads is read a
  block at a time, a call each; one loop over a stack of blocks counts no fewer.
- **The objects holding a key, kept by the key.** A key test builds them at each walk; kept, the
  verify cases count no fewer.
- **The values of a set of cells, kept a search.** A call's record reads each binding's cells as
  one set, their union; with the record built for the first step asking it, a search builds few
  of them, and keeping them counts no fewer.
- **The listed values of every field, found at the first reading.** Each is read off its schema by
  compiling it, and most fields are never asked.
- **A case's parts asked of valgebra directly.** A part a guard cuts is a set built for the
  question, and asked through `inside` and `emptiness` it is hashed for their keys, which reads
  every node and constant of it: asked directly, the robot's confirmed grasp counts 0.07% fewer
  instructions on a first call, and the cases are kept whole anyway. Through the kept answers,
  each part asked is counted, and what a guard's inclusion spares is held by the count.

## Limits

- **A first call costs more than one repeated**, by the slots, members and draws it finds, and by
  the sets valgebra builds, an automaton for each `pattern` among them. A process that answers
  once pays it once.
- **The kept answers are bounded**: a library with more pairs of sets than `_PAIRS` in
  `valgebra_planning/contracts.py`, or a reach with more than `_MEETING` in
  `valgebra_planning/_reach.py`, asks some of them again, and reads no different answer.
- **The cells are minterms**, so predicates that overlap one another cut more of them, and no kept
  answer changes how many ([the method](method.md#the-cells)).
- **Predicates that cross one another double the cells.** n predicates of one kind cut at most
  2ⁿ cells (D'Antoni and Veanes 2017, Thm. 4), and that many where each way of lying inside
  some and outside the rest holds a value. The patterns `^.{k}a`, for k from 0, are such: tools
  each taking a string of one and returning a string of the goal's `^g` cut 1,542 cells at ten,
  which `abstract` reads in 1.1 s, 6,150 at twelve in 7.6 s, and 24,582 at fourteen in 42 s, the
  median of five runs for ten and twelve and one run for fourteen, with valgebra 0.0.41 on
  CPython 3.15 on a quiet machine. Each two more take about six times as long, so a library
  holding more than a dozen such predicates of one kind is past what `abstract` is for. The
  examples' tasks cut at most 22 cells, from 18 predicates, each in milliseconds.
- **Three coarser abstractions are not taken,** and none is measured here. Cubes of at most k
  predicates (Ball et al. 2001, §5.2) cut coarser cells, which prove fewer inclusions, so a
  program the minterms find may be lost. A cone of influence (Ball et al. 2001, §5.2)
  asks each question of only the predicates it can meet: the cells are cut within each kind already, and
  of only the tools a program can reach the goal through, but predicates of one kind that all
  meet one another, as the patterns above do, are each in every other's cone, as in `reverse`,
  where every pair of pointers may alias and the cone left the exponential (Ball et al. 2001,
  §6.2). The Cartesian reading (Ball et al. 2001, §4.6) holds, for each value and each
  predicate, whether the value lies inside, outside or either, n answers in place of up to 2ⁿ
  cells, and drops what the predicates say together: a value two tests narrowed lies in the
  meet of their sets, and an argument holding that meet and neither set alone takes it only by
  the cells.
- **A session that names many values costs its proxy more a call.** Whether a policy holds a bad
  state is read of each instance before a call, one state a value. A policy with `per` and a lapse
  copies every instance besides, for the refusal that takes a call back.
- **A run's calls are not counted here**: what one checks is a membership of its arguments, of each
  rule's guards and of its result.
