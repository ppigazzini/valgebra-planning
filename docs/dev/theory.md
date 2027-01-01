# The theory

What the method rests on, and which code each result holds up. A citation here is a claim
that a named item of the package exists because of a numbered result, not a reading list:
[the works cited](../references.md) is the list of works, and this page is the account of
what in `valgebra_planning` each one supports, and of the tests that fail when the account is
false. valgebra's own theory, the sets, the decision procedure and its bounds, is valgebra's
page; this one starts where a set is a predicate a plan reads.

A citation is a key and a place, `(Cimatti et al. 2003, Def. 2.10)`, as
[the rule for citing a paper](writing.md#citing-a-paper) says, and the place is the number the copy on the
references page prints. A work cited only by a user page, for what an agent faces or for a
pattern this package follows, is on the references page alone: no code rests on it.

Each claim ends in a tag. **LOAD-BEARING**: code here implements the result. **DEVIATION**: the
code departs from its source on purpose, and the claim names the cost. Each is followed by an
`IMPLEMENTED-BY:` line naming the items resting on it, a module as `cells.py` or an item in it
as `_reach.py::_reachable`, under `valgebra_planning/`, and a `HELD-BY:` line naming the tests
that fail when the claim is false.

`tools/docs_lint.py` holds the page and the package to each other: every citation in the
package and on this page carries its place, every item an `IMPLEMENTED-BY:` line names exists
and cites a work its claim cites, every item citing a work is named under a claim citing it,
and every `HELD-BY:` name is a test. Where the papers are at hand, which is only in the
author's clone, it also reads each place any tracked file cites in its paper and refuses one
the copy does not print. What no check reads is an item implementing a result and citing
nothing; a reader decides that an item is a theorem, and the lint holds the citation once it is
written.

## The cells

**A predicate is exactly a union of cells.** The cells are the abstract states of predicate
abstraction: the canonical monomials over the predicates a plan reads, each taken inside or
outside (Graf and Saidi 1997, §2.2), which are the minterms of the predicates in an effective
Boolean algebra (D'Antoni and Veanes 2017, §2.1). They are cut within each of the seven kinds of
JSON value, which partition the values, so every value lies in exactly one cell of its kind, and
an inclusion between two predicates' cells is an inclusion between the predicates. A part of a
cell is dropped only where valgebra proves it empty; one it neither proves empty nor finds a
member of is kept as undecided, which can cost a plan and never admits a wrong one. A part is
the predicates it lies inside, met, less those it lies outside, joined, and one set less another
is empty exactly where the first lies inside the second (Frisch et al. 2008, §4.1). So a part
whose emptiness valgebra leaves open is asked as that inclusion, which valgebra reads in ways it
does not read a difference. valgebra's integers hold each instance of a subclass of `int`, which no
JSON text writes, and a part inside a range of integers may hold such an instance alone, one no
listed number equals; two JSON numbers are equal where their values are (JSON Schema 2020-12 Core,
§4.2.2), so the range's numbers, tried one by one, tell whether the part holds a JSON value, and
whether a link's range reaches outside its list. Each abstract variable stands for one concrete predicate, so the
planner names each set it reads by its kind, its tool or input and its path, apart: a name
joined into one text would spell the argument `c` of a tool `a.b` and the argument `b.c` of `a`
alike, which MCP allows, and read the second under the first's predicate.
**[LOAD-BEARING: cells-are-minterms]**

IMPLEMENTED-BY: cells.py, cells.py::_pair, planner.py::predicates

HELD-BY: test_two_places_one_dotted_text_spells_are_two_predicates_and_written_apart, test_a_predicate_is_exactly_the_union_of_its_cells, test_the_kinds_partition_json_values, test_every_value_lies_in_a_cell_the_abstraction_kept, test_every_edge_and_listed_value_lies_in_a_kept_cell, test_cells_are_decided_and_the_relations_asked_once_each, test_a_string_past_every_length_bound_is_a_candidate, test_a_part_valgebra_leaves_open_as_a_difference_is_decided_as_a_pair, test_a_part_s_pair_leaves_out_a_predicate_apart_from_one_it_lies_inside, test_a_cell_of_drawn_ranges_stands_exactly_where_a_number_lies_in_it, test_a_drawn_range_passed_under_a_test_is_refuted_exactly_where_a_number_breaks_it

## Strong programs

**A program is strong when every path returns inside the goal.** The planner searches for a strong
solution under nondeterministic outcomes: one whose every execution ends in a goal state, whatever
outcome each action has (Cimatti et al. 2003, Def. 2.10). An outcome is a cell of a tool's result,
so the outcomes are the cells of its output set rather than a list. A branch on a runtime type test
is an observation, and the program a conditional plan, `if o then π1 else π2` (Bertoli et al. 2006,
Def. 2.8). Where no strong program exists within the bound, a weak one is returned with each stop
naming the cells it leaves uncovered: one that reaches the goal on some execution (Cimatti et al.
2003, Def. 2.10). Which one is not the listing's: the tools are tried in their names' order, and
among the weak programs each first call gives within an expansion budget, and each first test of a
value the task holds, an observation splitting the belief for a program on each side (Bertoli et al.
2006, Def. 3.6), the one stopping on the smallest share of its outcomes covers the most of what the
inputs may hold, and is returned: a stop ends one leaf of the belief execution tree (Bertoli et al.
2006, Def. 3.6), and takes the share of the outcomes the tests on the way to it leave, a value's
cells counted alike. That count is an estimate, so a program making a call more is returned only
where it takes a hundredth off the odds of a stop. The search returns the first program it finds,
and past a call it searches on before it tests a guard a policy reads off the result, so its first
program may ask a question again on the answer before it, once for each step of the bound, taking
every step of it: a first call's program that does is searched for again within its steps less one,
and the shorter kept where it ranks no worse. A task may name goals in the order it prefers them.
Any set of states is a goal (Cimatti et al. 2003, Def. 2.9), so a program each path of which
returns in one of them is a strong solution for their union, as one table is strong for one goal and
weak for a part of it (Cimatti et al. 2003, Ex. 2.12): the planner searches a strong program for the
first, else a weak one whose stops a program toward the next fills, the goal after it where one has
neither, and verifies the whole against the union; one it leaves no stop in is strong for the union,
so a search asked for a strong program alone returns it. Where each leaves a stop, as where a call
toward the first goal rules the next out, that search returns a program strong for the union, which
wins the goal it can be sure of as an adaptive strategy does before it keeps a better one open (De
Giacomo et al. 2025, Def. 4), and of two weak programs whose stops are filled, the one returning
past the first goal on the smaller share ranks first, after what each stops on at each count of
errors; it is the first at the least bound, so it may try for no better goal
where a longer one would. No program is strong for a goal, nor with its stops filled, where none is
for the union within the same bound, so the union is searched first. A test goes where one side of
it stands alone with the same links proven and no larger a share left: an observation splits a
belief for a program on each side (Bertoli et al. 2006, Def. 3.6), and one program good from the
whole belief needs none. A call the search makes before a test that only one branch needs moves into
that branch, since one action can always be postponed to observing (Bertoli et al. 2006, §6.2); the
program is verified again, and the move kept only where every link and every stop read as before. A
read is made again after an action, to see what the action left (Mansoor et al. 2026, §4.1), so one
made again with no call that may act between the two is the observation made already, one asked of a
field the library says repeats the argument among them, and a test the path took splits the belief no further (Bertoli et al. 2006, Def. 3.6). A field of a call's result
whose declared set lists its members and meets the goal without lying inside it is tested on the
members it lists that the goal holds, an observation splitting the belief (Bertoli et al. 2006, Def.
3.6): one side returns, the other takes a strong program or stops, as a weak plan may (Cimatti et
al. 2003, Def. 2.10). Where it lists some members beside a set the goal holds, as a `null` beside an
identifier, the test names those the goal does not hold, the same observation with its sides the
other way round. A record meeting a goal written as one is told by the fields of it that list their
members, a test of each on those some value in the goal carries there, and is returned past them all
where valgebra proves that every value carrying them lies in the goal. The members are the tool's own, so the test narrows what a call returned; the
planner writes no such test of a task input or a free-text field, since a value equal to the goal's
member is then no outcome any call reported. A test of such a value for a tool's argument may leave
it inside the goal too, and shows as little of who reported it, so no path returns one such tests
alone put there: it fills the argument, and the path returns what the call reports or what lay
inside the goal before the test. A field its record declares and does not require is held only on the side of a key test, the
same observation on whether the key is present. The test leaves of the record the values carrying
the key (Bertoli et al. 2006, Def. 3.4), and the `then` side holds the field and each one below it
every such value carries (Castagna 2023, §3.2.2). A record whose schema lists beside it members
that are no object, as a `null` for no record, is tested on those members, `not in (None,)`: a test
that a value is of a type refines it in each branch (Castagna et al. 2022, §1), so where valgebra
proves every value outside the members an object, the `then` side holds the record as that set, read
through the one branch of each union admitting an object, and each field every such value carries.
A weak search writes the test toward a field it
opens that meets the goal, on a call's result, on a field the result guarantees, or on one another
key or member test opens, and its other side takes a strong program or stops (Cimatti et al. 2003, Def. 2.10).
A strong search writes one only where the side lacking the key holds more than the path did before
the test, and a member test only where the path holds the value it tests, which its side among the
members holds narrowed to them, as a tool taking a `null` asks. A schema may relate two keys, as an `anyOf` requiring one or the other, and an invariant
`¬a ⊃ b` makes `b` known wherever `¬a` is (Muise et al. 2014, Def. 2): where valgebra proves that
every value of the record lacking the key carries another field, the side lacking it holds that
field, and a program strong on both sides is strong past the test. Elsewhere that side holds what
the path held before, so a program strong past the test is strong without it. With three keys a
value carries one of, the absence of one makes no single other known, and the absence of two makes
the third: what the side lacking a key knows is the absence of each key tested before it, so a test
of a second key there may end strong where the first alone does not. A weak search writes that test
on the side lacking a key where no program is strong there, toward the goal or a later one: a
policy dominates another where it reaches the goal in every environment the other does, and a
best-effort one follows a strong policy where one exists, else a weak one (Aminof et al. 2026,
§2.2), so a stop where a test of another key reaches the goal on some outcome is dominated. Where
valgebra proves that no value lacking the keys before carries it, as a `dependentRequired` naming
one, the key is not tested. The result's own keys are read through each branch of its schema, and below the result only
the keys its records declare. Each test parts the outcomes that came to it, so a program under
several of one result is searched for only where none toward that goal is found under one. What a
path knows of a result stays known (Bonet and Geffner 2011, Prop. 3), so a program past some tests
is one past all: one search with the fields of each shown answers for every choice of them, and its
program is written under the tests of the fields it reads, a field filling an argument as one
meeting the goal does. A sensing action applies only where what it senses is not known (Muise et al.
2014, Def. 2), and a value of a result may be known to lack a key its record declares, or to lack
one where it carries another: where valgebra proves that no value of the result carries a key, no
path tests it, and where it proves that none carries every key a program reads, no path tests them
all, and the program is searched for again with one of them left out, and each test past it. Their
completeness theorems are of actions with one outcome (Bonet and Geffner 2011, Thm. 11; Muise et al.
2014, Thm. 2), which a call is not, so none is claimed here. A stop on a value no predicate splits
leaves its one cell uncovered, and of two weak programs the one stopping only past an error, in its
block or at the error itself, ranks first: it reaches the goal on every outcome of the calls that
answer, strong over the domain with no error (Cimatti et al. 2003, Def. 2.1), as a booking does
where a read of one that may not exist does not. Of two leaving as much there, the one making fewer
calls where no tool errs ranks first, and then the one whose stops lie past more errors: it calls
another tool where the first errs, and stops only where both do. A field past the levels of a result
a slot holds is read by no search; where none finds a program and such a field meets the goal, the
reason names it. A complete planner's failure says no weak solution exists (Cimatti et al. 2003,
Thm. 3.8); this search writes no loop and reads a result to its levels alone, so a plan with none
says that no program the search writes reaches the goal, and no strong one where a strong one alone
is asked. Over drawn libraries, half of whose results are unions of records, an enumeration of the
programs of at most two calls within the method page's limits, judged by the critic alone, holds it:
each task one solves is planned, strong where that one is. A strong program found, each other tool a strong program within the same bound calls first
is named beside it (Cimatti et al. 2003, Def. 2.10). Of them all the one returned has the least
worst case, the cost of its dearest run (Aineto and Scala 2025, Def. 6), where a call to a tool that
may act costs one and a read nothing, since a read leaves the world as it was; the work gives each
action a positive cost. So a value a read gives is read, not acted for, and the names' order decides
between two that act as much. A side of a test below the start is weighed too, against a program
from each tool it may call first, from the state and within the steps the search found it in: the
strong search deepens its bound from the start, so a side the bound does not cut keeps the first
program the tools' order reaches. One takes its place where the whole program, tidied as a plan is,
then costs less: its worst case first, then its next dearest run, and so on, so a side is swapped
beside another as dear, though the worst case stays. A program is strong of the transitions its domain holds (Cimatti et
al. 2003, Def. 2.1), so a tool whose contract `refuses` some arguments it admits, an outcome no
schema states, has its error read as one whatever the errors flag says, and is never retried. A
tool whose result valgebra proves holds no value is executable where its error is read and nowhere
else, as a state-action table pairs a state only with an action executable there (Cimatti et al.
2003, Def. 2.3); its error reaches nothing a program does not reach without the call, so no program
calls it, and one that does is refuted at the call where it reads no error. An
input the task requires read is written into an optional argument whose set it lies inside before
one it only meets, the narrowest first: a value of a set is a value of each set holding it (Castagna
and Frisch 2005, §2.5), and the narrowest is the argument a value of the input's set was meant for
most nearly, where the order of an object's members means nothing. Two arguments its set lies in
alike are a choice no set makes, and the plan names it. So is a return, the first value held inside
the goal by the order the values were read: each other value the walk shows held there and inside
the goal lies in it as the one returned does, and a verification asked for ties names it.
**[LOAD-BEARING: strong-programs]**

IMPLEMENTED-BY: planner.py, planner.py::plan, planner.py::_sought, planner.py::_united, _ranking.py::_ranked, _ranking.py::_left, _ranking.py::_shortest, _tidying.py::_unrepeated, _tidying.py::_untested, _search.py::_Search.opened, _search.py::_Search.reading, _search.py::_Search.stopping, _tidying.py::_test_first, _search.py::_Search.observed, _search.py::_recorded, _search.py::_Search.carried_in, _search.py::_Search.lacking, _ranking.py::_ties, _ranking.py::_cheapest, _search.py::_Search.acting, _search.py::_Search.failure, _search.py::_Search.present, _search.py::_Search.shown, _search.py::_Search.under, _search.py::_Search.clashing, _search.py::_Search.without, _search.py::_Search.shows, contracts.py::Contract.optional, contracts.py::Contract.absence, contracts.py::Contract.empty, verify.py::_Walk.returns_none, _search.py::_Search.call, contracts.py::_unlisted, verify.py::_Walk.tied, _reasons.py::_reason

HELD-BY: test_a_goal_is_planned_toward_where_no_program_reaches_one_before_it, test_a_strong_search_returns_the_program_strong_for_the_union_of_the_goals, test_a_strong_program_toward_a_later_goal_is_found_where_the_first_rules_it_out, test_a_strong_program_alone_tries_the_first_goal_where_the_bound_holds_its_stop, test_a_strong_program_is_found_wherever_a_goal_or_a_filled_stop_has_one, test_the_reason_reads_each_test_of_a_field_into_a_later_goal, test_a_block_verifying_before_a_booking_again_takes_no_path_past_the_bound, test_a_strong_program_branches_on_every_status_and_verifies, test_a_strong_program_names_the_other_tools_one_could_start_with, test_a_strong_program_reads_where_another_acts, test_a_strong_program_is_held_to_the_path_it_acts_most_on, test_a_tool_that_refuses_arguments_it_admits_is_planned_with_its_error_block, test_a_weak_program_names_the_status_no_tool_settles, test_a_strong_program_breaks_no_contract_whatever_the_tools_return, test_the_depth_bounds_the_calls_and_tests_on_a_path, test_a_return_of_what_the_task_holds_is_strong_at_the_bound_of_no_calls, test_the_program_is_the_same_whatever_order_the_tools_are_listed_in, test_the_weak_program_leaving_the_fewest_cells_uncovered_is_returned, test_the_weak_programs_are_ranked_where_the_start_holds_no_value_a_program_returns, test_a_program_leaves_the_share_of_the_outcomes_its_stops_end, test_a_field_is_tested_into_the_goal_on_the_members_beside_it, test_a_read_made_again_is_the_first_where_nothing_acted_between, test_a_call_more_of_a_weak_program_takes_a_hundredth_off_the_odds_of_its_stop, test_a_question_whose_answer_a_guard_reads_is_asked_once_whatever_the_bound, test_a_call_whose_result_a_guard_reads_is_made_once_whatever_the_bound, test_a_return_counts_past_each_goal_before_the_one_it_lies_in, test_a_rank_reads_no_return_past_a_goal_where_a_count_of_errors_has_none, test_a_program_taking_every_step_of_its_bound_is_searched_for_again_down_to_one, test_a_program_stopping_on_part_of_what_another_stops_on_is_returned, test_one_test_of_a_value_two_arguments_take_opens_a_program_within_the_bound, test_a_program_opens_with_the_test_leaving_the_fewest_cells_uncovered, test_no_program_a_test_opens_returns_a_value_the_task_gave, test_no_program_a_test_opens_stops_while_the_start_owes_a_call, test_the_programs_a_test_opens_leave_no_plan_covering_less, test_a_preferred_goal_is_returned_where_it_can_be_and_the_next_fills_its_stops, test_where_no_program_reaches_the_preferred_goal_the_plan_returns_in_the_next, test_a_call_one_branch_alone_needs_is_made_after_the_test_that_decides_it, test_a_call_every_path_needs_stays_before_the_test, test_a_test_one_side_of_which_does_for_both_is_left_out, test_a_test_goes_only_where_a_side_may_stand_alone, test_a_weak_program_tests_a_value_for_the_tool_it_calls, test_a_listed_field_is_tested_into_the_goal_on_the_members_it_lists, test_no_input_and_no_field_listing_no_members_is_tested_into_the_goal, test_a_reason_names_a_field_past_the_levels_of_a_result_a_search_reads, test_a_key_of_a_result_is_tested_into_the_goal, test_a_field_is_read_under_a_test_of_each_key_on_the_way_a_record_may_lack, test_a_field_a_key_test_shows_is_tested_on_its_members, test_a_goal_is_read_past_two_tests_before_one_after_it_is_read_past_one, test_a_strong_search_tests_no_key_whose_absence_shows_nothing, test_a_key_no_value_carries_is_tested_on_no_path, test_a_field_a_key_test_opens_fills_an_argument, test_keys_no_value_carries_at_once_are_tested_on_no_path, test_a_key_left_out_leaves_out_each_below_it, test_a_key_absent_shows_the_one_the_other_branch_requires, test_what_a_key_s_absence_shows_is_held_of_its_own_record_alone, test_a_key_below_one_a_record_may_lack_shows_another_past_both_tests, test_the_side_lacking_a_key_calls_on_with_what_its_absence_shows, test_a_strong_search_s_distance_counts_the_fields_a_key_s_absence_may_show, test_a_key_s_absence_shows_each_field_valgebra_proves_a_value_lacking_it_carries, test_a_key_a_branch_of_the_result_alone_names_is_one_the_result_may_lack, test_every_drawn_field_a_search_reads_is_planned_and_proven, test_the_planner_writes_no_stop_a_policy_s_obligation_is_open_at, test_an_input_is_written_where_its_set_lies_in_any_member_order, test_an_input_two_arguments_hold_alike_names_the_choice, test_a_return_names_each_other_value_held_inside_the_goal_where_asked, test_a_value_held_under_no_cells_meets_no_goal_and_no_fallback_returns_it, test_the_memo_finds_a_program_where_a_search_reading_no_failure_again_does, test_every_failure_read_again_is_one_a_search_reading_none_comes_to, test_a_failure_past_an_error_answers_no_state_the_failed_call_is_open_to, test_a_second_value_of_a_set_a_call_was_made_on_lets_the_call_be_made_again, test_whether_a_program_is_found_does_not_depend_on_the_order_of_the_inputs, test_the_calls_a_state_may_still_make_are_the_bindings_its_values_allow_less_those_made, test_a_strong_program_toward_a_goal_keyed_by_a_pattern_is_proven, test_every_strong_program_toward_a_drawn_goal_keyed_by_patterns_is_proven, test_a_call_on_a_value_told_apart_is_like_no_call_on_another, test_a_value_more_than_a_failure_held_is_one_more_to_call_on, test_a_value_a_test_narrowed_is_no_other_value_of_the_set_it_left, test_a_value_in_a_constant_s_cells_is_read_beside_it, test_a_stop_two_errors_lead_to_is_counted_after_one_a_single_error_leads_to, test_no_call_is_made_where_no_tool_errs_for_a_value_to_try_again_with, test_a_reason_claims_no_program_but_of_those_the_search_writes, test_a_plan_asked_for_a_strong_program_alone_claims_no_strong_one, test_every_task_a_program_of_two_calls_solves_is_planned, test_a_field_of_a_value_that_may_be_null_is_read_past_a_test_that_it_is_none, test_a_value_past_a_null_test_is_held_narrowed_and_passed_whole, test_a_value_its_schema_lists_beside_a_record_is_the_member_tested, test_a_side_among_the_members_holds_the_value_narrowed_into_a_strong_program, test_no_member_test_is_read_where_the_rest_may_be_no_record, test_a_record_past_a_null_test_is_read_through_its_one_object_branch, test_the_side_lacking_a_key_tests_another_the_record_may_hold, test_the_side_lacking_a_key_tests_the_goal_s_key_before_a_later_goal_is_read, test_no_key_is_tested_on_a_side_no_value_carrying_it_reaches, test_the_absence_of_the_keys_tested_shows_the_last_a_one_of_requires, test_a_tool_valgebra_proves_returns_no_value_is_called_on_no_path, test_a_return_past_a_call_no_value_is_a_result_of_is_noted_and_the_call_refuted, test_a_result_is_empty_where_valgebra_proves_no_value_returned, test_an_input_a_test_alone_puts_inside_the_goal_is_returned_on_no_path, test_a_value_tested_into_an_argument_fills_it_and_the_call_s_result_is_returned, test_a_value_inside_the_goal_before_a_test_is_returned_past_it, test_no_drawn_program_returns_a_value_a_test_for_an_argument_alone_puts_inside_the_goal, test_a_reason_names_each_input_a_test_alone_would_put_inside_the_goal, test_no_booking_is_read_back_with_a_tool_no_value_is_a_result_of, test_a_retried_call_no_value_is_a_result_of_is_refuted_on_the_reading_it_rests_on, test_a_strong_side_with_steps_to_spare_is_swapped_where_the_whole_then_costs_less, test_a_side_holding_a_key_is_weighed_as_one_lacking_it, test_a_strong_side_is_swapped_for_no_program_with_a_dearer_run, test_a_strong_side_is_swapped_for_strong_programs_alone, test_a_strong_side_is_weighed_only_while_the_ranking_s_expansions_last, test_a_side_below_a_side_is_weighed_in_its_turn, test_a_goal_written_as_a_record_is_returned_past_a_test_of_the_fields_that_tell_it, test_a_program_returns_a_record_exactly_where_the_goal_holds_it, test_a_read_asked_of_what_a_result_echoes_is_the_one_before

**A side a test leaves stops where a weak program could go on.** A side lacking a key, or outside
the members a test names, takes a strong program or stops, as a weak plan may (Cimatti et al.
2003, Def. 2.10), past a test of another key on the first, and a weak program only where a policy
holds an obligation the stop may not leave open. A program going on reaches the goal wherever the
stop does and more, so it dominates the stop, and a best-effort policy follows a weak one where no
strong one exists (Aminof et al. 2026, §2.2). The search returns the first program each opening
finds, and the ranking compares openings, not the programs of a side: a side that goes on makes a
program of a branch the search tries first, which then stands before one the ranking puts first.
Where a library books a parcel, ships it and reads a shipment back, a side going on past that read
makes a plan read the shipment before shipping and ship where it finds none: three calls where no
tool errs where the plan shipping at once makes two, both stopping only past an error, and the
ranking puts the fewer calls first. Nor is a stop filled after the search where the whole plan,
tidied, then ranks first: past `c1 = say(text=text)` tested on `spoken`, the fill calls
`say(text=c1.status)`, whether the tool may act, reads only or is idempotent. The tool is given the
status it returned, a payload no task gave, so the cover the fill adds is the model's, not the
caller's. What tells a value given for an argument from one whose set merely fits it is an
observation: types mined from a log refuse the status where no call shows one value at both places
(Guo et al. 2022, §4), and a contract states no such thing. A rule in its place, that no call takes
a field of its own tool's result, loses programs: a ticket advanced twice is advanced again by the
one the first call returned.
**[DEVIATION: weak-side-stops]**

IMPLEMENTED-BY: _search.py::_Search.lacking, _search.py::_Search.observed

HELD-BY: test_a_side_a_test_leaves_stops_where_a_weak_program_could_go_on, test_a_booking_made_again_is_followed_by_a_weak_read_of_what_it_ships, test_a_listed_field_is_tested_into_the_goal_on_the_members_it_lists, test_a_call_takes_the_field_its_own_tool_returned_unless_a_log_tells_them_apart

**A call past which no path returns within the bound is left out.** A lower bound that is no higher
than what any path costs, an admissible one, proves that no path does within a budget it exceeds,
and an abstraction whose steps simulate every concrete one at no greater cost gives such a bound
(Canonaco et al. 2026, §5.4). The search reads one over sets: what a path holds is the arguments
some value of it lies inside, the goal among them, and the states of each policy. A call adds what
its result may fill and the states a step leaves, and takes nothing away; a test adds what the
value it reads may be narrowed into, a step later; and the bindings, the flow rules and the calls
made already, each of which only refuses a call, are not read. So each path of the search is one
here of as many steps, and the fewest of these is admissible. The bound reads the path on which
each call returns and each test holds, the one that ends in a return in any program the search
writes; the sides a test refuses and the blocks an error runs are searched as they come. A value that
only meets the goal adds nothing of it, but where it is a field whose members tell the goal's
values: no path returns another that a test for an argument alone puts there. A failure under a policy is compared with a state by the calls any path of a program may
make, those sides and blocks among them, so there a policy may stand in each state a result may
lead to once the call is made. Each is asked only once
a path was cut, so that a search no path of which the bound cuts still says no deeper one finds a
program. A count of none is admissible only where no finite path reaches a return, so where the
loose count is none from the start, on every pass toward each goal the task accepts, no program the
search writes exists at any bound, cut or not, and the reason says no deeper search finds one,
reading no binding. **[LOAD-BEARING: admissible-bound]**

IMPLEMENTED-BY: _distance.py, _distance.py::Distances, _reasons.py::_never

HELD-BY: test_a_search_leaving_out_the_calls_its_bound_cuts_finds_what_one_making_them_does, test_a_reason_says_no_deeper_search_finds_one_where_no_path_of_any_length_returns, test_a_reason_keeps_a_deeper_search_open_where_some_pass_counts_a_path, test_once_the_bound_cut_a_path_a_search_calls_only_a_tool_a_return_may_follow_within_it, test_the_steps_left_are_the_calls_and_tests_of_the_shortest_path, test_a_call_needs_a_value_for_every_argument_it_must_be_given, test_a_value_meeting_the_goal_is_returned_past_no_test_for_an_argument, test_a_value_no_path_returns_fills_arguments_alone, test_a_field_a_key_test_opens_is_held_a_step_after_its_call, test_no_call_is_made_that_takes_a_policy_to_a_bad_state, test_a_policy_s_own_instance_is_stepped_by_the_call_on_its_value, test_each_policy_is_left_in_a_state_it_may_end_in, test_a_path_ends_in_no_pending_state, test_a_state_a_result_decides_is_held_a_test_of_the_result_later, test_the_tools_a_path_calls_are_those_of_every_path_of_as_many_steps, test_a_loose_reading_holds_a_state_a_result_decides_at_once

**Of the values of one result a state tells apart by their names alone, one is tried.** A structural
symmetry permutes the facts and the actions of a task, each action's image needing and leaving the
images of what the action needs and leaves, and keeps the goal; a state is then a goal exactly where
its image is, an action is applicable exactly where its image is, and what follows one is the image
of what follows the other (Messa and Pereira 2026, §5.1). The search reads one off the state it is
in. Two values one result gave, of the same cells, neither given to a call that returned nor held by
an instance of a policy, and read alike by the mints, the mined types and the goal's members, are
exchanged by a permutation that leaves the state as it is. A call that failed on one of them is
refused on the other, by their cells, and a return reads each value by itself. So a program past a
call on one is, the two exchanged, a program past that call on the other: the search gives a call
the values of a class in their order, each first where the one before it was given, and where it
finds no program past the first it reads none past the next. The work keeps one state of each orbit,
by a canonical form of the group; here the exchange fixes the state, so one binding of each orbit is
kept, by a count over the call's values, and no group is computed.
**[LOAD-BEARING: twins-are-tried-once]**

IMPLEMENTED-BY: _search.py::_Search.twins

HELD-BY: test_a_plan_is_the_one_a_search_trying_every_value_finds, test_the_values_a_result_gives_beside_the_one_used_cost_no_search, test_a_value_in_other_cells_is_no_twin, test_a_value_of_another_result_is_no_twin, test_a_value_a_call_was_given_is_no_twin, test_a_value_an_instance_is_held_for_is_no_twin, test_a_value_a_tool_mints_is_no_twin_of_one_it_does_not, test_a_value_the_mined_types_read_apart_is_no_twin, test_a_field_whose_members_tell_the_goal_is_no_twin_of_one_listing_none, test_one_way_to_take_the_values_is_kept_of_those_an_exchange_of_twins_makes, test_a_value_is_tested_for_an_argument_once_among_its_twins

**The proof of a program does not tell which of two inputs held alike was meant.** A structural
symmetry permutes what a task holds and keeps its goal, so what follows a state's image is the image
of what follows the state (Messa and Pereira 2026, §5.1). Exchanging two inputs of one schema is one
where the task and its flow rules name both or neither, policies, postconditions and constants
naming arguments alone, so the program with the two exchanged is proven with no walk. Any other
exchange is walked, where the sets or a test let the input in. A typed search holds each program to
every input of its query (Feng et al. 2017, §7), which this planner does under a task's `reads`
alone, since a task may leave an input unread on one path. So an input no call takes is named in the
plan and the critique with the arguments it would do for, one argument at a time first, since the
program so written reads both. The fields a program's calls return are read so too, each exchange
walked, since the guards and the flow rules that read a result may tell two of its fields apart; types
mined from calls seen settle which was meant, as a rule on the inputs does.
**[LOAD-BEARING: inputs-alike-are-named]**

IMPLEMENTED-BY: _alike.py, _alike.py::unsaid, _alike.py::_Choices.throughout, _alike.py::_Fields, contracts.py::Task.kinds

HELD-BY: test_the_choices_named_are_those_a_walk_of_each_other_program_proves, test_two_dates_are_named_until_a_rule_for_each_settles_them, test_a_rule_for_one_date_leaves_the_other_named, test_a_symmetry_is_asked_of_no_walk, test_a_program_is_walked_again_only_where_the_sets_let_an_input_in, test_an_input_the_task_tolerates_no_stop_on_is_proven_in_place_of_none, test_a_program_that_would_stop_with_another_input_does_not_name_it, test_an_input_no_value_of_which_meets_the_test_is_in_place_of_none, test_an_input_whose_name_is_bound_anew_is_exchanged_with_none, test_a_plan_names_the_choice_it_made, test_a_field_sent_to_every_axis_is_named_with_those_it_stands_for, test_two_fields_crossed_are_named_where_the_exchange_is_proven, test_two_results_of_one_set_are_named_as_two_inputs_are, test_a_field_no_argument_takes_or_a_rule_bars_is_proven_in_place_of_none

**A path that does not return stops on a value the program holds, or at an error nothing handles.**
A weak plan need only reach the goal on some execution from each initial state, and a plan's
execution ends in a terminal state, one the plan names no action in, which need not be a goal
(Cimatti et al. 2003, Def. 2.7, Def. 2.10). A stop names a value the program holds, the outcome its
caller reads and a task's `stops` may tolerate; an error binds nothing, so a stop names no call that
raised, and none names nothing. After an error a program stops on the first value the call was
given. Past a call given none, a constant the task fixes being no value of the program, it stops on
the last result the path holds, else on the task's first input by name, and where the path holds
neither the error ends the run unhandled, the paper's terminal state outside the goal, unless a
program toward a later goal takes its place. Those two are written in the last pass a search makes
alone, so a block a later pass finds stands before them. No path ends where a policy holds an
obligation open, a strong search ends none outside the goal (Cimatti et al. 2003, Def. 2.10), and an
error ending the run is a gap of the plan as it is the verifier's.
**[LOAD-BEARING: stops-name-held-values]**

IMPLEMENTED-BY: _search.py::_Search.failure, _search.py::_Search.unhandled

HELD-BY: test_a_call_that_may_refuse_ends_the_run_where_the_path_holds_no_value, test_no_call_is_left_bare_where_its_error_leaves_an_obligation_open, test_a_refusal_of_a_call_given_no_value_stops_on_the_task_s_first_input_by_name, test_a_refusal_past_calls_stops_on_the_last_result_the_path_holds, test_an_error_nothing_handles_ranks_after_no_stop_and_before_a_stop_no_error_leads_to, test_a_call_whose_error_ends_the_run_ranks_after_a_retried_one_stopping_on_as_much, test_a_call_that_may_err_ends_the_run_where_the_path_holds_no_value, test_a_search_toward_a_later_goal_leaves_a_call_bare, test_an_error_nothing_answers_toward_the_goal_is_answered_toward_a_later_one, test_a_stop_on_a_value_no_call_was_given_is_written_in_a_search_s_last_pass, test_a_refusal_of_a_call_given_a_value_stops_on_it, test_a_gap_says_whether_the_program_holds_a_value_there

**A path that would stop with an obligation open makes the calls that settle it first.** Any set of
states is a goal (Cimatti et al. 2003, Def. 2.9). The search takes for one the states no policy
holds an obligation open in, whatever values the path holds there, and a program every path of which
ends in one is a strong solution of that goal (Cimatti et al. 2003, Def. 2.10). No other search
finds more. Past a test of a key, or from a call's error, each policy holds the states it held
before, or those among others, and the side lacking the key holds no value it did not, so the calls
that settle that side settle what came before the test or the call. A count of no steps to an end
says that no path ends at any bound (Canonaco et al. 2026, §5.4), and nothing is searched there. The
tools feeding what such a call requires are kept beside those that feed the goal, and where no calls
settle it the reason names the policy and the states it holds.
**[LOAD-BEARING: obligations-settled-before-a-stop]**

IMPLEMENTED-BY: _search.py::_Search.stopping, _search.py::_Ending, _search.py::_Ending.ended

HELD-BY: test_no_obligation_one_tool_settles_everywhere_loses_a_plan, test_a_path_a_call_failed_on_settles_what_the_call_may_owe_before_it_stops, test_a_path_that_held_no_value_stops_on_what_the_settling_call_returned, test_the_calls_that_settle_two_obligations_are_counted_in_the_bound, test_a_search_toward_an_end_tests_nothing_and_begins_where_a_call_may_reach_one, test_a_later_goal_s_path_settles_before_it_stops, test_what_a_settling_call_needs_is_read_before_the_call_that_owes_it, test_the_tools_feeding_what_an_awaited_call_requires_are_kept, test_a_reason_names_the_policy_no_call_settles_where_a_path_would_stop

**The verifier reads a program as belief execution.** The set a reference lies in at a point of
a program is its belief there: a call's result enters as its output set, replacing every belief
held under its name, and a test narrows the tested reference to the set on its `then` branch and
to the complement on its `else` branch (Bertoli et al. 2006, Def. 3.4). A plan applicable at
every call is a strong solution exactly when every final belief lies inside the goal (Bertoli et
al. 2006, Thm. 3.5), proven by induction over finite conditional plans, which hold no loop
(Bertoli et al. 2006, Def. 2.8). A loop is this package's own step: an array holds finitely many
items, so each run of a loop is one of the finite conditional plans it unrolls to, the body once
per item; the loop's item enters as its array's item set, and the walk reads the body once for
every item, no value crossing iterations, since the reader refuses a text whose loop would
carry one, and the policies' states at a fixpoint, a belief holding each unrolling's at every
point. The empty array's unrolling and every other are two plans, as a test's sides are: what
follows a loop is walked from the states before it where the array may be empty, and from those once
its body ran where it may hold an item, a side valgebra proves the array never takes left unwalked.
The array is narrowed on each side, and in a body that loops on it again, as a test's value is
(Bertoli et al. 2006, Def. 3.4), so no path takes one side at one loop on it and the other at the
next, which no unrolling does. What follows a loop runs in an unrolling whose every copy of the body
took a path ending no run, and each test on such a path narrows the belief (Bertoli et al. 2006,
Def. 3.4), so every item lies in the union of the beliefs those paths leave the item in, and so does
each value held before the loop where the array holds an item, the empty unrolling testing none. An
action is applicable in a belief where it is in each of its states (Bertoli et al. 2006, Def. 3.1),
so on a side whose tests leave a value held no member, an empty belief, every link on the values
holds: a link the walk cannot prove is asked whether the side is one. So a program whose every link is proven and on which no
path stops is strong on each unrolling, and so strong. Each reference's set is read apart
from the others', a belief containing the real one, so a proof stands. A belief holding more
states than the program reaches proves what holds on every path and refutes nothing (Godefroid
2014, §7), so a refutation stands only on a value the program may hold there. A question asked
of a value rather than its field is asked of the value's belief, its own set met with each field
of it a test narrowed (Bertoli et al. 2006, Def. 3.4), so a refutation there names such a
value. A loop's item and the value its array is read from are one value: the value's belief
holds, at some position of the array the loop reads, a value of the item's belief, read whole
at each question rather than met with each test in turn, so two tests on one item, `in (1, 2)`
then `in (2, 3)`, leave a holder of a 2, which `[1, 3]` is not. A record reading both is asked
of one value of the holder's belief, and where each argument's schema lists its values, every
record of them the input set refuses is asked so: a witness where valgebra proves a value the
program may hold carries it, no call's where it proves none does, so the link is proven where
every one refused is no call's. A witness of a belief holding more values than any run is
reported only once shown a value the program may hold (Clarke et al. 2000, §4.2): made and
checked by membership, or proven held by valgebra. The verifier reads neither the cells nor the
search. **[LOAD-BEARING: belief-execution]**

IMPLEMENTED-BY: verify.py, verify.py::_Walk.sides, verify.py::_Walk.loop, verify.py::_Walk.passed, verify.py::_Walk.entered, verify.py::_Walk.add, verify.py::_Walk.unentered, verify.py::_Walk.branch, verify.py::_Walk.belief, verify.py::_Walk.narrowing, verify.py::_Walk.record

HELD-BY: test_a_loop_program_proven_strong_keeps_every_contract_on_every_array, test_a_guarded_program_is_proven_link_by_link_and_its_stop_is_a_gap, test_the_naive_chain_is_refuted_at_the_one_binding_that_is_wrong, test_a_strong_program_branches_on_every_status_and_verifies, test_a_record_the_input_schema_relates_is_asked_whole, test_a_record_no_call_makes_is_never_a_witness, test_a_record_a_call_makes_refutes_two_fields_of_one_value, test_a_loop_item_reads_no_field_of_a_value_its_name_held, test_a_test_on_another_field_of_the_value_narrows_what_a_refutation_reads, test_a_loop_s_sides_are_the_ones_its_array_may_take, test_a_second_loop_on_an_array_takes_the_side_the_first_took, test_a_loop_past_one_that_returned_at_a_failed_test_reads_what_passed, test_an_item_s_field_is_read_past_the_loop_that_tested_it, test_an_item_of_an_item_is_read_past_the_loops_that_tested_it, test_a_value_an_iteration_tested_is_read_past_an_array_holding_an_item_alone, test_a_value_the_body_binds_says_nothing_of_the_one_held_under_its_name, test_a_field_one_path_of_the_body_binds_away_is_narrowed_by_no_other, test_a_path_of_the_body_no_execution_takes_leaves_the_array_no_item, test_a_body_no_iteration_enters_holds_no_link_and_its_return_is_unreached, test_letters_looped_over_are_refuted_where_a_run_breaks_and_proven_where_none_does, test_a_link_where_the_tests_leave_a_value_no_member_holds, test_a_name_a_side_no_run_takes_misspells_is_refuted_there, test_a_name_bound_again_leaves_the_tests_on_the_way_as_they_were, test_what_follows_a_loop_that_returns_at_any_item_it_surely_holds_is_on_no_run, test_a_policy_loops_refute_is_broken_by_a_run_and_one_they_prove_by_none, test_an_obligation_a_loop_leaves_open_is_refuted_where_its_array_holds_an_item, test_a_key_test_narrows_the_case_of_the_result_it_reads, test_a_link_on_an_item_or_its_holder_reads_the_tests_on_both, test_a_record_holding_a_tested_item_s_holder_is_refuted_off_the_product_by_no_value, test_a_value_found_keeps_a_tested_record_inside_its_test, test_a_value_found_carries_a_field_tested_inside_a_tested_record, test_two_tests_on_one_item_narrow_its_holder_by_the_item_they_leave_together, test_a_record_of_listed_arguments_is_asked_record_by_record, test_a_record_the_candidates_asked_is_not_asked_again_by_the_listing

**A field is read where the held set proves it present.** Selection requires the selected
field to be defined, the record's type a subtype of a record holding it (Castagna 2023,
§3.2.2), as an action is applicable in a belief only where it is in each of its states
(Bertoli et al. 2006, Def. 3.1): a task's input keeps a field as a result does. A reference to a field below a value the program holds is held where valgebra proves
every value held for its record an object holding the key, as a test showing the key narrows
the record to (Bertoli et al. 2006, Def. 3.4), and otherwise where it proves every value of the
root's belief carries the path: the root's set met with each field of it a test on the way
narrowed. A field valgebra proves absent from some value of that belief, or one a value of it
is proven to lack, is refuted; any other is undecided, so an undecided presence can cost a
program and never admit a wrong one. A test reading such a field runs neither side where the
read fails, since a run refuses it there, so each side is walked in the belief a test showing
each key narrows its record to (Bertoli et al. 2006, Def. 3.4), and its links are read beside
the refutation of the read.
**[LOAD-BEARING: field-selection]**

IMPLEMENTED-BY: verify.py::_Walk.resolve, verify.py::_Walk.tied, verify.py::_Walk.present, verify.py::_Walk.belief, contracts.py::_guaranteed, verify.py::_Walk.with_keys

HELD-BY: test_a_test_on_a_field_the_program_may_not_hold_walks_its_sides_with_the_key_shown, test_a_key_test_on_an_item_makes_its_field_a_value_the_program_holds, test_a_field_two_objects_down_an_item_is_read_as_a_result_s_is, test_a_field_below_an_optional_one_is_held_under_both_tests, test_a_key_test_on_a_task_input_holds_its_field, test_a_field_another_keyword_requires_is_held, test_a_field_only_a_predicate_holds_present_is_undecided, test_a_field_is_held_only_where_every_member_carries_it_and_refuted_where_one_lacks_it, test_a_field_a_test_on_the_way_may_have_kept_is_never_refuted, test_every_held_value_is_read_as_a_result_is, test_a_test_on_another_field_of_the_value_narrows_what_a_refutation_reads, test_a_loop_s_hints_name_its_own_links_where_a_policy_walks_it_silently_first, test_a_task_input_holds_a_field_only_where_valgebra_proves_every_value_carries_it, test_an_input_a_string_may_be_holds_no_field_and_a_run_on_the_string_refuses_the_read, test_a_proven_read_of_an_input_s_field_is_refused_by_no_run

**The field read lies in its declared schema, not in its projection.** The type selected is
the projection of the record's type on the label (Castagna 2023, §4.2), which valgebra does not
compute. A field read lies in the subschema its record's schema declares for the key, a belief
holding every value the field takes (Bertoli et al. 2006, §3) that another keyword of the
record, as an `allOf`, may narrow further; valgebra proves each subschema the walk reads holds
the values it stands for, or the field takes any value. A proof over it stands. The cost is a value the
declared set admits that no member carries, so a witness drawn from it refutes only where a value
of the root's belief carries it, one found or valgebra's proof of one, and a loop's item read in
the array's declared `items`, which another keyword of the array may narrow, as item-links below
asks.
**[DEVIATION: declared-fields]**

IMPLEMENTED-BY: contracts.py::field_slot, verify.py::_Walk.lacking, verify.py::_Walk.member, verify.py::_Walk.holds

HELD-BY: test_a_flow_rule_reads_a_field_the_verifier_reads_below_an_item, test_a_field_another_keyword_requires_is_held, test_reading_the_field_without_the_test_is_refuted_by_a_record_lacking_it, test_a_value_no_member_carries_is_never_a_witness, test_a_value_found_refutes_a_link_on_a_field_beside_one_a_predicate_reads, test_a_member_is_shown_by_a_value_found_and_refused_by_its_field, test_a_value_drawn_for_an_object_is_no_witness_where_a_test_inside_it_refuses_it, test_a_result_field_through_its_resource_s_own_definitions_is_a_slot_of_that_set, test_a_field_read_its_record_refuses_takes_any_value, test_a_loop_over_items_the_walk_misreads_is_asked_of_the_array

**A key every branch of a union requires is a field of every value.** Selecting a label of a
union of record types is defined where every record defines it, and gives the union of their
fields (Castagna 2023, §4.2, eq. (14)). A result's schema reads a union as an `anyOf` or a
`oneOf` (JSON Schema 2020-12 Core, §10.2.1.2, §10.2.1.3), or as the `then` and the `else` of an
`if` holding both (JSON Schema 2020-12 Core, §10.2.2.2, §10.2.2.3): each value meets a branch, so
a key every branch requires, in the objects holding of its values or in a union among them, is a
slot of the result, in the union of the sets the branches give it met with every declaration of
the key. The slot is kept only where valgebra proves the schema's set inside it, as one a record
requires is. A branch the walk reads no object of, as `true`, or one it meets again on the way,
gives no key, so its union gives none, and a key such a union names is read only past a test
showing it.
**[LOAD-BEARING: union-fields]**

IMPLEMENTED-BY: contracts.py::_shared

HELD-BY: test_a_field_every_branch_of_a_union_requires_is_one_every_result_carries, test_a_result_s_field_is_carried_by_every_value_the_schema_accepts_in_its_set, test_a_union_whose_branch_reaches_itself_in_place_shares_no_field, test_a_key_every_branch_of_a_result_requires_is_returned_with_no_test

**A key one branch alone names holds a value of the set the branches give it.** A value
carrying a key meets, in each union of its schema, a branch letting a value carry the key, so
past the test showing the key its value lies in the union of what those branches give it
(Castagna 2023, §4.2, eq. (14)), met across the unions. A branch gives the key its declaration,
or, where it declares none, its `additionalProperties` (JSON Schema 2020-12 Core, §10.3.2.3),
any value where a `patternProperties` may name the key; a branch closed to the key, or `false`,
gives no value, and a union no branch of which gives one lets no value carry the key. The set is
an upper bound of the key's, which the companion reads as the walk reads the record, so the
fields below the key are read from it and kept only where valgebra proves the key's set inside
them, as a declared field's are, and the key's members are tested as a declared field's are.
Where the companion refuses the set compiled apart, the key is read as any value.
**[LOAD-BEARING: branch-key-schema]**

IMPLEMENTED-BY: contracts.py::_given

HELD-BY: test_a_key_a_branch_alone_names_takes_the_schema_the_branches_give_it, test_a_key_a_branch_alone_names_holds_a_value_of_the_schema_its_slot_reads, test_a_key_a_branch_alone_names_the_companion_refuses_apart_opens_nothing_below, test_a_key_one_branch_alone_names_is_read_in_the_schema_its_branches_give_it

**A link on a field is asked of the value it belongs to.** The projection of a type on a label
is the least type the record holding that label under it includes (Castagna 2023, §4.2), so the
field lies inside a set on every value carrying it exactly when the value's set lies inside the
record of values carrying the field in that set, which valgebra decides without the projection.
The program's own tests prove the field carried on the path the link sits on (Bertoli et al.
2006, Def. 3.4). A link the field's declared set does not prove is asked so, of the value's
belief, every test on the way included, an item a test narrowed read from the value among
them, so a refutation names a value the program may hold there. **[LOAD-BEARING: field-links]**

IMPLEMENTED-BY: verify.py::_Walk.inclusion, verify.py::_Walk.asked

HELD-BY: test_a_field_its_record_narrows_is_proven_by_the_record, test_a_value_no_member_carries_is_never_a_witness, test_a_record_s_refutation_a_test_on_the_way_may_have_excluded_is_undecided, test_a_witness_drawn_for_a_field_is_reported_where_a_member_carries_it, test_a_field_link_is_proven_only_where_every_member_s_field_lies_inside, test_a_test_on_another_field_of_the_value_narrows_what_a_refutation_reads, test_a_link_on_an_item_or_its_holder_reads_the_tests_on_both, test_a_holder_s_field_under_a_test_on_its_item_is_refuted_by_a_value_made, test_an_item_a_test_on_its_field_narrowed_is_built_into_its_holder

**A question on a loop's item is asked of every item of its array.** A loop reads its item in
the array's declared `items`, which another keyword of the array may narrow, as an `allOf`
beside `items`. A question that set leaves open, whether the item carries a field or lies with
its field inside a set, is asked of the value holding the array: every item of its array that
the tests in the body admit lies inside, the inclusion that types a selected field (Castagna
2023, §4.2) with the array's items for the field, read in the holder's belief where the
question sits (Bertoli et al. 2006, Def. 3.4), which holds an item of each other item's belief
read from it. A refutation stands only where that belief is the one the program holds there: the holder is
unchanged since the loop began, or the item took its name. A value refutes an item only where
it is shown held: the item's belief holds values carrying it, and a value of the holder's
belief holds one of them at some position of the array, a level at a time up to a value no
loop reads. Each level is a value made, its array holding one made below beside its own items,
and checked by membership (Clarke et al. 2000, §4.2), or valgebra proving the level's set not
empty; at the top a value drawn or given for it, with such an array in place of its own, shows
one where valgebra proves it inside the belief and the level below is shown to hold a value. An
item set the walk does not read, or valgebra does not prove, is every value, and every
question on the item is asked so. **[LOAD-BEARING: item-links]**

IMPLEMENTED-BY: verify.py::_Walk.asked, verify.py::_Walk.built, verify.py::_Walk.made

HELD-BY: test_an_item_its_array_narrows_is_proven_by_the_narrowing, test_an_item_s_witness_is_one_an_array_of_some_result_holds, test_an_item_s_field_is_held_only_where_every_item_carries_it, test_every_held_value_is_read_as_a_result_is, test_a_binding_in_the_body_outside_its_argument_is_refuted, test_a_loop_over_items_the_walk_cannot_read_is_proven_where_each_is_inside, test_a_loop_over_items_the_walk_cannot_read_is_never_proven_where_one_is_outside, test_a_loop_over_items_the_walk_misreads_is_asked_of_the_array, test_a_link_on_an_item_or_its_holder_reads_the_tests_on_both, test_a_value_lacks_an_item_where_no_array_at_its_path_holds_one, test_a_holder_of_a_tested_item_s_holder_is_refuted_by_a_value_built_from_the_item_out, test_a_value_is_templated_on_an_item_only_where_the_item_holds_a_value, test_an_item_is_refuted_off_its_array_only_as_the_program_holds_the_array_now

**A retry is a strong cyclic solution.** A call made again in its own error block is a loop that
can always reach the goal (Daniele et al. 2000, Def. 7), and it ends under fairness: an
execution looping forever is one where the outcome reaching the goal never occurs, which a
strong cyclic solution assumes away (Cimatti et al. 2003, §2.3). A retry is accepted only
for a tool that is read-only or idempotent, since calling twice must act as calling once. A
refusal is no such outcome: the state a refusal leaves is one no attempt leaves for the goal,
the same arguments being refused again, so a retry of a tool whose contract `refuses` is a
strong cyclic solution only inside a `try`, whose block takes that state, and a run told the
text a refusal lies in leaves the loop once it observes one. **[LOAD-BEARING: retry-is-strong-cyclic]**

IMPLEMENTED-BY: contracts.py::retry_assumptions, verify.py::verify, run.py::_Runner.attempts

HELD-BY: test_a_retry_is_accepted_only_for_an_idempotent_tool, test_a_call_made_again_in_its_own_error_block_is_a_retry, test_when_tools_may_fail_the_plan_retries_or_stops_and_reads_back, test_a_run_against_failing_tools_breaks_no_contract, test_a_retry_of_a_refusing_tool_is_accepted_only_inside_a_block_that_takes_its_error, test_a_refusal_ends_a_retry_at_its_first_answer_and_is_named, test_an_error_outside_the_refusal_texts_is_retried_as_transient

**An attempt is a call.** A handler that calls its tool again is the same operation wherever it is
written (Mansoor et al. 2026, §4.5), so `retry` is held as its attempts written out: each may have
acted, so the next is made from the states an error of the one before leaves, a yes given for one
call is spent by the first, and a reading taken before it is outdated. The states any attempt is
made from are a least fixed point over the policies' finite states, as a strong cyclic plan's are
(Cimatti et al. 2003, §2.3). That a tool is idempotent says its effect repeats and not that a rule
admits it twice. A server may guarantee instead that the same operation sent again with the same key
creates no other effect (Liu et al. 2026, §3.2). No schema says so, so a library names the key, and
the attempts are then one call, which a policy steps once and whose own effect outdates no reading
it was given. A lapse is read at each attempt
with a key or without. **[LOAD-BEARING: attempts-are-calls]**

IMPLEMENTED-BY: contracts.py::keying, verify.py::_Walk.sent, verify.py::_Walk.again, _search.py::_Search.retried, run.py::_Runner.again

HELD-BY: test_a_program_is_proven_exactly_where_no_run_of_it_breaks, test_eight_tries_need_eight_admissions_or_a_stated_key, test_a_key_excuses_no_lapse, test_an_attempt_past_the_first_reads_anew_or_states_a_key, test_the_planner_writes_a_block_where_a_rule_admits_fewer_attempts, test_the_planner_makes_no_second_attempt_on_an_outdated_reading, test_a_key_is_a_required_argument_of_an_idempotent_tool

**Fairness is assumed within a bound.** Under fairness a strong cyclic solution ends after
finitely many failures, with no bound on how many (Cimatti et al. 2003, §2.3); the runner
makes a retried call at most `ATTEMPTS` times. So a retry no block follows rests on the assumption that an error is transient within that many
attempts, the plan names it, and a run whose error outlasts the attempts is charged to the
assumption rather than to the program. Fairness says an outcome recurs, not when, and a server
rate limits its tools' calls, so calls made again at once keep true the refusal they answer: the
runner waits before each call made again, 0.1 s doubling to 5 s, so the assumption is one about
the server and not about the runner's speed. **[DEVIATION: fairness-within-attempts]**

IMPLEMENTED-BY: contracts.py::retry_assumptions, run.py::paced

HELD-BY: test_an_error_a_retry_cannot_outlast_is_the_fairness_it_assumes, test_a_call_made_again_waits_first_doubling_each_wait

**A tool no program can use is never cut into cells.** Component synthesis prunes the places
that are not backward reachable from the goal in the graph of its components, an
over-approximation of reachability (Feng et al. 2017, §6.3). The planner prunes backward from
the goal and forward from the task's inputs alike: a tool is kept when each required argument
meets a value the agent may hold, an input or a result of a tool so found, and one of its
results meets the goal or an argument of a tool kept, valgebra deciding each meet. A tool a policy reads is kept whenever it can be called.
**[LOAD-BEARING: reachability-pruning]**

IMPLEMENTED-BY: _reach.py::_reachable

HELD-BY: test_a_tool_no_held_value_can_call_and_one_reaching_nothing_are_dropped, test_a_tool_feeding_the_goal_through_one_nothing_can_call_is_dropped, test_a_tool_a_policy_reads_is_kept_when_it_can_be_called, test_the_cells_stay_fixed_as_distractors_are_added

## Policies

**A policy is a symbolic automaton over calls.** A transition's guard is a valgebra set over a
tool's argument records, as a symbolic automaton's guard is a predicate of an effective Boolean
algebra (D'Antoni and Veanes 2017, Def. 1). It states what a domain policy says in prose
(Yao et al. 2024, §3). Statically a guard is taken surely where valgebra proves the record
inside it, never where it proves them disjoint, and possibly otherwise, so the automaton is
stepped on sets of states; a bad state is never left. A state's transitions on one call are read
in file order, each on what the earlier ones leave, so the walk reads the deterministic automaton
whose guards from one state meet in nothing (D'Antoni and Veanes 2017, §2). What they leave of a
call that answered is a set of pairs, a record and a result: two guards may take between them each
pair of a call neither holds whole. At run time the
same automaton is a monitor taking the first transition whose guards hold. A call that answers with an error may have acted or not,
so the walk reads its error block from either set of states, and the monitor holds both after
it, refusing a call that takes any of them to a bad state. A transition may read the call's
result: the monitor steps it when the result arrives. An action's effect and its response travel
apart, and a response may arrive after a later call is sent (Mansoor et al. 2026, §4.1), so the
proxy holds a call a policy reads from its check to its result, and its monitor reads such calls
in the order they act. Three calls are out beside others and show no order: a preempting call, as
a robot's stop, is sent while a walk is in flight; a call no answer came for may act at any later
time; and one whose server asks a person is out until the answer, whatever calls are made
meanwhile. That such a call acts no more before the answer is sent is an assumption: each round is a
request of its own (MCP 2026-07-28, Multi Round-Trip Requests), and the protocol says nothing of the
work between two. One answered with its state alone may act till its next round is answered.
A call is then a word of three moments, sent, acted and ended in one of the results its
policy tells apart, and calls out at once are the shuffle of their words, so the states the policy
may hold are those its automaton reaches over the shuffle, found exactly by the asynchronous
product of the two (Tan et al. 2026, Fig. 7, §A.4). The belief holds the states each of those
executions leaves (Bertoli et al. 2006, §3) by the moment each call out has reached, and an answer
keeps the executions it agrees with. Past 512 ways for the calls out to stand, one more is held as
a call that acts at any time any number of times, whose words hold its own, so the monitor holds
more states and never fewer. A call is refused where some order takes it to a bad state, and a
preempting one never, since a stop refused stops nothing. A result is refused where the order the
gate saw reaches a bad state by it. A bad state another order alone reaches is held until the calls
are answered, every ordered call refused meanwhile, and is then dropped with a warning in the log.
Where the proxy or the runner reads no outcome of a call that was answered, its result refused
among them, no observation narrows the belief, so the monitor holds the call's whole image (Bertoli et al.
2006, Def. 3.4): the states before the call and every state a transition reading its result
reaches from the states the call left. The walk's error block holds the same, since it cannot
tell a call no result answered from one answering with an error: a transition reading the
result is taken possibly at most where no result is known. The walk splits the path at the call, as
an observation splits a belief execution tree (Bertoli et al. 2006, Def. 3.6): each case holds
the result in one cell of the guards and their complements, the belief met with the
observation (Bertoli et al. 2006, Def. 3.4), and the automaton stepped on that cell, so a guard
is taken surely or never in each; a cell valgebra proves empty is dropped, and so is a branch
no value of a case reaches. The planner writes the observation as a test where the guard lists the
members of each field it reads, `if c3.confirmed in (True,):`, one test inside another where it
reads several, and steps the automaton on each side's set as the walk does (Bertoli et al. 2006,
Def. 3.6). A weak program goes on from any side the goal is reached from, the one a guard fails on
as the one it holds on, and stops on each other. It steps the automaton on the tool's output set where it writes no test, so a guard every result meets is taken, one none meets is left, and any other is taken possibly at most. A policy is read only where each bad or
pending state it names, and each state a transition or a lapse leaves, is reached from its
initial state through them, guards aside: a protocol is well formed only where every state is
reachable from its first, and one that is not is rejected as it is built, naming the states
(Sikaroudi 2026, Def. 1, §3.1). **[LOAD-BEARING: policy-automaton]**

IMPLEMENTED-BY: policy.py, policy.py::Policy.step, policy.py::_refuse_unreached, policy.py::Monitor.unread, _orders.py, _orders.py::Race.closed, proxy.py::proxy, verify.py::_Walk.call, verify.py::_Walk.reached, _search.py::_Search.split, _search.py::_Search.sides, run.py::UnansweredError

HELD-BY: test_the_monitor_reads_a_trace_call_by_call, test_a_reading_taken_while_a_walk_waits_for_a_person_is_fresh, test_a_bad_state_is_never_left, test_a_call_that_answered_with_an_error_holds_the_policy_in_either_state, test_a_call_whose_outcome_is_not_read_holds_the_call_s_whole_image, test_a_result_the_gate_refuses_holds_every_state_a_result_may_reach, test_a_call_whose_outcome_is_not_read_holds_every_state_it_may_have_reached, test_a_call_a_policy_reads_waits_for_the_one_in_flight, test_an_error_is_held_against_its_own_call_beside_one_no_policy_reads, test_a_call_no_policy_reads_waits_on_none, test_the_walk_on_one_value_holds_the_monitor_s_first_match_alone, test_the_walk_on_a_set_holds_every_state_the_monitor_takes_a_value_of_it_to, test_the_walk_on_a_call_and_its_answer_holds_the_states_the_monitor_takes_a_pair_of_them_to, test_a_call_the_earlier_guards_take_between_them_leads_nowhere_later, test_a_guard_every_pair_left_meets_takes_the_call_out_of_its_state, test_a_rule_written_first_match_is_proven_as_the_monitor_reads_it, test_a_run_refuses_the_call_an_approval_that_answered_with_an_error_would_allow, test_a_call_the_server_answers_with_an_error_leaves_the_policy_in_either_state, test_a_transition_reading_the_result_is_taken_when_the_result_arrives, test_a_walk_splits_at_a_call_a_result_guard_reads_and_refutes_the_case_it_breaks, test_a_program_moving_only_under_the_answer_its_policy_reads_is_proven, test_the_gate_reads_a_result_a_transition_waits_on, test_a_guard_the_arguments_only_overlap_leaves_the_policy_undecided, test_a_program_planned_under_the_policy_approves_first_and_is_proven, test_a_program_planned_without_the_policy_is_refuted_on_its_freight_path_alone, test_the_planner_tests_the_answer_a_result_guard_reads, test_a_call_no_result_answered_may_have_reached_any_state, test_a_call_no_result_answered_reaches_every_state_it_may_have, test_a_stop_acting_before_the_walk_it_overtakes_is_held, test_a_walk_answering_before_the_stop_it_was_overtaken_by_is_held, test_a_result_only_the_other_order_takes_to_a_bad_state_is_passed_on, test_a_test_of_a_guard_is_written_where_two_steps_are_left, test_a_guard_of_two_fields_is_a_test_of_each_the_second_where_the_first_holds, test_a_guard_a_policy_refuses_past_is_gone_on_from_where_it_fails, test_a_guard_of_two_fields_refused_past_is_gone_on_from_where_either_fails, test_a_call_refused_past_some_answers_is_planned_as_one_allowed_past_the_others, test_a_call_only_a_test_of_a_guard_allows_is_cut_by_the_bound_and_said_so, test_a_gate_holds_the_states_the_executions_of_its_calls_leave, test_a_policy_naming_a_state_no_path_reaches_is_refused_beside_the_nearest_one, test_an_initial_state_no_transition_leaves_names_each_state_it_strands, test_a_state_a_lapse_alone_reaches_or_a_transition_no_record_meets_enters_is_read, test_a_policy_s_misspelled_state_is_refused_by_check_and_by_the_proxy

**A call no answer came for is over once a call that ends it answered.** A call that timed out may
have ended with no effect, may act still, or may have acted unseen (Liu et al. 2026, §3.3), so a run
and a proxy hold it out from then on, and the states held are those each order of it and the calls
made since leaves (Bertoli et al. 2006, §3). A call one order takes to a bad state is refused, and so
is the end of a run past which one still leads there, since no later check reads it. Two guarantees
end it. A library names under `"settles"` the tools a call to which ends another tool's, as a robot's
stop ends its walk: once one sent since answers with a result, a call lost before it was sent acts no
more. Where the library names arguments the two agree on, as the arm a stop takes, the one sent since
ends the lost calls carrying its values alone, and one that leaves an argument out ends those of every
value, as an event lacking a policy's parameter is one of every instance (Roşu and Chen 2012, Def. 11).
And where a tool takes a key its library names, an attempt that answers stands for each attempt before
it that timed out, a replay adding no effect (Liu et al. 2026, §3.2). A read that shows no effect fits
a call still running (Liu et al. 2026, §3.3), so no read-only tool is named.
**[LOAD-BEARING: lost-calls]**

IMPLEMENTED-BY: _orders.py, _orders.py::Sent.told, policy.py::check_settles, run.py::_Runner.again

HELD-BY: test_a_gate_holds_the_states_the_executions_of_its_calls_leave, test_a_run_holds_a_walk_that_timed_out_until_a_stop_that_ends_it_is_answered, test_a_stop_that_gave_no_result_ends_no_walk, test_an_attempt_that_timed_out_may_act_yet_unless_a_result_of_its_key_is_read, test_an_attempt_no_answer_came_for_may_act_yet_but_under_a_key, test_under_a_key_a_lost_attempt_alone_may_act_in_the_wait, test_a_gate_admits_what_a_lost_walk_held_once_a_stop_that_ends_it_is_answered, test_a_stop_ends_no_walk_still_out_when_it_was_sent, test_a_run_refuses_a_claim_its_contracts_do_not_bear, test_a_stop_of_one_arm_ends_the_lost_motion_of_that_arm_alone

**The walk reads every error as an answer.** A program's `except` catches a tool that answered with
an error and one no answer came for alike, and the second may act after every call that follows (Liu
et al. 2026, §3.3), so no program that handles a walk's error would be proven to grasp after it. The
walk departs from that reading: it takes the call as over, and a link proven past an error on a
policy the call moves, or on a value it may outdate, names the assumption, that the run gets an
answer to each call to the tool. The cost is a proven program whose run is refused past a timeout,
where the run and the proxy hold the call out. **[DEVIATION: errors-are-answers]**

IMPLEMENTED-BY: verify.py::_Walk.answered

HELD-BY: test_a_proof_past_a_walk_that_failed_rests_on_an_answer_having_come, test_a_proof_past_a_call_its_rule_does_not_read_names_no_answer, test_a_plan_names_the_timing_its_policies_rest_on

**A gate that gives no verdict blocks.** A check is software that may fail, and whether the call
it was asked of then goes on is a property of what asks it, apart from the policy (Xiao 2026,
Def. 3). The proxy makes the call itself, so one a check failed on is never sent, and one whose
result a check failed on is an outcome not read: the result reaches no agent, and the monitor
holds the call's whole image, since no observation narrows the belief (Bertoli et al. 2006,
Def. 3.4). Inside a server the gate makes the call by the rest of the server's own chain, so the
same holds of it, and a tool that raises there is an outcome not read.
**[LOAD-BEARING: faults-block]**

IMPLEMENTED-BY: proxy.py::_checked

HELD-BY: test_a_fault_reading_a_result_is_an_outcome_unread, test_an_end_of_a_sent_call_no_protocol_names_is_an_outcome_unread, test_a_cancel_of_a_sent_call_is_raised_after_the_gate_holds_it, test_a_tool_that_raises_ran_and_has_ended_whatever_a_client_of_its_own_met, test_the_gate_answers_a_call_alike_before_a_server_and_inside_it

**A refusal names only what may lift it.** One sentence in a denial naming another tool that
reaches what was denied is the main source of the calls that go around it: taken out of the
denials, agents bypass 18% of the high-risk ones where they bypass 63% with it (Lian et al. 2026,
§7.3). So a policy's refusal names a call only where the automaton says it leads to the refused one:
the states taking the refused call, its arguments read, to no bad state are found first, then, back
over the transitions and the lapses, a step at a time, those some path leads on from, and a call is
named where the state it leads to is among the first of them found. A call is named by the members
its guards list, and leads where the policy's own step takes it from the state the refusal leaves:
an earlier transition of that state takes its calls first, and under `per` another object's call is
none of its events. One of the refused tool is named only where its guard refuses the arguments
refused and the state it leads to admits them, since a nearer step by that tool may be what was
denied. Where no state is found, or a bad state may be held, which no call leaves, the refusal names
none. The critic names the same steps for a program, read before it runs: those toward a state
where the call that broke the policy, whatever it may pass there, reaches no bad one, and, where a
path ends in a pending state, those toward one a path may end in. An author's `reason` is no part of this: a denial's free text is one of the ways a hint
reaches an agent (Lian et al. 2026, §1), so the guide has it say why and name no other route.
**[LOAD-BEARING: refusals-name-ways-out]**

IMPLEMENTED-BY: policy.py::Monitor.ways_out, policy.py::Policy.ways

HELD-BY: test_a_policy_names_each_way_to_where_a_call_keeps_it, test_a_policy_names_each_way_out_of_a_pending_state, test_a_way_out_is_a_call_the_policy_takes_there, test_each_call_leading_out_of_a_refusal_is_named_and_no_other_is, test_a_policy_s_refusal_gives_its_reason_and_then_the_calls_that_admit_it, test_a_way_out_leads_on_to_where_the_refused_call_is_made, test_a_call_whose_first_transition_allows_it_is_refused_by_no_later_one, test_a_refusal_no_call_lifts_names_none, test_the_way_out_named_is_the_one_into_a_state_admitting_the_refused_call, test_a_way_into_a_state_refusing_the_call_by_its_hint_is_not_named, test_a_refusal_names_no_way_out_the_refused_call_itself_takes

**A refusal names what a contract asks for, and no value a rule admits.** Over 130 faults put into a
gate's policies, refusals that named the value permitted had honest agents execute a wrong one in 83
trials, and in one where they named the argument alone (Zhou 2026, §4.2). A rule may be wrong of the
value, and its text then moves an agent onto it, so a policy's refusal names its states and calls, and a
flow rule's its sink and sources. What a contract asks for is no such value: the listing shows it to the
agent that makes the call, and every caller is held to it. So a failure of a contract is named with the
keyword's own value where it is a bound, a type, a format or a short list, and two values refused at one
place by one keyword are refused in one text. **[LOAD-BEARING: refusals-name-the-contract-s-bounds]**

IMPLEMENTED-BY: contracts.py::failures

HELD-BY: test_a_refusal_s_bound_is_the_contract_s_whatever_value_it_refuses, test_no_refusal_under_a_policy_or_a_flow_rule_names_a_value_the_rule_admits, test_a_refusal_names_the_keyword_a_failure_breaks_and_no_value

**A broken policy names the call that broke it.** A bad state is never left, so the path to an end
that breaks a policy holds one call where it was first entered, and every end past that call breaks
the policy by it. The walk keeps the calls of each path as the path is taken, one record of each,
and reads them back only where a link is not proven: the first call whose step reaches a bad state,
or a later one whose every step does. A path to the place and the value found alone gain a repair
little, and the edit named most of what it gains (Ray and Goyal 2026, §4.2), so the note gives the
call, its line, the state and each step that leads on, once for every end.
**[LOAD-BEARING: breaches-name-the-call]**

IMPLEMENTED-BY: critic.py::_breach, verify.py::_Walk.unkept

HELD-BY: test_each_end_names_the_first_call_of_its_path_that_breaks_the_policy, test_a_breach_names_the_call_the_state_it_reaches_and_each_way_on, test_a_breach_names_the_value_whose_instance_the_call_steps, test_a_call_that_surely_breaks_a_policy_is_named_before_one_that_may, test_a_call_an_answer_breaks_the_policy_with_is_named_in_the_case_of_that_answer, test_a_path_that_ends_pending_names_what_it_owes, test_a_call_a_loop_makes_is_named_past_it, test_a_call_only_the_first_iteration_breaks_a_policy_with_is_named_past_it, test_what_a_kept_walk_of_a_loop_called_is_named_past_it, test_a_run_ending_in_a_loop_names_the_call_an_earlier_iteration_made, test_a_note_names_what_breaks_the_policy_why_and_the_way_on

**A state may lapse, by an event-recording clock.** A run is a timed word, each event with the time
it occurred (Bauer et al. 2011, Def. 4.1), and the time since an event occurred last is its
event-recording clock's value (Bauer et al. 2011, Def. 4.2), which TLTL's past operator bounds (Bauer
et al. 2011, Def. 4.11). A lapse bounds the time since the event that entered its state, so it reads
the past alone: a monitor that keeps when each state it holds was entered decides it at each event,
with no clock predicting one. A state a transition enters is entered anew, one it was in among them,
as its event's clock is reset; a target is entered when the lapse came due, so a chain of them is
read in its order; and where a result is not read, the time it arrived is known to lie between two,
and each state it may leave held is held. Calls out at once leave
the order open too, so a state one of them enters is held with every time it may have entered it at,
from the call's send to its answer, and each lapse on the way is taken as it comes due. With none out,
a state's clock is no older than its earliest entry, so nothing lapses before that entry and the
lapse's seconds, and a monitor is read as it is till then. A timed word's times are the events' own, so
the clock a monitor is given none of counts the time its host is suspended, where the platform has
such a clock: one that stops in a sleep reads a yes held an hour asleep as held for none of it.
**[LOAD-BEARING: timed-policies]**

IMPLEMENTED-BY: policy.py::Lapse, policy.py::Monitor.moved, policy.py::Monitor.hold, policy.py::_counting_suspend

HELD-BY: test_a_lapse_is_read_by_a_clock_counting_the_time_the_host_is_suspended, test_a_monitor_a_run_and_a_proxy_read_lapses_by_one_clock_where_none_is_given, test_a_monitor_holds_the_states_the_timed_automaton_does, test_a_yes_lapses_once_it_was_held_its_seconds, test_a_yes_given_again_is_held_from_the_last_one, test_a_chain_of_lapses_is_read_in_the_order_it_came_due, test_a_result_not_read_may_have_entered_its_state_at_any_time_since_the_call, test_a_state_a_call_may_have_left_lapses_beside_the_one_it_reached, test_a_gate_holds_a_yes_for_its_seconds, test_a_walk_a_stop_overtook_enters_its_state_whenever_it_acts_until_it_answers, test_calls_answered_together_acted_at_any_time_since_each_was_sent, test_a_reading_of_the_states_held_leaves_a_lapse_for_the_step_that_takes_it, test_a_result_that_comes_once_a_state_lapsed_into_a_bad_one_is_refused, test_of_two_states_held_the_first_to_lapse_is_read_as_it_does, test_a_yes_lapses_from_its_first_entry_in_any_order_the_calls_out_acted_in

**An event no call makes is observed, and none leads to a bad state.** An enforcer may suppress the
events of a fixed set, and only those (Hublet et al. 2026, §2.3): a proxy suppresses a call, and a
person's stop has happened as it is reported. A policy whose event leads to a bad state asks for what
no gate holds, so it is refused as it is read. An event names no value of a parameter and no
principal, so it is one of each instance's trace (Roşu and Chen 2012, Def. 11), and of the trace of
one no call has begun: the policy's own monitor holds it, where a new instance starts (Roşu and Chen
2012, Cor. 4), and a bad state that one lapses to is held as any instance's is. It is at one moment,
so a call that is out acted before it or acts after. The walk of a program takes none, as it takes no
lapse, and a link that would not be proven with each taken possibly names the event.
**[LOAD-BEARING: reported-events]**

IMPLEMENTED-BY: policy.py::Report, _orders.py::reported

HELD-BY: test_a_person_s_stop_takes_back_a_yes, test_a_walk_out_as_the_stop_is_reported_answers_and_the_next_waits_for_the_all_clear, test_a_yes_answered_past_a_stop_may_have_been_given_before_it, test_a_deadline_an_event_opens_holds_whoever_calls_first_after_it, test_the_next_calls_drop_everyone_an_event_left_where_a_new_one_starts, test_a_person_who_calls_first_after_the_stop_is_held_to_it, test_a_refusal_names_the_way_on_from_the_state_it_is_in_through_an_event, test_an_event_no_policy_reads_is_refused_as_it_is_reported, test_a_proxy_no_event_reaches_says_which_policy_waits_for_one, test_an_event_no_monitor_could_take_is_refused_as_the_policy_is_read, test_a_policy_holds_the_events_it_reads_apart_from_its_calls, test_an_event_moves_each_value_s_instance_and_leaves_none_that_holds_what_a_new_one_does, test_an_event_is_at_one_time_for_everyone, test_a_state_an_event_joins_with_one_held_before_lapses_for_each_at_its_own_time, test_a_proof_names_the_event_it_takes_not_to_come, test_an_event_out_of_two_states_a_call_may_be_made_in_is_named_once, test_an_event_a_later_call_is_refused_after_is_named_at_each_call_it_would_change, test_an_event_that_changes_no_verdict_is_no_assumption, test_check_reads_an_event_as_a_move_of_the_policy, test_a_gate_holds_every_state_an_event_beside_the_calls_leaves

**The walk of a program reads no time.** A program is read before it runs, its events with no
times, and a finite timed word whose continuations' times decide a property is read as neither true
nor false (Bauer et al. 2011, Def. 4.14): every program that asks and then acts on the answer takes
a time between no program bounds, so a policy with a lapse would be left undecided on it. The walk
departs from that reading and takes no lapse, so its link is proven under an assumption it names,
the timing a run and a proxy hold by their clocks. It also walks each such policy with every lapse
possible before each call and result, and a link proven so rests on no timing and names none. A
wait on a call's result is named only where the proof rests on it: where the lapse, taken before
the result, leads to a state with no lapse of its own, from which the result leads only to states
it leads to from the state held, none bad or pending, the verdict stands with the assumption
removed, held vacuously (Kupferman and Vardi 1999, Def. 2, Thm. 1), and the wait is not named. The
cost is a link proven that a late run breaks, at a check that names the lapse.
**[DEVIATION: untimed-walk]**

IMPLEMENTED-BY: verify.py::_Walk.obeyed, verify.py::_Walk.awaiting, verify.py::_Walk.rests_on

HELD-BY: test_a_policy_link_names_the_timing_it_rests_on_and_no_other_does, test_a_lapse_that_only_admits_more_is_no_assumption, test_an_end_past_a_lapse_into_an_obligation_or_a_violation_is_named, test_an_error_past_a_lapse_into_an_obligation_names_the_timing, test_a_walk_after_the_yes_lapsed_is_refused_by_the_policy, test_a_wait_on_a_result_is_named_only_where_the_proof_rests_on_it

**An obligation is decided over the whole program.** A property that no continuation of a
run's prefix makes true or false for good, as a notice owed after every booking, is not
monitorable after that prefix (Bauer et al. 2011, Def. 3.4), and a trace rule checked one
prefix at a time defers it to the completed trace (Elkoussy and Perez 2026, §3.4). A program's every path ends, a loop's after any number of
items, so a pending state at the end of a path is decided before the program runs; the
monitor reads the pending states when a run ends. A strong solution holds in the belief at the
end of every path (Bertoli et al. 2006, Thm. 3.5), and an error no block handles ends one as a
stop does, so the walk asks for an open obligation there, in the states before the call and
after it, since a tool that answered with an error may have acted. A bad state held there takes
no link of its own: none is left, so the path the call returns on ends in it. A run that something
else ends, a broken contract, an exception or a cancel, is on none of those paths, and no verdict on
its prefix is final, so it names each pending state an instance may be in there.
**[LOAD-BEARING: obligations-over-programs]**

IMPLEMENTED-BY: policy.py, verify.py::_Walk.obeyed

HELD-BY: test_a_path_ending_with_an_obligation_open_is_refuted, test_an_error_no_block_handles_ends_a_path_as_a_stop_there_does, test_a_policy_is_asked_at_an_error_where_an_obligation_may_be_open, test_a_policy_is_proven_at_every_end_where_no_run_leaves_an_obligation_open, test_the_planner_settles_every_obligation_and_pads_no_path, test_an_obligation_a_loop_leaves_open_is_refuted_where_its_array_holds_an_item, test_a_run_ending_with_an_obligation_open_breaks, test_a_policy_holds_over_any_number_of_iterations, test_what_a_run_leaves_is_every_state_its_calls_may_have_reached, test_a_run_a_call_ends_names_the_obligation_the_calls_before_it_left

**Two paths that hold the same are walked on once.** A walk of what follows a place turns on the facts
a path holds there and on nothing else of how it came, so the walk of one path stands for that of
another of equal facts, as an analysis keeps one summary of a call for each fact it is entered on
(Naeem and Lhoták 2008, §4). The facts are the sets held under the names read from there on and under
those a rule reads by the value they hold, the states and instances of each policy, the tests, and the
attempts that may have acted, each value named by its place among the facts and by no number a walk
gives it. Facts that differ are never joined: a join may drop what another fact holds whole (Fink et
al. 2008, §5.6), and one that keeps less than both would leave a proof undecided. What a silent walk of
a loop's body leaves is kept by the same facts, its values renamed to those of the walk that reads it.
**[LOAD-BEARING: equal-facts-once]**

IMPLEMENTED-BY: _facts.py, verify.py::_Walk.cases, verify.py::_Walk.summed

HELD-BY: test_a_walk_reading_equal_facts_once_says_what_one_reading_each_path_says, test_two_paths_that_differ_in_what_is_read_later_are_walked_each, test_the_facts_of_a_path_tell_each_thing_it_holds_apart, test_calls_a_policy_reads_in_a_row_are_walked_once_a_state, test_loops_one_in_another_are_walked_once_a_state

**A policy carries a value from one call to another by `per` alone.** A
parametric property is a base property read once for each binding of its parameters, one trace
slice an instance (Roşu and Chen 2012, Def. 12). A policy without `per` is one instance for the
whole program, so a rule about the same parcel across two calls is read as a rule about any two
calls, and a program approving one parcel and booking another passes it, which `check` notes
where two tools the policy names take an argument of one name, unless a `per` of `null` states it:
a property of no parameter reads the whole trace; a rule that a call takes a value
another returned is a flow rule with `only`. A policy naming an argument in `per`
is the parametric property: the monitor holds an instance for each value the
argument takes, a call carrying it an event of its value's instance alone and a call carrying
none an event of every instance (Roşu and Chen 2012, Def. 11), as Agent-C binds a file read to
the file opened before it (Kamath et al. 2025, §5.1). One naming several has an instance for each
tuple of their values. A call giving some of them is an event of each instance they agree with, so it
steps the instance of the values it gives and its join with each held that gives none of them
otherwise (Roşu and Chen 2012, Fig. 2, lines 3 and 6), one not held starting from the largest held of
fewer of its values (Roşu and Chen 2012, Prop. 8). An index from each value to the tuples holding it
finds those (Roşu and Chen 2012, Fig. 4). An instance holding what each of the largest below
it holds is dropped: a call that steps it alone makes it first, from any of those. A value with no instance reads the states
the calls carrying none left, as a parameter instance outside the monitor's table reads the state
of the greatest one inside it below it (Roşu and Chen 2012, Cor. 4), so an instance holding
those states is dropped as the next call is read, its own call's error or unread result read by
then: the two monitors answer every call alike. An event moves each instance it reaches, and a
violation names the first breaking the policy by its value's JSON text, which no drop reorders.
Under a lapse an instance also holds when it entered each state that lapses, so it is dropped where
those times are the base's too, and none a call still out steps is dropped. A refusal names the calls that move on the
instance it was refused in, or, for a value no call has carried, the states a new instance
starts in, so an agent is not told the way out of another object's state. A proxy reads a policy or a flow rule of
`"scope": "principal"` the same way with the principal a call's token names as the parameter,
its client, issuer and subject as the mcp SDK reads a token's principal: each principal's calls
are one instance's trace (Roşu and Chen 2012, Def. 12), so a yes one principal relays admits no
call of another's, and a value one was returned grounds no call of another's. A program runs as
one principal, so the walk reads either scope alike. The walk holds the instances too: a
policy with `per` is the states of the base, the instance of a value no call has carried, beside
the states of each instance by the set of keys holding its value exactly, a key one version read
at one path or one literal, the JSON value it writes (JSON Schema 2020-12 Core, §4.2.2), which
tells may and must alias apart at once (Naeem and Lhoták 2008, §3.1). A call carrying no value steps
every instance (Roşu and Chen 2012, Def. 11); a call carrying a key first splits each instance the
key may hold in two, the one it holds and the one it does
not (Fink et al. 2008, §5.2), a new value's instance starting from the base (Roşu and Chen 2012,
Fig. 3), and steps those it holds alone, a strong update, one key holding one value (Fink et al.
2008, §2.2.3). Two keys hold one value only where valgebra does not prove their sets apart, each set
the one the path in hand leaves the value in: a test narrows the belief of its own side and of no
other (Bertoli et al. 2006, Def. 3.4), so where two paths meet a key one of them passed is read on
the other in what the program held before they parted. An
iteration over, the keys its body read hold no value: its item is a past one, as the object made
last is one and those made before it a summary (Balakrishnan and Reps 2006, §3). Where valgebra
proves the array holds no item twice (JSON Schema 2020-12 Validation, §6.4.3), a past item is held as
one, apart from the item under way as the summary is from the block made last, and an array of one
item at most runs no second iteration. Past six keys,
and in the copy whose lapses come due, the policy is one set of states again with every
transition taken possibly, which forgets what the keys told apart soundly (Fink et al. 2008,
§5.4). A path ends refuted where the base, or every instance of a key a call carried, is bad or
pending. Where `per` names several arguments, a key is held beside the name it was passed for: two keys
of one name may hold one value, and two of two names are no question, so a call steps the instances
that hold every key it carries. The base is then joined by each tuple the path surely holds, the calls'
and their joins, one of fewer values read by itself. The planner holds the instances alike, each key a reference its search bound, two of
them holding one value only where their cells meet, the cells partitioning every value, so it
makes a call only where no instance it may step reaches a bad state. **[LOAD-BEARING: parametric-policy]**

IMPLEMENTED-BY: policy.py, policy.py::Monitor.stepping, policy.py::Monitor.agreeing, policy.py::Monitor.below, policy.py::Tuples, policy.py::Monitor.forget, policy.py::Monitor.forget_alike, policy.py::Monitor.broken, meaning.py::_unsliced, meaning.py::_unpaired, meaning.py::_unkeyed, proxy.py::Gate.watched, proxy.py::_Callers, policy.py::Monitor.unmoved, policy.py::Monitor.ways_out, _instances.py, _instances.py::Instances, _instances.py::Instances.dropped, _instances.py::Past, _instances.py::Placed, _instances.py::resolved, _instances.py::stepped, _instances.py::joins, policy.py::read_policy, verify.py::_Walk.apart

HELD-BY: test_a_rule_about_one_parcel_reads_as_a_rule_about_any_two_calls, test_a_tool_that_takes_no_argument_of_a_policy_s_per_is_noted, test_a_policy_per_a_value_a_call_returns_reads_the_call_returning_it_as_one_on_every_value, test_a_policy_whose_per_is_null_is_one_instance_as_one_naming_none, test_a_policy_naming_no_per_is_noted_where_two_of_its_tools_take_one_argument, test_of_the_example_libraries_the_parcels_alone_hold_a_policy_naming_no_per, test_a_yes_one_principal_relays_admits_another_s_walk_only_under_a_shared_policy, test_a_value_one_principal_was_returned_grounds_another_s_call_only_under_a_shared_rule, test_a_customer_who_hangs_up_stops_no_other_where_the_server_treats_them_apart, test_a_customer_waits_for_no_other_s_call_and_is_held_to_their_own, test_a_proxy_dropping_the_gates_that_hold_nothing_answers_as_one_dropping_none, test_every_call_on_an_item_the_user_listed_is_a_flow_rule_with_only, test_a_policy_per_value_holds_an_instance_for_each_value_its_argument_takes, test_a_call_carrying_no_value_steps_every_instance_and_the_ones_to_come, test_a_run_refuses_a_grasp_of_an_object_no_confirmation_was_for, test_a_refusal_under_per_names_the_ways_out_of_its_own_instance, test_a_gate_names_the_ways_out_of_the_refused_call_s_instance, test_the_walk_and_the_planner_hold_a_per_policy_s_instances, test_a_yes_admits_the_grasp_of_its_own_object, test_two_inputs_valgebra_proves_apart_are_two_objects, test_each_item_confirmed_and_grasped_is_proven, test_a_past_item_is_held_by_no_key_once_its_iteration_ends, test_a_key_met_first_in_a_loop_holds_a_new_value_where_no_iteration_ran, test_an_error_block_holds_the_instances_before_the_call_and_after_it, test_past_six_keys_the_policy_steps_as_one_set_of_states, test_a_lapse_is_named_where_the_proof_rests_on_it, test_a_program_the_walk_proves_has_no_run_the_policy_refuses, test_the_planner_asks_of_two_inputs_only_where_they_are_two_objects, test_the_planner_steps_an_instance_on_what_each_call_passes, test_a_step_read_back_is_the_step_a_search_reading_none_back_takes, test_a_literal_key_is_the_json_value_the_run_compares, test_a_refused_call_on_a_value_takes_back_its_value_s_instance_alone, test_an_instance_dropped_where_a_new_one_would_start_changes_no_answer, test_a_yes_that_lapsed_leaves_no_instance_past_the_next_call, test_a_value_answered_no_leaves_no_instance_past_the_next_call, test_a_result_left_unread_after_it_was_read_holds_the_states_before_its_call, test_a_result_breaking_the_policy_for_two_values_moves_both_and_names_the_first, test_an_unread_result_breaking_the_policy_for_two_values_moves_both, test_a_lapse_breaking_the_policy_for_two_values_moves_both_and_names_the_first, test_a_run_ending_with_two_values_owed_names_the_first, test_a_monitor_holds_of_each_tuple_what_its_own_slice_of_the_trace_leaves, test_a_monitor_holds_of_each_pair_what_its_slice_of_overlapping_calls_leaves, test_a_program_proven_to_hold_a_rule_per_pair_has_no_run_refused, test_a_proof_reads_each_tuple_a_run_holds, test_a_list_of_one_name_is_the_name_to_a_proof, test_a_list_of_one_name_is_the_name_to_the_planner, test_a_second_argument_the_yes_and_the_guarded_call_take_is_noted, test_a_grasp_a_stop_overtook_leaves_every_other_grasp_where_it_was, test_what_one_path_shows_two_names_hold_is_read_on_no_other, test_two_names_the_path_shows_apart_are_two_doors, test_a_drawn_program_the_walk_proves_opens_no_door_twice, test_a_loop_over_items_that_differ_opens_each_once, test_a_loop_that_may_open_a_door_twice_is_not_proven, test_a_field_of_items_that_differ_may_be_one_value, test_an_array_of_one_item_runs_no_second_iteration_under_any_policy, test_a_drawn_program_of_loops_the_walk_proves_keeps_its_policy

**An array that may repeat an item is refuted by one that does.** One schema lies inside another
exactly where no witness of the first lies outside the second (Attouche et al. 2022, §1). An array
outside `uniqueItems` holds two equal items (JSON Schema 2020-12 Validation, §6.4.3), so where the
array takes a value at two of its places, one witness of the item is enough. Arrays drawn at random
seldom hold one: of a link valgebra does not prove and no drawn value refutes, each value drawn is
tried again with an item of one of its arrays held at another place, and refutes only as any other
does, where valgebra proves a value of the belief holds it. A link proven, or refuted by a value
drawn, tries none. **[LOAD-BEARING: repeated-items]**

IMPLEMENTED-BY: verify.py::_repeated

HELD-BY: test_an_array_that_may_repeat_an_item_is_refuted_by_one_that_does, test_a_drawn_array_is_refuted_exactly_where_it_may_repeat_an_item, test_an_array_its_whole_result_holds_to_repeat_none_is_shown_repeating_none, test_an_array_that_repeats_no_item_is_left_open_with_no_value, test_a_value_is_tried_with_each_item_at_each_other_place_of_its_array, test_a_link_left_open_tries_a_bounded_number_of_arrays

**A link names the format it leaves unread.** `format` is an annotation, and an implementation may
be told to treat it as an assertion as well (JSON Schema 2020-12 Validation, §7.2.1), so the one
schema is read two ways and a server may refuse a value the library's reading admits. A verdict does
not rest on a part of what it reads where it stands with the part replaced (Kupferman and Vardi
1999, Def. 2), so a proven link is asked again with each format asserted, the value's own set met
with its own formats, then the value holding it as the link was, and names the assumption that no
validator asserts one only where that leaves it unproven. A library asserting `format` has one
reading and names none. **[LOAD-BEARING: unread-formats]**

IMPLEMENTED-BY: verify.py::_Walk.unread

HELD-BY: test_a_link_names_a_format_exactly_where_asserting_it_leaves_the_link_unproven, test_a_value_not_shown_to_hold_its_argument_s_format_is_named, test_a_value_of_its_argument_s_format_rests_on_nothing, test_a_link_its_whole_result_proves_is_asked_of_the_whole_result, test_a_goal_s_format_is_read_as_an_argument_s, test_a_plan_names_the_value_whose_format_it_rests_on

**An undecided policy names the two values it turns on.** An object is held by the exact set of
names pointing to it, which tells may and must alias apart at once (Naeem and Lhoták 2008, §3.1).
So the instance a key holds alone is the one where its value is no other key's, and the one two keys
hold alone the one where the two are one value. Where no state of either is bad or pending and some
state of the other is, whether the two are one decides the policy for that value, which no test of a
program shows, and the link carries the key and each other it turns on so. Where no pair parts, a
guard is what is open, and the link carries none. Feedback naming the alternatives repairs far more
than the place and the value found alone (Ray and Goyal 2026, §4.2), so the note gives the edit that
decides the link, and the library's claim that a field is minted only where the claim could be read.
**[LOAD-BEARING: sameness-is-named]**

IMPLEMENTED-BY: _instances.py::turning, critic.py::_kept, critic.py::_flowing

HELD-BY: test_an_undecided_policy_names_the_values_that_may_be_one, test_the_values_named_decide_each_run_of_a_drawn_program, test_two_results_of_one_field_name_what_a_library_may_say_of_it, test_values_not_of_one_field_name_no_claim_a_library_may_make, test_a_field_a_result_may_lack_names_no_claim_a_library_may_make, test_each_link_keeps_its_own_values_through_a_loop, test_past_the_values_read_apart_a_policy_names_none, test_a_note_names_the_edit_the_policy_turns_on, test_the_edit_a_note_names_proves_the_policy, test_a_flow_s_remedy_names_each_edit_its_rule_lets_by

**A value a tool mints is told from each other it minted.** A tool keeping state across calls
returns an explicit handle from a creation tool, and the protocol has no concept of one (MCP
2026-07-28, server/tools, Stateful Tools), so that a handle is new is no schema's to state and the
library declares it. The walk reads a call that mints as recency abstraction reads an allocation
site: the block it made last is one, apart from those it made before, which one summary holds
(Balakrishnan and Reps 2006, §3). A key holding what one call returned at a minted field is apart
from the key of another call's, and past an iteration the keys its body minted at a field become
one, the summary, apart from what is minted there next. The planner tells two such values apart by the calls that returned them, keeps the mint with
each value a failure and a step kept are read by, and makes the call again for another value. The
claim is an assumption a test may show false and no proof here shows true, as a client is proven on
contracts its library is only tested against (Uppar et al. 2026, §1): a run and a proxy hold each
value minted and refuse one returned twice. A part of a specification does not affect a verdict that
stands with it replaced (Kupferman and Vardi 1999, Def. 2), so beside each policy's instances the
walk holds a twin reading no claim, and a link names the claim only where the two verdicts part.
**[LOAD-BEARING: minted-values]**

IMPLEMENTED-BY: _instances.py::Mint, _instances.py::Instances.dropped, verify.py::_Claims, verify.py::_Walk.told_apart, verify.py::_Walk.obeyed, contracts.py::Contract.returned_again

HELD-BY: test_two_calls_of_a_minting_tool_return_two_values, test_a_value_the_sets_or_the_text_tell_apart_rests_on_no_claim, test_two_policies_name_each_the_claim_its_own_values_are_told_apart_by, test_a_claim_two_values_were_told_apart_by_is_named_past_the_keys_a_policy_holds, test_past_an_iteration_a_mint_is_the_key_of_what_its_body_minted, test_two_paths_joined_rest_on_each_claim_either_rests_on, test_a_failure_and_a_step_kept_answer_as_a_search_keeping_none, test_a_plan_tells_a_minted_value_from_one_of_a_set_apart_from_it, test_a_minted_value_is_told_from_its_own_field_s_alone, test_a_link_names_each_claim_it_rests_on_and_no_other_tool_s, test_that_no_obligation_is_open_where_a_call_fails_rests_on_the_claim, test_runs_whose_every_request_is_new_keep_what_is_proven_and_break_what_is_refuted, test_a_plan_asks_a_new_value_where_a_policy_spends_each_and_names_the_claim, test_a_plan_asks_every_new_value_before_it_uses_one, test_a_plan_no_policy_tells_values_apart_in_reads_no_claim, test_a_library_is_refused_a_claim_no_call_can_keep, test_a_run_refuses_a_value_returned_again_and_lays_it_on_the_claim, test_a_value_is_returned_again_at_its_own_field_alone_and_read_as_json_is, test_a_proxy_refuses_a_value_returned_again_to_anyone

**A field that repeats an argument is held to the call's.** The refinement of an output may depend upon
the inputs, as a function type binds its parameter in its result (Jhala and Vazou 2020, §3.3.2), as the
type of a list's elements may (Jhala and Vazou 2020, §7.1.1) and the set of them (Jhala and Vazou 2020,
§7.1.3). An output schema is written apart from any call, so it cannot, and the smallest such type is
the library's to declare: this field is that argument. It is asked of the values, one JSON value or not,
where the result arrives, and no link reads it, so a claim that does not hold refuses a result and makes
no proof wrong. A result refused for it is an outcome not read, whose whole image a policy holds.
**[LOAD-BEARING: echoed-arguments]**

IMPLEMENTED-BY: contracts.py::echoing, contracts.py::Contract.about_another

HELD-BY: test_a_reply_passes_where_its_field_is_the_argument_as_one_json_value, test_a_list_repeats_the_members_of_a_list_asked_as_one_set_and_any_other_argument_in_each_item, test_a_gate_refuses_a_reply_about_another_van_and_names_neither, test_a_reply_refused_for_its_van_is_an_outcome_no_policy_read, test_a_run_refuses_a_result_about_another_van_and_lays_it_on_the_tool_or_the_claim, test_a_field_no_value_of_which_is_the_argument_is_refused

## Vacuity

**A specification may hold for a trivial reason.** A system satisfies a formula vacuously when
it satisfies it and some subformula does not affect its truth there (Kupferman and Vardi 1999,
Def. 2). A goal no value meets, a goal every value meets, a guard no argument record of its
tool meets, one on the result no result of it meets, a transition the ones before it from its state
take every value of, one from a bad state or from one no transition that can fire reaches, a policy
no transition that can fire takes to a bad or pending state, a pending state nothing leads on from
to one a run may end in, where each state of a protocol is reached from its first and reaches a
final one (Sikaroudi 2026, Def. 1), and an
endorsed set that admits nothing or everything of its sink, and a postcondition whose condition
meets no result of its call or whose read's set meets none or holds every one, are each such a
specification, and each is a set question valgebra decides: emptiness, inclusion, a meet. One valgebra leaves
undecided is reported as undecided, never as vacuous. A guard every argument record of its tool
meets, or every result, is no such specification, as replacing it by false may change the verdict
(Kupferman and Vardi 1999, Thm. 1); the transition takes every call as one with no guard does,
though, so the guard tests none of what it was written to, and where some JSON value fails it, it
is named with them, beside each key it reads that the schema's `properties` do not list. A
program's own test is one more: a return or a stop
under tests valgebra proves no value meets holds its link of no value, as a property of every
request holds where no request is sent, and such a pass is suspected and reported beside it,
never turned into a failure (Kupferman and Vardi 1999, §1): every run of the program meets every
link. A return past a call of a tool whose result valgebra proves holds no value is noted so too. **[LOAD-BEARING: vacuity]**

IMPLEMENTED-BY: vacuity.py, vacuity.py::_moves, vacuity.py::_postcondition, verify.py::Unreached

HELD-BY: test_an_empty_goal_and_a_universal_goal_are_found, test_a_state_mistyped_in_a_policy_is_found, test_a_guard_on_a_result_is_met_as_surely_as_valgebra_says_unless_one_drawn_meets_it, test_a_guard_no_record_meets_leaves_the_policy_unbreakable, test_a_transition_the_ones_before_it_take_every_record_of_never_fires, test_a_transition_is_found_dead_exactly_where_no_call_takes_it, test_check_names_a_guard_on_a_result_whose_call_leaves_its_state, test_an_endorsed_set_that_admits_nothing_or_everything_is_found, test_a_guard_valgebra_cannot_part_is_undecided_and_the_policy_kept_live, test_the_parcel_library_holds_no_vacuous_specification, test_a_postcondition_covering_nothing_or_narrowing_nothing_is_found, test_a_return_under_a_test_no_value_meets_is_noted_and_decides_nothing, test_a_return_a_policy_case_reaches_is_noted_only_where_no_case_does, test_a_stop_no_value_reaches_is_noted_where_every_value_meets_the_tests, test_a_call_no_value_is_a_result_of_goes_on_through_its_error_block_alone, test_a_guard_every_value_of_its_tool_meets_or_none_names_the_keys_no_properties_lists, test_a_guard_some_value_of_its_tool_fails_and_another_meets_is_not_found, test_check_names_a_guard_on_a_misspelled_key_and_exits_where_every_result_meets_it

## Mined types

**Slots linked by an observed value are one semantic type.** Type mining reads the witnesses of
calls and merges into one group the locations a value was seen at, by union-find (Guo et al.
2022, §4). A binding across two mined types is refused, which narrows the planner's choices
to what the observations show. A boolean or a null links nothing, and a mined type is an
assumption: the verifier reads none, and a plan names each binding resting on one. A witness
is a call a server answered, collected ahead of time in a sandbox or from production traffic
(Guo et al. 2022, §1), and two locations sharing a value by chance are merged spuriously (Guo et
al. 2022, §7.2). A small domain is shared by chance most, so APIphany merges strings and large
integers alone (Guo et al. 2022, §7.4): an integer of 1000 or less links nothing here, and the
slot seen with one is typed alone. A decimal is read by its digits, as an integer is. A shorter one links by
use: an argument to a result of its run every value it took after which that result had returned, which
is all of the values the two share, the proportion the paper proposes to weigh merges by (Guo et al.
2022, §7.4). A call a planned program made shares a value with the result
it was bound from by construction, so its arguments link nothing. A task input is a value from outside the
tools: one a log shows is typed as any slot, and one it never shows fills no argument whose
type a tool's result was seen in. **[LOAD-BEARING: type-mining]**

IMPLEMENTED-BY: mining.py, mining.py::tells, mining.py::_used, planner.py::_resting

HELD-BY: test_slots_holding_one_observed_value_are_one_type, test_a_boolean_or_a_null_links_nothing, test_mined_types_route_the_notice_through_the_sanitizer_as_observed, test_the_verifier_reads_no_mined_type, test_a_planned_call_s_arguments_link_nothing, test_a_task_input_no_log_shows_fills_no_argument_a_tool_s_result_was_seen_in, test_a_task_input_a_log_shows_is_typed_as_any_slot, test_an_integer_of_a_thousand_or_less_links_nothing, test_a_value_links_wherever_seen_where_it_tells, test_a_short_decimal_links_an_argument_to_what_it_is_always_taken_from, test_a_short_decimal_an_input_holds_links_the_argument_it_was_taken_by, test_a_binding_no_observation_types_is_named_as_resting_on_none

## Results read closed

**A result read closed is its declared set narrowed by an assumption about the server.** An open
record type admits any value at a label no field names, and a closed one admits none (Castagna
2023, §3.2). A schema that writes no `additionalProperties` is open, and a server's structured
result conforms to its output schema as published (MCP 2026-07-28, Output Schema).
`additionalProperties` reads only the `properties` and `patternProperties` beside it (Attouche
et al. 2024, §3.2), so written false at the root of a result composed with `allOf` or a `$ref`
it refuses every key the composition declares and empties the result;
`unevaluatedProperties: false` refuses a key exactly where no keyword evaluated it, through a
`$ref` as beside it (Attouche et al. 2024, §2.2). A library with `"closedResults": true` reads each whole result
with it at the root, valgebra-jsonschema's `closed`. The cost: every link and binding resting
on such a result names the assumption, a result inside the declared set and outside the closed
one is blamed on it, a result the closing empties is vacuous, a nested record stays as written,
and a result the companion cannot close is refused. Where results are read as declared, `check`
notes a whole result meeting an argument or a goal only through keys its schema does not
declare, the two meets asked of it as declared and read closed, and a policy's guard on an
argument record or a result that some of its values read as declared meet and others fail, and
every value or none read closed: `properties` holds of a key only where the record carries it
(JSON Schema 2020-12 Core, §10.3.2.1), so only a key the schema does not declare decides it.
**[DEVIATION: closed-results]**

IMPLEMENTED-BY: contracts.py::read_contract, meaning.py, meaning.py::_undeclared_only, meaning.py::_closed_guard

HELD-BY: test_an_inherited_result_read_closed_admits_the_server_s_result, test_a_whole_result_read_closed_fills_no_argument_its_declared_keys_miss, test_an_argument_record_over_a_result_read_closed_names_the_assumption, test_a_result_with_a_key_its_schema_does_not_declare_is_the_closed_reading_s, test_a_result_the_closed_reading_empties_is_found, test_a_result_the_companion_cannot_close_is_refused_naming_its_tool, test_a_result_meeting_an_argument_through_undeclared_keys_alone_is_found, test_a_guard_only_a_key_its_open_record_does_not_declare_parts_is_noted, test_a_guard_a_declared_key_parts_or_one_check_finds_vacuous_is_not_noted, test_a_guard_on_a_result_the_companion_cannot_close_is_not_noted, test_a_guard_read_closed_keeps_the_record_s_formats

## What a draft ignores

**A keyword a schema's draft ignores holds nothing, and is noted where it stands.** Up to draft 7 a
`$ref` stands for the whole object holding it, and every keyword beside it is ignored; a later draft
joins the two by conjunction (Baazizi et al. 2027, §4.2). An `additionalItems` beside no `items`, or
beside one schema for every item, is ignored in each draft that has it (Baazizi et al. 2027,
§4.2.1). valgebra-jsonschema reads a schema in the draft it declares, and so a resource inside another
(JSON Schema 2020-12 Core, §9.3.2), so a proof over one rests on none of them, and an author who
wrote one meant it: `check` names each at its place, a `maximum` that caps nothing, and, where the
library asserts `format`, one that types nothing. An argument of draft
7 written `{"$ref": "#/definitions/to", "format": "email"}` takes every text its target takes. An
`additionalItems` beside one schema for every item is not named, as no item is left for it.
**[LOAD-BEARING: ignored-keywords]**

IMPLEMENTED-BY: meaning.py::_words, meaning.py::_ignored

HELD-BY: test_a_format_a_reference_hides_is_noted_where_the_library_asserts_it, test_a_keyword_with_no_effect_where_it_stands_is_noted

**A place is called open only where every schema applied to a value there leaves it so.** A value meets
its schema's own keywords, what a `$ref` names, each branch of an `allOf`, some branch of an `anyOf` and
exactly one of a `oneOf` (JSON Schema 2020-12 Core, §10.2.1.3), and an object is open: a key no schema
names is allowed, with no constraint on its value (Baazizi et al. 2027, §3.5.1). `check` walks those schemas for each place a value sits and
says that a number there has no bound on a side, or that a record holds any text under another key, as
proven, so a side counts open only where the walk read all that may close it. Where the holder also
meets a `not`, an `if` or a list of members, a `oneOf` two of whose branches valgebra does not prove
disjoint, or a schema that bounds every key it does not name, which reads the `properties` beside it and
none in another branch (Baazizi et al. 2027, §4.4), the walk claims nothing, and an open side there goes
unsaid. A place is a path, and two properties naming one schema at each of `n` levels are
`2**n` of them, so past 8,192 the tool is said to be too wide to read. **[LOAD-BEARING: open-places]**

IMPLEMENTED-BY: meaning.py::_apart, meaning.py::_opened, meaning.py::_required

HELD-BY: test_each_side_noted_open_takes_a_number_past_every_bound_at_its_place, test_a_number_an_argument_holds_is_noted_on_each_side_no_bound_closes, test_a_record_holding_a_text_under_a_key_no_schema_names_is_noted, test_a_name_required_that_nothing_beside_it_describes_is_noted, test_a_document_whose_places_double_at_each_level_is_read_or_named_as_too_wide

## Flows and privileges

**A value from an untrusted source reaches a sink only inside its endorsed set.** A value's
provenance is the capability it carries (Debenedetti et al. 2025, §5.3), its integrity a label
(Costa et al. 2025, §4.1), and a privilege rule restricts a tool's arguments (Shi et al. 2025,
§4.1). A program's control flow is fixed before any tool runs, so the origin of every value is
known from the program, and a flow rule is decided over sets: a value from a source reaches the
sink only where valgebra proves it inside the endorsed set, the narrowing a test performs.
**[LOAD-BEARING: integrity-flows]**

IMPLEMENTED-BY: flows.py

HELD-BY: test_a_value_from_an_untrusted_source_does_not_reach_the_sink, test_the_planner_routes_the_value_through_the_sanitizer, test_a_test_narrowing_the_value_into_the_endorsed_set_lets_it_through, test_a_constant_is_from_no_source_though_one_is_named_like_its_reference

**A tool's result carries every source its arguments carry.** A result's label over-approximates
those of the call that made it and of what the tool may read (Costa et al. 2025, §4.2, Alg. 5), and
CaMeL follows each variable's dependencies through the calls between (Debenedetti et al. 2025,
§5.4). So a text read from a source stays the source's past any tool that repeats, translates or
looks it up, and a refusal names both, "estimate_pose (read from read_sign)". No contract says what
a server stores, so a tool that reads back what another wrote is named a source by the rule's
author. Labels that only grow end in a rule no program meets, label creep
(Gregory et al. 2026, §1), so a rule's label ends in two places. `cleanedBy` names the tools whose
results the rule's author trusts whatever they were handed. And a yes, a no or a null passes, since
the source chose one bit of it (Costa et al. 2025, §5.2), but for an `implicit` rule, which holds
that bit too, and for a tool whose argument may itself be or hold one, which may be the source's
own handed back. An enumeration of texts carries more than a yes (Costa et al. 2025, §5.2), and an
identifier from a short list is what a sink acts on, so it does not pass by itself. A
rule with `only` reads which tool returned a value, and nothing of what that tool took. Where an
`implicit` rule is proven, two runs whose sources answer apart send alike, each other tool
answering by what it is handed, which is noninterference for the integrity of tool calls
(Costa et al. 2025, Prop. 1). **[LOAD-BEARING: carried-sources]**

IMPLEMENTED-BY: flows.py, _carried.py, _carried.py::lets, verify.py::_Walk.label, run.py::_Runner.label

HELD-BY: test_a_value_an_untrusted_one_was_read_from_does_not_reach_the_sink, test_a_tool_that_cleans_what_it_takes_returns_a_value_of_no_source, test_the_planner_takes_no_untrusted_value_through_another_tool, test_a_yes_or_a_no_passes_where_the_source_gave_the_tool_none_to_repeat, test_a_run_reads_the_yes_a_tool_was_handed_off_the_values, test_critic_run_and_proxy_refuse_the_same_calls_of_a_program, test_a_program_proven_implicit_sends_alike_where_each_tool_reads_what_it_is_handed

**Which branch runs carries a tested value's influence.** A call made under a condition depends
on what the condition read, the dependency CaMeL's STRICT mode adds (Debenedetti et al. 2025,
§5.4). With `implicit`, a sink called under a test on a value from a source is refused, a test
of a key the result may lack as one of a value, and a call in a loop over an untrusted array
alike. The planner writes no such call. What follows a loop whose body may end the run runs
only where no iteration did, and so does the body from its second item on, so both run under
every test a path ending the run there is under: a statement after an operation that may end a
run early depends on what that operation read, and how many times a call is made tells what was
tested (Debenedetti et al. 2025, §7). A path on which a test left a value no member, valgebra
proving its narrowed set empty, ends no run: its belief is empty and adds nothing to the final
beliefs (Bertoli et al. 2006, Thm. 3.5), so its tests are none of what follows. A run reads the
tests the verifier's walk found, in the case its results lie in, each case a cell of the guards
a policy reads a result by, so one definition holds both.
**[LOAD-BEARING: implicit-flows]**

IMPLEMENTED-BY: flows.py, verify.py::_Walk.loop, verify.py::_Walk.ended, verify.py::_Walk.repeated_tests, verify.py::exit_tests, run.py::_Runner.loop, _search.py::_State.under

HELD-BY: test_a_sink_called_under_a_test_on_an_untrusted_value_is_an_implicit_flow, test_a_call_in_a_loop_over_an_untrusted_array_is_an_implicit_flow, test_only_with_implicit_refutes_a_sink_under_a_test_on_any_other_origin, test_a_sink_after_a_loop_its_body_may_stop_runs_under_the_body_s_tests, test_an_early_return_from_a_loop_is_a_test_on_its_array, test_a_stop_in_a_loop_s_body_no_run_reaches_leaves_what_follows_untested, test_a_later_iteration_runs_under_the_tests_of_a_path_of_the_body_ending_the_run, test_a_proven_implicit_flow_sends_alike_whatever_its_sources_answer, test_a_run_reads_what_follows_a_loop_in_the_case_its_results_lie_in, test_what_follows_a_loop_runs_under_each_test_a_path_ending_the_run_took, test_the_planner_makes_no_sink_call_on_a_side_of_a_key_test_an_implicit_rule_reads, test_a_key_test_is_kept_past_another_for_the_rule_that_reads_it

**An identifier must come from the tool that retrieves it.** A model that makes up an identifier
to pass an authentication step commits an integrity leak (Sah et al. 2026, §4.3). With `only`,
a flow rule holds every origin but its sources: a literal, a task input or a result of a tool
it does not name reaches the sink only inside the endorsed set. A set does not say where a value
came from, so where a task's label and a detected object both fill a grasp, the planner holds the
rule too, and grasps the object detected at every bound. With `fresh`, a value its
sources returned before a call that may act reaches the sink no more, an action changing what a
reading before it reported (Mansoor et al. 2026, §4.1), or before a call the rule names where it
lists the calls that withdraw it, an assumption each link it decides names; a proxy keeps no
value whose reading was out beside a call that withdraws it, since either may have come first, and
none read after such a call that no answer came for, which may act yet; with `key`, a value reaches the sink only
from a source call that took at that argument the value the sink's call takes, the trace sliced
by the key's value (Roşu and Chen 2012, Def. 11). **[LOAD-BEARING: grounded-identifiers]**

IMPLEMENTED-BY: flows.py, flows.py::Flow.withdraws, verify.py::_Walk.current, verify.py::_Walk.fresh_read, proxy.py::Gate.made

HELD-BY: test_only_refutes_an_identifier_written_into_the_program, test_a_flow_with_only_holds_a_grasp_to_the_object_detected_at_every_bound, test_only_refutes_an_input_or_a_tool_it_does_not_name, test_a_rule_reads_fresh_and_key_with_only_alone, test_a_fresh_keyed_rule_admits_the_latest_reading_of_the_same_object, test_the_planner_grasps_at_the_distance_measured_for_its_object, test_a_proxy_admits_a_fresh_keyed_rule_s_latest_reading_of_the_same_object, test_a_fresh_rule_lets_a_value_inside_the_endorsed_set_through_after_an_action, test_a_proxy_lets_a_value_inside_a_fresh_rule_s_endorsed_set_through_after_an_action, test_only_lets_a_literal_inside_the_endorsed_set_through, test_the_planner_grounds_every_identifier_a_rule_names, test_a_task_naming_an_input_as_a_rule_s_source_tool_is_refused, test_a_listed_rule_is_withdrawn_by_the_calls_it_names, test_a_replayed_grasp_keeps_the_reading_a_listed_rule_does_not_withdraw, test_a_literal_key_is_the_json_value_the_run_compares

**A value's provenance is the path's, not its name's.** A `fresh` or `key` rule reads when and
for what a value was returned, facts of the value: CaMeL tags each value with its provenance
(Debenedetti et al. 2025, §5.3), and a key slices the trace by its value (Roşu and Chen 2012,
Def. 11). A name may hold another value on another path, after a call that failed or once
bound again, and the belief a path walks is its own (Bertoli et al. 2006, Def. 3.4). So the
verifier gives each call's result, loop item and task input a version, held beside the value on
the path that bound it: a failed call binds none, its error's block reading the version from
before, stale if it was; a key holds where both calls read one version at one path, or one
literal; a loop's item was returned by the call returning its array. The runner binds each name
to the call that returned its value, so it holds the same rules on values, and a program proven
under them breaks none when run. **[LOAD-BEARING: provenance-per-path]**

IMPLEMENTED-BY: verify.py::_Walk.version, verify.py::_Walk.keyed, verify.py::_Walk.current, run.py::_Runner.flowing

HELD-BY: test_a_value_read_under_a_rebound_name_is_the_value_its_path_holds, test_a_rule_holds_where_the_value_is_the_one_measured_for_the_object, test_a_program_proven_under_a_rule_never_breaks_it_when_run, test_a_run_refuses_the_grasp_a_flow_rule_refuses

**A privilege policy is a set of argument records.** A policy maps each tool to rules with an
effect, a condition on the arguments and a fallback (Shi et al. 2025, §4.1), applied with the
forbidding rules first, the first whose condition holds deciding, and a call no rule matches
blocked (Shi et al. 2025, §4.2, Alg. 2). The rules a tool allows are then one set (Shi et al.
2025, §4.3): each allowing rule's condition, less the conditions tried before it, joined, and
the policy an automaton the verifier, the planner and the runner read. The rules are sorted by
the priority each carries in the format (Shi et al. 2025, Fig. 9) first and put forbidding
first within one priority, where Progent sorts by effect alone (Shi et al. 2025, Alg. 2), so an
allowing rule of an earlier priority comes before a forbidding one; a rule asking the user is
read as denied.
**[DEVIATION: privilege-order]**

IMPLEMENTED-BY: privilege.py

HELD-BY: test_the_first_rule_that_matches_decides, test_a_string_restriction_matches_from_the_start_and_a_literal_never, test_a_program_is_held_to_a_privilege_policy_before_it_runs

**A privilege pattern is read in ECMA-262's dialect.** A condition's regular expressions, a
string restriction matched from its start and a schema's `pattern`, are read as
valgebra-jsonschema reads a `pattern`, in ECMA-262's dialect under the `u` flag (JSON Schema
2020-12 Validation, §6.3.3; JSON Schema 2020-12 Core, §6.4), where Progent's code reads both in
Python's (Shi et al. 2025, §4.1). The two part without a refusal: Python's `$` matches before a
final line break too, its `\d`, `\w` and `\b` read Unicode's digits and letters where ECMA-262
reads ASCII's, its `\s` counts another set of spaces, and its `.` matches a carriage return. A set, a
note and a program held to a policy are ECMA-262's, so a program held inside a policy here may
be refused a call by Progent's runtime; an update's verdict is read in both dialects (below).
**[DEVIATION: privilege-pattern-dialect]**

IMPLEMENTED-BY: privilege.py

HELD-BY: test_a_pattern_is_read_in_ecma_262_s_dialect_where_progent_reads_python_s

**An update narrows a policy only where it narrows in both dialects.** An update applied without
approval allows no call the old policy refused (Shi et al. 2025, §4.3), in the runtime enforcing
it: Progent's reads a pattern in Python's dialect, through python-jsonschema (Shi et al. 2025,
§7), and the proxy in ECMA-262's. The constructs JSON Schema 2020-12 Core, §6.4 asks authors to
keep to are read alike but for `.` and `$`, which are written in ECMA-262's dialect with
Python's meaning: `.` as `[^\n]`, and a `$` ending a branch as `\n?$`. An update is an expansion
where either reading shows one, a narrowing where both inclusions are proven, and undecided where
a pattern holds any other construct, `\d`, `\w`, `\s` and `\b` among them, which Python reads
over the Unicode tables of the interpreter running it, so no pattern written in ECMA-262's
carries their meaning. A condition reads each argument apart, so a call showing an expansion
comes down to the arguments that show it, and a policy widened in two is shown by a call for each.
**[LOAD-BEARING: privilege-update-dialects]**

IMPLEMENTED-BY: _dialect.py, privilege.py::updates

HELD-BY: test_a_pattern_of_constructs_the_dialects_read_alike_keeps_python_s_meaning, test_a_pattern_python_reads_apart_or_either_refuses_is_left_unread, test_an_update_python_reads_as_an_expansion_is_one_shown_in_python_s_dialect, test_an_update_holding_a_class_python_reads_over_unicode_is_undecided, test_an_update_narrowing_in_both_dialects_is_a_narrowing, test_a_policy_widened_in_two_arguments_is_shown_by_a_call_for_each

**An update is decided over the values valgebra reads, not over the JSON calls a runtime
reads.** An update needs approval where the new policy allows a call the old one refuses (Shi et
al. 2025, §4.3), and a call a runtime reads is a JSON instance, two of whose numbers are equal
where their values are (JSON Schema 2020-12 Core, §4.2.1, §4.2.2). valgebra-jsonschema reads an
instance of a subclass of `int` or `float`, which no JSON call holds, as a range and a
`multipleOf` hold it and as `const` and `enum` do not. So a range holding only listed numbers, in
place of the list, reads as an expansion with no call shown where over JSON calls it narrows: the
integers from 1 to 1 in place of 1 and 2, as an argument or inside one. A string is read alike
under each, so a pattern holding only listed strings narrows the list. The verdict errs toward
asking: it costs an approval asked for a narrowing, and admits no call.
**[DEVIATION: privilege-update-universe]**

IMPLEMENTED-BY: privilege.py::_verdict

HELD-BY: test_an_update_from_numbers_listed_to_a_range_of_them_reads_as_an_expansion, test_an_update_from_strings_listed_to_a_pattern_of_them_is_a_narrowing

**An update that narrows a policy needs no approval.** An update is a narrowing where the calls
the new policy allows lie inside those the old one allows, and an expansion otherwise, which
needs approval (Shi et al. 2025, §4.3, §5). Progent asks an SMT solver; here a drawn call the new
policy allows and the old refuses shows an expansion, valgebra decides the inclusion where no
such call is found, and an inclusion it leaves undecided is reported as undecided.
**[LOAD-BEARING: privilege-updates]**

IMPLEMENTED-BY: privilege.py::updates

HELD-BY: test_adding_tools_is_an_expansion_shown_by_a_call, test_binding_an_argument_narrows_and_a_forbidding_rule_does_too

**The proxy holds every call, and reads provenance from values.** In front of a server, a call is
checked as the fail-closed runner checks it, and a check that breaks answers the call with a
tool error naming it, as a denied call is answered with its fallback message in Progent's proxy
mode (Shi et al. 2025, §4.1, §7). The proxy sees values, not a program's references: an
argument that is, or holds, a value an untrusted tool returned is taken as coming from it, and with
`only` an argument equal to no value its sources returned, nor a list of them, is refused, the
strict grounding gate (Sah et al. 2026, §4.8). What another tool returns to a call handed such a
value is taken as read from it, where the value is a text, an integer past 1000 or a decimal whose
digits, read as an integer, pass it: two small numbers are equal by chance (Guo et al. 2022, §7.4). A tool declaring no output schema has each block of its
answer read, and a value written as JSON in one. Two values one tool cleaned and a source returned
are told apart by which came last. A value the agent transforms equals none it was returned, so a
flow rule here holds against no attacker who adapts, where the contract and policy checks hold
against any. Every client of one proxy calls through its one gate, so policy state and
provenance are the proxy's, not a client's. **[DEVIATION: provenance-by-value]**

IMPLEMENTED-BY: proxy.py, mining.py::tells

HELD-BY: test_a_call_inside_every_check_passes_through, test_an_argument_record_outside_the_input_set_never_reaches_the_server, test_a_value_an_untrusted_tool_returned_does_not_reach_the_sink, test_an_identifier_no_source_returned_never_reaches_the_server, test_every_client_of_one_proxy_over_http_calls_through_its_one_gate, test_a_proxy_per_client_holds_only_the_calls_made_through_it, test_every_part_of_an_argument_is_read, test_a_list_passes_a_rule_with_only_where_each_item_was_returned, test_what_a_tool_returns_of_an_untrusted_value_is_untrusted, test_a_value_the_tool_that_cleans_it_returned_last_passes, test_a_value_in_a_block_an_agent_reads_does_not_reach_the_sink, test_a_key_a_call_leaves_out_matches_none

**A proxy forgets no value a rule refuses.** What it holds of a rule's sources is bounded, so it
drops the half returned longest ago once the bound is passed. A rule with `only` then refuses a
dropped value, as one no source returned. Any other rule would let it through, and a source that
answers with enough filler would choose which value is dropped, so each is marked in a fixed area of
bits before it is: a value stored is always found there, and one never stored is taken as stored
with probability `(1 - (1 - d / N) ** n) ** d`, for `n` values of `d` bits in an area of `N` (Bloom
1970, Eq. 17). With 8 bits in 2 MiB that refuses one other value in 2,300 past a million
dropped. **[LOAD-BEARING: dropped-values]**

IMPLEMENTED-BY: _provenance.py::_Store

HELD-BY: test_no_flood_of_values_makes_a_rule_forget_one, test_a_value_dropped_passes_no_rule_with_only, test_a_value_no_source_returned_is_refused_as_seldom_as_the_page_says, test_a_store_holds_what_was_returned_last_however_it_was_returned

## Effects

**A reading an action may change is read again after it.** Whether an action's effect holds is read
in the world, independently of what the action answered (Mansoor et al. 2026, §4.1). This package
reads the same of anything else an action may have changed: a distance read before a walk is no
reading of the distance after it. A task names the arguments it reads fresh, and a call whose
annotations do not say it is read-only may act; the verifier refutes a binding of a value held
before the last such call before the one it fills, and the planner gives such an argument no such
value, and lets a read-only call made before an action be made again after it. A loop whose body may
act runs after its own action from the second item on, so every value held before it, the item among
them, is read before such a call in the body and after the loop. An iteration that ends the run
comes before neither: an analysis reading a loop as going on past a path that leaves it cannot rule
out a use no run makes (Naeem and Lhoták 2008, §5), so what an action ages is read off the paths
that go on alone, each with its tests on the values held before the loop, and off none whose tests
leave a value the iteration holds no member, a result read whole and not a field at a time. Where
valgebra proves the array holds one item at most, no second iteration runs, and the body reads what
the path reaching the loop holds. Which calls may act is read off their annotations, so a link
proven over them lists that assumption unless every server is trusted. The claim is of the program's
own calls: another process may change what was read before the call relying on it is made
(Lilienthal and Hong 2025, §3.1), which no link rules out and none lists.
**[LOAD-BEARING: fresh-reads]**

IMPLEMENTED-BY: verify.py::_Walk.read_fresh, verify.py::_Walk.loop, verify.py::_Walk.aged, _search.py::_Search.after

HELD-BY: test_a_value_read_before_a_call_that_may_act_is_no_fresh_reading_after_it, test_a_value_read_before_a_loop_whose_body_may_act_is_stale_in_it_and_after_it, test_a_loop_of_one_item_at_most_reads_what_reached_it, test_a_drawn_loop_is_refuted_exactly_where_a_run_breaks_the_rule, test_a_drawn_loop_with_tests_and_ends_is_refuted_exactly_where_a_run_is, test_an_iteration_a_whole_result_rules_out_makes_nothing_stale, test_the_planner_reads_again_after_a_call_that_may_act, test_a_value_read_after_an_action_fills_a_fresh_argument_one_before_does_not

**What a call that returned leaves a later read showing is the library's claim.** An action's
postcondition encodes domain knowledge no system infers from the call alone (Mansoor et al.
2026, §4.3), so a library declares one: whenever a call returns a result in a set, a read of
another tool on the values it was given, a literal read as the JSON value it writes, made before
any other call that may act, returns a value in another. The verifier meets such a read with that set, as a belief is met with an
observation (Bertoli et al. 2006, Def. 3.4), only where valgebra proves every result the call
may have returned there inside the condition, and each link over the read names the
declaration; the runner refuses a read outside it. A gate answers calls that overlap, so it refuses one
only where every order they may act in puts the read after the call with nothing between that may act.
The planner reads none, and a read after an
error is narrowed by none: what it says of the call's acting is the next claim's.
**[LOAD-BEARING: postconditions]**

IMPLEMENTED-BY: contracts.py::Postcondition, verify.py::_Walk.shown, _shown.py::Shown

HELD-BY: test_a_read_is_held_where_every_order_the_calls_may_act_in_puts_it_after_the_walk, test_a_call_no_answer_came_for_holds_no_read_until_a_stop_ends_it, test_a_read_after_the_call_returned_in_when_is_read_in_what_it_shows, test_a_branch_the_read_s_shown_set_misses_is_no_path, test_a_read_no_postcondition_covers_is_read_as_its_contract_says, test_a_run_refuses_a_read_outside_what_a_postcondition_says_it_shows, test_a_key_test_on_a_read_keeps_the_postcondition_it_was_narrowed_by, test_a_read_on_a_literal_is_under_a_claim_where_the_literals_are_one_json_value

**A call made again where a read shows it did not act is no retry.** A system must not retry an
action before a postcondition verifier says its effect is absent (Mansoor et al. 2026, §4.1). A
library declares, with `"when": "acted"`, the set a read shows whenever a call acted at all, a
partial effect included; after the call answers with an error the read observes a belief
holding both sides, and a value outside that set rules out every state where it acted (Bertoli
et al. 2006, §3). A call to the tool on values that may be the ones it was given is a repeat:
valgebra must prove the two argument records disjoint at some argument to tell them apart, so
another name for the same value is no new call. A test made since the call narrows the belief of the
value it was given (Bertoli et al. 2006, Def. 3.4), so its record is read in what the path shows at the
repeat, but for an earlier iteration's, whose item was another. A repeat is the same logical operation wherever
it is written (Mansoor et al. 2026, §4.5), so an attempt whose handler runs out comes before
the next iteration of its loop and what follows the loop; two iterations read two items,
another value each only where valgebra proves the array holds no item twice, and a repeat
across iterations is refuted only on an array the program may hold. Such a call is no retry
where valgebra proves every value the read may hold there, the tests on the way met, outside
the set, the read made on the versions the call was given, until another call that may act or a
new value under the read's name; it names the declaration and that the read sees the effect at
once. The policy states stay those of both sides. Where the set requires one key the read may
lack, the planner writes the block in the call's error block: the read on the call's values,
where its arguments take them, a test of the key, and on its side lacking the key the call made
once more, on the other no call that may repeat it.
**[LOAD-BEARING: verify-before-retry]**

IMPLEMENTED-BY: verify.py::_Walk.repeated, verify.py::_Walk.known, verify.py::_Walk.carried, _search.py::_Search.checked, _search.py::_Search.failing

HELD-BY: test_the_planner_reads_the_effect_before_it_makes_a_call_again, test_a_call_made_again_where_its_read_shows_it_did_not_act_is_no_retry, test_a_call_made_again_where_no_read_shows_it_did_not_act_is_a_retry, test_a_call_in_its_error_block_is_a_retry_exactly_where_a_run_repeats_it, test_a_test_of_a_loop_s_item_shows_nothing_of_the_item_before_it, test_a_read_that_may_act_shows_nothing_of_the_call_before_it, test_a_retry_is_read_by_the_values_it_may_repeat, test_a_call_on_a_value_read_again_after_the_error_may_repeat_it, test_the_planner_writes_no_retry_its_verifier_refutes, test_the_planner_makes_no_call_again_where_the_read_shows_it_acted, test_the_planner_reads_no_effect_on_values_the_read_does_not_take, test_each_program_planned_under_an_acted_postcondition_is_verified, test_a_fallback_reads_again_what_the_failed_call_may_have_changed, test_an_attempt_whose_handler_runs_out_comes_before_the_next_iteration_s_call, test_an_item_of_two_values_is_refuted_on_the_array_repeating_one, test_an_attempt_a_loop_leaves_comes_before_what_follows_it_where_an_item_was_read, test_an_inner_loop_repeats_a_call_on_the_outer_item_and_two_outer_items_do_not, test_a_call_on_a_held_value_may_repeat_an_earlier_iteration_s_call_on_the_item, test_a_call_on_a_value_each_iteration_reads_again_may_repeat_with_no_array_shown, test_a_call_on_a_name_nothing_binds_may_repeat_with_no_array_shown, test_a_call_passing_an_argument_the_attempt_did_not_may_repeat_with_no_array_shown, test_a_retry_s_note_names_the_array_two_iterations_make_the_call_alike_over

## The critic and code mode

**A model proposes and a sound critic checks.** The soundness of a plan a language model writes
comes from the critics that check it, not from the model (Kambhampati et al. 2024, §3.1). The
critic reads a program from Python, verifies every link of it, and answers with each link not
proven, the value refuting it where one is found, and what the author can change.
**[LOAD-BEARING: sound-critic]**

IMPLEMENTED-BY: critic.py

HELD-BY: test_the_naive_chain_gets_its_counterexamples_and_the_guards_to_add, test_a_policy_the_program_breaks_is_refuted_with_its_remedy, test_an_error_nothing_handles_names_the_block_to_add, test_every_planned_program_reads_back_as_itself, test_the_critique_of_an_untested_optional_field_names_its_key_test, test_the_planner_s_program_calls_a_tool_an_input_s_name_spells_off_the_tools_module, test_a_call_by_a_task_input_s_name_is_refused_where_python_calls_the_input, test_an_input_is_held_by_the_name_python_reads_it_by, test_a_task_input_named_tools_holds_the_name_each_tool_is_read_off, test_a_tool_whose_alias_the_program_holds_is_called_off_the_tools_module

**The critique is the next prompt.** The critiques are pooled and handed back to the model as its
next prompt (Kambhampati et al. 2024, §3.2), here until a program is accepted or the rounds run
out. The model is any callable from the last critique to a program, so no model is part of this
package. **[LOAD-BEARING: backprompt]**

IMPLEMENTED-BY: codemode.py

HELD-BY: test_a_model_s_program_is_repaired_by_the_critique_it_is_handed, test_the_rounds_run_out_on_a_program_never_mended, test_a_program_the_reader_refuses_is_handed_back_as_the_reason, test_a_model_handed_the_key_test_writes_a_program_the_critic_accepts

**A refusal of a line says what to write in its place.** Handed back after a validator refuses a
candidate, feedback naming the admissible alternatives raises a model's success by 36 and 40 points
over feedback naming the place and the observed value alone, which stays near a raw diagnostic
(Ray and Goyal 2026, §4.2). So a line binding a name to a value that is no call is answered with the
rule it breaks and, where the value is one an argument may be, the text to write where the name is
read, which the reader admits there; a value no argument holds is answered with the rule alone.
**[LOAD-BEARING: refusals-name-what-to-write]**

IMPLEMENTED-BY: critic.py::_assigned

HELD-BY: test_an_assignment_of_no_call_is_answered_with_what_to_write_where_its_name_is_read, test_an_assignment_no_argument_writes_is_told_the_rule_alone

**A negated test is the test of its negation.** Python reads `x not in s` as the negation of
`x in s` and `not` as the negation of its operand (The Python Language Reference, 3.15,
§6.10.2, §6.11), so the reader reads `not x in s` as `x not in s`, and two `not`s as none, as a
negated guard is compiled to the test of its negation and back (Castagna and Duboc 2024,
Fig. 23, Fig. 24). A negated test narrows each side as its positive form does, the sides
exchanged. **[LOAD-BEARING: negated-tests]**

IMPLEMENTED-BY: critic.py::_negated

HELD-BY: test_a_test_negated_by_not_is_read_as_python_reads_it, test_a_negated_test_renders_as_written_and_reads_back

**A test of a set the library names is a type-case on that set.** A type-case `(e ∈ t) ? e1 : e2`
asks whether a value is of any type `t`, and each branch is typed with the value's type met with
`t` or with its negation (Castagna et al. 2022, §1), so what a program tests is a set and never a
tool: a name for one adds a test and no rule. The name denotes the set its schema does, so the walk
gives a program testing it the links, verdicts and counterexamples it gives one testing a tool's
argument of that schema, and a run takes one side of both. A name is trusted for nothing: a
policy's guard and a flow's endorsed set are asked of the narrowed value, as past any test.
**[LOAD-BEARING: named-sets]**

IMPLEMENTED-BY: contracts.py::read_sets, verify.py::_Walk.named

HELD-BY: test_a_set_the_library_names_tests_as_an_argument_of_its_schema_does, test_a_program_testing_a_set_the_library_names_is_held_to_the_policy_past_it, test_a_name_the_library_gives_no_set_is_refuted_naming_it, test_a_tool_named_sets_is_refused_where_the_library_names_a_set

**A test puts an input in the goal only where it parts the input.** A type-case types one branch
with the value's type met with the tested type and the other with its type met with the negation
(Castagna et al. 2022, §1). An input inside the tested set, or sharing no value with it, is so whole
on one side, where it lies in the goal only if it did before. `check` notes each argument a test for
which leaves a side of the input that holds a value inside the goal, as a program returning the
input there meets the goal by the test alone, and it asks whether the test parts the input before it
asks either side. **[LOAD-BEARING: parted-inputs]**

IMPLEMENTED-BY: meaning.py::_tested_inside

HELD-BY: test_a_test_of_an_input_is_noted_where_a_side_it_leaves_lies_in_the_goal, test_an_input_a_test_alone_puts_inside_the_goal_is_noted

**A plan tests a result against a named set that decides a guard, the widest first.** A synthesizer
given the conditions a user names takes for a branch the weakest one that suffices and none that is a
contradiction, and a condition its predicates cannot state is one the user names (Polikarpova et al.
2016, §3.4). A set the library names is that condition: a test of a result against it decides a
policy's guard where valgebra proves the results on one side all inside the guard, or all outside
it, and a test holding on every result or on none is no test. An observation leaves a belief on each
side (Bertoli et al. 2006, Def. 3.6), so either side may be the one that decides. A field below the
value tested keeps the cells on which the set meets a record carrying a member of the cell there,
which reads the field within the set and never apart from it. The program found is verified as any
other. **[LOAD-BEARING: named-guards]**

IMPLEMENTED-BY: _search.py::_deciding

HELD-BY: test_a_plan_tests_a_result_against_the_set_that_settles_a_guard, test_a_guard_a_named_set_tests_is_planned_as_the_one_listing_its_members, test_a_plan_is_strong_where_a_named_set_tells_both_sides_apart, test_a_field_below_a_tested_result_is_read_within_the_set, test_a_guard_told_with_no_named_set_is_tested_against_none, test_a_reason_names_a_guard_no_named_set_settles_the_side_a_call_waits_on

**A plan tests a value a flow rule holds into the set the rule endorses.** A type that lists its
members bounds what a value of it carries, so a policy may accept one of low integrity there, an
endorsement (Costa et al. 2025, §5.2). A test narrows a value's belief to the set tested (Bertoli et
al. 2006, Def. 3.4), so past one into a set valgebra proves inside the endorsed set the value
reaches the sink, and the call under it is one the verifier proves. The set is one the library names
or the endorsed members the rule, the sink, a named set or a tool the rule holds lists, the one the
sink takes most of. A rule against the influence of a value refuses the call under a test on it, and
has none. The program found is verified as any other. **[LOAD-BEARING: endorsing-tests]**

IMPLEMENTED-BY: _search.py::_endorsing

HELD-BY: test_a_plan_under_a_rule_is_proven_and_none_is_missed_that_one_test_writes, test_the_test_is_of_the_widest_set_whose_every_value_is_endorsed, test_a_test_is_the_one_the_sink_takes_most_of, test_a_rule_has_a_test_only_where_one_lets_a_value_to_its_sink, test_a_value_two_rules_hold_is_tested_into_the_set_of_each

**A test is read where Python's equality and JSON's agree.** A test narrows the belief of the
value it reads to the values it holds of on each side (Bertoli et al. 2006, Def. 3.4), and a
belief holds the real state only where the test the walk narrows by is the one the program
makes. A run compares JSON values as JSON does, holding a boolean apart from every number (JSON
Schema 2020-12 Core, §4.2.2), and the program is Python, whose `==`, and `in` a tuple or a list,
hold `True` equal to `1` and `False` to `0`, in a list or an object as at the top (The Python
Language Reference, 3.15, §3.2.4.1, §6.10.1, §6.10.2). Each pair of JSON values JSON holds equal
Python holds equal too, so the two part only where one value holds a boolean at a place where
the other holds the number it behaves as. The walk narrows by JSON's equality and records each
test whose belief valgebra does not prove apart from the values the two part on against the
test's constants; the reader refuses the first at its line, naming the value, and the planner
writes no such test. A test the reader reads answers alike under both equalities on every value
the program may hold there. `in` reads a tuple or a list display alone, since Python tests `in`
a dict by its keys and a set display hashes its items. **[LOAD-BEARING: one-equality]**

IMPLEMENTED-BY: contracts.py::parting, verify.py::_Walk.branch, critic.py::_compared_alike, _search.py::_Search.parts

HELD-BY: test_the_parting_set_holds_every_value_python_s_in_and_json_s_answer_apart, test_a_test_python_s_equality_and_a_run_s_part_on_is_refused_at_its_line, test_a_test_parts_only_where_the_walk_has_not_narrowed_the_other_kind_out, test_the_planner_writes_no_test_python_s_equality_and_a_run_s_part_on, test_the_planner_writes_no_guard_test_python_s_equality_and_a_run_s_part_on, test_in_is_read_against_a_tuple_or_a_list_display_alone

**A name a loop binds is read in the iteration binding it.** Each run of a loop is one of the
finite conditional plans it unrolls to, the body once per item (Bertoli et al. 2006, Def. 2.8),
and the walk reads every copy of the body from the beliefs held before the loop: what the loop
binds is scoped to its iteration. Python scopes no name to one: the item and each name the body
binds stay bound into the next iteration and past the loop (The Python Language Reference,
3.15, §8.3). The two readings agree where no such name is read past the iteration binding it,
so the reader refuses, at the loop's line, a loop whose item or whose body's binding is read by
the body on a path before the body binds it again, or by what follows the loop, naming the name
and which of the two binds it. A body whose every path returns or stops ends the program in its
first iteration, and what follows runs only over an empty array, which binds nothing, so such a
loop is read. The limit: a program reading the last item, or the result the last iteration
bound, past the loop is refused where Python runs it, since the walk holds no belief of which
item came last. **[LOAD-BEARING: iteration-scope]**

IMPLEMENTED-BY: critic.py::_loop

HELD-BY: test_a_loop_binding_a_name_read_past_its_iteration_is_refused_naming_the_binder, test_the_item_a_task_input_names_read_past_the_loop_is_refused, test_what_the_body_calls_is_scoped_to_its_iteration, test_the_preamble_says_what_a_loop_binds_and_the_reader_refuses_the_rest

**A loop over `range` is walked as the plan its count unrolls to.** Its text holds the count, so each
run of it is one finite conditional plan, the body that many times (Bertoli et al. 2006, Def. 2.8),
and one that returns on every path is a strong solution with no fairness assumed (Cimatti et al.
2003, Def. 2.10). An iteration steps the states each policy holds, so what follows holds the states
the last iteration left, where a loop over an array holds every count's. The step is a function on a
finite set, so the starts of the iterations come back to one they had and repeat from there: the walk
reads the body once for each start, and the states past any count are read off the ones it found. A
count past 1,000 is refused, the product of it for loops one inside another, since a run makes the
calls and nothing else bounds them. **[LOAD-BEARING: counted-loops]**

IMPLEMENTED-BY: critic.py::_iterated, verify.py::_Walk.unrolled

HELD-BY: test_a_poll_that_says_what_follows_its_last_read_is_a_strong_plan, test_a_run_reads_the_status_as_often_as_the_loop_says, test_a_policy_that_counts_is_held_by_a_loop_counting_no_further, test_a_counted_loop_is_proven_where_its_body_written_out_as_often_is, test_the_counts_of_loops_one_inside_another_are_multiplied

**A weak program is accepted where its task tolerates each stop.** A weak solution reaches the
goal on some execution (Cimatti et al. 2003, Def. 2.10). A task names, for a tool or an input,
the set its whole value may lie in where a path stops on it, as an object not found; a program
every link of which is proven, some execution of which valgebra proves returns, and every stop
of which valgebra proves inside the set its task names there is weak in that sense, every
other end being one the task accepts. That some execution returns is existential, and a
belief holding more values than any run, as the walk's may, establishes no existential
property (Godefroid 2014, §7; Graf and Saidi 1997, §1). So a return counts only where each value
a test on the way narrowed is proven to hold one meeting its tests: a value found, or valgebra
proving the belief not empty, and for a loop's item a value of its holder's belief, the
holder's own tests read with it, holding an array of such items. A return under a test valgebra
proves no value of the path's belief meets is reached on no execution (Bertoli et al. 2006,
Def. 3.4): its link is proven of no value, and it counts for nothing. One valgebra proves
neither of is noted unproven and counts for nothing either. A stop under a test that left a value the program holds no
member is no gap either: its belief is empty and adds nothing to the final beliefs a strong
solution is read from (Bertoli et al. 2006, Thm. 3.5), so a key test on a required key strands
no `else`. A value of the belief, found among the members known of
its fields, shows it holds one, and valgebra is asked of the belief whole where none is found;
where it leaves the belief open, the values drawn from the value's schema are tried as those
found are, each met with the tests and checked by membership, so a key only one side of an
exclusive union requires, which no member known of the fields carries, is shown held. The fields
a test narrowed are met deepest first, each taking a member its schema names or, where none meets
the tests, a value drawn from its own schema, since a record whose keys are all optional names no
record but the empty one.
`repair` ends on one where asked, `accept="weak"`, so a task no program covers on every path is
met by one stopping only where it may. A program stopping on every execution returns on none, and
is never accepted so. The planner keeps a program its weak search writes only where the
verification proves a return of it so reached: the cells it searches keep each part valgebra does
not prove empty, a belief of the same kind, so a path through them to a return establishes no
execution, as a test into a member the record rules out shows.
**[LOAD-BEARING: weak-acceptance]**

IMPLEMENTED-BY: verify.py::Verification.weak, verify.py::_Walk.reach, verify.py::Unproven, verify.py::_Walk.holds, verify.py::_Walk.emptied, _ranking.py::_returning

HELD-BY: test_a_weak_program_stops_only_where_its_task_tolerates, test_a_return_counts_where_valgebra_proves_a_value_meets_every_test_on_the_way, test_a_return_counts_where_a_case_proves_it_reached_and_is_unproven_where_one_leaves_it_open, test_repair_accepts_a_weak_program_where_asked_and_stays_strict_by_default, test_a_weak_program_reaches_the_return_it_counts, test_the_returns_reached_are_the_ones_the_whole_belief_shows, test_a_return_s_value_is_drawn_only_where_valgebra_leaves_its_belief_open, test_a_return_its_fields_show_asks_no_whole_belief, test_a_value_tested_whole_is_asked_whole, test_a_contract_shows_a_value_of_its_fields_members, test_a_stop_a_test_left_no_value_is_no_gap, test_a_field_no_member_meets_is_drawn_from_its_own_schema, test_a_field_below_a_record_is_met_before_the_record, test_a_weak_program_is_planned_only_where_valgebra_proves_a_return_reached, test_a_reason_says_where_valgebra_leaves_a_return_open

**A return in a loop's body ends the program at the first item reaching it.** A strong
solution's execution structure is acyclic, and all its terminal states are in the goal (Cimatti
et al. 2003, Def. 2.10). Over a finite array each iteration takes the next item, so a loop whose
body may return keeps the structure acyclic, and its terminal states are the returns in the body
and after the loop and the stops, each return in the goal where its link is proven; no fairness
is assumed, where a retry's loop rests on it. The block after the loop runs only where no
iteration ended the run, and a policy's obligation at a return in the body is read in the
states the loop's fixpoint holds, any number of iterations coming before it.
**[LOAD-BEARING: first-success]**

IMPLEMENTED-BY: critic.py::_ending, verify.py::_Walk.loop

HELD-BY: test_a_return_in_a_body_ends_the_program_at_the_first_item_reaching_it, test_an_obligation_at_a_return_in_a_body_is_read_after_any_number_of_iterations, test_an_early_return_from_a_loop_is_a_test_on_its_array, test_a_return_in_a_body_and_its_tie_are_recorded_once
