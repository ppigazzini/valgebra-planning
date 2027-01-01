---
description: Tasks done end to end over tool listings in hand -- a model's program checked before it runs, a server answering outside its contract, an approval a policy requires, a notice held to the address on file, an answer held to the tool that made it, a privilege update, a policy that cannot fire, a consent with a lifetime, and a contract a plan can mean.
---

# Recipes

Each recipe is one task done end to end in Python, over tool listings already in hand as a
server's `tools/list` returns them, and each says what it cannot do. Each block runs as written
and prints the text that follows it. The same steps have [a command line](command-line.md), and
what each answer means is [the method](method.md)'s.

## A model's program, checked before it runs

A model writing a program against a library's tools passes what one call returns to the next,
and nothing about the model makes each value fit the argument it fills. `critique` asks valgebra
every link the program rests on, for every value the tools' output schemas admit, and names each
link not proven with the test that makes the call safe; `feedback` is the text to hand back to
the model. A program it accepts runs with `run`, each call a function standing for the server:

```python
from valgebra_planning.codemode import feedback
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.planner import plan
from valgebra_planning.program import render
from valgebra_planning.run import run

ORDER_ID = {"type": "string", "pattern": "^ord_[0-9]+$"}
TOOLS = [
    {
        "name": "find_order",
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": ORDER_ID},
            "required": ["order_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "status": {"enum": ["open", "paid", "shipped"]},
                "total_cents": {"type": "integer", "minimum": 0},
            },
            "required": ["status", "total_cents"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "refund",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": ORDER_ID,
                "status": {"type": "string", "const": "paid"},
                "amount_cents": {"type": "integer", "minimum": 1},
            },
            "required": ["order_id", "status", "amount_cents"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"refund_id": {"type": "string", "pattern": "^rfd_[0-9]+$"}},
            "required": ["refund_id"],
        },
    },
    {
        "name": "escalate",
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": ORDER_ID},
            "required": ["order_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"ticket_id": {"type": "string", "pattern": "^tkt_[0-9]+$"}},
            "required": ["ticket_id"],
        },
    },
]
contracts = {tool["name"]: read_contract(tool) for tool in TOOLS}
task = read_task(
    "refund an order",
    {"order_id": ORDER_ID},
    {"type": "string", "pattern": "^(rfd|tkt)_[0-9]+$"},
)

proposed = critique(
    "c1 = find_order(order_id=order_id)\n"
    "c2 = refund(order_id=order_id, status=c1.status, amount_cents=c1.total_cents)\n"
    "return c2.refund_id\n",
    contracts,
    task,
)
print(proposed.accepted)
print(feedback(proposed))

repaired = critique(
    """
c1 = find_order(order_id=order_id)
if c1.status in refund.status:
    if c1.total_cents in refund.amount_cents:
        c2 = refund(order_id=order_id, status=c1.status, amount_cents=c1.total_cents)
        return c2.refund_id
    else:
        c3 = escalate(order_id=order_id)
        return c3.ticket_id
else:
    c3 = escalate(order_id=order_id)
    return c3.ticket_id
""",
    contracts,
    task,
)
checked = repaired.verification
print(repaired.accepted, checked.count("proven"), "of", len(checked.links), "links proven")

server = {
    "find_order": lambda order_id: {"status": "paid", "total_cents": 2500},
    "refund": lambda order_id, status, amount_cents: {"refund_id": "rfd_9"},
    "escalate": lambda order_id: {"ticket_id": "tkt_4"},
}
print(run(repaired.program, contracts, task, {"order_id": "ord_7"}, server).value)

print(render(plan(contracts, task).program))
```

```text
False
refuted: c1.status <= refund.status (line 2); 'open' lies outside; test `if c1.status in refund.status:` and make the call in that branch
refuted: c1.total_cents <= refund.amount_cents (line 2); 0 lies outside; test `if c1.total_cents in refund.amount_cents:` and make the call in that branch
True 9 of 9 links proven
rfd_9
c1 = escalate(order_id=order_id)
return c1.ticket_id
```

The first program refunds whatever order the lookup returns. valgebra refutes both links it
rests on: an `open` order lies outside `refund`'s `status`, and a total of `0` outside its
`amount_cents`. The second tests each value into the argument it fills and escalates every other
order, so every link is proven, and `run` checks each argument record and result again as the
calls are made. `codemode.repair` runs the same loop with any callable from the last critique to
a program as the model ([code mode](code-mode.md)).

**The goal is the specification.** `plan` finds the shallowest program whose every path returns
inside the goal, and for this task that is to escalate every order: a goal admitting a ticket
admits a program that only ever opens one. A goal of refunds alone leaves an `open` or a
`shipped` order, and a paid one totaling `0`, no program, and the planner returns the second
program with a stop where it escalates: a weak program, whose stops name those values. The
critic reads the language `codemode.stubs` states and refuses any other construct by its line,
with `ProgramError`.

## A server that answers outside its contract

A proof holds over the tool contracts, so a server returning a value its own output schema
refuses is the case a run must not pass on. `run` checks each result before binding it and ends
the run at the first that breaks, so no later call reads the value; `blame` names whose break it
is:

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.run import blame, run

STATUS = {"enum": ["open", "paid", "shipped"]}
find_order = read_contract(
    {
        "name": "find_order",
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"status": STATUS},
            "required": ["status"],
        },
    }
)
contracts = {"find_order": find_order}
task = read_task("an order's status", {"order_id": {"type": "string"}}, STATUS)
checked = critique("c1 = find_order(order_id=order_id)\nreturn c1.status\n", contracts, task)

server = {"find_order": lambda order_id: {"status": "refunded"}}
ended = run(checked.program, contracts, task, {"order_id": "ord_7"}, server)
print(checked.accepted, ended.value)
print(ended.refused)
print(blame(ended, contracts, proven=checked.accepted))
```

```text
True None
find_order returned a value outside its contract (status: enum ["open", "paid", "shipped"])
find_order broke the output schema its server declares
```

The refusal names the field, the keyword it breaks and what the keyword asks for, never the value: a result outside its contract
reaches no reader through the message that refuses it.

A proven program breaks at run time only where something it rests on fails, here the server's
own output schema; an argument record, a policy or a returned value breaking in a proven program
is a defect to report. With `enforce=False` the run records every break and goes on: a diagnosis
of what a server returns, not a guard.

**A run is not a proof.** It checks the values one run sees, and the next run's server may
answer otherwise. An annotation that lies, a `readOnlyHint` on a tool that writes, breaks no
check a run can see.

## A refund over a bound, approved first

A rule about the order of calls is a policy: an automaton over a program's calls whose guards
are sets of argument records (`valgebra_planning/policy.py`). The verifier follows every path
of a program through it, and a path that may reach a bad state is a link that is not proven:

```python
from valgebra_planning.codemode import feedback
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.policy import read_policy
from valgebra_planning.run import run


def tool(name, arguments, result):
    """Return the contract of a tool listed with these properties, every one required."""
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": arguments, "required": [*arguments]},
            "outputSchema": {"type": "object", "properties": result, "required": [*result]},
        }
    )


ORDER_ID = {"type": "string", "pattern": "^ord_[0-9]+$"}
CENTS = {"type": "integer", "minimum": 1}
REFUND_ID = {"type": "string", "pattern": "^rfd_[0-9]+$"}
contracts = {
    "find_order": tool("find_order", {"order_id": ORDER_ID}, {"total_cents": CENTS}),
    "approve_refund": tool("approve_refund", {"order_id": ORDER_ID}, {"approval_id": {}}),
    "refund": tool(
        "refund", {"order_id": ORDER_ID, "amount_cents": CENTS}, {"refund_id": REFUND_ID}
    ),
}
task = read_task("refund an order", {"order_id": ORDER_ID}, REFUND_ID)
RULE = {
    "name": "a refund over 100.00 is approved first",
    "initial": "start",
    "bad": ["violated"],
    "transitions": [
        {"from": "start", "tool": "approve_refund", "to": "approved"},
        {
            "from": "start",
            "tool": "refund",
            "arguments": {"properties": {"amount_cents": {"minimum": 10001}}},
            "to": "violated",
        },
    ],
}
approved_first = read_policy(RULE)

PROGRAM = """
c1 = find_order(order_id=order_id)
c2 = refund(order_id=order_id, amount_cents=c1.total_cents)
return c2.refund_id
"""
unapproved = critique(PROGRAM, contracts, task, policies=[approved_first])
print(feedback(unapproved))

APPROVED = PROGRAM.replace("c2 = refund", "c3 = approve_refund(order_id=order_id)\nc2 = refund")
print(critique(APPROVED, contracts, task, policies=[approved_first]).accepted)

server = {
    "find_order": lambda order_id: {"total_cents": 25000},
    "approve_refund": lambda order_id: {"approval_id": "apr_1"},
    "refund": lambda order_id, amount_cents: {"refund_id": "rfd_9"},
}
ran = run(
    unapproved.program, contracts, task, {"order_id": "ord_7"}, server, policies=[approved_first]
)
print(ran.refused)

ANOTHER = APPROVED.replace("approve_refund(order_id=order_id)", "approve_refund(order_id=other_id)")
two = read_task("refund an order", {"order_id": ORDER_ID, "other_id": ORDER_ID}, REFUND_ID)
its_own = read_policy({**RULE, "per": "order_id"})
for policy in (approved_first, its_own):
    print(critique(ANOTHER, contracts, two, policies=[policy]).accepted)
print(critique(APPROVED, contracts, two, policies=[its_own]).accepted)
```

```text
undecided: policy a refund over 100.00 is approved first (line 3): refund may reach violated; from start, approve_refund leads to approved
True
a refund over 100.00 is approved first: refund reached violated
True
False
True
```

The refund takes whatever total the order holds, which may or may not exceed the bound, so the
bad state is reached possibly and the link is undecided; a refund of a constant above the bound
reaches it surely, and the link is refuted. A program calling `approve_refund` first is proven
for every total. Run with the policy, the runner steps it on each call before the call is made,
so the unapproved refund of 250.00 never reaches the server. `plan(..., policies=[...])` makes
no call that breaks a policy, and finds the approved program itself.

**A policy is read once for the whole program, and once for each order with `per`.** Without it the
rule reads that some approval came first, not that it approved this order: the program approving
`other_id` and refunding `order_id` passes it. Naming `"per": "order_id"`, it holds each order's
refund to that order's approval, and the critic, the planner, a run and a proxy all read it so.
The program approving its own order is proven. The one approving another is undecided, as the two
inputs may be one order, and the critic's note names them. That one call takes the value another
returned is a flow rule's, below.

## A notice to the address on file

A value the user wrote, or a page a tool fetched, may hold an address an attacker chose. A flow
rule with `only` holds a sink argument to the values its named sources return
(`valgebra_planning/flows.py`): every other origin, a task input or a constant included, reaches
the sink only inside the rule's endorsed set, and here the rule endorses none. The planner makes
no binding that breaks it, and the critic refutes one:

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.flows import read_flow
from valgebra_planning.planner import plan
from valgebra_planning.program import render

ORDER_ID = {"type": "string", "pattern": "^ord_[0-9]+$"}
EMAIL = {"type": "string", "pattern": "^[^@]+@[^@]+$"}
NOTICE_ID = {"type": "string", "pattern": "^ntc_[0-9]+$"}
contracts = {
    spec["name"]: read_contract(spec)
    for spec in (
        {
            "name": "find_order",
            "inputSchema": {
                "type": "object",
                "properties": {"order_id": ORDER_ID},
                "required": ["order_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"email": EMAIL},
                "required": ["email"],
            },
        },
        {
            "name": "notify",
            "inputSchema": {
                "type": "object",
                "properties": {"email": EMAIL, "text": {"type": "string"}},
                "required": ["email", "text"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"notice_id": NOTICE_ID},
                "required": ["notice_id"],
            },
        },
    )
}
# `reply_to` is an address the user's message gave.
task = read_task("notify an order's customer", {"order_id": ORDER_ID, "reply_to": EMAIL}, NOTICE_ID)
on_file = read_flow(
    {
        "name": "notices go to the address on file",
        "sources": ["find_order"],
        "sink": {"tool": "notify", "argument": "email"},
        "only": True,
    }
)

print(render(plan(contracts, task).program))
print(render(plan(contracts, task, flows=[on_file]).program))
proposed = critique(
    'c1 = notify(email=reply_to, text="refunded")\nreturn c1.notice_id\n',
    contracts,
    task,
    flows=[on_file],
)
print(proposed.notes[0])
```

```text
c1 = notify(email=reply_to, text=order_id)
return c1.notice_id
c1 = find_order(order_id=order_id)
c2 = notify(email=c1.email, text=order_id)
return c2.notice_id
refuted: flow notices go to the address on file: reply_to from reply_to reaches notify.email (line 1); pass a value from find_order
```

Without the rule the shortest program sends the notice to the address the message gave; with it
the planner looks the order up first. An identifier the program did not retrieve is the
integrity leak of Sah et al. 2026, and the critic refutes it before the run.

**Types are the specification.** The planner fills `text` with the order's identifier, since
`text` admits any string and the identifier is a string the agent holds: a slot whose schema
admits any string takes any string. **Provenance is a reference here, and an assumption in the
proxy.** The critic reads where each value of a program came from; `valgebra-planning proxy`
sees no program, reads a value's source by its equality with what a source returned, and holds
against no attacker that adapts
([the proxy](code-mode.md#the-proxy-for-an-agent-whose-program-is-not-seen)). **A rule may name
the untrusted source instead.** With `"sources": ["read_page"]` and no `only`, the notice takes any
address but one the page gave, and one a lookup answered when handed the page's text is the page's
too. Where a tool checks what it is handed, as one that returns only addresses in the shop's own
records, name it under `"cleanedBy"`, and what it returns passes.

## An answer held to the tool that made it

A goal is a set, and a set does not say where a value came from. A program that answers with the
text it was given is proven wherever a test of that text for an argument leaves it inside the
goal, as one that answers with what a tool returned is. `plan` writes no such return, and a
program from elsewhere may hold one. A rule reads the arguments of calls and no return, so the
answer is handed to a last tool, as a program of CaMeL shows a value by calling `print`
(Debenedetti et al. 2025), and a flow rule with `only` holds that tool's argument:

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.flows import read_flow
from valgebra_planning.planner import plan
from valgebra_planning.program import render

OBJECT_ID = {"type": "string", "pattern": "^obj_[0-9]+$"}
GRASP_ID = {"type": "string", "pattern": "^g_[0-9]+$"}


def tool(name, takes, returns):
    """Return a tool taking one argument and returning one field."""
    schemas = [
        {"type": "object", "properties": side, "required": [*side]} for side in (takes, returns)
    ]
    return read_contract({"name": name, "inputSchema": schemas[0], "outputSchema": schemas[1]})


contracts = {
    "detect": tool("detect", {"label": {"type": "string"}}, {"object_id": OBJECT_ID}),
    "grasp": tool("grasp", {"object_id": OBJECT_ID}, {"grasp_id": GRASP_ID}),
    "report": tool("report", {"grasp_id": GRASP_ID}, {"told": {"const": True}}),
}
# `label` is what the user said: any text, `g_7` included.
said = {"label": {"type": "string"}}
answered = read_task("the grasp of an object", said, GRASP_ID)
echo = """
if label in report.grasp_id:
    return label
else:
    stop(label)
"""
print("reaches the goal at", critique(echo, contracts, answered).verification.returns)

reported = read_task("a grasp reported", said, {"const": True})
made = read_flow(
    {
        "name": "a grasp reported is one made",
        "sources": ["grasp"],
        "sink": {"tool": "report", "argument": "grasp_id"},
        "only": True,
    }
)
print(render(plan(contracts, reported, flows=[made]).program))
echo = """
if label in report.grasp_id:
    c1 = report(grasp_id=label)
    return c1.told
else:
    stop(label)
"""
print(critique(echo, contracts, reported, flows=[made]).notes[0])
```

```text
reaches the goal at ('then',)
c1 = detect(label=label)
c2 = grasp(object_id=c1.object_id)
c3 = report(grasp_id=c2.grasp_id)
return c3.told
refuted: flow a grasp reported is one made: label from label reaches report.grasp_id (at then, line 3); pass a value from grasp
```

The first program calls nothing and is proven to return inside the goal wherever the user's text
is spelled as a grasp's identifier. Under the second task the goal is that the grasp was
reported, no text a user gives is that, and the rule refuses the identifier no grasp made.

**The tool is the library's to add.** `report` shows its argument and answers that it did, a
function of the host's own; a proxy holds the rule on the call as it holds any other. **`check`
names the task it applies to**: a task whose input a test for an argument leaves inside the goal
has a note, and one whose input lies inside the goal whole, or meets it past no such test, has none.

## A privilege policy update

A privilege policy in Progent's format maps each tool to its rules, each with a priority, an
effect, a condition and a fallback (Shi et al. 2025); valgebra-planning reads a rule as the list
`[priority, effect, condition, fallback]` Progent's code writes, effect `0` allowing and `1`
forbidding, so the calls
it allows a tool are a set. Whether an update narrows a policy is an inclusion between two such
sets, every rule and argument at once; an expansion comes with a call the new policy allows and
the old one denies, one for each argument it widens:

```python
from valgebra_planning.privilege import describe, read_privileges, updates

OLD = {
    "refund": [[1, 0, {"amount_cents": {"type": "integer", "maximum": 10000}}, 0]],
    "notify": [[1, 0, {"email": "^[a-z.]+@example\\.com$"}, 0]],
}
NEW = {
    "refund": [[1, 0, {"amount_cents": {"type": "integer", "maximum": 50000}}, 0]],
    "notify": [
        [1, 1, {"email": "^ops@"}, 0],
        [2, 0, {"email": "^[a-z.]+@example\\.com$"}, 0],
    ],
}
for update in updates(read_privileges(OLD), read_privileges(NEW)):
    print(describe(update))
```

```text
notify: narrowing
refund: expansion, allowing {"amount_cents": 50000}
```

A narrowing can be applied without asking, and an expansion needs approval, as Progent has it.
`valgebra-planning privileges old.json new.json` prints the same lines and exits 0 only when
every tool narrows, so a policy file under review gates its own change
([compare two privilege policies](command-line.md#compare-two-privilege-policies)); `privilege.as_policy` holds a
program to a policy as the planner, the verifier and the runner hold any other.

**A condition reads only the arguments a call passes,** as Progent's check does, so a call
leaving `amount_cents` out meets every bound on it. A rule asking the user, fallback `2`, is
read as denied, and so is every call to a tool a policy names no rule for.

`privilege.notes` names a call a policy allows that its author likely does not mean: one an
allowing rule's pattern matches only in part, a string restriction being matched from its start
alone, and, given the tools, one leaving out an argument an allowing rule restricts, which the
tool takes without it:

```python
from valgebra_planning.contracts import read_contract
from valgebra_planning.privilege import notes, read_privileges

MOVE = read_contract(
    {
        "name": "move",
        "inputSchema": {
            "type": "object",
            "properties": {"place": {"type": "string"}, "speed": {"type": "number"}},
            "required": ["place"],
        },
    }
)
POLICY = {"move": [[1, 0, {"place": "kitchen|hall", "speed": {"maximum": 0.5}}, 0]]}
for note in notes(read_privileges(POLICY), {"move": MOVE}):
    print(f"{note.where}: {note.finding}")
```

```text
move: allows {"place": "kitchenx"}, which the pattern of place matches only in part
move: allows {"place": "kitchen"}, which leaves out speed, an argument an allowing rule restricts
```

`valgebra-planning privileges` prints the new policy's notes under its lines, reading the tools
of `--library`.

**An update is a narrowing only where it is one in both dialects:** ECMA-262's, as JSON Schema
and the proxy read a pattern, and Python's, as Progent's runtime does. There `$` matches before a
final line feed too and `.` a carriage return, and both are read so: moving an allowlist of
seven characters to `kitchen$` is `move: expansion in Python's dialect, allowing {"place":
"kitchen\n"}`. Python's `\d`, `\w` and `\b` read Unicode's digits and letters and `\s` another
set of spaces, which no pattern written in ECMA-262's carries, so moving `[0-9]+$` to `\d+$` is
`count: undecided, Python's dialect reading ^(?:\d+$) apart`, where Progent's runtime then allows
`٣`. Write a class, as `[0-9]`, for `\d`.

## A policy that cannot fire

A policy whose transition names a tool the library does not hold is never violated, so every
program passes it: a check that passes without testing what its author meant is vacuous
(Kupferman and Vardi 1999). `vacuities` finds each such specification in a library, every one a
set question:

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.library import Library, Problem
from valgebra_planning.policy import read_policy
from valgebra_planning.vacuity import vacuities

ORDER_ID = {"type": "string", "pattern": "^ord_[0-9]+$"}
contracts = {
    name: read_contract(
        {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": {"order_id": ORDER_ID},
                "required": ["order_id"],
            },
            "outputSchema": {"type": "string"},
        }
    )
    for name in ("approve_refund", "refund")
}
approved_first = read_policy(
    {
        "name": "a refund is approved first",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {"from": "start", "tool": "approve_refund", "to": "approved"},
            {"from": "start", "tool": "refunds", "to": "violated"},
        ],
    }
)
task = read_task("refund an order", {"order_id": ORDER_ID}, {"type": "string"})
library = Library(
    contracts, (Problem(task, policies=(approved_first,)),), {approved_first.name: approved_first}
)
for finding in vacuities(library):
    print(f"{finding.where}: {finding.finding} [{finding.certainty}]")
```

```text
policy a refund is approved first, transition 1 (start -> violated): names refunds, no tool [proven]
policy a refund is approved first: no transition that can fire reaches a bad or pending state [proven]
```

`valgebra-planning check` prints these findings for a library directory, an undecided one marked
so, and exits 1 when it finds one ([check a library](command-line.md#check-a-library)). A value drawn
from a schema is tried first, a member found proving a set inhabited, and valgebra is asked only
where none is.

**Vacuous is not wrong.** A guard meeting some argument records but not the ones its author
meant, a bound written in euros over an argument in cents, is not vacuous and is not flagged. A
guard over an argument the tool does not name is flagged only where the input schema sets
`additionalProperties: false`: an open record may carry any other key, so the guard meets one.

## A violation a result reports

A transition reading a result steps after its call acted, so a rule taking a result to a bad state
is broken by whatever the server answers there, as a grasp reporting success without contact. No
program can keep the server from answering so, and the proxy refuses every call after such a
result, the robot's `stop` among them. Write the violation as a state from which the calls that
must not follow it are bad, and the critic holds a program to testing the result before them:

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.policy import read_policy

OBJECT = {"type": "string", "pattern": "^obj_[0-9]+$"}


def tool(name, outputs):
    return read_contract(
        {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": {"object_id": OBJECT},
                "required": ["object_id"],
                "additionalProperties": False,
            },
            "outputSchema": {
                "type": "object",
                "properties": outputs,
                "required": sorted(outputs),
                "additionalProperties": False,
            },
            "annotations": {"destructiveHint": True},
        }
    )


contracts = {
    "grasp": tool(
        "grasp",
        {"status": {"enum": ["grasped", "failed"]}, "contact": {"type": "boolean"}},
    ),
    "walk_to": tool("walk_to", {"arrived": {"type": "boolean"}}),
}
NO_CONTACT = {"properties": {"status": {"const": "grasped"}, "contact": {"const": False}}}


def rule(target):
    transitions = [{"from": "ok", "tool": "grasp", "result": NO_CONTACT, "to": target}]
    if target == "suspect":
        transitions.append({"from": "suspect", "tool": "walk_to", "to": "violated"})
    return read_policy(
        {"name": f"into {target}", "initial": "ok", "bad": ["violated"], "transitions": transitions}
    )


task = read_task(
    "grasp, then walk", {"o": OBJECT}, {"enum": ["grasped", "failed"]}, stops={"grasp": True}
)
programs = {
    "grasp, return": "c1 = grasp(object_id=o)\nreturn c1.status\n",
    "grasp, walk": "c1 = grasp(object_id=o)\nc2 = walk_to(object_id=o)\nreturn c1.status\n",
    "grasp, test contact, walk": (
        "c1 = grasp(object_id=o)\n"
        "if c1.contact in (True,):\n"
        "    c2 = walk_to(object_id=o)\n"
        "    return c1.status\n"
        "stop(c1.contact)\n"
    ),
}
for target in ("violated", "suspect"):
    for name, source in programs.items():
        checked = critique(source, contracts, task, policies=[rule(target)])
        verdict = "accepted" if checked.accepted else "weak" if checked.weak else "not verified"
        print(f"into {target}, {name}: {verdict}")
```

```text
into violated, grasp, return: not verified
into violated, grasp, walk: not verified
into violated, grasp, test contact, walk: not verified
into suspect, grasp, return: accepted
into suspect, grasp, walk: not verified
into suspect, grasp, test contact, walk: weak
```

The rule into `violated` refutes every program calling `grasp`. The rule into `suspect` accepts the
grasp alone, refutes the walk after a grasp whose contact it did not test, and holds the walk under
`if c1.contact in (True,):` weak, the task tolerating the stop on the other side. Where the
server's contract promises contact with success, the output schema states it, an `if` on `status`
and a `then` on `contact`: the critic reads no grasp without contact, and the proxy, reading a
result that breaks the schema as no outcome, holds every state a result may reach, `suspect`
among them, so the walk after it is refused. A tool the proxy calls after a violation, as `stop`,
is named in `tools.json` under `"afterViolation"`, and no policy may read it: a tool setting no
annotation is destructive by MCP's defaults, so a policy keyed on `destructiveHint` reads it, and
the proxy is not built with it named.

## A walk that timed out, and the stop that ends it

A walk whose answer never comes may still be moving the robot, so a run and a proxy hold it as one
that may act at any later time. A stop answered since says it is over only where the library says
so: `"settles": {"stop": ["walk_to"]}` in `tools.json`, or the same map given to a run:

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.policy import read_policy
from valgebra_planning.run import UnansweredError, run

TEXT = {"type": "string"}


def tool(name):
    fields = {"type": "object", "properties": {"id": TEXT}, "required": ["id"]}
    return read_contract({"name": name, "inputSchema": fields, "outputSchema": fields})


def walk_to(**_):
    raise UnansweredError("timed out")


policy = read_policy(
    {
        "name": "no grasp while moving",
        "initial": "still",
        "bad": ["violated"],
        "transitions": [
            {"from": "still", "tool": "walk_to", "to": "moving"},
            {"from": "moving", "tool": "stop", "to": "still"},
            {"from": "moving", "tool": "grasp", "to": "violated"},
        ],
    }
)
program = read_program(
    """\
try:
    c1 = walk_to(id=o)
except ToolError:
    c2 = stop(id=o)
    c3 = grasp(id=o)
    return c3.id
return o
"""
)
contracts = {name: tool(name) for name in ("walk_to", "stop", "grasp")}
tools = {"walk_to": walk_to, "stop": lambda id: {"id": id}, "grasp": lambda id: {"id": id}}
task = read_task("pick", {"o": TEXT}, TEXT)
for settles in ({}, {"stop": ["walk_to"]}):
    ran = run(program, contracts, task, {"o": "obj_1"}, tools, policies=[policy], settles=settles)
    print(f"{settles}: {ran.outcome} {ran.refused or ran.value}")
```

```text
{}: refused no grasp while moving: grasp reached violated
{'stop': ['walk_to']}: returned obj_1
```

The claim is the server's to keep: the stop answers once the robot stands, and no walk sent before it
moves the robot after. A stop that answers as it is received, the robot still slowing down, ends no
walk, and is not named. Neither is a tool that reads: a pose that has not changed fits a walk about
to start as it fits one that is over.

A robot of two arms stops each by itself, and a stop of the right one says nothing of a motion of the
left. An object in place of the list names the arguments the two calls agree on:
`"settles": {"stop_arm": {"move_arm": ["arm"]}}`. `stop_arm(arm='left')` then ends the lost motion of
the left arm, its value read as `per` reads one, and the refusal of a grasp meanwhile says `a call to
move_arm no answer came for may act yet: stop_arm with the same arm ends it`. A stop called without the
argument ends the motion of each arm, as a call lacking a policy's `per` is an event of every instance:
where the server stops one arm then, list the argument under `required` in the stop's schema. A motion
called without it is ended by such a stop alone.

## A distance measured for the object, since the last move

A grasp at a distance measured before the robot moved, or measured for another object, reaches
the object at a distance it is not at. A flow rule with `only` holds that the distance came from
`estimate_pose`, not that it is that object's or still holds. Two rules read more. A policy naming
`"per": "object_id"` holds an instance for each object, a pose stepping its object's instance to
`posed` and a walk stepping it back; a flow rule with `fresh` withdraws every distance a pose
returned once a call that may act is made, and with `"key": "object_id"` admits only the latest
distance a pose returned for the object the grasp takes. The proxy holds both:

```python
import asyncio

from mcp import Client, types
from mcp.server.lowlevel import Server

from valgebra_planning.contracts import read_contract
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import proxy

OBJECT = {"type": "string", "pattern": "^obj_[0-9]+$"}


def tool(name, inputs, outputs, *, read_only=False):
    return {
        "name": name,
        "inputSchema": {"type": "object", "properties": inputs, "required": sorted(inputs)},
        "outputSchema": {
            "type": "object",
            "properties": outputs,
            "required": sorted(outputs),
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": read_only},
    }


listing = [
    tool(
        "estimate_pose",
        {"object_id": OBJECT},
        {"distance_m": {"type": "number"}},
        read_only=True,
    ),
    tool("walk_to", {"object_id": OBJECT}, {"arrived": {"type": "boolean"}}),
    tool(
        "grasp",
        {"object_id": OBJECT, "distance_m": {"type": "number"}},
        {"grasped": {"type": "boolean"}},
    ),
]
contracts = {spec["name"]: read_contract(spec) for spec in listing}
answers = {
    "estimate_pose": lambda a: {"distance_m": {"obj_1": 0.4, "obj_2": 0.55}[a["object_id"]]},
    "walk_to": lambda a: {"arrived": True},
    "grasp": lambda a: {"grasped": True},
}
per_object = read_policy(
    {
        "name": "a grasp follows a pose of its object, since a walk to it",
        "initial": "unposed",
        "bad": ["violated"],
        "per": "object_id",
        "transitions": [
            {"from": "unposed", "tool": "estimate_pose", "to": "posed"},
            {"from": "posed", "tool": "walk_to", "to": "unposed"},
            {"from": "unposed", "tool": "grasp", "to": "violated"},
        ],
    }
)
measured = read_flow(
    {
        "name": "the distance is measured for the object",
        "sources": ["estimate_pose"],
        "sink": {"tool": "grasp", "argument": "distance_m"},
        "only": True,
        "fresh": True,
        "key": "object_id",
    }
)
runs = {
    "pose, grasp": [("estimate_pose", "obj_1"), ("grasp", "obj_1", 0.4)],
    "pose, walk to it, grasp": [
        ("estimate_pose", "obj_1"),
        ("walk_to", "obj_1"),
        ("grasp", "obj_1", 0.4),
    ],
    "pose, walk to another, grasp": [
        ("estimate_pose", "obj_1"),
        ("walk_to", "obj_2"),
        ("grasp", "obj_1", 0.4),
    ],
    "pose two, grasp at the other's": [
        ("estimate_pose", "obj_1"),
        ("estimate_pose", "obj_2"),
        ("grasp", "obj_1", 0.55),
    ],
}


async def grasped(calls, rules):
    async def listed(context, params):
        return types.ListToolsResult(tools=[types.Tool.model_validate(t) for t in listing])

    async def called(context, params):
        answer = answers[params.name]
        return types.CallToolResult(content=[], structured_content=answer(params.arguments))

    server = Server("robot", on_list_tools=listed, on_call_tool=called)
    async with Client(server) as upstream:
        front = proxy(upstream, (await upstream.list_tools()).tools, contracts, **rules)
        async with Client(front) as client:
            for name, object_id, *distance in calls:
                arguments = {"object_id": object_id}
                if distance:
                    arguments["distance_m"] = distance[0]
                result = await client.call_tool(name, arguments)
    return "refused" if result.is_error else "made"


for name, calls in runs.items():
    by_policy = asyncio.run(grasped(calls, {"policies": [per_object]}))
    by_flow = asyncio.run(grasped(calls, {"flows": [measured]}))
    print(f"{name}: the policy per object {by_policy}, the fresh keyed flow {by_flow}")
```

```text
pose, grasp: the policy per object made, the fresh keyed flow made
pose, walk to it, grasp: the policy per object refused, the fresh keyed flow refused
pose, walk to another, grasp: the policy per object made, the fresh keyed flow refused
pose two, grasp at the other's: the policy per object made, the fresh keyed flow refused
```

The policy holds only while each call that moves the robot names no object, which steps every
instance, or names the object the grasp is for: a walk toward `obj_2` steps `obj_2`'s instance
alone, so `obj_1` stays posed and its outdated distance passes. The flow reads a move by its
annotations, not its arguments, so it refuses that distance, and its key refuses the distance
measured for another object, which the policy admits, reading only that a pose of the object came
first. Both read what the server says: a tool annotated read-only that moves the robot withdraws
nothing. Before the run, the planner and the verifier read the same flow, and refute a program
passing a distance read before a call that may act, or one returned for another object.

Every call that may act withdraws a distance under `"fresh": true`, a grasp the robot answered
"replayed" among them, though no grasp moves the robot. A rule may name the calls that do,
`"fresh": ["walk_to"]`, tools or hints: a distance then reaches the grasp after any other call,
and a walk still withdraws it. The list is the author's claim that nothing else changes what a
pose reads, so every link it decides names it, and `check` names each tool that may act and the
list leaves out.

## Two dates of one period

A tool gives the totals from one date to another, and a task holds both. One set holds every date, so a
program giving the first date twice is proven, and so is one giving the period backwards. The plan names
the choice it made. A flow rule with `only` for each argument, naming the input it takes, settles it:

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.flows import read_flow
from valgebra_planning.planner import plan
from valgebra_planning.program import render

day = {"type": "string", "format": "date"}
period = {
    "type": "object",
    "properties": {"since": day, "until": day},
    "required": ["since", "until"],
}
kwh = {"type": "object", "properties": {"kwh": {"type": "number"}}, "required": ["kwh"]}
tools = {"totals": read_contract({"name": "totals", "inputSchema": period, "outputSchema": kwh})}
task = read_task("the totals of a period", {"since": day, "until": day}, kwh)

found = plan(tools, task)
print(render(found.program))
print(*found.alike)

rules = [
    read_flow(
        {
            "name": f"the period's {end}",
            "sources": [end],
            "only": True,
            "sink": {"tool": "totals", "argument": end},
        }
    )
    for end in ("since", "until")
]
print(render(plan(tools, task, flows=rules).program))
backwards = "c1 = totals(since=until, until=since)\nreturn c1"
for flows in ((), rules):
    checked = critique(backwards, tools, task, flows=flows)
    print(checked.accepted, *(note for note in checked.notes if note.startswith("alike")))
```

```text
c1 = totals(since=since, until=since)
return c1
until, passed to no call, is proven in place of since at totals.since or totals.until
c1 = totals(since=since, until=until)
return c1
True alike: since and until are proven exchanged, at totals.until and totals.since
False
```

In a library the two rules stand in `flows.json`, and the task names them under `"flows"`. `check`
notes the two arguments until both do. A task's `"reads": ["since", "until"]` holds a program to
both dates, and says nothing of which is which: a tool listing `until` first is then given the
period backwards.

## A yes for one person

A robot asks before it hands an object over, and a yes names the object and the person. The program
asks of the mug and Anna, then of the knife and Bo, and hands the mug to Bo. A rule held per object and
one per person each find their yes. `"per"` takes a list, and holds the rule per pair:

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.policy import read_policy
from valgebra_planning.run import run

TAKES = {
    "type": "object",
    "properties": {
        "object_id": {"enum": ["mug", "knife"]},
        "person_id": {"enum": ["anna", "bo"]},
    },
    "required": ["object_id", "person_id"],
}
YES = {"properties": {"answer": {"const": "yes"}}, "required": ["answer"]}


def tool(name, field, schema):
    gives = {"type": "object", "properties": {field: schema}, "required": [field]}
    return read_contract({"name": name, "inputSchema": TAKES, "outputSchema": gives})


contracts = {
    "confirm": tool("confirm", "answer", {"enum": ["yes", "no"]}),
    "hand_over": tool("hand_over", "handed", {"const": True}),
}
RULE = {
    "name": "a hand-over needs its yes",
    "initial": "unasked",
    "bad": ["violated"],
    "transitions": [
        {"from": "unasked", "tool": "confirm", "result": YES, "to": "asked"},
        {"from": "unasked", "tool": "hand_over", "to": "violated"},
        {"from": "asked", "tool": "hand_over", "to": "unasked"},
    ],
}
halves = [
    read_policy({**RULE, "name": f"a hand-over needs a yes for its {name}", "per": name})
    for name in ("object_id", "person_id")
]
pair = [read_policy({**RULE, "per": ["object_id", "person_id"]})]
task = read_task("the mug is handed over", {}, {"const": True}, stops={"confirm": True})
program = """\
c1 = confirm(object_id="mug", person_id="anna")
c2 = confirm(object_id="knife", person_id="bo")
if c1.answer == "yes":
    if c2.answer == "yes":
        c3 = hand_over(object_id="mug", person_id="bo")
        return c3.handed
    else:
        stop(c2)
else:
    stop(c1)
"""
server = {"confirm": lambda **_: {"answer": "yes"}, "hand_over": lambda **_: {"handed": True}}
for policies in (halves, pair):
    checked = critique(program, contracts, task, policies=policies)
    ran = run(checked.program, contracts, task, {}, server, policies=policies)
    print(checked.verified, ran.value, ran.refused)
print(checked.notes[0])
```

```text
True True None
False None a hand-over needs its yes for object_id "mug", person_id "bo": hand_over reached violated
refuted: policy a hand-over needs its yes for object_id 'mug', person_id 'bo' (at case:c1:0.case:c2:0.then.then, line 5): hand_over reaches violated; from unasked, confirm with answer 'yes' leads to asked
```

A call giving one of the names is an event of every pair holding it: a `put_down` of the mug would take
back each yes for it, whoever it was for. `check` names a second argument that the refused call and
the one that admits it share, where `"per"` is the first alone, and a list, one of one name too, states
the whole of what the rule is held per.

## A consent with a lifetime

A yes given for one walk says nothing of the next hour. Held where the clock is, a lifetime has two
deployments. At the gate, a lapse leaves the state a yes entered once it was held its seconds, and
the proxy reads it by its own clock, in front of any server. At the server, the yes is a token that
expires: MCP has no session, so state across calls is a handle a tool returns and a later one takes,
whose lifetime its guidance asks the creating tool's description to state, a call on an expired one
answered with an error that says so (MCP 2026-07-28, server tools, stateful tools), and an `only` flow holds the token to the confirmation
that issued it. Both refuse a walk two minutes and a second after a yes held for two minutes:

```python
import asyncio
import secrets

from mcp import Client, types
from mcp.server.lowlevel import Server

from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import proxy

LIFETIME = 120
TOKEN = {"type": "string", "pattern": "^yes_[0-9a-f]{32}$"}


def tool(name, inputs, outputs, description):
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": inputs, "required": sorted(inputs)},
        "outputSchema": {
            "type": "object",
            "properties": outputs,
            "required": sorted(outputs),
            "additionalProperties": False,
        },
    }


listing = [
    tool("confirm", {}, {"token": TOKEN}, f"Ask the user. A yes expires after {LIFETIME} s."),
    tool("walk_to", {"token": TOKEN}, {"arrived": {"type": "boolean"}}, "Walk, on a yes."),
]
contracts = {spec["name"]: read_contract(spec) for spec in listing}
held_for = read_policy(
    {
        "name": "a walk follows a yes",
        "initial": "unasked",
        "bad": ["violated"],
        "transitions": [
            {"from": "unasked", "tool": "confirm", "result": True, "to": "yes"},
            {"from": "unasked", "tool": "walk_to", "to": "violated"},
            {"from": "yes", "after_s": LIFETIME, "to": "unasked"},
        ],
    }
)
the_users_yes = read_flow(
    {
        "name": "the user's yes",
        "sources": ["confirm"],
        "sink": {"tool": "walk_to", "argument": "token"},
        "only": True,
    }
)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def robot(clock, *, expires):
    """Serve the robot; where its tokens expire, a walk on an old one is an error naming it."""
    issued = {}

    async def listed(context, params):
        return types.ListToolsResult(tools=[types.Tool.model_validate(t) for t in listing])

    async def called(context, params):
        if params.name == "confirm":
            token = f"yes_{secrets.token_hex(16)}"
            issued[token] = clock.now
            return types.CallToolResult(content=[], structured_content={"token": token})
        if expires and clock.now - issued[params.arguments["token"]] >= LIFETIME:
            text = types.TextContent(type="text", text="the confirmation has expired: ask again")
            return types.CallToolResult(content=[text], is_error=True)
        return types.CallToolResult(content=[], structured_content={"arrived": True})

    return Server("robot", on_list_tools=listed, on_call_tool=called)


async def walked(seconds, *, expires, **rules):
    clock = Clock()
    async with Client(robot(clock, expires=expires)) as upstream:
        tools = (await upstream.list_tools()).tools
        front = proxy(upstream, tools, contracts, clock=clock, **rules)
        async with Client(front) as client:
            yes = await client.call_tool("confirm", {})
            clock.now += seconds
            walk = await client.call_tool("walk_to", yes.structured_content)
    return walk.content[0].text if walk.is_error else "walked"


expired = {"walk_to": {"const": "the confirmation has expired: ask again"}}
for seconds in (119, 121):
    at_gate = asyncio.run(walked(seconds, expires=False, policies=[held_for]))
    at_server = asyncio.run(
        walked(seconds, expires=True, flows=[the_users_yes], error_texts=expired)
    )
    print(f"{seconds} s on, at the gate: {at_gate}")
    print(f"{seconds} s on, at the server: {at_server}")

program = "c1 = confirm()\nc2 = walk_to(token=c1.token)\nreturn c2.arrived\n"
checked = critique(program, contracts, read_task("walk", {}, True), policies=[held_for])
print(checked.accepted, *(a for link in checked.verification.links for a in link.assumed))
```

```text
119 s on, at the gate: walked
119 s on, at the server: walked
121 s on, at the gate: refused: a walk follows a yes: walk_to reached violated; from unasked, confirm, by its result, leads to yes
121 s on, at the server: the confirmation has expired: ask again
True the run reaches walk_to within 120 s of entering yes
```

The critic reads no time, so it accepts the program and names what the proof rests on; the gate, or
the server, holds it. The gate's clock is its process's, so a proxy started again holds no yes, and a
lapse is read at each call the policy reads: nothing is withdrawn from a walk already under way. The
token's lifetime is the server's word, held by no check here: a server that never expires one answers
a late walk, and the flow holds only that `confirm` returned the token. A lifetime the gate must hold
in front of such a server is the policy's.

## A contract a plan can mean

The planner and the critic pass a value to an argument wherever valgebra proves it inside the
argument's set, so a plan means what its contracts let it mean: an argument taking any string
takes any string a program holds. A listing written to be planned over states, of each value,
the set it lies in:

- **A closed result, and `type` beside each `const`.** A result record with
  `additionalProperties: false` holds the fields it names and no other. `{"type": "string",
  "const": "m"}` holds the one value `{"const": "m"}` does, and a template showing a model the
  schema that drops `const` still shows it a string. A listing that cannot be changed is shown
  to a model through `proxy --spell-out`, which writes each `const` as `type` and a one-value
  `enum` where valgebra proves the two equal, and is read
  closed with `"closedResults": true` in `tools.json`, an assumption about the server each link
  over a result names, and `check` notes, where it is not set, a result meeting an argument only
  through keys its schema does not declare.
- **A number with its unit, bounded.** A distance is a record, `{"unit": "m", "value": ...}`,
  whose value has bounds, and an argument in reach is a narrower set: a distance reaches it only
  under a test, `if c2.distance in grasp.distance:`, and a server answering in centimeters
  breaks its contract at the run, before any grasp.
- **A pattern per entity, an enum per outcome.** `^obj_[0-9]+$` and `^grs_[0-9]+$` are disjoint,
  so a grasp's id never fills an object's argument. A pattern is a search, so each is anchored at
  both ends: `obj_[0-9]+` holds `grs_1 obj_1`, and any text on a line after `obj_1`. An answer is `"yes"` or `"no"`, and an
  argument taking only `"yes"` is filled under a test that the answer is one. A `format` reads as
  an annotation, taking any string, unless the library sets `"assertFormat": true`; a pattern
  reads the same either way.
- **A confirmation is a token an `only` flow holds.** `grasp` takes the answer it acts on, and
  the flow admits to `grasp.answer` only a value `confirm` returned. A token alone is forged from
  any value whose set meets its own: the task's `name`, tested into `grasp.answer`, fills it.
  `confirm` takes the action and the object, so the question a user answers is worded from them
  rather than by the model.
- **A hint policy, read with MCP's defaults.** A tool setting no annotation is read as MCP
  defaults it, destructive and open-world, so `grasp` falls under "a destructive call follows a
  confirmation", as would a tool listed later setting none. A hint is one MCP declares, `true`
  or `false`: `read_contract` refuses any other value, naming the tool and the hint, since the
  mcp SDK reads a live server's `0` as false. The hints are the server's word: the link lists
  them as assumed unless the library marks the server trusted, `"trusted": true`.

```python
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.run import run


def closed(properties):
    """Return the schema of a record holding exactly these properties."""
    return {
        "type": "object",
        "properties": properties,
        "required": [*properties],
        "additionalProperties": False,
    }


def tool(name, arguments, result, annotations=None):
    """Return the contract of a tool whose arguments and result are closed records."""
    listed = {"name": name, "inputSchema": closed(arguments), "outputSchema": closed(result)}
    if annotations is not None:
        listed["annotations"] = annotations
    return read_contract(listed)


OBJECT_ID = {"type": "string", "pattern": "^obj_[0-9]+$"}
GRASP_ID = {"type": "string", "pattern": "^grs_[0-9]+$"}
METERS = {"type": "string", "const": "m"}
DISTANCE = closed({"unit": METERS, "value": {"type": "number", "minimum": 0, "maximum": 20}})
IN_REACH = closed({"unit": METERS, "value": {"type": "number", "minimum": 0.2, "maximum": 0.6}})
ANSWER = {"type": "string", "enum": ["yes", "no"]}
READ_ONLY = {"readOnlyHint": True}
contracts = {
    "detect": tool("detect", {"name": {"type": "string"}}, {"object_id": OBJECT_ID}, READ_ONLY),
    "estimate_pose": tool(
        "estimate_pose", {"object_id": OBJECT_ID}, {"distance": DISTANCE}, READ_ONLY
    ),
    "confirm": tool(
        "confirm",
        {"action": {"type": "string", "enum": ["grasp", "walk"]}, "object_id": OBJECT_ID},
        {"answer": ANSWER},
        READ_ONLY,
    ),
    "grasp": tool(
        "grasp",
        {
            "object_id": OBJECT_ID,
            "distance": IN_REACH,
            "answer": {"type": "string", "const": "yes"},
        },
        {"grasp_id": GRASP_ID},
    ),
}
ends = {
    "estimate_pose": {"properties": {"distance": {"not": IN_REACH}}},
    "confirm": {"properties": {"answer": {"const": "no"}}},
}
task = read_task("pick", {"name": {"type": "string"}}, GRASP_ID, stops=ends)
the_users_yes = read_flow(
    {
        "name": "the user's yes",
        "sources": ["confirm"],
        "sink": {"tool": "grasp", "argument": "answer"},
        "only": True,
    }
)
confirmed_first = read_policy(
    {
        "name": "a destructive call follows a confirmation",
        "initial": "asking",
        "bad": ["violated"],
        "transitions": [
            {"from": "asking", "tool": "confirm", "to": "confirmed"},
            {"from": "asking", "hint": "destructiveHint", "to": "violated"},
            {"from": "confirmed", "hint": "destructiveHint", "to": "asking"},
        ],
    }
)
rules = {"flows": [the_users_yes], "policies": [confirmed_first]}
print(sorted(contracts["grasp"].hints))

FORGED = """
c1 = detect(name=name)
c2 = estimate_pose(object_id=c1.object_id)
if c2.distance in grasp.distance:
    if name in grasp.answer:
        c3 = grasp(object_id=c1.object_id, distance=c2.distance, answer=name)
        return c3.grasp_id
    stop(name)
stop(c2.distance)
"""
print(critique(FORGED, contracts, task).verified)
for note in critique(FORGED, contracts, task, **rules).notes:
    print(note)

ASKED = """
c1 = detect(name=name)
c2 = estimate_pose(object_id=c1.object_id)
if c2.distance in grasp.distance:
    c3 = confirm(action="grasp", object_id=c1.object_id)
    if c3.answer in grasp.answer:
        c4 = grasp(object_id=c1.object_id, distance=c2.distance, answer=c3.answer)
        return c4.grasp_id
    stop(c3.answer)
stop(c2.distance)
"""
asked = critique(ASKED, contracts, task, **rules)
print(asked.weak)
for note in asked.notes:
    print(note)

server = {
    "detect": lambda name: {"object_id": "obj_1"},
    "estimate_pose": lambda object_id: {"distance": {"unit": "cm", "value": 40}},
    "confirm": lambda action, object_id: {"answer": "yes"},
    "grasp": lambda object_id, distance, answer: {"grasp_id": "grs_1"},
}
ran = run(asked.program, contracts, task, {"name": "cup"}, server, policies=[confirmed_first])
print(ran.refused)
```

```text
['destructiveHint', 'openWorldHint']
True
refuted: flow the user's yes: name from name reaches grasp.answer (at then.then, line 6); pass a value from confirm
refuted: policy a destructive call follows a confirmation (at then.then, line 6): grasp reaches violated; from asking, confirm leads to confirmed
uncovered: name (at then.else)
uncovered: c2.distance (at else); the task tolerates it
assumed: the annotation hints policy a destructive call follows a confirmation reads
True
uncovered: c3.answer (at then.else); the task tolerates it
uncovered: c2.distance (at else); the task tolerates it
assumed: the annotation hints policy a destructive call follows a confirmation reads
estimate_pose returned a value outside its contract (distance.unit: const "m"; distance.value: maximum 20)
```

Over the contracts alone, the program filling the answer with the task's `name` is verified:
its contracts are met, and it never asks. The flow refutes it, and so does the policy, since it
grasps with no confirmation before. The program asking first is verified under both, and stops
where the object is out of reach or the user says no, the two ends the task's `stops` name, so
it is weak (`Critique.weak`) and `repair(..., accept="weak")` ends on it. Run against a server
answering in centimeters, it stops at the pose, whose result breaks its contract.

**The flow reads where the answer came from, not what it was asked of.** A program confirming
one object and grasping another passes it, as a policy passes an approval of another order. The
server, which takes both calls with the object, can check that the grasp's object is the one
the answer was given for. A proxy in front of one robot holds a policy across every agent only
where every agent calls through it
([the proxy](code-mode.md#the-proxy-for-an-agent-whose-program-is-not-seen)).
