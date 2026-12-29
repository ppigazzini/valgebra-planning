"""Who makes a call through a gate, as the server names them: two customers behind one server."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Hashable, Mapping
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import pytest
from mcp import Client, MCPError, types
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.lowlevel import Server
from mcp.server.transport_security import TransportSecuritySettings

from valgebra_planning.contracts import read_contract
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import _named, read_proxy
from valgebra_planning.servers import declaring

BASE = "http://127.0.0.1:8000"
RESOURCE = f"{BASE}/mcp"
TEXT = {"type": "string"}


def _record(fields: Mapping[str, Any]) -> dict[str, Any]:
    named = {"properties": dict(fields), "required": list(fields)}
    return {"type": "object", "additionalProperties": False, **named}


def _tool(name: str, takes: Mapping[str, Any], gives: Mapping[str, Any]) -> dict[str, Any]:
    hints = {"readOnlyHint": name in {"find", "days"}}
    schemas = {"inputSchema": _record(takes), "outputSchema": _record(gives)}
    return {"name": name, **schemas, "annotations": hints}


DONE = {"done": {"type": "boolean"}}
LISTING = [
    _tool("find", {}, {"van": TEXT}),
    _tool("days", {"van": TEXT}, DONE),
    _tool("mail", {}, DONE),
    _tool("ask", {}, DONE),
]
TOOLS = {listed["name"]: read_contract(listed) for listed in LISTING}
TOLD = read_flow(
    {
        "name": "a van this client was told of",
        "sources": ["find"],
        "sink": {"tool": "days", "argument": "van"},
        "only": True,
        "scope": "principal",
    }
)
NO_MAIL_AFTER_A_FIND = read_policy(
    {
        "name": "no mail after a find",
        "initial": "clean",
        "bad": ["sent"],
        "scope": "principal",
        "transitions": [
            {"from": "clean", "tool": "find", "to": "read"},
            {"from": "read", "tool": "mail", "to": "sent"},
        ],
    }
)
FORM = types.ElicitRequest(
    params=types.ElicitRequestFormParams(message="May I?", requested_schema=_record(DONE))
)


def _server(made: list[str]) -> Server[Any]:
    """Return a server whose ``find`` gives a van and whose ``ask`` asks a person."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in LISTING])

    async def called(_: Any, params: types.CallToolRequestParams) -> Any:
        made.append(params.name)
        if params.name == "ask" and not params.input_responses:
            return types.InputRequiredResult(input_requests={"may": FORM}, request_state="s")
        value = {"van": "van_1"} if params.name == "find" else {"done": True}
        text = types.TextContent(text=json.dumps(value))
        return types.CallToolResult(content=[text], structured_content=value)

    return Server("vans", on_list_tools=listed, on_call_tool=called)


class _Tokens:
    """Read ``subject@tenant`` as a token of that subject and tenant, a client of one app."""

    async def verify_token(self, token: str) -> AccessToken | None:
        subject, _, tenant = token.partition("@")
        named = {"subject": subject or None, "resource": RESOURCE, "claims": {"tenant": tenant}}
        return AccessToken.model_validate(
            {"token": token, "client_id": "app", "scopes": [], **named}
        )


def _header(context: Any) -> str | None:
    """Return the customer the host's own login wrote on the request."""
    return None if context.request is None else context.request.headers.get("x-customer")


def _claimed(_: Any) -> tuple[str | None, str] | None:
    """Return the person and the tenant the token of the request names."""
    token = get_access_token()
    return None if token is None else (token.subject, (token.claims or {})["tenant"])


@asynccontextmanager
async def _served(
    made: list[str], *, guarded: bool, server: Server[Any] | None = None, **rules: Any
) -> AsyncGenerator[Any]:
    """Serve a proxy by the SDK's app; yield what makes a client of it, by a token or a header."""
    up = Client(
        server or _server(made),
        read_timeout_seconds=30,
        middleware=[declaring],
        validate_tool_results=False,
    )
    named = {"issuer_url": "https://auth.example", "resource_server_url": RESOURCE}
    auth = AuthSettings.model_validate({**named, "validate_token_resource": True})
    settings: Any = {"auth": auth, "token_verifier": _Tokens()} if guarded else {}
    async with up as upstream:
        front = await read_proxy(upstream, library=TOOLS, **rules)
        hosts = TransportSecuritySettings(allowed_hosts=["127.0.0.1:8000"])
        app = front.streamable_http_app(transport_security=hosts, **settings)

        def client(who: str, **options: Any) -> Client:
            named = {"authorization": f"Bearer {who}"} if guarded else {"x-customer": who}
            http = httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app), base_url=BASE, headers=named if who else {}
            )
            return Client(streamable_http_client(RESOURCE, http_client=http), **options)

        async with app.router.lifespan_context(app):
            yield client


def _said(answer: types.CallToolResult) -> str:
    return "".join(block.text for block in answer.content if isinstance(block, types.TextContent))


NOT_TOLD = (
    "refused: flow a van this client was told of: days.van holds a value none of find returned"
)
OPEN = "refused: ask answers no request open for its caller: whom it asked answers once, in time"
NAMELESS = "is asked by a caller nothing names, and each principal is held apart"


@pytest.mark.parametrize(
    ("guarded", "names", "one", "two"),
    [(False, _header, "customer-1", "customer-2"), (True, _claimed, "ann@one", "ann@two")],
    ids=["a-login-of-the-host-s", "one-person-of-two-tenants"],
)
def test_a_server_names_who_calls_and_each_is_held_to_its_own_calls(
    names: Any, one: str, two: str, *, guarded: bool
) -> None:
    """The SDK reads no token in the first, and one principal in both of the second's."""
    made: list[str] = []
    rules: Any = {"policies": [NO_MAIL_AFTER_A_FIND], "flows": [TOLD], "principal": names}

    async def session() -> list[str]:
        async with (
            _served(made, guarded=guarded, **rules) as client,
            client(one) as first,
            client(two) as second,
        ):
            calls = [
                (first, "find", {}),
                (second, "days", {"van": "van_1"}),
                (second, "mail", {}),
                (first, "days", {"van": "van_1"}),
                (first, "mail", {}),
            ]
            return [_said(await who.call_tool(name, given)) for who, name, given in calls]

    found, untold, sent, told, refused = asyncio.run(session())
    assert found == '{"van": "van_1"}'
    assert untold == NOT_TOLD
    assert sent == told == '{"done": true}'
    assert refused.startswith("refused: no mail after a find: mail reached sent")
    assert made == ["find", "mail", "days"]


@pytest.mark.parametrize("rule", ["policy", "flow", "none"])
@pytest.mark.parametrize("named", [False, True], ids=["no-name-asked", "the-server-names-none"])
def test_a_call_over_http_nobody_is_named_for_is_refused_where_a_rule_tells_them_apart(
    rule: str, *, named: bool
) -> None:
    """A host that reads tokens before the SDK leaves every call nobody's, and all of them one."""
    made: list[str] = []
    rules: dict[str, Any] = {
        "policy": {"policies": [NO_MAIL_AFTER_A_FIND]},
        "flow": {"flows": [TOLD]},
        "none": {},
    }[rule]

    async def session() -> str:
        names = {"principal": _header} if named else {}
        async with _served(made, guarded=False, **rules, **names) as client, client("") as nobody:
            return _said(await nobody.call_tool("find", {}))

    said = asyncio.run(session())
    assert said == ('{"van": "van_1"}' if rule == "none" else f"refused: find {NAMELESS}")
    assert made == ["find"] * (rule == "none")


@pytest.mark.parametrize("names", [None, _header, lambda _: "the arm"])
def test_the_one_client_of_a_proxy_over_stdio_needs_no_name(names: Any) -> None:
    made: list[str] = []

    async def session() -> list[bool]:
        async with Client(_server(made), read_timeout_seconds=30) as upstream:
            rules: Any = {"policies": [NO_MAIL_AFTER_A_FIND], "principal": names}
            async with Client(await read_proxy(upstream, library=TOOLS, **rules)) as client:
                return [(await client.call_tool(name, {})).is_error for name in ("find", "mail")]

    assert asyncio.run(session()) == [False, True]
    assert made == ["find"]


@pytest.mark.parametrize(
    ("guarded", "names", "one", "two"),
    [
        (False, _header, "customer-1", "customer-2"),
        (True, _claimed, "ann@one", "ann@two"),
        # Two callers whose names are written alike are two.
        (False, lambda context: _Named(_header(context)), "customer-1", "customer-2"),
    ],
    ids=["a-login-of-the-host-s", "one-person-of-two-tenants", "two-of-one-text"],
)
def test_a_question_is_answered_by_the_one_it_was_asked_alone(
    names: Any, one: str, two: str, *, guarded: bool
) -> None:
    made: list[str] = []
    rules: Any = {"forwards_elicitation": {"ask": {"form": _record(DONE)}}, "principal": names}

    async def person(*_: Any) -> types.ElicitResult:
        pytest.fail("a person was asked")

    async def session() -> list[str]:
        given: Any = {"may": types.ElicitResult(action="accept", content={"done": True})}
        async with (
            _served(made, guarded=guarded, **rules) as client,
            client(one, elicitation_callback=person) as first,
            client(two, elicitation_callback=person) as second,
        ):
            asked = await first.session.call_tool("ask", {}, allow_input_required=True)
            assert isinstance(asked, types.InputRequiredResult)
            answers = []
            for who in (second, first, first):
                answer = await who.session.call_tool(
                    "ask", {}, input_responses=given, request_state=asked.request_state
                )
                answers.append(_said(answer))
            return answers

    assert asyncio.run(session()) == [
        OPEN,
        '{"done": true}',
        OPEN,
    ]
    assert made == ["ask", "ask"]


def test_a_rule_may_hold_one_conversation_of_a_caller_by_the_name_its_host_gives() -> None:
    """The host names it in the request's `_meta`, beside the caller and never in their place."""

    def named(context: Any) -> Hashable | None:
        return "ada", (context.meta or {}).get("fleet.example/conversation")

    async def session() -> list[Any]:
        async with Client(_server([]), read_timeout_seconds=30) as upstream:
            rules: Any = {"flows": [TOLD], "principal": named}
            async with Client(await read_proxy(upstream, library=TOOLS, **rules)) as client:

                async def call(tool: str, asked: dict[str, Any], conversation: str) -> Any:
                    meta: Any = {"fleet.example/conversation": conversation}
                    return _said(await client.call_tool(tool, asked, meta=meta))

                van = {"van": "van_1"}
                return [
                    await call("find", {}, "c_1"),
                    await call("days", van, "c_2"),
                    await call("days", van, "c_1"),
                ]

    found, other, own = asyncio.run(session())
    assert (found, other) == ('{"van": "van_1"}', NOT_TOLD)
    assert own not in (NOT_TOLD, OPEN)


class _Named:
    """A customer whose every name is written alike."""

    def __init__(self, name: object) -> None:
        self.name = name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Named) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return "a customer"


class _Bare:
    """A user a framework makes anew for each request."""

    def __init__(self, _: object) -> None: ...


def test_the_caller_one_call_names_is_no_other_call_s() -> None:
    """A name the server gives holds for its call alone, one that ends in a fault among them."""
    made: list[str] = []
    named = iter(["customer-1", "customer-2", None])

    async def session() -> list[Any]:
        async with Client(_server(made), read_timeout_seconds=30) as upstream:
            rules: Any = {"flows": [TOLD], "principal": lambda _: next(named)}
            async with Client(await read_proxy(upstream, library=TOOLS, **rules)) as client:
                return [
                    _said(await client.call_tool("find", {})),
                    _said(await client.call_tool("days", {"van": "van_1"})),
                    _said(await client.call_tool("days", {"van": "van_1"})),
                ]

    assert asyncio.run(session()) == ['{"van": "van_1"}', NOT_TOLD, NOT_TOLD]


@pytest.mark.parametrize(
    ("names", "kind"),
    [(lambda _: SimpleNamespace, "type"), (_Bare, "_Bare")],
)
def test_a_caller_named_by_what_no_other_call_gives_makes_no_call(names: Any, kind: str) -> None:
    """Each call would be a new caller's, and no rule would hold any of them."""
    made: list[str] = []

    async def session() -> None:
        async with Client(_server(made), read_timeout_seconds=30) as upstream:
            rules: Any = {"flows": [TOLD], "principal": names}
            async with Client(await read_proxy(upstream, library=TOOLS, **rules)) as client:
                with pytest.raises(MCPError):
                    await client.call_tool("find", {})

    asyncio.run(session())
    assert made == []
    alone = (
        f"principal names a caller by a {kind}, which equals itself alone: "
        "name one by a value two calls of theirs give alike"
    )
    with pytest.raises(TypeError, match=f"^{re.escape(alone)}$"):
        _named(names, cast("Any", None))
