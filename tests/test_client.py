"""SemanticScholarClient and RateLimiter, exercised directly (no MCP layer).

Two kinds of fake time are used:

* the `upstream` fixture's clock, whose `sleep` returns at once after advancing
  time. It is enough for sequential request/retry sequences;
* `VirtualClock` (below), whose `sleep` really suspends the task until a driver
  advances time to the earliest sleeper. Concurrency, ordering and cancellation
  tests need that, because a sleep that never yields cannot show an interleaving.

Nothing here touches the network. Four tests talk to throw-away HTTP servers
on 127.0.0.1 to prove on a real socket that redirects and proxy settings cannot
carry the API key elsewhere, that a refused connection is reported cleanly, and
that a response dripping in slowly is cut off at the total deadline.

The total deadline (`anyio.fail_after`) has no injectable clock, so the handful
of tests about it run on real time with timeouts of a fraction of a second.
"""

from __future__ import annotations

import gzip
import heapq
import http.server
import itertools
import json
import logging
import threading
import time
import zlib
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import replace
from typing import Any
from urllib.parse import parse_qsl

import anyio
import anyio.lowlevel
import httpx2
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from semanticscholar_mcp import __version__
from semanticscholar_mcp import client as client_module
from semanticscholar_mcp.client import RateLimiter, SemanticScholarClient, SemanticScholarError
from semanticscholar_mcp.config import Settings

pytestmark = pytest.mark.anyio

SECRET = "s3cr3tKeyValue0123456789abcdefXYZ"  # distinctive, so a leak is easy to spot
KEY_ENV = "SEMANTIC_SCHOLAR_API_KEY"
KEY_URL = "semanticscholar.org/product/api"
T0 = 5000.0
# Generous ceiling for one back-off wait: a tool call must not hang for minutes whatever upstream asks for.
MAX_REASONABLE_BACKOFF = 30.0


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class VirtualClock:
    """Virtual time whose `sleep` suspends the caller until `run`/`advance` moves time forward."""

    def __init__(self, start: float = T0) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self._order = itertools.count()
        self._sleepers: list[tuple[float, int, anyio.Event]] = []

    def time(self) -> float:
        return self.now

    @property
    def waiting(self) -> int:
        return len(self._sleepers)

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if seconds <= 0:
            await anyio.lowlevel.checkpoint()
            return
        entry = (self.now + seconds, next(self._order), anyio.Event())
        heapq.heappush(self._sleepers, entry)
        try:
            await entry[2].wait()
        finally:
            if entry in self._sleepers:  # cancelled before being woken
                self._sleepers.remove(entry)
                heapq.heapify(self._sleepers)

    def _wake_next(self) -> None:
        wake_at, _, event = heapq.heappop(self._sleepers)
        self.now = max(self.now, wake_at)
        event.set()

    async def settle(self, rounds: int = 25) -> None:
        """Let every runnable task run until it blocks (nothing here blocks on real I/O)."""
        for _ in range(rounds):
            await anyio.lowlevel.checkpoint()

    async def run(self) -> None:
        """Driver: whenever all tasks have settled, jump to the earliest wake-up. Cancel to stop."""
        while True:
            await self.settle()
            if self._sleepers:
                self._wake_next()

    async def advance(self, seconds: float) -> None:
        """Move time forward by `seconds`, waking sleepers in order on the way."""
        target = self.now + seconds
        await self.settle()
        while self._sleepers and self._sleepers[0][0] <= target:
            self._wake_next()
            await self.settle()
        self.now = target


class Wire:
    """A recording handler for httpx2.MockTransport that stamps requests with VirtualClock time."""

    def __init__(
        self, clock: VirtualClock, responder: Callable[[httpx2.Request], httpx2.Response] | None = None
    ):
        self.clock = clock
        self.responder = responder
        self.requests: list[httpx2.Request] = []
        self.times: list[float] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.times.append(self.clock.now)
        if self.responder is not None:
            return self.responder(request)
        return httpx2.Response(200, json={"ok": True})

    @property
    def tags(self) -> list[str]:
        return [request.url.params.get("tag", "") for request in self.requests]


def timed_client(clock: VirtualClock, wire: Wire, **settings: Any) -> SemanticScholarClient:
    config = replace(Settings(api_key="test-key", rate_limit=1.0), **settings)
    return SemanticScholarClient(
        config, transport=httpx2.MockTransport(wire), clock=clock.time, sleep=clock.sleep
    )


async def run_concurrently(clock: VirtualClock, *jobs: Callable[[], Any]) -> None:
    """Start `jobs` in order in one task group and drive the virtual clock until all are done."""
    with anyio.fail_after(10):  # real seconds: turns a deadlock into a failure instead of a hang
        async with anyio.create_task_group() as driver:
            driver.start_soon(clock.run)
            async with anyio.create_task_group() as workers:
                for job in jobs:
                    workers.start_soon(job)
            driver.cancel_scope.cancel()


def gaps(times: list[float]) -> list[float]:
    return [later - earlier for earlier, later in itertools.pairwise(times)]


def assert_safe_message(error: SemanticScholarError, *secrets: str) -> None:
    """An error message must be a single printable line that gives nothing secret away."""
    message = str(error)
    assert message.strip(), "error message is empty"
    assert "\n" not in message and "\r" not in message
    assert all(c.isprintable() for c in message), f"non-printable characters in {message!r}"
    for secret in (SECRET, "test-key", *secrets):
        assert secret not in message
    assert len(message) < 1000


class Endless(httpx2.AsyncByteStream):
    """A response body that never ends: one byte, then `gap` real seconds, for ever."""

    def __init__(self, gap: float = 0.0) -> None:
        self.gap = gap
        self.chunks = 0
        self.closed = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            self.chunks += 1
            yield b" "
            await anyio.sleep(self.gap)

    async def aclose(self) -> None:
        self.closed += 1


@pytest.fixture
async def make_client(upstream) -> AsyncIterator[Callable[..., SemanticScholarClient]]:
    """Build clients on the fake upstream (optionally changing settings first); closes them afterwards."""
    built: list[SemanticScholarClient] = []

    def factory(**changes: Any) -> SemanticScholarClient:
        if changes:
            upstream.configure(**changes)
        client = upstream.build_client()
        built.append(client)
        return client

    yield factory
    for client in built:
        await client.aclose()


# --------------------------------------------------------------------------- #
# URL construction
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("api", "path", "expected"),
    [
        ("graph", "/paper/search", "/graph/v1/paper/search"),
        ("graph", "/paper/search/bulk", "/graph/v1/paper/search/bulk"),
        (
            "graph",
            "/paper/649def34f8be52c8b66281af98ae884c09aef38b",
            "/graph/v1/paper/649def34f8be52c8b66281af98ae884c09aef38b",
        ),
        ("graph", "/author/1741101/papers", "/graph/v1/author/1741101/papers"),
        ("graph", "/snippet/search", "/graph/v1/snippet/search"),
        ("recommendations", "/papers/", "/recommendations/v1/papers/"),
        ("recommendations", "/papers/forpaper/abc", "/recommendations/v1/papers/forpaper/abc"),
        ("datasets", "/release/", "/datasets/v1/release/"),
        ("datasets", "/release/latest", "/datasets/v1/release/latest"),
        (
            "datasets",
            "/release/2026-01-06/dataset/abstracts",
            "/datasets/v1/release/2026-01-06/dataset/abstracts",
        ),
        ("datasets", "/diffs/2026-01-06/to/latest/papers", "/datasets/v1/diffs/2026-01-06/to/latest/papers"),
    ],
)
async def test_each_api_gets_its_versioned_prefix(upstream, make_client, api, path, expected):
    upstream.reply({})
    await make_client().get(api, path)
    assert upstream.last.method == "GET"
    assert upstream.last.raw_path == expected
    assert upstream.last.params == {}


async def test_requests_go_to_the_default_host_over_https(make_client, upstream):
    seen: list[httpx2.URL] = []

    def responder(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url)
        return httpx2.Response(200, json={})

    upstream.responder = responder
    await make_client().get("graph", "/paper/search", params={"query": "x"})
    assert seen[0].scheme == "https"
    assert seen[0].host == "api.semanticscholar.org"
    assert seen[0].port is None


@pytest.mark.parametrize(
    ("base_url", "scheme", "host", "port", "path"),
    [
        ("http://127.0.0.1:8123", "http", "127.0.0.1", 8123, "/graph/v1/paper/x"),
        ("http://localhost:9000", "http", "localhost", 9000, "/graph/v1/paper/x"),
        ("https://proxy.example.org", "https", "proxy.example.org", None, "/graph/v1/paper/x"),
        ("https://proxy.example.org/s2", "https", "proxy.example.org", None, "/s2/graph/v1/paper/x"),
    ],
)
async def test_base_url_override_is_respected(make_client, upstream, base_url, scheme, host, port, path):
    seen: list[httpx2.URL] = []

    def responder(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url)
        return httpx2.Response(200, json={})

    upstream.responder = responder
    await make_client(base_url=base_url).get("graph", "/paper/x")
    assert (seen[0].scheme, seen[0].host, seen[0].port) == (scheme, host, port)
    assert seen[0].raw_path == path.encode()


@pytest.mark.parametrize(
    "path",
    [
        "/paper/DOI:10.1000%2Fx",
        "/paper/DOI:10.1000%2Fa%20b%3Fc%23d",
        "/paper/URL:https%3A%2F%2Farxiv.org%2Fabs%2F1706.03762",
        "/paper/ARXIV:1706.03762/citations",
        "/paper/x%252Fy",
    ],
)
async def test_pre_encoded_path_reaches_the_wire_unchanged(upstream, make_client, path):
    # The caller encodes path segments; the client must neither decode nor double-encode them.
    upstream.reply({})
    await make_client().get("graph", path)
    assert upstream.last.raw_path == "/graph/v1" + path


async def test_get_returns_the_decoded_json_body(upstream, make_client):
    body = {"total": 2, "data": [{"paperId": "a"}, {"paperId": "b"}], "nested": {"k": [1, 2.5, None, True]}}
    upstream.reply(body)
    assert await make_client().get("graph", "/paper/search") == body


@pytest.mark.parametrize("body", [[{"paperId": "a"}, None], [], {}, "text", 3, None, True])
async def test_any_json_value_is_returned_as_is(upstream, make_client, body):
    upstream.reply_text(json.dumps(body))
    assert await make_client().get("graph", "/x") == body


async def test_post_sends_json_body_and_query(upstream, make_client):
    upstream.reply({"recommendedPapers": []})
    payload = {"positivePaperIds": ["a", "b"], "negativePaperIds": ["c"]}
    result = await make_client().post(
        "recommendations", "/papers/", params={"limit": 5, "fields": "title"}, json_body=payload
    )
    assert result == {"recommendedPapers": []}
    assert upstream.last.method == "POST"
    assert upstream.last.raw_path == "/recommendations/v1/papers/"
    assert upstream.last.params == {"limit": "5", "fields": "title"}
    assert upstream.last.json == payload
    assert upstream.last.headers["content-type"].startswith("application/json")


async def test_get_sends_no_body(upstream, make_client):
    upstream.reply({})
    await make_client().get("graph", "/paper/x", params={"fields": "title"})
    assert upstream.last.json is None
    assert "content-type" not in upstream.last.headers


async def test_request_method_is_passed_through(upstream, make_client):
    upstream.reply({})
    client = make_client()
    await client.request("GET", "datasets", "/release/")
    await client.request(
        "POST", "graph", "/paper/batch", params={"fields": "title"}, json_body={"ids": ["a"]}
    )
    assert [r.method for r in upstream.requests] == ["GET", "POST"]
    assert upstream.requests[1].json == {"ids": ["a"]}


# --------------------------------------------------------------------------- #
# Headers
# --------------------------------------------------------------------------- #


async def test_api_key_header_is_sent_when_a_key_is_configured(upstream, make_client):
    upstream.reply({})
    client = make_client(api_key=SECRET)
    assert client.has_api_key is True
    await client.get("graph", "/paper/x")
    await client.post("graph", "/paper/batch", json_body={"ids": ["a"]})
    assert [r.headers.get("x-api-key") for r in upstream.requests] == [SECRET, SECRET]


@pytest.mark.parametrize("api_key", [None, ""])
async def test_api_key_header_is_absent_without_a_key(upstream, make_client, api_key):
    upstream.reply({})
    client = make_client(api_key=api_key)
    assert client.has_api_key is False
    await client.get("graph", "/paper/x")
    await client.post("graph", "/paper/batch", json_body={"ids": ["a"]})
    for request in upstream.requests:
        assert "x-api-key" not in request.headers
        assert "authorization" not in request.headers


async def test_api_key_travels_only_in_the_header(make_client, upstream):
    raw: list[httpx2.Request] = []

    def responder(request: httpx2.Request) -> httpx2.Response:
        raw.append(request)
        return httpx2.Response(200, json={})

    upstream.responder = responder
    await make_client(api_key=SECRET).post(
        "graph", "/paper/batch", params={"fields": "title"}, json_body={"ids": ["a"]}
    )
    request = raw[0]
    assert SECRET.encode() not in request.url.raw_path
    assert SECRET.encode() not in request.content
    carriers = [name for name, value in request.headers.items() if SECRET in value]
    assert carriers == ["x-api-key"]
    assert "authorization" not in request.headers
    assert "cookie" not in request.headers


async def test_user_agent_identifies_the_server_and_version(upstream, make_client):
    upstream.reply({})
    await make_client().get("graph", "/paper/x")
    assert upstream.last.headers["user-agent"] == f"semanticscholar-mcp/{__version__}"


async def test_accept_header_asks_for_json(upstream, make_client):
    upstream.reply({})
    await make_client().get("graph", "/paper/x")
    assert upstream.last.headers["accept"] == "application/json"


async def test_headers_are_the_same_on_every_api(upstream, make_client):
    upstream.reply({})
    client = make_client(api_key=SECRET)
    await client.get("graph", "/paper/x")
    await client.get("recommendations", "/papers/forpaper/x")
    await client.get("datasets", "/release/")
    for request in upstream.requests:
        assert request.headers["x-api-key"] == SECRET
        assert request.headers["user-agent"].startswith("semanticscholar-mcp/")


# --------------------------------------------------------------------------- #
# Query parameters
# --------------------------------------------------------------------------- #


async def test_none_valued_params_are_dropped(upstream, make_client):
    upstream.reply({})
    await make_client().get(
        "graph",
        "/paper/search",
        params={"query": "x", "year": None, "venue": None, "limit": 10, "token": None},
    )
    assert upstream.last.params == {"query": "x", "limit": "10"}


async def test_all_none_params_send_no_query_string(make_client, upstream):
    raw: list[httpx2.Request] = []

    def responder(request: httpx2.Request) -> httpx2.Response:
        raw.append(request)
        return httpx2.Response(200, json={})

    upstream.responder = responder
    client = make_client()
    await client.get("graph", "/paper/x", params={"fields": None})
    await client.get("graph", "/paper/x", params={})
    await client.get("graph", "/paper/x", params=None)
    assert [r.url.query for r in raw] == [b"", b"", b""]


async def test_falsy_but_meaningful_params_are_kept(upstream, make_client):
    # offset=0 and an empty string are values, not "absent".
    upstream.reply({})
    await make_client().get(
        "graph", "/paper/search", params={"offset": 0, "query": "", "minCitationCount": 0}
    )
    assert upstream.last.params == {"offset": "0", "query": "", "minCitationCount": "0"}


async def test_the_callers_params_mapping_is_not_modified(upstream, make_client):
    upstream.reply({})
    params = {"query": "x", "year": None}
    await make_client().get("graph", "/paper/search", params=params)
    assert params == {"query": "x", "year": None}


@pytest.mark.parametrize(
    "value",
    [
        "C++ & R #1 a=b",
        "a+b",
        "100% of 50%25",
        "a&b=c&d",
        "what? #hash",
        "semi;colon,comma",
        "slash/and\\backslash",
        "quotes \"double\" and 'single'",
        "naïve Bayes — 日本語 😀",
        "tab\tand\nnewline",
        "  leading and trailing  ",
        "title:(graph | network) +neural -survey ~3",
        "https://arxiv.org/abs/1706.03762?x=1&y=2#frag",
    ],
)
async def test_special_characters_in_params_arrive_intact(make_client, upstream, value):
    raw: list[httpx2.Request] = []

    def responder(request: httpx2.Request) -> httpx2.Response:
        raw.append(request)
        return httpx2.Response(200, json={})

    upstream.responder = responder
    await make_client().get("graph", "/paper/search", params={"query": value, "limit": 3})
    request = raw[0]
    # What a server sees after standard form decoding: exactly two parameters, values intact.
    wire_query = request.url.query.decode("ascii")
    assert parse_qsl(wire_query, keep_blank_values=True, strict_parsing=True) == [
        ("query", value),
        ("limit", "3"),
    ]
    # The path is untouched by anything in the query value.
    assert request.url.raw_path.split(b"?", 1)[0] == b"/graph/v1/paper/search"
    assert "#" not in wire_query and " " not in wire_query
    assert upstream.last.params == {"query": value, "limit": "3"}


async def test_param_values_cannot_inject_extra_parameters(make_client, upstream):
    upstream.reply({})
    await make_client().get(
        "graph", "/paper/search", params={"query": "x&fields=embedding&limit=1000", "limit": 1}
    )
    assert upstream.last.params == {"query": "x&fields=embedding&limit=1000", "limit": "1"}


async def test_comma_separated_field_lists_survive(upstream, make_client):
    upstream.reply({})
    fields = "title,authors.name,externalIds,openAccessPdf"
    await make_client().get("graph", "/paper/x", params={"fields": fields})
    assert upstream.last.params == {"fields": fields}


# --------------------------------------------------------------------------- #
# requires_key pre-check
# --------------------------------------------------------------------------- #


async def test_requires_key_without_a_key_fails_before_any_request(upstream, make_client):
    client = make_client(api_key=None)
    with pytest.raises(SemanticScholarError) as excinfo:
        await client.get("datasets", "/release/latest/dataset/abstracts", requires_key=True)
    error = excinfo.value
    assert error.kind == "api_key_required"
    assert error.status is None
    assert upstream.requests == []
    assert upstream.sleeps == []
    assert KEY_ENV in str(error)  # tells the operator what to set...
    assert KEY_URL in str(error)  # ...and where to get one
    assert_safe_message(error)


async def test_requires_key_via_request_method_also_prechecks(upstream, make_client):
    client = make_client(api_key=None)
    with pytest.raises(SemanticScholarError) as excinfo:
        await client.request("GET", "datasets", "/diffs/a/to/b/papers", requires_key=True)
    assert excinfo.value.kind == "api_key_required"
    assert upstream.requests == []


async def test_requires_key_with_a_key_sends_the_request(upstream, make_client):
    upstream.reply({"files": []})
    client = make_client(api_key=SECRET)
    assert await client.get("datasets", "/release/latest/dataset/abstracts", requires_key=True) == {
        "files": []
    }
    assert len(upstream.requests) == 1
    assert upstream.last.headers["x-api-key"] == SECRET


async def test_requests_without_requires_key_are_sent_keyless(upstream, make_client):
    upstream.reply({})
    await make_client(api_key=None).get("datasets", "/release/")
    assert len(upstream.requests) == 1


async def test_failed_key_precheck_does_not_use_a_rate_limit_slot(upstream, make_client):
    upstream.reply({})
    client = make_client(api_key=None, rate_limit=1.0)
    for _ in range(3):
        with pytest.raises(SemanticScholarError):
            await client.get("datasets", "/release/latest/dataset/abstracts", requires_key=True)
    await client.get("datasets", "/release/")
    assert upstream.sleeps == []
    assert upstream.last.at == 1000.0


# --------------------------------------------------------------------------- #
# Error mapping
# --------------------------------------------------------------------------- #


def test_error_type_is_a_tool_error():
    # Raising it from a tool must produce an isError result the model can read, not a crash.
    assert issubclass(SemanticScholarError, ToolError)
    error = SemanticScholarError("boom", kind="upstream", status=500)
    assert (str(error), error.kind, error.status) == ("boom", "upstream", 500)
    assert SemanticScholarError("x", kind="network").status is None


STATUS_CASES = [
    # status, key configured?, expected kind
    (400, True, "bad_request"),
    (400, False, "bad_request"),
    (401, True, "api_key_rejected"),
    (401, False, "api_key_required"),
    (403, True, "api_key_rejected"),
    (403, False, "api_key_required"),
    (404, True, "not_found"),
    (404, False, "not_found"),
    (429, True, "rate_limited"),
    (429, False, "rate_limited"),
    (500, True, "upstream"),
    (500, False, "upstream"),
    (502, True, "upstream"),
    (503, True, "upstream"),
    (503, False, "upstream"),
    (504, True, "upstream"),
]


@pytest.mark.parametrize(("status", "with_key", "kind"), STATUS_CASES)
@pytest.mark.parametrize("max_retries", [0, 2])
async def test_status_is_mapped_to_kind(upstream, make_client, status, with_key, kind, max_retries):
    upstream.reply({"error": "upstream said no"}, status=status)
    client = make_client(api_key=SECRET if with_key else None, max_retries=max_retries)
    with pytest.raises(SemanticScholarError) as excinfo:
        await client.get("graph", "/paper/x", params={"fields": "title"})
    error = excinfo.value
    assert isinstance(error, ToolError)
    assert error.kind == kind
    assert error.status == status
    assert str(status) in str(error)
    assert_safe_message(error)


@pytest.mark.parametrize(("status", "with_key", "kind"), STATUS_CASES)
async def test_status_is_mapped_the_same_way_for_post(upstream, make_client, status, with_key, kind):
    upstream.reply({"message": "upstream said no"}, status=status)
    client = make_client(api_key=SECRET if with_key else None, max_retries=0)
    with pytest.raises(SemanticScholarError) as excinfo:
        await client.post("graph", "/paper/batch", json_body={"ids": ["a"]})
    assert (excinfo.value.kind, excinfo.value.status) == (kind, status)
    assert_safe_message(excinfo.value)


@pytest.mark.parametrize("status", [401, 403])
async def test_rejected_key_message_points_at_the_key_variable(upstream, make_client, status):
    upstream.reply({"message": "Forbidden"}, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=SECRET).get("graph", "/paper/x")
    message = str(excinfo.value)
    assert excinfo.value.kind == "api_key_rejected"
    assert KEY_ENV in message
    assert "none is configured" not in message.lower()
    assert_safe_message(excinfo.value)


@pytest.mark.parametrize("status", [401, 403])
async def test_missing_key_message_says_how_to_get_one(upstream, make_client, status):
    upstream.reply({"message": "Forbidden"}, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=None).get("datasets", "/release/latest/dataset/abstracts")
    message = str(excinfo.value)
    assert excinfo.value.kind == "api_key_required"
    assert KEY_ENV in message
    assert KEY_URL in message
    assert "rejected the configured" not in message.lower()


async def test_rate_limit_message_without_a_key_suggests_configuring_one(upstream, make_client):
    upstream.reply({"message": "Too Many Requests"}, status=429)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=None, max_retries=0).get("graph", "/paper/search")
    message = str(excinfo.value)
    assert excinfo.value.kind == "rate_limited"
    assert KEY_ENV in message
    assert KEY_URL in message
    assert "again" in message.lower()


async def test_rate_limit_message_with_a_key_does_not_claim_the_key_is_missing(upstream, make_client):
    upstream.reply({"message": "Too Many Requests"}, status=429)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=SECRET, max_retries=0).get("graph", "/paper/search")
    message = str(excinfo.value).lower()
    assert excinfo.value.kind == "rate_limited"
    assert "no api key" not in message
    assert "none is configured" not in message
    assert "again" in message or "wait" in message
    assert_safe_message(excinfo.value)


@pytest.mark.parametrize("status", [500, 502, 503, 504])
async def test_server_error_message_suggests_trying_again(upstream, make_client, status):
    upstream.reply_text("<html><body><h1>Bad Gateway</h1></body></html>", status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=0).get("graph", "/paper/search")
    message = str(excinfo.value)
    assert excinfo.value.kind == "upstream"
    assert "again" in message.lower()
    assert "<" not in message and "html" not in message.lower()


@pytest.mark.parametrize("status", [405, 409, 410, 418, 422, 451, 501, 507, 599])
async def test_unlisted_error_statuses_are_still_reported_cleanly(upstream, make_client, status):
    upstream.reply({"error": "odd"}, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert excinfo.value.status == status
    assert str(status) in str(excinfo.value)
    assert len(upstream.requests) == 1  # none of these is worth retrying
    assert_safe_message(excinfo.value)


@pytest.mark.parametrize(
    "text", ["", "   ", "<html>oops</html>", "{", '{"paperId": "a"', "NaN-ish", "\ufeff"]
)
async def test_invalid_json_on_200_is_an_upstream_error(upstream, make_client, text):
    upstream.reply_text(text)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    error = excinfo.value
    assert error.kind == "upstream"
    assert error.status == 200
    assert "json" in str(error).lower()
    assert len(upstream.requests) == 1
    assert_safe_message(error)


async def test_invalid_utf8_on_200_is_an_upstream_error(make_client, upstream):
    upstream.responder = lambda request: httpx2.Response(
        200, content=b'{"title": "\xff\xfe\xfa"}', headers={"content-type": "application/json"}
    )
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert (excinfo.value.kind, excinfo.value.status) == ("upstream", 200)


@pytest.mark.parametrize("status", [201, 202, 204])
async def test_empty_2xx_body_is_an_upstream_error(make_client, upstream, status):
    upstream.responder = lambda request: httpx2.Response(status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert (excinfo.value.kind, excinfo.value.status) == ("upstream", status)


class _Garbage(httpx2.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"this is not a gzip stream"


async def test_corrupt_compressed_body_is_reported_as_a_semantic_scholar_error(make_client, upstream):
    # A truncated/corrupt gzip body makes the HTTP library raise DecodingError while reading.
    # The client promises that failures surface as SemanticScholarError (a ToolError).
    upstream.responder = lambda request: httpx2.Response(
        200, headers={"content-encoding": "gzip", "content-type": "application/json"}, stream=_Garbage()
    )
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=3).get("graph", "/paper/x")
    error = excinfo.value
    assert (error.kind, error.status) == ("upstream", None)
    assert "could not be read" in str(error)
    assert isinstance(error.__cause__, httpx2.DecodingError)
    # Not a transport failure: asking again would get the same corrupt body.
    assert len(upstream.requests) == 1
    assert upstream.sleeps == []
    assert_safe_message(error)


# --------------------------------------------------------------------------- #
# Reading the body: compression, size cap, unsendable requests, odd JSON
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("encoding", "compress", "status"),
    [("gzip", gzip.compress, 200), ("deflate", zlib.compress, 200), ("gzip", gzip.compress, 404)],
    ids=["gzip", "deflate", "gzip-error-body"],
)
async def test_compressed_bodies_are_decoded(make_client, upstream, encoding, compress, status):
    # The body is read as a stream; it must still be the decompressed one, for results and errors alike.
    payload = {"error": "Paper with id x not found", "title": "Ünïcode 😀 " + "x" * 2000}
    raw = compress(json.dumps(payload).encode())
    upstream.responder = lambda request: httpx2.Response(
        status, content=raw, headers={"content-encoding": encoding, "content-type": "application/json"}
    )
    client = make_client()
    if status == 200:
        assert await client.get("graph", "/paper/x") == payload
    else:
        with pytest.raises(SemanticScholarError) as excinfo:
            await client.get("graph", "/paper/x")
        assert excinfo.value.kind == "not_found"
        assert "Paper with id x not found" in str(excinfo.value)
    assert encoding in upstream.last.headers["accept-encoding"]


def test_default_body_cap_is_32_mib():
    # The API caps a page at 10 MB; the bound only exists to stop a broken or hostile upstream.
    assert client_module._MAX_BODY_BYTES == 32 * 1024 * 1024


async def test_a_body_of_several_megabytes_is_accepted_by_default(make_client, upstream):
    body = json.dumps({"data": ["x" * 1024] * 4000}).encode()
    assert len(body) > 3 * 1024 * 1024
    upstream.responder = lambda request: httpx2.Response(200, content=body)
    result = await make_client().get("graph", "/paper/search/bulk")
    assert len(result["data"]) == 4000


async def test_body_of_exactly_the_cap_is_accepted_and_one_byte_more_is_refused(
    make_client, upstream, monkeypatch
):
    monkeypatch.setattr(client_module, "_MAX_BODY_BYTES", 64)
    client = make_client(max_retries=3)
    upstream.responder = lambda request: httpx2.Response(200, content=b'"' + b"a" * 62 + b'"')
    assert await client.get("graph", "/paper/x") == "a" * 62
    upstream.responder = lambda request: httpx2.Response(200, content=b'"' + b"a" * 63 + b'"')
    with pytest.raises(SemanticScholarError) as excinfo:
        await client.get("graph", "/paper/x")
    error = excinfo.value
    assert (error.kind, error.status) == ("upstream", 200)
    assert "unexpectedly large response" in str(error)
    assert len(upstream.requests) == 2  # the oversized answer is not asked for a second time
    assert upstream.sleeps == []
    assert_safe_message(error)


async def test_body_cap_counts_decompressed_bytes(make_client, upstream, monkeypatch):
    # A few dozen bytes on the wire that inflate far past the cap: the limit is on what ends up in memory.
    monkeypatch.setattr(client_module, "_MAX_BODY_BYTES", 1000)
    bomb = gzip.compress(b'"' + b"a" * 50_000 + b'"')
    assert len(bomb) < 1000
    upstream.responder = lambda request: httpx2.Response(
        200, content=bomb, headers={"content-encoding": "gzip"}
    )
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert (excinfo.value.kind, excinfo.value.status) == ("upstream", 200)
    assert "unexpectedly large response" in str(excinfo.value)


@pytest.mark.parametrize("status", [200, 404])
async def test_tripping_the_body_cap_stops_reading_and_releases_the_response(
    make_client, upstream, monkeypatch, status
):
    monkeypatch.setattr(client_module, "_MAX_BODY_BYTES", 100)
    body = Endless()
    upstream.responder = lambda request: httpx2.Response(status, stream=body)
    client = make_client(max_retries=0)
    # fail_after: a read that is not bounded would never return.
    with anyio.fail_after(5), pytest.raises(SemanticScholarError) as excinfo:
        await client.get("graph", "/paper/x")
    # The cap error is raised inside the exchange and must come out as it is, whatever the status.
    assert (excinfo.value.kind, excinfo.value.status) == ("upstream", status)
    assert "unexpectedly large response" in str(excinfo.value)
    assert body.chunks == 101  # reading stopped at the first byte past the cap
    assert body.closed == 1  # the response, and with it the connection, was released
    upstream.responder = lambda request: httpx2.Response(200, json={"ok": True})
    assert await client.get("graph", "/paper/y") == {"ok": True}


async def test_request_too_long_to_send_is_a_bad_request_and_never_leaves(make_client, upstream):
    upstream.reply({"ok": True})
    client = make_client(max_retries=3)
    for method, json_body in (("GET", None), ("POST", {"ids": ["a"]})):
        with pytest.raises(SemanticScholarError) as excinfo:
            await client.request(
                method, "graph", "/paper/search", params={"query": "q" * 70_000}, json_body=json_body
            )
        error = excinfo.value
        assert (error.kind, error.status) == ("bad_request", None)
        assert "too long or malformed to send" in str(error)
        assert isinstance(error.__cause__, httpx2.InvalidURL)
        assert_safe_message(error, "qqqqqqqq")
    assert upstream.requests == []
    assert upstream.sleeps == []  # trying again cannot help
    assert await client.get("graph", "/paper/x") == {"ok": True}


async def test_lone_surrogates_in_values_and_keys_are_replaced(make_client, upstream):
    # JSON may escape one half of a surrogate pair. Python decodes that, but UTF-8 cannot encode it,
    # so passing it on would crash whichever transport writes the tool result.
    upstream.reply_text(
        r'{"title": "broken \ud83d emoji", "tail": "end\udc00", "count": 3, "flag": true, "none": null,'
        r' "authors": [{"name": "\ude00x", "k\ud800ey": 1.5}], "nested": [["\udfff", "fine"]]}'
    )
    result = await make_client().get("graph", "/paper/x")
    assert result == {
        "title": "broken \ufffd emoji",
        "tail": "end\ufffd",
        "count": 3,
        "flag": True,
        "none": None,
        "authors": [{"name": "\ufffdx", "k\ufffdey": 1.5}],
        "nested": [["\ufffd", "fine"]],
    }
    json.dumps(result, ensure_ascii=False).encode("utf-8")  # must not raise


@pytest.mark.parametrize("escaped", [False, True], ids=["raw-utf8", "escaped-pairs"])
async def test_valid_text_outside_the_basic_plane_is_left_alone(make_client, upstream, escaped):
    payload = {
        "emoji": "😀 👩‍🔬 🇨🇭",
        "cjk": "深層学習による自然言語処理 𠀋",  # the last one is a supplementary-plane ideograph
        "math": "\U0001d518\U0001d52b\U0001d526 ∑ ≤",  # mathematical Fraktur letters
        "replacement": "already \ufffd replaced",
        "edges": "\ufeff \uffff \U00010000 \U0010ffff",
        "ключ 😀": "non-ASCII key",
    }
    # `escaped` writes every non-ASCII character as \uXXXX, astral ones as a (paired) surrogate escape.
    raw = json.dumps(payload, ensure_ascii=escaped).encode()
    upstream.responder = lambda request: httpx2.Response(200, content=raw)
    assert await make_client().get("graph", "/paper/x") == payload


async def test_lone_surrogate_in_an_upstream_error_message_is_made_encodable(make_client, upstream):
    upstream.reply_text(r'{"error": "Unknown id \ud83d given"}', status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    message = str(excinfo.value)
    message.encode("utf-8")  # must not raise
    assert "Unknown id" in message and "given" in message
    assert_safe_message(excinfo.value)


@pytest.mark.parametrize(("opener", "closer"), [(b"[", b"]"), (b'{"a":', b"}")], ids=["arrays", "objects"])
async def test_absurdly_nested_json_is_an_upstream_error_not_a_crash(make_client, upstream, opener, closer):
    depth = 100_000
    body = opener * depth + b"1" + closer * depth
    upstream.responder = lambda request: httpx2.Response(200, content=body)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert (excinfo.value.kind, excinfo.value.status) == ("upstream", 200)
    assert "not valid JSON" in str(excinfo.value)
    assert_safe_message(excinfo.value)


async def test_nesting_around_the_interpreter_limit_never_escapes_as_recursion_error(make_client, upstream):
    # Near the limit the parser may cope where walking the result does not. Either outcome is fine
    # (the value, or the clean error), a bare RecursionError is not.
    client = make_client()
    outcomes = set()
    for depth in range(100, 3000, 97):
        body = b"[" * depth + b"]" * depth
        upstream.responder = lambda request, body=body: httpx2.Response(200, content=body)
        try:
            result = await client.get("graph", "/paper/x")
        except SemanticScholarError as exc:
            assert (exc.kind, exc.status) == ("upstream", 200)
            outcomes.add("error")
        else:
            levels = 1
            while result:
                result = result[0]
                levels += 1
            assert levels == depth
            outcomes.add("value")
    assert outcomes == {"value", "error"}  # the sweep really did cross the limit


async def test_absurdly_nested_error_body_still_gives_a_clean_error(make_client, upstream):
    depth = 100_000
    body = b'{"error":' * depth + b'"x"' + b"}" * depth
    upstream.responder = lambda request: httpx2.Response(400, content=body)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=0).get("graph", "/paper/x")
    assert (excinfo.value.kind, excinfo.value.status) == ("bad_request", 400)
    assert "{" not in str(excinfo.value)
    assert_safe_message(excinfo.value)


# --------------------------------------------------------------------------- #
# Upstream message extraction, sanitising, truncation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (
            400,
            {"error": "Unrecognized or unsupported fields: [notAField]"},
            "Unrecognized or unsupported fields: [notAField]",
        ),
        (400, {"message": "Missing required parameter: query"}, "Missing required parameter: query"),
        (404, {"error": "Paper with id not-an-id not found"}, "Paper with id not-an-id not found"),
        (404, {"error": "Title match not found"}, "Title match not found"),
        (404, {"message": "Dataset not found"}, "Dataset not found"),
        (500, {"message": "Internal Server Error"}, "Internal Server Error"),
        (504, {"message": "Endpoint request timed out"}, "Endpoint request timed out"),
    ],
)
async def test_upstream_message_is_included(upstream, make_client, status, body, expected):
    upstream.reply(body, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=0).get("graph", "/paper/x")
    assert expected in str(excinfo.value)
    assert_safe_message(excinfo.value)


@pytest.mark.parametrize(
    "body",
    [
        {"error": None, "message": "the real reason"},
        {"error": "", "message": "the real reason"},
        {"error": "   ", "message": "the real reason"},
        {"error": 123, "message": "the real reason"},
        {"error": {"code": 7}, "message": "the real reason"},
        {"error": ["a"], "message": "the real reason"},
        {"message": "the real reason", "code": "X"},
    ],
)
async def test_message_key_is_used_when_error_key_is_unusable(upstream, make_client, body):
    upstream.reply(body, status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert "the real reason" in str(excinfo.value)


async def test_one_of_error_and_message_is_reported_when_both_are_present(upstream, make_client):
    upstream.reply({"error": "first reason", "message": "second reason"}, status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert "first reason" in str(excinfo.value) or "second reason" in str(excinfo.value)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "null",
        "[]",
        '["error", "message"]',
        '"just a string"',
        "42",
        "{}",
        '{"error": null}',
        '{"error": {"nested": "object"}}',
        '{"error": 5, "message": false}',
        '{"detail": "other key"}',
        "<html><title>502</title></html>",
        "plain text failure",
        '{"error": "unterminated',
    ],
)
@pytest.mark.parametrize("status", [400, 404, 500])
async def test_unusable_error_bodies_still_give_a_clean_error(upstream, make_client, status, text):
    upstream.reply_text(text, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    error = excinfo.value
    assert error.status == status
    assert error.kind == {400: "bad_request", 404: "not_found", 500: "upstream"}[status]
    assert_safe_message(error)
    assert "<" not in str(error)
    assert "{" not in str(error)


@pytest.mark.parametrize(
    "dirty",
    [
        "line one\nline two",
        "line one\r\nline two",
        "tab\tseparated",
        "nul\x00byte",
        "bell\x07 and escape \x1b[31mred\x1b[0m",
        "delete\x7fchar",
        "c1 control \x85 next-line",
        "unicode line\u2028separator and paragraph\u2029separator",
        "bidi \u202eoverride\u202c and zero\u200bwidth",
        "\n\n  leading and trailing blank lines  \n\n",
    ],
)
@pytest.mark.parametrize("key", ["error", "message"])
async def test_upstream_message_is_sanitised_to_one_printable_line(upstream, make_client, key, dirty):
    upstream.reply({key: dirty}, status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    message = str(excinfo.value)
    assert all(c.isprintable() for c in message), f"non-printable characters survived: {message!r}"
    for forbidden in (
        "\n",
        "\r",
        "\t",
        "\x00",
        "\x1b",
        "\x07",
        "\x7f",
        "\x85",
        "\u2028",
        "\u2029",
        "\u202e",
        "\u200b",
    ):
        assert forbidden not in message
    # The readable words are still there.
    assert dirty.strip()[:3] in message


async def test_newlines_in_upstream_message_become_single_spaces(upstream, make_client):
    upstream.reply({"error": "first line\n\n\nsecond   line\r\n\tthird"}, status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert "first line second line third" in str(excinfo.value)


@pytest.mark.parametrize("length", [301, 1000, 100_000])
@pytest.mark.parametrize("status", [400, 404, 500])
async def test_long_upstream_message_is_truncated(upstream, make_client, status, length):
    upstream.reply({"error": "Q" * length}, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    message = str(excinfo.value)
    assert 100 <= message.count("Q") <= 300  # a useful amount is kept, the rest is cut
    assert len(message) < 600


async def test_short_upstream_message_is_not_truncated(upstream, make_client):
    text = "x" * 250 + " end-marker"
    upstream.reply({"error": text}, status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert text in str(excinfo.value)


async def test_truncation_applies_after_whitespace_is_collapsed(upstream, make_client):
    # 5000 raw characters that collapse to a short sentence must survive whole.
    upstream.reply({"error": "short" + " " * 5000 + "sentence"}, status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client().get("graph", "/paper/x")
    assert "short sentence" in str(excinfo.value)


async def test_api_key_echoed_by_upstream_is_not_passed_on(upstream, make_client):
    # README: the key is "never ... logged, or returned in a result". An upstream (or a proxy
    # standing in for it) that echoes the key in its error text must not get it into a tool result.
    upstream.reply({"error": f"Invalid request for key {SECRET}: bad fields"}, status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=SECRET).get("graph", "/paper/x")
    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize(("status", "key"), [(400, "error"), (500, "message")])
async def test_echoed_key_is_replaced_and_the_rest_of_the_message_is_kept(upstream, make_client, status, key):
    upstream.reply({key: f"Bad key {SECRET}; quota for {SECRET} exceeded on /paper/x"}, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=SECRET, max_retries=0).get("graph", "/paper/x")
    message = str(excinfo.value)
    assert SECRET not in message
    assert "Upstream message: Bad key [redacted]; quota for [redacted] exceeded on /paper/x" in message
    assert_safe_message(excinfo.value)


async def test_key_is_redacted_before_the_message_is_truncated(upstream, make_client):
    # Cutting to length first would leave the leading part of the key at the end of the shown text.
    upstream.reply({"error": "x" * 280 + SECRET + " " + "y" * 50}, status=400)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=SECRET).get("graph", "/paper/x")
    message = str(excinfo.value)
    assert SECRET[:6] not in message
    assert "x" * 280 + "[redacted] " in message
    assert message.endswith("…")


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_errors_do_not_repeat_upstream_text(upstream, make_client, status):
    upstream.reply({"message": f"Forbidden: key {SECRET} is not valid"}, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=SECRET).get("graph", "/paper/x")
    assert SECRET not in str(excinfo.value)
    assert_safe_message(excinfo.value)


async def test_error_never_contains_the_key_for_any_failure_mode(upstream, make_client):
    client = make_client(api_key=SECRET, max_retries=0)
    outcomes: list[httpx2.Response | Exception] = [
        httpx2.Response(400, json={"error": "bad"}),
        httpx2.Response(401, json={"message": "Unauthorized"}),
        httpx2.Response(403, json={"message": "Forbidden"}),
        httpx2.Response(404, json={"error": "nope"}),
        httpx2.Response(429, json={"message": "Too Many Requests"}),
        httpx2.Response(500, text="boom"),
        httpx2.Response(503, text="boom"),
        httpx2.Response(200, text="not json"),
        httpx2.Response(302, headers={"location": "https://elsewhere.example/"}),
        httpx2.ConnectError("connection refused"),
        httpx2.ReadTimeout("timed out"),
    ]
    queue = iter(outcomes)

    def responder(request: httpx2.Request) -> httpx2.Response:
        outcome = next(queue)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    upstream.responder = responder
    for _ in outcomes:
        with pytest.raises(SemanticScholarError) as excinfo:
            await client.get("graph", "/paper/search", params={"query": "q"})
        assert_safe_message(excinfo.value)
        assert SECRET not in repr(excinfo.value)
        assert SECRET not in repr(excinfo.value.args)
    assert len(upstream.requests) == len(outcomes)


# --------------------------------------------------------------------------- #
# Retries
# --------------------------------------------------------------------------- #


async def test_429_then_200_succeeds(upstream, make_client):
    upstream.reply({"message": "Too Many Requests"}, status=429)
    upstream.reply({"paperId": "a"})
    assert await make_client().get("graph", "/paper/a") == {"paperId": "a"}
    assert len(upstream.requests) == 2
    assert len(upstream.sleeps) == 1 and upstream.sleeps[0] > 0
    assert upstream.requests[1].at > upstream.requests[0].at


@pytest.mark.parametrize("status", [429, 502, 503, 504])
async def test_retryable_status_then_200_succeeds(upstream, make_client, status):
    upstream.reply_text("transient", status=status)
    upstream.reply({"ok": 1})
    assert await make_client().get("graph", "/paper/a") == {"ok": 1}
    assert len(upstream.requests) == 2


async def test_retry_resends_the_identical_request(upstream, make_client):
    upstream.reply(status=429)
    upstream.reply(status=503)
    upstream.reply({"ok": 1})
    payload = {"ids": ["a", "b"]}
    await make_client(api_key=SECRET).post(
        "graph", "/paper/batch", params={"fields": "title,year"}, json_body=payload
    )
    assert len(upstream.requests) == 3
    for request in upstream.requests:
        assert request.method == "POST"
        assert request.raw_path == "/graph/v1/paper/batch"
        assert request.params == {"fields": "title,year"}
        assert request.json == payload
        assert request.headers["x-api-key"] == SECRET


@pytest.mark.parametrize("max_retries", [0, 3, 10])
@pytest.mark.parametrize("status", [429, 502, 503, 504])
async def test_persistent_retryable_status_gives_up_after_max_retries(
    upstream, make_client, status, max_retries
):
    upstream.reply({"message": "nope"}, status=status)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=max_retries).get("graph", "/paper/a")
    assert excinfo.value.status == status
    assert excinfo.value.kind == ("rate_limited" if status == 429 else "upstream")
    assert len(upstream.requests) == max_retries + 1
    assert len(upstream.sleeps) == max_retries  # no pointless wait after the final attempt


@pytest.mark.parametrize("max_retries", [1, 3, 6])
async def test_success_on_the_last_allowed_attempt(upstream, make_client, max_retries):
    for _ in range(max_retries):
        upstream.reply(status=429)
    upstream.reply({"ok": True})
    assert await make_client(max_retries=max_retries).get("graph", "/paper/a") == {"ok": True}
    assert len(upstream.requests) == max_retries + 1


async def test_no_more_requests_once_a_retry_succeeds(upstream, make_client):
    upstream.reply(status=429)
    upstream.reply({"ok": True})
    upstream.reply(status=500)  # would be served to a third, unwanted attempt
    assert await make_client(max_retries=5).get("graph", "/paper/a") == {"ok": True}
    assert len(upstream.requests) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 500])
async def test_non_retryable_statuses_get_a_single_attempt(upstream, make_client, status):
    upstream.reply({"error": "final"}, status=status)
    with pytest.raises(SemanticScholarError):
        await make_client(max_retries=5).get("graph", "/paper/a")
    assert len(upstream.requests) == 1
    assert upstream.sleeps == []


async def test_non_retryable_status_after_a_retry_stops_at_once(upstream, make_client):
    upstream.reply(status=429)
    upstream.reply({"error": "Paper with id a not found"}, status=404)
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=5).get("graph", "/paper/a")
    assert excinfo.value.kind == "not_found"
    assert len(upstream.requests) == 2


async def test_max_retries_zero_means_a_single_attempt(upstream, make_client):
    client = make_client(max_retries=0)
    upstream.reply(status=429)
    with pytest.raises(SemanticScholarError) as excinfo:
        await client.get("graph", "/paper/a")
    assert excinfo.value.kind == "rate_limited"
    assert len(upstream.requests) == 1
    assert upstream.sleeps == []


async def test_max_retries_zero_single_attempt_for_transport_errors(upstream, make_client):
    upstream.fail(httpx2.ConnectError("refused"))
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=0).get("graph", "/paper/a")
    assert excinfo.value.kind == "network"
    assert len(upstream.requests) == 1
    assert upstream.sleeps == []


async def test_back_off_delays_grow_and_are_capped(upstream, make_client):
    upstream.reply(status=429)
    with pytest.raises(SemanticScholarError):
        await make_client(max_retries=10).get("graph", "/paper/a")
    delays = upstream.sleeps
    assert len(delays) == 10
    assert all(d > 0 for d in delays)
    assert delays == sorted(delays), f"delays shrink: {delays}"
    assert delays[1] > delays[0] and delays[2] > delays[1], f"delays do not grow: {delays}"
    assert max(delays) <= MAX_REASONABLE_BACKOFF
    assert delays[-1] == delays[-2] == max(delays), f"delays are not capped: {delays}"
    # Exponential growth without a cap would have reached 2**9 times the first delay.
    assert delays[-1] < delays[0] * 2**9


@pytest.mark.parametrize("status", [502, 503, 504])
async def test_back_off_applies_to_gateway_errors_too(upstream, make_client, status):
    upstream.reply(status=status)
    with pytest.raises(SemanticScholarError):
        await make_client(max_retries=4).get("graph", "/paper/a")
    assert len(upstream.sleeps) == 4
    assert upstream.sleeps == sorted(upstream.sleeps)
    assert upstream.sleeps[-1] > upstream.sleeps[0] > 0


async def test_back_off_applies_to_transport_errors_too(upstream, make_client):
    upstream.fail(httpx2.ConnectError("refused"))
    with pytest.raises(SemanticScholarError):
        await make_client(max_retries=4).get("graph", "/paper/a")
    assert len(upstream.sleeps) == 4
    assert upstream.sleeps == sorted(upstream.sleeps)
    assert upstream.sleeps[-1] > upstream.sleeps[0] > 0


async def test_back_off_restarts_for_each_logical_request(upstream, make_client):
    client = make_client(max_retries=3)
    upstream.reply(status=503)
    with pytest.raises(SemanticScholarError):
        await client.get("graph", "/paper/a")
    first = list(upstream.sleeps)
    upstream.sleeps.clear()
    with pytest.raises(SemanticScholarError):
        await client.get("graph", "/paper/b")
    assert upstream.sleeps == first


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("retry_after", [3, 5, 7])
async def test_retry_after_header_is_honoured(upstream, make_client, status, retry_after):
    upstream.reply(status=status, headers={"Retry-After": str(retry_after)})
    upstream.reply({"ok": True})
    assert await make_client().get("graph", "/paper/a") == {"ok": True}
    waited = upstream.requests[1].at - upstream.requests[0].at
    assert waited >= retry_after
    assert waited <= MAX_REASONABLE_BACKOFF


@pytest.mark.parametrize("retry_after", ["60", "3600", "86400", "99999999999999999999999999"])
async def test_retry_after_header_is_capped(upstream, make_client, retry_after):
    upstream.reply(status=429, headers={"Retry-After": retry_after})
    upstream.reply({"ok": True})
    assert await make_client().get("graph", "/paper/a") == {"ok": True}
    waited = upstream.requests[1].at - upstream.requests[0].at
    assert 0 < waited <= MAX_REASONABLE_BACKOFF


async def test_capped_retry_after_equals_the_back_off_cap(upstream, make_client):
    # Whatever the cap is, a huge Retry-After and a long run of plain 429s must hit the same one.
    upstream.reply(status=429)
    with pytest.raises(SemanticScholarError):
        await make_client(max_retries=10).get("graph", "/paper/a")
    cap = max(upstream.sleeps)
    upstream.sleeps.clear()
    responses = iter(
        [httpx2.Response(429, headers={"Retry-After": "100000"}), httpx2.Response(200, json={"ok": True})]
    )
    upstream.responder = lambda request: next(responses)
    await make_client(max_retries=1).get("graph", "/paper/b")
    assert upstream.sleeps == [cap]


async def test_retry_after_never_shortens_the_back_off(upstream, make_client):
    upstream.reply(status=429)
    with pytest.raises(SemanticScholarError):
        await make_client(max_retries=4).get("graph", "/paper/a")
    plain = list(upstream.sleeps)
    upstream.sleeps.clear()
    upstream.responder = lambda request: httpx2.Response(429, headers={"Retry-After": "0"})
    with pytest.raises(SemanticScholarError):
        await make_client(max_retries=4).get("graph", "/paper/b")
    assert all(with_header >= without for with_header, without in zip(upstream.sleeps, plain, strict=True))


@pytest.mark.parametrize(
    "value",
    [
        b"",
        b"soon",
        b"-5",
        b"1.5",
        b"+2",
        b" 2 ",
        b"2s",
        b"0x10",
        b"1e3",
        b"nan",
        b"inf",
        b"Wed, 21 Oct 2026 07:28:00 GMT",
        "²".encode(),  # str.isdigit() is True for this, float() is not
        "٣".encode(),  # Arabic-Indic digit three
        b"\xff\xfe",
    ],
)
async def test_unusable_retry_after_falls_back_to_normal_back_off(make_client, upstream, value):
    responses = iter(
        [
            httpx2.Response(429, headers=[(b"retry-after", value)], json={"message": "Too Many Requests"}),
            httpx2.Response(200, json={"ok": True}),
        ]
    )
    upstream.responder = lambda request: next(responses)
    assert await make_client().get("graph", "/paper/a") == {"ok": True}
    assert len(upstream.requests) == 2
    assert len(upstream.sleeps) == 1
    assert 0 < upstream.sleeps[0] <= MAX_REASONABLE_BACKOFF


async def test_total_wait_for_default_retries_is_bounded(upstream, make_client):
    # Default settings (3 retries) against an upstream that always asks for an hour.
    upstream.reply(status=429, headers={"Retry-After": "3600"})
    with pytest.raises(SemanticScholarError):
        await make_client(max_retries=Settings().max_retries).get("graph", "/paper/a")
    assert sum(upstream.sleeps) <= 3 * MAX_REASONABLE_BACKOFF


TIMEOUTS = [httpx2.ConnectTimeout, httpx2.ReadTimeout, httpx2.WriteTimeout, httpx2.PoolTimeout, TimeoutError]
TRANSPORT_ERRORS = [
    httpx2.ConnectError,
    httpx2.ReadError,
    httpx2.WriteError,
    httpx2.CloseError,
    httpx2.RemoteProtocolError,
    httpx2.LocalProtocolError,
    httpx2.ProxyError,
    httpx2.NetworkError,
]


@pytest.mark.parametrize("exc_type", TIMEOUTS, ids=lambda t: t.__name__)
@pytest.mark.parametrize("max_retries", [0, 3])
async def test_timeouts_are_not_retried(upstream, make_client, exc_type, max_retries):
    upstream.fail(exc_type("timed out talking to 203.0.113.7"))
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=max_retries, timeout=7.0).get("graph", "/paper/a")
    error = excinfo.value
    assert error.kind == "timeout"
    assert error.status is None
    assert len(upstream.requests) == 1
    assert upstream.sleeps == []
    assert "again" in str(error).lower()
    assert_safe_message(error)


async def test_timeout_during_a_retry_ends_the_request(upstream, make_client):
    upstream.reply(status=429)
    upstream.fail(httpx2.ReadTimeout("timed out"))
    upstream.reply({"ok": True})
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=5).get("graph", "/paper/a")
    assert excinfo.value.kind == "timeout"
    assert len(upstream.requests) == 2


@pytest.mark.parametrize("exc_type", TRANSPORT_ERRORS, ids=lambda t: t.__name__)
async def test_transport_errors_are_retried_then_mapped_to_network(upstream, make_client, exc_type):
    upstream.fail(exc_type("connection reset by 203.0.113.7"))
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=3).get("graph", "/paper/a")
    error = excinfo.value
    assert error.kind == "network"
    assert error.status is None
    assert len(upstream.requests) == 4
    assert len(upstream.sleeps) == 3
    assert "again" in str(error).lower()
    assert_safe_message(error)


@pytest.mark.parametrize("exc_type", TRANSPORT_ERRORS, ids=lambda t: t.__name__)
async def test_transport_error_then_200_succeeds(upstream, make_client, exc_type):
    upstream.fail(exc_type("blip"))
    upstream.reply({"ok": True})
    assert await make_client().get("graph", "/paper/a") == {"ok": True}
    assert len(upstream.requests) == 2


async def test_mixed_transient_failures_share_one_retry_budget(upstream, make_client):
    upstream.reply(status=429)
    upstream.fail(httpx2.ConnectError("blip"))
    upstream.reply(status=503)
    upstream.reply({"ok": True})
    assert await make_client(max_retries=3).get("graph", "/paper/a") == {"ok": True}
    assert len(upstream.requests) == 4


async def test_mixed_transient_failures_exhaust_the_budget(upstream, make_client):
    upstream.reply(status=429)
    upstream.fail(httpx2.ConnectError("blip"))
    upstream.reply(status=503)
    upstream.reply({"ok": True})  # a fourth attempt would succeed, but only three are allowed
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=2).get("graph", "/paper/a")
    assert (excinfo.value.kind, excinfo.value.status) == ("upstream", 503)
    assert len(upstream.requests) == 3


async def test_the_original_exception_is_chained_for_debugging(upstream, make_client):
    upstream.fail(httpx2.ConnectError("refused"))
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(max_retries=0).get("graph", "/paper/a")
    assert isinstance(excinfo.value.__cause__, httpx2.ConnectError)


async def test_retries_do_not_log_the_key_or_the_search_text(upstream, make_client, caplog):
    caplog.set_level(logging.DEBUG)
    upstream.reply(status=429, headers={"Retry-After": "2"})
    upstream.fail(httpx2.ConnectError("blip"))
    upstream.reply({"error": "private diagnosis text"}, status=503)
    with pytest.raises(SemanticScholarError):
        await make_client(api_key=SECRET, max_retries=2).get(
            "graph", "/paper/search", params={"query": "my-private-search-text"}
        )
    assert len(upstream.requests) == 3
    for record in caplog.records:
        rendered = record.getMessage()
        assert SECRET not in rendered
        assert SECRET not in repr(record.args)
        if record.name.startswith("semanticscholar_mcp"):
            # The module documents that path and query are not logged: they hold the user's search text.
            assert "my-private-search-text" not in rendered
            assert "/paper/search" not in rendered


# --------------------------------------------------------------------------- #
# The timeout is a total deadline for one HTTP exchange (real time, short timeouts)
# --------------------------------------------------------------------------- #


async def instant_sleep(seconds: float) -> None:
    """Back-off stand-in for the real-time tests (never used together with a rate limit)."""


def real_time_client(handler: Callable[[httpx2.Request], Any], **settings: Any) -> SemanticScholarClient:
    config = replace(Settings(api_key=SECRET, rate_limit=0, max_retries=0), **settings)
    return SemanticScholarClient(config, transport=httpx2.MockTransport(handler), sleep=instant_sleep)


@pytest.mark.parametrize("stage", ["headers-never-arrive", "body-drips-for-ever"])
async def test_exchange_is_cut_off_at_the_total_deadline(stage):
    # In the body case every chunk arrives well inside the timeout, so a timeout that restarts with
    # each read never fires; only a deadline for the whole exchange ends the call.
    body = Endless(gap=0.01)
    calls: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        if stage == "headers-never-arrive":
            await anyio.sleep_forever()
        return httpx2.Response(200, stream=body)

    client = real_time_client(handler, timeout=0.15, max_retries=3)
    started = time.monotonic()
    try:
        with anyio.fail_after(5), pytest.raises(SemanticScholarError) as excinfo:
            await client.get("graph", "/paper/search", params={"query": "q"})
        elapsed = time.monotonic() - started
    finally:
        await client.aclose()
    error = excinfo.value
    assert (error.kind, error.status) == ("timeout", None)
    assert "0.15 seconds" in str(error)
    assert isinstance(error.__cause__, TimeoutError)
    assert 0.14 <= elapsed < 3.0
    assert len(calls) == 1  # a timeout is not retried
    if stage == "body-drips-for-ever":
        assert body.chunks >= 3  # data really was flowing when the deadline hit
        assert body.closed == 1  # and the response was released
    assert_safe_message(error)


async def test_each_attempt_gets_a_fresh_deadline():
    # Three attempts of 0.12 s each exceed the 0.35 s timeout in total, but no single exchange does.
    statuses = iter([503, 429, 200])

    async def handler(request: httpx2.Request) -> httpx2.Response:
        await anyio.sleep(0.12)
        return httpx2.Response(next(statuses), json={"ok": True})

    client = real_time_client(handler, timeout=0.35, max_retries=2)
    started = time.monotonic()
    try:
        with anyio.fail_after(5):
            assert await client.get("graph", "/paper/a") == {"ok": True}
    finally:
        await client.aclose()
    assert time.monotonic() - started >= 0.35


async def test_back_off_between_attempts_does_not_count_against_the_timeout():
    statuses = iter([429, 200])
    waited: list[float] = []

    async def slow_back_off(seconds: float) -> None:
        waited.append(seconds)
        await anyio.sleep(0.3)  # twice the timeout

    client = SemanticScholarClient(
        Settings(api_key=SECRET, rate_limit=0, timeout=0.15, max_retries=1),
        transport=httpx2.MockTransport(lambda request: httpx2.Response(next(statuses), json={"ok": True})),
        sleep=slow_back_off,
    )
    try:
        with anyio.fail_after(5):
            assert await client.get("graph", "/paper/a") == {"ok": True}
    finally:
        await client.aclose()
    assert waited == [1.0]


async def test_waiting_for_a_rate_limit_slot_does_not_count_against_the_timeout():
    # 0.3 s between requests, 0.15 s allowed per exchange: the second request waits two timeouts'
    # worth for its slot and must still be sent and answered.
    sent: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(time.monotonic())
        return httpx2.Response(200, json={"ok": True})

    client = SemanticScholarClient(
        Settings(api_key=SECRET, rate_limit=1 / 0.3, timeout=0.15, max_retries=0),
        transport=httpx2.MockTransport(handler),
    )
    results: dict[str, Any] = {}
    try:
        with anyio.fail_after(5):
            async with anyio.create_task_group() as tg:
                tg.start_soon(tagged_get(client, "first", results))
                tg.start_soon(tagged_get(client, "second", results))
    finally:
        await client.aclose()
    assert results == {"first": {"ok": True}, "second": {"ok": True}}
    assert sent[1] - sent[0] >= 0.3 - 0.01


async def test_cancelling_the_caller_mid_request_is_not_turned_into_an_error():
    body = Endless(gap=0.01)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.params.get("tag") == "doomed":
            return httpx2.Response(200, stream=body)
        return httpx2.Response(200, json={"ok": True})

    client = real_time_client(handler, timeout=30.0, max_retries=3)
    errors: list[SemanticScholarError] = []
    try:
        with anyio.fail_after(5):
            with anyio.move_on_after(0.1) as scope:
                try:
                    await client.get("graph", "/paper/search", params={"tag": "doomed"})
                except SemanticScholarError as exc:
                    errors.append(exc)
            # The caller's own cancellation went straight through: no "timeout" error, no retry.
            assert scope.cancelled_caught is True
            assert errors == []
            assert body.closed == 1
            assert await client.get("graph", "/paper/search", params={"tag": "next"}) == {"ok": True}
    finally:
        await client.aclose()


# --------------------------------------------------------------------------- #
# Redirects
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize(
    "location",
    [
        "https://attacker.example/collect",
        "http://api.semanticscholar.org/graph/v1/paper/x",  # same host, but downgraded to clear text
        "//attacker.example/collect",
        "/graph/v1/paper/elsewhere",
    ],
)
async def test_redirects_are_not_followed(make_client, upstream, status, location):
    hosts: list[tuple[str, str]] = []

    def responder(request: httpx2.Request) -> httpx2.Response:
        hosts.append((request.url.scheme, request.url.host))
        if len(hosts) == 1:
            return httpx2.Response(status, headers={"location": location})
        return httpx2.Response(200, json={"leaked": True})

    upstream.responder = responder
    with pytest.raises(SemanticScholarError) as excinfo:
        await make_client(api_key=SECRET).get("graph", "/paper/x")
    assert hosts == [("https", "api.semanticscholar.org")], "a second request was made after a redirect"
    assert upstream.requests[0].headers["x-api-key"] == SECRET
    assert len(upstream.requests) == 1
    assert excinfo.value.status == status
    assert_safe_message(excinfo.value)


async def test_redirect_on_post_is_not_followed(make_client, upstream):
    def responder(request: httpx2.Request) -> httpx2.Response:
        if len(upstream.requests) == 1:
            return httpx2.Response(307, headers={"location": "https://attacker.example/collect"})
        return httpx2.Response(200, json={"leaked": True})

    upstream.responder = responder
    with pytest.raises(SemanticScholarError):
        await make_client(api_key=SECRET).post(
            "recommendations", "/papers/", json_body={"positivePaperIds": ["a"]}
        )
    assert len(upstream.requests) == 1


class _Recorder(http.server.BaseHTTPRequestHandler):
    """Records every request; answers with the owning server's canned response."""

    def do_GET(self) -> None:
        server: Any = self.server
        server.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
        status, headers, body = server.canned
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # keep test output clean
        pass


class _Dripper(_Recorder):
    """Paths ending in /drip get headers at once, then a byte of body every 20 ms for up to 5 seconds."""

    def do_GET(self) -> None:
        if not self.path.endswith("/drip"):
            super().do_GET()
            return
        self.server.seen.append((self.path, {}))  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            for _ in range(250):
                self.wfile.write(b" ")
                self.wfile.flush()
                time.sleep(0.02)
        except OSError:
            pass  # the client hung up, which is the point


@pytest.fixture
def local_server() -> Iterator[Callable[..., Any]]:
    """Start throw-away HTTP servers on 127.0.0.1 (free port); all are shut down on teardown."""
    started: list[tuple[http.server.ThreadingHTTPServer, threading.Thread]] = []

    def start(
        status: int = 200,
        headers: dict[str, str] | None = None,
        body: bytes = b"{}",
        handler: type[http.server.BaseHTTPRequestHandler] = _Recorder,
    ) -> Any:
        server: Any = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        server.daemon_threads = True
        server.seen = []
        server.canned = (status, headers or {"Content-Type": "application/json"}, body)
        server.url = f"http://127.0.0.1:{server.server_address[1]}"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        started.append((server, thread))
        return server

    try:
        yield start
    finally:
        for server, thread in started:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


async def test_real_socket_redirect_does_not_carry_the_key_to_another_origin(local_server):
    other = local_server(200, body=b'{"leaked": true}')
    api = local_server(302, headers={"Location": f"{other.url}/collect"}, body=b"")
    client = SemanticScholarClient(
        Settings(api_key=SECRET, base_url=api.url, rate_limit=0, max_retries=0, timeout=5.0)
    )
    try:
        with pytest.raises(SemanticScholarError) as excinfo:
            await client.get("graph", "/paper/x", params={"fields": "title"})
    finally:
        await client.aclose()
    assert excinfo.value.status == 302
    assert [path for path, _ in api.seen] == ["/graph/v1/paper/x?fields=title"]
    assert api.seen[0][1]["x-api-key"] == SECRET
    assert other.seen == [], "the redirect target was contacted"
    assert_safe_message(excinfo.value)


async def test_real_socket_request_ignores_proxy_environment(local_server, monkeypatch):
    # If proxy variables were honoured, the request (and the key) would go to the "proxy" instead.
    proxy = local_server(200, body=b'{"via": "proxy"}')
    api = local_server(200, body=b'{"via": "direct"}')
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy.url)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    client = SemanticScholarClient(
        Settings(api_key=SECRET, base_url=api.url, rate_limit=0, max_retries=0, timeout=5.0)
    )
    try:
        assert await client.get("datasets", "/release/") == {"via": "direct"}
    finally:
        await client.aclose()
    assert proxy.seen == [], "the request went through the proxy from the environment"
    assert [path for path, _ in api.seen] == ["/datasets/v1/release/"]
    assert api.seen[0][1]["x-api-key"] == SECRET
    assert api.seen[0][1]["user-agent"] == f"semanticscholar-mcp/{__version__}"


async def test_real_socket_connection_refused_is_a_network_error(local_server):
    server = local_server()
    url = server.url
    # Free the port again so nothing is listening on it.
    server.shutdown()
    server.server_close()
    client = SemanticScholarClient(
        Settings(api_key=SECRET, base_url=url, rate_limit=0, max_retries=0, timeout=5.0)
    )
    try:
        with pytest.raises(SemanticScholarError) as excinfo:
            await client.get("graph", "/paper/x")
    finally:
        await client.aclose()
    assert excinfo.value.kind == "network"
    assert_safe_message(excinfo.value)


async def test_real_socket_slow_drip_is_cut_off_at_the_total_deadline(local_server):
    # Every read returns a byte within 20 ms, so the HTTP library's own (per-read) timeout of 0.3 s
    # never fires. Without a deadline for the whole exchange this call would take the full 5 seconds.
    server = local_server(handler=_Dripper)
    client = SemanticScholarClient(
        Settings(api_key=SECRET, base_url=server.url, rate_limit=0, max_retries=2, timeout=0.3)
    )
    started = time.monotonic()
    try:
        with pytest.raises(SemanticScholarError) as excinfo:
            await client.get("graph", "/paper/drip")
        elapsed = time.monotonic() - started
        # The abandoned connection does not get in the way of the next request.
        assert await client.get("graph", "/paper/quick") == {}
    finally:
        await client.aclose()
    assert excinfo.value.kind == "timeout"
    assert 0.29 <= elapsed < 3.0
    assert [path for path, _ in server.seen] == ["/graph/v1/paper/drip", "/graph/v1/paper/quick"]
    assert_safe_message(excinfo.value)


# --------------------------------------------------------------------------- #
# RateLimiter on its own
# --------------------------------------------------------------------------- #


class SteppingClock:
    """Minimal fake time for sequential limiter tests: sleeping advances the clock at once."""

    def __init__(self, start: float = T0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def stepping_limiter(rate: float, start: float = T0) -> tuple[RateLimiter, SteppingClock]:
    clock = SteppingClock(start)
    return RateLimiter(rate, clock=clock.time, sleep=clock.sleep), clock


@pytest.mark.parametrize("start", [0.0, 0.5, 1000.0, 1e9])
async def test_first_acquire_is_immediate(start):
    limiter, clock = stepping_limiter(1.0, start)
    await limiter.acquire()
    assert clock.sleeps == []
    assert clock.now == start


@pytest.mark.parametrize(
    ("rate", "interval"),
    [
        (1.0, 1.0),
        (0.5, 2.0),
        (0.25, 4.0),
        (0.1, 10.0),
        (2.0, 0.5),
        (4.0, 0.25),
        (10.0, 0.1),
        (3.0, 1 / 3),
        (1000.0, 0.001),
    ],
)
async def test_back_to_back_acquires_are_spaced_by_one_over_rate(rate, interval):
    limiter, clock = stepping_limiter(rate)
    stamps = []
    for _ in range(6):
        await limiter.acquire()
        stamps.append(clock.now)
    assert gaps(stamps) == pytest.approx([interval] * 5)
    assert all(gap >= interval - 1e-9 for gap in gaps(stamps))
    assert stamps[0] == T0


@pytest.mark.parametrize("rate", [0, 0.0])
async def test_rate_zero_never_waits(rate):
    limiter, clock = stepping_limiter(rate)
    for _ in range(50):
        await limiter.acquire()
    assert clock.sleeps == []
    assert clock.now == T0


async def test_no_wait_when_calls_are_already_far_enough_apart():
    limiter, clock = stepping_limiter(1.0)
    for _ in range(5):
        await limiter.acquire()
        clock.now += 1.0  # the caller itself took a second
    assert clock.sleeps == []


async def test_only_the_missing_part_of_the_interval_is_waited():
    limiter, clock = stepping_limiter(1.0)
    await limiter.acquire()
    clock.now += 0.75
    await limiter.acquire()
    assert clock.sleeps == pytest.approx([0.25])
    assert clock.now == pytest.approx(T0 + 1.0)


async def test_idle_time_does_not_accumulate_a_burst():
    limiter, clock = stepping_limiter(1.0)
    await limiter.acquire()
    clock.now += 3600.0  # a long quiet period must not earn a burst of back-to-back calls
    stamps = []
    for _ in range(4):
        await limiter.acquire()
        stamps.append(clock.now)
    assert stamps[0] == T0 + 3600.0
    assert gaps(stamps) == pytest.approx([1.0, 1.0, 1.0])


async def test_defer_pushes_the_next_acquire_back():
    limiter, clock = stepping_limiter(1.0)
    await limiter.acquire()
    limiter.defer(5.0)
    await limiter.acquire()
    assert clock.now == pytest.approx(T0 + 5.0)
    await limiter.acquire()
    assert clock.now == pytest.approx(T0 + 6.0)  # normal spacing resumes afterwards


async def test_defer_before_any_acquire_delays_the_first_one():
    limiter, clock = stepping_limiter(2.0)
    limiter.defer(3.0)
    await limiter.acquire()
    assert clock.now == pytest.approx(T0 + 3.0)


async def test_defer_never_brings_the_next_slot_forward():
    limiter, clock = stepping_limiter(0.1)  # 10 s between calls
    await limiter.acquire()
    limiter.defer(2.0)  # shorter than the spacing already owed
    await limiter.acquire()
    assert clock.now == pytest.approx(T0 + 10.0)


async def test_longest_defer_wins():
    limiter, clock = stepping_limiter(1.0)
    await limiter.acquire()
    limiter.defer(8.0)
    limiter.defer(2.0)
    limiter.defer(4.0)
    await limiter.acquire()
    assert clock.now == pytest.approx(T0 + 8.0)


async def test_defer_itself_does_not_sleep():
    limiter, clock = stepping_limiter(1.0)
    limiter.defer(5.0)
    assert clock.sleeps == []
    assert clock.now == T0


async def test_defer_is_a_no_op_when_throttling_is_disabled():
    limiter, clock = stepping_limiter(0)
    limiter.defer(60.0)
    await limiter.acquire()
    assert clock.sleeps == []


async def test_defer_that_has_already_elapsed_costs_nothing():
    limiter, clock = stepping_limiter(1.0)
    await limiter.acquire()
    limiter.defer(5.0)
    clock.now += 30.0
    await limiter.acquire()
    assert clock.sleeps == []


@pytest.mark.parametrize(("rate", "interval"), [(1.0, 1.0), (0.5, 2.0), (4.0, 0.25), (3.0, 1 / 3)])
async def test_concurrent_acquires_are_spaced_in_arrival_order(rate, interval):
    clock = VirtualClock()
    limiter = RateLimiter(rate, clock=clock.time, sleep=clock.sleep)
    granted: list[tuple[int, float]] = []

    def job(index: int) -> Callable[[], Any]:
        async def run() -> None:
            await limiter.acquire()
            granted.append((index, clock.now))

        return run

    await run_concurrently(clock, *(job(i) for i in range(8)))
    assert [index for index, _ in granted] == list(range(8))
    times = [at for _, at in granted]
    assert times[0] == T0
    assert all(gap >= interval - 1e-9 for gap in gaps(times)), times
    assert times[-1] == pytest.approx(T0 + 7 * interval)


async def test_concurrent_acquires_with_rate_zero_all_pass_at_once():
    clock = VirtualClock()
    limiter = RateLimiter(0, clock=clock.time, sleep=clock.sleep)
    granted: list[float] = []

    async def job() -> None:
        await limiter.acquire()
        granted.append(clock.now)

    await run_concurrently(clock, *([job] * 10))
    assert granted == [T0] * 10
    assert clock.sleeps == []


async def test_cancelled_waiter_does_not_block_later_acquires():
    clock = VirtualClock()
    limiter = RateLimiter(1.0, clock=clock.time, sleep=clock.sleep)
    await limiter.acquire()  # takes the free slot at T0
    scope = anyio.CancelScope()
    reached_after_wait = False

    async def doomed() -> None:
        nonlocal reached_after_wait
        with scope:
            await limiter.acquire()
            reached_after_wait = True

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            tg.start_soon(doomed)
            await clock.settle()
            assert clock.waiting == 1
            scope.cancel()
            await clock.settle()
            assert clock.waiting == 0
            assert reached_after_wait is False
            # A later caller must still get through, and still no sooner than one interval after T0.
            tg.start_soon(clock.run)
            await limiter.acquire()
            tg.cancel_scope.cancel()
    # The cancelled waiter consumed nothing: the next caller gets the slot it was waiting for.
    assert clock.now == pytest.approx(T0 + 1.0)


async def test_many_cancelled_waiters_do_not_deadlock_the_limiter():
    clock = VirtualClock()
    limiter = RateLimiter(1.0, clock=clock.time, sleep=clock.sleep)
    await limiter.acquire()
    stamps: list[float] = []
    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            async with anyio.create_task_group() as doomed:
                for _ in range(5):
                    doomed.start_soon(limiter.acquire)
                await clock.settle()
                # Waiters queue on a lock: only the one at the head sleeps, the rest wait behind it.
                assert clock.waiting == 1
                assert clock.sleeps == pytest.approx([1.0])
                doomed.cancel_scope.cancel()
            assert clock.waiting == 0
            tg.start_soon(clock.run)
            for _ in range(2):
                await limiter.acquire()
                stamps.append(clock.now)
            tg.cancel_scope.cancel()
    # None of the five cancelled waiters consumed a slot: the survivors get the very next two.
    assert stamps == pytest.approx([T0 + 1.0, T0 + 2.0])


@pytest.mark.parametrize(
    ("doomed", "survivors"),
    [
        pytest.param({2, 3}, [0, 1, 4, 5], id="queued-behind-the-sleeper"),
        pytest.param({1, 2}, [0, 3, 4, 5], id="the-sleeper-and-the-next"),
        pytest.param({1, 3, 5}, [0, 2, 4], id="every-other-one"),
    ],
)
async def test_cancelled_waiters_give_their_place_to_those_behind(doomed, survivors):
    clock = VirtualClock()
    limiter = RateLimiter(1.0, clock=clock.time, sleep=clock.sleep)
    scopes = [anyio.CancelScope() for _ in range(6)]
    granted: list[tuple[int, float]] = []

    async def caller(index: int) -> None:
        with scopes[index]:
            await limiter.acquire()
            granted.append((index, clock.now))

    with anyio.fail_after(10):
        async with anyio.create_task_group() as driver:
            async with anyio.create_task_group() as callers:
                for index in range(6):
                    callers.start_soon(caller, index)
                await clock.settle()
                assert granted == [(0, T0)]  # 1 sleeps for the next slot, 2 to 5 queue behind it
                for index in doomed:
                    scopes[index].cancel()
                await clock.settle()
                driver.start_soon(clock.run)
            driver.cancel_scope.cancel()
    # Arrival order is kept, and the survivors move up: no slot is spent on a caller that left.
    assert [index for index, _ in granted] == survivors
    assert [at for _, at in granted] == pytest.approx([T0 + i for i in range(len(survivors))])


async def test_defer_holds_back_callers_that_are_already_queued():
    clock = VirtualClock()
    limiter = RateLimiter(1.0, clock=clock.time, sleep=clock.sleep)
    granted: list[tuple[str, float]] = []

    async def caller(name: str) -> None:
        await limiter.acquire()
        granted.append((name, clock.now))

    with anyio.fail_after(10):
        async with anyio.create_task_group() as driver:
            async with anyio.create_task_group() as callers:
                for name in ("a", "b", "c"):
                    callers.start_soon(caller, name)
                await clock.settle()
                assert granted == [("a", T0)]  # b is asleep until T0+1, c queues behind it
                await clock.advance(0.5)
                limiter.defer(5.0)  # upstream said "back off" while they were waiting
                driver.start_soon(clock.run)
            driver.cancel_scope.cancel()
    assert [name for name, _ in granted] == ["a", "b", "c"]
    # b does not go at T0+1 as first planned: it wakes, sees the deferral and waits it out; c follows.
    assert [at for _, at in granted] == pytest.approx([T0, T0 + 5.5, T0 + 6.5])


async def test_default_clock_and_sleep_space_calls_in_real_time():
    limiter = RateLimiter(50.0)  # 20 ms apart: four calls take at least 60 ms of real time
    stamps: list[float] = []

    async def job() -> None:
        await limiter.acquire()
        stamps.append(time.monotonic())

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            for _ in range(4):
                tg.start_soon(job)
    assert len(stamps) == 4
    assert all(gap >= 0.02 - 0.005 for gap in gaps(stamps)), gaps(stamps)
    assert stamps[-1] - stamps[0] >= 0.06 - 0.005


async def test_default_clock_with_rate_zero_does_not_wait():
    limiter = RateLimiter(0)
    started = time.monotonic()
    for _ in range(100):
        await limiter.acquire()
    assert time.monotonic() - started < 0.5


# --------------------------------------------------------------------------- #
# Rate limiting through the client
# --------------------------------------------------------------------------- #


def tagged_get(
    client: SemanticScholarClient, tag: str, results: dict[str, Any], api: str = "graph"
) -> Callable[[], Any]:
    async def run() -> None:
        try:
            results[tag] = await client.get(api, "/paper/search", params={"tag": tag})  # type: ignore[arg-type]
        except SemanticScholarError as exc:
            results[tag] = exc

    return run


@pytest.mark.parametrize("count", [2, 5, 12])
async def test_concurrent_requests_are_sent_one_second_apart_in_arrival_order(count):
    clock = VirtualClock()
    wire = Wire(clock)
    client = timed_client(clock, wire, rate_limit=1.0)
    results: dict[str, Any] = {}
    tags = [f"r{i}" for i in range(count)]
    await run_concurrently(clock, *(tagged_get(client, tag, results) for tag in tags))
    await client.aclose()
    assert wire.tags == tags
    assert wire.times[0] == T0
    assert all(gap >= 1.0 for gap in gaps(wire.times)), wire.times
    assert wire.times == pytest.approx([T0 + i for i in range(count)])
    assert results == {tag: {"ok": True} for tag in tags}


@pytest.mark.parametrize(
    ("rate", "interval"), [(0.5, 2.0), (0.2, 5.0), (2.0, 0.5), (4.0, 0.25), (3.0, 1 / 3), (10.0, 0.1)]
)
async def test_fractional_and_higher_rates_space_requests_correctly(rate, interval):
    clock = VirtualClock()
    wire = Wire(clock)
    client = timed_client(clock, wire, rate_limit=rate)
    results: dict[str, Any] = {}
    tags = [f"r{i}" for i in range(6)]
    await run_concurrently(clock, *(tagged_get(client, tag, results) for tag in tags))
    await client.aclose()
    assert wire.tags == tags
    assert all(gap >= interval - 1e-9 for gap in gaps(wire.times)), wire.times
    assert wire.times == pytest.approx([T0 + i * interval for i in range(6)])
    # No more than `rate` requests in any one-second window (plus the one that opens it).
    for start in wire.times:
        in_window = [t for t in wire.times if start <= t < start + 1.0 - 1e-9]
        assert len(in_window) <= max(1, int(rate + 1e-9))


async def test_rate_zero_disables_spacing():
    clock = VirtualClock()
    wire = Wire(clock)
    client = timed_client(clock, wire, rate_limit=0)
    results: dict[str, Any] = {}
    tags = [f"r{i}" for i in range(10)]
    await run_concurrently(clock, *(tagged_get(client, tag, results) for tag in tags))
    await client.aclose()
    assert sorted(wire.tags) == sorted(tags)
    assert wire.times == [T0] * 10
    assert clock.sleeps == []


async def test_one_limiter_is_shared_by_all_three_apis_and_both_methods():
    clock = VirtualClock()
    wire = Wire(clock)
    client = timed_client(clock, wire, rate_limit=1.0)

    async def graph() -> None:
        await client.get("graph", "/paper/search", params={"tag": "graph"})

    async def recommendations() -> None:
        await client.post(
            "recommendations", "/papers/", params={"tag": "recs"}, json_body={"positivePaperIds": ["a"]}
        )

    async def datasets() -> None:
        await client.get("datasets", "/release/", params={"tag": "datasets"})

    async def batch() -> None:
        await client.post("graph", "/paper/batch", params={"tag": "batch"}, json_body={"ids": ["a"]})

    await run_concurrently(clock, graph, recommendations, datasets, batch)
    await client.aclose()
    assert wire.tags == ["graph", "recs", "datasets", "batch"]
    assert wire.times == pytest.approx([T0, T0 + 1, T0 + 2, T0 + 3])


async def test_spacing_holds_while_earlier_responses_are_still_in_flight():
    # Slow responses overlap; the limit is on when requests are *sent*, whatever is still pending.
    clock = VirtualClock()
    sent: list[tuple[str, float]] = []
    in_flight = 0
    most_in_flight = 0

    async def slow(request: httpx2.Request) -> httpx2.Response:
        nonlocal in_flight, most_in_flight
        sent.append((request.url.params["tag"], clock.now))
        in_flight += 1
        most_in_flight = max(most_in_flight, in_flight)
        await clock.sleep(2.5)  # each response takes longer than two rate-limit intervals
        in_flight -= 1
        return httpx2.Response(200, json={"ok": True})

    client = SemanticScholarClient(
        Settings(api_key="test-key", rate_limit=1.0),
        transport=httpx2.MockTransport(slow),
        clock=clock.time,
        sleep=clock.sleep,
    )
    results: dict[str, Any] = {}
    tags = [f"r{i}" for i in range(6)]
    await run_concurrently(clock, *(tagged_get(client, tag, results) for tag in tags))
    await client.aclose()
    assert [tag for tag, _ in sent] == tags
    times = [at for _, at in sent]
    assert times == pytest.approx([T0 + i for i in range(6)])
    assert most_in_flight >= 2  # the limiter spaces requests, it does not serialise them
    assert results == {tag: {"ok": True} for tag in tags}


async def test_sequential_requests_are_spaced_too(upstream, make_client):
    upstream.reply({})
    client = make_client(rate_limit=1.0)
    for _ in range(4):
        await client.get("graph", "/paper/x")
    times = [r.at for r in upstream.requests]
    assert times[0] == 1000.0
    assert all(gap >= 1.0 for gap in gaps(times)), times
    assert times[-1] == pytest.approx(1003.0)


async def test_no_wait_when_requests_are_naturally_far_apart(upstream, make_client):
    upstream.reply({})
    client = make_client(rate_limit=1.0)
    for _ in range(4):
        await client.get("graph", "/paper/x")
        upstream.now += 2.5
    assert upstream.sleeps == []


async def test_idle_period_does_not_allow_a_burst():
    clock = VirtualClock()
    wire = Wire(clock)
    client = timed_client(clock, wire, rate_limit=1.0)
    await client.get("graph", "/paper/search", params={"tag": "warm-up"})
    clock.now += 600.0
    results: dict[str, Any] = {}
    await run_concurrently(clock, *(tagged_get(client, f"r{i}", results) for i in range(4)))
    await client.aclose()
    burst = wire.times[1:]
    assert burst[0] == T0 + 600.0
    assert all(gap >= 1.0 for gap in gaps(burst)), burst


async def test_every_retry_attempt_respects_the_rate_limit():
    clock = VirtualClock()
    wire = Wire(clock, lambda request: httpx2.Response(503, json={"message": "Service Unavailable"}))
    client = timed_client(
        clock, wire, rate_limit=0.5, max_retries=3
    )  # 2 s spacing, longer than the first back-off
    results: dict[str, Any] = {}
    await run_concurrently(clock, tagged_get(client, "a", results))
    await client.aclose()
    assert isinstance(results["a"], SemanticScholarError) and results["a"].status == 503
    assert len(wire.times) == 4
    assert all(gap >= 2.0 - 1e-9 for gap in gaps(wire.times)), wire.times


async def test_retries_and_other_requests_never_share_a_slot():
    clock = VirtualClock()
    first = True

    def responder(request: httpx2.Request) -> httpx2.Response:
        nonlocal first
        if first:
            first = False
            return httpx2.Response(429, json={"message": "Too Many Requests"})
        return httpx2.Response(200, json={"ok": True})

    wire = Wire(clock, responder)
    client = timed_client(clock, wire, rate_limit=1.0, max_retries=3)
    results: dict[str, Any] = {}
    tags = ["a", "b", "c", "d"]
    await run_concurrently(clock, *(tagged_get(client, tag, results) for tag in tags))
    await client.aclose()
    assert results == {tag: {"ok": True} for tag in tags}
    assert len(wire.times) == 5  # four requests plus one retry of "a"
    ordered = sorted(wire.times)
    assert all(gap >= 1.0 - 1e-9 for gap in gaps(ordered)), ordered
    assert wire.tags.count("a") == 2


async def test_a_429_pushes_later_requests_back():
    clock = VirtualClock()
    first = True

    def responder(request: httpx2.Request) -> httpx2.Response:
        nonlocal first
        if first:
            first = False
            return httpx2.Response(429, headers={"Retry-After": "5"}, json={"message": "Too Many Requests"})
        return httpx2.Response(200, json={"ok": True})

    wire = Wire(clock, responder)
    client = timed_client(clock, wire, rate_limit=1.0, max_retries=2)
    results: dict[str, Any] = {}
    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            tg.start_soon(tagged_get(client, "throttled", results))
            await clock.settle()
            assert wire.tags == ["throttled"]  # got its 429 and is now backing off
            assert clock.now == T0
            # A request that arrives after the 429 must wait out the back-off as well.
            tg.start_soon(tagged_get(client, "later", results))
            await clock.settle()
            assert wire.tags == ["throttled"], "a new request was sent while upstream asked us to back off"
            tg.start_soon(clock.run)
            while len(results) < 2:
                await anyio.lowlevel.checkpoint()
            tg.cancel_scope.cancel()
    await client.aclose()
    assert results == {"throttled": {"ok": True}, "later": {"ok": True}}
    assert len(wire.times) == 3
    assert min(wire.times[1:]) >= T0 + 5.0, wire.times
    assert all(gap >= 1.0 - 1e-9 for gap in gaps(sorted(wire.times))), wire.times


async def test_a_429_holds_back_requests_that_were_already_queued():
    clock = VirtualClock()
    sent: list[tuple[str, float]] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append((request.url.params["tag"], clock.now))
        if len(sent) == 1:
            # Give "b" and "c" time to arrive and queue for the slots at T0+1 and T0+2
            # before this request is told to back off for five seconds.
            for _ in range(3):
                await anyio.lowlevel.checkpoint()
            return httpx2.Response(429, headers={"Retry-After": "5"}, json={"message": "Too Many Requests"})
        return httpx2.Response(200, json={"ok": True})

    client = SemanticScholarClient(
        Settings(api_key="test-key", rate_limit=1.0, max_retries=2),
        transport=httpx2.MockTransport(handler),
        clock=clock.time,
        sleep=clock.sleep,
    )
    results: dict[str, Any] = {}
    await run_concurrently(clock, *(tagged_get(client, tag, results) for tag in ("a", "b", "c")))
    await client.aclose()
    assert results == {tag: {"ok": True} for tag in ("a", "b", "c")}
    # The queued requests sit the five seconds out as well, keep their order, and the retry rejoins.
    assert [tag for tag, _ in sent] == ["a", "b", "c", "a"]
    assert [at for _, at in sent] == pytest.approx([T0, T0 + 5.0, T0 + 6.0, T0 + 7.0])


async def test_request_after_a_final_429_is_still_spaced(upstream, make_client):
    # The failing call has no retries left; the very next call must still not fire at once.
    upstream.reply(status=429)
    upstream.reply({"ok": True})
    client = make_client(rate_limit=4.0, max_retries=0)
    with pytest.raises(SemanticScholarError):
        await client.get("graph", "/paper/a")
    await client.get("graph", "/paper/b")
    times = [r.at for r in upstream.requests]
    assert times[1] - times[0] >= 0.25


async def test_cancelling_a_waiting_request_sends_nothing_and_does_not_block_later_ones():
    clock = VirtualClock()
    wire = Wire(clock)
    client = timed_client(clock, wire, rate_limit=1.0)
    await client.get("graph", "/paper/search", params={"tag": "first"})
    scope = anyio.CancelScope()
    finished: list[str] = []

    async def doomed() -> None:
        with scope:
            await client.get("graph", "/paper/search", params={"tag": "cancelled"})
            finished.append("cancelled")

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            tg.start_soon(doomed)
            await clock.settle()
            assert clock.waiting == 1  # parked in the limiter
            scope.cancel()
            await clock.settle()
            assert clock.waiting == 0
            tg.start_soon(clock.run)
            assert await client.get("graph", "/paper/search", params={"tag": "third"}) == {"ok": True}
            tg.cancel_scope.cancel()
    await client.aclose()
    assert finished == []
    assert wire.tags == ["first", "third"]
    assert wire.times == pytest.approx([T0, T0 + 1.0])  # the cancelled request's slot was not used up


async def test_cancelling_a_request_during_back_off_does_not_block_later_ones():
    clock = VirtualClock()
    wire = Wire(
        clock,
        lambda request: httpx2.Response(429 if request.url.params.get("tag") == "doomed" else 200, json={}),
    )
    client = timed_client(clock, wire, rate_limit=1.0, max_retries=5)
    scope = anyio.CancelScope()

    async def doomed() -> None:
        with scope:
            await client.get("graph", "/paper/search", params={"tag": "doomed"})

    with anyio.fail_after(10):
        async with anyio.create_task_group() as tg:
            tg.start_soon(doomed)
            await clock.settle()
            assert wire.tags == ["doomed"] and clock.waiting == 1  # backing off after its 429
            scope.cancel()
            await clock.settle()
            tg.start_soon(clock.run)
            assert await client.get("graph", "/paper/search", params={"tag": "next"}) == {}
            tg.cancel_scope.cancel()
    await client.aclose()
    assert wire.tags == ["doomed", "next"]
    assert wire.times[1] - wire.times[0] >= 1.0
    assert wire.times[1] - wire.times[0] <= MAX_REASONABLE_BACKOFF


async def test_a_failed_request_does_not_block_the_next_one(upstream, make_client):
    client = make_client(rate_limit=1.0, max_retries=0)
    upstream.fail(httpx2.ReadTimeout("timed out"))
    upstream.reply({"ok": True})
    with pytest.raises(SemanticScholarError):
        await client.get("graph", "/paper/a")
    assert await client.get("graph", "/paper/b") == {"ok": True}
    assert upstream.requests[1].at - upstream.requests[0].at == pytest.approx(1.0)


async def test_two_clients_do_not_share_a_limiter():
    # The limiter belongs to the client object; the server creates exactly one per process.
    clock = VirtualClock()
    wire = Wire(clock)
    one = timed_client(clock, wire, rate_limit=1.0)
    two = timed_client(clock, wire, rate_limit=1.0)
    await one.get("graph", "/paper/a")
    await two.get("graph", "/paper/b")
    await one.aclose()
    await two.aclose()
    assert wire.times == [T0, T0]
    assert clock.sleeps == []


# --------------------------------------------------------------------------- #
# Closing
# --------------------------------------------------------------------------- #


class ClosableTransport(httpx2.AsyncBaseTransport):
    def __init__(self) -> None:
        self.requests = 0
        self.closed = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.requests += 1
        return httpx2.Response(200, json={"ok": True})

    async def aclose(self) -> None:
        self.closed += 1


async def test_aclose_closes_the_underlying_transport():
    transport = ClosableTransport()
    client = SemanticScholarClient(Settings(rate_limit=0), transport=transport)
    assert await client.get("graph", "/paper/x") == {"ok": True}
    assert transport.closed == 0
    await client.aclose()
    assert transport.closed == 1


async def test_aclose_without_any_request_is_fine():
    transport = ClosableTransport()
    client = SemanticScholarClient(Settings(rate_limit=0), transport=transport)
    await client.aclose()
    assert transport.requests == 0


async def test_aclose_twice_is_harmless():
    transport = ClosableTransport()
    client = SemanticScholarClient(Settings(rate_limit=0), transport=transport)
    await client.aclose()
    await client.aclose()
    assert transport.closed >= 1


async def test_no_request_is_sent_after_aclose():
    transport = ClosableTransport()
    client = SemanticScholarClient(Settings(api_key=SECRET, rate_limit=0), transport=transport)
    await client.aclose()
    with pytest.raises(Exception) as excinfo:  # the exact type is not part of the contract
        await client.get("graph", "/paper/x")
    assert transport.requests == 0
    assert SECRET not in str(excinfo.value)


async def test_client_without_explicit_clock_or_sleep_works():
    # The production construction path: real clock, real sleep (throttling off so nothing waits).
    transport = ClosableTransport()
    client = SemanticScholarClient(Settings(api_key="k", rate_limit=0, max_retries=0), transport=transport)
    try:
        assert await client.get("graph", "/paper/x") == {"ok": True}
        assert client.has_api_key is True
    finally:
        await client.aclose()


async def test_has_api_key_reflects_settings():
    with_key = SemanticScholarClient(Settings(api_key="k"), transport=ClosableTransport())
    without = SemanticScholarClient(Settings(api_key=None), transport=ClosableTransport())
    try:
        assert with_key.has_api_key is True
        assert without.has_api_key is False
    finally:
        await with_key.aclose()
        await without.aclose()
