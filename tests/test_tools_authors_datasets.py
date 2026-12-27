"""Author and dataset tools, exercised end to end through the in-memory MCP client.

Covers search_authors, get_author, get_author_papers, list_dataset_releases,
get_dataset_release, get_dataset_download_links and get_dataset_diffs: the exact
upstream request each argument produces, the documented output mapping, local
paging, API-key gating, argument validation, upstream error mapping and
resilience to malformed upstream bodies. get_paper_authors and search_snippets
appear only where they share that behaviour (author records, undeclared
arguments, wrongly shaped bodies).

Canned bodies follow the Semantic Scholar Graph and Datasets API definitions
(and responses captured from the live API); nothing here touches the network.
"""

from __future__ import annotations

import itertools
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx2
import jsonschema
import pytest
from mcp.shared.exceptions import MCPError

pytestmark = pytest.mark.anyio

# A distinctive key, so a leak into any tool result is unmistakable.
SECRET = "s2k-SECRET-9f8e7d6c5b4a39281706"
API_KEY_ENV = "SEMANTIC_SCHOLAR_API_KEY"


def fullwidth(text: str) -> str:
    """ASCII digits replaced by FULLWIDTH DIGITs (U+FF10..U+FF19), which look numeric but are not 0-9."""
    return "".join(chr(0xFF10 + int(c)) if c in "0123456789" else c for c in text)


def arabic_indic(text: str) -> str:
    """ASCII digits replaced by ARABIC-INDIC DIGITs (U+0660..U+0669)."""
    return "".join(chr(0x0660 + int(c)) if c in "0123456789" else c for c in text)


def one_odd_digit(text: str) -> str:
    """Only the last ASCII digit replaced by its FULLWIDTH look-alike; the rest is untouched."""
    index = max(i for i, c in enumerate(text) if c in "0123456789")
    return text[:index] + fullwidth(text[index]) + text[index + 1 :]


DEFAULT_AUTHOR_FIELDS = "authorId,name,affiliations,paperCount,citationCount,hIndex,url"
DEFAULT_AUTHOR_PAPER_FIELDS = "paperId,title,year,venue,authors,citationCount,publicationDate,externalIds"


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #


@pytest.fixture
def settings_overrides() -> dict[str, Any]:
    """Settings changes applied before the server builds its API client (see `with_settings`)."""
    return {}


@pytest.fixture
def upstream(upstream, settings_overrides):
    """The shared fake upstream, configured *before* the `client` fixture starts the server.

    The server builds its API client once, when the MCP client connects, so
    settings must be in place by then; `client` depends on this fixture.
    """
    upstream.configure(**{"api_key": SECRET, **settings_overrides})
    return upstream


def with_settings(**changes: Any) -> pytest.MarkDecorator:
    """Run a test with different process settings, e.g. `@with_settings(api_key=None)`."""
    label = ",".join(f"{k}={v}" for k, v in changes.items())
    return pytest.mark.parametrize("settings_overrides", [changes], ids=[label])


def text_of(result: Any) -> str:
    return "\n".join(block.text for block in result.content if getattr(block, "type", None) == "text")


def assert_no_secret(result: Any) -> None:
    assert SECRET not in result.model_dump_json(), "the API key leaked into a tool result"


async def call(client: Any, tool: str, args: dict[str, Any] | None = None) -> Any:
    """Call a tool; every result, success or failure, must be free of the API key."""
    result = await client.call_tool(tool, args or {})
    assert_no_secret(result)
    return result


async def ok(client: Any, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call a tool that must succeed and return its structured content.

    Also checks the text block is the same JSON, for clients that only read `content`.
    """
    result = await call(client, tool, args)
    assert not result.is_error, text_of(result)
    assert isinstance(result.structured_content, dict)
    assert json.loads(text_of(result)) == result.structured_content
    return result.structured_content


def assert_handled_error(result: Any, tool: str) -> str:
    """The result is a deliberate tool error with a message, not a crash.

    The SDK reports an unexpected exception as the bare text
    `Error executing tool <name>`; an anticipated failure carries detail after it.
    """
    assert result.is_error is True
    assert result.structured_content is None
    message = text_of(result)
    prefix = f"Error executing tool {tool}"
    assert message.strip() != prefix, f"{tool} crashed instead of reporting a readable error"
    detail = message.removeprefix(prefix).lstrip(": ").strip()
    assert len(detail) > 10, f"error message is not helpful: {message!r}"
    return message


async def rejected(client: Any, upstream: Any, tool: str, args: dict[str, Any], *, mentions: str) -> str:
    """Call a tool with invalid arguments: an `isError` result naming the argument, and no upstream traffic."""
    result = await call(client, tool, args)
    message = assert_handled_error(result, tool)
    assert upstream.requests == [], f"invalid arguments reached Semantic Scholar: {upstream.requests}"
    assert mentions in message
    # The validation library's documentation link is noise to a model and is stripped.
    assert "errors.pydantic.dev" not in message
    assert "For further information" not in message
    return message


def assert_unexpected_shape(result: Any, tool: str) -> str:
    """The upstream answered 2xx with JSON the tool cannot use: a tool error, never an empty success."""
    message = assert_handled_error(result, tool)
    assert "unexpected shape" in message
    assert "Semantic Scholar" in message
    return message


def has_expected_top_level_type(tool: str, body: Any) -> bool:
    """Every endpoint in this area answers with a JSON object, except the release list (an array)."""
    return isinstance(body, list if tool == "list_dataset_releases" else dict)


async def assert_does_not_crash(client: Any, tool: str, args: dict[str, Any]) -> Any:
    """Odd values inside an upstream body give either a well-formed result or a readable tool error."""
    result = await call(client, tool, args)
    if result.is_error:
        assert_handled_error(result, tool)
    else:
        assert isinstance(result.structured_content, dict)
        assert json.loads(text_of(result)) == result.structured_content
    return result


def presigned(dataset: str, part: int, *, release: str = "2026-12-22", kind: str = "") -> str:
    """A URL shaped like the pre-signed S3 links the Datasets API hands out (long, heavily escaped)."""
    token = (
        "IQoJb3JpZ2luX2VjEJr%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLXdlc3QtMiJHMEUCIQD" + "Ab0%2BXy9%2F" * 60
    )
    return (
        f"https://ai2-s2ag.s3.amazonaws.com/staging/{release}/{dataset}/{kind}"
        f"20261223_070512_{part:05d}_x7k2q_0a1b2c3d-4e5f-6a7b-8c9d-{part:012x}.gz"
        f"?AWSAccessKeyId=ASIAEXAMPLEEXAMPLE00&Signature=o%2FZ8Jk3%2BqV1m5d7rT0uYw9b%3D{part:02d}"
        f"&x-amz-security-token={token}&Expires=1798000{part:03d}"
    )


# --- Graph API bodies (captured from the live API) -------------------------- #

AUTHOR = {
    "authorId": "1741101",
    "externalIds": {"DBLP": ["Oren Etzioni"]},
    "url": "https://www.semanticscholar.org/author/1741101",
    "name": "Oren Etzioni",
    "affiliations": [],
    "homepage": None,
    "paperCount": 263,
    "citationCount": 46686,
    "hIndex": 89,
}
AUTHOR_SEARCH = {
    "total": 22,
    "offset": 0,
    "next": 2,
    "data": [
        {
            "authorId": "2211024206",
            "name": "Y. Bengio",
            "affiliations": [],
            "paperCount": 69,
            "citationCount": 2059,
            "hIndex": 16,
        },
        {
            "authorId": "1865800402",
            "name": "Y. Bengio",
            "affiliations": ["Mila", "Université de Montréal"],
            "paperCount": 375,
            "citationCount": 27940,
            "hIndex": 65,
        },
    ],
}
AUTHOR_PAPERS = {
    "offset": 0,
    "next": 2,
    "data": [
        {
            "paperId": "05b837ef22edb7baf454269dfead528fc8c6f8a8",
            "title": "Beyond Model Alignment: The Case for Bounded Autonomy in AI Systems",
            "year": 2026,
            "citationCount": 1,
        },
        {
            "paperId": "cb92a7f9d9dbcf9145e32fdfa0e70e2a6b828eb1",
            "title": "The Semantic Scholar Open Data Platform",
            "year": 2023,
            "citationCount": 251,
        },
    ],
}

# --- Datasets API bodies (built from the swagger definitions) --------------- #

RELEASE_README = (
    "Semantic Scholar Academic Graph Datasets\n\nThese datasets provide a variety of information about "
    "research papers taken from a snapshot in time of the Semantic Scholar corpus.\n\nLICENSE\nSubject to the "
    "following terms ...\n" + "ATTRIBUTION: cite Kinney et al. (2023).\n" * 40
)


def dataset_readme(name: str) -> str:
    return (
        f'Semantic Scholar Academic Graph Datasets\n\nThe "{name}" dataset provides ...\n\nSCHEMA\n'
        f" - corpusid: primary key\n - unicode: \u201ccurly\u201d \u00e9\n" + f"   - field of {name}\n" * 25
    )


DATASET_NAMES = (
    "abstracts",
    "authors",
    "citations",
    "embeddings-specter_v1",
    "embeddings-specter_v2",
    "paper-ids",
    "papers",
    "publication-venues",
    "s2orc",
    "s2orc_v2",
    "tldrs",
)
RELEASE = {
    "release_id": "2026-12-22",
    "README": RELEASE_README,
    "datasets": [
        {
            "name": name,
            "description": f"Description of {name}.\n100M records in 30 1.8GB files.",
            "README": dataset_readme(name),
        }
        for name in DATASET_NAMES
    ],
}


def dataset_body(name: str = "papers", count: int = 30) -> dict[str, Any]:
    """A "Dataset Metadata" body."""
    return {
        "name": name,
        "description": "The core attributes of a paper (title, authors, date, etc.).\n200M records in 30 1.5GB files.",
        "README": dataset_readme(name),
        "files": [presigned(name, part) for part in range(count)],
    }


DIFF_RELEASES = ("2026-11-03", "2026-11-10", "2026-11-17", "2026-11-24", "2026-12-01", "2026-12-08")


def diffs_body(name: str = "papers", count: int = 5) -> dict[str, Any]:
    """A "Dataset Diff List" body with `count` consecutive diffs."""
    return {
        "dataset": name,
        "start_release": DIFF_RELEASES[0],
        "end_release": DIFF_RELEASES[count],
        "diffs": [
            {
                "from_release": DIFF_RELEASES[i],
                "to_release": DIFF_RELEASES[i + 1],
                "update_files": [
                    presigned(name, part, release=DIFF_RELEASES[i + 1], kind="updates/") for part in range(3)
                ],
                "delete_files": [
                    presigned(name, part, release=DIFF_RELEASES[i + 1], kind="deletes/") for part in range(2)
                ],
            }
            for i in range(count)
        ],
    }


def expected_diff(body: dict[str, Any], index: int) -> dict[str, Any]:
    diff = body["diffs"][index]
    return {
        "fromRelease": diff["from_release"],
        "toRelease": diff["to_release"],
        "updateFiles": diff["update_files"],
        "deleteFiles": diff["delete_files"],
    }


RELEASE_IDS = ["2026-12-22", "2026-12-15", "2026-12-08", "2026-12-01", "2026-11-24"]


@dataclass(frozen=True)
class Scenario:
    """One valid call of a tool: its arguments, a realistic upstream answer and the request it must make."""

    tool: str
    args: dict[str, Any]
    body: Any
    raw_path: str
    needs_key: bool = False
    params: dict[str, str] = field(default_factory=dict)


SCENARIOS = (
    Scenario(
        "search_authors",
        {"query": "Yoshua Bengio"},
        AUTHOR_SEARCH,
        "/graph/v1/author/search",
        params={"query": "Yoshua Bengio", "limit": "10", "offset": "0", "fields": DEFAULT_AUTHOR_FIELDS},
    ),
    Scenario(
        "get_author",
        {"author_id": "1741101"},
        AUTHOR,
        "/graph/v1/author/1741101",
        params={"fields": DEFAULT_AUTHOR_FIELDS},
    ),
    Scenario(
        "get_author_papers",
        {"author_id": "1741101"},
        AUTHOR_PAPERS,
        "/graph/v1/author/1741101/papers",
        params={"limit": "20", "offset": "0", "fields": DEFAULT_AUTHOR_PAPER_FIELDS},
    ),
    Scenario("list_dataset_releases", {}, RELEASE_IDS, "/datasets/v1/release/"),
    Scenario("get_dataset_release", {}, RELEASE, "/datasets/v1/release/latest"),
    Scenario(
        "get_dataset_download_links",
        {"dataset_name": "papers"},
        dataset_body(),
        "/datasets/v1/release/latest/dataset/papers",
        needs_key=True,
    ),
    Scenario(
        "get_dataset_diffs",
        {"dataset_name": "papers", "start_release_id": "2026-11-03"},
        diffs_body(),
        "/datasets/v1/diffs/2026-11-03/to/latest/papers",
        needs_key=True,
    ),
)
every_tool = pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.tool for s in SCENARIOS])
keyless_tools = pytest.mark.parametrize(
    "scenario", [s for s in SCENARIOS if not s.needs_key], ids=[s.tool for s in SCENARIOS if not s.needs_key]
)
key_gated_tools = pytest.mark.parametrize(
    "scenario", [s for s in SCENARIOS if s.needs_key], ids=[s.tool for s in SCENARIOS if s.needs_key]
)

DOWNLOAD = "get_dataset_download_links"
DIFFS = "get_dataset_diffs"
DIFF_ARGS = {"dataset_name": "papers", "start_release_id": "2026-11-03"}


# --------------------------------------------------------------------------- #
# Behaviour shared by all seven tools
# --------------------------------------------------------------------------- #


@every_tool
async def test_default_call_makes_exactly_one_get_request_with_exact_path_and_params(
    client, upstream, scenario
):
    upstream.reply(scenario.body)
    await ok(client, scenario.tool, scenario.args)
    assert len(upstream.requests) == 1
    request = upstream.last
    assert request.method == "GET"
    assert request.raw_path == scenario.raw_path
    assert request.path == scenario.raw_path
    assert request.params == scenario.params
    assert request.json is None
    assert request.headers["host"] == "api.semanticscholar.org"


@every_tool
async def test_configured_api_key_is_sent_as_x_api_key_header(client, upstream, scenario):
    upstream.reply(scenario.body)
    await ok(client, scenario.tool, scenario.args)
    assert upstream.last.headers["x-api-key"] == SECRET
    # The key travels in the header only, never in the URL.
    assert SECRET not in upstream.last.raw_path
    assert SECRET not in json.dumps(upstream.last.params)


@every_tool
async def test_successful_result_never_contains_the_api_key(client, upstream, scenario):
    upstream.reply(scenario.body)
    result = await client.call_tool(scenario.tool, scenario.args)
    assert not result.is_error
    assert SECRET not in result.model_dump_json()
    assert SECRET not in text_of(result)


@every_tool
async def test_structured_content_conforms_to_the_advertised_output_schema(client, upstream, scenario):
    upstream.reply(scenario.body)
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    schema = listed[scenario.tool].output_schema
    assert schema is not None, "every tool in this area declares an output schema"
    structured = await ok(client, scenario.tool, scenario.args)
    jsonschema.validate(structured, schema)


@every_tool
async def test_absent_values_are_omitted_rather_than_sent_as_null(client, upstream, scenario):
    upstream.reply(scenario.body)
    structured = await ok(client, scenario.tool, scenario.args)

    def walk(value: Any) -> None:
        assert value is not None
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(structured)


@every_tool
async def test_tool_is_listed_read_only_with_required_arguments(client, scenario):
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    tool = listed[scenario.tool]
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    required = set(tool.input_schema.get("required", []))
    expected_required = {
        "search_authors": {"query"},
        "get_author": {"author_id"},
        "get_author_papers": {"author_id"},
        "list_dataset_releases": set(),
        "get_dataset_release": set(),
        "get_dataset_download_links": {"dataset_name"},
        "get_dataset_diffs": {"dataset_name", "start_release_id"},
    }[scenario.tool]
    assert required == expected_required
    # Every valid default call fits the advertised input schema.
    jsonschema.validate(scenario.args, tool.input_schema)


@key_gated_tools
async def test_key_gated_tools_say_so_in_their_description(client, scenario):
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert "api key" in (listed[scenario.tool].description or "").lower()


@every_tool
@pytest.mark.parametrize("extra", [{"api_key": "sneaky"}, {"x-api-key": "sneaky"}, {"apiKey": "sneaky"}])
async def test_api_key_can_never_be_supplied_as_a_tool_argument(client, upstream, scenario, extra):
    """The key is operator configuration: no tool has a slot for it, and a smuggled one is refused."""
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    properties = listed[scenario.tool].input_schema.get("properties", {})
    assert not any("key" in name.lower() for name in properties)
    upstream.reply(scenario.body)
    (name,) = extra
    message = await rejected(client, upstream, scenario.tool, {**scenario.args, **extra}, mentions=name)
    assert f"unknown argument(s) {name!r}" in message
    assert "sneaky" not in message, "the rejected value is not echoed"


# --- API key gating --------------------------------------------------------- #


@with_settings(api_key=None)
@key_gated_tools
async def test_key_gated_tool_without_key_fails_clearly_and_makes_no_upstream_request(
    client, upstream, scenario
):
    upstream.reply(scenario.body)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert upstream.requests == []
    assert upstream.sleeps == []
    assert "api key" in message.lower()
    assert "requires" in message.lower()
    # Tells the reader what to do about it: which variable the operator must set.
    assert API_KEY_ENV in message


@with_settings(api_key="")
@key_gated_tools
async def test_key_gated_tool_treats_an_empty_key_as_no_key(client, upstream, scenario):
    upstream.reply(scenario.body)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert upstream.requests == []
    assert API_KEY_ENV in message


@with_settings(api_key=None)
@key_gated_tools
async def test_key_gated_tool_without_key_still_validates_arguments_first(client, upstream, scenario):
    """A bad argument is reported as such; it is not masked by the missing-key error."""
    args = {**scenario.args, "dataset_name": "../secrets"}
    message = await rejected(client, upstream, scenario.tool, args, mentions="dataset_name")
    assert "pattern" in message


@with_settings(api_key=None)
@keyless_tools
async def test_tools_that_need_no_key_work_without_one_and_send_no_key_header(client, upstream, scenario):
    upstream.reply(scenario.body)
    await ok(client, scenario.tool, scenario.args)
    assert len(upstream.requests) == 1
    assert "x-api-key" not in upstream.last.headers
    assert upstream.last.raw_path == scenario.raw_path


@key_gated_tools
async def test_key_gated_tool_with_key_reaches_upstream_with_the_key(client, upstream, scenario):
    upstream.reply(scenario.body)
    await ok(client, scenario.tool, scenario.args)
    assert len(upstream.requests) == 1
    assert upstream.last.headers["x-api-key"] == SECRET


# --- Upstream errors -------------------------------------------------------- #


@every_tool
@pytest.mark.parametrize("status", [401, 403])
async def test_upstream_auth_failure_with_key_blames_the_configured_key(client, upstream, scenario, status):
    upstream.reply({"message": "Forbidden"}, status=status)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "api key" in message.lower()
    assert "rejected" in message.lower()
    assert str(status) in message
    assert API_KEY_ENV in message
    assert len(upstream.requests) == 1, "an authentication failure must not be retried"


@with_settings(api_key=None)
@keyless_tools
@pytest.mark.parametrize("status", [401, 403])
async def test_upstream_auth_failure_without_key_says_a_key_is_required(client, upstream, scenario, status):
    upstream.reply({"message": "Forbidden"}, status=status)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "requires an api key" in message.lower()
    assert API_KEY_ENV in message
    assert "rejected the configured" not in message
    assert len(upstream.requests) == 1


@every_tool
async def test_upstream_404_is_a_not_found_error_carrying_the_upstream_message(client, upstream, scenario):
    upstream.reply({"error": "Requested object not found"}, status=404)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "not found" in message.lower()
    assert "404" in message
    assert "Requested object not found" in message
    assert len(upstream.requests) == 1, "a 404 must not be retried"


@every_tool
async def test_upstream_404_with_a_non_json_body_is_still_a_readable_error(client, upstream, scenario):
    upstream.reply_text("<html><body><h1>404 Not Found</h1></body></html>", status=404)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "not found" in message.lower()
    assert "<html>" not in message


@every_tool
async def test_upstream_400_reports_the_upstream_reason(client, upstream, scenario):
    upstream.reply({"error": "Unrecognized or unsupported fields: [garbage]"}, status=400)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "400" in message
    assert "Unrecognized or unsupported fields: [garbage]" in message
    assert len(upstream.requests) == 1


@every_tool
async def test_persistent_429_is_retried_then_reported_as_rate_limiting(client, upstream, scenario):
    upstream.reply({"message": "Too Many Requests"}, status=429)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "rate limit" in message.lower()
    assert "429" in message
    assert "try again" in message.lower()
    assert len(upstream.requests) == upstream.settings.max_retries + 1
    # Back-off happened on the virtual clock: one wait per retry, none of them real.
    assert len(upstream.sleeps) == upstream.settings.max_retries
    assert all(seconds > 0 for seconds in upstream.sleeps)
    assert {r.raw_path for r in upstream.requests} == {scenario.raw_path}


@with_settings(max_retries=0)
@every_tool
async def test_429_without_retries_makes_a_single_request(client, upstream, scenario):
    upstream.reply({"message": "Too Many Requests"}, status=429)
    result = await call(client, scenario.tool, scenario.args)
    assert "rate limit" in assert_handled_error(result, scenario.tool).lower()
    assert len(upstream.requests) == 1
    assert upstream.sleeps == []


@every_tool
async def test_429_then_success_recovers_transparently(client, upstream, scenario):
    upstream.reply({"message": "Too Many Requests"}, status=429, headers={"retry-after": "1"})
    upstream.reply(scenario.body)
    await ok(client, scenario.tool, scenario.args)
    assert len(upstream.requests) == 2
    assert len(upstream.sleeps) == 1
    assert upstream.requests[1].at > upstream.requests[0].at


@with_settings(api_key=None)
@keyless_tools
async def test_429_without_key_suggests_configuring_one(client, upstream, scenario):
    upstream.reply({"message": "Too Many Requests"}, status=429)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "rate limit" in message.lower()
    assert API_KEY_ENV in message


@every_tool
async def test_upstream_500_is_reported_without_retrying(client, upstream, scenario):
    upstream.reply({"message": "Internal server error"}, status=500)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "500" in message
    assert len(upstream.requests) == 1


@every_tool
async def test_non_json_success_body_is_a_readable_error(client, upstream, scenario):
    upstream.reply_text("<html>gateway splash page</html>")
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "json" in message.lower()
    assert "gateway splash page" not in message


@every_tool
async def test_network_failure_is_a_readable_error(client, upstream, scenario):
    upstream.fail(httpx2.ConnectError("connection refused"))
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "semantic scholar" in message.lower()
    assert "try again" in message.lower()


@every_tool
async def test_timeout_is_a_readable_error(client, upstream, scenario):
    upstream.fail(httpx2.ReadTimeout("timed out"))
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert f"did not answer within {upstream.settings.timeout:g} seconds" in message
    assert len(upstream.requests) == 1, "a timeout must not be retried"


@pytest.mark.parametrize(
    ("tool", "args", "status"),
    [
        ("get_author", {"author_id": "1741101"}, 404),
        ("get_dataset_download_links", {"dataset_name": "papers"}, 400),
        ("get_dataset_diffs", {"dataset_name": "papers", "start_release_id": "2026-11-03"}, 404),
    ],
)
async def test_error_result_does_not_leak_api_key_even_if_upstream_echoes_it(
    client, upstream, tool, args, status
):
    """The README promises the key is never returned in a result.

    Upstream error text is relayed to the model for 400 and 404 answers, so a
    key echoed there (by Semantic Scholar or a gateway in front of it) must be
    removed before the message becomes a tool result.
    """
    upstream.reply({"error": f"Unacceptable request: x-api-key={SECRET} is not valid here"}, status=status)
    result = await client.call_tool(tool, args)
    assert result.is_error
    assert SECRET not in result.model_dump_json()
    # Only the key is removed; the rest of the upstream explanation still reaches the model.
    assert "Unacceptable request: x-api-key=[redacted] is not valid here" in text_of(result)


async def test_echoed_api_key_is_redacted_before_the_upstream_message_is_shortened(client, upstream):
    """Long upstream messages are cut to a fixed length; the cut must never leave part of the key behind."""
    # The key straddles the 300-character limit; its "[redacted]" replacement fits inside it.
    upstream.reply({"message": "x" * 280 + SECRET + " trailing text"}, status=500)
    result = await client.call_tool("get_author", {"author_id": "1741101"})
    message = assert_handled_error(result, "get_author")
    assert "500" in message
    assert SECRET[:8] not in result.model_dump_json(), "a prefix of the key survived truncation"
    assert "[redacted]" in message


# --- IDs made of digits that are not 0-9 ------------------------------------ #


@pytest.mark.parametrize(
    ("tool", "args", "argument", "ascii_value"),
    [
        ("get_author", {}, "author_id", "1741101"),
        ("get_author_papers", {}, "author_id", "1741101"),
        ("get_author_papers", {"author_id": "1741101"}, "publication_date_or_year", "2019"),
        ("get_dataset_release", {}, "release_id", "2026-12-22"),
        ("get_dataset_download_links", {"dataset_name": "papers"}, "release_id", "2026-12-22"),
        ("get_dataset_diffs", {"dataset_name": "papers"}, "start_release_id", "2026-11-03"),
        (
            "get_dataset_diffs",
            {"dataset_name": "papers", "start_release_id": "2026-11-03"},
            "end_release_id",
            "2026-12-22",
        ),
    ],
    ids=[
        "get_author.author_id",
        "get_author_papers.author_id",
        "get_author_papers.publication_date_or_year",
        "get_dataset_release.release_id",
        "get_dataset_download_links.release_id",
        "get_dataset_diffs.start_release_id",
        "get_dataset_diffs.end_release_id",
    ],
)
async def test_digits_outside_ascii_are_not_accepted_where_the_schema_says_digits(
    client, upstream, tool, args, argument, ascii_value
):
    r"""Digit patterns are spelled `[0-9]`, so the server and a JSON Schema validator agree.

    `\d` means 0-9 in JSON Schema (ECMA-262) but any Unicode digit to the server's
    own validator. Semantic Scholar IDs and date stamps are ASCII, so a look-alike
    such as FULLWIDTH or ARABIC-INDIC digits must be rejected locally like any other
    malformed ID, not forwarded (percent-encoded) at the cost of a rate-limited request.
    """
    upstream.reply({"error": "Requested object not found"}, status=404)
    listed = {t.name: t for t in (await client.list_tools()).tools}
    schema = listed[tool].input_schema
    assert "\\d" not in json.dumps(schema["properties"][argument])
    jsonschema.validate({**args, argument: ascii_value}, schema)
    for script in (fullwidth, arabic_indic, one_odd_digit):
        value = script(ascii_value)
        assert value != ascii_value
        assert not value.isascii()
        await rejected(client, upstream, tool, {**args, argument: value}, mentions=argument)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**args, argument: value}, schema)


# --- Numbers where a digit string is expected -------------------------------- #


@pytest.mark.parametrize(
    ("tool", "author_id", "raw_path"),
    [
        ("get_author", 1741101, "/graph/v1/author/1741101"),
        ("get_author_papers", 1741101, "/graph/v1/author/1741101/papers"),
        # Twenty digits: the longest ID the schema allows.
        ("get_author", 10**19, "/graph/v1/author/10000000000000000000"),
    ],
)
async def test_author_id_given_as_a_json_integer_is_sent_as_its_digits(
    client, upstream, tool, author_id, raw_path
):
    """Models often send IDs as numbers; that is the same request as the digit string."""
    upstream.reply(AUTHOR if tool == "get_author" else AUTHOR_PAPERS)
    await ok(client, tool, {"author_id": author_id})
    assert upstream.last.raw_path == raw_path
    assert len(upstream.requests) == 1


async def test_author_id_is_still_published_as_a_string_of_ascii_digits(client):
    """Accepting a number is a courtesy; the contract in the input schema does not change."""
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    for tool in ("get_author", "get_author_papers"):
        schema = listed[tool].input_schema["properties"]["author_id"]
        assert schema["type"] == "string"
        assert schema["pattern"] == "^[0-9]+$"
        assert (schema["minLength"], schema["maxLength"]) == (1, 20)


@pytest.mark.parametrize(
    "author_id",
    [
        pytest.param(True, id="true"),
        pytest.param(False, id="false"),
        pytest.param(1.5, id="fraction"),
        pytest.param(-5, id="negative"),
        pytest.param(10**20, id="twenty-one-digits"),
    ],
)
async def test_author_id_numbers_that_are_not_an_id_are_rejected_locally(client, upstream, author_id):
    """A boolean is not a number here (`True` must not become author 1), and the digit rules still apply."""
    upstream.reply(AUTHOR)
    await rejected(client, upstream, "get_author", {"author_id": author_id}, mentions="author_id")


async def test_get_author_papers_accepts_a_year_given_as_a_json_integer(client, upstream):
    upstream.reply(AUTHOR_PAPERS)
    await ok(client, "get_author_papers", {"author_id": 1741101, "publication_date_or_year": 2019})
    assert upstream.last.raw_path == "/graph/v1/author/1741101/papers"
    assert upstream.last.params["publicationDateOrYear"] == "2019"
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    schema = listed["get_author_papers"].input_schema["properties"]["publication_date_or_year"]
    assert sorted(option["type"] for option in schema["anyOf"]) == ["null", "string"]


@pytest.mark.parametrize(
    "value", [pytest.param(True, id="true"), pytest.param(20190305, id="date-as-number")]
)
async def test_get_author_papers_rejects_numbers_that_are_not_a_year(client, upstream, value):
    upstream.reply(AUTHOR_PAPERS)
    await rejected(
        client,
        upstream,
        "get_author_papers",
        {"author_id": "1741101", "publication_date_or_year": value},
        mentions="publication_date_or_year",
    )


# --- Arguments a tool does not declare ---------------------------------------- #

PAPER_AUTHORS_ARGS = {"paper_id": "CorpusId:215416146"}
UNDECLARED = [
    ("search_authors", {"query": "Yoshua Bengio"}, {"year": 2020, "Fields": ["name"]}),
    ("get_author", {"author_id": "1741101"}, {"limit": 3}),
    ("get_paper_authors", PAPER_AUTHORS_ARGS, {"query": "etzioni"}),
    ("list_dataset_releases", {}, {"offset": 20}),
    ("get_dataset_release", {}, {"dataset_name": "papers"}),
    ("get_dataset_download_links", {"dataset_name": "papers"}, {"releaseId": "2026-12-22"}),
    ("get_dataset_diffs", DIFF_ARGS, {"end_release": "latest", "includeReadme": True}),
]


@pytest.mark.parametrize(("tool", "args", "undeclared"), UNDECLARED, ids=[case[0] for case in UNDECLARED])
async def test_undeclared_arguments_fail_the_call_and_name_the_valid_ones(
    client, upstream, tool, args, undeclared
):
    """A misnamed argument used to be dropped silently, and the call then succeeded without it."""
    upstream.reply({"message": "an undeclared argument reached Semantic Scholar"}, status=500)
    listed = {t.name: t for t in (await client.list_tools()).tools}
    schema = listed[tool].input_schema
    assert schema["additionalProperties"] is False
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**args, **undeclared}, schema)
    result = await call(client, tool, {**args, **undeclared})
    assert result.is_error is True
    assert result.structured_content is None
    assert upstream.requests == []
    names = ", ".join(repr(name) for name in sorted(undeclared))
    valid = ", ".join(sorted(schema["properties"]))
    assert text_of(result) == (
        f"Error executing tool {tool}: unknown argument(s) {names}. Valid arguments: {valid}."
    )


async def test_get_author_papers_names_year_and_sort_as_unknown_arguments(client, upstream):
    """Word for word what a model reads when it borrows the arguments of search_papers_bulk."""
    upstream.reply(AUTHOR_PAPERS)
    result = await call(
        client, "get_author_papers", {"author_id": "1741101", "year": "2020", "sort": "citationCount:desc"}
    )
    assert result.is_error is True
    assert text_of(result) == (
        "Error executing tool get_author_papers: unknown argument(s) 'sort', 'year'. "
        "Valid arguments: author_id, fields, limit, offset, publication_date_or_year."
    )
    assert upstream.requests == [], "the unfiltered list must not be fetched"


@with_settings(api_key=None)
async def test_undeclared_argument_is_reported_before_the_missing_api_key(client, upstream):
    upstream.reply(dataset_body())
    message = await rejected(
        client, upstream, DOWNLOAD, {"dataset_name": "papers", "format": "csv"}, mentions="'format'"
    )
    assert "unknown argument(s)" in message
    assert "API key" not in message


async def test_undeclared_argument_is_reported_even_when_a_declared_one_is_invalid(client, upstream):
    upstream.reply(AUTHOR)
    message = await rejected(
        client, upstream, "get_author", {"author_id": "not-a-number", "verbose": True}, mentions="'verbose'"
    )
    assert message.endswith("Valid arguments: author_id, fields.")


async def test_hostile_undeclared_argument_names_cannot_bloat_or_break_the_error(client, upstream):
    upstream.reply(AUTHOR)
    args: dict[str, Any] = {"author_id": "1741101", "x" * 5000: 1, "line\nbreak\x1b[31m": 2}
    message = await rejected(client, upstream, "get_author", args, mentions="unknown argument(s)")
    assert "x" * 64 in message, "a long name is shown, shortened"
    assert "x" * 65 not in message
    assert "\n" not in message, "control characters in a name are escaped"
    assert "\x1b" not in message
    many = {"author_id": "1741101", **{f"k{i:02d}": i for i in range(40)}}
    message = await rejected(client, upstream, "get_author", many, mentions="'k00'")
    assert message.count("'k") == 10, "only the first ten names are listed"
    assert message.endswith("Valid arguments: author_id, fields.")


# --- Call shapes that must keep working with closed argument models ------------ #


@every_tool
async def test_spelling_out_every_default_is_the_same_call_as_omitting_them(client, upstream, scenario):
    """Refusing undeclared arguments must not refuse what the schema itself advertises.

    Every optional argument is given explicitly with its published default, which
    for `fields` and the date filter is `null`.
    """
    upstream.reply(scenario.body)
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    properties = listed[scenario.tool].input_schema["properties"]
    defaults = {name: spec["default"] for name, spec in properties.items() if "default" in spec}
    assert set(defaults) == set(properties) - set(scenario.args), "every optional argument has a default"
    plain = await ok(client, scenario.tool, scenario.args)
    explicit = await ok(client, scenario.tool, {**scenario.args, **defaults})
    assert explicit == plain
    first, second = upstream.requests
    assert (second.raw_path, second.params) == (first.raw_path, first.params)


async def test_argument_order_does_not_matter(client, upstream):
    upstream.reply(AUTHOR_PAPERS)
    args = {
        "author_id": "1741101",
        "limit": 5,
        "offset": 10,
        "publication_date_or_year": "2019:2021",
        "fields": ["title", "year"],
    }
    forward = await ok(client, "get_author_papers", args)
    backward = await ok(client, "get_author_papers", dict(reversed(args.items())))
    assert backward == forward
    first, second = upstream.requests
    assert (second.raw_path, second.params) == (first.raw_path, first.params)
    assert first.params == {
        "limit": "5",
        "offset": "10",
        "fields": "title,year",
        "publicationDateOrYear": "2019:2021",
    }


@pytest.mark.parametrize(
    ("tool", "body", "raw_path"),
    [
        ("list_dataset_releases", RELEASE_IDS, "/datasets/v1/release/"),
        ("get_dataset_release", RELEASE, "/datasets/v1/release/latest"),
    ],
)
async def test_call_without_an_arguments_member_runs_on_the_defaults(client, upstream, tool, body, raw_path):
    """`arguments` is optional in tools/call; the in-memory client omits it when given None."""
    upstream.reply(body)
    result = await client.call_tool(tool, None)
    assert not result.is_error, text_of(result)
    assert upstream.last.raw_path == raw_path
    assert upstream.last.params == {}
    assert len(upstream.requests) == 1


async def test_call_without_an_arguments_member_names_the_missing_required_argument(client, upstream):
    upstream.reply(AUTHOR)
    result = await client.call_tool("get_author", None)
    message = assert_handled_error(result, "get_author")
    assert "author_id" in message
    assert "Field required" in message
    assert upstream.requests == []


async def test_fields_sent_as_json_text_are_still_understood(client, upstream):
    """Some clients send an array as a JSON-encoded string; the SDK unwraps it before validation."""
    upstream.reply(AUTHOR)
    await ok(client, "get_author", {"author_id": "1741101", "fields": '["name", "hIndex"]'})
    assert upstream.last.params["fields"] == "name,hIndex"


# --- What the `fields` argument says about itself ------------------------------ #


@pytest.mark.parametrize(
    ("tool", "args", "body"),
    [
        ("search_authors", {"query": "Yoshua Bengio"}, AUTHOR_SEARCH),
        ("get_author", {"author_id": "1741101"}, AUTHOR),
        ("get_paper_authors", PAPER_AUTHORS_ARGS, {"offset": 0, "data": AUTHOR_SEARCH["data"]}),
        ("get_author_papers", {"author_id": "1741101"}, AUTHOR_PAPERS),
    ],
)
async def test_fields_description_states_the_default_that_is_actually_sent(
    client, upstream, tool, args, body
):
    listed = {t.name: t for t in (await client.list_tools()).tools}
    description = listed[tool].input_schema["properties"]["fields"]["description"]
    stated = re.search(r"Default: ([A-Za-z0-9, ]+)\.", description)
    assert stated, f"no default is spelled out in {description!r}"
    upstream.reply(body)
    await ok(client, tool, args)
    assert upstream.last.params["fields"].split(",") == stated.group(1).split(", ")


async def test_author_fields_description_lists_the_default_fields(client):
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    for tool in ("search_authors", "get_author", "get_paper_authors"):
        assert listed[tool].input_schema["properties"]["fields"]["description"] == (
            "Author fields to return. Default: authorId, name, affiliations, paperCount, citationCount, hIndex, url."
        )


async def test_output_schemas_describe_absent_values_as_omitted_not_null(client):
    """Results leave absent values out, so a description promising `null` would mislead."""
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}

    def descriptions(node: Any) -> list[str]:
        if isinstance(node, dict):
            own = [node["description"]] if isinstance(node.get("description"), str) else []
            return own + [text for value in node.values() for text in descriptions(value)]
        if isinstance(node, list):
            return [text for value in node for text in descriptions(value)]
        return []

    for tool in (*(scenario.tool for scenario in SCENARIOS), "get_paper_authors", "search_snippets"):
        for text in descriptions(listed[tool].output_schema):
            assert "null when" not in text.lower(), f"{tool}: {text!r}"
    author_ref = listed["get_author_papers"].output_schema["$defs"]["AuthorRef"]["properties"]["authorId"]
    assert "omitted when the author has no profile" in author_ref["description"]


# --- Malformed bodies, for every tool --------------------------------------- #

# List members holding entries that are not records (objects) or strings.
JUNK_ENTRIES = {"data": [None, 3, "x", [1]], "datasets": [None, 3, "x"], "files": [None, 3, {"u": 1}]}
GARBAGE_BODIES = [
    pytest.param(None, id="null"),
    pytest.param([], id="empty-list"),
    pytest.param({}, id="empty-object"),
    pytest.param("oops", id="string"),
    pytest.param(42, id="number"),
    pytest.param(True, id="boolean"),
    pytest.param([None, 1, "x", {"a": 1}, [2]], id="mixed-list"),
    pytest.param(
        {"data": "nope", "datasets": "nope", "files": "nope", "diffs": "nope"}, id="strings-for-lists"
    ),
    pytest.param(
        {"data": {"0": {}}, "datasets": {"0": {}}, "files": {"0": "u"}, "diffs": {"0": {}}}, id="objects"
    ),
    pytest.param(JUNK_ENTRIES, id="junk"),
    pytest.param({"diffs": [None, 3, "x", {"update_files": "u", "delete_files": {"a": 1}}]}, id="junk-diffs"),
    pytest.param({"error": "this is not an error status"}, id="error-shaped-200"),
]


@every_tool
@pytest.mark.parametrize("body", GARBAGE_BODIES)
async def test_wrong_top_level_type_is_a_tool_error_and_wrongly_typed_members_are_tolerated(
    client, upstream, scenario, body
):
    """A 2xx body of the wrong top-level JSON type is a tool error, not an empty success.

    Inside a body of the right type the tools stay lenient: a missing or wrongly
    typed list is read as empty, and the result still fits the output schema.
    """
    # Sent as literal JSON text so that `null` arrives as the JSON value, not as an empty body.
    upstream.reply_text(json.dumps(body))
    result = await call(client, scenario.tool, scenario.args)
    assert len(upstream.requests) == 1, "an unusable body is not retried"
    # Author and paper pages are lists of records: an entry that is not a record cannot be
    # reported as one. (Dataset tools skip such entries instead; see the per-tool tests.)
    page_of_records = scenario.tool in ("search_authors", "get_author_papers")
    if not has_expected_top_level_type(scenario.tool, body) or (page_of_records and body is JUNK_ENTRIES):
        message = assert_unexpected_shape(result, scenario.tool)
        assert "oops" not in message, "the unusable body is not echoed"
        return
    assert not result.is_error, text_of(result)
    assert json.loads(text_of(result)) == result.structured_content
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    jsonschema.validate(result.structured_content, listed[scenario.tool].output_schema)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"data": RELEASE_IDS, "total": 5}, id="paged-envelope"),
        pytest.param("2026-12-22", id="a-single-id"),
    ],
)
async def test_list_dataset_releases_requires_an_array_body(client, upstream, body):
    """This endpoint alone answers with a bare array; anything else is not `no releases`."""
    upstream.reply(body)
    result = await call(client, "list_dataset_releases")
    assert_unexpected_shape(result, "list_dataset_releases")
    assert len(upstream.requests) == 1


@pytest.mark.parametrize(
    ("tool", "args", "template", "depth"),
    [
        # 255 levels: the tool succeeds and the SDK then cannot serialise its result.
        ("get_author", {"author_id": "1741101"}, '{"authorId": "1", "extra": NESTED}', 255),
        # Deeper: the tool itself fails while dumping its output model.
        ("get_author", {"author_id": "1741101"}, '{"authorId": "1", "extra": NESTED}', 400),
        ("search_authors", {"query": "Yoshua Bengio"}, '{"data": [{"authorId": "1", "extra": NESTED}]}', 400),
        ("get_author_papers", {"author_id": "1741101"}, '{"data": [{"paperId": "p", "extra": NESTED}]}', 400),
        # Dataset tools copy only the members they know, so the nesting never reaches a result.
        ("get_dataset_release", {}, '{"datasets": [{"name": "papers", "extra": NESTED}]}', 400),
    ],
    ids=["get_author-255", "get_author-400", "search_authors-400", "get_author_papers-400", "release-400"],
)
async def test_deeply_nested_success_body_is_an_error_or_a_valid_result_never_a_crash(
    client, upstream, tool, args, template, depth
):
    """Valid JSON nested deeper than the result serialiser allows must still end in a tool result.

    Far deeper bodies are already refused as invalid JSON while parsing; this is
    the band in between, where parsing succeeds and serialising the result does not.
    Records pass unknown upstream members through, so the nesting reaches the result.
    """
    upstream.reply_text(template.replace("NESTED", "[" * depth + "]" * depth))
    try:
        result = await client.call_tool(tool, args)
    except MCPError as exc:
        pytest.fail(f"{tool} answered with a protocol error instead of a tool result: {exc}")
    assert len(upstream.requests) == 1
    if result.is_error:
        assert_handled_error(result, tool)
    else:
        assert json.loads(text_of(result)) == result.structured_content


@every_tool
@pytest.mark.parametrize("text", ["", " ", "{", '{"data": [', "[1, 2", "undefined", "\ufeff", "nul"])
async def test_empty_or_truncated_success_body_is_a_readable_error(client, upstream, scenario, text):
    upstream.reply_text(text)
    result = await call(client, scenario.tool, scenario.args)
    message = assert_handled_error(result, scenario.tool)
    assert "json" in message.lower()
    assert len(upstream.requests) == 1


def _reject_constant(name: str) -> Any:
    raise AssertionError(f"non-standard JSON constant {name} in a tool result")


@every_tool
@pytest.mark.parametrize(
    "text",
    [
        "NaN",
        "[NaN, Infinity, -Infinity]",
        '{"total": NaN, "offset": 0, "data": [{"authorId": "1", "paperId": "p", "score": Infinity}]}',
        '{"authorId": "1", "name": "N", "externalIds": {"x": NaN}, "extra": -Infinity}',
        '{"release_id": "2026-12-22", "datasets": [{"name": "papers", "size": NaN}], "files": [NaN], "diffs": [NaN]}',
    ],
)
async def test_non_finite_numbers_from_upstream_never_become_invalid_json_in_a_result(
    client, upstream, scenario, text
):
    """Python's JSON parser accepts NaN and Infinity; RFC 8259, and so the MCP wire format, does not."""
    upstream.reply_text(text)
    result = await assert_does_not_crash(client, scenario.tool, scenario.args)
    if not has_expected_top_level_type(scenario.tool, json.loads(text)):
        assert_unexpected_shape(result, scenario.tool)
    if not result.is_error:
        json.loads(text_of(result), parse_constant=_reject_constant)
        json.loads(result.model_dump_json(), parse_constant=_reject_constant)
        json.dumps(result.structured_content, allow_nan=False)


# --------------------------------------------------------------------------- #
# search_authors
# --------------------------------------------------------------------------- #


async def test_search_authors_maps_the_live_response_shape(client, upstream):
    upstream.reply(AUTHOR_SEARCH)
    out = await ok(client, "search_authors", {"query": "Yoshua Bengio", "limit": 2})
    assert out == {"total": 22, "offset": 0, "next": 2, "authors": AUTHOR_SEARCH["data"]}
    assert "data" not in out


async def test_search_authors_forwards_limit_offset_and_fields(client, upstream):
    upstream.reply({"total": 22, "offset": 20, "data": [AUTHOR_SEARCH["data"][0]]})
    out = await ok(
        client,
        "search_authors",
        {
            "query": "bengio",
            "limit": 100,
            "offset": 20,
            "fields": ["name", "hIndex", "homepage", "externalIds"],
        },
    )
    assert upstream.last.params == {
        "query": "bengio",
        "limit": "100",
        "offset": "20",
        "fields": "name,hIndex,homepage,externalIds",
    }
    assert len(upstream.requests) == 1
    assert out["offset"] == 20
    assert "next" not in out, "the last page has no next offset"


@pytest.mark.parametrize(
    "query",
    [
        "Oren Etzioni",
        "José Hernández-Orallo",
        "O'Neil & Sons, J.-P.",
        "李飞飞",
        "a&fields=papers&limit=1000",
        "x?y=1#frag",
        "50% + more / less",
        "name; DROP TABLE authors",
        "q" * 200,
    ],
)
async def test_search_authors_sends_the_query_verbatim_as_one_parameter(client, upstream, query):
    upstream.reply({"total": 0, "offset": 0, "data": []})
    await ok(client, "search_authors", {"query": query})
    assert upstream.last.raw_path == "/graph/v1/author/search"
    assert upstream.last.params == {
        "query": query,
        "limit": "10",
        "offset": "0",
        "fields": DEFAULT_AUTHOR_FIELDS,
    }


async def test_search_authors_no_matches_gives_an_empty_page(client, upstream):
    upstream.reply({"total": 0, "offset": 0, "data": []})
    out = await ok(client, "search_authors", {"query": "zzzz qqqq"})
    assert out == {"total": 0, "offset": 0, "authors": []}


async def test_search_authors_reports_requested_offset_when_upstream_omits_it(client, upstream):
    upstream.reply({"total": 3, "data": []})
    out = await ok(client, "search_authors", {"query": "bengio", "offset": 40})
    assert out["offset"] == 40
    assert out["authors"] == []


async def test_search_authors_accepts_total_typed_as_string(client, upstream):
    """The Graph API definition declares `total` as a string; the output schema promises an integer."""
    upstream.reply({"total": "15117", "offset": 0, "next": 10, "data": []})
    out = await ok(client, "search_authors", {"query": "smith"})
    assert out["total"] == 15117


async def test_search_authors_drops_null_entries_and_null_fields(client, upstream):
    upstream.reply(
        {
            "total": 2,
            "offset": 0,
            "data": [None, {"authorId": "1", "name": "A", "homepage": None, "affiliations": None}],
        }
    )
    out = await ok(client, "search_authors", {"query": "a"})
    assert out["authors"] == [{"authorId": "1", "name": "A"}]


async def test_search_authors_passes_unknown_upstream_fields_through(client, upstream):
    record = {
        "authorId": "1",
        "name": "A",
        "aliases": ["A. A."],
        "papers": [{"paperId": "p" * 40, "title": "T"}],
    }
    upstream.reply({"total": 1, "offset": 0, "data": [record]})
    out = await ok(client, "search_authors", {"query": "a"})
    assert out["authors"] == [record]


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (None, DEFAULT_AUTHOR_FIELDS),
        ([], DEFAULT_AUTHOR_FIELDS),
        (["name"], "name"),
        (["hIndex", "name", "hIndex", "name"], "hIndex,name"),
        (
            [
                "authorId",
                "externalIds",
                "url",
                "name",
                "affiliations",
                "homepage",
                "paperCount",
                "citationCount",
                "hIndex",
            ],
            "authorId,externalIds,url,name,affiliations,homepage,paperCount,citationCount,hIndex",
        ),
    ],
)
@pytest.mark.parametrize("tool", ["search_authors", "get_author"])
async def test_author_fields_argument_becomes_the_fields_parameter(client, upstream, tool, fields, expected):
    upstream.reply({"total": 0, "offset": 0, "data": []} if tool == "search_authors" else AUTHOR)
    args: dict[str, Any] = {"query": "x"} if tool == "search_authors" else {"author_id": "1741101"}
    if fields is not None:
        args["fields"] = fields
    await ok(client, tool, args)
    assert upstream.last.params["fields"] == expected
    assert len(upstream.requests) == 1


@pytest.mark.parametrize(
    ("args", "mentions"),
    [
        ({}, "query"),
        ({"query": ""}, "query"),
        ({"query": "q" * 201}, "query"),
        ({"query": None}, "query"),
        ({"query": ["a", "b"]}, "query"),
        ({"query": "x", "limit": 0}, "limit"),
        ({"query": "x", "limit": -1}, "limit"),
        ({"query": "x", "limit": 101}, "limit"),
        ({"query": "x", "limit": 1000}, "limit"),
        ({"query": "x", "limit": 2.5}, "limit"),
        ({"query": "x", "limit": "many"}, "limit"),
        ({"query": "x", "limit": None}, "limit"),
        ({"query": "x", "offset": -1}, "offset"),
        ({"query": "x", "offset": 1_000_001}, "offset"),
        ({"query": "x", "offset": "first"}, "offset"),
        ({"query": "x", "fields": ["email"]}, "fields"),
        ({"query": "x", "fields": ["name", "papers.title"]}, "fields"),
        ({"query": "x", "fields": ["name,hIndex"]}, "fields"),
        ({"query": "x", "fields": ["NAME"]}, "fields"),
        ({"query": "x", "fields": "name"}, "fields"),
        ({"query": "x", "fields": [""]}, "fields"),
    ],
)
async def test_search_authors_rejects_invalid_arguments_without_calling_upstream(
    client, upstream, args, mentions
):
    upstream.reply(AUTHOR_SEARCH)
    await rejected(client, upstream, "search_authors", args, mentions=mentions)


@pytest.mark.parametrize("args", [{"limit": 1}, {"limit": 100}, {"offset": 0}, {"offset": 1_000_000}])
async def test_search_authors_accepts_boundary_values(client, upstream, args):
    upstream.reply({"total": 0, "offset": 0, "data": []})
    await ok(client, "search_authors", {"query": "x", **args})
    for key, value in args.items():
        assert upstream.last.params[key] == str(value)


# --------------------------------------------------------------------------- #
# get_author
# --------------------------------------------------------------------------- #


async def test_get_author_maps_the_live_response_and_omits_nulls(client, upstream):
    upstream.reply(AUTHOR)
    out = await ok(client, "get_author", {"author_id": "1741101"})
    assert out == {k: v for k, v in AUTHOR.items() if v is not None}
    assert "homepage" not in out
    assert out["affiliations"] == [], "an empty list is data, not an absent value"


@pytest.mark.parametrize("author_id", ["1", "0", "007", "1741101", "2211024206", "9" * 20])
async def test_get_author_puts_the_id_in_the_path(client, upstream, author_id):
    upstream.reply({"authorId": author_id, "name": "N"})
    out = await ok(client, "get_author", {"author_id": author_id})
    assert upstream.last.raw_path == f"/graph/v1/author/{author_id}"
    assert upstream.last.params == {"fields": DEFAULT_AUTHOR_FIELDS}
    assert len(upstream.requests) == 1
    assert out["authorId"] == author_id


async def test_get_author_passes_unknown_upstream_fields_through(client, upstream):
    body = {**AUTHOR, "homepage": "https://example.org/~oren", "aliases": ["O. Etzioni"], "papers": []}
    upstream.reply(body)
    out = await ok(client, "get_author", {"author_id": "1741101"})
    assert out == body


INVALID_AUTHOR_IDS = [
    pytest.param("", id="empty"),
    pytest.param(" ", id="blank"),
    pytest.param("abc", id="letters"),
    pytest.param("12a", id="trailing-letter"),
    pytest.param("a12", id="leading-letter"),
    pytest.param("Oren Etzioni", id="a-name"),
    pytest.param("17 41101", id="inner-space"),
    pytest.param(" 1741101", id="leading-space"),
    pytest.param("1741101 ", id="trailing-space"),
    pytest.param("1741101\n", id="trailing-newline"),
    pytest.param("1741101\r\nX-Injected: 1", id="header-injection"),
    pytest.param("-5", id="negative"),
    pytest.param("+5", id="plus-sign"),
    pytest.param("1.5", id="decimal"),
    pytest.param("1e3", id="exponent"),
    pytest.param("0x1F", id="hex"),
    pytest.param("1,2", id="comma-list"),
    pytest.param("1741101/papers", id="sub-path"),
    pytest.param("1741101/", id="trailing-slash"),
    pytest.param("/1741101", id="leading-slash"),
    pytest.param("../paper/search", id="dot-dot"),
    pytest.param("..", id="dots-only"),
    pytest.param("1741101/../../../datasets/v1/release", id="traversal"),
    pytest.param("1741101?fields=papers", id="query-string"),
    pytest.param("1741101#frag", id="fragment"),
    pytest.param("1741101%2Fpapers", id="encoded-slash"),
    pytest.param("%31%32", id="percent-encoded-digits"),
    pytest.param("1741101\\papers", id="backslash"),
    pytest.param("1741101;x=1", id="path-parameter"),
    pytest.param("@evil.example/1", id="authority"),
    pytest.param("https://www.semanticscholar.org/author/1741101", id="url"),
    pytest.param("search", id="reserved-word-search"),
    pytest.param("batch", id="reserved-word-batch"),
    pytest.param("1" * 21, id="too-long"),
    pytest.param("\u00b2\u00b3", id="superscript-digits"),
    pytest.param("\u2167", id="roman-numeral"),
]


@pytest.mark.parametrize("tool", ["get_author", "get_author_papers"])
@pytest.mark.parametrize("author_id", INVALID_AUTHOR_IDS)
async def test_author_tools_reject_a_non_numeric_author_id_without_calling_upstream(
    client, upstream, tool, author_id
):
    upstream.reply(AUTHOR)
    await rejected(client, upstream, tool, {"author_id": author_id}, mentions="author_id")


@pytest.mark.parametrize("tool", ["get_author", "get_author_papers"])
@pytest.mark.parametrize(
    "args", [{}, {"author_id": None}, {"author_id": ["1741101"]}, {"author_id": {"id": 1}}]
)
async def test_author_tools_require_an_author_id_string(client, upstream, tool, args):
    upstream.reply(AUTHOR)
    await rejected(client, upstream, tool, args, mentions="author_id")


@pytest.mark.parametrize(
    "fields",
    [["email"], ["papers"], ["papers.title"], ["name,hIndex"], ["title"], "name", [1], [None]],
)
async def test_get_author_rejects_unknown_fields_without_calling_upstream(client, upstream, fields):
    upstream.reply(AUTHOR)
    await rejected(
        client, upstream, "get_author", {"author_id": "1741101", "fields": fields}, mentions="fields"
    )


async def test_get_author_404_carries_the_live_upstream_message(client, upstream):
    upstream.reply({"error": "Author with id 99999999999999 not found"}, status=404)
    result = await call(client, "get_author", {"author_id": "99999999999999"})
    message = assert_handled_error(result, "get_author")
    assert "Author with id 99999999999999 not found" in message
    assert upstream.last.raw_path == "/graph/v1/author/99999999999999"
    assert len(upstream.requests) == 1


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"authorId": 1741101, "name": "N"}, id="numeric-author-id"),
        pytest.param({"authorId": "1", "paperCount": "many"}, id="count-not-a-number"),
        pytest.param({"authorId": "1", "affiliations": "MIT"}, id="affiliations-not-a-list"),
        pytest.param({"authorId": "1", "affiliations": [None, 3]}, id="affiliations-of-junk"),
        pytest.param({"authorId": "1", "externalIds": ["DBLP"]}, id="external-ids-not-an-object"),
        pytest.param({"authorId": ["1"], "name": {"first": "N"}}, id="nested-wrong-types"),
        pytest.param({"authorId": "1", "hIndex": 12.5}, id="fractional-h-index"),
        pytest.param({"authorId": "1", "url": 5, "homepage": False}, id="non-string-urls"),
    ],
)
async def test_get_author_reports_wrongly_typed_fields_as_an_unexpected_shape(client, upstream, body):
    """A documented field of the wrong type cannot be passed off under the advertised output schema."""
    upstream.reply(body)
    result = await call(client, "get_author", {"author_id": "1"})
    assert_unexpected_shape(result, "get_author")
    assert len(upstream.requests) == 1


async def test_get_author_summary_does_not_promise_fields_outside_the_default(client, upstream):
    """`homepage` is not fetched by default, so the description may only offer it on request."""
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    summary = (listed["get_author"].description or "").split("\n\n")[0]
    assert summary.startswith("Get an author's profile")
    assert "homepage" not in summary.lower()
    upstream.reply(AUTHOR)
    upstream.reply({"name": "Oren Etzioni", "homepage": "https://example.org/~oren"})
    await ok(client, "get_author", {"author_id": "1741101"})
    assert "homepage" not in upstream.last.params["fields"].split(",")
    out = await ok(client, "get_author", {"author_id": "1741101", "fields": ["name", "homepage"]})
    assert upstream.last.params["fields"] == "name,homepage"
    assert out == {"name": "Oren Etzioni", "homepage": "https://example.org/~oren"}


async def test_unpaired_surrogate_in_an_author_record_is_replaced_not_fatal(client, upstream):
    r"""JSON may escape half a surrogate pair (`"\ud83d"`); UTF-8, and so every MCP transport, cannot carry one."""
    upstream.reply_text(
        '{"authorId": "1", "name": "Lone \\ud83d half", "affiliations": ["\\udc00 Lab"], "note": "\\ud83d\\ude00"}'
    )
    result = await call(client, "get_author", {"author_id": "1"})
    assert not result.is_error, text_of(result)
    assert result.structured_content == {
        "authorId": "1",
        "name": "Lone \ufffd half",
        "affiliations": ["\ufffd Lab"],
        "note": "\U0001f600",
    }
    assert json.loads(text_of(result).encode("utf-8")) == result.structured_content


async def test_unpaired_surrogate_in_an_upstream_error_message_is_replaced(client, upstream):
    upstream.reply_text('{"error": "Author \\ud83d not found"}', status=404)
    result = await call(client, "get_author", {"author_id": "1"})
    message = assert_handled_error(result, "get_author")
    assert "Author \ufffd not found" in message
    assert message.encode("utf-8")


async def test_unexpected_shape_is_logged_by_location_and_type_without_the_upstream_value(
    client, upstream, caplog
):
    """Upstream values are third-party text; the log says where the shape was wrong, not what was there."""
    upstream.reply({"authorId": "1", "paperCount": "PRIVATE-COUNT", "affiliations": "PRIVATE-AFFILIATION"})
    upstream.reply("PRIVATE-BODY")
    with caplog.at_level(logging.DEBUG):
        for _ in range(2):
            result = await call(client, "get_author", {"author_id": "1"})
            assert "PRIVATE" not in assert_unexpected_shape(result, "get_author")
    logged = [record.getMessage() for record in caplog.records if record.name == "semanticscholar_mcp.server"]
    assert len(logged) == 2
    assert "paperCount" in logged[0]
    assert "affiliations" in logged[0]
    assert "str where an object was expected" in logged[1]
    assert "PRIVATE" not in caplog.text


# --------------------------------------------------------------------------- #
# get_author_papers
# --------------------------------------------------------------------------- #


async def test_get_author_papers_maps_the_live_response_shape(client, upstream):
    upstream.reply(AUTHOR_PAPERS)
    out = await ok(client, "get_author_papers", {"author_id": "1741101", "limit": 2})
    assert out == {"offset": 0, "next": 2, "papers": AUTHOR_PAPERS["data"]}
    assert "total" not in out, "the author-papers endpoint reports no total"


async def test_get_author_papers_forwards_paging_fields_and_date_filter(client, upstream):
    upstream.reply({"offset": 200, "data": []})
    out = await ok(
        client,
        "get_author_papers",
        {
            "author_id": "1741101",
            "limit": 100,
            "offset": 200,
            "publication_date_or_year": "2015:2020",
            "fields": ["title", "year", "citationCount", "title"],
        },
    )
    assert upstream.last.raw_path == "/graph/v1/author/1741101/papers"
    assert upstream.last.params == {
        "limit": "100",
        "offset": "200",
        "fields": "title,year,citationCount",
        "publicationDateOrYear": "2015:2020",
    }
    assert len(upstream.requests) == 1
    assert out == {"offset": 200, "papers": []}


async def test_get_author_papers_omits_the_date_filter_by_default(client, upstream):
    upstream.reply(AUTHOR_PAPERS)
    await ok(client, "get_author_papers", {"author_id": "1741101"})
    assert "publicationDateOrYear" not in upstream.last.params
    assert set(upstream.last.params) == {"limit", "offset", "fields"}


@pytest.mark.parametrize(
    "value",
    # The examples from the Graph API definition of publicationDateOrYear.
    ["2019-03-05", "2019-03", "2019", "2016-03-05:2020-06-06", "1981-08-25:", ":2015-01", "2015:2020"],
)
async def test_get_author_papers_accepts_every_documented_date_range_form(client, upstream, value):
    upstream.reply({"offset": 0, "data": []})
    await ok(client, "get_author_papers", {"author_id": "1741101", "publication_date_or_year": value})
    assert upstream.last.params["publicationDateOrYear"] == value
    assert len(upstream.requests) == 1


@pytest.mark.parametrize(
    "value",
    [
        "",
        ":",
        "last year",
        "19",
        "20190305",
        "2019/03/05",
        "2019-3-5",
        "2019-03-05T00:00:00",
        "2015:2020:2025",
        "2015-2020",
        "2015..2020",
        "2019 ",
        "2019\n",
        "2019&fields=abstract",
    ],
)
async def test_get_author_papers_rejects_malformed_date_ranges(client, upstream, value):
    upstream.reply(AUTHOR_PAPERS)
    await rejected(
        client,
        upstream,
        "get_author_papers",
        {"author_id": "1741101", "publication_date_or_year": value},
        mentions="publication_date_or_year",
    )


@pytest.mark.parametrize(
    ("args", "mentions"),
    [
        ({"limit": 0}, "limit"),
        ({"limit": -3}, "limit"),
        ({"limit": 101}, "limit"),
        ({"limit": 1000}, "limit"),
        ({"limit": "all"}, "limit"),
        ({"limit": 10.5}, "limit"),
        ({"offset": -1}, "offset"),
        ({"offset": 1_000_001}, "offset"),
        ({"offset": "next"}, "offset"),
        ({"fields": ["hIndex"]}, "fields"),
        ({"fields": ["citations.title"]}, "fields"),
        ({"fields": "title"}, "fields"),
    ],
)
async def test_get_author_papers_rejects_invalid_arguments_without_calling_upstream(
    client, upstream, args, mentions
):
    upstream.reply(AUTHOR_PAPERS)
    await rejected(client, upstream, "get_author_papers", {"author_id": "1741101", **args}, mentions=mentions)


@pytest.mark.parametrize("args", [{"limit": 1}, {"limit": 100}, {"offset": 1_000_000}])
async def test_get_author_papers_accepts_boundary_values(client, upstream, args):
    upstream.reply({"offset": 0, "data": []})
    await ok(client, "get_author_papers", {"author_id": "1741101", **args})
    for key, value in args.items():
        assert upstream.last.params[key] == str(value)


async def test_get_author_papers_reports_requested_offset_when_upstream_omits_it(client, upstream):
    upstream.reply({"data": [AUTHOR_PAPERS["data"][0]]})
    out = await ok(client, "get_author_papers", {"author_id": "1741101", "offset": 60})
    assert out["offset"] == 60
    assert "next" not in out


async def test_get_author_papers_keeps_upstream_order_and_drops_null_entries(client, upstream):
    papers = [{"paperId": f"{i:040x}", "title": f"Paper {i}", "year": 2000 + i} for i in (5, 1, 9, 3)]
    upstream.reply({"offset": 0, "data": [papers[0], None, papers[1], None, papers[2], papers[3]]})
    out = await ok(client, "get_author_papers", {"author_id": "1741101"})
    assert out["papers"] == papers


async def test_get_author_papers_caps_very_long_author_lists_and_flags_the_cut(client, upstream):
    def paper(n_authors: int) -> dict[str, Any]:
        return {
            "paperId": f"{n_authors:040x}",
            "title": f"{n_authors} authors",
            "authors": [{"authorId": str(i), "name": f"Author {i}"} for i in range(n_authors)],
        }

    upstream.reply({"offset": 0, "data": [paper(3000), paper(20), paper(21), paper(0)]})
    out = await ok(client, "get_author_papers", {"author_id": "1741101"})
    huge, exact, over, none = out["papers"]
    assert huge["authors"] == paper(3000)["authors"][:20]
    assert huge["authorsTruncated"] is True
    assert exact == paper(20), "a list within the cap is untouched and not flagged"
    assert len(over["authors"]) == 20
    assert over["authorsTruncated"] is True
    assert none == paper(0)


async def test_get_author_papers_keeps_null_author_ids_out_but_authors_in(client, upstream):
    """Authors without a profile have `authorId: null` upstream; the author stays, the null is omitted."""
    paper = {"paperId": "a" * 40, "title": "T", "authors": [{"authorId": None, "name": "No Profile"}]}
    upstream.reply({"offset": 0, "data": [paper]})
    out = await ok(client, "get_author_papers", {"author_id": "1741101"})
    assert out["papers"] == [{"paperId": "a" * 40, "title": "T", "authors": [{"name": "No Profile"}]}]


async def test_get_author_papers_404_for_unknown_author(client, upstream):
    upstream.reply({"error": "Author with id 99999999999999 not found"}, status=404)
    result = await call(client, "get_author_papers", {"author_id": "99999999999999"})
    message = assert_handled_error(result, "get_author_papers")
    assert "Author with id 99999999999999 not found" in message
    assert upstream.last.raw_path == "/graph/v1/author/99999999999999/papers"


@pytest.mark.parametrize("fields", [["tldr"], ["title", "tldr"]])
async def test_get_author_papers_rejects_tldr_locally(client, upstream, fields):
    """The author-papers endpoint answers `tldr` with HTTP 400, so the field is not offered here."""
    upstream.reply({"error": "Unrecognized or unsupported fields: [tldr]"}, status=400)
    await rejected(
        client, upstream, "get_author_papers", {"author_id": "1741101", "fields": fields}, mentions="fields"
    )


async def test_get_author_papers_offers_every_paper_field_except_tldr(client):
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    schema = listed["get_author_papers"].input_schema["properties"]["fields"]
    (array,) = [option for option in schema["anyOf"] if option.get("type") == "array"]
    offered = array["items"]["enum"]
    assert len(offered) == len(set(offered)) == 21
    assert "tldr" not in offered
    assert {"abstract", "authors", "externalIds", "publicationVenue", "citationStyles"} <= set(offered)
    assert "tldr" not in schema["description"], "the description must not suggest a field the tool refuses"
    assert schema["description"].endswith("Add abstract when you need a summary.")


async def test_get_author_papers_accepts_a_publication_venue_as_record_or_bare_id(client, upstream):
    """Most endpoints return the venue as an object; some return only its ID, and both fit the schema."""
    papers = [
        {"paperId": "a" * 40, "publicationVenue": {"id": "v-1", "name": "Nature", "type": "journal"}},
        {"paperId": "b" * 40, "publicationVenue": "v-1"},
    ]
    upstream.reply({"offset": 0, "data": papers})
    out = await ok(
        client, "get_author_papers", {"author_id": "1741101", "fields": ["paperId", "publicationVenue"]}
    )
    assert out["papers"] == papers
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    jsonschema.validate(out, listed["get_author_papers"].output_schema)


# --------------------------------------------------------------------------- #
# Author records returned by the paper tools (get_paper_authors, search_snippets)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(None, id="null"),
        pytest.param([{"authorId": "1741101", "name": "Oren Etzioni"}], id="bare-list-of-authors"),
        pytest.param("oops", id="string"),
    ],
)
async def test_get_paper_authors_requires_an_object_body(client, upstream, body):
    upstream.reply_text(json.dumps(body))
    result = await call(client, "get_paper_authors", PAPER_AUTHORS_ARGS)
    assert_unexpected_shape(result, "get_paper_authors")
    assert upstream.last.raw_path == "/graph/v1/paper/CorpusId:215416146/authors"
    assert len(upstream.requests) == 1


async def test_get_paper_authors_reads_a_missing_or_wrongly_typed_author_list_as_empty(client, upstream):
    upstream.reply({"offset": 0})
    upstream.reply({"offset": 0, "data": "nope"})
    for _ in range(2):
        assert await ok(client, "get_paper_authors", PAPER_AUTHORS_ARGS) == {"offset": 0, "authors": []}


@pytest.mark.parametrize(
    "authors",
    [
        pytest.param(["Oren Etzioni", "Kyle Lo"], id="names"),
        pytest.param([{"authorId": "1741101", "name": "Oren Etzioni"}, "Kyle Lo"], id="records-and-names"),
    ],
)
async def test_snippet_authors_as_names_or_records_fit_the_output_schema(client, upstream, authors):
    upstream.reply(
        {
            "data": [
                {
                    "score": 0.56,
                    "snippet": {
                        "text": "We release the platform.",
                        "snippetKind": "body",
                        "section": "Intro",
                    },
                    "paper": {
                        "corpusId": "256194545",
                        "title": "The Semantic Scholar Open Data Platform",
                        "authors": authors,
                        "openAccessInfo": {"license": "CCBY", "status": "GREEN"},
                    },
                }
            ]
        }
    )
    out = await ok(client, "search_snippets", {"query": "open data platform"})
    assert out["snippets"][0]["paper"]["authors"] == authors
    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    jsonschema.validate(out, listed["search_snippets"].output_schema)


# --------------------------------------------------------------------------- #
# list_dataset_releases
# --------------------------------------------------------------------------- #


def weekly_releases(count: int) -> list[str]:
    """`count` distinct date stamps spanning several years, oldest first."""
    stamps = [
        f"{year}-{month:02d}-{day:02d}"
        for year in (2023, 2024, 2025, 2026)
        for month in range(1, 13)
        for day in (3, 17)
    ]
    assert count <= len(stamps)
    return stamps[-count:]


async def test_list_dataset_releases_requests_the_collection_with_a_trailing_slash(client, upstream):
    upstream.reply(RELEASE_IDS)
    await ok(client, "list_dataset_releases")
    assert upstream.last.raw_path == "/datasets/v1/release/"
    assert upstream.last.params == {}
    assert len(upstream.requests) == 1


async def test_list_dataset_releases_sorts_newest_first_whatever_the_upstream_order(client, upstream):
    shuffled = [
        "2024-01-02",
        "2026-12-22",
        "2023-08-01",
        "2026-02-10",
        "2025-12-30",
        "2026-11-03",
        "2022-01-17",
    ]
    upstream.reply(shuffled)
    out = await ok(client, "list_dataset_releases")
    assert out == {
        "total": 7,
        "latest": "2026-12-22",
        "releases": [
            "2026-12-22",
            "2026-11-03",
            "2026-02-10",
            "2025-12-30",
            "2024-01-02",
            "2023-08-01",
            "2022-01-17",
        ],
    }


async def test_list_dataset_releases_handles_upstream_oldest_first_order(client, upstream):
    """The live API lists releases oldest first; the tool promises newest first."""
    oldest_first = weekly_releases(12)
    upstream.reply(oldest_first)
    out = await ok(client, "list_dataset_releases")
    assert out["releases"] == oldest_first[::-1]
    assert out["latest"] == oldest_first[-1]


async def test_list_dataset_releases_default_limit_is_twenty_of_all(client, upstream):
    everything = weekly_releases(60)
    upstream.reply(everything)
    out = await ok(client, "list_dataset_releases")
    assert out["total"] == 60, "total counts every release, not just the returned page"
    assert out["latest"] == everything[-1]
    assert out["releases"] == everything[::-1][:20]


@pytest.mark.parametrize(("limit", "returned"), [(1, 1), (2, 2), (59, 59), (60, 60), (61, 60), (500, 60)])
async def test_list_dataset_releases_applies_limit_to_the_newest(client, upstream, limit, returned):
    everything = weekly_releases(60)
    upstream.reply(everything)
    out = await ok(client, "list_dataset_releases", {"limit": limit})
    assert out["releases"] == everything[::-1][:returned]
    assert out["total"] == 60
    assert out["latest"] == everything[-1]
    assert upstream.last.params == {}, "limit is applied locally; the endpoint takes no parameters"
    assert len(upstream.requests) == 1


async def test_list_dataset_releases_with_no_releases(client, upstream):
    upstream.reply([])
    out = await ok(client, "list_dataset_releases")
    assert out == {"total": 0, "releases": []}
    assert "latest" not in out


async def test_list_dataset_releases_ignores_entries_that_are_not_strings(client, upstream):
    upstream.reply(
        ["2026-12-01", None, 20261208, {"release_id": "2026-12-15"}, ["2026-12-22"], "2026-12-08", True]
    )
    out = await ok(client, "list_dataset_releases")
    assert out == {"total": 2, "latest": "2026-12-08", "releases": ["2026-12-08", "2026-12-01"]}


@pytest.mark.parametrize("limit", [0, -1, 501, 10_000, "all", 2.5, None, [5]])
async def test_list_dataset_releases_rejects_out_of_range_limit(client, upstream, limit):
    upstream.reply(RELEASE_IDS)
    await rejected(client, upstream, "list_dataset_releases", {"limit": limit}, mentions="limit")


# --------------------------------------------------------------------------- #
# get_dataset_release
# --------------------------------------------------------------------------- #

VALID_RELEASE_IDS = ["latest", "2026-12-22", "2022-01-17", "2023-08-01", "1999-01-01"]

INVALID_RELEASE_IDS = [
    pytest.param("", id="empty"),
    pytest.param(" ", id="blank"),
    pytest.param("2026-1-1", id="unpadded"),
    pytest.param("2026-12-2", id="short-day"),
    pytest.param("26-12-22", id="short-year"),
    pytest.param("20261222", id="no-dashes"),
    pytest.param("2026/12/22", id="slashes"),
    pytest.param("2026-12", id="month-only"),
    pytest.param("2026", id="year-only"),
    pytest.param("2026-12-22T00:00:00Z", id="timestamp"),
    pytest.param("2026-12-22 ", id="trailing-space"),
    pytest.param(" 2026-12-22", id="leading-space"),
    pytest.param("2026-12-22\n", id="trailing-newline"),
    pytest.param("latest\n", id="latest-newline"),
    pytest.param("2026-12-22/", id="trailing-slash"),
    pytest.param("2026-12-22/dataset/papers", id="sub-path"),
    pytest.param("latest/../x", id="latest-traversal"),
    pytest.param("../latest", id="parent"),
    pytest.param("..", id="dots-only"),
    pytest.param("latest?x=1", id="query-string"),
    pytest.param("latest#frag", id="fragment"),
    pytest.param("latest%2F..", id="encoded-slash"),
    pytest.param("Latest", id="capitalised"),
    pytest.param("LATEST", id="upper-case"),
    pytest.param("newest", id="other-word"),
    pytest.param("latest-1", id="latest-suffix"),
    pytest.param("xlatest", id="latest-prefix"),
    pytest.param("2026-12-22,2026-12-15", id="two-ids"),
]


@pytest.mark.parametrize("release_id", VALID_RELEASE_IDS)
async def test_get_dataset_release_puts_the_release_id_in_the_path(client, upstream, release_id):
    upstream.reply(RELEASE)
    await ok(client, "get_dataset_release", {"release_id": release_id})
    assert upstream.last.raw_path == f"/datasets/v1/release/{release_id}"
    assert upstream.last.params == {}, "include_readme is applied locally; the endpoint takes no parameters"
    assert len(upstream.requests) == 1


async def test_get_dataset_release_defaults_to_latest(client, upstream):
    upstream.reply(RELEASE)
    out = await ok(client, "get_dataset_release")
    assert upstream.last.raw_path == "/datasets/v1/release/latest"
    assert out["releaseId"] == "2026-12-22", "the resolved release ID is reported, not the word `latest`"


async def test_get_dataset_release_maps_names_and_descriptions_without_readmes(client, upstream):
    upstream.reply(RELEASE)
    result = await call(client, "get_dataset_release", {"release_id": "2026-12-22"})
    assert not result.is_error
    out = result.structured_content
    assert out == {
        "releaseId": "2026-12-22",
        "datasets": [{"name": d["name"], "description": d["description"]} for d in RELEASE["datasets"]],
    }
    assert [d["name"] for d in out["datasets"]] == list(DATASET_NAMES), "upstream order is preserved"
    # No README text, and no upstream snake_case/upper-case keys, anywhere in the result.
    serialized = result.model_dump_json()
    assert "ATTRIBUTION" not in serialized
    assert "SCHEMA" not in serialized
    assert "release_id" not in serialized
    assert "README" not in serialized


async def test_get_dataset_release_include_readme_returns_readmes_unmodified(client, upstream):
    upstream.reply(RELEASE)
    out = await ok(client, "get_dataset_release", {"release_id": "2026-12-22", "include_readme": True})
    assert out == {
        "releaseId": "2026-12-22",
        "readme": RELEASE_README,
        "datasets": [
            {"name": d["name"], "description": d["description"], "readme": d["README"]}
            for d in RELEASE["datasets"]
        ],
    }
    assert "README" not in out
    assert all("README" not in d for d in out["datasets"])
    assert len(upstream.requests) == 1
    assert upstream.last.params == {}


async def test_get_dataset_release_include_readme_when_upstream_has_none(client, upstream):
    upstream.reply(
        {"release_id": "2022-01-17", "datasets": [{"name": "papers", "description": "Core paper metadata"}]}
    )
    out = await ok(client, "get_dataset_release", {"release_id": "2022-01-17", "include_readme": True})
    assert out == {
        "releaseId": "2022-01-17",
        "datasets": [{"name": "papers", "description": "Core paper metadata"}],
    }


async def test_get_dataset_release_with_no_datasets(client, upstream):
    upstream.reply({"release_id": "2022-01-17", "README": "terms", "datasets": []})
    out = await ok(client, "get_dataset_release", {"release_id": "2022-01-17"})
    assert out == {"releaseId": "2022-01-17", "datasets": []}


async def test_get_dataset_release_skips_dataset_entries_that_are_not_objects(client, upstream):
    upstream.reply(
        {
            "release_id": "2026-12-22",
            "datasets": [
                None,
                "papers",
                7,
                ["abstracts"],
                {"name": "tldrs", "description": "Machine-generated summaries."},
                True,
                {"name": "s2orc_v2"},
            ],
        }
    )
    out = await ok(client, "get_dataset_release")
    assert out == {
        "releaseId": "2026-12-22",
        "datasets": [{"name": "tldrs", "description": "Machine-generated summaries."}, {"name": "s2orc_v2"}],
    }


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            {"datasets": [{"name": "papers", "description": "d"}]},
            {"datasets": [{"name": "papers", "description": "d"}]},
            id="no-release-id",
        ),
        pytest.param(
            {"release_id": "2026-12-22"}, {"releaseId": "2026-12-22", "datasets": []}, id="no-datasets"
        ),
        pytest.param(
            {"release_id": "2026-12-22", "datasets": None},
            {"releaseId": "2026-12-22", "datasets": []},
            id="datasets-null",
        ),
        pytest.param(
            {"release_id": "2026-12-22", "datasets": "papers"},
            {"releaseId": "2026-12-22", "datasets": []},
            id="datasets-a-string",
        ),
        pytest.param(
            {"release_id": "2026-12-22", "datasets": {"papers": {}}},
            {"releaseId": "2026-12-22", "datasets": []},
            id="datasets-an-object",
        ),
    ],
)
@pytest.mark.parametrize("include_readme", [False, True])
async def test_get_dataset_release_reads_a_missing_or_wrongly_typed_dataset_list_as_empty(
    client, upstream, body, expected, include_readme
):
    upstream.reply(body)
    assert await ok(client, "get_dataset_release", {"include_readme": include_readme}) == expected
    assert len(upstream.requests) == 1


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            {"release_id": "2026-12-22", "datasets": [{"description": "nameless"}]}, id="dataset-without-name"
        ),
        pytest.param({"release_id": "2026-12-22", "datasets": [{}]}, id="empty-dataset"),
        pytest.param({"release_id": "2026-12-22", "datasets": [{"name": None}]}, id="null-name"),
        pytest.param(
            {"release_id": "2026-12-22", "datasets": [{"name": 5, "description": 6}]}, id="numeric-name"
        ),
        pytest.param({"release_id": 20261222, "datasets": []}, id="numeric-release-id"),
        pytest.param({"release_id": ["2026-12-22"], "README": {"a": 1}, "datasets": []}, id="wrong-types"),
    ],
)
@pytest.mark.parametrize("include_readme", [False, True])
async def test_get_dataset_release_reports_wrongly_typed_values_as_an_unexpected_shape(
    client, upstream, body, include_readme
):
    """A dataset without a usable name cannot be named in a follow-up call, so it is not listed as one."""
    upstream.reply(body)
    result = await call(client, "get_dataset_release", {"include_readme": include_readme})
    assert_unexpected_shape(result, "get_dataset_release")
    assert len(upstream.requests) == 1


async def test_get_dataset_release_only_reads_readmes_when_asked_for_them(client, upstream):
    """A README of the wrong type matters only to a call that returns READMEs."""
    upstream.reply({"release_id": "2026-12-22", "README": 5, "datasets": [{"name": "p", "README": []}]})
    assert await ok(client, "get_dataset_release") == {"releaseId": "2026-12-22", "datasets": [{"name": "p"}]}
    result = await call(client, "get_dataset_release", {"include_readme": True})
    assert_unexpected_shape(result, "get_dataset_release")


async def test_get_dataset_release_without_release_id_or_datasets_keys_is_empty_not_an_error(
    client, upstream
):
    upstream.reply({"datasets": [{"name": "papers", "description": "d"}]})
    assert await ok(client, "get_dataset_release") == {"datasets": [{"name": "papers", "description": "d"}]}


@pytest.mark.parametrize("release_id", INVALID_RELEASE_IDS)
async def test_get_dataset_release_rejects_bad_release_ids_without_calling_upstream(
    client, upstream, release_id
):
    upstream.reply(RELEASE)
    await rejected(client, upstream, "get_dataset_release", {"release_id": release_id}, mentions="release_id")


@pytest.mark.parametrize(
    ("args", "mentions"),
    [
        ({"release_id": None}, "release_id"),
        ({"release_id": 20261222}, "release_id"),
        ({"release_id": ["latest"]}, "release_id"),
        ({"include_readme": "sometimes"}, "include_readme"),
        ({"include_readme": None}, "include_readme"),
        ({"include_readme": [True]}, "include_readme"),
    ],
)
async def test_get_dataset_release_rejects_wrongly_typed_arguments(client, upstream, args, mentions):
    upstream.reply(RELEASE)
    await rejected(client, upstream, "get_dataset_release", args, mentions=mentions)


async def test_get_dataset_release_404_for_unknown_release(client, upstream):
    upstream.reply({"error": "Release 1999-01-01 not found"}, status=404)
    result = await call(client, "get_dataset_release", {"release_id": "1999-01-01"})
    message = assert_handled_error(result, "get_dataset_release")
    assert "not found" in message.lower()
    assert "Release 1999-01-01 not found" in message
    assert len(upstream.requests) == 1


# --------------------------------------------------------------------------- #
# get_dataset_download_links
# --------------------------------------------------------------------------- #

VALID_DATASET_NAMES = [
    "papers",
    "abstracts",
    "authors",
    "citations",
    "tldrs",
    "s2orc",
    "s2orc_v2",
    "embeddings-specter_v1",
    "embeddings-specter_v2",
    "paper-ids",
    "publication-venues",
    "a",
    "7",
    "v1.2",
    "A" * 64,
]

INVALID_DATASET_NAMES = [
    pytest.param("", id="empty"),
    pytest.param(" ", id="blank"),
    pytest.param(".", id="dot"),
    pytest.param("..", id="dot-dot"),
    pytest.param("...", id="dots-only"),
    pytest.param(".hidden", id="leading-dot"),
    pytest.param("-papers", id="leading-dash"),
    pytest.param("_papers", id="leading-underscore"),
    pytest.param("papers/abstracts", id="slash"),
    pytest.param("papers/", id="trailing-slash"),
    pytest.param("/papers", id="leading-slash"),
    pytest.param("papers/../../release", id="traversal"),
    pytest.param("../../graph/v1/paper/search", id="escape-to-graph-api"),
    pytest.param("papers\\abstracts", id="backslash"),
    pytest.param("papers?limit=1", id="query-string"),
    pytest.param("papers#frag", id="fragment"),
    pytest.param("papers%2Fabstracts", id="encoded-slash"),
    pytest.param("%2e%2e", id="encoded-dots"),
    pytest.param("pa pers", id="inner-space"),
    pytest.param(" papers", id="leading-space"),
    pytest.param("papers ", id="trailing-space"),
    pytest.param("papers\n", id="trailing-newline"),
    pytest.param("papers\x00", id="nul"),
    pytest.param("papers,abstracts", id="comma-list"),
    pytest.param("papers;x", id="semicolon"),
    pytest.param("papers:v2", id="colon"),
    pytest.param("papers@host", id="at-sign"),
    pytest.param("pàpers", id="non-ascii-letter"),
    pytest.param(fullwidth("s2orc_v2"), id="fullwidth-digit"),
    pytest.param("x" * 65, id="over-long-65"),
    pytest.param("x" * 5000, id="over-long-5000"),
]


@pytest.mark.parametrize("dataset_name", VALID_DATASET_NAMES)
@pytest.mark.parametrize("release_id", ["latest", "2026-12-22"])
async def test_download_links_path_is_release_then_dataset(client, upstream, dataset_name, release_id):
    upstream.reply(dataset_body(dataset_name, 3))
    out = await ok(client, DOWNLOAD, {"dataset_name": dataset_name, "release_id": release_id})
    assert upstream.last.raw_path == f"/datasets/v1/release/{release_id}/dataset/{dataset_name}"
    assert upstream.last.path == upstream.last.raw_path
    assert upstream.last.params == {}
    assert upstream.last.method == "GET"
    assert len(upstream.requests) == 1
    assert out["name"] == dataset_name


async def test_download_links_never_forward_paging_or_readme_arguments_upstream(client, upstream):
    upstream.reply(dataset_body())
    await ok(client, DOWNLOAD, {"dataset_name": "papers", "limit": 5, "offset": 10, "include_readme": True})
    assert upstream.last.raw_path == "/datasets/v1/release/latest/dataset/papers"
    assert upstream.last.params == {}


async def test_download_links_default_page_maps_the_dataset_metadata(client, upstream):
    body = dataset_body("s2orc_v2", 30)
    upstream.reply(body)
    out = await ok(client, DOWNLOAD, {"dataset_name": "s2orc_v2", "release_id": "2026-12-22"})
    assert out == {
        "name": "s2orc_v2",
        "description": body["description"],
        "fileCount": 30,
        "offset": 0,
        "next": 10,
        "files": body["files"][:10],
    }
    assert "readme" not in out
    assert "README" not in out


async def test_download_links_include_readme_returns_it_unmodified(client, upstream):
    body = dataset_body("embeddings-specter_v2", 2)
    upstream.reply(body)
    out = await ok(client, DOWNLOAD, {"dataset_name": "embeddings-specter_v2", "include_readme": True})
    assert out["readme"] == body["README"]
    assert "README" not in out
    assert out["files"] == body["files"]


async def test_download_links_readme_is_left_out_by_default(client, upstream):
    upstream.reply(dataset_body("papers", 2))
    result = await call(client, DOWNLOAD, {"dataset_name": "papers"})
    assert not result.is_error
    assert "readme" not in result.structured_content
    assert "SCHEMA" not in result.model_dump_json()


async def test_download_links_presigned_urls_are_returned_byte_for_byte(client, upstream):
    tricky = [
        presigned("papers", 0),
        "https://ai2-s2ag.s3.amazonaws.com/staging/2026-12-22/papers/part%2000.gz?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=ASIAEXAMPLE%2F20261226%2Fus-west-2%2Fs3%2Faws4_request&X-Amz-Date=20261226T000000Z"
        "&X-Amz-Expires=604800&X-Amz-SignedHeaders=host&X-Amz-Signature=" + "0123456789abcdef" * 4,
        "https://example-bucket.s3.us-west-2.amazonaws.com/a+b/c%2Bd/%E2%9C%93.gz?sig=a/b+c==&x=1&x=2&empty=#frag",
        "http://plain.example/UPPER/lower/MiXeD.JSONL.GZ?Q=%7B%22a%22%3A1%7D&token=<>\"'\\&amp;é",
        "s3://ai2-s2ag/staging/2026-12-22/papers/part-0003.gz",
    ]
    assert len(tricky[0]) > 800, "the sample link should be as long as a real pre-signed URL"
    upstream.reply({"name": "papers", "description": "d", "files": tricky})
    result = await call(client, DOWNLOAD, {"dataset_name": "papers"})
    assert not result.is_error
    assert result.structured_content["files"] == tricky
    # The text block carries the very same URLs once decoded as JSON.
    assert json.loads(text_of(result))["files"] == tricky


@pytest.mark.parametrize(
    ("offset", "limit", "expected_next"),
    [
        (0, 10, 10),
        (0, 1, 1),
        (0, 29, 29),
        (0, 30, None),
        (0, 100, None),
        (10, 10, 20),
        (20, 10, None),
        (25, 10, None),
        (29, 1, None),
        (28, 1, 29),
        (30, 10, None),
        (31, 10, None),
        (10_000, 100, None),
    ],
)
async def test_download_links_paging(client, upstream, offset, limit, expected_next):
    body = dataset_body("papers", 30)
    upstream.reply(body)
    out = await ok(client, DOWNLOAD, {"dataset_name": "papers", "offset": offset, "limit": limit})
    assert out["files"] == body["files"][offset : offset + limit]
    assert out["fileCount"] == 30, "fileCount is the dataset's total, whatever the page"
    assert out["offset"] == offset
    assert out.get("next") == expected_next
    if expected_next is None:
        assert "next" not in out
    assert len(upstream.requests) == 1


async def test_download_links_offset_beyond_the_end_is_an_empty_page_not_an_error(client, upstream):
    upstream.reply(dataset_body("papers", 30))
    out = await ok(client, DOWNLOAD, {"dataset_name": "papers", "offset": 500})
    assert out["files"] == []
    assert out["fileCount"] == 30
    assert out["offset"] == 500
    assert "next" not in out


@pytest.mark.parametrize("limit", [1, 7, 10, 30, 100])
async def test_download_links_following_next_visits_every_file_once_in_order(client, upstream, limit):
    body = dataset_body("citations", 30)
    upstream.reply(body)
    collected: list[str] = []
    offset: int | None = 0
    pages = 0
    while offset is not None:
        out = await ok(client, DOWNLOAD, {"dataset_name": "citations", "offset": offset, "limit": limit})
        collected += out["files"]
        offset = out.get("next")
        pages += 1
        assert pages <= 31, "paging does not terminate"
    assert collected == body["files"]
    assert pages == -(-30 // limit)
    assert len(upstream.requests) == pages, "one upstream request per call"


async def test_download_links_for_a_dataset_with_no_files(client, upstream):
    upstream.reply({"name": "papers", "description": "d", "files": []})
    out = await ok(client, DOWNLOAD, {"dataset_name": "papers"})
    assert out == {"name": "papers", "description": "d", "fileCount": 0, "offset": 0, "files": []}


async def test_download_links_drop_entries_that_are_not_strings(client, upstream):
    good = [presigned("papers", part) for part in range(4)]
    upstream.reply(
        {
            "name": "papers",
            "description": "d",
            "files": [
                good[0],
                None,
                42,
                good[1],
                {"url": "https://x.example/a.gz"},
                [good[2]],
                good[2],
                True,
                good[3],
            ],
        }
    )
    out = await ok(client, DOWNLOAD, {"dataset_name": "papers", "limit": 3})
    assert out["files"] == good[:3]
    assert out["fileCount"] == 4, "only usable links are counted, so paging stays consistent"
    assert out["next"] == 3


@pytest.mark.parametrize(
    "files",
    [
        pytest.param("https://ai2-s2ag.s3.amazonaws.com/one-file.gz?sig=abc", id="a-single-string"),
        pytest.param({"0": "https://x.example/a.gz"}, id="an-object"),
        pytest.param(None, id="null"),
        pytest.param(3, id="a-number"),
    ],
)
async def test_download_links_files_that_are_not_a_list_yield_no_links(client, upstream, files):
    upstream.reply({"name": "papers", "description": "d", "files": files})
    out = await ok(client, DOWNLOAD, {"dataset_name": "papers"})
    # In particular a string must not be split into one "file" per character.
    assert out == {"name": "papers", "description": "d", "fileCount": 0, "offset": 0, "files": []}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            {"name": "papers"}, {"name": "papers", "fileCount": 0, "offset": 0, "files": []}, id="only-name"
        ),
        pytest.param(
            {"name": "papers", "description": None, "README": None, "files": None},
            {"name": "papers", "fileCount": 0, "offset": 0, "files": []},
            id="nulls",
        ),
    ],
)
@pytest.mark.parametrize("include_readme", [False, True])
async def test_download_links_read_missing_or_null_keys_as_absent(
    client, upstream, body, expected, include_readme
):
    upstream.reply(body)
    out = await ok(client, DOWNLOAD, {"dataset_name": "papers", "include_readme": include_readme})
    assert out == expected
    assert len(upstream.requests) == 1


async def test_download_links_report_wrongly_typed_metadata_as_an_unexpected_shape(client, upstream):
    upstream.reply({"name": 5, "description": ["d"], "files": []})
    result = await call(client, DOWNLOAD, {"dataset_name": "papers"})
    assert_unexpected_shape(result, DOWNLOAD)
    assert len(upstream.requests) == 1


async def test_download_links_only_read_the_readme_when_asked_for_it(client, upstream):
    upstream.reply({"name": "papers", "README": {"text": "x"}, "files": []})
    assert await ok(client, DOWNLOAD, {"dataset_name": "papers"}) == {
        "name": "papers",
        "fileCount": 0,
        "offset": 0,
        "files": [],
    }
    result = await call(client, DOWNLOAD, {"dataset_name": "papers", "include_readme": True})
    assert_unexpected_shape(result, DOWNLOAD)


async def test_download_links_with_only_files_reports_them(client, upstream):
    link = presigned("papers", 0)
    upstream.reply({"files": [link]})
    out = await ok(client, DOWNLOAD, {"dataset_name": "papers", "include_readme": True})
    assert out == {"fileCount": 1, "offset": 0, "files": [link]}


@pytest.mark.parametrize("tool", [DOWNLOAD, DIFFS])
@pytest.mark.parametrize("dataset_name", INVALID_DATASET_NAMES)
async def test_dataset_tools_reject_bad_dataset_names_without_calling_upstream(
    client, upstream, tool, dataset_name
):
    upstream.reply(dataset_body() if tool == DOWNLOAD else diffs_body())
    args = {"dataset_name": dataset_name}
    if tool == DIFFS:
        args["start_release_id"] = "2026-11-03"
    await rejected(client, upstream, tool, args, mentions="dataset_name")


@pytest.mark.parametrize("tool", [DOWNLOAD, DIFFS])
@pytest.mark.parametrize("dataset_name", [None, 7, ["papers"], {"name": "papers"}])
async def test_dataset_tools_require_a_dataset_name_string(client, upstream, tool, dataset_name):
    upstream.reply(dataset_body() if tool == DOWNLOAD else diffs_body())
    args = {"dataset_name": dataset_name, "start_release_id": "2026-11-03"}
    if tool == DOWNLOAD:
        del args["start_release_id"]
    await rejected(client, upstream, tool, args, mentions="dataset_name")


async def test_download_links_require_a_dataset_name(client, upstream):
    upstream.reply(dataset_body())
    await rejected(client, upstream, DOWNLOAD, {}, mentions="dataset_name")


@pytest.mark.parametrize("release_id", INVALID_RELEASE_IDS)
async def test_download_links_reject_bad_release_ids_without_calling_upstream(client, upstream, release_id):
    upstream.reply(dataset_body())
    await rejected(
        client,
        upstream,
        DOWNLOAD,
        {"dataset_name": "papers", "release_id": release_id},
        mentions="release_id",
    )


@pytest.mark.parametrize(
    ("args", "mentions"),
    [
        ({"limit": 0}, "limit"),
        ({"limit": -1}, "limit"),
        ({"limit": 101}, "limit"),
        ({"limit": "all"}, "limit"),
        ({"limit": 1.5}, "limit"),
        ({"limit": None}, "limit"),
        ({"offset": -1}, "offset"),
        ({"offset": 10_001}, "offset"),
        ({"offset": "start"}, "offset"),
        ({"offset": None}, "offset"),
        ({"include_readme": "maybe"}, "include_readme"),
    ],
)
async def test_download_links_reject_out_of_range_paging_without_calling_upstream(
    client, upstream, args, mentions
):
    upstream.reply(dataset_body())
    await rejected(client, upstream, DOWNLOAD, {"dataset_name": "papers", **args}, mentions=mentions)


@pytest.mark.parametrize("args", [{"limit": 1}, {"limit": 100}, {"offset": 0}, {"offset": 10_000}])
async def test_download_links_accept_boundary_paging_values(client, upstream, args):
    upstream.reply(dataset_body())
    await ok(client, DOWNLOAD, {"dataset_name": "papers", **args})
    assert len(upstream.requests) == 1


async def test_download_links_404_for_unknown_dataset(client, upstream):
    upstream.reply({"error": "Dataset nosuchdataset not found in release 2026-12-22"}, status=404)
    result = await call(client, DOWNLOAD, {"dataset_name": "nosuchdataset", "release_id": "2026-12-22"})
    message = assert_handled_error(result, DOWNLOAD)
    assert "not found" in message.lower()
    assert "Dataset nosuchdataset not found" in message
    assert upstream.last.raw_path == "/datasets/v1/release/2026-12-22/dataset/nosuchdataset"
    assert len(upstream.requests) == 1


# --------------------------------------------------------------------------- #
# get_dataset_diffs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("args", "raw_path"),
    [
        (
            {"dataset_name": "papers", "start_release_id": "2023-08-01"},
            "/datasets/v1/diffs/2023-08-01/to/latest/papers",
        ),
        (
            {"dataset_name": "papers", "start_release_id": "2023-08-01", "end_release_id": "latest"},
            "/datasets/v1/diffs/2023-08-01/to/latest/papers",
        ),
        (
            {"dataset_name": "s2orc_v2", "start_release_id": "2026-11-03", "end_release_id": "2026-12-22"},
            "/datasets/v1/diffs/2026-11-03/to/2026-12-22/s2orc_v2",
        ),
        (
            {
                "dataset_name": "embeddings-specter_v2",
                "start_release_id": "2026-12-15",
                "end_release_id": "2026-12-22",
            },
            "/datasets/v1/diffs/2026-12-15/to/2026-12-22/embeddings-specter_v2",
        ),
        (
            {"end_release_id": "2026-12-08", "start_release_id": "2026-12-01", "dataset_name": "paper-ids"},
            "/datasets/v1/diffs/2026-12-01/to/2026-12-08/paper-ids",
        ),
        (
            {
                "dataset_name": "publication-venues",
                "start_release_id": "2026-12-22",
                "end_release_id": "2026-11-03",
            },
            "/datasets/v1/diffs/2026-12-22/to/2026-11-03/publication-venues",
        ),
    ],
)
async def test_diffs_path_order_is_start_to_end_then_dataset(client, upstream, args, raw_path):
    upstream.reply(diffs_body(args["dataset_name"], 1))
    await ok(client, DIFFS, args)
    assert upstream.last.method == "GET"
    assert upstream.last.raw_path == raw_path
    assert upstream.last.path == raw_path
    assert upstream.last.params == {}
    assert len(upstream.requests) == 1


async def test_diffs_never_forward_paging_arguments_upstream(client, upstream):
    upstream.reply(diffs_body())
    await ok(client, DIFFS, {**DIFF_ARGS, "limit": 3, "offset": 1})
    assert upstream.last.raw_path == "/datasets/v1/diffs/2026-11-03/to/latest/papers"
    assert upstream.last.params == {}


async def test_diffs_map_snake_case_upstream_keys_to_camel_case(client, upstream):
    body = diffs_body("papers", 2)
    upstream.reply(body)
    result = await call(client, DIFFS, {**DIFF_ARGS, "limit": 20})
    assert not result.is_error
    out = result.structured_content
    assert out == {
        "dataset": "papers",
        "startRelease": "2026-11-03",
        "endRelease": "2026-11-17",
        "totalDiffs": 2,
        "offset": 0,
        "diffs": [expected_diff(body, 0), expected_diff(body, 1)],
    }
    serialized = result.model_dump_json()
    for upstream_key in (
        "start_release",
        "end_release",
        "from_release",
        "to_release",
        "update_files",
        "delete_files",
    ):
        assert f'"{upstream_key}"' not in serialized.replace("\\", "")


async def test_diffs_default_limit_returns_only_the_first_diff(client, upstream):
    body = diffs_body("papers", 5)
    upstream.reply(body)
    out = await ok(client, DIFFS, DIFF_ARGS)
    assert out["diffs"] == [expected_diff(body, 0)]
    assert out["totalDiffs"] == 5
    assert out["offset"] == 0
    assert out["next"] == 1
    assert out["startRelease"] == "2026-11-03"
    assert out["endRelease"] == "2026-12-08"


@pytest.mark.parametrize(
    ("offset", "limit", "expected_next"),
    [
        (0, 1, 1),
        (0, 2, 2),
        (0, 4, 4),
        (0, 5, None),
        (0, 20, None),
        (1, 1, 2),
        (3, 1, 4),
        (4, 1, None),
        (3, 2, None),
        (3, 20, None),
        (5, 1, None),
        (6, 20, None),
        (10_000, 20, None),
    ],
)
async def test_diffs_paging(client, upstream, offset, limit, expected_next):
    body = diffs_body("papers", 5)
    upstream.reply(body)
    out = await ok(client, DIFFS, {**DIFF_ARGS, "offset": offset, "limit": limit})
    assert out["diffs"] == [expected_diff(body, i) for i in range(5)][offset : offset + limit]
    assert out["totalDiffs"] == 5, "totalDiffs is the whole chain, whatever the page"
    assert out["offset"] == offset
    assert out.get("next") == expected_next
    if expected_next is None:
        assert "next" not in out
    assert len(upstream.requests) == 1


async def test_diffs_offset_beyond_the_end_is_an_empty_page_not_an_error(client, upstream):
    upstream.reply(diffs_body("papers", 5))
    out = await ok(client, DIFFS, {**DIFF_ARGS, "offset": 99})
    assert out["diffs"] == []
    assert out["totalDiffs"] == 5
    assert out["offset"] == 99
    assert "next" not in out
    assert out["dataset"] == "papers"


@pytest.mark.parametrize("limit", [1, 2, 3, 20])
async def test_diffs_following_next_yields_the_chain_in_application_order(client, upstream, limit):
    body = diffs_body("authors", 5)
    upstream.reply(body)
    collected: list[dict[str, Any]] = []
    offset: int | None = 0
    pages = 0
    while offset is not None:
        out = await ok(
            client,
            DIFFS,
            {"dataset_name": "authors", "start_release_id": "2026-11-03", "offset": offset, "limit": limit},
        )
        collected += out["diffs"]
        offset = out.get("next")
        pages += 1
        assert pages <= 6, "paging does not terminate"
    assert collected == [expected_diff(body, i) for i in range(5)]
    # Consecutive diffs chain: each starts at the release the previous one produced.
    assert [d["fromRelease"] for d in collected[1:]] == [d["toRelease"] for d in collected[:-1]]
    assert len(upstream.requests) == pages, "one upstream request per call"


async def test_diffs_when_already_up_to_date(client, upstream):
    upstream.reply(
        {"dataset": "papers", "start_release": "2026-12-22", "end_release": "2026-12-22", "diffs": []}
    )
    out = await ok(client, DIFFS, {"dataset_name": "papers", "start_release_id": "2026-12-22"})
    assert out == {
        "dataset": "papers",
        "startRelease": "2026-12-22",
        "endRelease": "2026-12-22",
        "totalDiffs": 0,
        "offset": 0,
        "diffs": [],
    }


async def test_diffs_presigned_urls_are_returned_byte_for_byte(client, upstream):
    updates = [
        presigned("papers", 0, kind="updates/"),
        "https://example-bucket.s3.us-west-2.amazonaws.com/a+b/c%2Bd/%E2%9C%93.gz?sig=a/b+c==&x=1&x=2&empty=#frag",
    ]
    deletes = ["http://plain.example/DEL.gz?Q=%7B%22a%22%3A1%7D&token=<>\"'\\&amp;é"]
    upstream.reply(
        {
            "dataset": "papers",
            "start_release": "2026-12-15",
            "end_release": "2026-12-22",
            "diffs": [
                {
                    "from_release": "2026-12-15",
                    "to_release": "2026-12-22",
                    "update_files": updates,
                    "delete_files": deletes,
                }
            ],
        }
    )
    result = await call(client, DIFFS, {"dataset_name": "papers", "start_release_id": "2026-12-15"})
    assert not result.is_error
    (diff,) = result.structured_content["diffs"]
    assert diff["updateFiles"] == updates
    assert diff["deleteFiles"] == deletes
    (text_diff,) = json.loads(text_of(result))["diffs"]
    assert text_diff == diff


async def test_diffs_with_empty_file_lists_keep_both_lists(client, upstream):
    upstream.reply(
        {
            "dataset": "tldrs",
            "start_release": "2026-12-15",
            "end_release": "2026-12-22",
            "diffs": [
                {
                    "from_release": "2026-12-15",
                    "to_release": "2026-12-22",
                    "update_files": [],
                    "delete_files": [],
                }
            ],
        }
    )
    out = await ok(client, DIFFS, {"dataset_name": "tldrs", "start_release_id": "2026-12-15"})
    assert out["diffs"] == [
        {"fromRelease": "2026-12-15", "toRelease": "2026-12-22", "updateFiles": [], "deleteFiles": []}
    ]


async def test_diffs_skip_entries_that_are_not_objects_and_files_that_are_not_strings(client, upstream):
    good_update = presigned("papers", 1, kind="updates/")
    good_delete = presigned("papers", 2, kind="deletes/")
    upstream.reply(
        {
            "dataset": "papers",
            "start_release": "2026-11-03",
            "end_release": "2026-11-17",
            "diffs": [
                None,
                "2026-11-03..2026-11-10",
                17,
                {
                    "from_release": "2026-11-03",
                    "to_release": "2026-11-10",
                    "update_files": [None, good_update, 5, {"url": "x"}, ["y"]],
                    "delete_files": [False, good_delete],
                },
                ["nested"],
                {"from_release": "2026-11-10", "to_release": "2026-11-17"},
            ],
        }
    )
    out = await ok(client, DIFFS, {**DIFF_ARGS, "limit": 20})
    assert out["totalDiffs"] == 2, "only usable diffs are counted, so paging stays consistent"
    assert out["diffs"] == [
        {
            "fromRelease": "2026-11-03",
            "toRelease": "2026-11-10",
            "updateFiles": [good_update],
            "deleteFiles": [good_delete],
        },
        {"fromRelease": "2026-11-10", "toRelease": "2026-11-17", "updateFiles": [], "deleteFiles": []},
    ]
    assert "next" not in out


NO_FILES = {"updateFiles": [], "deleteFiles": []}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            {"diffs": [{"update_files": ["https://x.example/u.gz"]}]},
            {"diffs": [{"updateFiles": ["https://x.example/u.gz"], "deleteFiles": []}]},
            id="only-update-files",
        ),
        pytest.param({"dataset": "papers"}, {"dataset": "papers", "diffs": []}, id="no-diffs-key"),
        pytest.param(
            {"dataset": "papers", "diffs": None}, {"dataset": "papers", "diffs": []}, id="diffs-null"
        ),
        pytest.param(
            {"dataset": "papers", "diffs": "none"}, {"dataset": "papers", "diffs": []}, id="diffs-a-string"
        ),
        pytest.param(
            {"dataset": "papers", "diffs": {"0": {}}},
            {"dataset": "papers", "diffs": []},
            id="diffs-an-object",
        ),
        pytest.param(
            {"dataset": "papers", "diffs": [{}]}, {"dataset": "papers", "diffs": [NO_FILES]}, id="empty-diff"
        ),
        pytest.param(
            {"diffs": [{"update_files": "https://x.example/u.gz", "delete_files": 3}]},
            {"diffs": [NO_FILES]},
            id="files-not-lists",
        ),
        pytest.param(
            {"diffs": [{"update_files": {"a": "b"}, "delete_files": None}]},
            {"diffs": [NO_FILES]},
            id="files-object-and-null",
        ),
        pytest.param(
            {"dataset": None, "start_release": None, "end_release": None, "diffs": []},
            {"diffs": []},
            id="nulls",
        ),
    ],
)
async def test_diffs_read_missing_or_wrongly_typed_lists_as_empty(client, upstream, body, expected):
    upstream.reply(body)
    out = await ok(client, DIFFS, {**DIFF_ARGS, "limit": 20})
    assert out == {**expected, "totalDiffs": len(expected["diffs"]), "offset": 0}
    assert len(upstream.requests) == 1


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            {"diffs": [{"from_release": 20261103, "to_release": ["x"]}]}, id="releases-wrongly-typed"
        ),
        pytest.param(
            {"dataset": 5, "start_release": 6, "end_release": 7, "diffs": []}, id="numbers-for-strings"
        ),
    ],
)
async def test_diffs_report_wrongly_typed_release_ids_as_an_unexpected_shape(client, upstream, body):
    upstream.reply(body)
    result = await call(client, DIFFS, {**DIFF_ARGS, "limit": 20})
    assert_unexpected_shape(result, DIFFS)
    assert len(upstream.requests) == 1


async def test_diffs_with_a_string_where_a_file_list_belongs_does_not_split_it_into_characters(
    client, upstream
):
    upstream.reply(
        {
            "dataset": "papers",
            "diffs": [
                {"from_release": "2026-11-03", "to_release": "2026-11-10", "update_files": "https://x/u.gz"}
            ],
        }
    )
    out = await ok(client, DIFFS, DIFF_ARGS)
    assert out["diffs"] == [
        {"fromRelease": "2026-11-03", "toRelease": "2026-11-10", "updateFiles": [], "deleteFiles": []}
    ]


@pytest.mark.parametrize(
    "start_release_id",
    [
        *INVALID_RELEASE_IDS,
        # The release the user holds is always a concrete date stamp.
        pytest.param("latest", id="latest-is-not-a-held-release"),
    ],
)
async def test_diffs_reject_bad_start_release_ids_without_calling_upstream(
    client, upstream, start_release_id
):
    upstream.reply(diffs_body())
    await rejected(
        client,
        upstream,
        DIFFS,
        {"dataset_name": "papers", "start_release_id": start_release_id},
        mentions="start_release_id",
    )


@pytest.mark.parametrize("end_release_id", INVALID_RELEASE_IDS)
async def test_diffs_reject_bad_end_release_ids_without_calling_upstream(client, upstream, end_release_id):
    upstream.reply(diffs_body())
    await rejected(
        client, upstream, DIFFS, {**DIFF_ARGS, "end_release_id": end_release_id}, mentions="end_release_id"
    )


@pytest.mark.parametrize(
    ("args", "mentions"),
    [
        ({}, "dataset_name"),
        ({"dataset_name": "papers"}, "start_release_id"),
        ({"start_release_id": "2026-11-03"}, "dataset_name"),
        ({"dataset_name": "papers", "start_release_id": None}, "start_release_id"),
        ({"dataset_name": "papers", "start_release_id": 20261103}, "start_release_id"),
        ({**DIFF_ARGS, "end_release_id": None}, "end_release_id"),
        ({**DIFF_ARGS, "limit": 0}, "limit"),
        ({**DIFF_ARGS, "limit": -1}, "limit"),
        ({**DIFF_ARGS, "limit": 21}, "limit"),
        ({**DIFF_ARGS, "limit": 100}, "limit"),
        ({**DIFF_ARGS, "limit": "all"}, "limit"),
        ({**DIFF_ARGS, "limit": 1.5}, "limit"),
        ({**DIFF_ARGS, "offset": -1}, "offset"),
        ({**DIFF_ARGS, "offset": 10_001}, "offset"),
        ({**DIFF_ARGS, "offset": "first"}, "offset"),
    ],
)
async def test_diffs_reject_missing_or_out_of_range_arguments_without_calling_upstream(
    client, upstream, args, mentions
):
    upstream.reply(diffs_body())
    await rejected(client, upstream, DIFFS, args, mentions=mentions)


@pytest.mark.parametrize("args", [{"limit": 1}, {"limit": 20}, {"offset": 0}, {"offset": 10_000}])
async def test_diffs_accept_boundary_paging_values(client, upstream, args):
    upstream.reply(diffs_body())
    await ok(client, DIFFS, {**DIFF_ARGS, **args})
    assert len(upstream.requests) == 1


async def test_diffs_404_for_unknown_release_or_dataset(client, upstream):
    upstream.reply({"error": "Release 1999-01-01 not found"}, status=404)
    result = await call(client, DIFFS, {"dataset_name": "papers", "start_release_id": "1999-01-01"})
    message = assert_handled_error(result, DIFFS)
    assert "not found" in message.lower()
    assert "Release 1999-01-01 not found" in message
    assert upstream.last.raw_path == "/datasets/v1/diffs/1999-01-01/to/latest/papers"
    assert len(upstream.requests) == 1


# --------------------------------------------------------------------------- #
# Statelessness
# --------------------------------------------------------------------------- #


async def test_repeated_identical_calls_each_hit_upstream_and_give_the_same_answer(client, upstream):
    """Pre-signed links expire, so download links must be fetched afresh on every call."""
    upstream.reply(dataset_body())
    first = await ok(client, DOWNLOAD, {"dataset_name": "papers"})
    second = await ok(client, DOWNLOAD, {"dataset_name": "papers"})
    assert first == second
    assert len(upstream.requests) == 2


async def test_refreshed_links_are_returned_after_upstream_rotates_them(client, upstream):
    stale = dataset_body("papers", 2)
    fresh = {**stale, "files": [url.replace("Expires=1798", "Expires=1799") for url in stale["files"]]}
    assert stale["files"] != fresh["files"]
    upstream.reply(stale)
    upstream.reply(fresh)
    assert (await ok(client, DOWNLOAD, {"dataset_name": "papers"}))["files"] == stale["files"]
    assert (await ok(client, DOWNLOAD, {"dataset_name": "papers"}))["files"] == fresh["files"]


def answer_every_scenario(request: httpx2.Request) -> httpx2.Response:
    """A responder that serves each scenario's body at that scenario's path, and 404 elsewhere."""
    for scenario in SCENARIOS:
        if request.url.path == scenario.raw_path:
            return httpx2.Response(200, json=scenario.body)
    return httpx2.Response(404, json={"error": "Requested object not found"})


async def test_tools_in_this_area_are_independent_of_one_another(client, upstream):
    upstream.responder = answer_every_scenario
    for scenario in (*SCENARIOS, *reversed(SCENARIOS)):
        await ok(client, scenario.tool, scenario.args)
    assert [r.raw_path for r in upstream.requests] == [s.raw_path for s in (*SCENARIOS, *reversed(SCENARIOS))]


# --------------------------------------------------------------------------- #
# Rate limiting, as seen from these tools
# --------------------------------------------------------------------------- #


@with_settings(rate_limit=1.0)
async def test_author_and_dataset_calls_share_one_request_per_second_budget(client, upstream):
    upstream.responder = answer_every_scenario
    for scenario in SCENARIOS:
        await ok(client, scenario.tool, scenario.args)
    sent_at = [request.at for request in upstream.requests]
    assert len(sent_at) == len(SCENARIOS)
    gaps = [later - earlier for earlier, later in itertools.pairwise(sent_at)]
    assert all(gap >= 1.0 for gap in gaps), f"requests were sent closer than one second apart: {gaps}"
    # The waiting happened on the virtual clock only.
    assert sum(upstream.sleeps) == pytest.approx(len(SCENARIOS) - 1)


@with_settings(rate_limit=1.0, api_key=None)
async def test_calls_refused_locally_do_not_spend_the_rate_limit_budget(client, upstream):
    upstream.responder = answer_every_scenario
    refused = [
        ("get_dataset_download_links", {"dataset_name": "papers"}),
        ("get_dataset_diffs", {"dataset_name": "papers", "start_release_id": "2026-11-03"}),
        ("get_author", {"author_id": "not-a-number"}),
        ("get_dataset_release", {"release_id": "2026-1-1"}),
        ("list_dataset_releases", {"limit": 0}),
    ]
    for tool, args in refused:
        result = await call(client, tool, args)
        assert_handled_error(result, tool)
    assert upstream.requests == []
    assert upstream.sleeps == []
    await ok(client, "get_author", {"author_id": "1741101"})
    assert len(upstream.requests) == 1
    assert upstream.sleeps == [], "the first real request must not wait behind refused calls"
    assert upstream.last.at == 1000.0


@with_settings(rate_limit=1.0)
async def test_concurrent_calls_are_serialised_through_the_rate_limit(client, upstream):
    upstream.responder = answer_every_scenario
    results: dict[str, Any] = {}

    async def run(scenario: Scenario) -> None:
        results[scenario.tool] = await call(client, scenario.tool, scenario.args)

    async with anyio.create_task_group() as group:
        for scenario in SCENARIOS:
            group.start_soon(run, scenario)

    assert set(results) == {scenario.tool for scenario in SCENARIOS}
    assert not any(result.is_error for result in results.values())
    assert len(upstream.requests) == len(SCENARIOS), "one upstream request per call, even when concurrent"
    assert sorted(r.raw_path for r in upstream.requests) == sorted(s.raw_path for s in SCENARIOS)
    # Every call got its own answer, not a neighbour's.
    assert results["get_author"].structured_content["authorId"] == "1741101"
    assert results["list_dataset_releases"].structured_content["latest"] == "2026-12-22"
    assert results["get_dataset_diffs"].structured_content["totalDiffs"] == 5
    assert results["get_dataset_download_links"].structured_content["fileCount"] == 30
