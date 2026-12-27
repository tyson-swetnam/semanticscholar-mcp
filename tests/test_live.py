"""Opt-in checks against the real Semantic Scholar API, through the real server.

Deselected by default (`-m 'not live'` in pyproject). Run with:

    uv run --env-file .env pytest -m live tests/test_live.py -q

Every test talks to `server.mcp` through one in-memory MCP client that lives for the
whole module, so there is a single server lifespan and therefore a single rate
limiter: the server's own throttling and retries are what keep the run inside the
key's 1 request/second allowance. Nothing here paces requests; the only sleep is one
pause before repeating a call that still came back rate limited after the server's
retries (it is reported as a warning). That happens when other users of the same key
are busy, and also on a quiet key: Semantic Scholar's gateway has answered HTTP 429,
without a Retry-After, to a third to a half of this suite's requests however far
apart they left. The run therefore ends with a summary of what was sent and refused.

The suite is frugal on purpose: about 90 answered upstream requests, in 3-5 minutes
depending on how many of them are first refused with HTTP 429.
Identical tool calls are made once and shared between tests, so each test stays
independent of test order while several of them can look at one response. Checks of
what the server refuses on its own (a field or an offset the API would reject) are
here too, because the point of each is that it costs no upstream request at all.

Live data is odd (author names and counts change, years can lie in the future), so
the assertions are about structure and invariants, never about volatile values.

Dataset download URLs are pre-signed credentials: they are never printed, stored or
placed in an assertion expression. Tests reduce them to counts and shape problems first.
"""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from collections import Counter
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, get_args
from urllib.parse import parse_qsl, urlsplit

import anyio
import httpx2
import pytest
from mcp import Client
from mcp.types import CallToolResult, Tool

from semanticscholar_mcp import server
from semanticscholar_mcp.client import SemanticScholarClient
from semanticscholar_mcp.config import API_KEY_ENV, API_KEY_ENV_ALIASES, Settings

_HAS_API_KEY = any(os.environ.get(name, "").strip() for name in (API_KEY_ENV, *API_KEY_ENV_ALIASES))

pytestmark = [
    pytest.mark.live,
    pytest.mark.anyio,
    pytest.mark.skipif(
        not _HAS_API_KEY,
        reason=f"live tests need {API_KEY_ENV} in the environment (uv run --env-file .env pytest -m live)",
    ),
]

# --------------------------------------------------------------------------- #
# Stable inputs
# --------------------------------------------------------------------------- #

ARXIV = "ARXIV:1706.03762"  # "Attention is All you Need"
ARXIV_SHA = "204e3073870fae3d05bcbc2f6a8e263d9b72e776"
ARXIV_CORPUS_ID = "13756489"
DOI = "DOI:10.18653/v1/N18-3011"  # "Construction of the Literature Graph in Semantic Scholar"
DOI_SHA = "649def34f8be52c8b66281af98ae884c09aef38b"
DOI_TITLE = "Construction of the Literature Graph in Semantic Scholar"
BERT = "ARXIV:1810.04805"
AUTHOR = "1741101"
UNKNOWN_SHA = "0" * 40
# "Highly accurate protein structure prediction with AlphaFold": open access, in PubMed Central.
PMC_DOI = "DOI:10.1038/s41586-021-03819-2"
PMC_NUMBER = "8371605"
PMC_SHA = "dc32a984b651256a8ec282be52310e6bd33d9815"

ALL_PAPER_FIELDS: tuple[str, ...] = get_args(server.PaperField)
# The same without `tldr`, which Semantic Scholar serves only from the four endpoints below.
BASE_PAPER_FIELDS: tuple[str, ...] = get_args(server.BasePaperField)
TLDR_TOOLS = {"search_papers", "match_paper_title", "get_paper", "get_papers"}
ALL_AUTHOR_FIELDS: tuple[str, ...] = get_args(server.AuthorField)
# Keys the server may add to a paper beyond the requested fields.
PAPER_EXTRAS = {"authorsTruncated", "matchScore"}

ALL_TOOLS = {
    "search_papers",
    "search_papers_bulk",
    "match_paper_title",
    "get_paper",
    "get_papers",
    "get_paper_citations",
    "get_paper_references",
    "get_paper_authors",
    "get_paper_recommendations",
    "search_snippets",
    "search_authors",
    "get_author",
    "get_author_papers",
    "list_dataset_releases",
    "get_dataset_release",
    "get_dataset_download_links",
    "get_dataset_diffs",
}

_SHA = re.compile(r"^[0-9a-f]{40}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNSUPPORTED_FIELDS = re.compile(r"Unrecognized or unsupported fields: \[([^\]]*)\]")
_RETRIED_STATUS = {429, 502, 503, 504}

_CALL_TIMEOUT = 180.0  # one tool call, including the server's own retries
_RATE_LIMIT_PAUSE = 10.0  # only used when the shared key is exhausted by somebody else
_JITTER = 0.25  # scheduling slack allowed when checking request spacing

# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #


@dataclass
class Sent:
    """One HTTP request the server really sent. Query strings and headers are not kept."""

    method: str
    path: str
    started: float
    status: int | None = None
    retry_after: str | None = None


class _RecordingTransport(httpx2.AsyncBaseTransport):
    """The ordinary network transport, plus a note of when each request left."""

    def __init__(self, sent: list[Sent]) -> None:
        self._inner = httpx2.AsyncHTTPTransport(trust_env=False)
        self._sent = sent

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        record = Sent(method=request.method, path=request.url.path, started=time.monotonic())
        self._sent.append(record)
        response = await self._inner.handle_async_request(request)
        record.status = response.status_code
        record.retry_after = response.headers.get("retry-after")
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


def _text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if getattr(block, "text", None))


class Live:
    """The connected client plus a per-module memo of tool results."""

    def __init__(self, client: Client, sent: list[Sent], settings: Settings) -> None:
        self.client = client
        self.sent = sent
        self.interval = 1.0 / settings.rate_limit if settings.rate_limit > 0 else 0.0
        # Calls that were still rate limited after every retry the server makes on its own.
        self.exhausted: list[str] = []
        self._memo: dict[str, CallToolResult] = {}
        self._tools: dict[str, Tool] | None = None

    async def tools(self) -> dict[str, Tool]:
        """The published tool list by name (answered by the server itself, never by Semantic Scholar)."""
        if self._tools is None:
            self._tools = {tool.name: tool for tool in (await self.client.list_tools()).tools}
        return self._tools

    async def call(self, tool: str, /, **arguments: Any) -> CallToolResult:
        """Call a tool for real, every time."""
        with anyio.fail_after(_CALL_TIMEOUT):
            result = await self.client.call_tool(tool, arguments)
        if result.is_error and "HTTP 429" in _text(result):
            # The key is shared: somebody else can exhaust it no matter how well this server paces itself.
            self.exhausted.append(tool)
            warnings.warn(
                f"{tool}: rate limited even after the server's retries; trying once more", stacklevel=2
            )
            await anyio.sleep(_RATE_LIMIT_PAUSE)
            with anyio.fail_after(_CALL_TIMEOUT):
                result = await self.client.call_tool(tool, arguments)
        return result

    async def result(self, tool: str, /, **arguments: Any) -> CallToolResult:
        """Call a tool once per distinct argument set; later identical calls reuse the result."""
        key = json.dumps([tool, arguments], sort_keys=True)
        if key not in self._memo:
            before = len(self.sent)
            self._memo[key] = await self.call(tool, **arguments)
            answered = sum(1 for sent in self.sent[before:] if sent.status not in _RETRIED_STATUS)
            assert answered <= 1, f"{tool} made {answered} upstream requests for one call"
        return self._memo[key]

    async def ok(self, tool: str, /, **arguments: Any) -> dict[str, Any]:
        """The structured content of a call that must succeed."""
        result = await self.result(tool, **arguments)
        if result.is_error:
            pytest.fail(f"{tool} failed: {_text(result)}", pytrace=False)
        structured = result.structured_content
        if not isinstance(structured, dict):
            pytest.fail(f"{tool} returned no structured content", pytrace=False)
        # Compared outside the assert so a mismatch never dumps the payload (it may hold signed URLs).
        text_matches = json.loads(_text(result)) == structured
        assert text_matches, f"{tool}: the text content is not the JSON of structuredContent"
        return structured

    async def error(self, tool: str, /, **arguments: Any) -> str:
        """The message of a call that must fail as a tool error."""
        result = await self.result(tool, **arguments)
        if not result.is_error:
            pytest.fail(f"{tool} was expected to fail but succeeded", pytrace=False)
        message = _text(result)
        assert message, f"{tool} failed without a message"
        return message


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    # Module-scoped (the conftest one is per test) so that `live` can be module-scoped too.
    return "asyncio"


@pytest.fixture(scope="module")
async def live(anyio_backend: str, request: pytest.FixtureRequest) -> AsyncIterator[Live]:
    """One real server lifespan, hence one rate limiter, for the whole module."""
    settings = Settings.from_env()
    sent: list[Sent] = []

    def build_client() -> SemanticScholarClient:
        return SemanticScholarClient(settings, transport=_RecordingTransport(sent))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server, "build_client", build_client)
        async with Client(server.mcp) as client:
            harness = Live(client, sent, settings)
            yield harness

    # Keep the cost of the suite visible: it is meant to stay near 90 answered requests.
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line("")
        for line in _traffic_report(sent, harness.exhausted, harness.interval):
            reporter.write_line(line)


_ENDPOINT_KINDS = ("paper/search", "paper/batch", "paper/", "author/search", "author/", "snippet/search")
_GAP_EDGES = (1.1, 1.5, 2.5)
_GAP_LABELS = ("under 1.1", "1.1-1.5", "1.5-2.5", "over 2.5")


def _endpoint_kind(path: str) -> str:
    """The family of endpoints a request path belongs to, without the IDs in it."""
    _, graph, rest = path.partition("/graph/v1/")
    if graph:
        return next((kind.rstrip("/") for kind in _ENDPOINT_KINDS if rest.startswith(kind)), "other")
    return next((api for api in ("recommendations", "datasets") if f"/{api}/v1/" in path), "other")


def _traffic_report(sent: list[Sent], exhausted: list[str], interval: float) -> list[str]:
    """What the run cost and how Semantic Scholar treated it. Paths and queries are not shown."""
    statuses = Counter(record.status for record in sent)
    limited = [record for record in sent if record.status == 429]
    refused = sum(count for status, count in statuses.items() if status in _RETRIED_STATUS)
    lines = [
        f"live: {len(sent)} upstream requests, {refused} of them answered 429/5xx and retried by the server "
        f"(by status: {', '.join(f'{status}: {count}' for status, count in sorted(statuses.items(), key=str))})"
    ]
    if limited:
        # Is it a matter of spacing, of one family of endpoints, or of the key as a whole?
        spacing = {label: [0, 0] for label in _GAP_LABELS}
        for earlier, later in pairwise(sent):
            gap = (later.started - earlier.started) / interval if interval > 0 else float("inf")
            bucket = spacing[_GAP_LABELS[sum(gap >= edge for edge in _GAP_EDGES)]]
            bucket[0] += later.status == 429
            bucket[1] += 1
        every = Counter(_endpoint_kind(record.path) for record in sent)
        refusals = Counter(_endpoint_kind(record.path) for record in limited)
        hints = Counter("absent" if record.retry_after is None else record.retry_after for record in limited)
        lines += [
            "live: 429 answers by time since the previous request left, in rate-limit intervals: "
            + ", ".join(f"{label} {hit}/{count}" for label, (hit, count) in spacing.items()),
            "live: 429 answers by endpoint: "
            + ", ".join(f"{kind} {refusals[kind]}/{count}" for kind, count in sorted(every.items())),
            "live: Retry-After on the 429 answers: "
            + ", ".join(f"{hint} x{count}" for hint, count in hints.items()),
        ]
    if exhausted:
        lines.append(
            f"live: {len(exhausted)} tool call(s) were still rate limited after every retry and were repeated "
            f"by this suite: {', '.join(exhausted)}"
        )
    return lines


# --------------------------------------------------------------------------- #
# Assertion helpers
# --------------------------------------------------------------------------- #


def _ids(papers: Iterable[dict[str, Any]]) -> list[str]:
    return [paper["paperId"] for paper in papers if paper.get("paperId")]


def _check_papers(papers: list[dict[str, Any]], *, allowed: Iterable[str], id_required: bool = True) -> None:
    """Every paper is a dict holding only fields that were asked for."""
    permitted = set(allowed) | PAPER_EXTRAS | {"paperId"}
    for paper in papers:
        assert set(paper) <= permitted, f"unrequested fields came back: {sorted(set(paper) - permitted)}"
        if id_required or "paperId" in paper:
            assert _SHA.match(paper["paperId"]), paper.get("paperId")
        for author in paper.get("authors", []):
            assert set(author) <= {"authorId", "name"}
        if "citationCount" in paper:
            assert isinstance(paper["citationCount"], int) and paper["citationCount"] >= 0
        if "year" in paper:
            assert isinstance(paper["year"], int)
        if "publicationDate" in paper:
            assert _ISO_DATE.match(paper["publicationDate"])


def _check_authors(authors: list[dict[str, Any]], *, allowed: Iterable[str]) -> None:
    permitted = set(allowed) | {"authorId"}
    for author in authors:
        assert set(author) <= permitted, f"unrequested fields came back: {sorted(set(author) - permitted)}"
        assert author["authorId"].isdigit()
        for count in ("paperCount", "citationCount", "hIndex"):
            if count in author:
                assert isinstance(author[count], int) and author[count] >= 0


def _categories(paper: dict[str, Any]) -> set[str]:
    return {entry["category"] for entry in paper.get("s2FieldsOfStudy", [])}


def _in_years(paper: dict[str, Any], first: int, last: int) -> bool:
    return first <= paper["year"] <= last


async def _offered_fields(live: Live, tool: str) -> tuple[str, ...]:
    """The `fields` values `tool` publishes in its input schema: all a client is told it may ask for."""
    schema = (await live.tools())[tool].input_schema["properties"]["fields"]
    enums = [branch["items"]["enum"] for branch in schema["anyOf"] if branch.get("type") == "array"]
    assert len(enums) == 1, f"{tool}: `fields` is not an optional array of an enum"
    return tuple(enums[0])


def _stated_default(tool: Tool) -> set[str]:
    """The default field list the `fields` description promises the model."""
    description = tool.input_schema["properties"]["fields"]["description"]
    stated = re.search(r"Default: ([A-Za-z0-9]+(?:, [A-Za-z0-9]+)*)\.", description)
    assert stated, f"{tool.name}: the `fields` description names no default: {description!r}"
    return set(stated.group(1).split(", "))


async def _survey_fields(
    live: Live, tool: str, offered: tuple[str, ...], arguments: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Ask `tool` for every field its schema offers.

    Returns the first successful result and the fields Semantic Scholar refused with
    HTTP 400 on the way there. Costs one request when everything is accepted.
    """
    remaining = list(offered)
    rejected: list[str] = []
    for _ in range(4):
        result = await live.result(tool, **arguments, fields=remaining)
        if not result.is_error:
            assert isinstance(result.structured_content, dict)
            return result.structured_content, rejected
        message = _text(result)
        match = _UNSUPPORTED_FIELDS.search(message)
        named = [name.strip() for name in match.group(1).split(",")] if match else []
        named = [name for name in named if name in remaining]
        if "HTTP 400" not in message or not named:
            pytest.fail(
                f"{tool} failed with every offered field except {rejected} requested, "
                f"for a reason other than an unsupported field: {message}",
                pytrace=False,
            )
        rejected += named
        remaining = [name for name in remaining if name not in named]
    pytest.fail(f"{tool}: gave up after rejecting {rejected}", pytrace=False)


def _url_problems(urls: list[str], *, path_must_mention: str) -> list[str]:
    """What is wrong with the shape of pre-signed URLs, described without quoting any part of them."""
    problems: list[str] = []
    for index, url in enumerate(urls):
        parts = urlsplit(url)
        query_keys = {key.lower() for key, _ in parse_qsl(parts.query)}
        if parts.scheme != "https":
            problems.append(f"file {index}: not an https URL")
        if not parts.hostname:
            problems.append(f"file {index}: no host")
        if path_must_mention not in parts.path:
            problems.append(f"file {index}: path does not mention {path_must_mention!r}")
        if not any("signature" in key for key in query_keys):
            problems.append(f"file {index}: no signature parameter, so not a pre-signed link")
        if any(c.isspace() for c in url):
            problems.append(f"file {index}: contains whitespace")
    return problems


def _paths(urls: list[str]) -> set[str]:
    return {urlsplit(url).path for url in urls}


# --------------------------------------------------------------------------- #
# The connection itself
# --------------------------------------------------------------------------- #


async def test_speaks_2026_07_28_and_this_suite_knows_every_tool(live: Live) -> None:
    assert live.client.protocol_version == "2026-07-28"
    assert set(await live.tools()) == ALL_TOOLS


async def test_concurrent_calls_are_spaced_by_the_servers_rate_limiter(live: Live) -> None:
    """Three calls fired at once must leave one interval apart, as must everything sent so far."""
    if live.interval <= 0:
        pytest.skip("rate limiting is switched off (SEMANTIC_SCHOLAR_RATE_LIMIT=0)")
    before = len(live.sent)
    results: dict[str, CallToolResult] = {}

    async def fetch(field: str) -> None:
        results[field] = await live.call("get_author", author_id=AUTHOR, fields=[field])

    async with anyio.create_task_group() as group:
        for field in ("name", "hIndex", "paperCount"):
            group.start_soon(fetch, field)

    for field, result in results.items():
        assert not result.is_error, _text(result)
        # Only what was asked for comes back (the API always adds the ID).
        assert set(result.structured_content) == {"authorId", field}
        assert result.structured_content["authorId"] == AUTHOR
    burst = live.sent[before:]
    assert sum(1 for sent in burst if sent.status not in _RETRIED_STATUS) == 3
    gaps = [later.started - earlier.started for earlier, later in pairwise(live.sent)]
    too_close = [round(gap, 3) for gap in gaps if gap < live.interval - _JITTER]
    assert not too_close, f"requests closer together than {live.interval:g}s: {too_close}"


# --------------------------------------------------------------------------- #
# Paper IDs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("paper_id", "expected"),
    [
        pytest.param("ARXIV:1706.03762", ARXIV_SHA, id="arxiv-prefixed"),
        pytest.param("arxiv:1706.03762", ARXIV_SHA, id="arxiv-lowercase-prefix"),
        pytest.param("1706.03762", ARXIV_SHA, id="arxiv-bare"),
        pytest.param("https://arxiv.org/abs/1706.03762", ARXIV_SHA, id="arxiv-url"),
        # arXiv IDs are usually copied with their version. Semantic Scholar resolves no versioned
        # arXiv ID, so the server looks up the bare one.
        pytest.param("1706.03762v5", ARXIV_SHA, id="arxiv-bare-with-version"),
        pytest.param("DOI:10.18653/v1/N18-3011", DOI_SHA, id="doi-prefixed"),
        pytest.param("doi:10.18653/v1/N18-3011", DOI_SHA, id="doi-lowercase-prefix"),
        pytest.param("10.18653/v1/N18-3011", DOI_SHA, id="doi-bare"),
        # A doi.org link is how a DOI is usually pasted; the API does not resolve it as a URL: ID.
        pytest.param("https://doi.org/10.18653/v1/N18-3011", DOI_SHA, id="doi-org-link"),
        # The same link as `encodeURIComponent` and most URL builders write it, the slashes escaped too.
        pytest.param("https://doi.org/10.18653%2Fv1%2FN18-3011", DOI_SHA, id="doi-org-link-percent-encoded"),
    ],
)
async def test_get_paper_resolves_every_id_spelling(live: Live, paper_id: str, expected: str) -> None:
    paper = await live.ok("get_paper", paper_id=paper_id, fields=["title"])
    assert paper["paperId"] == expected
    # Requested fields come back; nothing else does (paperId is always included).
    assert set(paper) == {"paperId", "title"}
    assert isinstance(paper["title"], str) and paper["title"]


_MIXED = [
    ("arxiv:1706.03762", ARXIV_SHA),
    (UNKNOWN_SHA, None),
    ("CorpusId:19170988", DOI_SHA),
    ("acl:N18-3011", DOI_SHA),
    ("mag:2801930304", DOI_SHA),
    (ARXIV_SHA.upper(), ARXIV_SHA),
    # A versioned arXiv *URL* is passed on as written (the API resolves it); only arXiv IDs lose the version.
    ("https://arxiv.org/abs/1706.03762v5", ARXIV_SHA),
    ("https://arxiv.org/pdf/1706.03762", ARXIV_SHA),
    (f"URL:https://www.semanticscholar.org/paper/{DOI_SHA}", DOI_SHA),
    ("https://www.aclweb.org/anthology/N18-3011/", DOI_SHA),
    ("10.18653/v1/N18-3011", DOI_SHA),
    ("10.48550/arXiv.1706.03762", ARXIV_SHA),
    ("1805.02262", DOI_SHA),  # the same paper's arXiv ID
]
_OLD_STYLE_ARXIV = "hep-th/9711200"
# Each of these equals an ID above once normalized, so it is sent (and answered) only once. Were
# one of them passed on as written it would be a further ID: an extra paper, or an entry in
# `notFound`, since Semantic Scholar knows neither versioned arXiv IDs nor doi.org links.
_MIXED_DUPLICATES = [
    "ARXIV:1706.03762",
    "arXiv:1706.03762v5",
    "hep-th/9711200v3",
    "ARXIV:hep-th/9711200v1",
    "http://dx.doi.org/10.18653/v1/N18-3011",
    "doi.org/10.18653/v1/N18-3011",
    "www.doi.org/10.18653/v1/N18-3011",
    "DOI:https://doi.org/10.18653/v1/N18-3011",
    "https://doi.org/10.18653/v1/N18%2D3011",  # a percent-encoded hyphen
]
_MIXED_BATCH = {"paper_ids": [*(given for given, _ in _MIXED), _OLD_STYLE_ARXIV, *_MIXED_DUPLICATES]}


async def test_get_papers_resolves_mixed_spellings_in_order_and_lists_unknown_ids(live: Live) -> None:
    """One batch request exercises the prefixes and URL forms the single lookups above do not."""
    batch = await live.ok("get_papers", **_MIXED_BATCH)

    assert _ids(batch["papers"][:-1]) == [sha for _, sha in _MIXED if sha]
    assert len(batch["papers"]) == len(_MIXED)  # the unknown ID is out, the old-style arXiv ID is in
    assert batch["papers"][-1]["externalIds"]["ArXiv"] == _OLD_STYLE_ARXIV
    assert batch["notFound"] == [UNKNOWN_SHA]
    _check_papers(batch["papers"], allowed=server.SEARCH_FIELDS)
    for paper in batch["papers"]:
        assert {"title", "year", "authors", "citationCount", "externalIds"} <= set(paper)


async def test_pmc_ids_resolve_bare_and_with_the_pmcid_prefix(live: Live) -> None:
    """`PMC8371605` is how PubMed Central writes its IDs; the API wants `PMCID:8371605`."""
    by_doi = await live.ok("get_paper", paper_id=PMC_DOI, fields=["externalIds"])
    assert by_doi["paperId"] == PMC_SHA
    # The premise, checked live: this really is the paper's PubMed Central number.
    assert by_doi["externalIds"]["PubMedCentral"] == PMC_NUMBER

    for spelling in (f"PMC{PMC_NUMBER}", f"PMCID:PMC{PMC_NUMBER}"):
        paper = await live.ok("get_paper", paper_id=spelling, fields=["externalIds"])
        assert paper["paperId"] == PMC_SHA, spelling
        assert paper["externalIds"]["PubMedCentral"] == PMC_NUMBER, spelling
        assert set(paper) == {"paperId", "externalIds"}


# --------------------------------------------------------------------------- #
# get_paper
# --------------------------------------------------------------------------- #


async def test_get_paper_default_fields(live: Live) -> None:
    paper = await live.ok("get_paper", paper_id=ARXIV)
    assert paper["paperId"] == ARXIV_SHA
    _check_papers([paper], allowed=server.PAPER_FIELDS)
    assert {"title", "year", "authors", "citationCount", "referenceCount", "externalIds", "url"} <= set(paper)
    assert "attention" in paper["title"].lower()
    assert paper["externalIds"]["ArXiv"] == "1706.03762"
    assert paper["url"].endswith(ARXIV_SHA)
    assert paper["authors"] and all(author.get("name") for author in paper["authors"])
    assert "authorsTruncated" not in paper


async def test_every_paper_field_comes_back_for_a_complete_record(live: Live) -> None:
    paper, _ = await _survey_fields(live, "get_paper", ALL_PAPER_FIELDS, {"paper_id": DOI})
    assert paper["paperId"] == DOI_SHA
    missing = sorted(set(ALL_PAPER_FIELDS) - set(paper))
    assert not missing, f"fields requested but never returned: {missing}"
    assert set(paper) == set(ALL_PAPER_FIELDS)
    assert paper["corpusId"] == 19170988
    assert paper["externalIds"]["DOI"] == "10.18653/v1/N18-3011"
    assert paper["title"] == DOI_TITLE
    assert paper["url"].endswith(DOI_SHA)
    assert paper["citationStyles"]["bibtex"].lstrip().startswith("@")
    assert isinstance(paper["tldr"]["text"], str) and paper["tldr"]["text"]
    assert paper["openAccessPdf"]["url"].startswith("http")
    assert isinstance(paper["isOpenAccess"], bool)
    assert paper["publicationVenue"]["name"]
    assert _ISO_DATE.match(paper["publicationDate"])
    assert _categories(paper)
    assert all(isinstance(kind, str) for kind in paper["publicationTypes"])
    assert all(isinstance(field, str) for field in paper["fieldsOfStudy"])
    for count in ("referenceCount", "citationCount", "influentialCitationCount"):
        assert isinstance(paper[count], int) and paper[count] >= 0


async def test_long_author_lists_are_capped_in_lists_and_complete_through_get_paper_authors(
    live: Live,
) -> None:
    """The DOI paper has more than 20 authors: lists cap them and say so, single lookups do not."""
    single, _ = await _survey_fields(live, "get_paper", ALL_PAPER_FIELDS, {"paper_id": DOI})
    everyone = [author.get("authorId") for author in single["authors"]]
    assert 20 < len(everyone) <= 100
    assert "authorsTruncated" not in single

    batch, _ = await _survey_fields(live, "get_papers", ALL_PAPER_FIELDS, {"paper_ids": [ARXIV, DOI]})
    listed = batch["papers"][1]
    assert listed["paperId"] == DOI_SHA
    assert listed["authorsTruncated"] is True
    assert [author.get("authorId") for author in listed["authors"]] == everyone[:20]

    page = await live.ok("get_paper_authors", paper_id=DOI, limit=100)
    assert [author["authorId"] for author in page["authors"]] == [a for a in everyone if a]
    assert "next" not in page
    _check_authors(page["authors"], allowed=server.AUTHOR_FIELDS)


# --------------------------------------------------------------------------- #
# Every enum value of `fields`, on every endpoint that offers it
# --------------------------------------------------------------------------- #

_PAPER_FIELD_CASES = [
    pytest.param("search_papers", {"query": DOI_TITLE, "limit": 1}, "papers", id="search_papers"),
    pytest.param(
        "search_papers_bulk",
        {"query": '"graph neural network" + survey', "limit": 2},
        "papers",
        id="search_papers_bulk",
    ),
    pytest.param("match_paper_title", {"title": DOI_TITLE}, None, id="match_paper_title"),
    pytest.param("get_paper", {"paper_id": DOI}, None, id="get_paper"),
    pytest.param("get_papers", {"paper_ids": [ARXIV, DOI]}, "papers", id="get_papers"),
    pytest.param("get_paper_citations", {"paper_id": DOI, "limit": 2}, "links", id="get_paper_citations"),
    pytest.param("get_paper_references", {"paper_id": DOI, "limit": 2}, "links", id="get_paper_references"),
    pytest.param(
        "get_paper_recommendations",
        {"positive_paper_ids": [ARXIV, "10.18653/v1/N18-3011"], "negative_paper_ids": [BERT], "limit": 3},
        "papers",
        id="get_paper_recommendations",
    ),
    pytest.param("get_author_papers", {"author_id": AUTHOR, "limit": 2}, "papers", id="get_author_papers"),
]


@pytest.mark.parametrize(("tool", "arguments", "shape"), _PAPER_FIELD_CASES)
async def test_every_paper_field_is_accepted(
    live: Live, tool: str, arguments: dict[str, Any], shape: str | None
) -> None:
    """Whatever a tool's own input schema offers for `fields`, Semantic Scholar must serve on that endpoint."""
    offered = await _offered_fields(live, tool)
    # 22 values with `tldr` on the four endpoints that have it, the other 21 everywhere else.
    assert offered == (ALL_PAPER_FIELDS if tool in TLDR_TOOLS else BASE_PAPER_FIELDS)
    result, rejected = await _survey_fields(live, tool, offered, arguments)
    if shape is None:
        papers = [result]
    elif shape == "links":
        papers = [link["paper"] for link in result["papers"]]
    else:
        papers = result["papers"]
    assert papers, f"{tool} returned nothing to inspect"
    _check_papers(papers, allowed=offered, id_required=shape != "links")
    returned = set().union(*(set(paper) for paper in papers))
    assert {"paperId", "title", "year", "citationCount", "authors", "externalIds", "url"} <= returned
    assert not rejected, (
        f"{tool} offers these `fields` values in its input schema, but Semantic Scholar rejects them "
        f"on this endpoint with HTTP 400 (Unrecognized or unsupported fields): {rejected}"
    )


async def test_tldr_is_refused_by_the_server_itself_where_semantic_scholar_has_none(live: Live) -> None:
    """On these five endpoints the API answers `tldr` with HTTP 400, so the call must not be sent at all."""
    cases = [case.values[:2] for case in _PAPER_FIELD_CASES if case.values[0] not in TLDR_TOOLS]
    assert len(cases) == 5
    before = len(live.sent)
    for tool, arguments in cases:
        message = await live.error(tool, **arguments, fields=["title", "tldr"])
        assert f"Error executing tool {tool}" in message
        # The second entry is the one refused, and the 21 values that are allowed are spelled out.
        assert "fields.1" in message and "'citationStyles' or 'authors'" in message, message
        assert "HTTP" not in message and "pydantic.dev" not in message, message
    assert len(live.sent) == before, "a request that Semantic Scholar would refuse was sent anyway"


_DEFAULT_FIELD_CASES = [
    # Records known to be complete (the all-fields test above shows the DOI paper has every field),
    # so the default that comes back can be compared with the stated one exactly.
    pytest.param("match_paper_title", {"title": DOI_TITLE}, None, {"matchScore"}, id="detail"),
    pytest.param("get_papers", _MIXED_BATCH, "papers", {"authorsTruncated"}, id="summary"),
    pytest.param("get_paper_citations", {"paper_id": DOI, "limit": 5}, "links", set(), id="link"),
    pytest.param("get_author", {"author_id": AUTHOR}, None, set(), id="author"),
]


@pytest.mark.parametrize(("tool", "arguments", "shape", "extras"), _DEFAULT_FIELD_CASES)
async def test_fields_description_states_the_default_that_comes_back(
    live: Live, tool: str, arguments: dict[str, Any], shape: str | None, extras: set[str]
) -> None:
    """The model reads the default field list in the `fields` description; it must be the real one."""
    stated = _stated_default((await live.tools())[tool])
    result = await live.ok(tool, **arguments)
    if shape is None:
        records = [result]
    elif shape == "links":
        records = [link["paper"] for link in result["papers"]]
    else:
        records = result["papers"]
    returned = set().union(*(set(record) for record in records))
    assert returned - extras == stated


_AUTHOR_FIELD_CASES = [
    pytest.param("search_authors", {"query": "Yoshua Bengio", "limit": 2}, id="search_authors"),
    pytest.param("get_author", {"author_id": AUTHOR}, id="get_author"),
    pytest.param("get_paper_authors", {"paper_id": ARXIV, "limit": 3, "offset": 3}, id="get_paper_authors"),
]


@pytest.mark.parametrize(("tool", "arguments"), _AUTHOR_FIELD_CASES)
async def test_every_author_field_is_accepted(live: Live, tool: str, arguments: dict[str, Any]) -> None:
    result, rejected = await _survey_fields(live, tool, ALL_AUTHOR_FIELDS, arguments)
    authors = result.get("authors", [result])
    assert authors
    _check_authors(authors, allowed=ALL_AUTHOR_FIELDS)
    returned = set().union(*(set(author) for author in authors))
    # `homepage` is null for most profiles, and nulls are omitted.
    assert set(ALL_AUTHOR_FIELDS) - {"homepage"} <= returned
    for author in authors:
        assert isinstance(author["affiliations"], list)
        assert isinstance(author["externalIds"], dict)
        assert author["url"].endswith(author["authorId"])
    assert not rejected, (
        f"{tool} offers author fields that Semantic Scholar rejects with HTTP 400: {rejected}"
    )


# --------------------------------------------------------------------------- #
# search_papers
# --------------------------------------------------------------------------- #

_SEARCH = {"query": "attention is all you need", "limit": 3}


async def test_search_papers_default_fields_and_exact_limit(live: Live) -> None:
    page = await live.ok("search_papers", **_SEARCH)
    assert len(page["papers"]) == 3
    assert page["offset"] == 0
    assert page["next"] == 3
    assert page["total"] > 3
    _check_papers(page["papers"], allowed=server.SEARCH_FIELDS)
    returned = set().union(*(set(paper) for paper in page["papers"]))
    assert {"paperId", "title", "year", "authors", "citationCount", "externalIds"} <= returned
    assert len(set(_ids(page["papers"]))) == 3


async def test_search_papers_next_offset_returns_a_different_page(live: Live) -> None:
    first = await live.ok("search_papers", **_SEARCH)
    second = await live.ok("search_papers", **_SEARCH, offset=first["next"])
    assert second["offset"] == first["next"] == 3
    assert 0 < len(second["papers"]) <= 3
    assert not set(_ids(first["papers"])) & set(_ids(second["papers"]))
    assert second["next"] == 6


SPECIAL_QUERY = "C++ & R: 50% of data #1 a=b"


@pytest.mark.parametrize("tool", ["search_papers", "search_papers_bulk"])
async def test_query_with_special_characters_succeeds(live: Live, tool: str) -> None:
    page = await live.ok(tool, query=SPECIAL_QUERY, limit=2, fields=["title"])
    assert len(page["papers"]) <= 2
    assert isinstance(page["total"], int) and page["total"] >= len(page["papers"])
    _check_papers(page["papers"], allowed=["title"])


async def test_search_papers_filters_are_accepted_and_applied(live: Live) -> None:
    page = await live.ok(
        "search_papers",
        query="deep learning",
        limit=8,
        year="2016-2018",
        fields_of_study=["Computer Science"],
        publication_types=["Review"],
        min_citation_count=500,
        open_access_only=True,
        fields=["year", "citationCount", "s2FieldsOfStudy", "publicationTypes", "openAccessPdf"],
    )
    papers = page["papers"]
    assert 0 < len(papers) <= 8
    assert all(_in_years(paper, 2016, 2018) for paper in papers), [paper["year"] for paper in papers]
    assert all(paper["citationCount"] >= 500 for paper in papers)
    assert all("Review" in paper["publicationTypes"] for paper in papers)
    assert all("Computer Science" in _categories(paper) for paper in papers)
    assert all(paper["openAccessPdf"]["url"] for paper in papers)
    for paper in papers:
        assert set(paper) == {
            "paperId", "year", "citationCount", "s2FieldsOfStudy", "publicationTypes", "openAccessPdf"
        }  # fmt: skip


async def test_search_papers_venue_and_date_range_are_accepted_and_applied(live: Live) -> None:
    page = await live.ok(
        "search_papers",
        query="deep learning",
        limit=8,
        venues=["Nature"],
        publication_date_or_year="2015-03-01:2016-10-31",
        fields=["venue", "publicationDate", "year"],
    )
    papers = page["papers"]
    assert 0 < len(papers) <= 8
    assert {paper["venue"] for paper in papers} == {"Nature"}
    for paper in papers:
        if "publicationDate" in paper:
            assert "2015-03-01" <= paper["publicationDate"] <= "2016-10-31"
        else:
            assert _in_years(paper, 2015, 2016)


async def test_search_papers_accepts_the_largest_page_at_the_end_of_the_window(live: Live) -> None:
    """limit=100 and the last offset that fits it (offset + limit must stay under 1000)."""
    page = await live.ok("search_papers", query="covid", limit=100, offset=899, fields=["title"])
    assert page["offset"] == 899
    assert len(page["papers"]) == 100
    assert len(set(_ids(page["papers"]))) == 100


async def test_search_papers_never_returns_a_next_offset_it_would_refuse(live: Live) -> None:
    """`next` is documented as "pass as `offset`"; at the end of the 1,000-result window it must be absent."""
    page = await live.ok("search_papers", query="covid", limit=100, offset=899, fields=["title"])
    assert page["total"] > 999, "the query no longer has results past the window, so this shows nothing"
    # Results 899-998 are the last the API serves. Its own `next` here is 999, which nothing can follow.
    assert "next" not in page


async def test_search_papers_shortens_a_last_page_that_would_run_past_the_window(live: Live) -> None:
    """offset 990 with limit 10 breaks the API's `offset + limit < 1000` rule; the tool asks for 9 instead."""
    page = await live.ok("search_papers", query="covid", limit=10, offset=990, fields=["title"])
    assert page["total"] > 999
    assert page["offset"] == 990
    assert len(page["papers"]) == 9  # results 990-998
    assert len(set(_ids(page["papers"]))) == 9
    assert "next" not in page
    # The page is the tail of the largest page above, not some other slice.
    largest = await live.ok("search_papers", query="covid", limit=100, offset=899, fields=["title"])
    assert set(_ids(page["papers"])) & set(_ids(largest["papers"])[-9:])


async def test_search_papers_refuses_an_offset_past_the_window_without_asking_upstream(live: Live) -> None:
    before = len(live.sent)
    message = await live.error("search_papers", query="covid", limit=1, offset=999, fields=["title"])
    assert "offset 999" in message and "1000" in message
    assert "HTTP" not in message
    assert len(live.sent) == before


# --------------------------------------------------------------------------- #
# search_papers_bulk
# --------------------------------------------------------------------------- #


async def test_bulk_search_default_sort_is_citations_descending_with_year_and_minimum(live: Live) -> None:
    result = await live.ok(
        "search_papers_bulk",
        query='"graph neural network" + survey',
        year="2020-",
        min_citation_count=100,
        limit=20,
    )
    papers = result["papers"]
    assert len(papers) == result["returned"] == 20
    assert result["total"] >= 20
    _check_papers(papers, allowed=server.SEARCH_FIELDS)
    counts = [paper["citationCount"] for paper in papers]
    assert counts == sorted(counts, reverse=True)
    assert counts[-1] >= 100
    assert all(paper["year"] >= 2020 for paper in papers)
    assert len(set(_ids(papers))) == 20


async def test_bulk_search_sorts_by_publication_date_within_a_filtered_range(live: Live) -> None:
    result = await live.ok(
        "search_papers_bulk",
        query='"graph neural network"',
        sort="publicationDate:desc",
        publication_date_or_year="2019-01-01:2021-06-30",
        fields_of_study=["Computer Science"],
        publication_types=["Review"],
        open_access_only=True,
        limit=40,
        fields=["publicationDate", "publicationTypes", "s2FieldsOfStudy", "openAccessPdf"],
    )
    papers = result["papers"]
    assert 1 < len(papers) == result["returned"] <= 40
    dates = [paper["publicationDate"] for paper in papers]
    assert dates == sorted(dates, reverse=True)
    assert len(set(dates)) > 1, "every paper has the same date, so the order shows nothing"
    assert dates[-1] >= "2019-01-01"
    assert dates[0] <= "2021-06-30"
    assert all("Review" in paper["publicationTypes"] for paper in papers)
    assert all("Computer Science" in _categories(paper) for paper in papers)
    assert all(paper["openAccessPdf"]["url"] for paper in papers)


async def test_bulk_search_ascending_sort_with_venues(live: Live) -> None:
    result = await live.ok(
        "search_papers_bulk",
        query="deep learning",
        sort="citationCount:asc",
        venues=["Nature", "Science"],
        min_citation_count=10,
        limit=10,
        fields=["venue", "citationCount"],
    )
    papers = result["papers"]
    assert len(papers) == result["returned"] == 10
    counts = [paper["citationCount"] for paper in papers]
    assert counts == sorted(counts)
    assert counts[0] >= 10
    assert {paper["venue"] for paper in papers} <= {"Nature", "Science"}


@pytest.mark.parametrize(
    ("sort", "key", "descending"),
    [
        pytest.param("publicationDate:asc", "publicationDate", False, id="publicationDate:asc"),
        pytest.param("paperId:asc", "paperId", False, id="paperId:asc"),
        pytest.param("paperId:desc", "paperId", True, id="paperId:desc"),
    ],
)
async def test_bulk_search_remaining_sort_orders(live: Live, sort: str, key: str, descending: bool) -> None:
    result = await live.ok(
        "search_papers_bulk",
        query='"graph neural network" + survey',
        sort=sort,
        year="2019-2021",
        limit=25,
        fields=[key],
    )
    values = [paper[key] for paper in result["papers"] if key in paper]
    assert len(values) == 25, "papers without a value for the sort key were returned"
    assert values == sorted(values, reverse=descending)
    assert len(set(values)) > 1


async def test_bulk_search_pages_inside_a_batch_with_offset(live: Live) -> None:
    """`next` is an index into the batch of up to 1,000 rows that Semantic Scholar returns per request.

    Every page is cut from a batch fetched afresh, so paging only works if Semantic Scholar returns the
    batch in the same order each time. The default sort has ties, which is where that could go wrong.
    """
    top = {"query": '"graph neural network" + survey', "year": "2020-", "min_citation_count": 100}
    first = await live.ok("search_papers_bulk", **top, limit=20)  # shared with the default-sort test
    assert first["total"] > 25, "too few matches left to read past the first page"
    assert (first["offset"], first["returned"], first["next"]) == (0, 20, 20)
    assert "nextCursor" not in first, "a cursor is only for the next batch, and this one is not used up"

    # Start inside the first page and read past its end: the overlap pins the indexing down.
    second = await live.ok("search_papers_bulk", **top, limit=15, offset=10)
    assert (second["offset"], second["returned"], second["next"]) == (10, 15, 25)
    assert "nextCursor" not in second
    first_ids, second_ids = _ids(first["papers"]), _ids(second["papers"])
    assert second_ids[:10] == first_ids[10:]
    assert len(set(first_ids + second_ids)) == 25
    counts = [paper["citationCount"] for paper in first["papers"] + second["papers"][10:]]
    assert counts == sorted(counts, reverse=True)


async def test_bulk_search_continues_into_the_next_batch_with_next_cursor(live: Live) -> None:
    """A broad query has more than one batch: the end of the first hands over a cursor for the second."""
    broad = {"query": "learning", "sort": "paperId:asc", "fields": ["paperId"]}
    tail = await live.ok("search_papers_bulk", **broad, limit=10, offset=990)
    assert tail["total"] > 2000
    assert (tail["offset"], tail["returned"]) == (990, 10)
    assert "next" not in tail, "rows 990-999 are the end of the batch"
    cursor = tail["nextCursor"]
    assert isinstance(cursor, str) and cursor

    head = await live.ok("search_papers_bulk", **broad, limit=10, cursor=cursor)
    assert (head["offset"], head["returned"], head["next"]) == (0, 10, 10)
    assert "nextCursor" not in head
    # One unbroken ascending run of 20 distinct papers across the batch boundary.
    ids = _ids(tail["papers"]) + _ids(head["papers"])
    assert len(set(ids)) == 20
    assert ids == sorted(ids)

    # Paging inside the second batch sends the same cursor again, so a cursor must not be single-use.
    again = await live.ok("search_papers_bulk", **broad, limit=10, offset=5, cursor=cursor)
    assert (again["offset"], again["returned"], again["next"]) == (5, 10, 15)
    assert _ids(again["papers"])[:5] == _ids(head["papers"])[5:]
    assert len(set(_ids(head["papers"]) + _ids(again["papers"]))) == 15


async def test_bulk_search_multi_word_and_multiple_filter_values(live: Live) -> None:
    """Semantic Scholar matches nothing (rather than failing) on a value it does not know, so look at the results."""
    fields_of_study = ["Agricultural and Food Sciences", "Political Science"]
    publication_types = ["MetaAnalysis", "LettersAndComments", "CaseReport"]
    result = await live.ok(
        "search_papers_bulk",
        query="climate | health",
        fields_of_study=fields_of_study,
        publication_types=publication_types,
        limit=30,
        fields=["s2FieldsOfStudy", "publicationTypes"],
    )
    papers = result["papers"]
    assert len(papers) == 30
    assert all(_categories(paper) & set(fields_of_study) for paper in papers)
    assert all(set(paper["publicationTypes"]) & set(publication_types) for paper in papers)


# --------------------------------------------------------------------------- #
# match_paper_title
# --------------------------------------------------------------------------- #


async def test_match_paper_title_default_fields(live: Live) -> None:
    paper = await live.ok("match_paper_title", title=DOI_TITLE)
    assert paper["paperId"] == DOI_SHA
    assert paper["title"] == DOI_TITLE
    assert isinstance(paper["matchScore"], float) and paper["matchScore"] > 0
    _check_papers([paper], allowed=server.PAPER_FIELDS)
    assert {"abstract", "year", "authors", "citationCount", "externalIds", "url"} <= set(paper)


async def test_match_paper_title_with_punctuation(live: Live) -> None:
    paper = await live.ok(
        "match_paper_title",
        title='"Why Should I Trust You?": Explaining the Predictions of Any Classifier',
        fields=["title"],
    )
    assert "Explaining the Predictions of Any Classifier" in paper["title"]
    assert set(paper) == {"paperId", "title", "matchScore"}


async def test_match_paper_title_year_filter_keeps_a_matching_year(live: Live) -> None:
    paper = await live.ok("match_paper_title", title=DOI_TITLE, year="2018", fields=["year"])
    assert paper["paperId"] == DOI_SHA
    assert paper["year"] == 2018


async def test_match_paper_title_year_filter_excludes_other_years(live: Live) -> None:
    message = await live.error("match_paper_title", title=DOI_TITLE, year="1990-1995", fields=["year"])
    assert "not found" in message.lower()


async def test_match_paper_title_without_a_match_is_a_not_found_error(live: Live) -> None:
    message = await live.error("match_paper_title", title="zzqqxxyy totalGarbageNonsense qqq")
    assert "not found" in message.lower() or "no paper" in message.lower()
    assert "match" in message.lower()
    assert "API key" not in message and "HTTP 429" not in message


# --------------------------------------------------------------------------- #
# Citations and references
# --------------------------------------------------------------------------- #


def _check_links(links: list[dict[str, Any]], *, allowed: Iterable[str], contexts: bool) -> None:
    for link in links:
        assert set(link) <= {"paper", "isInfluential", "intents", "contexts"}
        assert isinstance(link["isInfluential"], bool)
        assert isinstance(link["intents"], list)
        assert ("contexts" in link) == contexts
        if contexts:
            assert all(isinstance(sentence, str) for sentence in link["contexts"])
    _check_papers([link["paper"] for link in links], allowed=allowed, id_required=False)


async def test_get_paper_citations_default_fields_and_paging(live: Live) -> None:
    # The older, smaller paper: the arXiv one gains citations by the minute, which shifts its pages.
    first = await live.ok("get_paper_citations", paper_id=DOI, limit=5)
    assert len(first["papers"]) == 5
    assert (first["offset"], first["next"]) == (0, 5)
    _check_links(first["papers"], allowed=server.LINK_FIELDS, contexts=False)
    returned = set().union(*(set(link["paper"]) for link in first["papers"]))
    assert {"paperId", "title", "authors"} <= returned

    second = await live.ok("get_paper_citations", paper_id=DOI, limit=5, offset=first["next"])
    assert second["offset"] == 5
    assert 0 < len(second["papers"]) <= 5
    first_ids = set(_ids(link["paper"] for link in first["papers"]))
    second_ids = set(_ids(link["paper"] for link in second["papers"]))
    assert first_ids and second_ids and not first_ids & second_ids


async def test_get_paper_citations_date_filter_and_contexts(live: Live) -> None:
    page = await live.ok(
        "get_paper_citations",
        paper_id=DOI,
        limit=15,
        include_contexts=True,
        publication_date_or_year="2020:2021",
        fields=["year", "publicationDate"],
    )
    links = page["papers"]
    assert 0 < len(links) <= 15
    _check_links(links, allowed=["year", "publicationDate"], contexts=True)
    assert all(_in_years(link["paper"], 2020, 2021) for link in links)
    assert any(link["contexts"] for link in links)
    assert any(link["intents"] for link in links)


async def test_get_paper_references_default_fields_and_last_page(live: Live) -> None:
    first = await live.ok("get_paper_references", paper_id=DOI, limit=10)
    assert len(first["papers"]) == 10
    assert (first["offset"], first["next"]) == (0, 10)
    _check_links(first["papers"], allowed=server.LINK_FIELDS, contexts=False)

    last = await live.ok("get_paper_references", paper_id=DOI, limit=10, offset=20, include_contexts=True)
    assert last["offset"] == 20
    assert 0 < len(last["papers"]) < 10, "the paper cites fewer than 30 works, so this is a short last page"
    assert "next" not in last
    _check_links(last["papers"], allowed=server.LINK_FIELDS, contexts=True)
    first_ids = set(_ids(link["paper"] for link in first["papers"]))
    last_ids = set(_ids(link["paper"] for link in last["papers"]))
    assert first_ids and last_ids and not first_ids & last_ids


# --------------------------------------------------------------------------- #
# Paper authors
# --------------------------------------------------------------------------- #


async def test_get_paper_authors_default_fields_and_paging(live: Live) -> None:
    first = await live.ok("get_paper_authors", paper_id="1706.03762", limit=3)
    assert len(first["authors"]) == 3
    assert (first["offset"], first["next"]) == (0, 3)
    _check_authors(first["authors"], allowed=server.AUTHOR_FIELDS)
    for author in first["authors"]:
        assert {"authorId", "name", "paperCount", "citationCount", "hIndex", "url"} <= set(author)

    # The second page is the one the author-field survey fetches.
    second, _ = await _survey_fields(
        live, "get_paper_authors", ALL_AUTHOR_FIELDS, {"paper_id": ARXIV, "limit": 3, "offset": first["next"]}
    )
    assert second["offset"] == 3
    assert len(second["authors"]) == 3
    assert not {a["authorId"] for a in first["authors"]} & {a["authorId"] for a in second["authors"]}


# --------------------------------------------------------------------------- #
# Recommendations
# --------------------------------------------------------------------------- #


async def test_recommendations_from_one_positive_paper(live: Live) -> None:
    result = await live.ok("get_paper_recommendations", positive_paper_ids=[ARXIV], limit=5)
    papers = result["papers"]
    assert 0 < len(papers) <= 5
    _check_papers(papers, allowed=server.SEARCH_FIELDS)
    assert ARXIV_SHA not in _ids(papers)
    assert len(set(_ids(papers))) == len(papers)
    assert all("title" in paper for paper in papers)


async def test_recommendations_with_positive_and_negative_papers(live: Live) -> None:
    result = await live.ok(
        "get_paper_recommendations",
        positive_paper_ids=["arxiv:1706.03762", "10.18653/v1/N18-3011"],
        negative_paper_ids=["https://arxiv.org/abs/1810.04805"],
        limit=3,
        fields=["title", "externalIds"],
    )
    papers = result["papers"]
    assert 0 < len(papers) <= 3
    _check_papers(papers, allowed=["title", "externalIds"])
    assert not {ARXIV_SHA, DOI_SHA} & set(_ids(papers))
    arxiv_ids = {(paper.get("externalIds") or {}).get("ArXiv") for paper in papers}
    assert "1810.04805" not in arxiv_ids, "the negative example itself was recommended"


async def test_recommendations_can_return_publication_venue(live: Live) -> None:
    """The recommendations API sends `publicationVenue` in its own shape; the tool must still answer."""
    result = await live.ok(
        "get_paper_recommendations",
        positive_paper_ids=[ARXIV],
        limit=30,
        fields=["venue", "publicationVenue"],
    )
    papers = result["papers"]
    assert 0 < len(papers) <= 30
    _check_papers(papers, allowed=["venue", "publicationVenue"])
    venues = [paper["publicationVenue"] for paper in papers if "publicationVenue" in paper]
    assert venues, "no recommended paper had a venue record"
    # This API sends the venue's ID as a bare string where the Graph API sends a record; either is passed on.
    assert all(venue and isinstance(venue, str | dict) for venue in venues)
    assert any(isinstance(venue, str) for venue in venues), (
        "the recommendations API no longer sends bare venue IDs, so this test no longer shows they survive"
    )


async def test_recommendations_for_an_unknown_paper_is_a_tool_error(live: Live) -> None:
    message = await live.error("get_paper_recommendations", positive_paper_ids=[UNKNOWN_SHA], limit=2)
    assert "HTTP 400" in message or "HTTP 404" in message
    assert "API key" not in message


# --------------------------------------------------------------------------- #
# Snippets
# --------------------------------------------------------------------------- #

_SNIPPET_KINDS = {"title", "abstract", "body"}


def _check_snippets(snippets: list[dict[str, Any]]) -> None:
    for snippet in snippets:
        assert set(snippet) <= {"score", "text", "snippetKind", "section", "paper"}
        assert isinstance(snippet["text"], str) and snippet["text"]
        assert snippet["snippetKind"] in _SNIPPET_KINDS
        assert isinstance(snippet["score"], float)
        assert str(snippet["paper"]["corpusId"]).isdigit()
        assert isinstance(snippet["paper"]["title"], str)


async def test_search_snippets_across_all_papers(live: Live) -> None:
    result = await live.ok("search_snippets", query="attention mechanism replaces recurrence", limit=3)
    assert 0 < len(result["snippets"]) <= 3
    _check_snippets(result["snippets"])
    scores = [snippet["score"] for snippet in result["snippets"]]
    assert scores == sorted(scores, reverse=True)


async def test_search_snippets_restricted_to_paper_ids(live: Live) -> None:
    result = await live.ok("search_snippets", query="self-attention", paper_ids=[ARXIV], limit=3)
    assert 0 < len(result["snippets"]) <= 3
    _check_snippets(result["snippets"])
    assert {str(snippet["paper"]["corpusId"]) for snippet in result["snippets"]} == {ARXIV_CORPUS_ID}


async def test_search_snippets_filters_are_accepted_and_applied(live: Live) -> None:
    """Snippets carry no year or counts, so the source papers are looked up (one batch) to see the filters."""
    filtered = await live.ok(
        "search_snippets",
        query="graph neural network message passing",
        limit=3,
        year="2020-2022",
        fields_of_study=["Computer Science"],
        venues=["Neural Information Processing Systems"],
        min_citation_count=50,
    )
    dated = await live.ok(
        "search_snippets",
        query="graph neural network message passing",
        limit=3,
        publication_date_or_year="2021-01-01:2021-12-31",
    )
    assert 0 < len(filtered["snippets"]) <= 3
    assert 0 < len(dated["snippets"]) <= 3
    _check_snippets(filtered["snippets"] + dated["snippets"])

    filtered_ids = [f"CorpusId:{snippet['paper']['corpusId']}" for snippet in filtered["snippets"]]
    dated_ids = [f"CorpusId:{snippet['paper']['corpusId']}" for snippet in dated["snippets"]]
    lookup = await live.ok(
        "get_papers",
        paper_ids=list(dict.fromkeys(filtered_ids + dated_ids)),
        fields=["corpusId", "year", "publicationDate", "venue", "citationCount", "s2FieldsOfStudy"],
    )
    assert lookup["notFound"] == []
    by_corpus_id = {f"CorpusId:{paper['corpusId']}": paper for paper in lookup["papers"]}
    for corpus_id in filtered_ids:
        paper = by_corpus_id[corpus_id]
        assert _in_years(paper, 2020, 2022)
        assert paper["citationCount"] >= 50
        assert paper["venue"] == "Neural Information Processing Systems"
        assert "Computer Science" in _categories(paper)
    for corpus_id in dated_ids:
        paper = by_corpus_id[corpus_id]
        if "publicationDate" in paper:
            assert paper["publicationDate"].startswith("2021-")
        else:
            assert paper["year"] == 2021


# --------------------------------------------------------------------------- #
# Authors
# --------------------------------------------------------------------------- #

_AUTHOR_SEARCH = {"query": "Yoshua Bengio", "limit": 2}


async def test_search_authors_default_fields_and_paging(live: Live) -> None:
    first = await live.ok("search_authors", **_AUTHOR_SEARCH)
    assert len(first["authors"]) == 2
    assert (first["offset"], first["next"]) == (0, 2)
    assert first["total"] > 2
    _check_authors(first["authors"], allowed=server.AUTHOR_FIELDS)
    for author in first["authors"]:
        assert {"authorId", "name", "paperCount", "citationCount", "hIndex", "url"} <= set(author)

    second = await live.ok("search_authors", **_AUTHOR_SEARCH, offset=first["next"])
    assert second["offset"] == 2
    assert 0 < len(second["authors"]) <= 2
    _check_authors(second["authors"], allowed=server.AUTHOR_FIELDS)
    # Not "disjoint": Semantic Scholar ranks same-named profiles in an order that changes between
    # requests, so a profile can slide from one page to the next. A new profile must appear, though.
    assert {a["authorId"] for a in second["authors"]} - {a["authorId"] for a in first["authors"]}


async def test_get_author_default_fields(live: Live) -> None:
    author = await live.ok("get_author", author_id=AUTHOR)
    assert author["authorId"] == AUTHOR
    _check_authors([author], allowed=server.AUTHOR_FIELDS)
    assert {"name", "affiliations", "paperCount", "citationCount", "hIndex", "url"} <= set(author)
    assert isinstance(author["name"], str) and author["name"]
    assert author["url"].endswith(f"/{AUTHOR}")
    assert author["paperCount"] > 0


async def test_get_author_papers_default_fields_and_paging(live: Live) -> None:
    first = await live.ok("get_author_papers", author_id=AUTHOR, limit=5)
    assert len(first["papers"]) == 5
    assert (first["offset"], first["next"]) == (0, 5)
    _check_papers(first["papers"], allowed=server.SEARCH_FIELDS)
    returned = set().union(*(set(paper) for paper in first["papers"]))
    assert {"paperId", "title", "year", "authors", "citationCount", "externalIds"} <= returned

    second = await live.ok("get_author_papers", author_id=AUTHOR, limit=5, offset=first["next"])
    assert second["offset"] == 5
    assert 0 < len(second["papers"]) <= 5
    assert not set(_ids(first["papers"])) & set(_ids(second["papers"]))


async def test_get_author_papers_date_filter_is_applied(live: Live) -> None:
    page = await live.ok(
        "get_author_papers",
        author_id=AUTHOR,
        limit=30,
        publication_date_or_year="2010:2012",
        fields=["year", "publicationDate"],
    )
    papers = page["papers"]
    assert 0 < len(papers) <= 30
    _check_papers(papers, allowed=["year", "publicationDate"])
    assert all(_in_years(paper, 2010, 2012) for paper in papers), [paper["year"] for paper in papers]


async def test_author_id_and_dates_sent_as_json_numbers_are_accepted(live: Live) -> None:
    """Models often send IDs and years as numbers; they must mean the same as the digit strings."""
    page = await live.ok(
        "get_author_papers",
        author_id=int(AUTHOR),
        limit=5,
        publication_date_or_year=2011,
        fields=["year", "authors"],
    )
    papers = page["papers"]
    assert 0 < len(papers) <= 5
    assert {paper["year"] for paper in papers} == {2011}
    # The right author's papers, not merely somebody's (a capped author list may have cut the name off).
    for paper in papers:
        listed = {author.get("authorId") for author in paper["authors"]}
        assert AUTHOR in listed or paper.get("authorsTruncated"), paper["paperId"]

    as_number = await live.ok("match_paper_title", title=DOI_TITLE, year=2018, fields=["year"])
    as_string = await live.ok("match_paper_title", title=DOI_TITLE, year="2018", fields=["year"])
    assert (as_number["paperId"], as_number["year"]) == (as_string["paperId"], as_string["year"])
    assert (as_number["paperId"], as_number["year"]) == (DOI_SHA, 2018)


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #


async def _releases(live: Live) -> dict[str, Any]:
    return await live.ok("list_dataset_releases", limit=3)


async def test_list_dataset_releases_newest_first(live: Live) -> None:
    listing = await _releases(live)
    releases = listing["releases"]
    assert len(releases) == 3
    assert all(_ISO_DATE.match(release) for release in releases)
    assert releases == sorted(releases, reverse=True)
    assert len(set(releases)) == 3
    assert listing["latest"] == releases[0]
    assert listing["total"] >= 3


async def test_get_dataset_release_latest_lists_the_datasets(live: Live) -> None:
    listing = await _releases(live)
    release = await live.ok("get_dataset_release")
    assert release["releaseId"] == listing["latest"]
    names = [dataset["name"] for dataset in release["datasets"]]
    assert {"papers", "abstracts", "authors", "citations"} <= set(names)
    assert len(names) == len(set(names))
    assert "readme" not in release
    for dataset in release["datasets"]:
        assert set(dataset) == {"name", "description"}
        assert dataset["description"]

    # Every name the API lists must be usable as `dataset_name` in the download tools.
    tools = await live.tools()
    for tool in ("get_dataset_download_links", "get_dataset_diffs"):
        pattern = tools[tool].input_schema["properties"]["dataset_name"]["pattern"]
        refused = [name for name in names if not re.search(pattern, name)]
        assert not refused, f"{tool} would refuse real dataset names: {refused}"


async def test_get_dataset_release_by_date_with_readme(live: Live) -> None:
    listing = await _releases(live)
    older = listing["releases"][1]
    release = await live.ok("get_dataset_release", release_id=older, include_readme=True)
    assert release["releaseId"] == older
    assert isinstance(release["readme"], str) and release["readme"].strip()
    assert release["datasets"]
    assert all(dataset.get("readme", "").strip() for dataset in release["datasets"])


async def test_get_dataset_download_links_are_presigned_and_paged(live: Live) -> None:
    listing = await _releases(live)
    first = await live.ok("get_dataset_download_links", dataset_name="papers", limit=2)
    # Reduce the signed URLs to harmless facts before asserting anything.
    first_files = first["files"]
    first_facts = {key: value for key, value in first.items() if key != "files"}
    first_problems = _url_problems(first_files, path_must_mention="papers")
    first_count, first_distinct = len(first_files), len(_paths(first_files))

    assert first_facts["name"] == "papers"
    assert first_facts["description"]
    assert "readme" not in first_facts
    assert first_facts["fileCount"] > 4
    assert (first_facts["offset"], first_facts["next"]) == (0, 2)
    assert first_count == first_distinct == 2
    assert first_problems == []

    second = await live.ok(
        "get_dataset_download_links",
        dataset_name="papers",
        release_id=listing["latest"],
        limit=2,
        offset=2,
        include_readme=True,
    )
    second_files = second["files"]
    second_facts = {key: value for key, value in second.items() if key != "files"}
    second_problems = _url_problems(second_files, path_must_mention=listing["latest"])
    second_count = len(second_files)
    overlap = len(_paths(first_files) & _paths(second_files))
    readme_present = isinstance(second_facts.pop("readme", None), str)

    assert second_facts == {**first_facts, "offset": 2, "next": 4}
    assert readme_present
    assert second_count == 2
    assert second_problems == []
    assert overlap == 0


async def test_get_dataset_diffs_between_releases(live: Live) -> None:
    listing = await _releases(live)
    newest, middle, oldest = listing["releases"]
    first = await live.ok("get_dataset_diffs", dataset_name="papers", start_release_id=oldest)
    first_diffs = first["diffs"]
    first_facts = {key: value for key, value in first.items() if key != "diffs"}
    first_steps = [(diff.get("fromRelease"), diff.get("toRelease")) for diff in first_diffs]
    first_keys = [sorted(diff) for diff in first_diffs]
    first_update_files = sum(len(diff["updateFiles"]) for diff in first_diffs)
    first_problems = [
        problem
        for diff in first_diffs
        for problem in _url_problems(diff["updateFiles"] + diff["deleteFiles"], path_must_mention="papers")
    ]

    assert first_facts == {
        "dataset": "papers",
        "startRelease": oldest,
        "endRelease": newest,
        "totalDiffs": 2,
        "offset": 0,
        "next": 1,
    }
    assert first_steps == [(oldest, middle)]  # limit defaults to one diff
    assert first_keys == [["deleteFiles", "fromRelease", "toRelease", "updateFiles"]]
    assert first_update_files > 0, "a week of the papers dataset without a single update file"
    assert first_problems == []

    second = await live.ok(
        "get_dataset_diffs",
        dataset_name="papers",
        start_release_id=oldest,
        end_release_id=newest,
        limit=5,
        offset=1,
    )
    second_diffs = second["diffs"]
    second_facts = {key: value for key, value in second.items() if key != "diffs"}
    second_steps = [(diff.get("fromRelease"), diff.get("toRelease")) for diff in second_diffs]
    second_problems = [
        problem
        for diff in second_diffs
        for problem in _url_problems(diff["updateFiles"] + diff["deleteFiles"], path_must_mention="papers")
    ]
    assert second_facts == {
        "dataset": "papers",
        "startRelease": oldest,
        "endRelease": newest,
        "totalDiffs": 2,
        "offset": 1,
    }
    assert second_steps == [(middle, newest)]
    assert second_problems == []


# --------------------------------------------------------------------------- #
# Expected failures
# --------------------------------------------------------------------------- #


def _assert_not_found(message: str, *mentions: str) -> None:
    assert "HTTP 404" in message, message
    assert "not found" in message.lower() or "no " in message.lower(), message
    for word in mentions:
        assert word.lower() in message.lower(), message
    # A missing object must not be reported as a credential or quota problem.
    assert "API key" not in message and "HTTP 429" not in message, message
    assert "\n" not in message


async def test_unknown_paper_is_a_not_found_tool_error(live: Live) -> None:
    message = await live.error("get_paper", paper_id=UNKNOWN_SHA, fields=["title"])
    _assert_not_found(message, "paper", UNKNOWN_SHA)


async def test_unknown_author_is_a_not_found_tool_error(live: Live) -> None:
    message = await live.error("get_author", author_id="99999999999999", fields=["name"])
    _assert_not_found(message, "author", "99999999999999")


async def test_unknown_release_is_a_not_found_tool_error(live: Live) -> None:
    message = await live.error("get_dataset_release", release_id="1999-01-01")
    _assert_not_found(message, "release", "1999-01-01")


async def test_unknown_dataset_name_is_a_not_found_tool_error(live: Live) -> None:
    message = await live.error("get_dataset_download_links", dataset_name="no-such-dataset")
    _assert_not_found(message, "dataset", "no-such-dataset")


async def test_unknown_dataset_name_in_diffs_is_a_not_found_tool_error(live: Live) -> None:
    listing = await _releases(live)
    message = await live.error(
        "get_dataset_diffs", dataset_name="no-such-dataset", start_release_id=listing["releases"][2]
    )
    _assert_not_found(message, "dataset", "no-such-dataset")
