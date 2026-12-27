"""Black-box tests of the Streamable HTTP transport (MCP 2026-07-28).

The real server is started as a subprocess (`python -m semanticscholar_mcp
--transport streamable-http`) on a free loopback port and driven with plain HTTP
requests shaped as the specification's Streamable HTTP page describes. Nothing
leaves the machine: Semantic Scholar is either an address that refuses
connections (127.0.0.1:9) or a tiny fake served from this process on loopback.

Every request helper opens a brand-new connection, so each test also exercises
the transport's statelessness: no handshake, no session, no shared connection.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest

PROTOCOL = "2026-07-28"
LEGACY_PROTOCOL = "2025-11-25"
PROTOCOL_KEY = "io.modelcontextprotocol/protocolVersion"
CLIENT_INFO_KEY = "io.modelcontextprotocol/clientInfo"
CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"

HEADER_MISMATCH = -32020
UNSUPPORTED_PROTOCOL_VERSION = -32022
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602

# A made-up key: it only ever travels to the loopback fake, and lets tests prove it never leaks.
FAKE_API_KEY = "http-test-key-5f1c9a7e2b"
# Nothing listens on the discard port, so every upstream call fails fast without leaving the machine.
DEAD_UPSTREAM = "http://127.0.0.1:9"
SESSION_HEADER = "mcp-session-id"
TIMEOUT = 20.0
PAPER_ID = "a" * 40
TOOL_COUNT = 17
# What the fake upstream sends for a paper whose title holds half a surrogate pair, written as the
# JSON escape \ud83d. It is valid JSON, but the decoded string cannot be encoded as UTF-8.
LONE_SURROGATE_BODY = b'{"paperId": "' + PAPER_ID.encode() + b'", "title": "broken \\ud83d emoji"}'
# Third-party text the fake puts where a number belongs, and text it returns as a tool result;
# neither may show up in the server's log.
SHAPE_MARKER = "shapemarker9d2c"
RESULT_MARKER = "resultmarker4e8b"


# --------------------------------------------------------------------------- #
# The server under test, as a subprocess
# --------------------------------------------------------------------------- #


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@dataclass
class RunningServer:
    """A server subprocess listening on loopback."""

    process: subprocess.Popen[bytes]
    port: int
    path: str
    stdout_path: Path
    stderr_path: Path

    @property
    def root(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def url(self) -> str:
        return f"{self.root}{self.path}"

    @property
    def origin(self) -> str:
        return self.root

    def stop(self) -> int:
        """Terminate the process (idempotent) and return its exit status."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        return self.process.returncode

    def interrupt(self) -> int:
        """Send SIGINT, as Ctrl-C in a terminal does, and return the exit status."""
        self.process.send_signal(signal.SIGINT)
        return self.process.wait(timeout=20)

    @property
    def announcement(self) -> str:
        """The one line the server writes to stderr before it starts serving."""
        version = package_version("semanticscholar-mcp")
        return f"semanticscholar-mcp {version} starting on {self.url} (API key configured)\n"

    def stdout_text(self) -> str:
        return self.stdout_path.read_text(encoding="utf-8", errors="replace")

    def stderr_text(self) -> str:
        return self.stderr_path.read_text(encoding="utf-8", errors="replace")


def _child_environment(base_url: str) -> dict[str, str]:
    # Drop any real configuration first: the developer's own key must never reach the child.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SEMANTIC_SCHOLAR_", "S2_"))}
    env.update(
        SEMANTIC_SCHOLAR_API_BASE_URL=base_url,
        SEMANTIC_SCHOLAR_MAX_RETRIES="0",
        SEMANTIC_SCHOLAR_API_KEY=FAKE_API_KEY,
        # No throttling and a short timeout: the tests must not sleep for real.
        SEMANTIC_SCHOLAR_RATE_LIMIT="0",
        SEMANTIC_SCHOLAR_TIMEOUT="2",
    )
    return env


def _wait_until_listening(process: subprocess.Popen[bytes], port: int) -> bool:
    """True once the port accepts connections; False if the process exited first."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        except OSError:
            time.sleep(0.05)
        else:
            return True
    return False


@contextlib.contextmanager
def running_server(
    *args: str, base_url: str = DEAD_UPSTREAM, path: str | None = None
) -> Iterator[RunningServer]:
    """Start the real server on a free loopback port and stop it again on exit."""
    extra = [*args, *(["--path", path] if path else [])]
    with tempfile.TemporaryDirectory(prefix="s2mcp-http-") as tmp:
        failure = ""
        for attempt in range(3):  # another process can grab the port between probing and binding
            port = _free_port()
            stdout_path, stderr_path = Path(tmp, f"stdout-{attempt}.log"), Path(tmp, f"stderr-{attempt}.log")
            with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "semanticscholar_mcp",
                        "--transport",
                        "streamable-http",
                        "--port",
                        str(port),
                        *extra,
                    ],
                    env=_child_environment(base_url),
                    cwd=tmp,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                )
            server = RunningServer(process, port, path or "/mcp", stdout_path, stderr_path)
            try:
                if _wait_until_listening(process, port):
                    yield server
                    return
                failure = server.stderr_text()[-2000:]
            finally:
                server.stop()
        raise RuntimeError(f"the server did not start listening; last stderr:\n{failure}")


def run_until_exit(*args: str) -> subprocess.CompletedProcess[str]:
    """Start the HTTP server with arguments it cannot serve with, and wait for it to give up."""
    return subprocess.run(
        [sys.executable, "-m", "semanticscholar_mcp", "--transport", "streamable-http", *args],
        env=_child_environment(DEAD_UPSTREAM),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


# --------------------------------------------------------------------------- #
# A loopback stand-in for api.semanticscholar.org
# --------------------------------------------------------------------------- #


@dataclass
class UpstreamCall:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]


@dataclass
class FakeSemanticScholar:
    """Records what the server sends upstream and answers with canned JSON."""

    calls: list[UpstreamCall] = field(default_factory=list)
    _httpd: ThreadingHTTPServer | None = None
    _thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._httpd is not None
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def start(self) -> None:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _answer(self) -> None:
                length = int(self.headers.get("content-length") or 0)
                if length:
                    self.rfile.read(length)
                parts = urlsplit(self.path)
                fake.calls.append(
                    UpstreamCall(
                        method=self.command,
                        path=parts.path,
                        query=parse_qs(parts.query),
                        headers={k.lower(): v for k, v in self.headers.items()},
                    )
                )
                status: int
                body: Any
                if parts.path == "/graph/v1/paper/search":
                    status, body = (
                        200,
                        {"total": 1, "offset": 0, "data": [{"paperId": PAPER_ID, "title": "T"}]},
                    )
                elif "missing" in parts.path:
                    status, body = 404, {"error": "Paper not found"}
                elif "lone-surrogate" in parts.path:
                    status, body = 200, LONE_SURROGATE_BODY
                elif "echo-key" in parts.path:
                    # An upstream that repeats the caller's credentials in its error text.
                    key = self.headers.get("x-api-key", "")
                    status, body = 400, {"error": f"Key {key} may not use this endpoint"}
                elif "odd-year" in parts.path:
                    status, body = 200, {"paperId": PAPER_ID, "year": SHAPE_MARKER}
                elif "bare-list" in parts.path:
                    status, body = 200, [SHAPE_MARKER]
                elif "result-marker" in parts.path:
                    status, body = 200, {"paperId": PAPER_ID, "title": RESULT_MARKER}
                elif "slow" in parts.path:
                    time.sleep(0.5)
                    status, body = 200, {"paperId": PAPER_ID, "title": "slow"}
                else:
                    status, body = 200, {"paperId": PAPER_ID, "title": "T"}
                payload = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _answer

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def server() -> Iterator[RunningServer]:
    """The server with default HTTP options; Semantic Scholar is unreachable."""
    with running_server() as running:
        yield running


@pytest.fixture(scope="module")
def fake_api() -> Iterator[FakeSemanticScholar]:
    fake = FakeSemanticScholar()
    fake.start()
    try:
        yield fake
    finally:
        fake.close()


@pytest.fixture(scope="module")
def custom_server(fake_api: FakeSemanticScholar) -> Iterator[RunningServer]:
    """A server on a custom path with an extra allowed Host and Origin, talking to the fake upstream."""
    with running_server(
        "--allowed-host",
        "mcp.example.test",
        "--allowed-origin",
        "https://app.example.test",
        base_url=fake_api.url,
        path="/custom/endpoint",
    ) as running:
        yield running


# --------------------------------------------------------------------------- #
# Request helpers
# --------------------------------------------------------------------------- #

BASE_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def envelope(version: str = PROTOCOL) -> dict[str, Any]:
    return {
        PROTOCOL_KEY: version,
        CLIENT_INFO_KEY: {"name": "pytest-http", "version": "0"},
        CAPABILITIES_KEY: {},
    }


def request_body(
    method: str, params: dict[str, Any] | None = None, *, request_id: Any = 1, version: str = PROTOCOL
) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": {**(params or {}), "_meta": envelope(version)},
    }


def modern_headers(method: str, *, name: str | None = None, version: str = PROTOCOL) -> dict[str, str]:
    headers = {**BASE_HEADERS, "MCP-Protocol-Version": version, "Mcp-Method": method}
    if name is not None:
        headers["Mcp-Name"] = name
    return headers


def send(
    url: str,
    body: Any = None,
    headers: dict[str, str] | Sequence[tuple[str, str]] | None = None,
    *,
    http_method: str = "POST",
) -> httpx2.Response:
    """One HTTP request on a brand-new connection (no proxies, no redirects)."""
    content = body if isinstance(body, str | bytes) or body is None else json.dumps(body)
    with httpx2.Client(trust_env=False, timeout=TIMEOUT, follow_redirects=False) as http:
        return http.request(http_method, url, headers=headers, content=content)


def rpc(
    target: RunningServer,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    request_id: Any = 1,
    headers: dict[str, str] | None = None,
    without: Sequence[str] = (),
) -> httpx2.Response:
    """A well-formed 2026-07-28 request; `headers` overrides and `without` removes request headers."""
    name = (params or {}).get("name") if method == "tools/call" else None
    merged = modern_headers(method, name=name)
    merged.update(headers or {})
    for header in without:
        del merged[header]
    return send(target.url, request_body(method, params, request_id=request_id), merged)


def legacy_rpc(
    target: RunningServer,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    request_id: Any = 1,
    version: str | None = LEGACY_PROTOCOL,
    headers: dict[str, str] | None = None,
) -> httpx2.Response:
    """A 2025-era request: no `_meta` envelope, no Mcp-Method header."""
    body: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        body["params"] = params
    merged = dict(BASE_HEADERS)
    if version is not None:
        merged["MCP-Protocol-Version"] = version
    merged.update(headers or {})
    return send(target.url, body, merged)


def reply(response: httpx2.Response) -> dict[str, Any]:
    """The JSON-RPC response in an HTTP response, sent either as JSON or as an SSE stream."""
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type == "application/json":
        message = response.json()
    elif content_type == "text/event-stream":
        messages = []
        for event in response.text.replace("\r\n", "\n").split("\n\n"):
            data = [line[5:].removeprefix(" ") for line in event.split("\n") if line.startswith("data:")]
            if data:
                messages.append(json.loads("\n".join(data)))
        responses = [m for m in messages if "result" in m or "error" in m]
        assert len(responses) == 1, f"expected exactly one JSON-RPC response on the stream, got {messages}"
        message = responses[0]
    else:
        raise AssertionError(
            f"a JSON-RPC request must be answered with application/json or text/event-stream, "
            f"got HTTP {response.status_code} {content_type!r}: {response.text[:200]!r}"
        )
    assert isinstance(message, dict), message
    assert message.get("jsonrpc") == "2.0", message
    return message


def result_of(response: httpx2.Response) -> dict[str, Any]:
    assert response.status_code == 200, f"HTTP {response.status_code}: {response.text[:300]}"
    message = reply(response)
    assert "error" not in message, message
    return message["result"]


def error_of(response: httpx2.Response) -> dict[str, Any]:
    message = reply(response)
    assert "result" not in message, f"expected a JSON-RPC error, got a result: {str(message)[:300]}"
    return message["error"]


def assert_rejected(
    response: httpx2.Response, *, status: int, code: int, request_id: Any = 1
) -> dict[str, Any]:
    """The response is a JSON-RPC error with this HTTP status and code, for this request id."""
    assert response.status_code == status, f"HTTP {response.status_code}: {response.text[:300]}"
    message = reply(response)
    error = error_of(response)
    assert error["code"] == code, error
    assert isinstance(error.get("message"), str) and error["message"], error
    assert message.get("id") == request_id, message
    return error


def search_call(query: str = "graph neural networks") -> dict[str, Any]:
    return {"name": "search_papers", "arguments": {"query": query}}


def get_paper_call(paper_id: str = "DOI:10.1000/x") -> dict[str, Any]:
    return {"name": "get_paper", "arguments": {"paper_id": paper_id}}


INITIALIZE_PARAMS = {
    "protocolVersion": LEGACY_PROTOCOL,
    "capabilities": {},
    "clientInfo": {"name": "legacy-client", "version": "0"},
}
ERAS = [PROTOCOL, LEGACY_PROTOCOL]


def exchange(
    era: str, target: RunningServer, method: str, params: dict[str, Any] | None = None, *, request_id: Any = 1
) -> httpx2.Response:
    """One request as a client of that era sends it: bare in 2026-07-28, after the handshake in 2025-11-25."""
    if era == PROTOCOL:
        return rpc(target, method, params, request_id=request_id)
    assert legacy_rpc(target, "initialize", INITIALIZE_PARAMS, request_id="init").status_code == 200
    initialized = send(
        target.url,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {**BASE_HEADERS, "MCP-Protocol-Version": LEGACY_PROTOCOL},
    )
    assert initialized.status_code == 202
    return legacy_rpc(target, method, params, request_id=request_id)


# --------------------------------------------------------------------------- #
# server/discover, tools/list, tools/call
# --------------------------------------------------------------------------- #


def test_discover_reports_versions_identity_and_cache_hints(server: RunningServer) -> None:
    response = rpc(server, "server/discover", request_id="discover-1")
    result = result_of(response)
    assert reply(response)["id"] == "discover-1"
    assert result["resultType"] == "complete"
    assert PROTOCOL in result["supportedVersions"]
    assert all(isinstance(v, str) for v in result["supportedVersions"])
    assert isinstance(result["instructions"], str) and "Semantic Scholar" in result["instructions"]
    # The discover result is identical for every caller and rarely changes.
    assert result["ttlMs"] == 3_600_000
    assert result["cacheScope"] == "public"


def test_discover_identifies_the_server_software(server: RunningServer) -> None:
    info = result_of(rpc(server, "server/discover"))["_meta"][SERVER_INFO_KEY]
    assert info["name"] == "semanticscholar"
    assert info["version"] == package_version("semanticscholar-mcp")
    assert info["title"] == "Semantic Scholar"


def test_discover_advertises_only_the_tools_capability(server: RunningServer) -> None:
    capabilities = result_of(rpc(server, "server/discover"))["capabilities"]
    assert set(capabilities) == {"tools"}
    # The tool list is static: the server must not promise change notifications.
    assert capabilities["tools"].get("listChanged") in (None, False)


def test_tools_list_returns_every_tool_with_cache_hints(server: RunningServer) -> None:
    result = result_of(rpc(server, "tools/list"))
    assert result["resultType"] == "complete"
    assert result["ttlMs"] == 300_000
    assert result["cacheScope"] == "public"
    assert result["_meta"][SERVER_INFO_KEY]["name"] == "semanticscholar"
    assert "nextCursor" not in result
    names = [tool["name"] for tool in result["tools"]]
    assert len(names) == TOOL_COUNT
    assert len(set(names)) == TOOL_COUNT
    assert {"search_papers", "get_paper", "get_author", "list_dataset_releases"} <= set(names)


def test_tools_list_entries_are_well_formed_read_only_tools(server: RunningServer) -> None:
    for tool in result_of(rpc(server, "tools/list"))["tools"]:
        assert tool["inputSchema"]["type"] == "object", tool["name"]
        # Published so that a client can see for itself that undeclared arguments are refused.
        assert tool["inputSchema"]["additionalProperties"] is False, tool["name"]
        assert tool["description"].strip(), tool["name"]
        assert tool["annotations"]["readOnlyHint"] is True, tool["name"]
        assert tool["annotations"]["destructiveHint"] is False, tool["name"]
        assert tool["outputSchema"]["type"] == "object", tool["name"]


@pytest.mark.parametrize("method", ["server/discover", "tools/list"])
def test_cache_ttl_is_a_non_negative_integer(server: RunningServer, method: str) -> None:
    ttl = result_of(rpc(server, method))["ttlMs"]
    assert isinstance(ttl, int) and not isinstance(ttl, bool)
    assert ttl >= 0


@pytest.fixture(scope="module")
def http_tools_list(server: RunningServer) -> dict[str, Any]:
    return result_of(rpc(server, "tools/list"))


@pytest.fixture(scope="module")
def http_discover(server: RunningServer) -> dict[str, Any]:
    return result_of(rpc(server, "server/discover"))


@pytest.mark.anyio
async def test_tools_list_over_http_is_the_same_as_in_memory(http_tools_list: dict[str, Any], client) -> None:
    in_memory = (await client.list_tools()).model_dump(mode="json", by_alias=True, exclude_none=True)
    assert [t["name"] for t in http_tools_list["tools"]] == [t["name"] for t in in_memory["tools"]]
    assert http_tools_list == in_memory


@pytest.mark.anyio
async def test_discover_over_http_matches_the_in_memory_connection(
    http_discover: dict[str, Any], client
) -> None:
    assert http_discover["_meta"][SERVER_INFO_KEY] == client.server_info.model_dump(
        mode="json", by_alias=True, exclude_none=True
    )
    assert http_discover["capabilities"] == client.server_capabilities.model_dump(
        mode="json", by_alias=True, exclude_none=True
    )
    assert http_discover["instructions"] == client.instructions
    assert client.protocol_version in http_discover["supportedVersions"]


def test_tools_call_returns_structured_content_from_upstream(
    custom_server: RunningServer, fake_api: FakeSemanticScholar
) -> None:
    before = len(fake_api.calls)
    response = rpc(custom_server, "tools/call", search_call("protein folding"), request_id="call-1")
    result = result_of(response)
    assert reply(response)["id"] == "call-1"
    assert result["resultType"] == "complete"
    assert result.get("isError", False) is False
    expected = {"total": 1, "offset": 0, "papers": [{"paperId": PAPER_ID, "title": "T"}]}
    assert result["structuredContent"] == expected
    # The same data as text, for clients that only read `content`.
    assert [block["type"] for block in result["content"]] == ["text"]
    assert json.loads(result["content"][0]["text"]) == expected
    assert result["_meta"][SERVER_INFO_KEY]["name"] == "semanticscholar"

    (call,) = fake_api.calls[before:]
    assert (call.method, call.path) == ("GET", "/graph/v1/paper/search")
    assert call.query["query"] == ["protein folding"]
    # The key comes from the server's environment, never from the MCP client.
    assert call.headers["x-api-key"] == FAKE_API_KEY


def test_tools_call_that_fails_upstream_is_http_200_with_is_error(server: RunningServer) -> None:
    response = rpc(server, "tools/call", get_paper_call(), request_id=7)
    assert response.status_code == 200
    message = reply(response)
    assert message["id"] == 7
    assert "error" not in message
    result = message["result"]
    assert result["isError"] is True
    assert result["resultType"] == "complete"
    assert result["content"][0]["type"] == "text"
    assert "Semantic Scholar" in result["content"][0]["text"]
    assert "structuredContent" not in result
    assert FAKE_API_KEY not in response.text


def test_tools_call_upstream_404_is_a_tool_error_carrying_the_upstream_message(
    custom_server: RunningServer,
) -> None:
    result = result_of(rpc(custom_server, "tools/call", get_paper_call("DOI:10.1000/missing")))
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "404" in text
    assert "Paper not found" in text


@pytest.mark.parametrize(
    ("arguments", "culprit"),
    [
        pytest.param({}, "query", id="missing-required-argument"),
        pytest.param({"query": "x", "limit": 1000}, "limit", id="value-out-of-range"),
        pytest.param({"query": "x", "year": "last year"}, "year", id="bad-format"),
    ],
)
def test_tools_call_with_invalid_arguments_is_a_tool_error_not_a_protocol_error(
    server: RunningServer, arguments: dict[str, Any], culprit: str
) -> None:
    # Input validation errors are tool execution errors the model can correct (spec: Tools, Error Handling).
    result = result_of(rpc(server, "tools/call", {"name": "search_papers", "arguments": arguments}))
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert text.startswith("Error executing tool search_papers: 1 validation error")
    assert f"\n{culprit}\n" in text
    # The validator's link to its own documentation is of no use to a model and is removed.
    assert "pydantic.dev" not in text
    assert "For further information" not in text
    assert "structuredContent" not in result


@pytest.mark.parametrize("era", ERAS)
def test_undeclared_argument_is_a_tool_error_that_names_the_valid_arguments(
    custom_server: RunningServer, fake_api: FakeSemanticScholar, era: str
) -> None:
    # camelCase and a made-up filter: silently dropping them would return unfiltered results.
    arguments = {"query": "x", "minCitationCount": 50, "sort": "citationCount:desc"}
    listing = result_of(exchange(era, custom_server, "tools/list"))
    (tool,) = [tool for tool in listing["tools"] if tool["name"] == "search_papers"]
    declared = sorted(tool["inputSchema"]["properties"])
    assert "min_citation_count" in declared

    before = len(fake_api.calls)
    response = exchange(
        era, custom_server, "tools/call", {"name": "search_papers", "arguments": arguments}, request_id="u-1"
    )
    # A tool result the model can act on, not a protocol error and not a transport error.
    assert response.status_code == 200
    assert reply(response)["id"] == "u-1"
    result = result_of(response)
    assert result["isError"] is True
    assert [block["type"] for block in result["content"]] == ["text"]
    assert result["content"][0]["text"] == (
        "Error executing tool search_papers: unknown argument(s) 'minCitationCount', 'sort'. "
        f"Valid arguments: {', '.join(declared)}."
    )
    assert "structuredContent" not in result
    # Refused before anything was sent to Semantic Scholar.
    assert len(fake_api.calls) == before


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("cursor", ["opaque-cursor", ""], ids=["cursor", "empty-cursor"])
def test_tools_list_with_a_cursor_is_invalid_params(server: RunningServer, era: str, cursor: str) -> None:
    # The list is a single page, so the server never issued a cursor; the specification asks for
    # -32602 on an invalid one instead of quietly serving the first page again.
    response = exchange(era, server, "tools/list", {"cursor": cursor}, request_id="page-2")
    assert response.status_code in (200, 400)
    message = reply(response)
    assert message["id"] == "page-2"
    assert "result" not in message
    assert message["error"]["code"] == INVALID_PARAMS
    assert message["error"]["message"].startswith("Invalid cursor")
    assert "inputSchema" not in response.text


@pytest.mark.parametrize("era", ERAS)
def test_tools_list_with_a_null_cursor_is_the_whole_list(server: RunningServer, era: str) -> None:
    result = result_of(exchange(era, server, "tools/list", {"cursor": None}))
    assert len(result["tools"]) == TOOL_COUNT
    assert "nextCursor" not in result


@pytest.mark.parametrize("era", ERAS)
def test_lone_surrogate_from_upstream_is_answered_and_the_server_keeps_serving(
    custom_server: RunningServer, fake_api: FakeSemanticScholar, era: str
) -> None:
    assert json.loads(LONE_SURROGATE_BODY)["title"] == "broken \ud83d emoji"  # really a lone surrogate
    before = len(fake_api.calls)
    call = get_paper_call("DOI:10.1000/lone-surrogate")
    response = exchange(era, custom_server, "tools/call", call, request_id="s-1")
    assert response.status_code == 200
    response.content.decode("utf-8")  # strict: the body on the wire is valid UTF-8
    result = result_of(response)
    assert reply(response)["id"] == "s-1"
    assert result.get("isError", False) is False
    # The unpaired half is replaced; everything around it arrives intact.
    expected = {"paperId": PAPER_ID, "title": "broken \ufffd emoji"}
    assert result["structuredContent"] == expected
    assert json.loads(result["content"][0]["text"]) == expected
    assert len(fake_api.calls) == before + 1
    # The transport survived: the same server answers the same call again, and others.
    assert result_of(exchange(era, custom_server, "tools/call", call))["structuredContent"] == expected
    assert len(result_of(exchange(era, custom_server, "tools/list"))["tools"]) == TOOL_COUNT


@pytest.mark.parametrize("era", ERAS)
def test_api_key_echoed_in_an_upstream_error_is_redacted(
    custom_server: RunningServer, fake_api: FakeSemanticScholar, era: str
) -> None:
    before = len(fake_api.calls)
    response = exchange(era, custom_server, "tools/call", get_paper_call("DOI:10.1000/echo-key"))
    result = result_of(response)
    assert result["isError"] is True
    # The fake did receive the key, and did send it back...
    assert fake_api.calls[before].headers["x-api-key"] == FAKE_API_KEY
    # ...but the MCP client sees a placeholder where it stood.
    assert "Upstream message: Key [redacted] may not use this endpoint" in result["content"][0]["text"]
    assert FAKE_API_KEY not in response.text


def test_request_ids_are_echoed_with_their_json_type(server: RunningServer) -> None:
    assert reply(rpc(server, "tools/list", request_id=42))["id"] == 42
    assert reply(rpc(server, "tools/list", request_id="42"))["id"] == "42"


def test_client_info_is_optional_in_the_request_envelope(server: RunningServer) -> None:
    body = request_body("tools/list")
    del body["params"]["_meta"][CLIENT_INFO_KEY]
    response = send(server.url, body, modern_headers("tools/list"))
    assert len(result_of(response)["tools"]) == TOOL_COUNT


# --------------------------------------------------------------------------- #
# Statelessness and sessions
# --------------------------------------------------------------------------- #


def _modern_exchanges(server: RunningServer) -> dict[str, httpx2.Response]:
    return {
        "discover": rpc(server, "server/discover"),
        "tools/list": rpc(server, "tools/list"),
        "tools/call": rpc(server, "tools/call", get_paper_call()),
        "unknown tool": rpc(server, "tools/call", {"name": "nope", "arguments": {}}),
        "unknown method": rpc(server, "no/such"),
        "header mismatch": rpc(server, "tools/list", without=["Mcp-Method"]),
        "notification": send(
            server.url,
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}},
            modern_headers("notifications/cancelled"),
        ),
    }


def test_modern_responses_never_carry_a_session_id(server: RunningServer) -> None:
    for label, response in _modern_exchanges(server).items():
        assert SESSION_HEADER not in response.headers, label


def test_client_sent_session_and_resume_headers_are_ignored_and_not_echoed(server: RunningServer) -> None:
    response = rpc(server, "tools/list", headers={"Mcp-Session-Id": "abc123", "Last-Event-ID": "7"})
    assert len(result_of(response)["tools"]) == TOOL_COUNT
    assert SESSION_HEADER not in response.headers


def test_each_request_stands_alone_on_a_new_connection(server: RunningServer) -> None:
    # No discover, no initialize, nothing shared: a tool call is valid as a connection's only request.
    close = {"Connection": "close"}
    first = rpc(server, "tools/call", get_paper_call(), headers=close)
    second = rpc(server, "tools/list", headers=close)
    third = rpc(server, "tools/call", get_paper_call(), headers=close)
    assert result_of(first)["isError"] is True
    assert len(result_of(second)["tools"]) == TOOL_COUNT
    assert result_of(third)["isError"] is True


def test_the_first_request_a_new_server_ever_sees_may_be_a_tool_call(fake_api: FakeSemanticScholar) -> None:
    with running_server(base_url=fake_api.url) as fresh:
        result = result_of(rpc(fresh, "tools/call", search_call()))
    assert result["structuredContent"]["papers"][0]["paperId"] == PAPER_ID


def test_requests_may_also_share_one_keep_alive_connection(server: RunningServer) -> None:
    with httpx2.Client(trust_env=False, timeout=TIMEOUT) as http:
        responses = [
            http.post(
                server.url,
                headers=modern_headers(method, name=(params or {}).get("name")),
                content=json.dumps(request_body(method, params, request_id=index)),
            )
            for index, (method, params) in enumerate(
                [("tools/call", get_paper_call()), ("tools/list", None), ("server/discover", None)]
            )
        ]
    assert [reply(r)["id"] for r in responses] == [0, 1, 2]
    assert all(r.status_code == 200 for r in responses)
    assert all(SESSION_HEADER not in r.headers for r in responses)


def test_concurrent_requests_are_answered_independently(server: RunningServer) -> None:
    def exchange(index: int) -> tuple[int, Any, int]:
        method = "tools/list" if index % 2 else "server/discover"
        response = rpc(server, method, request_id=f"req-{index}")
        return response.status_code, reply(response)["id"], index

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(exchange, range(16)))
    assert outcomes == [(200, f"req-{index}", index) for index in range(16)]


# --------------------------------------------------------------------------- #
# HTTP methods other than POST
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("http_method", ["GET", "DELETE"])
@pytest.mark.parametrize(
    "version", [PROTOCOL, LEGACY_PROTOCOL, None], ids=["modern", "legacy", "no-version-header"]
)
def test_get_and_delete_are_not_allowed(server: RunningServer, http_method: str, version: str | None) -> None:
    headers = {"Accept": "text/event-stream"}
    if version is not None:
        headers["MCP-Protocol-Version"] = version
    response = send(server.url, headers=headers, http_method=http_method)
    assert response.status_code == 405
    # RFC 9110: a 405 response lists the methods the resource does support.
    assert "POST" in response.headers.get("allow", "")
    assert SESSION_HEADER not in response.headers
    assert "text/event-stream" not in response.headers.get("content-type", "")


def test_delete_with_a_session_id_does_not_pretend_to_end_a_session(server: RunningServer) -> None:
    response = send(server.url, headers={"Mcp-Session-Id": "abc123"}, http_method="DELETE")
    assert response.status_code == 405


# --------------------------------------------------------------------------- #
# Request metadata headers
# --------------------------------------------------------------------------- #


def test_missing_mcp_method_header_is_a_header_mismatch(server: RunningServer) -> None:
    response = rpc(server, "tools/list", request_id=11, without=["Mcp-Method"])
    assert_rejected(response, status=400, code=HEADER_MISMATCH, request_id=11)
    assert response.headers["content-type"].startswith("application/json")


@pytest.mark.parametrize(
    "header_value",
    ["tools/call", "server/discover", "Tools/List", "tools/lists"],
    ids=["other-method", "discover", "different-case", "near-miss"],
)
def test_mcp_method_header_that_differs_from_the_body_is_a_header_mismatch(
    server: RunningServer, header_value: str
) -> None:
    response = rpc(server, "tools/list", headers={"Mcp-Method": header_value})
    assert_rejected(response, status=400, code=HEADER_MISMATCH)


def test_missing_mcp_name_header_on_tools_call_is_a_header_mismatch(server: RunningServer) -> None:
    response = rpc(server, "tools/call", get_paper_call(), request_id="c-1", without=["Mcp-Name"])
    assert_rejected(response, status=400, code=HEADER_MISMATCH, request_id="c-1")


@pytest.mark.parametrize(
    "header_value",
    ["get_author", "GET_PAPER", "get_paper2", "=?base64?!!!not-base64!!!?="],
    ids=["other-tool", "different-case", "near-miss", "malformed-base64"],
)
def test_mcp_name_header_that_differs_from_the_body_is_a_header_mismatch(
    server: RunningServer, header_value: str
) -> None:
    response = rpc(server, "tools/call", get_paper_call(), headers={"Mcp-Name": header_value})
    assert_rejected(response, status=400, code=HEADER_MISMATCH)


def test_mismatched_mcp_name_does_not_run_either_tool(
    custom_server: RunningServer, fake_api: FakeSemanticScholar
) -> None:
    before = len(fake_api.calls)
    response = rpc(custom_server, "tools/call", search_call(), headers={"Mcp-Name": "get_paper"})
    assert_rejected(response, status=400, code=HEADER_MISMATCH)
    assert len(fake_api.calls) == before


def test_base64_encoded_mcp_name_is_decoded_before_comparison(server: RunningServer) -> None:
    encoded = "=?base64?" + base64.b64encode(b"get_paper").decode("ascii") + "?="
    response = rpc(server, "tools/call", get_paper_call(), headers={"Mcp-Name": encoded})
    # Accepted and dispatched: the only failure left is the unreachable upstream.
    assert result_of(response)["isError"] is True


def test_header_names_are_matched_case_insensitively(server: RunningServer) -> None:
    headers = {
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": PROTOCOL,
        "MCP-METHOD": "tools/call",
        "mcp-NAME": "get_paper",
    }
    response = send(server.url, request_body("tools/call", get_paper_call()), headers)
    assert result_of(response)["isError"] is True


def test_protocol_version_header_that_differs_from_the_envelope_is_a_header_mismatch(
    server: RunningServer,
) -> None:
    response = rpc(server, "tools/list", headers={"MCP-Protocol-Version": "2027-01-01"})
    assert_rejected(response, status=400, code=HEADER_MISMATCH)


# --------------------------------------------------------------------------- #
# Protocol version, envelope and method errors
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("version", ["1900-01-01", "2027-01-01", "draft"])
def test_unsupported_protocol_version_is_400_listing_supported_versions(
    server: RunningServer, version: str
) -> None:
    response = send(
        server.url,
        request_body("tools/list", request_id=5, version=version),
        modern_headers("tools/list", version=version),
    )
    error = assert_rejected(response, status=400, code=UNSUPPORTED_PROTOCOL_VERSION, request_id=5)
    assert PROTOCOL in error["data"]["supported"]
    assert error["data"]["requested"] == version
    assert version not in error["data"]["supported"]


def _without_meta(body: dict[str, Any]) -> dict[str, Any]:
    del body["params"]["_meta"]
    return body


def _without_params(body: dict[str, Any]) -> dict[str, Any]:
    del body["params"]
    return body


def _with_null_meta(body: dict[str, Any]) -> dict[str, Any]:
    body["params"]["_meta"] = None
    return body


def _without_capabilities(body: dict[str, Any]) -> dict[str, Any]:
    del body["params"]["_meta"][CAPABILITIES_KEY]
    return body


def _without_protocol_version(body: dict[str, Any]) -> dict[str, Any]:
    del body["params"]["_meta"][PROTOCOL_KEY]
    return body


@pytest.mark.parametrize(
    "damage",
    [_without_meta, _without_params, _with_null_meta, _without_capabilities, _without_protocol_version],
    ids=["no-_meta", "no-params", "null-_meta", "no-clientCapabilities", "no-protocolVersion"],
)
@pytest.mark.parametrize("method", ["tools/list", "tools/call"])
def test_missing_request_envelope_is_invalid_params(server: RunningServer, damage: Any, method: str) -> None:
    params = get_paper_call() if method == "tools/call" else None
    body = damage(request_body(method, params, request_id=9))
    response = send(server.url, body, modern_headers(method, name="get_paper" if params else None))
    assert_rejected(response, status=400, code=INVALID_PARAMS, request_id=9)


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("no/such", None),
        ("prompts/list", None),
        ("resources/list", None),
        ("resources/templates/list", None),
        ("tools/unknown", None),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_unknown_method_is_404_method_not_found(
    server: RunningServer, method: str, params: dict[str, Any] | None
) -> None:
    # Prompts and resources are not offered by this tools-only server, so their methods do not exist.
    response = rpc(server, method, params, request_id=3)
    assert_rejected(response, status=404, code=METHOD_NOT_FOUND, request_id=3)
    assert response.headers["content-type"].startswith("application/json")


def test_unknown_tool_is_a_protocol_error_not_a_tool_result(server: RunningServer) -> None:
    response = rpc(server, "tools/call", {"name": "no_such_tool", "arguments": {}}, request_id=4)
    assert response.status_code in (200, 400)
    message = reply(response)
    assert message["id"] == 4
    assert "result" not in message
    assert message["error"]["code"] == INVALID_PARAMS
    assert "no_such_tool" in message["error"]["message"]


def test_unknown_tool_with_a_non_ascii_name_is_still_an_unknown_tool(server: RunningServer) -> None:
    name = "outil_inexistant_é"
    encoded = "=?base64?" + base64.b64encode(name.encode()).decode("ascii") + "?="
    response = rpc(server, "tools/call", {"name": name, "arguments": {}}, headers={"Mcp-Name": encoded})
    assert error_of(response)["code"] == INVALID_PARAMS


def test_unknown_tool_error_does_not_reflect_an_unbounded_name(server: RunningServer) -> None:
    name = "x" * 4000
    response = rpc(server, "tools/call", {"name": name, "arguments": {}})
    error = error_of(response)
    assert error["code"] == INVALID_PARAMS
    assert len(json.dumps(error)) < 1000


def test_unknown_tool_never_reaches_upstream(
    custom_server: RunningServer, fake_api: FakeSemanticScholar
) -> None:
    before = len(fake_api.calls)
    response = rpc(custom_server, "tools/call", {"name": "search_paper", "arguments": {"query": "x"}})
    assert error_of(response)["code"] == INVALID_PARAMS
    assert len(fake_api.calls) == before


def test_notification_post_is_acknowledged_with_202_and_no_body(server: RunningServer) -> None:
    body = {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}
    response = send(server.url, body, modern_headers("notifications/cancelled"))
    assert response.status_code == 202
    assert response.content == b""


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("{not json", PARSE_ERROR),
        ("", PARSE_ERROR),
        (json.dumps([request_body("tools/list")]), INVALID_REQUEST),
        (json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}}), INVALID_REQUEST),
        (json.dumps("tools/list"), INVALID_REQUEST),
    ],
    ids=["malformed-json", "empty-body", "batch-array", "posted-response", "bare-string"],
)
def test_body_that_is_not_one_json_rpc_request_is_400(server: RunningServer, raw: str, code: int) -> None:
    response = send(server.url, raw, modern_headers("tools/list"))
    assert response.status_code == 400
    assert error_of(response)["code"] == code


def test_post_without_json_content_type_is_refused(server: RunningServer) -> None:
    headers = {**modern_headers("tools/list"), "Content-Type": "text/plain"}
    response = send(server.url, request_body("tools/list"), headers)
    assert 400 <= response.status_code < 500
    assert "tools" not in response.text


def test_paths_other_than_the_endpoint_are_not_served(server: RunningServer) -> None:
    for path in ("/", "/sse", "/messages", "/mcp/extra"):
        response = send(f"{server.root}{path}", request_body("tools/list"), modern_headers("tools/list"))
        assert response.status_code == 404, path


# --------------------------------------------------------------------------- #
# Origin and Host validation (DNS-rebinding protection)
# --------------------------------------------------------------------------- #

FOREIGN_ORIGINS = [
    "https://evil.example",
    "http://evil.example",
    "http://evil.example:{port}",
    "http://127.0.0.1.evil.example:{port}",
    "http://localhost.evil.example:{port}",
    "null",
]
FOREIGN_HOSTS = ["evil.example", "evil.example:{port}", "127.0.0.1.evil.example:{port}"]


@pytest.mark.parametrize("origin", FOREIGN_ORIGINS)
def test_foreign_origin_is_forbidden(server: RunningServer, origin: str) -> None:
    response = rpc(server, "tools/list", headers={"Origin": origin.format(port=server.port)})
    assert response.status_code == 403
    assert "inputSchema" not in response.text


@pytest.mark.parametrize("method", ["server/discover", "tools/call"])
def test_foreign_origin_is_forbidden_for_every_method(server: RunningServer, method: str) -> None:
    params = get_paper_call() if method == "tools/call" else None
    response = rpc(server, method, params, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403


@pytest.mark.parametrize("version", [LEGACY_PROTOCOL, None], ids=["legacy", "no-version-header"])
def test_foreign_origin_is_forbidden_on_the_legacy_path_too(
    server: RunningServer, version: str | None
) -> None:
    response = legacy_rpc(server, "tools/list", version=version, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403
    assert "inputSchema" not in response.text


def test_foreign_origin_is_forbidden_on_get(server: RunningServer) -> None:
    response = send(server.url, headers={"Origin": "https://evil.example"}, http_method="GET")
    assert response.status_code == 403


def test_request_without_origin_is_accepted(server: RunningServer) -> None:
    response = rpc(server, "tools/list")
    assert "origin" not in {k.lower() for k in response.request.headers}
    assert len(result_of(response)["tools"]) == TOOL_COUNT


@pytest.mark.parametrize("origin", ["http://127.0.0.1:{port}", "http://localhost:{port}"])
def test_loopback_origin_is_accepted(server: RunningServer, origin: str) -> None:
    response = rpc(server, "tools/list", headers={"Origin": origin.format(port=server.port)})
    assert len(result_of(response)["tools"]) == TOOL_COUNT


@pytest.mark.parametrize("host", FOREIGN_HOSTS)
def test_foreign_host_header_is_rejected(server: RunningServer, host: str) -> None:
    response = rpc(server, "tools/list", headers={"Host": host.format(port=server.port)})
    assert 400 <= response.status_code < 500
    assert "inputSchema" not in response.text


@pytest.mark.parametrize("version", [LEGACY_PROTOCOL, None], ids=["legacy", "no-version-header"])
def test_foreign_host_header_is_rejected_on_the_legacy_path_too(
    server: RunningServer, version: str | None
) -> None:
    response = legacy_rpc(server, "tools/list", version=version, headers={"Host": "evil.example"})
    assert 400 <= response.status_code < 500
    assert "inputSchema" not in response.text


def test_dns_rebinding_request_is_rejected_before_any_tool_runs(
    custom_server: RunningServer, fake_api: FakeSemanticScholar
) -> None:
    # What a rebinding attack looks like: the attacker's name in both Host and Origin.
    attacker = f"evil.example:{custom_server.port}"
    before = len(fake_api.calls)
    response = rpc(
        custom_server, "tools/call", search_call(), headers={"Host": attacker, "Origin": f"http://{attacker}"}
    )
    assert 400 <= response.status_code < 500
    assert "structuredContent" not in response.text
    assert len(fake_api.calls) == before


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}"])
def test_loopback_host_header_is_accepted(server: RunningServer, host: str) -> None:
    response = rpc(server, "tools/list", headers={"Host": host.format(port=server.port)})
    assert len(result_of(response)["tools"]) == TOOL_COUNT


# --------------------------------------------------------------------------- #
# 2025-era clients (initialize handshake) against the stateless server
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("version_header", [LEGACY_PROTOCOL, None], ids=["with-header", "without-header"])
def test_legacy_initialize_is_still_served(server: RunningServer, version_header: str | None) -> None:
    response = legacy_rpc(server, "initialize", INITIALIZE_PARAMS, request_id=6, version=version_header)
    result = result_of(response)
    assert reply(response)["id"] == 6
    assert result["protocolVersion"] == LEGACY_PROTOCOL
    assert result["serverInfo"]["name"] == "semanticscholar"
    assert result["serverInfo"]["version"] == package_version("semanticscholar-mcp")
    assert set(result["capabilities"]) == {"tools"}


def test_legacy_initialize_does_not_hand_out_a_session_id(server: RunningServer) -> None:
    response = legacy_rpc(server, "initialize", INITIALIZE_PARAMS)
    assert response.status_code == 200
    assert SESSION_HEADER not in response.headers


def test_legacy_requests_need_no_session_and_no_prior_initialize(server: RunningServer) -> None:
    listing = legacy_rpc(server, "tools/list", request_id=2)
    assert len(result_of(listing)["tools"]) == TOOL_COUNT
    assert SESSION_HEADER not in listing.headers


def test_legacy_handshake_then_calls_work_without_any_session_header(server: RunningServer) -> None:
    assert legacy_rpc(server, "initialize", INITIALIZE_PARAMS, request_id=1).status_code == 200
    initialized = send(
        server.url,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {**BASE_HEADERS, "MCP-Protocol-Version": LEGACY_PROTOCOL},
    )
    assert initialized.status_code == 202
    listing = legacy_rpc(server, "tools/list", {}, request_id=2)
    call = legacy_rpc(server, "tools/call", get_paper_call(), request_id=3)
    assert len(result_of(listing)["tools"]) == TOOL_COUNT
    assert result_of(call)["isError"] is True
    assert reply(call)["id"] == 3
    for response in (initialized, listing, call):
        assert SESSION_HEADER not in response.headers


def test_legacy_request_with_a_stale_session_id_is_still_served(server: RunningServer) -> None:
    # Behind a load balancer any replica must be able to answer: there is no session to look up.
    response = legacy_rpc(server, "tools/list", headers={"Mcp-Session-Id": "left-over-from-elsewhere"})
    assert len(result_of(response)["tools"]) == TOOL_COUNT
    assert SESSION_HEADER not in response.headers


def test_legacy_tool_call_reaches_upstream(
    custom_server: RunningServer, fake_api: FakeSemanticScholar
) -> None:
    before = len(fake_api.calls)
    result = result_of(legacy_rpc(custom_server, "tools/call", search_call("legacy query")))
    assert result.get("isError", False) is False
    assert result["structuredContent"]["papers"][0]["paperId"] == PAPER_ID
    assert fake_api.calls[before].query["query"] == ["legacy query"]


def test_legacy_unknown_tool_is_a_protocol_error(server: RunningServer) -> None:
    response = legacy_rpc(server, "tools/call", {"name": "no_such_tool", "arguments": {}}, request_id=8)
    message = reply(response)
    assert message["id"] == 8
    assert "result" not in message
    assert message["error"]["code"] == INVALID_PARAMS


# --------------------------------------------------------------------------- #
# --path, --allowed-host, --allowed-origin
# --------------------------------------------------------------------------- #


def test_custom_path_is_honoured(custom_server: RunningServer) -> None:
    assert custom_server.url.endswith("/custom/endpoint")
    assert len(result_of(rpc(custom_server, "tools/list"))["tools"]) == TOOL_COUNT
    assert PROTOCOL in result_of(rpc(custom_server, "server/discover"))["supportedVersions"]


def test_default_path_is_not_served_when_a_custom_path_is_set(custom_server: RunningServer) -> None:
    response = send(f"{custom_server.root}/mcp", request_body("tools/list"), modern_headers("tools/list"))
    assert response.status_code == 404


def test_custom_path_rejects_get_like_the_default_one(custom_server: RunningServer) -> None:
    response = send(custom_server.url, headers={"MCP-Protocol-Version": PROTOCOL}, http_method="GET")
    assert response.status_code == 405


def test_extra_allowed_origin_is_accepted_alongside_loopback(custom_server: RunningServer) -> None:
    for origin in ("https://app.example.test", custom_server.origin):
        response = rpc(custom_server, "tools/list", headers={"Origin": origin})
        assert len(result_of(response)["tools"]) == TOOL_COUNT, origin


@pytest.mark.parametrize(
    "origin", ["https://evil.example", "http://app.example.test", "https://app.example.test.evil.example"]
)
def test_origins_outside_the_allowlist_stay_forbidden(custom_server: RunningServer, origin: str) -> None:
    response = rpc(custom_server, "tools/list", headers={"Origin": origin})
    assert response.status_code == 403


def test_extra_allowed_host_is_accepted_alongside_loopback(custom_server: RunningServer) -> None:
    for host in ("mcp.example.test", f"127.0.0.1:{custom_server.port}"):
        response = rpc(custom_server, "tools/list", headers={"Host": host})
        assert len(result_of(response)["tools"]) == TOOL_COUNT, host


@pytest.mark.parametrize("host", ["evil.example", "mcp.example.test.evil.example", "xmcp.example.test"])
def test_hosts_outside_the_allowlist_stay_rejected(custom_server: RunningServer, host: str) -> None:
    response = rpc(custom_server, "tools/list", headers={"Host": host})
    assert 400 <= response.status_code < 500
    assert "inputSchema" not in response.text


# --------------------------------------------------------------------------- #
# Process hygiene: logs, stdout, shutdown
# --------------------------------------------------------------------------- #


def test_debug_logging_never_contains_the_api_key_search_text_or_results(
    fake_api: FakeSemanticScholar,
) -> None:
    marker = "zebrafishmarker7f3a"
    before = len(fake_api.calls)
    with running_server("--log-level", "DEBUG", base_url=fake_api.url) as verbose:
        modern = rpc(verbose, "tools/call", search_call(marker))
        legacy = legacy_rpc(verbose, "tools/call", search_call(marker))
        failed = rpc(verbose, "tools/call", get_paper_call("DOI:10.1000/missing"))
        # A 2025-era response travels as an SSE stream, whose library logs every chunk it sends.
        streamed = legacy_rpc(verbose, "tools/call", get_paper_call("DOI:10.1000/result-marker"))
        echoed = rpc(verbose, "tools/call", get_paper_call("DOI:10.1000/echo-key"))
        status = verbose.stop()
        log, stdout = verbose.stderr_text(), verbose.stdout_text()

    # The requests really went upstream, with the query and the key...
    assert result_of(modern)["structuredContent"]["total"] == 1
    assert result_of(legacy)["structuredContent"]["total"] == 1
    assert result_of(failed)["isError"] is True
    assert streamed.headers["content-type"].startswith("text/event-stream")
    assert result_of(streamed)["structuredContent"]["title"] == RESULT_MARKER
    assert "[redacted]" in result_of(echoed)["content"][0]["text"]
    sent = fake_api.calls[before:]
    assert [call.query.get("query") for call in sent[:2]] == [[marker], [marker]]
    assert all(call.headers["x-api-key"] == FAKE_API_KEY for call in sent)
    # ...but none of it may appear in the log, even at the most verbose level.
    assert "Starting semanticscholar-mcp" in log
    assert FAKE_API_KEY not in log
    assert marker not in log
    assert RESULT_MARKER not in log
    assert "Traceback" not in log
    # Logging belongs on stderr; stdout stays empty.
    assert stdout == ""
    assert status in (0, -signal.SIGTERM)


def test_startup_log_line_reports_the_key_as_configured_without_printing_it() -> None:
    with running_server("--log-level", "INFO") as informative:
        rpc(informative, "server/discover")
        informative.stop()
        log = informative.stderr_text()
    (startup,) = [line for line in log.splitlines() if "Starting semanticscholar-mcp" in line]
    assert package_version("semanticscholar-mcp") in startup
    assert "streamable-http" in startup
    assert "api key configured" in startup
    # The announcement is printed as well, once, as a bare line without a log prefix.
    assert log.count("starting on") == 1
    assert informative.announcement in log
    assert FAKE_API_KEY not in log


def test_default_log_level_prints_the_announcement_and_nothing_else() -> None:
    with running_server() as quiet:
        result_of(rpc(quiet, "server/discover"))
        assert result_of(rpc(quiet, "tools/call", get_paper_call("DOI:10.1000/quiet-marker")))["isError"]
        # Requests the server refuses are the client's business, not the operator's.
        assert error_of(rpc(quiet, "tools/call", {"name": "no_such_tool", "arguments": {}}))
        assert error_of(rpc(quiet, "tools/list", {"cursor": "abc"}))
        assert result_of(rpc(quiet, "tools/call", {"name": "get_paper", "arguments": {"bogus": 1}}))[
            "isError"
        ]
        assert result_of(legacy_rpc(quiet, "tools/list"))["tools"]
        status = quiet.stop()
        log, stdout = quiet.stderr_text(), quiet.stdout_text()
    # One line saying where the server listens and that a key is set (never the key itself): no
    # request details, no access log, no shutdown chatter, no traceback.
    assert log == quiet.announcement
    assert FAKE_API_KEY not in log
    assert stdout == ""
    # SIGTERM is handled by the HTTP server: it shuts down, then the signal takes its default course.
    assert status in (0, -signal.SIGTERM)


def test_sigint_stops_the_http_server_with_status_130_and_no_traceback() -> None:
    with running_server() as running:
        result_of(rpc(running, "server/discover"))
        status = running.interrupt()
        log, stdout = running.stderr_text(), running.stdout_text()
    # 128 + SIGINT, the status a shell reports for a program stopped by Ctrl-C.
    assert status == 130
    assert "Traceback" not in log
    assert "KeyboardInterrupt" not in log
    assert log == running.announcement
    assert stdout == ""


def test_sigint_lets_a_request_in_flight_finish_before_exiting(fake_api: FakeSemanticScholar) -> None:
    before = len(fake_api.calls)
    with running_server(base_url=fake_api.url) as running, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(rpc, running, "tools/call", get_paper_call("DOI:10.1000/slow"))
        deadline = time.monotonic() + 20
        while len(fake_api.calls) == before and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(fake_api.calls) == before + 1, "the tool call never reached the fake upstream"
        status = running.interrupt()
        response = pending.result(timeout=30)
        log = running.stderr_text()
    assert result_of(response)["structuredContent"] == {"paperId": PAPER_ID, "title": "slow"}
    assert status == 130
    assert log == running.announcement


def test_wrong_shaped_upstream_data_is_a_tool_error_logged_without_its_values(
    fake_api: FakeSemanticScholar,
) -> None:
    with running_server(base_url=fake_api.url) as running:
        odd_member = rpc(running, "tools/call", get_paper_call("DOI:10.1000/odd-year"))
        odd_body = rpc(running, "tools/call", get_paper_call("DOI:10.1000/bare-list"))
        healthy = rpc(running, "tools/call", get_paper_call())
        running.stop()
        log = running.stderr_text()
    for response in (odd_member, odd_body):
        result = result_of(response)
        assert result["isError"] is True
        assert "unexpected shape" in result["content"][0]["text"]
        assert "structuredContent" not in result
        # The offending upstream text is not relayed to the client either.
        assert SHAPE_MARKER not in response.text
    assert result_of(healthy)["structuredContent"]["title"] == "T"
    # The operator is told what was wrong (at the default level): where, and which kind of problem...
    warnings = [line for line in log.splitlines() if " WARNING " in line]
    assert len(warnings) == 2, log
    assert "Unexpected Semantic Scholar response shape for Paper: year: int_parsing" in warnings[0]
    assert "list where an object was expected" in warnings[1]
    # ...but not the third-party value itself.
    assert SHAPE_MARKER not in log
    assert "Traceback" not in log


def test_port_already_in_use_exits_with_an_error_and_no_traceback() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        completed = run_until_exit("--port", str(holder.getsockname()[1]))
    assert completed.returncode > 0
    assert completed.stdout == ""
    assert "address already in use" in completed.stderr.lower()
    assert "Traceback" not in completed.stderr
    assert FAKE_API_KEY not in completed.stderr


def test_port_already_in_use_is_not_announced_as_listening() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        completed = run_until_exit("--port", str(holder.getsockname()[1]))
    assert completed.returncode > 0
    # Anything that watches stderr for this line to learn that the server is ready (a supervisor, a
    # test harness, a person) must not be told so by a process that never bound the port.
    assert "listening on" not in completed.stderr
