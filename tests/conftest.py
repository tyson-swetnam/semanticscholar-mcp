"""Shared fixtures: a fake Semantic Scholar upstream and an in-memory MCP client.

No test in the default run touches the network. `upstream` replaces the HTTP
transport with a recording fake and the clock with a virtual one, so rate
limiting and retry back-off can be asserted without real waiting.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from typing import Any

import httpx2
import pytest
from mcp import Client

from semanticscholar_mcp import server
from semanticscholar_mcp.client import SemanticScholarClient
from semanticscholar_mcp.config import Settings

Responder = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@dataclass
class Recorded:
    """One request the fake upstream received."""

    method: str
    path: str  # decoded path, e.g. /graph/v1/paper/DOI:10.1/x
    raw_path: str  # as sent on the wire, percent-encoding intact
    params: dict[str, str]
    headers: dict[str, str]
    json: Any
    at: float  # virtual time the request was sent


@dataclass
class FakeUpstream:
    """Stands in for api.semanticscholar.org.

    Queue responses with `reply(...)` (served in order, the last one repeating),
    or set `responder` for full control. Inspect `requests` afterwards.
    """

    settings: Settings = field(default_factory=lambda: Settings(api_key="test-key", rate_limit=0))
    requests: list[Recorded] = field(default_factory=list)
    sleeps: list[float] = field(default_factory=list)
    now: float = 1000.0
    responder: Responder | None = None
    _queue: list[httpx2.Response | Exception] = field(default_factory=list)

    def configure(self, **changes: Any) -> None:
        """Change settings (e.g. api_key=None, rate_limit=1.0) before the client is built."""
        self.settings = replace(self.settings, **changes)

    def reply(self, body: Any = None, *, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._queue.append(httpx2.Response(status, json=body, headers=headers))

    def reply_text(self, text: str, *, status: int = 200) -> None:
        self._queue.append(httpx2.Response(status, text=text))

    def fail(self, exc: Exception) -> None:
        self._queue.append(exc)

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        content = request.content
        self.requests.append(
            Recorded(
                method=request.method,
                path=request.url.path,
                raw_path=request.url.raw_path.decode("ascii").split("?", 1)[0],
                params=dict(request.url.params),
                headers={k.lower(): v for k, v in request.headers.items()},
                json=json.loads(content) if content else None,
                at=self.now,
            )
        )
        if self.responder is not None:
            return self.responder(request)
        if not self._queue:
            raise AssertionError(f"unexpected upstream request: {request.method} {request.url}")
        item = self._queue.pop(0) if len(self._queue) > 1 else self._queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    def build_client(self) -> SemanticScholarClient:
        return SemanticScholarClient(
            self.settings, transport=httpx2.MockTransport(self.handle), clock=self.clock, sleep=self.sleep
        )

    @property
    def last(self) -> Recorded:
        return self.requests[-1]


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> FakeUpstream:
    """A fake upstream wired into the server: tools called through `client` talk to it."""
    fake = FakeUpstream()
    monkeypatch.setattr(server, "build_client", fake.build_client)
    return fake


@pytest.fixture
async def client(upstream: FakeUpstream) -> AsyncIterator[Client]:
    """An in-memory MCP client speaking 2026-07-28 to the real server object."""
    async with Client(server.mcp) as connected:
        yield connected
