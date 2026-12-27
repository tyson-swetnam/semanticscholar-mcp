"""Thin async client for the Semantic Scholar REST APIs.

One `httpx2.AsyncClient` is shared by every tool call. All outbound requests
pass through a single process-wide rate limiter, because the MCP SDK runs tool
calls concurrently while a Semantic Scholar API key is limited to (by default)
one request per second across all endpoints.

Failures are raised as `SemanticScholarError`, a `ToolError`, so the MCP client
receives an `isError: true` tool result whose text the model can act on.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal

import anyio
import httpx2
from mcp.server.mcpserver.exceptions import ToolError

from semanticscholar_mcp import __version__
from semanticscholar_mcp.config import API_KEY_ENV, API_KEY_URL, Settings

logger = logging.getLogger(__name__)

Api = Literal["graph", "recommendations", "datasets"]

_API_PREFIX: dict[str, str] = {
    "graph": "/graph/v1",
    "recommendations": "/recommendations/v1",
    "datasets": "/datasets/v1",
}

# Statuses worth another attempt: rate limiting and transient gateway failures.
_RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
_MAX_BACKOFF_SECONDS = 8.0
_MAX_UPSTREAM_MESSAGE = 300
# Largest decoded response body accepted. Real responses are far smaller (the API caps a page
# at 10 MB); the bound keeps a broken or hostile upstream from exhausting memory.
_MAX_BODY_BYTES = 32 * 1024 * 1024
# Real responses nest a handful of levels; pydantic refuses to serialise more than about 255.
_MAX_JSON_DEPTH = 128

ErrorKind = Literal[
    "api_key_required",
    "api_key_rejected",
    "bad_request",
    "not_found",
    "rate_limited",
    "timeout",
    "network",
    "upstream",
]


class SemanticScholarError(ToolError):
    """An anticipated failure talking to Semantic Scholar.

    Subclasses `ToolError`, so raising it from a tool produces an `isError: true`
    result carrying this message instead of an opaque crash.
    """

    def __init__(self, message: str, *, kind: ErrorKind, status: int | None = None) -> None:
        super().__init__(message)
        self.kind: ErrorKind = kind
        self.status = status


class RateLimiter:
    """Releases callers at least `1 / rate` seconds apart, in arrival order.

    Waiters queue on a lock, and a slot is consumed only at the moment a caller
    is released. A call cancelled while it waits therefore gives nothing away,
    and `defer()` holds back calls that are already queued.
    """

    def __init__(
        self,
        rate: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    ) -> None:
        self._interval = 1.0 / rate if rate > 0 else 0.0
        self._clock = clock
        self._sleep = sleep
        self._next_free = 0.0
        self._lock = anyio.Lock()

    async def acquire(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            # A loop, because defer() may move the next free time while this caller sleeps.
            while (delay := self._next_free - self._clock()) > 0:
                await self._sleep(delay)
            self._next_free = self._clock() + self._interval

    def defer(self, seconds: float) -> None:
        """Keep every caller back for at least `seconds` from now (used after a 429)."""
        if self._interval > 0:
            self._next_free = max(self._next_free, self._clock() + seconds)


def _scrub(value: Any, depth: int = 0) -> Any:
    """Make decoded JSON safe to send on: Python's parser accepts three things a client cannot.

    - A lone UTF-16 surrogate escape (`"\\ud83d"`), which UTF-8 cannot encode; it
      becomes U+FFFD.
    - `NaN`, `Infinity` and numbers too large for a float, which are not JSON; they
      become null.
    - Nesting deeper than the result can be serialised; that raises `ValueError`,
      which the caller reports as an invalid response.
    """
    if isinstance(value, str):
        if value.isascii():
            return value
        return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, dict)):
        if depth >= _MAX_JSON_DEPTH:
            raise ValueError("JSON nested too deeply")
        if isinstance(value, list):
            return [_scrub(item, depth + 1) for item in value]
        return {_scrub(key): _scrub(item, depth + 1) for key, item in value.items()}
    return value


class SemanticScholarClient:
    """Rate-limited, retrying JSON client for the Graph, Recommendations and Datasets APIs."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
    ) -> None:
        self._settings = settings
        self._sleep = sleep
        self._limiter = RateLimiter(settings.rate_limit, clock=clock, sleep=sleep)
        headers = {"Accept": "application/json", "User-Agent": f"semanticscholar-mcp/{__version__}"}
        if settings.api_key:
            headers["x-api-key"] = settings.api_key
        self._http = httpx2.AsyncClient(
            headers=headers,
            timeout=httpx2.Timeout(settings.timeout),
            # Never follow redirects: the API key header must not travel to another host.
            follow_redirects=False,
            # Ignore HTTP(S)_PROXY and ~/.netrc so the key only goes where base_url says.
            trust_env=False,
            transport=transport,
        )

    @property
    def has_api_key(self) -> bool:
        return bool(self._settings.api_key)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def get(
        self, api: Api, path: str, *, params: Mapping[str, Any] | None = None, requires_key: bool = False
    ) -> Any:
        return await self.request("GET", api, path, params=params, requires_key=requires_key)

    async def post(
        self, api: Api, path: str, *, params: Mapping[str, Any] | None = None, json_body: Any
    ) -> Any:
        return await self.request("POST", api, path, params=params, json_body=json_body)

    async def request(
        self,
        method: str,
        api: Api,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        requires_key: bool = False,
    ) -> Any:
        """Send one logical request (with retries) and return the decoded JSON body.

        `path` must already be percent-encoded by the caller; `params` are encoded here.
        """
        if requires_key and not self.has_api_key:
            raise SemanticScholarError(
                f"This operation requires a Semantic Scholar API key, and none is configured. "
                f"Ask the operator of this server to set the {API_KEY_ENV} environment variable "
                f"(request a key at {API_KEY_URL}).",
                kind="api_key_required",
            )
        url = f"{self._settings.base_url}{_API_PREFIX[api]}{path}"
        query = {k: v for k, v in (params or {}).items() if v is not None}
        attempts = self._settings.max_retries + 1
        for attempt in range(attempts):
            last = attempt + 1 >= attempts
            await self._limiter.acquire()
            try:
                # httpx2's timeout restarts with every chunk received; this bounds the whole exchange.
                with anyio.fail_after(self._settings.timeout):
                    status, headers, body = await self._send(method, url, query, json_body)
            except (httpx2.TimeoutException, TimeoutError) as exc:
                raise SemanticScholarError(
                    f"Semantic Scholar did not answer within {self._settings.timeout:g} seconds. Try again later.",
                    kind="timeout",
                ) from exc
            except httpx2.InvalidURL as exc:
                raise SemanticScholarError(
                    "The request is too long or malformed to send. Pass fewer or shorter values.",
                    kind="bad_request",
                ) from exc
            except httpx2.TransportError as exc:
                if last:
                    raise SemanticScholarError(
                        "Could not reach the Semantic Scholar API (network error). Try again later.",
                        kind="network",
                    ) from exc
                await self._back_off(attempt, None, reason=type(exc).__name__)
                continue
            except httpx2.HTTPError as exc:  # e.g. a corrupt compressed body
                raise SemanticScholarError(
                    "Semantic Scholar returned a response that could not be read. Try again later.",
                    kind="upstream",
                ) from exc
            if status in _RETRYABLE_STATUS:
                if not last:
                    await self._back_off(attempt, headers, reason=f"HTTP {status}")
                    continue
                # No attempt is left for this call, but the calls queued behind it must still wait.
                self._limiter.defer(self._delay(attempt, headers))
            return self._decode(status, body)
        raise AssertionError("unreachable: the loop returns or raises on its last attempt")

    async def _send(
        self, method: str, url: str, query: Mapping[str, Any], json_body: Any
    ) -> tuple[int, httpx2.Headers, bytes]:
        """Send the request and read the (decompressed) body, refusing one that is implausibly large."""
        async with self._http.stream(method, url, params=query, json=json_body) as response:
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > _MAX_BODY_BYTES:
                    raise SemanticScholarError(
                        "Semantic Scholar returned an unexpectedly large response. "
                        "Request fewer fields or a smaller limit.",
                        kind="upstream",
                        status=response.status_code,
                    )
            return response.status_code, response.headers, bytes(body)

    @staticmethod
    def _delay(attempt: int, headers: httpx2.Headers | None) -> float:
        """Seconds to stay away after a failed attempt: exponential, or Retry-After, capped."""
        delay = min(2.0**attempt, _MAX_BACKOFF_SECONDS)
        if headers is not None:
            retry_after = headers.get("retry-after", "")
            if retry_after.isascii() and retry_after.isdigit():
                delay = min(max(delay, float(retry_after)), _MAX_BACKOFF_SECONDS)
        return delay

    async def _back_off(self, attempt: int, headers: httpx2.Headers | None, *, reason: str) -> None:
        delay = self._delay(attempt, headers)
        # Path and query are deliberately not logged: they contain the user's search text.
        logger.info("Semantic Scholar request failed (%s); retrying in %.1fs", reason, delay)
        self._limiter.defer(delay)
        await self._sleep(delay)

    def _upstream_message(self, body: bytes) -> str:
        """The `error`/`message` text of a Semantic Scholar error body, made safe to show."""
        try:
            parsed = json.loads(body)
        except (ValueError, RecursionError):
            return ""
        if not isinstance(parsed, dict):
            return ""
        for key in ("error", "message"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                text = _scrub(value)
                if self._settings.api_key:
                    # Defence in depth: never relay the key, even if upstream echoes it.
                    text = text.replace(self._settings.api_key, "[redacted]")
                flat = " ".join("".join(c if c.isprintable() else " " for c in text).split())
                return flat if len(flat) <= _MAX_UPSTREAM_MESSAGE else flat[: _MAX_UPSTREAM_MESSAGE - 1] + "…"
        return ""

    def _decode(self, status: int, body: bytes) -> Any:
        if 200 <= status < 300:
            try:
                return _scrub(json.loads(body))
            except (ValueError, RecursionError) as exc:
                raise SemanticScholarError(
                    "Semantic Scholar returned a response that is not valid JSON.",
                    kind="upstream",
                    status=status,
                ) from exc
        detail = self._upstream_message(body)
        suffix = f" Upstream message: {detail}" if detail else ""
        if status == 400:
            raise SemanticScholarError(
                f"Semantic Scholar rejected the request parameters (HTTP 400).{suffix}",
                kind="bad_request",
                status=status,
            )
        if status in (401, 403):
            if self.has_api_key:
                message = (
                    f"Semantic Scholar rejected the configured API key (HTTP {status}). "
                    f"Ask the operator of this server to check the {API_KEY_ENV} environment variable."
                )
                kind: ErrorKind = "api_key_rejected"
            else:
                message = (
                    f"Semantic Scholar requires an API key for this operation (HTTP {status}), and none is "
                    f"configured. Ask the operator of this server to set {API_KEY_ENV} "
                    f"(request a key at {API_KEY_URL})."
                )
                kind = "api_key_required"
            raise SemanticScholarError(message, kind=kind, status=status)
        if status == 404:
            raise SemanticScholarError(
                f"Not found on Semantic Scholar (HTTP 404).{suffix}", kind="not_found", status=status
            )
        if status == 429:
            if self.has_api_key:
                hint = "The API key's rate limit was exceeded even after retries. Wait a few seconds and try again."
            else:
                hint = (
                    "No API key is configured, so requests share Semantic Scholar's public rate-limit pool, "
                    f"which is often exhausted. Try again later, or ask the operator to set {API_KEY_ENV} "
                    f"(request a key at {API_KEY_URL})."
                )
            raise SemanticScholarError(
                f"Semantic Scholar rate limit exceeded (HTTP 429). {hint}", kind="rate_limited", status=status
            )
        raise SemanticScholarError(
            f"Semantic Scholar returned an error (HTTP {status}). Try again later.{suffix}",
            kind="upstream",
            status=status,
        )
