"""Process configuration, read once from environment variables.

Nothing here is per-connection or per-request: MCP 2026-07-28 is stateless, and
the API key is operator configuration, never a tool argument.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx2

DEFAULT_BASE_URL = "https://api.semanticscholar.org"
API_KEY_ENV = "SEMANTIC_SCHOLAR_API_KEY"
API_KEY_ENV_ALIASES = ("S2_API_KEY",)
API_KEY_URL = "https://www.semanticscholar.org/product/api#api-key"
BASE_URL_ENV = "SEMANTIC_SCHOLAR_API_BASE_URL"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ConfigError(ValueError):
    """An environment variable holds a value the server cannot use."""


def _number(env: Mapping[str, str], name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if not (minimum <= value <= maximum):  # also rejects NaN
        raise ConfigError(f"{name} must be between {minimum:g} and {maximum:g}, got {raw!r}")
    return value


def _integer(env: Mapping[str, str], name: str, default: int, *, minimum: int, maximum: int) -> int:
    value = _number(env, name, default, minimum=minimum, maximum=maximum)
    if value != int(value):
        raise ConfigError(f"{name} must be a whole number, got {env.get(name, '').strip()!r}")
    return int(value)


def _base_url(raw: str) -> str:
    url = raw.strip()
    if not url:
        return DEFAULT_BASE_URL
    problem = f"{BASE_URL_ENV} must be an http(s) URL such as {DEFAULT_BASE_URL}"
    # urlsplit silently drops tabs and newlines, so check the string that will actually be used.
    if any(c.isspace() or not c.isprintable() for c in url) or "?" in url or "#" in url:
        raise ConfigError(f"{problem}, with no whitespace, query or fragment")
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises ValueError for a non-numeric or out-of-range port
    except ValueError as exc:
        raise ConfigError(problem) from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigError(problem)
    if parts.username is not None or parts.password is not None:
        raise ConfigError(f"{BASE_URL_ENV} must not carry credentials")
    if parts.scheme == "http" and parts.hostname not in _LOOPBACK_HOSTS:
        # The API key is sent to this host, so it must not travel in clear text.
        raise ConfigError(f"{BASE_URL_ENV} must use https unless it points at localhost")
    url = url.rstrip("/")
    try:
        # The HTTP client is stricter about the host than urlsplit (IPv4 ranges, IDNA).
        httpx2.URL(f"{url}/graph/v1/paper/search")
    except httpx2.InvalidURL as exc:
        raise ConfigError(problem) from exc
    return url


@dataclass(frozen=True)
class Settings:
    """Runtime settings. `api_key` is kept out of `repr` so it cannot reach a log line."""

    api_key: str | None = field(default=None, repr=False)
    base_url: str = DEFAULT_BASE_URL
    rate_limit: float = 1.0
    """Maximum outbound requests per second, shared by every tool call. 0 disables throttling."""
    timeout: float = 30.0
    """Seconds allowed for one HTTP request to Semantic Scholar, from sending it to reading the last byte."""
    max_retries: int = 3
    """Extra attempts after a 429 or a transient 5xx/transport failure."""

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        api_key = None
        for name in (API_KEY_ENV, *API_KEY_ENV_ALIASES):
            candidate = env.get(name, "").strip()
            if candidate:
                if not candidate.isascii() or any(c.isspace() or not c.isprintable() for c in candidate):
                    raise ConfigError(f"{name} contains whitespace, non-printable or non-ASCII characters")
                api_key = candidate
                break
        return cls(
            api_key=api_key,
            base_url=_base_url(env.get(BASE_URL_ENV) or ""),
            rate_limit=_number(env, "SEMANTIC_SCHOLAR_RATE_LIMIT", 1.0, minimum=0.0, maximum=1000.0),
            timeout=_number(env, "SEMANTIC_SCHOLAR_TIMEOUT", 30.0, minimum=1.0, maximum=300.0),
            max_retries=_integer(env, "SEMANTIC_SCHOLAR_MAX_RETRIES", 3, minimum=0, maximum=10),
        )
