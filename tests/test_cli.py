"""Tests of the command line (`semanticscholar-mcp`, `python -m semanticscholar_mcp`).

Most tests call `server.main(argv)` in-process with `server.mcp.run` replaced by
a recorder, so no server is ever started: they check what the CLI decides to run
(transport, bind address, Host/Origin allowlists) and what it refuses to run. A
few subprocess tests check the real entry points end to end.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import tomllib
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import entry_points
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.server.transport_security import TransportSecurityMiddleware, TransportSecuritySettings
from starlette.requests import Request

from semanticscholar_mcp import __version__, server

HTTP = ("--transport", "streamable-http")
# A made-up key, used to prove the real one could never end up in output.
SECRET = "cli-test-key-93b1d0c4e7"
# Loggers main() holds at WARNING or above: they would print request URLs (search text) and tool results.
HTTP_CLIENT_LOGGERS = ("httpx2", "httpx", "httpcore2", "httpcore", "sse_starlette")
NON_LOOPBACK_HOSTS = ["0.0.0.0", "192.168.1.20", "10.0.0.5", "::", "mcp.example.com", ""]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test from an environment with no server configuration in it."""
    for name in list(os.environ):
        if name.startswith(("SEMANTIC_SCHOLAR_", "S2_")):
            monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """main() configures process-wide logging; put every level back and drop what it installed."""
    root = logging.getLogger()
    root_level, known_handlers = root.level, {id(handler) for handler in root.handlers}
    levels = {name: logging.getLogger(name).level for name in HTTP_CLIENT_LOGGERS}
    try:
        yield
    finally:
        for handler in root.handlers[:]:
            # Only what logging.basicConfig adds (a plain StreamHandler). pytest's own capture handlers
            # are subclasses that it attaches and detaches per test phase; leave those to pytest.
            if id(handler) not in known_handlers and type(handler) is logging.StreamHandler:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(root_level)
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)


@contextlib.contextmanager
def fresh_root_logger() -> Iterator[logging.Logger]:
    """Run the body with a handler-less root logger, as in a newly started process.

    pytest attaches capture handlers to the root logger for the duration of a
    test, which turns `logging.basicConfig` into a no-op; a real process starts
    with none.
    """
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    root.handlers[:] = []
    try:
        yield root
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)


class RunRecorder:
    """Stands in for `MCPServer.run`: records the call instead of serving."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, transport: str = "stdio", **kwargs: Any) -> None:
        self.calls.append({"transport": transport, **kwargs})

    @property
    def only(self) -> dict[str, Any]:
        assert len(self.calls) == 1, f"expected exactly one run() call, got {self.calls}"
        return self.calls[0]


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> RunRecorder:
    recorder = RunRecorder()
    monkeypatch.setattr(server.mcp, "run", recorder)
    return recorder


def exit_message(excinfo: pytest.ExceptionInfo[SystemExit]) -> str:
    """The text a failed start prints: SystemExit carries it as its (non-zero) exit code."""
    code = excinfo.value.code
    assert isinstance(code, str), f"expected an explanatory message, got exit code {code!r}"
    return code


def verdict(settings: TransportSecuritySettings, *, host: str, origin: str | None = None) -> int | None:
    """What the SDK's Host/Origin check does with these headers: None if admitted, else the HTTP status."""
    headers = [(b"host", host.encode()), (b"content-type", b"application/json")]
    if origin is not None:
        headers.append((b"origin", origin.encode()))
    scope = {"type": "http", "method": "POST", "path": "/mcp", "query_string": b"", "headers": headers}

    async def check() -> int | None:
        response = await TransportSecurityMiddleware(settings).validate_request(Request(scope), is_post=True)
        return None if response is None else response.status_code

    return anyio.run(check)


def security_of(call: dict[str, Any]) -> TransportSecuritySettings:
    security = call["transport_security"]
    assert isinstance(security, TransportSecuritySettings), security
    return security


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #


def test_parse_args_defaults() -> None:
    args = server._parse_args([])
    assert args.transport == "stdio"
    assert args.host == "127.0.0.1"
    assert args.port == 8000
    assert args.path == "/mcp"
    assert args.allowed_host == []
    assert args.allowed_origin == []
    assert args.log_level == "WARNING"


def test_parse_args_reads_every_option() -> None:
    args = server._parse_args(
        [
            *HTTP,
            "--host",
            "localhost",
            "--port",
            "9321",
            "--path",
            "/s2",
            "--allowed-host",
            "a.example",
            "--allowed-host",
            "b.example:8443",
            "--allowed-origin",
            "https://app.example",
            "--log-level",
            "DEBUG",
        ]
    )
    assert args.transport == "streamable-http"
    assert (args.host, args.port, args.path) == ("localhost", 9321, "/s2")
    assert isinstance(args.port, int)
    assert args.allowed_host == ["a.example", "b.example:8443"]
    assert args.allowed_origin == ["https://app.example"]
    assert args.log_level == "DEBUG"


def test_repeatable_options_do_not_leak_between_invocations() -> None:
    first = server._parse_args(["--allowed-host", "a.example", "--allowed-origin", "https://a.example"])
    second = server._parse_args([])
    assert first.allowed_host == ["a.example"]
    assert second.allowed_host == []
    assert second.allowed_origin == []


@pytest.mark.parametrize(
    "argv",
    [
        ["--transport", "sse"],
        ["--transport", "http"],
        ["--transport"],
        ["--log-level", "TRACE"],
        ["--no-such-option"],
        ["stray-positional"],
    ],
    ids=lambda argv: " ".join(argv),
)
def test_invalid_arguments_exit_with_usage_error(
    run: RunRecorder, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main(argv)
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "usage:" in captured.err
    assert captured.out == ""
    assert run.calls == []


@pytest.mark.parametrize("port", ["-1", "65536", "99999"])
def test_out_of_range_port_is_refused_before_starting(
    run: RunRecorder, capsys: pytest.CaptureFixture[str], port: str
) -> None:
    # A port outside 0-65535 can never be bound; the user should get an error message, not a server
    # start that dies with a traceback from deep inside the event loop.
    with pytest.raises(SystemExit) as excinfo:
        server.main([*HTTP, f"--port={port}"])
    # An argparse usage error, like every other bad option.
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "usage:" in captured.err
    assert "argument --port: must be between 0 and 65535" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert run.calls == []


@pytest.mark.parametrize("port", ["http", "80.5", "", "0x1F90", "80 80"], ids=lambda port: port or "empty")
def test_non_numeric_port_is_a_usage_error_naming_the_value(
    run: RunRecorder, capsys: pytest.CaptureFixture[str], port: str
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main([*HTTP, f"--port={port}"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "usage:" in captured.err
    assert f"argument --port: invalid port {port!r}" in captured.err
    assert captured.out == ""
    assert run.calls == []


@pytest.mark.parametrize("port", [0, 1, 65535])
def test_ports_at_the_edges_of_the_range_are_accepted(run: RunRecorder, port: int) -> None:
    server.main([*HTTP, "--port", str(port)])
    assert run.only["port"] == port
    assert type(run.only["port"]) is int


def test_port_is_validated_even_when_the_transport_ignores_it(run: RunRecorder) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main(["--port", "70000"])
    assert excinfo.value.code == 2
    assert run.calls == []


# --------------------------------------------------------------------------- #
# Choice of transport
# --------------------------------------------------------------------------- #


def test_default_transport_is_stdio(run: RunRecorder) -> None:
    server.main([])
    assert run.only == {"transport": "stdio"}


def test_explicit_stdio_transport(run: RunRecorder) -> None:
    server.main(["--transport", "stdio"])
    assert run.only == {"transport": "stdio"}


def test_main_without_argv_reads_the_process_arguments(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["semanticscholar-mcp", *HTTP, "--port", "8123"])
    server.main()
    assert run.only["transport"] == "streamable-http"
    assert run.only["port"] == 8123


def test_main_returns_normally_after_the_server_stops(run: RunRecorder) -> None:
    assert server.main([]) is None
    assert server.main([*HTTP]) is None
    assert [call["transport"] for call in run.calls] == ["stdio", "streamable-http"]


def test_streamable_http_defaults_are_loopback_and_stateless(run: RunRecorder) -> None:
    server.main([*HTTP])
    call = run.only
    assert call["transport"] == "streamable-http"
    assert call["host"] == "127.0.0.1"
    assert call["port"] == 8000
    assert call["streamable_http_path"] == "/mcp"
    # 2026-07-28 has no sessions: every request stands alone.
    assert call["stateless_http"] is True
    # None lets the SDK apply its loopback-only Host/Origin allowlist (exercised for real in test_http.py).
    assert call["transport_security"] is None


def test_streamable_http_passes_port_and_path_through(run: RunRecorder) -> None:
    server.main([*HTTP, "--port", "9321", "--path", "/api/mcp"])
    call = run.only
    assert call["port"] == 9321
    assert isinstance(call["port"], int)
    assert call["streamable_http_path"] == "/api/mcp"
    assert call["host"] == "127.0.0.1"
    assert call["stateless_http"] is True


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_every_loopback_host_keeps_the_default_protection(run: RunRecorder, host: str) -> None:
    server.main([*HTTP, "--host", host])
    call = run.only
    assert call["host"] == host
    assert call["stateless_http"] is True
    assert call["transport_security"] is None


def test_http_options_without_the_http_transport_are_refused(run: RunRecorder) -> None:
    # `--port 9000` alone used to start a silent stdio server with nothing listening on the port.
    with pytest.raises(SystemExit) as excinfo:
        server.main(["--port", "9000", "--path", "/x"])
    message = exit_message(excinfo)
    assert "--port" in message
    assert "--path" in message
    assert "--host" not in message
    assert "--transport streamable-http" in message
    assert run.calls == []


@pytest.mark.parametrize(
    "option",
    [
        ["--host", "127.0.0.1"],
        ["--port", "8000"],
        ["--path", "/mcp"],
        ["--allowed-host", "h"],
        ["--allowed-origin", "o"],
    ],
    ids=lambda option: option[0],
)
def test_an_http_option_given_at_its_default_value_is_still_refused_on_stdio(
    run: RunRecorder, option: list[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main(option)
    assert option[0] in exit_message(excinfo)
    assert run.calls == []


def test_stdio_without_http_options_starts(run: RunRecorder) -> None:
    server.main([])
    assert run.only == {"transport": "stdio"}


# --------------------------------------------------------------------------- #
# Binding beyond loopback
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("host", NON_LOOPBACK_HOSTS, ids=lambda host: host or "empty")
def test_non_loopback_bind_without_allowed_host_is_refused(run: RunRecorder, host: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main([*HTTP, f"--host={host}"])
    message = exit_message(excinfo)
    assert "--allowed-host" in message
    assert run.calls == []


def test_refusal_explains_the_risk_and_the_way_out(run: RunRecorder) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main([*HTTP, "--host", "0.0.0.0"])
    message = exit_message(excinfo)
    assert "0.0.0.0" in message
    # Why: nothing authenticates callers. What to do: stay on loopback or allowlist the public name.
    assert re.search(r"authenticat|anyone|expos|rebinding", message, re.IGNORECASE), message
    assert re.search(r"127\.0\.0\.1|localhost|loopback", message, re.IGNORECASE), message
    assert "--allowed-host" in message
    assert run.calls == []


@pytest.mark.parametrize("host", ["0.0.0.0", "::"])
def test_allowed_origin_alone_does_not_unlock_a_non_loopback_bind(run: RunRecorder, host: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main([*HTTP, "--host", host, "--allowed-origin", "https://app.example.com"])
    assert "--allowed-host" in exit_message(excinfo)
    assert run.calls == []


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "::"])
def test_non_loopback_bind_with_allowed_host_enables_rebinding_protection(
    run: RunRecorder, host: str
) -> None:
    server.main([*HTTP, "--host", host, "--port", "8443", "--allowed-host", "mcp.example.com"])
    call = run.only
    assert call["host"] == host
    assert call["port"] == 8443
    assert call["stateless_http"] is True
    security = security_of(call)
    assert security.enable_dns_rebinding_protection is True
    assert security.validate_host is True
    assert security.validate_origin is True
    assert security.allowed_hosts == ["mcp.example.com"]
    assert security.allowed_origins == []


def test_non_loopback_bind_passes_exactly_the_given_hosts_and_origins(run: RunRecorder) -> None:
    server.main(
        [
            *HTTP,
            "--host",
            "0.0.0.0",
            "--allowed-host",
            "mcp.example.com",
            "--allowed-host",
            "mcp.example.com:8443",
            "--allowed-origin",
            "https://app.example.com",
            "--allowed-origin",
            "https://admin.example.com",
        ]
    )
    security = security_of(run.only)
    assert security.enable_dns_rebinding_protection is True
    assert security.allowed_hosts == ["mcp.example.com", "mcp.example.com:8443"]
    assert security.allowed_origins == ["https://app.example.com", "https://admin.example.com"]


def test_non_loopback_allowlist_admits_only_the_listed_names(run: RunRecorder) -> None:
    server.main(
        [
            *HTTP,
            "--host",
            "0.0.0.0",
            "--allowed-host",
            "mcp.example.com",
            "--allowed-origin",
            "https://app.example.com",
        ]
    )
    security = security_of(run.only)
    assert verdict(security, host="mcp.example.com") is None
    assert verdict(security, host="mcp.example.com", origin="https://app.example.com") is None
    assert verdict(security, host="evil.example") is not None
    assert verdict(security, host="mcp.example.com", origin="https://evil.example") == 403
    # Exactly the operator's names: loopback is not silently added to a public bind.
    assert verdict(security, host="127.0.0.1:8000") is not None
    assert verdict(security, host="mcp.example.com", origin="http://localhost:8000") == 403


def test_non_loopback_bind_without_allowed_origin_rejects_every_browser_origin(run: RunRecorder) -> None:
    server.main([*HTTP, "--host", "0.0.0.0", "--allowed-host", "mcp.example.com"])
    security = security_of(run.only)
    assert verdict(security, host="mcp.example.com") is None
    for origin in ("https://evil.example", "https://mcp.example.com", "http://127.0.0.1:8000", "null"):
        assert verdict(security, host="mcp.example.com", origin=origin) == 403, origin


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_with_allowed_origin_keeps_loopback_and_adds_the_origin(run: RunRecorder, host: str) -> None:
    server.main([*HTTP, "--host", host, "--allowed-origin", "https://app.example.com"])
    call = run.only
    assert call["host"] == host
    assert call["stateless_http"] is True
    security = security_of(call)
    assert security.enable_dns_rebinding_protection is True
    assert "https://app.example.com" in security.allowed_origins
    for loopback_host in ("127.0.0.1:8000", "localhost:8000", "[::1]:8000"):
        assert verdict(security, host=loopback_host) is None, loopback_host
        assert verdict(security, host=loopback_host, origin="https://app.example.com") is None
    for loopback_origin in ("http://127.0.0.1:8000", "http://localhost:5173", "http://[::1]:8000"):
        assert verdict(security, host="127.0.0.1:8000", origin=loopback_origin) is None, loopback_origin
    assert verdict(security, host="127.0.0.1:8000", origin="https://evil.example") == 403
    assert verdict(security, host="127.0.0.1:8000", origin="https://app.example.com.evil.example") == 403
    assert verdict(security, host="evil.example") is not None
    assert verdict(security, host="evil.example:8000") is not None


def test_loopback_with_allowed_host_keeps_loopback_and_adds_the_host(run: RunRecorder) -> None:
    server.main([*HTTP, "--allowed-host", "mcp.internal.example"])
    security = security_of(run.only)
    assert security.enable_dns_rebinding_protection is True
    assert "mcp.internal.example" in security.allowed_hosts
    assert verdict(security, host="mcp.internal.example") is None
    assert verdict(security, host="127.0.0.1:8000") is None
    assert verdict(security, host="localhost:8000", origin="http://localhost:8000") is None
    assert verdict(security, host="evil.example") is not None
    assert verdict(security, host="127.0.0.1:8000", origin="https://evil.example") == 403


def test_loopback_with_both_allowlists(run: RunRecorder) -> None:
    server.main(
        [*HTTP, "--allowed-host", "mcp.internal.example", "--allowed-origin", "https://app.example.com"]
    )
    security = security_of(run.only)
    assert verdict(security, host="mcp.internal.example", origin="https://app.example.com") is None
    assert verdict(security, host="127.0.0.1:8000", origin="http://127.0.0.1:8000") is None
    assert verdict(security, host="mcp.internal.example", origin="https://evil.example") == 403


# --------------------------------------------------------------------------- #
# --path
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("path", ["mcp", "api/mcp", "", "mcp/"], ids=lambda path: path or "empty")
def test_path_without_leading_slash_is_rejected(run: RunRecorder, path: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main([*HTTP, f"--path={path}"])
    message = exit_message(excinfo)
    assert "--path" in message
    assert "/" in message
    assert run.calls == []


@pytest.mark.parametrize("path", ["/", "/mcp", "/a/b/c"])
def test_path_with_leading_slash_is_accepted(run: RunRecorder, path: str) -> None:
    server.main([*HTTP, "--path", path])
    assert run.only["streamable_http_path"] == path


# --------------------------------------------------------------------------- #
# Configuration errors
# --------------------------------------------------------------------------- #

BAD_ENVIRONMENTS = [
    ("SEMANTIC_SCHOLAR_RATE_LIMIT", "abc"),
    ("SEMANTIC_SCHOLAR_RATE_LIMIT", "-1"),
    ("SEMANTIC_SCHOLAR_RATE_LIMIT", "nan"),
    ("SEMANTIC_SCHOLAR_TIMEOUT", "0"),
    ("SEMANTIC_SCHOLAR_TIMEOUT", "soon"),
    ("SEMANTIC_SCHOLAR_MAX_RETRIES", "99"),
    ("SEMANTIC_SCHOLAR_MAX_RETRIES", "3.7"),
    ("SEMANTIC_SCHOLAR_API_BASE_URL", "http://api.example.com"),
    ("SEMANTIC_SCHOLAR_API_BASE_URL", "not a url"),
    # These two make the standard library's URL parser raise a bare ValueError of its own.
    ("SEMANTIC_SCHOLAR_API_BASE_URL", "https://[bad"),
    ("SEMANTIC_SCHOLAR_API_BASE_URL", "https://api.example.com:99999"),
    ("SEMANTIC_SCHOLAR_API_BASE_URL", "https://api.example.com/?debug=1"),
]


# The environment is read before the transport is chosen, so the whole list runs on the default
# transport and one case (below) proves the HTTP path refuses the same way.
@pytest.mark.parametrize(("name", "value"), BAD_ENVIRONMENTS, ids=lambda value: value)
def test_invalid_environment_exits_with_one_line_configuration_error(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as excinfo:
        server.main([])
    message = exit_message(excinfo)
    assert message.startswith("semanticscholar-mcp: configuration error:")
    assert name in message
    assert "\n" not in message
    assert "Traceback" not in message
    assert run.calls == []


def test_invalid_environment_stops_the_http_transport_before_it_announces_itself(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_BASE_URL", "https://[bad")
    with fresh_root_logger(), pytest.raises(SystemExit) as excinfo:
        server.main([*HTTP])
    message = exit_message(excinfo)
    assert message.startswith("semanticscholar-mcp: configuration error: SEMANTIC_SCHOLAR_API_BASE_URL ")
    assert "\n" not in message
    # Nothing was printed by main() itself: the exit message is the only output.
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert run.calls == []


def test_fractional_retry_count_is_reported_as_not_a_whole_number(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_MAX_RETRIES", "3.7")
    with pytest.raises(SystemExit) as excinfo:
        server.main([])
    assert exit_message(excinfo) == (
        "semanticscholar-mcp: configuration error: SEMANTIC_SCHOLAR_MAX_RETRIES must be a whole number, got '3.7'"
    )
    assert run.calls == []


def test_any_value_error_from_reading_the_environment_is_a_configuration_error(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A parser deep in the standard library may raise a plain ValueError that the settings code did
    # not anticipate; the operator must still get the one-line message, not a traceback.
    def from_env(env: Any = None) -> Any:
        raise ValueError("Invalid IPv6 URL")

    monkeypatch.setattr(server.Settings, "from_env", from_env)
    with pytest.raises(SystemExit) as excinfo:
        server.main([])
    assert exit_message(excinfo) == "semanticscholar-mcp: configuration error: Invalid IPv6 URL"
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True
    assert run.calls == []


def test_an_unexpected_error_from_reading_the_environment_is_not_disguised(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only ValueError means "bad configuration"; a programming error must stay visible as one.
    def from_env(env: Any = None) -> Any:
        raise RuntimeError("not a configuration problem")

    monkeypatch.setattr(server.Settings, "from_env", from_env)
    with pytest.raises(RuntimeError, match="not a configuration problem"):
        server.main([])
    assert run.calls == []


def test_configuration_error_hides_the_original_exception_chain(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_RATE_LIMIT", "abc")
    with pytest.raises(SystemExit) as excinfo:
        server.main([])
    # Nothing chained: if the exit is ever reported, it is reported as the one line alone.
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True
    assert run.calls == []


@pytest.mark.parametrize("name", ["SEMANTIC_SCHOLAR_API_KEY", "S2_API_KEY"])
def test_configuration_error_about_the_api_key_does_not_print_the_key(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    monkeypatch.setenv(name, f"{SECRET} with-a-space")
    with pytest.raises(SystemExit) as excinfo:
        server.main([])
    message = exit_message(excinfo)
    # The message names the variable the bad key was actually read from, alias included.
    assert message.startswith(f"semanticscholar-mcp: configuration error: {name} ")
    assert SECRET not in message
    assert "with-a-space" not in message
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    assert run.calls == []


def test_valid_environment_starts_normally(run: RunRecorder, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", SECRET)
    monkeypatch.setenv("SEMANTIC_SCHOLAR_RATE_LIMIT", "2.5")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_TIMEOUT", "10")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_MAX_RETRIES", "0")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_BASE_URL", "http://127.0.0.1:9")
    server.main([*HTTP])
    assert run.only["transport"] == "streamable-http"
    # The key is process configuration; it is never handed to the transport.
    assert SECRET not in repr(run.only)


def test_whitespace_only_key_and_base_url_count_as_unset(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "  \t ")
    monkeypatch.setenv("S2_API_KEY", " ")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_BASE_URL", " \n ")
    server.main([*HTTP])
    assert run.only["transport"] == "streamable-http"
    assert "(API key not configured)" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# --version and --help
# --------------------------------------------------------------------------- #


def test_version_prints_the_package_version(run: RunRecorder, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        server.main(["--version"])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == f"semanticscholar-mcp {package_version('semanticscholar-mcp')}\n"
    assert captured.err == ""
    assert run.calls == []


def test_version_matches_pyproject_and_the_package_attribute() -> None:
    declared = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert package_version("semanticscholar-mcp") == declared["version"]
    assert __version__ == declared["version"]


def test_version_works_even_when_the_environment_is_invalid(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_RATE_LIMIT", "abc")
    with pytest.raises(SystemExit) as excinfo:
        server.main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out
    assert run.calls == []


def test_help_documents_options_and_environment(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", SECRET)
    with pytest.raises(SystemExit) as excinfo:
        server.main(["--help"])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    for option in (
        "--transport",
        "--host",
        "--port",
        "--path",
        "--allowed-host",
        "--allowed-origin",
        "--log-level",
        "--version",
    ):
        assert option in captured.out, option
    for word in ("stdio", "streamable-http", "127.0.0.1", "/mcp"):
        assert word in captured.out, word
    for variable in (
        "SEMANTIC_SCHOLAR_API_KEY",
        "SEMANTIC_SCHOLAR_RATE_LIMIT",
        "SEMANTIC_SCHOLAR_TIMEOUT",
        "SEMANTIC_SCHOLAR_MAX_RETRIES",
    ):
        assert variable in captured.out, variable
    # --allowed-origin only stops the 403; it must not be mistaken for a CORS switch.
    assert "Does not add CORS response headers." in " ".join(captured.out.split())
    assert SECRET not in captured.out + captured.err
    assert run.calls == []


def test_console_script_is_declared_to_call_main() -> None:
    (script,) = entry_points(group="console_scripts", name="semanticscholar-mcp")
    assert script.value == "semanticscholar_mcp.server:main"
    assert script.load() is server.main


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR"])
def test_log_level_sets_the_root_level(run: RunRecorder, level: str) -> None:
    with fresh_root_logger() as root:
        server.main(["--log-level", level])
        assert root.level == getattr(logging, level)
    assert run.only == {"transport": "stdio"}


def test_default_log_level_is_warning(run: RunRecorder) -> None:
    with fresh_root_logger() as root:
        server.main([])
        assert root.level == logging.WARNING


@pytest.mark.parametrize("transport_args", [[], [*HTTP]], ids=["stdio", "streamable-http"])
def test_logging_goes_to_stderr_only(
    run: RunRecorder, capsys: pytest.CaptureFixture[str], transport_args: list[str]
) -> None:
    with fresh_root_logger() as root:
        server.main([*transport_args, "--log-level", "DEBUG"])
        assert root.handlers, "main() must install a log handler"
        for handler in root.handlers:
            assert isinstance(handler, logging.StreamHandler), handler
            assert handler.stream is sys.stderr, handler
            assert handler.stream is not sys.stdout
        logging.getLogger("semanticscholar_mcp.test").debug("probe-debug-record")
        logging.getLogger("some.other.library").warning("probe-warning-record")
        captured = capsys.readouterr()
    # On stdio, stdout carries the protocol: not one byte of logging may land there.
    assert captured.out == ""
    assert "probe-debug-record" in captured.err
    assert "probe-warning-record" in captured.err


def test_startup_line_is_logged_at_info_on_stderr(
    run: RunRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    with fresh_root_logger():
        server.main([*HTTP, "--log-level", "INFO"])
        captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = [line for line in captured.err.splitlines() if "Starting semanticscholar-mcp" in line]
    assert __version__ in line
    assert "streamable-http" in line


def test_startup_is_silent_at_the_default_level(run: RunRecorder, capsys: pytest.CaptureFixture[str]) -> None:
    with fresh_root_logger():
        server.main([])
        captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


@pytest.mark.parametrize("name", ["SEMANTIC_SCHOLAR_API_KEY", "S2_API_KEY"])
@pytest.mark.parametrize("transport_args", [[], [*HTTP]], ids=["stdio", "streamable-http"])
def test_startup_log_never_contains_the_api_key(
    run: RunRecorder,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    transport_args: list[str],
) -> None:
    monkeypatch.setenv(name, SECRET)
    with fresh_root_logger():
        server.main([*transport_args, "--log-level", "DEBUG"])
        captured = capsys.readouterr()
    assert "Starting semanticscholar-mcp" in captured.err
    assert SECRET not in captured.err
    assert SECRET not in captured.out


def test_startup_log_says_whether_a_key_is_configured(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with fresh_root_logger():
        server.main(["--log-level", "INFO"])
        without_key = capsys.readouterr().err
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", SECRET)
    with fresh_root_logger():
        server.main(["--log-level", "INFO"])
        with_key = capsys.readouterr().err
    assert "not configured" in without_key
    assert "not configured" not in with_key
    assert "configured" in with_key
    assert SECRET not in with_key


def test_startup_log_is_also_captured_without_the_key_by_caplog(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", SECRET)
    caplog.set_level(logging.DEBUG)
    server.main([*HTTP, "--log-level", "DEBUG"])
    messages = [record.getMessage() for record in caplog.records]
    assert any("Starting semanticscholar-mcp" in message for message in messages)
    for record in caplog.records:
        assert SECRET not in record.getMessage()
        assert SECRET not in repr(record.args)


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR"])
@pytest.mark.parametrize(
    "logger_name", ["httpx2", "httpcore2", "httpcore2.http11", "sse_starlette", "sse_starlette.sse"]
)
def test_http_client_loggers_stay_at_warning_or_above(run: RunRecorder, level: str, logger_name: str) -> None:
    # The HTTP client logs every request URL at INFO, and those URLs contain the user's search text;
    # the SSE layer logs every chunk it sends, which is a whole tool result, at DEBUG.
    with fresh_root_logger():
        server.main(["--log-level", level])
        noisy = logging.getLogger(logger_name)
        assert noisy.getEffectiveLevel() >= logging.WARNING
        assert noisy.getEffectiveLevel() >= getattr(logging, level)
        assert not noisy.isEnabledFor(logging.INFO)
        assert not noisy.isEnabledFor(logging.DEBUG)


def test_request_urls_logged_by_the_http_client_do_not_reach_stderr_at_debug(
    run: RunRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    with fresh_root_logger():
        server.main(["--log-level", "DEBUG"])
        url = "https://api.semanticscholar.org/graph/v1/paper/search?query=private-search-text"
        logging.getLogger("httpx2").info('HTTP Request: GET %s "HTTP/1.1 200 OK"', url)
        logging.getLogger("httpcore2.http11").debug(
            "send_request_headers.started request=<Request [GET %s]>", url
        )
        logging.getLogger("httpx2").warning("probe-http-client-warning")
        captured = capsys.readouterr()
    assert "private-search-text" not in captured.err
    assert "private-search-text" not in captured.out
    # Real problems reported by the HTTP client are still visible.
    assert "probe-http-client-warning" in captured.err


def test_http_client_loggers_are_quieted_even_when_another_handler_exists(run: RunRecorder) -> None:
    # Embedders (and pytest) may have configured logging already; the URL suppression must not depend
    # on main() being the first to touch the root logger.
    for name in HTTP_CLIENT_LOGGERS:
        logging.getLogger(name).setLevel(logging.DEBUG)
    server.main(["--log-level", "DEBUG"])
    for name in HTTP_CLIENT_LOGGERS:
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING, name


def test_tool_results_logged_by_the_sse_layer_do_not_reach_stderr_at_debug(
    run: RunRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    with fresh_root_logger():
        server.main([*HTTP, "--log-level", "DEBUG"])
        logging.getLogger("sse_starlette.sse").debug("chunk: %s", b'data: {"title":"private-result-text"}')
        logging.getLogger("sse_starlette.sse").warning("probe-sse-warning")
        captured = capsys.readouterr()
    assert "private-result-text" not in captured.err + captured.out
    assert "probe-sse-warning" in captured.err


# --------------------------------------------------------------------------- #
# The line HTTP mode prints before serving
# --------------------------------------------------------------------------- #


def announcement(host: str = "127.0.0.1", port: int = 8000, path: str = "/mcp", *, key: bool = False) -> str:
    state = "configured" if key else "not configured"
    return f"semanticscholar-mcp {__version__} starting on http://{host}:{port}{path} (API key {state})\n"


def test_http_mode_prints_one_line_saying_where_it_listens(
    run: RunRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    with fresh_root_logger():
        server.main([*HTTP, "--host", "localhost", "--port", "9321", "--path", "/s2"])
        captured = capsys.readouterr()
    # Exactly that line and nothing else at the default log level; stdout stays untouched.
    assert captured.err == announcement("localhost", 9321, "/s2")
    assert captured.out == ""
    assert run.only["port"] == 9321


def test_http_announcement_is_written_before_the_server_starts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(server.mcp, "run", lambda *args, **kwargs: seen.append(capsys.readouterr().err))
    with fresh_root_logger():
        server.main([*HTTP])
    # mcp.run() blocks for the life of the server, so the line has to be out already when it is called.
    assert seen == [announcement()]


@pytest.mark.parametrize("name", ["SEMANTIC_SCHOLAR_API_KEY", "S2_API_KEY"])
def test_http_announcement_reports_a_key_as_configured_without_printing_it(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    monkeypatch.setenv(name, SECRET)
    with fresh_root_logger():
        server.main([*HTTP])
        captured = capsys.readouterr()
    assert captured.err == announcement(key=True)
    assert SECRET not in captured.err + captured.out


def test_http_announcement_does_not_depend_on_the_log_level(
    run: RunRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    # It is written to stderr directly, not logged: --log-level ERROR must not hide it, and it carries
    # no timestamp or level prefix.
    with fresh_root_logger():
        server.main([*HTTP, "--log-level", "ERROR"])
        quiet = capsys.readouterr().err
    with fresh_root_logger():
        server.main([*HTTP, "--log-level", "INFO"])
        verbose = capsys.readouterr().err
    assert quiet == announcement()
    assert verbose.count("starting on") == 1
    assert announcement() in verbose
    assert "Starting semanticscholar-mcp" in verbose


def test_http_announcement_for_a_public_bind_names_the_bind_address(
    run: RunRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    with fresh_root_logger():
        server.main([*HTTP, "--host", "0.0.0.0", "--port", "8443", "--allowed-host", "mcp.example.com"])
        captured = capsys.readouterr()
    assert captured.err == announcement("0.0.0.0", 8443)


def test_http_announcement_brackets_an_ipv6_address(
    run: RunRecorder, capsys: pytest.CaptureFixture[str]
) -> None:
    with fresh_root_logger():
        server.main([*HTTP, "--host", "::1"])
        captured = capsys.readouterr()
    # RFC 3986: an IPv6 literal in a URL is bracketed. "http://::1:8000/mcp" is not a URL at all, so
    # the address the operator is told to use cannot be pasted into a client.
    assert "starting on http://[::1]:8000/mcp " in captured.err


class BrokenStream:
    """A stderr whose reader has gone away, as after `server 2>&1 | head -1`."""

    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self) -> None:
        raise BrokenPipeError(32, "Broken pipe")


@pytest.mark.parametrize("stderr", [None, BrokenStream()], ids=["closed", "broken-pipe"])
def test_http_mode_still_starts_when_stderr_cannot_be_written(
    run: RunRecorder, monkeypatch: pytest.MonkeyPatch, stderr: Any
) -> None:
    # sys.stderr is None when the process was started with descriptor 2 closed (some daemonisers,
    # pythonw.exe), and writing raises once whatever was reading the stream has exited. The
    # announcement is a courtesy; failing to print it must not keep the server from serving, just as
    # a log record that cannot be written does not.
    monkeypatch.setattr(sys, "stderr", stderr)
    server.main([*HTTP])
    assert run.only["transport"] == "streamable-http"


@pytest.mark.parametrize(
    "argv",
    [[*HTTP, "--host", "0.0.0.0"], [*HTTP, "--path", "mcp"], []],
    ids=["refused-bind", "refused-path", "stdio"],
)
def test_nothing_is_announced_when_no_http_server_starts(
    run: RunRecorder, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    with fresh_root_logger(), contextlib.suppress(SystemExit):
        server.main(argv)
    captured = capsys.readouterr()
    assert "starting on" not in captured.err
    assert captured.out == ""


# --------------------------------------------------------------------------- #
# Interrupts
# --------------------------------------------------------------------------- #


class HandlerProbe:
    """Stands in for `MCPServer.run`: records which SIGINT handler is installed while it "serves"."""

    def __init__(self, raises: BaseException | None = None) -> None:
        self.during: list[Any] = []
        self.raises = raises

    def __call__(self, transport: str = "stdio", **kwargs: Any) -> None:
        self.during.append(signal.getsignal(signal.SIGINT))
        if self.raises is not None:
            raise self.raises


@pytest.fixture
def sigint_handler() -> Iterator[Any]:
    """The SIGINT handler in force before the test; restored afterwards whatever the test does."""
    before = signal.getsignal(signal.SIGINT)
    try:
        yield before
    finally:
        signal.signal(signal.SIGINT, before)


def test_stdio_exits_at_once_on_sigint_and_puts_the_handler_back(
    monkeypatch: pytest.MonkeyPatch, sigint_handler: Any
) -> None:
    probe = HandlerProbe()
    monkeypatch.setattr(server.mcp, "run", probe)
    server.main([])
    (installed,) = probe.during
    assert callable(installed)
    assert installed is not sigint_handler
    # An embedder that calls main() gets its own handler back once the server has stopped.
    assert signal.getsignal(signal.SIGINT) is sigint_handler

    # The handler ends the process with the conventional status for death by SIGINT (128 + 2). It
    # cannot unwind: the SDK's stdin reader thread would keep the interpreter alive.
    exits: list[int] = []
    monkeypatch.setattr(os, "_exit", exits.append)
    installed(signal.SIGINT, None)
    assert exits == [130]


@pytest.mark.parametrize("failure", [RuntimeError("stdio broke"), KeyboardInterrupt()], ids=repr)
def test_stdio_sigint_handler_is_restored_when_the_server_fails(
    monkeypatch: pytest.MonkeyPatch, sigint_handler: Any, failure: BaseException
) -> None:
    probe = HandlerProbe(raises=failure)
    monkeypatch.setattr(server.mcp, "run", probe)
    with pytest.raises(type(failure)):
        server.main([])
    assert probe.during[0] is not sigint_handler
    assert signal.getsignal(signal.SIGINT) is sigint_handler


def test_stdio_restores_a_handler_the_caller_had_installed(
    monkeypatch: pytest.MonkeyPatch, sigint_handler: Any
) -> None:
    def embedder_handler(signum: int, frame: Any) -> None:  # never called
        raise AssertionError("unexpected SIGINT")

    signal.signal(signal.SIGINT, embedder_handler)
    probe = HandlerProbe()
    monkeypatch.setattr(server.mcp, "run", probe)
    server.main([])
    assert probe.during[0] is not embedder_handler
    assert signal.getsignal(signal.SIGINT) is embedder_handler


def test_stdio_leaves_an_ignored_sigint_ignored(monkeypatch: pytest.MonkeyPatch, sigint_handler: Any) -> None:
    # A process started with SIGINT ignored (a shell's background job, or a client that shields its
    # servers from the terminal's Ctrl-C) must keep ignoring it, as the Python runtime itself does.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    probe = HandlerProbe()
    monkeypatch.setattr(server.mcp, "run", probe)
    server.main([])
    assert probe.during == [signal.SIG_IGN]
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


def test_stdio_off_the_main_thread_starts_without_touching_signal_handlers(
    monkeypatch: pytest.MonkeyPatch, sigint_handler: Any
) -> None:
    # signal.signal() raises ValueError off the main thread; an embedder running the server on a
    # worker thread must still be able to start it.
    probe = HandlerProbe()
    monkeypatch.setattr(server.mcp, "run", probe)
    errors: list[BaseException] = []

    def target() -> None:
        try:
            server.main([])
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=target)
    worker.start()
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert errors == []
    assert probe.during == [sigint_handler]
    assert signal.getsignal(signal.SIGINT) is sigint_handler


def test_http_mode_leaves_sigint_to_the_http_server(
    monkeypatch: pytest.MonkeyPatch, sigint_handler: Any
) -> None:
    # uvicorn shuts down gracefully on SIGINT by itself; main() must not replace that with a hard exit.
    probe = HandlerProbe()
    monkeypatch.setattr(server.mcp, "run", probe)
    server.main([*HTTP])
    assert probe.during == [sigint_handler]
    assert signal.getsignal(signal.SIGINT) is sigint_handler


def test_keyboard_interrupt_in_http_mode_is_exit_status_130_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, sigint_handler: Any
) -> None:
    monkeypatch.setattr(server.mcp, "run", HandlerProbe(raises=KeyboardInterrupt()))
    try:
        with pytest.raises(SystemExit) as excinfo:
            server.main([*HTTP])
    except KeyboardInterrupt:  # must not escape: pytest would take it for the user's Ctrl-C and abort
        pytest.fail("main() let KeyboardInterrupt escape, which the interpreter reports with a traceback")
    assert excinfo.value.code == 130
    # Nothing chained: the interpreter prints no traceback for this exit.
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True


def test_other_failures_of_the_http_server_are_not_turned_into_an_interrupt(
    monkeypatch: pytest.MonkeyPatch, sigint_handler: Any
) -> None:
    monkeypatch.setattr(server.mcp, "run", HandlerProbe(raises=OSError(98, "address already in use")))
    with pytest.raises(OSError, match="address already in use"):
        server.main([*HTTP])


# --------------------------------------------------------------------------- #
# The real entry points, as subprocesses
# --------------------------------------------------------------------------- #


def child_environment(env: dict[str, str] | None = None) -> dict[str, str]:
    child_env = {k: v for k, v in os.environ.items() if not k.startswith(("SEMANTIC_SCHOLAR_", "S2_"))}
    # Nothing here should call upstream, but if it ever did it must stay on this machine.
    child_env["SEMANTIC_SCHOLAR_API_BASE_URL"] = "http://127.0.0.1:9"
    child_env["SEMANTIC_SCHOLAR_MAX_RETRIES"] = "0"
    child_env.update(env or {})
    return child_env


def run_cli(
    command: list[str], *, env: dict[str, str] | None = None, stdin: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run an entry point to completion (stdin is closed after `stdin` is written)."""
    return subprocess.run(
        command,
        env=child_environment(env),
        input=stdin,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


MODULE = [sys.executable, "-m", "semanticscholar_mcp"]
MODERN, LEGACY = "2026-07-28", "2025-11-25"
# Sending signals to a child and select() on its pipes are POSIX.
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals and select() on pipes")


class StdioServer:
    """The real server on stdio, with stdin held open until the test closes it or signals the process.

    The server stops as soon as stdin closes and abandons requests it has not answered yet, so a test
    that wants an answer has to keep stdin open while it waits, as a real client does.
    """

    def __init__(self, *args: str, env: dict[str, str] | None = None, era: str = MODERN) -> None:
        self.era = era
        self._stderr = tempfile.TemporaryFile()  # noqa: SIM115 - closed by __exit__
        self._unread = b""
        self._last_id = 0
        self.process = subprocess.Popen(
            [*MODULE, *args],
            env=child_environment(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            bufsize=0,
        )
        assert self.process.stdin is not None and self.process.stdout is not None
        self.stdin, self.stdout = self.process.stdin, self.process.stdout

    def __enter__(self) -> StdioServer:
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=10)
        for stream in (self.stdin, self.stdout, self._stderr):
            stream.close()

    def send(self, message: dict[str, Any]) -> None:
        self.stdin.write((json.dumps(message) + "\n").encode())

    def wait_for_output(self, timeout: float = 30) -> None:
        """Block until the server has written to stdout, without reading what it wrote."""
        ready, _, _ = select.select([self.stdout], [], [], timeout)
        assert ready, f"the server wrote nothing within {timeout}s"

    def read_message(self, timeout: float = 30) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while b"\n" not in self._unread:
            ready, _, _ = select.select([self.stdout], [], [], max(deadline - time.monotonic(), 0))
            assert ready, f"no message from the server within {timeout}s"
            chunk = os.read(self.stdout.fileno(), 65536)
            assert chunk, "the server closed stdout"
            self._unread += chunk
        line, _, self._unread = self._unread.partition(b"\n")
        message = json.loads(line.decode("utf-8"))  # strict: the wire must be valid UTF-8
        assert message.get("jsonrpc") == "2.0", message
        return message

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one request in this session's protocol era and return its response."""
        self._last_id += 1
        params = dict(params or {})
        if self.era == MODERN:
            params["_meta"] = {
                "io.modelcontextprotocol/protocolVersion": MODERN,
                "io.modelcontextprotocol/clientCapabilities": {},
            }
        self.send({"jsonrpc": "2.0", "id": self._last_id, "method": method, "params": params})
        while True:
            message = self.read_message()
            if message.get("id") == self._last_id:
                return message

    def open_session(self) -> None:
        """What a client does first: nothing in 2026-07-28, the initialize handshake before it."""
        if self.era == MODERN:
            return
        response = self.request(
            "initialize",
            {
                "protocolVersion": LEGACY,
                "capabilities": {},
                "clientInfo": {"name": "pytest-stdio", "version": "0"},
            },
        )
        assert response["result"]["protocolVersion"] == LEGACY
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def finish(self, timeout: float = 15) -> tuple[int, str, str]:
        """Wait for the process to end by itself: (exit status, stdout not yet read, all of stderr)."""
        try:
            status = self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise AssertionError(f"the server was still running after {timeout}s") from None
        rest = self._unread + self.stdout.read()
        self._stderr.seek(0)
        return status, rest.decode("utf-8"), self._stderr.read().decode("utf-8", errors="replace")


def console_script() -> str:
    script = shutil.which("semanticscholar-mcp", path=sysconfig.get_path("scripts"))
    assert script is not None, (
        "the semanticscholar-mcp console script is not installed next to the interpreter"
    )
    return script


def test_python_dash_m_help() -> None:
    completed = run_cli([*MODULE, "--help"])
    assert completed.returncode == 0
    assert completed.stderr == ""
    assert completed.stdout.startswith("usage: semanticscholar-mcp")
    for expected in ("--transport", "streamable-http", "--allowed-host", "SEMANTIC_SCHOLAR_API_KEY"):
        assert expected in completed.stdout, expected


def test_console_script_version() -> None:
    completed = run_cli([console_script(), "--version"])
    assert completed.returncode == 0
    assert completed.stdout == f"semanticscholar-mcp {package_version('semanticscholar-mcp')}\n"
    assert completed.stderr == ""


def test_console_script_and_module_print_the_same_help() -> None:
    assert run_cli([console_script(), "--help"]).stdout == run_cli([*MODULE, "--help"]).stdout


@pytest.mark.parametrize(
    ("transport_args", "name", "value"),
    [
        ([], "SEMANTIC_SCHOLAR_RATE_LIMIT", "abc"),
        ([*HTTP, "--port", "0"], "SEMANTIC_SCHOLAR_RATE_LIMIT", "abc"),
        # Malformed enough that the standard library's URL parser raises on its own.
        ([], "SEMANTIC_SCHOLAR_API_BASE_URL", "https://[bad"),
        ([*HTTP, "--port", "0"], "SEMANTIC_SCHOLAR_API_BASE_URL", "https://[bad"),
    ],
    ids=["stdio-rate-limit", "http-rate-limit", "stdio-malformed-url", "http-malformed-url"],
)
def test_invalid_environment_in_a_real_process_is_one_clean_line(
    transport_args: list[str], name: str, value: str
) -> None:
    completed = run_cli([*MODULE, *transport_args], env={name: value})
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "Traceback" not in completed.stderr
    lines = completed.stderr.splitlines()
    assert len(lines) == 1, completed.stderr
    assert lines[0].startswith(f"semanticscholar-mcp: configuration error: {name} ")


@pytest.mark.parametrize("port", ["65536", "-1", "http"])
def test_bad_port_in_a_real_process_is_a_usage_error(port: str) -> None:
    completed = run_cli([*MODULE, *HTTP, f"--port={port}"])
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert completed.stderr.startswith("usage: semanticscholar-mcp")
    assert "argument --port:" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert "starting on" not in completed.stderr


def test_non_loopback_bind_in_a_real_process_exits_without_listening() -> None:
    completed = run_cli([*MODULE, *HTTP, "--host", "0.0.0.0", "--port", "0"])
    assert completed.returncode not in (0, None)
    assert completed.stdout == ""
    assert "Traceback" not in completed.stderr
    assert "0.0.0.0" in completed.stderr
    assert "--allowed-host" in completed.stderr
    assert "starting on" not in completed.stderr


def test_bad_path_in_a_real_process_exits_cleanly() -> None:
    completed = run_cli([*MODULE, *HTTP, "--path", "mcp", "--port", "0"])
    assert completed.returncode not in (0, None)
    assert completed.stdout == ""
    assert "Traceback" not in completed.stderr
    assert "--path" in completed.stderr
    assert "starting on" not in completed.stderr


def test_stdio_process_exits_when_stdin_closes_and_logs_only_to_stderr() -> None:
    completed = run_cli([*MODULE, "--log-level", "DEBUG"], env={"SEMANTIC_SCHOLAR_API_KEY": SECRET})
    assert completed.returncode == 0
    # No request was sent, so nothing at all may appear on the protocol channel.
    assert completed.stdout == ""
    assert "Starting semanticscholar-mcp" in completed.stderr
    assert "transport=stdio" in completed.stderr
    assert SECRET not in completed.stderr
    assert "Traceback" not in completed.stderr


def test_stdio_stdout_carries_only_json_rpc_even_at_debug_log_level() -> None:
    request = {
        "jsonrpc": "2.0",
        "id": "d-1",
        "method": "server/discover",
        "params": {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {},
            }
        },
    }
    completed = run_cli(
        [*MODULE, "--log-level", "DEBUG"],
        env={"SEMANTIC_SCHOLAR_API_KEY": SECRET},
        stdin=json.dumps(request) + "\n",
    )
    assert completed.returncode == 0
    lines = completed.stdout.splitlines()
    assert lines, "the discover request was not answered"
    messages = [json.loads(line) for line in lines]  # every stdout line must be a JSON-RPC message
    assert all(message.get("jsonrpc") == "2.0" for message in messages)
    (response,) = [message for message in messages if message.get("id") == "d-1"]
    assert "2026-07-28" in response["result"]["supportedVersions"]
    assert completed.stderr.strip(), "DEBUG logging should produce output on stderr"
    assert SECRET not in completed.stdout + completed.stderr


def test_stdio_process_prints_nothing_on_stderr_at_the_default_log_level() -> None:
    # A stdio client usually shows the server's stderr to the user (or treats output there as a sign
    # of trouble), so ordinary traffic, failed tool calls and refused requests alike must leave it empty.
    with StdioServer(env={"SEMANTIC_SCHOLAR_API_KEY": SECRET}) as stdio:
        discovered = stdio.request("server/discover")
        failed = stdio.request("tools/call", {"name": "get_paper", "arguments": {"paper_id": "DOI:10.1/x"}})
        refused = stdio.request(
            "tools/call", {"name": "get_paper", "arguments": {"paper_id": "DOI:10.1/x", "bogus": 1}}
        )
        bad_cursor = stdio.request("tools/list", {"cursor": "abc"})
        stdio.stdin.close()
        status, unread, stderr = stdio.finish()
    assert MODERN in discovered["result"]["supportedVersions"]
    assert failed["result"]["isError"] is True
    assert "unknown argument(s) 'bogus'" in refused["result"]["content"][0]["text"]
    assert bad_cursor["error"]["code"] == -32602
    assert status == 0
    assert unread == ""
    assert stderr == ""


@posix_only
def test_sigint_on_stdio_exits_at_once_with_status_130_while_stdin_stays_open() -> None:
    # The SDK reads stdin on a thread that an interrupt cannot unblock: without the handler, Ctrl-C
    # leaves the process hanging until the client closes the pipe.
    with StdioServer() as stdio:
        assert "result" in stdio.request("server/discover")  # the server is up and serving
        started = time.monotonic()
        stdio.process.send_signal(signal.SIGINT)
        status, unread, stderr = stdio.finish(timeout=10)
        elapsed = time.monotonic() - started
    assert status == 130
    assert elapsed < 5
    assert unread == ""
    # No KeyboardInterrupt traceback, and nothing else either.
    assert stderr == ""


@posix_only
def test_sigint_on_stdio_exits_at_once_even_with_a_tool_call_in_flight() -> None:
    # An "upstream" that accepts the connection and never answers: the call hangs until its timeout.
    with socket_listening() as listener:
        base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        with StdioServer(env={"SEMANTIC_SCHOLAR_API_BASE_URL": base_url}) as stdio:
            stdio.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "get_paper",
                        "arguments": {"paper_id": "DOI:10.1/x"},
                        "_meta": {
                            "io.modelcontextprotocol/protocolVersion": MODERN,
                            "io.modelcontextprotocol/clientCapabilities": {},
                        },
                    },
                }
            )
            connection, _ = listener.accept()  # the tool call has reached "Semantic Scholar"
            with connection:
                started = time.monotonic()
                stdio.process.send_signal(signal.SIGINT)
                status, unread, stderr = stdio.finish(timeout=10)
                elapsed = time.monotonic() - started
    assert status == 130
    assert elapsed < 5
    assert unread == ""
    assert stderr == ""


@posix_only
def test_sigint_on_stdio_does_not_lose_a_response_that_was_already_written() -> None:
    # The handler leaves through os._exit(), which skips Python's buffer flushing. The transport
    # flushes after every message, so whatever was written before the signal is in the pipe already.
    with StdioServer() as stdio:
        stdio.send(
            {
                "jsonrpc": "2.0",
                "id": "written-before-sigint",
                "method": "server/discover",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": MODERN,
                        "io.modelcontextprotocol/clientCapabilities": {},
                    }
                },
            }
        )
        stdio.wait_for_output()  # written by the server, deliberately not read yet
        stdio.process.send_signal(signal.SIGINT)
        status, unread, stderr = stdio.finish(timeout=10)
    assert status == 130
    assert stderr == ""
    assert unread.endswith("\n")
    (line,) = unread.splitlines()
    response = json.loads(line)
    assert response["id"] == "written-before-sigint"
    assert MODERN in response["result"]["supportedVersions"]


@posix_only
def test_sigterm_on_stdio_is_left_to_the_operating_system() -> None:
    # Only SIGINT is intercepted. SIGTERM keeps its default action: the process dies by the signal,
    # immediately, with no Python traceback.
    with StdioServer() as stdio:
        assert "result" in stdio.request("server/discover")
        stdio.process.send_signal(signal.SIGTERM)
        status, unread, stderr = stdio.finish(timeout=10)
    assert status == -signal.SIGTERM
    assert unread == ""
    assert stderr == ""


@contextlib.contextmanager
def socket_listening() -> Iterator[socket.socket]:
    """A loopback TCP socket that accepts connections and never answers them."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        listener.settimeout(30)
        yield listener


@contextlib.contextmanager
def upstream_answering(body: bytes) -> Iterator[str]:
    """A loopback stand-in for Semantic Scholar that answers every request with `body`; yields its URL."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("era", [MODERN, LEGACY])
def test_lone_surrogate_from_upstream_is_answered_on_stdio_and_the_server_keeps_serving(era: str) -> None:
    # JSON may escape half of a surrogate pair ("\ud83d" with no partner). Python decodes that to a
    # string UTF-8 cannot encode, which used to kill the stdio writer: the call was never answered
    # and neither was anything after it.
    body = b'{"paperId": "' + b"a" * 40 + b'", "title": "broken \\ud83d emoji"}'
    assert json.loads(body)["title"] == "broken \ud83d emoji"  # the fake really sends a lone surrogate
    call = {"name": "get_paper", "arguments": {"paper_id": "DOI:10.1000/x"}}
    with (
        upstream_answering(body) as base_url,
        StdioServer(
            env={"SEMANTIC_SCHOLAR_API_BASE_URL": base_url, "SEMANTIC_SCHOLAR_RATE_LIMIT": "0"}, era=era
        ) as stdio,
    ):
        stdio.open_session()
        first = stdio.request("tools/call", call)
        second = stdio.request("tools/call", call)
        listing = stdio.request("tools/list")
        stdio.stdin.close()
        status, unread, stderr = stdio.finish()
    expected = {"paperId": "a" * 40, "title": "broken \ufffd emoji"}
    for response in (first, second):
        result = response["result"]
        assert result.get("isError", False) is False
        assert result["structuredContent"] == expected
        assert json.loads(result["content"][0]["text"]) == expected
    assert len(listing["result"]["tools"]) == 17
    assert status == 0
    assert unread == ""
    assert stderr == ""
