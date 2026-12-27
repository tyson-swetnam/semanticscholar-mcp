"""Settings.from_env: every environment variable, its defaults and what is refused.

All tests pass an explicit mapping, so the real environment (and any real API
key in it) never takes part. The key values used here are made up.
"""

from __future__ import annotations

import dataclasses
import math

import httpx2
import pytest

from semanticscholar_mcp.config import DEFAULT_BASE_URL, ConfigError, Settings

KEY_VAR = "SEMANTIC_SCHOLAR_API_KEY"
ALIAS_VAR = "S2_API_KEY"
URL_VAR = "SEMANTIC_SCHOLAR_API_BASE_URL"
RATE_VAR = "SEMANTIC_SCHOLAR_RATE_LIMIT"
TIMEOUT_VAR = "SEMANTIC_SCHOLAR_TIMEOUT"
RETRIES_VAR = "SEMANTIC_SCHOLAR_MAX_RETRIES"
ALL_VARS = (KEY_VAR, ALIAS_VAR, URL_VAR, RATE_VAR, TIMEOUT_VAR, RETRIES_VAR)

SECRET = "s3cr3tKeyValue0123456789abcdefXYZ"  # distinctive, so a leak is easy to spot


# --------------------------------------------------------------------------- #
# Defaults and where the values come from
# --------------------------------------------------------------------------- #


def test_defaults_with_an_empty_environment():
    settings = Settings.from_env({})
    assert settings.api_key is None
    assert settings.base_url == "https://api.semanticscholar.org"
    assert settings.rate_limit == 1.0
    assert settings.timeout == 30.0
    assert settings.max_retries == 3


def test_default_base_url_constant_is_the_public_api():
    assert DEFAULT_BASE_URL == "https://api.semanticscholar.org"


def test_from_env_defaults_match_a_bare_settings_object():
    assert Settings.from_env({}) == Settings()


def test_value_types():
    settings = Settings.from_env({RATE_VAR: "2", TIMEOUT_VAR: "10", RETRIES_VAR: "4"})
    assert type(settings.rate_limit) is float
    assert type(settings.timeout) is float
    assert type(settings.max_retries) is int


def test_explicit_mapping_ignores_the_process_environment(monkeypatch):
    monkeypatch.setenv(KEY_VAR, "from-process-env")
    monkeypatch.setenv(ALIAS_VAR, "alias-from-process-env")
    monkeypatch.setenv(RATE_VAR, "7")
    monkeypatch.setenv(URL_VAR, "https://elsewhere.example")
    settings = Settings.from_env({})
    assert settings.api_key is None
    assert settings.rate_limit == 1.0
    assert settings.base_url == DEFAULT_BASE_URL


def test_no_argument_reads_the_process_environment(monkeypatch):
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(KEY_VAR, "from-process-env")
    monkeypatch.setenv(RATE_VAR, "5")
    monkeypatch.setenv(TIMEOUT_VAR, "12.5")
    monkeypatch.setenv(RETRIES_VAR, "1")
    monkeypatch.setenv(URL_VAR, "http://localhost:9999/")
    settings = Settings.from_env()
    assert settings.api_key == "from-process-env"
    assert settings.rate_limit == 5.0
    assert settings.timeout == 12.5
    assert settings.max_retries == 1
    assert settings.base_url == "http://localhost:9999"


def test_no_argument_with_nothing_set_gives_defaults(monkeypatch):
    for name in ALL_VARS:
        monkeypatch.delenv(name, raising=False)
    assert Settings.from_env() == Settings()


def test_from_env_does_not_modify_the_mapping():
    env = {KEY_VAR: "  abc  ", URL_VAR: "https://example.org/", RATE_VAR: " 2 "}
    before = dict(env)
    Settings.from_env(env)
    assert env == before


def test_unrelated_variables_are_ignored():
    settings = Settings.from_env({"SEMANTIC_SCHOLAR_KEY": "x", "API_KEY": "y", "HTTPS_PROXY": "http://p:1"})
    assert settings == Settings()


def test_variable_names_are_case_sensitive():
    assert Settings.from_env({KEY_VAR.lower(): "abc"}).api_key is None


def test_settings_are_immutable():
    settings = Settings.from_env({KEY_VAR: "abc"})
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.api_key = "other"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.base_url = "https://evil.example"  # type: ignore[misc]


def test_config_error_is_a_value_error():
    assert issubclass(ConfigError, ValueError)


# --------------------------------------------------------------------------- #
# API key
# --------------------------------------------------------------------------- #


def test_primary_key_variable_is_used():
    assert Settings.from_env({KEY_VAR: "primary"}).api_key == "primary"


def test_alias_is_used_when_primary_is_unset():
    assert Settings.from_env({ALIAS_VAR: "alias"}).api_key == "alias"


def test_primary_wins_over_alias():
    assert Settings.from_env({KEY_VAR: "primary", ALIAS_VAR: "alias"}).api_key == "primary"


def test_primary_wins_over_alias_regardless_of_mapping_order():
    assert Settings.from_env({ALIAS_VAR: "alias", KEY_VAR: "primary"}).api_key == "primary"


@pytest.mark.parametrize("blank", ["", " ", "   ", "\t", "\n", " \t\r\n ", "\u00a0"])
def test_blank_key_is_treated_as_absent(blank):
    assert Settings.from_env({KEY_VAR: blank}).api_key is None
    assert Settings.from_env({ALIAS_VAR: blank}).api_key is None
    assert Settings.from_env({KEY_VAR: blank, ALIAS_VAR: blank}).api_key is None


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_primary_falls_back_to_alias(blank):
    assert Settings.from_env({KEY_VAR: blank, ALIAS_VAR: "alias"}).api_key == "alias"


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_alias_does_not_hide_primary(blank):
    assert Settings.from_env({KEY_VAR: "primary", ALIAS_VAR: blank}).api_key == "primary"


@pytest.mark.parametrize("raw", ["  abc123", "abc123  ", "\tabc123\n", " abc123\r\n"])
def test_surrounding_whitespace_is_stripped_from_the_key(raw):
    # A trailing newline is what `export KEY=$(cat keyfile)`-style setups tend to leave behind.
    assert Settings.from_env({KEY_VAR: raw}).api_key == "abc123"
    assert Settings.from_env({ALIAS_VAR: raw}).api_key == "abc123"


@pytest.mark.parametrize(
    "key",
    [
        "abcDEF0123456789",
        "a",
        "with-dash_underscore.dot",
        "sym!#$%&'*+/=?^`{|}~",
        "x" * 200,
    ],
)
def test_printable_ascii_keys_are_accepted_verbatim(key):
    assert Settings.from_env({KEY_VAR: key}).api_key == key


BAD_KEYS = [
    pytest.param("abc def", id="inner-space"),
    pytest.param("abc\tdef", id="inner-tab"),
    pytest.param("abc\ndef", id="inner-newline"),
    pytest.param("abc\r\ndef", id="inner-crlf"),
    pytest.param("abc\x0bdef", id="vertical-tab"),
    pytest.param("abc\x00def", id="nul"),
    pytest.param("\x00abc", id="leading-nul"),
    pytest.param("abc\x1b[31m", id="escape-sequence"),
    pytest.param("abc\x7fdef", id="del"),
    pytest.param("abc\x07", id="bell"),
    pytest.param("clé-secrète", id="latin-1"),
    pytest.param("ключ", id="cyrillic"),
    pytest.param("key\u200bvalue", id="zero-width-space"),
    pytest.param("key\u00a0value", id="no-break-space"),
    pytest.param("key\u202evalue", id="rtl-override"),
    pytest.param("key\u2028value", id="line-separator"),
    pytest.param("\uff4b\uff45\uff59\uff11\uff12\uff13", id="fullwidth"),
    pytest.param("key😀", id="emoji"),
]


@pytest.mark.parametrize("key", BAD_KEYS)
def test_key_with_whitespace_or_non_printable_or_non_ascii_is_rejected(key):
    with pytest.raises(ConfigError):
        Settings.from_env({KEY_VAR: key})


@pytest.mark.parametrize("key", BAD_KEYS)
def test_bad_key_in_alias_is_rejected_too(key):
    with pytest.raises(ConfigError):
        Settings.from_env({ALIAS_VAR: key})


def test_bad_primary_key_is_not_silently_replaced_by_the_alias():
    with pytest.raises(ConfigError):
        Settings.from_env({KEY_VAR: "bad key", ALIAS_VAR: "good"})


@pytest.mark.parametrize("variable", [KEY_VAR, ALIAS_VAR])
def test_bad_key_error_never_echoes_the_key(variable):
    bad = f"{SECRET} trailing-part"
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({variable: bad})
    message = str(excinfo.value)
    assert SECRET not in message
    assert "trailing-part" not in message
    assert SECRET not in repr(excinfo.value)


@pytest.mark.parametrize("alias", [None, "bad alias"], ids=["alias-unset", "alias-bad-too"])
def test_bad_key_error_names_the_primary_variable(alias):
    env = {KEY_VAR: "bad key"} if alias is None else {KEY_VAR: "bad key", ALIAS_VAR: alias}
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env(env)
    assert KEY_VAR in str(excinfo.value)
    assert ALIAS_VAR not in str(excinfo.value)


def test_bad_key_error_names_the_alias_when_the_alias_holds_the_bad_value():
    # The operator only set S2_API_KEY; pointing them at a variable they never set is misleading.
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({ALIAS_VAR: "bad key"})
    assert ALIAS_VAR in str(excinfo.value)
    assert KEY_VAR not in str(excinfo.value)


@pytest.mark.parametrize(
    ("blank", "bad"),
    [("", "bad key"), ("   ", "cl\u00e9"), ("\t\n", "abc\x00")],
    ids=["space", "non-ascii", "nul"],
)
def test_blank_primary_with_a_bad_alias_names_the_alias(blank, bad):
    # A blank primary means "unset", so the value in use (and at fault) is the alias.
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({KEY_VAR: blank, ALIAS_VAR: bad})
    assert ALIAS_VAR in str(excinfo.value)
    assert KEY_VAR not in str(excinfo.value)
    assert bad not in str(excinfo.value)


@pytest.mark.parametrize(
    "env",
    [
        {RATE_VAR: "abc"},
        {TIMEOUT_VAR: "0"},
        {RETRIES_VAR: "99"},
        {URL_VAR: "ftp://example.org"},
        {URL_VAR: "http://example.org"},
        {URL_VAR: f"https://user:{SECRET}@example.org"},
        {RETRIES_VAR: "3.7"},
    ],
    ids=["rate", "timeout", "retries", "url-scheme", "url-http", "url-credentials", "retries-fraction"],
)
def test_other_config_errors_never_contain_the_key(env):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({KEY_VAR: SECRET, **env})
    assert SECRET not in str(excinfo.value)
    assert SECRET not in repr(excinfo.value)


# --------------------------------------------------------------------------- #
# The key never appears in repr()/str()
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "render",
    [repr, str, "{}".format, "{!r}".format, "%s".__mod__, "%r".__mod__, lambda s: f"{s}", lambda s: f"{s!r}"],
    ids=["repr", "str", "format", "format-r", "percent-s", "percent-r", "fstring", "fstring-r"],
)
def test_rendering_settings_never_shows_the_key(render):
    for settings in (
        Settings(api_key=SECRET),
        Settings.from_env({KEY_VAR: SECRET}),
        Settings.from_env({ALIAS_VAR: SECRET}),
    ):
        assert settings.api_key == SECRET
        assert SECRET not in render(settings)


def test_repr_still_shows_the_non_secret_settings():
    text = repr(Settings.from_env({KEY_VAR: SECRET, URL_VAR: "http://localhost:8080", RATE_VAR: "2.5"}))
    assert "http://localhost:8080" in text
    assert "2.5" in text
    assert SECRET not in text


def test_repr_of_a_container_of_settings_never_shows_the_key():
    settings = Settings.from_env({KEY_VAR: SECRET})
    assert SECRET not in repr([settings])
    assert SECRET not in repr({"settings": settings})
    assert SECRET not in repr((settings,))


def test_repr_after_replace_never_shows_the_key():
    settings = dataclasses.replace(Settings(api_key=SECRET), rate_limit=0)
    assert settings.api_key == SECRET
    assert SECRET not in repr(settings)


# --------------------------------------------------------------------------- #
# Numeric variables
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", 1.0),
        ("0", 0.0),  # documented: 0 disables throttling
        ("0.0", 0.0),
        ("0.5", 0.5),
        ("2.5", 2.5),
        ("10", 10.0),
        ("1000", 1000.0),
        (" 4 ", 4.0),
        ("\t4\n", 4.0),
        ("1e1", 10.0),
        ("+3", 3.0),
    ],
)
def test_rate_limit_valid(raw, expected):
    assert Settings.from_env({RATE_VAR: raw}).rate_limit == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", 1.0), ("1.0", 1.0), ("2.5", 2.5), ("30", 30.0), ("300", 300.0), (" 45 ", 45.0)],
)
def test_timeout_valid(raw, expected):
    assert Settings.from_env({TIMEOUT_VAR: raw}).timeout == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0", 0), ("1", 1), ("3", 3), ("10", 10), (" 5 ", 5), ("2.0", 2), ("3.0", 3), ("1e1", 10)],
)
def test_max_retries_valid(raw, expected):
    settings = Settings.from_env({RETRIES_VAR: raw})
    assert settings.max_retries == expected
    assert type(settings.max_retries) is int


@pytest.mark.parametrize("variable", [RATE_VAR, TIMEOUT_VAR, RETRIES_VAR])
@pytest.mark.parametrize("blank", ["", " ", "\t", "  \n"])
def test_blank_number_uses_the_default(variable, blank):
    assert Settings.from_env({variable: blank}) == Settings()


@pytest.mark.parametrize("variable", [RATE_VAR, TIMEOUT_VAR, RETRIES_VAR])
@pytest.mark.parametrize(
    "raw",
    ["abc", "one", "1,5", "1.2.3", "0x10", "1 2", "--1", "1/s", "10s", "true", "None", "1;", "$(id)", "²"],
)
def test_non_numeric_value_is_rejected(variable, raw):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({variable: raw})
    assert variable in str(excinfo.value)  # tells the operator which variable to fix


@pytest.mark.parametrize("variable", [RATE_VAR, TIMEOUT_VAR, RETRIES_VAR])
@pytest.mark.parametrize("raw", ["nan", "NaN", "-nan", "inf", "-inf", "Infinity", "1e999"])
def test_nan_and_infinity_are_rejected(variable, raw):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({variable: raw})
    assert variable in str(excinfo.value)


@pytest.mark.parametrize(
    ("variable", "raw"),
    [
        (RATE_VAR, "-1"),
        (RATE_VAR, "-0.001"),
        (RATE_VAR, "1000.01"),
        (RATE_VAR, "1001"),
        (RATE_VAR, "1e9"),
        (TIMEOUT_VAR, "0"),
        (TIMEOUT_VAR, "0.99"),
        (TIMEOUT_VAR, "-30"),
        (TIMEOUT_VAR, "300.01"),
        (TIMEOUT_VAR, "301"),
        (TIMEOUT_VAR, "86400"),
        (RETRIES_VAR, "-1"),
        (RETRIES_VAR, "11"),
        (RETRIES_VAR, "100"),
        (RETRIES_VAR, "1e6"),
    ],
)
def test_out_of_range_value_is_rejected(variable, raw):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({variable: raw})
    assert variable in str(excinfo.value)


@pytest.mark.parametrize("raw", ["3.7", " 3.7 ", "2.7", "0.9", "1.5", "9.99", "0.1"])
def test_fractional_max_retries_is_rejected(raw):
    # A retry count is a whole number; "0.9" silently becoming 0 retries (or "2.7" becoming 2) hides a typo.
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({RETRIES_VAR: raw})
    message = str(excinfo.value)
    assert RETRIES_VAR in message
    assert "must be a whole number" in message
    assert repr(raw.strip()) in message  # shows what was read, so the typo is easy to find


def test_fraction_outside_the_range_reports_the_range():
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({RETRIES_VAR: "10.5"})
    assert RETRIES_VAR in str(excinfo.value)
    assert "between 0 and 10" in str(excinfo.value)


def test_whole_number_rule_is_for_retries_only():
    settings = Settings.from_env({RATE_VAR: "3.7", TIMEOUT_VAR: "3.7"})
    assert (settings.rate_limit, settings.timeout) == (3.7, 3.7)


def test_one_bad_variable_fails_even_when_the_others_are_fine():
    with pytest.raises(ConfigError):
        Settings.from_env({KEY_VAR: "abc", RATE_VAR: "2", TIMEOUT_VAR: "ten", RETRIES_VAR: "2"})


def test_accepted_numbers_are_always_finite_and_in_documented_ranges():
    settings = Settings.from_env({RATE_VAR: "1000", TIMEOUT_VAR: "300", RETRIES_VAR: "10"})
    assert math.isfinite(settings.rate_limit) and 0 <= settings.rate_limit <= 1000
    assert math.isfinite(settings.timeout) and 1 <= settings.timeout <= 300
    assert 0 <= settings.max_retries <= 10


# --------------------------------------------------------------------------- #
# Base URL
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://api.semanticscholar.org", "https://api.semanticscholar.org"),
        ("https://proxy.example.org", "https://proxy.example.org"),
        ("https://proxy.example.org:8443", "https://proxy.example.org:8443"),
        ("https://proxy.example.org/s2", "https://proxy.example.org/s2"),
        ("https://10.1.2.3", "https://10.1.2.3"),
        ("https://[2001:db8::1]:8443", "https://[2001:db8::1]:8443"),
        ("https://localhost", "https://localhost"),
    ],
)
def test_https_base_url_is_accepted(raw, expected):
    assert Settings.from_env({URL_VAR: raw}).base_url == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://api.semanticscholar.org/", "https://api.semanticscholar.org"),
        ("https://proxy.example.org/s2/", "https://proxy.example.org/s2"),
        ("https://proxy.example.org///", "https://proxy.example.org"),
        ("http://localhost:8080/", "http://localhost:8080"),
        ("  https://proxy.example.org/  ", "https://proxy.example.org"),
        ("https://proxy.example.org/\n", "https://proxy.example.org"),
    ],
)
def test_trailing_slash_and_surrounding_whitespace_are_stripped(raw, expected):
    assert Settings.from_env({URL_VAR: raw}).base_url == expected


@pytest.mark.parametrize(
    "raw",
    [
        "http://localhost",
        "http://localhost:8080",
        "http://127.0.0.1",
        "http://127.0.0.1:8080",
        "http://[::1]",
        "http://[::1]:8080",
        "http://localhost:8080/prefix",
        "http://LOCALHOST:8080",
    ],
)
def test_http_is_allowed_for_loopback_hosts(raw):
    assert Settings.from_env({URL_VAR: raw}).base_url == raw


@pytest.mark.parametrize(
    "raw",
    [
        "http://api.semanticscholar.org",
        "http://example.org",
        "http://example.org:8080/",
        "http://192.168.1.10",
        "http://10.0.0.1:8080",
        "http://0.0.0.0:8080",
        "http://[2001:db8::1]",
        "http://localhost.example.org",
        "http://127.0.0.1.example.org",
        "http://notlocalhost",
        "http://localhost@example.org",
        "http://127.0.0.1@example.org",
        "http://127.0.0.1:80@example.org",
        "http://example.org/localhost",
        "http://example.org/?localhost",
        "http://example.org#@localhost",
        "http://example.org\\@localhost",
        "HTTP://EXAMPLE.ORG",
    ],
)
def test_http_is_refused_for_non_loopback_hosts(raw):
    # The API key is sent to this host, so it must not travel in clear text.
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        "https://user:password@example.org",
        "https://user@example.org",
        "https://user:@example.org",
        "https://:password@example.org",
        "http://user:password@localhost:8080",
        "http://user@127.0.0.1",
    ],
)
def test_credentials_in_the_base_url_are_refused(raw):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)
    assert "password" not in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        "https://example.org?x=1",
        "https://example.org/?x=1",
        "https://example.org/path?api_key=abc",
        "http://localhost:8080/?x=1",
        "https://example.org#frag",
        "https://example.org/#frag",
        "https://example.org/path?x=1#frag",
        "http://localhost#frag",
    ],
)
def test_query_and_fragment_in_the_base_url_are_refused(raw):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)


@pytest.mark.parametrize(
    "raw", ["https://example.org?", "https://example.org/?", "https://example.org#", "https://example.org/#"]
)
def test_empty_query_or_fragment_marker_is_refused(raw):
    # API paths are appended to the base URL, so a left-over "?" or "#" would turn every
    # request path into a query string or fragment.
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)
    assert "query or fragment" in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        "ftp://example.org",
        "file:///etc/passwd",
        "ws://example.org",
        "wss://example.org",
        "gopher://example.org",
        "unix:///var/run/s2.sock",
        "javascript:alert(1)",
        "data:text/plain,hi",
        "mailto:someone@example.org",
        "httpx://example.org",
        "https+unix://example.org",
    ],
)
def test_other_schemes_are_refused(raw):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        "api.semanticscholar.org",
        "example.org:8080",
        "localhost:8080",
        "//example.org",
        "/just/a/path",
        "https://",
        "https:///path-only",
        "https://:8443",
        "https:example.org",
        "not a url",
        "://example.org",
    ],
)
def test_url_without_scheme_or_host_is_refused(raw):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("https://[::1", id="unclosed-ipv6-bracket"),
        pytest.param("http://[::1", id="unclosed-ipv6-bracket-http"),
        pytest.param("https://[not-an-ip]", id="garbage-in-brackets"),
        pytest.param("https://[::g]", id="non-hex-ipv6"),
        pytest.param("https://[::1]x", id="text-after-bracket"),
        pytest.param("http://[::1]:x", id="ipv6-with-bad-port"),
    ],
)
def test_malformed_ipv6_host_is_a_config_error_not_a_crash(raw):
    # urlsplit raises a bare ValueError for these; startup must report a ConfigError naming the variable.
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("https://example.org:notaport", id="non-numeric-port"),
        pytest.param("https://example.org:99999", id="port-out-of-range"),
        pytest.param("https://exa mple.org", id="space-in-host"),
        pytest.param("https://exam\nple.org", id="newline-in-host"),
        pytest.param("https://example.org/a\tb", id="tab-in-path"),
        pytest.param("https://example.org/\x00", id="nul-in-path"),
        pytest.param("https://example.org:-1", id="negative-port"),
        pytest.param("https://example.org:\uff18\uff14\uff14\uff13", id="fullwidth-digit-port"),
        pytest.param("https://example.org/a\u00a0b", id="no-break-space"),
        pytest.param("https://exam\u200bple.org", id="zero-width-space"),
        pytest.param("https://example.org/\x7f", id="del"),
    ],
)
def test_unusable_url_is_refused_at_startup(raw):
    # These can never be requested; accepting them only postpones the failure to the first tool call.
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("https://[v1.x]", id="ipvfuture-literal"),
        pytest.param("https://\U0001f600.example", id="emoji-hostname"),
    ],
)
def test_base_url_accepted_at_startup_can_be_turned_into_a_request(raw):
    # Same rule as above, seen from the other side: whatever startup lets through, the HTTP library
    # must be able to parse. Otherwise the server starts and every tool call fails with "The request
    # is too long or malformed to send. Pass fewer or shorter values." - advice no caller can act on.
    try:
        base_url = Settings.from_env({URL_VAR: raw}).base_url
    except ConfigError:
        return
    httpx2.URL(f"{base_url}/graph/v1/paper/search")  # raises httpx2.InvalidURL


@pytest.mark.parametrize(
    "raw",
    [
        f"https://example.org/{SECRET}?x=1",
        f"https://example.org/{SECRET} x",
        f"https://[::1/{SECRET}",
        f"https://example.org:port/{SECRET}",
    ],
    ids=["query", "whitespace", "ipv6", "port"],
)
def test_base_url_errors_never_echo_the_url(raw):
    # A proxy URL can carry a token in its path; the error names the variable, not its value.
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({URL_VAR: raw})
    assert URL_VAR in str(excinfo.value)
    assert SECRET not in str(excinfo.value)
    assert SECRET not in repr(excinfo.value)


def test_empty_base_url_uses_the_default():
    assert Settings.from_env({URL_VAR: ""}).base_url == DEFAULT_BASE_URL


@pytest.mark.parametrize("blank", [" ", "   ", "\t", "\n", "\u00a0"])
def test_whitespace_only_base_url_uses_the_default(blank):
    # Same rule as every other variable: a blank value means "not set".
    assert Settings.from_env({URL_VAR: blank}).base_url == DEFAULT_BASE_URL


def test_uppercase_scheme_is_accepted():
    settings = Settings.from_env({URL_VAR: "HTTPS://API.EXAMPLE.ORG"})
    assert settings.base_url.lower() == "https://api.example.org"


def test_base_url_never_ends_with_a_slash():
    for raw in ("https://a.example/", "https://a.example//", "https://a.example/x/", "http://localhost/"):
        assert not Settings.from_env({URL_VAR: raw}).base_url.endswith("/")


def test_all_variables_together():
    settings = Settings.from_env(
        {
            KEY_VAR: " my-key ",
            ALIAS_VAR: "ignored",
            URL_VAR: "http://127.0.0.1:8765/",
            RATE_VAR: "10",
            TIMEOUT_VAR: "5",
            RETRIES_VAR: "0",
        }
    )
    assert settings == Settings(
        api_key="my-key", base_url="http://127.0.0.1:8765", rate_limit=10.0, timeout=5.0, max_retries=0
    )
