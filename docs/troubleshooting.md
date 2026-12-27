# Troubleshooting

Each entry gives a symptom, its cause and a fix. Messages are quoted as version
0.1.0 prints them. The [README](../README.md) covers installation, the
[usage guide](usage.md) how to ask, and the [tool reference](tools.md) every
argument. Commands are shown for a checkout, as `uv run --locked ...`. Run them
in the checkout folder, or add `--directory /path/to/semanticscholar-mcp` after
`uv run`. If you run the server from GitHub, put the `uvx --from git+...` form
in its place.

## Connecting

### The tools do not appear in the client

**Cause.** The session was started before the server was added. While this page
was written, a Claude Code session opened before `claude mcp add` listed none of
the tools, and a session started afterwards used them.

**Fix.** Start a new session. Inside Claude Code, `/mcp` shows each server's
status. `claude mcp add` uses the `local` scope unless told otherwise, so add
the server with `--scope user` if it is missing in another project.

### The server is shown as failed, or is still connecting

**Cause 1: a slow first start.** The client starts the server in the background
and stops waiting after a time limit; Claude Code 2.1.358 logged
`Starting connection with timeout of 30000ms`. The first `uvx --from git+...`
start downloads and builds the package. With an empty uv cache and a fast
connection that took about 3 seconds here, and under 1 second afterwards.

**Fix.** Run the launch command once in a terminal with `--version` added. It
prints `semanticscholar-mcp 0.1.0`. Then start a new session. If the model
looked for the tools too early, ask again.

```bash
uvx --from git+https://github.com/tyson-swetnam/semanticscholar-mcp semanticscholar-mcp --version
```

**Cause 2: uv or git is missing.** The shell reports `uvx: command not found`;
without git, uv reports `Git executable not found`.

**Fix.** Install them and
check with `uv --version` and `git --version`. If both work in your terminal but
not in the client, put the full path printed by `command -v uvx` in the
client's configuration.

**Cause 3: the server stopped with an error**, such as a bad setting or a
missing `--env-file`.

**Fix.** Run the launch command in a terminal and read the
message; the sections below explain each one.

### Checking the server from a terminal, without a client

```bash
uv run --locked semanticscholar-mcp --version
uv run --locked semanticscholar-mcp --log-level INFO < /dev/null
```

`--version`, like `--help`, proves that the program is installed. It exits
before the settings are read, so it does not catch a bad environment variable.
The second command does: it starts the stdio server, reads the settings, prints
the line below, finds its input closed and exits with status 0. It sends nothing
to Semantic Scholar. Without `< /dev/null` a stdio server prints nothing and
waits for a client. That is normal; Ctrl-C stops it.

```
2026-12-26 18:08:32,526 INFO semanticscholar_mcp.server: Starting semanticscholar-mcp 0.1.0 (transport=stdio, api key not configured, rate limit 1/s)
```

`claude mcp get semanticscholar` shows Claude Code's entry for the server and,
in a folder you have opened and trusted in Claude Code, health-checks it.
Elsewhere the status reads `Not checked`. The MCP Inspector command from the
[README](../README.md#development) lists the tools over the protocol. It needs
Node.js; with Node.js 24 it returned all 17 tools:

```bash
npx -y @modelcontextprotocol/inspector --cli uv run --locked semanticscholar-mcp \
  -- --protocol-era modern --method tools/list
```

## API key

### The key is not picked up

**Symptom.** A rate-limit error says `No API key is configured`, the dataset
tools refuse to run, or the startup line says `api key not configured`.

**Cause.** The server sees only the environment its launcher gives it, and
reads it once, when it starts. It does not load a `.env` file: a `.env` in the
checkout is ignored unless the launch command passes it. It reads
`SEMANTIC_SCHOLAR_API_KEY`, and `S2_API_KEY` if that is unset or empty. A
misspelt name is ignored without a message.

**Fix.** Give the key in the client's configuration: `--env` in
`claude mcp add`, or the `env` block of an `mcpServers` entry. The README shows
both under [Install and connect](../README.md#install-and-connect). Or launch with `uv run --env-file`. Then start a new session. With uv
0.12.9:

- A relative `--env-file` path is looked up in the `--directory` folder, not in
  the folder the client starts from. Use an absolute path.
- A missing file stops the launch: `error: No environment file found at: ...`.
- uv stops reading the file at the first line it cannot parse, such as a value
  with a space in it. It prints `warning: Failed to parse environment file ...`,
  keeps the lines above and drops that line and every line below it. If the key
  is on or below the bad line, the server starts without a key. The warning
  quotes the text it could not read, which can be part of your key, so do not
  paste it into an issue or a chat.
- A variable already set in the environment wins over the file.

To check a stdio launch, add `--log-level INFO < /dev/null` to it, for example
`uv run --locked --env-file .env semanticscholar-mcp --log-level INFO < /dev/null`.
The line must say `api key configured`. An HTTP server tells you at any log
level. When it starts it prints
`semanticscholar-mcp 0.1.0 starting on http://127.0.0.1:8000/mcp (API key configured)`,
or the same ending in `(API key not configured)`. The key is never printed.

### Errors that mention the key

| Message | Cause | Fix |
| --- | --- | --- |
| `configuration error: SEMANTIC_SCHOLAR_API_KEY contains whitespace, non-printable or non-ASCII characters` at startup | The value has a space, a line break or a non-ASCII character inside it, for example two keys pasted together. Blanks at either end are removed and do not cause this. The message names `S2_API_KEY` if that is the variable read | Paste the key again as one unbroken line |
| `Semantic Scholar rejected the configured API key (HTTP 403).` (or `HTTP 401`) | Semantic Scholar answered 401 or 403 to a request that carried your key. Quote characters that are part of the value pass the startup check and are sent with the key | Check that the key is complete, unquoted and still valid |
| `Semantic Scholar requires an API key for this operation (HTTP 403), and none is configured.` (or `HTTP 401`) | Semantic Scholar answered 401 or 403 and the server has no key | Configure a key as above |
| `This operation requires a Semantic Scholar API key, and none is configured.` | `get_dataset_download_links` and `get_dataset_diffs` do not run without a key, and send nothing. The other 15 tools work without one | Configure a key as above |

## Rate limits

### `Semantic Scholar rate limit exceeded (HTTP 429)`

With a key the message continues
`The API key's rate limit was exceeded even after retries. Wait a few seconds and try again.`
Without one it continues `No API key is configured`, and says that requests
then share a public rate-limit pool, which is often exhausted.

**Cause.** Semantic Scholar answered 429 to every attempt. That can happen even
at one request per second:

- Semantic Scholar sometimes answers 429 below the documented rate. A recorded
  Claude Code session with a key and the default rate had one call fail this
  way after 18 seconds.
- Without a key, all anonymous users share one allowance.
- The queue belongs to one server process. Each client session starts its own
  stdio server, so two sessions, or another program using the same key, add up.
- `SEMANTIC_SCHOLAR_RATE_LIMIT` is set higher than your key allows.

**What the server already does.**

- Every request waits in one queue and is released at least 1 second after the
  previous one (`1 / SEMANTIC_SCHOLAR_RATE_LIMIT`).
- A 429, 502, 503 or 504, or a connection failure, is tried again: 4 attempts
  in all by default (`SEMANTIC_SCHOLAR_MAX_RETRIES` + 1), with waits of 1, 2 and
  4 seconds between them. Each wait doubles, up to 8 seconds. A `Retry-After`
  header in whole seconds can lengthen a wait, also up to 8 seconds.
- While one call waits to retry, the queue is held, so other calls wait too.
- After the last failed attempt the queue stays closed for up to 8 more seconds
  (8 by default). A call repeated at once is held back, not refused.

**Fix.** Repeat the request; the model usually does. If it happens often, set a
key, close other sessions that use it, or change these settings and start a new
session:

| `SEMANTIC_SCHOLAR_MAX_RETRIES` | Attempts | Waiting added before the error | The same if every 429 carries a long `Retry-After` |
| --- | --- | --- | --- |
| `0` | 1 | none | none |
| `3` (default) | 4 | 7 s (1 + 2 + 4) | 24 s (3 × 8) |
| `5` | 6 | 23 s (1 + 2 + 4 + 8 + 8) | 40 s (5 × 8) |

The largest value is `10` (63 s). The time each attempt itself takes comes on
top. More retries mean fewer errors reach the model, but a call that does fail
takes longer and holds up every other call meanwhile, and your client may have
its own limit on how long a tool call may take. Fewer retries fail fast and
leave the repeating to the model.

`SEMANTIC_SCHOLAR_RATE_LIMIT` takes 0 to 1000 and may be a fraction. `0.5`
sends one request every 2 seconds: four calls made together go out at 0, 2, 4
and 6 seconds instead of 0, 1, 2 and 3. That helps when several servers share a
key, but it cannot rule out a 429. Raise the value only if Semantic Scholar has
granted you a higher rate. `0` removes the queue, and with it the holding back
of other calls after a 429.

## Requests that fail

A failed call returns text that starts `Error executing tool`, then the tool
name and a colon. The model reads it and usually corrects the call.

| Message | Cause | Fix |
| --- | --- | --- |
| `Semantic Scholar did not answer within 30 seconds. Try again later.` | One request took longer than `SEMANTIC_SCHOLAR_TIMEOUT`. A timeout is not retried | Try again, or raise the timeout (1 to 300 seconds) |
| `Could not reach the Semantic Scholar API (network error). Try again later.` | No connection on any attempt. The server ignores the `HTTP_PROXY` and `HTTPS_PROXY` variables, so it needs a direct route to `api.semanticscholar.org` | Check the network connection |
| `Unrecognized paper ID 'not-a-real-id'.` followed by the accepted forms | The ID is none of the [accepted forms](usage.md#paper-identifiers). Nothing was sent | Give a DOI, an arXiv ID, a URL or a prefixed ID, or find the paper with `search_papers` or `match_paper_title` |
| `Invalid paper ID 'PMID:abc': PMID: must be followed by a valid identifier.` | A prefix with an empty or non-numeric value | Correct the ID |
| `Not found on Semantic Scholar (HTTP 404). Upstream message: ...` | Semantic Scholar has no such paper, author, release or dataset | Check the ID. `get_papers` does not fail for this: it lists such IDs in `notFound` |
| `No paper with a closely matching title was found. Try search_papers.` | `match_paper_title` found no close match (Semantic Scholar answers such a title with HTTP 404) | Use `search_papers` |
| `unknown argument(s) 'num_results'. Valid arguments: fields, ...` | The call used an argument the tool does not have | Use a listed name; see the [tool reference](tools.md) |
| `Unknown tool: 'search_semantic_scholar'` (a protocol error, without the `Error executing tool` prefix) | The tool does not exist. The original server's tool names were changed | See the [rename table](../README.md#changes-from-the-original-server) |
| `1 validation error for search_papersArguments`, then the argument and the rule it broke | A value is missing, of the wrong type or out of range, for example `limit` above 100 | Follow the rule in the message |
| `Relevance search only reaches results 0-998 (the API requires offset + limit under 1000), so offset 999 is out of range.` For a larger offset: `Input should be less than or equal to 999` | `search_papers` cannot page past result 998 | Narrow the query with filters, or page with `search_papers_bulk` |
| `Semantic Scholar rejected the request parameters (HTTP 400). Upstream message: ...` | Semantic Scholar refused a value that the server let through | Read the upstream message and change that value |
| `Semantic Scholar returned an unexpectedly large response. Request fewer fields or a smaller limit.` | The response was larger than 32 MiB | Do what it says |
| `Semantic Scholar returned data in an unexpected shape. Try again, or request fewer fields.` | The response did not have the structure the tool expects. The server's stderr usually has a line starting `Unexpected Semantic Scholar response` that says what was wrong | Try again; if it persists, report it, with that stderr line if there is one |
| `Semantic Scholar returned a response that is not valid JSON.` or `Semantic Scholar returned an error (HTTP 500). Try again later.`, followed by `Upstream message:` and the reason when one is given | A fault at Semantic Scholar or a gateway in between | Try again later |

## Configuration errors at startup

A bad environment variable stops the server with exit status 1 and one line,
`semanticscholar-mcp: configuration error:` followed by the problem. Run the
launch command in a terminal to read it. An unset or empty variable means the
default.

| Problem reported | Fix |
| --- | --- |
| `SEMANTIC_SCHOLAR_RATE_LIMIT must be a number, got 'fast'` (also for `SEMANTIC_SCHOLAR_TIMEOUT` and `SEMANTIC_SCHOLAR_MAX_RETRIES`) | Give a plain number without a unit: `30`, not `30s` |
| `SEMANTIC_SCHOLAR_RATE_LIMIT must be between 0 and 1000, got '-1'` | Requests per second, 0 to 1000 |
| `SEMANTIC_SCHOLAR_TIMEOUT must be between 1 and 300, got '0'` | Seconds, 1 to 300 |
| `SEMANTIC_SCHOLAR_MAX_RETRIES must be between 0 and 10, got '11'` | 0 to 10 |
| `SEMANTIC_SCHOLAR_MAX_RETRIES must be a whole number, got '2.5'` | No fraction |
| `SEMANTIC_SCHOLAR_API_KEY contains whitespace, non-printable or non-ASCII characters` (or `S2_API_KEY`) | See [API key](#api-key) |
| `SEMANTIC_SCHOLAR_API_BASE_URL must be an http(s) URL such as https://api.semanticscholar.org` | Unset it unless you are testing. Otherwise include `https://`, a host name and a valid port |
| The same, ending `, with no whitespace, query or fragment` | Remove spaces and anything from `?` or `#` on |
| `SEMANTIC_SCHOLAR_API_BASE_URL must not carry credentials` | Remove `user:password@` |
| `SEMANTIC_SCHOLAR_API_BASE_URL must use https unless it points at localhost` | Use `https://`, so that the key is not sent in clear text |

A mistake in a command-line option prints the usage text and one line, with
exit status 2:

- `argument --transport: invalid choice: 'http' (choose from 'stdio', 'streamable-http')`:
  the value is `streamable-http`; `--transport http` belongs to
  `claude mcp add`.
- `argument --log-level: invalid choice: 'info'`: write the level in capitals.
- `argument --port: invalid port 'abc'` or `must be between 0 and 65535`.
- `--path must start with '/'` (exit status 1, no usage text).

## HTTP transport

### `--port applies only to the HTTP transport`

**Cause.** `--host`, `--port`, `--path`, `--allowed-host` or `--allowed-origin`
was given without `--transport streamable-http`. The message names the options
concerned.

**Fix.** Add `--transport streamable-http`, or leave the option out
to serve over stdio.

### Nothing answers on the port

**Cause.** No client starts the HTTP server. You start it and leave it running.
If the port is taken, it prints its `starting on` line, then
`[Errno 98] ... address already in use` (the Linux wording), and exits with
status 3.

**Fix.** Start it, or choose another `--port`. To test it, with your
port in place of 8000:

```bash
curl -s -X POST http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"ping"}'
```

A working server answers with two lines, `event: message` and
`data: {"jsonrpc":"2.0","id":1,"result":{}}`. Opening the URL in a browser
shows `"message":"Method Not Allowed"` (HTTP 405), because the endpoint accepts
only POST. That also means the server is running. `Not Found` (404) means the
path is wrong; the default is `/mcp`.

### HTTP 421 `Invalid Host header`, or HTTP 403 `Invalid Origin header`

In both cases the server's stderr names the refused value, for example
`Invalid Host header: 'mcp.example.org'`.

**Cause of 421.** The `Host` header is not on the allowlist. On a loopback bind
that is `127.0.0.1`, `localhost` and `[::1]`, each followed by a port, plus each
`--allowed-host`.

**Fix.** Pass the refused value as `--allowed-host`, port
included. `mcp.example.org` does not match `mcp.example.org:8443`;
`mcp.example.org:*` matches any port but not the name without one. Quote it so
that the shell leaves the `*` alone: `--allowed-host 'mcp.example.org:*'`.

**Cause of 403.** The request has an `Origin` header that is not allowed.
Browsers add one for a page on another site. Requests without the header are
accepted, and so are `http://` origins on `127.0.0.1`, `localhost` and `[::1]`
with a port.

**Fix.** Pass the refused value as `--allowed-origin`, for example
`--allowed-origin https://app.example.org`.

### `refusing to listen on 0.0.0.0 without --allowed-host`

**Cause.** `--host` is something other than `127.0.0.1`, `localhost` or `::1`,
and no `--allowed-host` was given.
The server has no authentication, so it does not open itself to a network
unasked.

**Fix.** Bind to `127.0.0.1`, or put the server behind an
authenticating reverse proxy and pass `--allowed-host`, as the
[README](../README.md#streamable-http) describes.

### A browser app is blocked by CORS

**Cause.** The server sends no CORS headers and never accepts a preflight
`OPTIONS` request. It answers 403 `Invalid Origin header` when the page's
origin is not allowed, and 405 with `allow: POST` when it is. `--allowed-origin`
therefore does not make a browser app work by itself.

**Fix.** Let a reverse proxy add the CORS headers and answer the preflight.

### Ctrl-C

Ctrl-C stops the HTTP server with exit status 130 and no further output. A call
from a 2026-07-28 client that is in progress is answered first. A call from a
client on the older `initialize` protocol is cut off: it receives HTTP 200 with
an empty body, and has to be repeated. A stdio server exits at once with status
130, or with status 0 when its client closes the connection.

## Getting more detail

At the default level (`WARNING`) the server writes little to stderr: the HTTP
startup line, refused `Host` and `Origin` values, a failure to open the port,
and a line when a response had an unexpected shape. Add `--log-level INFO` to
the launch command to also see:

- the startup line with the transport, the key status and the rate limit;
- each retry: `Semantic Scholar request failed (HTTP 429); retrying in 1.0s`;
- each failed call: `Tool 'get_paper' failed:` and the error text, which can
  quote tool arguments such as a paper ID, or
  `Tool 'search_papers' rejected arguments: ['limit']` when an argument was
  refused;
- over HTTP, one line per request, and the port chosen for `--port 0`.

`DEBUG` adds a few lines of SDK transport tracing over HTTP, and almost nothing
over stdio. The API key
and the search text were not logged at any level when this was tested.

Started by hand, the server writes stderr to your terminal. Started by a
client, check your client's MCP log. Claude Code 2.1.358 on Linux kept a log for
this server in `~/.cache/claude-cli-nodejs/<project>/mcp-logs-semanticscholar/`,
where `<project>` is the project path with each `/` replaced by `-`. It recorded
the connection, each tool call with its duration, and the text of each tool
error. Whether it also holds the server's stderr was not confirmed.
