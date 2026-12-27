# Semantic Scholar MCP Server

A [Model Context Protocol](https://modelcontextprotocol.io) server that gives AI
assistants read-only access to [Semantic Scholar](https://www.semanticscholar.org):
papers, authors, citations, recommendations, full-text snippets and the bulk
dataset releases.

It implements the **MCP specification revision
[2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)** and
still answers clients that use the older `initialize` handshake (2024-11-05
through 2025-11-25).

This project started as an update of
[JackKuo666/semanticscholar-MCP-Server](https://github.com/JackKuo666/semanticscholar-MCP-Server)
to the current specification and became a rewrite. See
[Changes from the original server](#changes-from-the-original-server).

## Tools

All 17 tools are read-only.

| Tool | What it does |
| --- | --- |
| `search_papers` | Relevance-ranked paper search with year, field, venue, type, citation-count and open-access filters |
| `search_papers_bulk` | Boolean-query paper search, sorted by citation count or publication date, with paging through the full result set |
| `match_paper_title` | Resolve a known title to the single best-matching paper |
| `get_paper` | Details of one paper (abstract, authors, venue, counts, IDs, open-access PDF, TLDR, BibTeX) |
| `get_papers` | Summary metadata for up to 100 papers in one request |
| `get_paper_citations` | Papers that cite a paper, with influence, intent and optional citation contexts |
| `get_paper_references` | Papers that a paper cites |
| `get_paper_authors` | Author profiles for a paper's authors |
| `get_paper_recommendations` | Papers similar to positive (and unlike negative) example papers |
| `search_snippets` | Search inside paper text and return matching passages |
| `search_authors` | Search authors by name |
| `get_author` | An author's profile (affiliations, h-index, counts) |
| `get_author_papers` | An author's papers |
| `list_dataset_releases` | Release dates of the Academic Graph bulk datasets |
| `get_dataset_release` | The datasets in a release, with optional READMEs |
| `get_dataset_download_links` | Pre-signed download URLs for a dataset (**API key required**) |
| `get_dataset_diffs` | Incremental update files between two releases (**API key required**) |

Paper IDs can be a 40-character Semantic Scholar ID or a prefixed external ID:
`DOI:`, `ARXIV:`, `PMID:`, `PMCID:`, `ACL:`, `MAG:`, `CorpusId:` or `URL:`. Bare
DOIs, arXiv IDs, PMC IDs (`PMC1234567`) and URLs are accepted and prefixed for
you. A `doi.org` link is looked up by its DOI, and an arXiv version suffix
(`1706.03762v5`) is dropped, because Semantic Scholar resolves neither form.

Each tool returns only the fields requested through its `fields` argument. The
defaults are small and differ by tool: `get_paper` and `match_paper_title`
include the abstract and TLDR, while the search and list tools return a short
summary record. Each tool's `fields` description lists its default. Fields with
no value are left out of the result instead of being sent as `null`.

Results are returned both as `structuredContent` (validated against the tool's
`outputSchema`) and as the same JSON in a text block. An argument a tool does
not declare is rejected with an error that lists the valid names, so a misnamed
filter cannot be silently ignored.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/), which provides the `uvx` and `uv run`
  commands used below
- git, for the commands that install straight from GitHub

## API key

The server works without a key, but Semantic Scholar then serves you from a
rate-limit pool shared by all anonymous users, which is frequently exhausted.
With a [free API key](https://www.semanticscholar.org/product/api#api-key) you
get your own allowance (1 request per second to start with), and the two
dataset-download tools start working.

Give the key to the server in the `SEMANTIC_SCHOLAR_API_KEY` environment
variable (`S2_API_KEY` is also read). The key is sent only as the `x-api-key`
header to `api.semanticscholar.org`. It is never accepted as a tool argument,
logged, or returned in a result.

The server reads the key from its environment only; it does not load a `.env`
file. Either put the key in your MCP client's configuration, as shown below, or
start the server with `uv run --env-file .env semanticscholar-mcp`.

## Install and connect

The commands below run the server straight from GitHub with `uvx`. To run a
local checkout instead, replace
`uvx --from git+https://github.com/tyson-swetnam/semanticscholar-mcp semanticscholar-mcp`
with `uv run --locked --directory /path/to/semanticscholar-mcp semanticscholar-mcp`,
which also uses the dependency versions pinned in `uv.lock`.

The `uvx` form installs whatever is on the default branch at that moment. To
stay on a version you have reviewed, append a tag or commit to the URL, for
example `git+https://github.com/tyson-swetnam/semanticscholar-mcp@<commit>`.

### Claude Code

```bash
claude mcp add semanticscholar \
  --env SEMANTIC_SCHOLAR_API_KEY=your-key \
  -- uvx --from git+https://github.com/tyson-swetnam/semanticscholar-mcp semanticscholar-mcp
```

### Claude Desktop and other clients that use `mcpServers`

```json
{
  "mcpServers": {
    "semanticscholar": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/tyson-swetnam/semanticscholar-mcp",
        "semanticscholar-mcp"
      ],
      "env": {
        "SEMANTIC_SCHOLAR_API_KEY": "your-key"
      }
    }
  }
}
```

Omit the `env` block to run without a key.

### Streamable HTTP

By default the server speaks stdio. To serve HTTP on your own machine instead:

```bash
SEMANTIC_SCHOLAR_API_KEY=your-key \
  uvx --from git+https://github.com/tyson-swetnam/semanticscholar-mcp semanticscholar-mcp \
  --transport streamable-http --port 8000
```

The endpoint is `http://127.0.0.1:8000/mcp`. It is stateless: there are no
sessions, and every request stands alone. To connect Claude Code to it:

```bash
claude mcp add --transport http semanticscholar http://127.0.0.1:8000/mcp
```

The server has **no authentication of its own**, so anyone who can reach the
port can spend your API key's quota. It therefore binds to `127.0.0.1`, checks
the `Host` and `Origin` headers, and refuses to bind to any other address unless
you pass `--allowed-host`. Those header checks keep web pages and DNS-rebinding
attacks out; they are not access control, because a client chooses its own
`Host` header. On a machine you share with other users, anyone logged in can
reach `127.0.0.1`, so prefer stdio there.

To expose the server beyond your machine, keep it on the loopback address behind
a reverse proxy that authenticates callers, and tell it the public host name:

```bash
uvx --from git+https://github.com/tyson-swetnam/semanticscholar-mcp semanticscholar-mcp \
  --transport streamable-http --host 127.0.0.1 \
  --allowed-host mcp.example.org --allowed-origin https://app.example.org
```

`--allowed-host` must equal the `Host` header the proxy forwards, port included:
`mcp.example.org` does not match `mcp.example.org:8443`, and `HOST:*` accepts
any port. If the proxy runs on another machine, bind a private interface instead
and firewall the port so that only the proxy can reach it. On such a bind only
the `--allowed-host` values are accepted, so if the proxy sends its upstream
address as `Host` (nginx does by default), either pass that too, for example
`--allowed-host 10.0.0.5:8000`, or configure the proxy to forward the original
`Host`. A request with any other `Host` is answered 421. `--allowed-origin` only
stops the server answering that `Origin` with 403. The server sends no CORS
headers and does not answer preflight `OPTIONS` requests, so a browser app on
another origin also needs the proxy to handle CORS.

## Configuration

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `SEMANTIC_SCHOLAR_API_KEY` | none | API key. `S2_API_KEY` is used if this is unset |
| `SEMANTIC_SCHOLAR_RATE_LIMIT` | `1` | Maximum requests per second to Semantic Scholar, shared by all tool calls. Raise it if you have been granted a higher limit; `0` disables throttling |
| `SEMANTIC_SCHOLAR_TIMEOUT` | `30` | Seconds allowed for one request to Semantic Scholar, from sending it to reading the whole response. A tool call that is retried can take longer |
| `SEMANTIC_SCHOLAR_MAX_RETRIES` | `3` | Extra attempts after an HTTP 429 or a transient gateway or network failure |
| `SEMANTIC_SCHOLAR_API_BASE_URL` | `https://api.semanticscholar.org` | Override for testing; must be `https` unless it points at localhost |

Add `--help` to the launch command for the command-line options. `--log-level
INFO` and `DEBUG` write tool error messages, which can quote tool arguments, to
stderr; the default level does not.

### Rate limiting

MCP clients may call several tools at once, while a Semantic Scholar key allows
one request per second across all endpoints. The server therefore queues every
outbound request through a single limiter, retries a 429 a few times with
increasing waits (holding back the queued requests as well), and otherwise
reports a rate-limit error the model can read. A call that the client cancels
while it waits gives its place back. Semantic Scholar sometimes returns 429
below the documented rate, so an occasional call takes a few seconds longer.

## Protocol support

| 2026-07-28 feature | Status |
| --- | --- |
| Stateless requests (no `initialize`, no sessions), per-request `_meta` | Yes |
| `server/discover` | Yes; advertises only the `tools` capability |
| `resultType` on every result, `serverInfo` in result `_meta` | Yes |
| Cache hints (`ttlMs`, `cacheScope`) on `tools/list` and `server/discover` | Yes; 5 minutes and 1 hour, `public` |
| Tool `title`, `annotations`, `outputSchema` and `structuredContent` | Yes, on every tool |
| Tool failures as `isError: true` results; unknown tool or unknown `tools/list` cursor as JSON-RPC `-32602` | Yes |
| Streamable HTTP without sessions, with `Host`/`Origin` validation | Yes |
| stdio | Yes; the default |
| Clients using the `initialize` handshake (2024-11-05 to 2025-11-25) | Still served |
| Logging, Sampling, Roots (deprecated), prompts, resources, subscriptions | Not used |

The tool list is static and identical for every caller, which is why it is
marked publicly cacheable.

## Changes from the original server

- Rebuilt on version 2 of the official Python SDK (`MCPServer`); the original's
  `FastMCP` import no longer exists there.
- Tools have descriptions, titles, typed arguments with bounds, annotations and
  output schemas. In the original the docstrings came after a logging call, so
  every tool was published with an empty description.
- Failures are reported as MCP tool errors instead of a successful result
  containing `{"error": ...}`.
- `num_results` is honoured. The original iterated the whole result set, so a
  request for 10 papers could make 100 API calls and return 1,000 papers.
- Citations and references come from the paginated endpoints instead of the
  embedded lists, which are capped.
- API key support, client-side rate limiting and bounded retries.
- Thirteen additional tools, packaging with an entry point, tests and CI.

The four original tools were renamed, because some clients reject long
server-plus-tool names:

| Original tool | Now |
| --- | --- |
| `search_semantic_scholar` | `search_papers` (`num_results` is now `limit`) |
| `get_semantic_scholar_paper_details` | `get_paper` |
| `get_semantic_scholar_author_details` | `get_author` |
| `get_semantic_scholar_citations_and_references` | `get_paper_citations` and `get_paper_references` |

## Development

```bash
git clone https://github.com/tyson-swetnam/semanticscholar-mcp
cd semanticscholar-mcp
uv sync
uv run pytest               # offline tests against a fake upstream
uv run ruff check . && uv run ruff format --check .
```

The live tests call the real API. Put your key in `.env` (copy `.env.example`;
the file is git-ignored) and run:

```bash
uv run --env-file .env pytest -m live
```

To exercise the server by hand with the
[MCP Inspector](https://modelcontextprotocol.io/docs/2026-07-28/tools/inspector)
in the 2026-07-28 protocol era (this needs Node.js):

```bash
npx -y @modelcontextprotocol/inspector --cli uv run semanticscholar-mcp \
  -- --protocol-era modern --method tools/list
```

## Data, attribution and license

Data comes from the [Semantic Scholar API](https://www.semanticscholar.org/product/api),
provided by the Allen Institute for AI. This project is not affiliated with or
endorsed by Semantic Scholar. Your use of the API and its data is governed by
the [Semantic Scholar API License Agreement](https://www.semanticscholar.org/product/api/license),
which asks you to attribute "Semantic Scholar" and, in scientific publications,
to cite [The Semantic Scholar Open Data Platform](https://www.semanticscholar.org/paper/cb92a7f9d9dbcf9145e32fdfa0e70e2a6b828eb1).
Each bulk dataset carries its own license, stated in its README.

The code is released under the [UNM CARC license](LICENSE), a BSD 3-Clause
license: Copyright (c) 2026, The Regents of the University of New Mexico,
developed by the [Center for Advanced Research Computing](https://carc.unm.edu/)
and individual contributors. See [NOTICE](NOTICE) for the credit to the original
project.
