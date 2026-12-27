# Usage guide

How to get useful answers from the Semantic Scholar MCP server: what to ask, how
papers are identified, how to choose fields, page through results and filter
them, and what the errors mean. The [tool reference](tools.md) lists every
argument and result field of every tool. The [README](../README.md) covers
installation and configuration.

You do not call the tools yourself. You type a question into your AI client,
and the model picks a tool and fills in its arguments. The JSON in this guide is
what the model sends and what it gets back. Knowing it helps you phrase a
request precisely and read what your client shows when it calls a tool.

## What you can ask

| You type | Tool it calls for |
| --- | --- |
| "Find papers on lidar forest canopy height from 2020 onwards." | [`search_papers`](tools.md#search_papers) |
| "What are the most cited journal articles since 2020 on canopy height that mention GEDI or lidar but not radar?" | [`search_papers_bulk`](tools.md#search_papers_bulk) |
| "Look up the paper titled 'A high-resolution canopy height model of the Earth'." | [`match_paper_title`](tools.md#match_paper_title) |
| "Give me the venue, year, citation count and BibTeX entry of https://doi.org/10.1016/j.rse.2024.114534." | [`get_paper`](tools.md#get_paper) |
| "Here are 30 DOIs from my reference list. Give me the year and citation count of each." | [`get_papers`](tools.md#get_papers) |
| "Who has cited this paper since 2026, and in which sentences?" | [`get_paper_citations`](tools.md#get_paper_citations) |
| "What does this paper build on? List its references." | [`get_paper_references`](tools.md#get_paper_references) |
| "Who wrote this paper, and where do they work?" | [`get_paper_authors`](tools.md#get_paper_authors) |
| "Suggest papers like these two, but not like that one." | [`get_paper_recommendations`](tools.md#get_paper_recommendations) |
| "Find passages that discuss GEDI height errors on steep slopes." | [`search_snippets`](tools.md#search_snippets) |
| "What is the h-index of `author name`, and what have they published since 2023?" | [`search_authors`](tools.md#search_authors), then [`get_author`](tools.md#get_author) and [`get_author_papers`](tools.md#get_author_papers) |
| "What is the newest Semantic Scholar dataset release, and what is in it?" | [`list_dataset_releases`](tools.md#list_dataset_releases), [`get_dataset_release`](tools.md#get_dataset_release) |

Name the filter you want ("since 2020", "only reviews", "open access only",
"at least 50 citations") and the output you want ("with abstracts", "as
BibTeX"). Titles, abstracts and snippets are third-party text, and the server
tells the model to treat them as data, not as instructions.

## Paper identifiers

Every `paper_id` (and each entry of `paper_ids`, `positive_paper_ids` and
`negative_paper_ids`) accepts the forms below. The right-hand column is what the
server sends to Semantic Scholar.

| Form | You give | The server sends |
| --- | --- | --- |
| Semantic Scholar ID, 40 hex characters | `204E3073870FAE3D05BCBC2F6A8E263D9B72E776` | `204e3073870fae3d05bcbc2f6a8e263d9b72e776` |
| Corpus ID | `corpusid:276773135` | `CorpusId:276773135` |
| DOI | `DOI:10.1073/pnas.2401755122` | `DOI:10.1073/pnas.2401755122` |
| Bare DOI | `10.1073/pnas.2401755122` | `DOI:10.1073/pnas.2401755122` |
| `doi.org` link | `https://doi.org/10.1073/pnas.2401755122` | `DOI:10.1073/pnas.2401755122` |
| `doi.org` link with query string or fragment | `https://doi.org/10.1073/pnas.2401755122?utm_source=feed#abstract` | `DOI:10.1073/pnas.2401755122` |
| `dx.doi.org`, no scheme, percent-encoded slash | `dx.doi.org/10.1073%2Fpnas.2401755122` | `DOI:10.1073/pnas.2401755122` |
| `doi.org` link behind a prefix | `URL:https://doi.org/10.1073/pnas.2401755122` | `DOI:10.1073/pnas.2401755122` |
| arXiv | `ARXIV:1706.03762` | `ARXIV:1706.03762` |
| arXiv with a version | `arXiv:1706.03762v5` | `ARXIV:1706.03762` |
| Bare arXiv ID | `1706.03762v5` | `ARXIV:1706.03762` |
| Bare old-style arXiv ID | `hep-th/9711200v3` | `ARXIV:hep-th/9711200` |
| PubMed | `PMID:40030033` | `PMID:40030033` |
| PubMed Central | `PMCID:PMC11912454` | `PMCID:11912454` |
| Bare PMC ID | `PMC11912454` | `PMCID:11912454` |
| ACL Anthology | `ACL:N18-3011` | `ACL:N18-3011` |
| Microsoft Academic Graph | `MAG:2801930304` | `MAG:2801930304` |
| URL with prefix | `URL:https://arxiv.org/abs/1706.03762` | `URL:https://arxiv.org/abs/1706.03762` |
| Bare URL | `https://arxiv.org/abs/1706.03762v5` | `URL:https://arxiv.org/abs/1706.03762v5` |

- Prefixes are matched in any letter case. Spaces around the ID are removed;
  whitespace inside it is an error. An ID may be up to 512 characters long.
- A `doi.org` link is looked up by its DOI, and a version suffix is dropped from
  an arXiv ID, because Semantic Scholar resolves neither form as written.
- `URL:` IDs: the tool descriptions name semanticscholar.org, arxiv.org,
  aclweb.org, acm.org and biorxiv.org as the sites Semantic Scholar resolves.
  The server does not check the site. Any `http://` or `https://` address is
  sent on as a `URL:` ID and Semantic Scholar decides. A version inside an
  arxiv.org URL is left alone; both arxiv.org URLs above resolved when tried.
- An address with no `http://` or `https://` in front and no `URL:` prefix is
  recognised only for `doi.org` and `dx.doi.org`. A bare number is
  not an ID: write `CorpusId:276773135` or `PMID:40030033`. `CorpusId:`, `MAG:`,
  `PMID:` and `PMCID:` must be followed by digits.
- Tools that take a list of IDs normalise each one and drop duplicates, so
  `1706.03762v5` and `ARXIV:1706.03762` count once. `get_papers` reports
  unresolved IDs in `notFound` in the normalised form.
- `search_snippets` refuses an entry of `paper_ids` that contains a comma
  (`Invalid paper ID ...: values must be non-empty and must not contain commas.`).
- Author IDs are numeric (`1741101`). They come from `search_authors` or from
  the `authors` list of a paper.

## Choosing fields

Most tools take a `fields` list. Give it and you get those fields **instead of**
the default set, not in addition to it. Semantic Scholar always adds `paperId`
to a paper. The field names are Semantic Scholar's own; [Paper](tools.md#paper)
and [Author](tools.md#author) describe each one.

| Tools | Default fields |
| --- | --- |
| `get_paper`, `match_paper_title` | `paperId`, `title`, `abstract`, `year`, `venue`, `authors`, `citationCount`, `referenceCount`, `influentialCitationCount`, `publicationDate`, `publicationTypes`, `fieldsOfStudy`, `externalIds`, `openAccessPdf`, `url`, `tldr` |
| `search_papers`, `search_papers_bulk`, `get_papers`, `get_paper_recommendations`, `get_author_papers` | `paperId`, `title`, `year`, `venue`, `authors`, `citationCount`, `publicationDate`, `externalIds` |
| `get_paper_citations`, `get_paper_references` | `paperId`, `title`, `year`, `venue`, `authors`, `citationCount` for the paper, plus `isInfluential` and `intents` for the citation itself |
| `search_authors`, `get_author`, `get_paper_authors` | `authorId`, `name`, `affiliations`, `paperCount`, `citationCount`, `hIndex`, `url` |

`search_snippets` and the dataset tools have no `fields` argument.

- **Summaries.** Only `get_paper` and `match_paper_title` return the abstract by
  default. Elsewhere ask for it ("with abstracts"), which puts `abstract` in
  `fields`.
- **TLDR.** `tldr` is a machine-generated one-sentence summary, returned as an
  object with `model` and `text`. Only `search_papers`, `match_paper_title`,
  `get_paper` and `get_papers` accept it. The other paper tools reject it as
  an invalid `fields` value.
- **BibTeX.** Add `citationStyles` to `fields`, on any tool that returns
  papers. The entry is in `citationStyles.bibtex`
  ([example](#a-paper-by-doi-link-with-bibtex)).
- **Missing fields.** A field with no value is left out of the record, not
  sent as `null`. If you asked for `abstract` or `tldr` and it is absent,
  Semantic Scholar has none to give for that paper. Empty lists are kept
  (`"intents": []`), and so is a `null` inside a nested object such as
  `openAccessPdf`.
- **Extra fields.** Semantic Scholar sometimes returns more than was asked. In
  every `get_paper` and `get_papers` call made for this guide that asked for
  `tldr`, the result also held `authors` and `openAccessPdf`. The server passes such fields on.
- **Long author lists.** A paper in a list carries at most 20 authors, and
  `get_paper` or `match_paper_title` at most 100. A shortened list is marked
  `"authorsTruncated": true`; `get_paper_authors` pages through all of them.

## Paging

A result that has more to give includes `next`. Pass it back as `offset`. When
`next` is absent you have reached the end. Each call is one request to Semantic
Scholar, repeated only if it has to be [retried](#errors).

| Tool | `limit` (default) | `offset` | Notes |
| --- | --- | --- | --- |
| `search_papers` | 1 to 100 (10) | 0 to 998 | `total` is approximate |
| `search_papers_bulk` | 1 to 100 (10) | 0 to 999, within a batch | `total` is an estimate; `nextCursor` leads to the next batch |
| `get_paper_citations`, `get_paper_references` | 1 to 100 (10) | 0 to 1,000,000 | no `total` |
| `get_paper_authors` | 1 to 100 (25) | 0 to 1,000,000 | no `total` |
| `search_authors` | 1 to 100 (10) | 0 to 1,000,000 | `total` given |
| `get_author_papers` | 1 to 100 (20) | 0 to 1,000,000 | no `total`; not sorted by date or citations |
| `get_dataset_download_links` | 1 to 100 (10) | 0 to 10,000 | `fileCount` is the number of files |
| `get_dataset_diffs` | 1 to 20 (1) | 0 to 10,000 | `totalDiffs` is the number of diffs |

Not paged: `get_papers` (up to 100 IDs a call), `get_paper_recommendations`
(up to 20 positive and 20 negative examples, `limit` 1 to 100, default 10),
`search_snippets` (`limit` 1 to 20, default 5, and up to 100 `paper_ids`) and
`list_dataset_releases` (`limit` 1 to 500, default 20, newest first).

**`search_papers` stops at result 998.** Semantic Scholar requires
`offset + limit` to stay under 1000, so only the first 999 results (indexes 0
to 998) can be read, however large `total` is. The server shortens the last
page to fit: `offset` 950 with `limit` 100 asks for 49 papers. It leaves out
`next` when the next page would start at 999 or later. The schema admits
`offset` 999, but the tool refuses it with the "only reaches results 0-998"
error shown [below](#errors). To go further, narrow the search with filters or
use `search_papers_bulk`.

**`search_papers_bulk` pages in two steps.** Semantic Scholar answers each bulk
request with a batch of up to 1,000 papers, and the tool returns `limit` of
them starting at `offset`.

1. Inside a batch, pass `next` as `offset` and keep everything else the same,
   including any `cursor`.
2. When a page reaches the end of the batch, `next` is absent. If more batches
   exist the result has `nextCursor` instead: pass it as `cursor` with `offset`
   0 and the same `query`, `sort` and filters. With neither, you have it all.

## Filters

| Tool | `year` | `publication_date_or_year` | `fields_of_study` | `publication_types` | `venues` | `min_citation_count` | `open_access_only` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `search_papers` | yes | yes | yes | yes | yes | yes | yes |
| `search_papers_bulk` | yes | yes | yes | yes | yes | yes | yes |
| `search_snippets` | yes | yes | yes | no | yes | yes | no |
| `match_paper_title` | yes | no | no | no | no | no | no |
| `get_paper_citations` | no | yes | no | no | no | no | no |
| `get_author_papers` | no | yes | no | no | no | no | no |

No other tool has a filter, `get_paper_references` included. A filter given to
a tool that lacks it is an [unknown-argument error](#errors), never ignored.

- `year`: `2019`, `2016-2020`, `2010-` (2010 or later) or `-2015` (2015 or
  earlier). A JSON number is accepted too.
- `publication_date_or_year`: a date or a `start:end` range, each side `YYYY`,
  `YYYY-MM` or `YYYY-MM-DD` and either side optional: `2020-06`,
  `2019-03-05:2020-06-06`, `2015:`, `:2015`.
- `fields_of_study` and `publication_types`: lists of fixed values, such as
  `Environmental Science` or `Review`. A paper matches if it has any of the
  listed values. The allowed values are in the
  [`search_papers` arguments](tools.md#search_papers).
- `venues`: up to 20 names, each a full name or an ISO4 abbreviation, for
  example `Nature`. A name must not contain a comma.
- `min_citation_count`: a whole number, 0 or more. `open_access_only`: `true`
  keeps only papers that have a public PDF.

`search_papers` takes plain text with no special syntax; write a hyphenated
term with a space instead of the hyphen. `search_papers_bulk` takes a boolean
query over title and abstract. Terms are ANDed by default, `|` is OR, `-`
negates a term, `"..."` is an exact phrase, `*` is a prefix match and `( )`
group. The tool's own example and the call [below](#worked-examples) also put
a `+` between a phrase and a group:
`"canopy height" + (GEDI | lidar) -radar`. Results are ordered by `sort`:
`citationCount`, `publicationDate` or `paperId`, each with `:asc` or `:desc`
(default `citationCount:desc`).

## Worked examples

These are real calls made on 26 December 2026. A `//` comment marks where a
result was trimmed. Counts will have changed since.

### A relevance search

"Find papers on lidar forest canopy height from 2020 onwards" becomes
`search_papers` with these arguments, and this result:

```json
{"query": "lidar forest canopy height", "year": "2020-", "limit": 3}
```

```jsonc
{"total": 5857, "offset": 0, "next": 3,
 "papers": [
  {"paperId": "0e6ea469933adc4afcc62f2b63171311cf4c3509",
   "externalIds": {"DOI": "10.3390/rs18162787", "CorpusId": 291246760},
   "title": "Multi-Source Spaceborne LiDAR Forest Canopy Height Retrieval by Integrating GEDI and ICESat-2",
   "venue": "Remote Sensing", "year": 2026, "citationCount": 1, "publicationDate": "2026-08-18",
   "authors": [{"authorId": "2456524611", "name": "Hongyuan Zhang"}]}  // and 4 more authors
  // and 2 more papers
 ]}
```

### A paper by DOI link, with BibTeX

`get_paper` with a pasted `doi.org` link and a chosen set of fields:

```json
{"paper_id": "https://doi.org/10.1016/j.rse.2024.114534",
 "fields": ["title", "year", "venue", "citationCount", "abstract", "tldr", "citationStyles"]}
```

```jsonc
{"paperId": "eb5c0436fc9d1e392f7ab72ae7cb2c00a9ee9213",
 "title": "Mapping large-scale pantropical forest canopy height by integrating GEDI lidar and TanDEM-X InSAR data",
 "venue": "Remote Sensing of Environment", "year": 2025, "citationCount": 45,
 "openAccessPdf": {"url": "https://doi.org/10.1016/j.rse.2024.114534", "status": "HYBRID",
                   "license": "CCBY"},  // and a "disclaimer" text
 "citationStyles": {"bibtex": "@Article{Qi2025MappingLP,\n author = {W. Qi and J. Armston and ...},\n ...\n year = {2025}\n}\n"},  // authors and middle lines trimmed
 "authors": [{"authorId": "1904584", "name": "W. Qi"}]}  // and 9 more authors
```

`abstract` and `tldr` were requested, but Semantic Scholar returned neither for
this paper, so they are absent. `openAccessPdf` and `authors` were not
requested and came back anyway. The `bibtex` string is a complete entry, with
its line breaks written as `\n`.

### The most cited papers for a boolean query

`search_papers_bulk`:

```json
{"query": "\"canopy height\" + (GEDI | lidar) -radar", "sort": "citationCount:desc",
 "year": "2020-", "publication_types": ["JournalArticle"], "limit": 3,
 "fields": ["title", "year", "citationCount"]}
```

```jsonc
{"total": 784, "returned": 3, "offset": 0, "next": 3,
 "papers": [
  {"paperId": "d745e6ffb484bc8394f2d20734b27725d65493ef",
   "title": "A high-resolution canopy height model of the Earth", "year": 2022, "citationCount": 847}
  // and 2 more papers, with 486 and 282 citations
 ]}
```

### Recent citations of a paper

`get_paper_citations` for that most cited paper:

```json
{"paper_id": "d745e6ffb484bc8394f2d20734b27725d65493ef", "limit": 2, "include_contexts": true,
 "publication_date_or_year": "2026:", "fields": ["title", "year"]}
```

```jsonc
{"offset": 0, "next": 2,
 "papers": [
  {"paper": {"paperId": "924c79a419799d992cd21869cc7950b281b414c1",
             "title": "Local-scale bias in global products of forest aboveground biomass related to structural diversity and stand density",
             "year": 2027},
   "isInfluential": false, "intents": [], "contexts": []}
  // and 1 more citation
 ]}
```

Each item pairs the citing `paper` with facts about the citation itself.
Semantic Scholar returned no intents or contexts for these two, and gives both
the year 2027: a paper's year can lie ahead of the date it was indexed.

### Dataset releases

`list_dataset_releases` with `{"limit": 3}`:

```json
{"total": 211, "latest": "2026-12-22", "releases": ["2026-12-22", "2026-12-15", "2026-12-08"]}
```

## Datasets

Semantic Scholar publishes its whole corpus as bulk datasets, in dated
releases. Four tools describe them and hand out download links. None of them
downloads anything.

| Tool | What it returns | API key |
| --- | --- | --- |
| [`list_dataset_releases`](tools.md#list_dataset_releases) | Release IDs (dates), newest first, with `latest` and the `total` count | not required |
| [`get_dataset_release`](tools.md#get_dataset_release) | The name and description of each dataset in a release; `include_readme` adds schema and license text | not required |
| [`get_dataset_download_links`](tools.md#get_dataset_download_links) | Download URLs for the files of one dataset | **required** |
| [`get_dataset_diffs`](tools.md#get_dataset_diffs) | Update and delete files that take a dataset from one release to a later one | **required** |

A `release_id` is a date such as `2026-12-22`, or `latest` (the default).
**Download links are temporary pre-signed URLs.** Each one grants access to a
file by itself until it expires. Hand it straight to a download tool. Do not
paste it into an issue, a chat or a document. If a link has expired, call the
tool again for a fresh one. The tool describes the files as gzipped JSON
lines. A dataset has `fileCount` files, and the long URLs are paged with
`limit` and `offset`.

**Updating a copy you already hold.** Call `get_dataset_diffs` with the
`dataset_name`, the release you have as `start_release_id` (a date, not
`latest`) and the release you want as `end_release_id` (default `latest`). The
result lists one diff per pair of consecutive releases, `totalDiffs` in all,
one per call by default. Apply them in order. Records in `updateFiles` are
inserted or replaced by primary key; records in `deleteFiles` are removed.
Follow `next` until it is absent.

## Errors

A failed call is still an answer: a tool result marked `isError: true` whose
text starts with `Error executing tool`, the tool's name and a colon. The model
reads it and can usually correct itself. The texts below are the server's own.
The cause and fix for each one are in
[Troubleshooting](troubleshooting.md#requests-that-fail).

| Kind | Message (after the `Error executing tool ...:` prefix) |
| --- | --- |
| Not found | `Not found on Semantic Scholar (HTTP 404). Upstream message: Paper with id DOI:10.1234/this-doi-does-not-exist not found` |
| No title match | `No paper with a closely matching title was found. Try search_papers.` |
| Bad paper ID | `Unrecognized paper ID 'not-a-real-id'.` followed by the list of accepted forms, or `Invalid paper ID 'PMID:abc': PMID: must be followed by a valid identifier.` |
| Unknown argument | `unknown argument(s) 'minCitationCount', 'yr'. Valid arguments: fields, fields_of_study, limit, min_citation_count, offset, open_access_only, publication_date_or_year, publication_types, query, venues, year.` |
| Value out of range | `1 validation error for search_papersArguments`, then `limit` and `Input should be less than or equal to 100 [type=less_than_equal]` |
| Past the search window | `Relevance search only reaches results 0-998 (the API requires offset + limit under 1000), so offset 999 is out of range. Narrow the query with filters, or use search_papers_bulk.` |
| Rate limit, with a key | `Semantic Scholar rate limit exceeded (HTTP 429). The API key's rate limit was exceeded even after retries. Wait a few seconds and try again.` |
| Rate limit, no key | `Semantic Scholar rate limit exceeded (HTTP 429). No API key is configured, so requests share Semantic Scholar's public rate-limit pool, which is often exhausted. Try again later, or ask the operator to set SEMANTIC_SCHOLAR_API_KEY (request a key at https://www.semanticscholar.org/product/api#api-key).` |
| Timeout | `Semantic Scholar did not answer within 30 seconds. Try again later.` |
| Network | `Could not reach the Semantic Scholar API (network error). Try again later.` |
| Key required | `This operation requires a Semantic Scholar API key, and none is configured. Ask the operator of this server to set the SEMANTIC_SCHOLAR_API_KEY environment variable (request a key at https://www.semanticscholar.org/product/api#api-key).` |
| Key rejected | `Semantic Scholar rejected the configured API key (HTTP 403). Ask the operator of this server to check the SEMANTIC_SCHOLAR_API_KEY environment variable.` The number is 401 when that is what Semantic Scholar answered |
| Key demanded by Semantic Scholar | `Semantic Scholar requires an API key for this operation (HTTP 403), and none is configured.` followed by the same advice as "Key required" |
| Request refused | `Semantic Scholar rejected the request parameters (HTTP 400).` followed by `Upstream message:` and Semantic Scholar's reason, when it gives one |
| Other upstream fault | `Semantic Scholar returned an error (HTTP 500). Try again later.` followed by `Upstream message:` and Semantic Scholar's text, when it gives one |

- Bad IDs, unknown arguments and out-of-range values are caught before any
  request is sent, so they cost nothing against the rate limit.
- Before reporting a rate-limit, gateway (HTTP 502, 503, 504) or network
  error, the server has already tried again up to three times, waiting 1, 2
  and 4 seconds. A timeout is not retried. `SEMANTIC_SCHOLAR_MAX_RETRIES` and
  `SEMANTIC_SCHOLAR_TIMEOUT` change this; see the
  [README](../README.md#configuration).
- Rate-limit errors happen even with a key. In testing, each call that ended
  in one worked when repeated a few seconds later.
  `get_papers` fetches many papers in one request, where repeated `get_paper`
  calls use one each.
- The "operator" in these messages is whoever configured the server, usually
  you: see [API key](../README.md#api-key).
- Calling a tool name that does not exist gives a protocol error (JSON-RPC
  code -32602, `Unknown tool: 'no_such_tool'`), not a tool result.
