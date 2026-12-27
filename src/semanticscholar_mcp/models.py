"""Output models for the tools.

Field names are Semantic Scholar's own (camelCase), so what a tool returns
matches the API documentation and the names accepted by each tool's `fields`
argument. Every data field is optional: Semantic Scholar only returns the
fields that were requested, and tools omit absent values instead of sending
nulls. Unknown extra fields are passed through rather than rejected, so an
upstream addition cannot break a tool.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Record(BaseModel):
    model_config = ConfigDict(extra="allow")


class AuthorRef(_Record):
    """An author as listed on a paper."""

    authorId: str | None = Field(
        default=None, description="Semantic Scholar author ID; omitted when the author has no profile"
    )
    name: str | None = Field(default=None, description="Author name")


class Paper(_Record):
    """A paper. Only the requested fields are present."""

    paperId: str | None = Field(default=None, description="Semantic Scholar paper ID (40-character hex)")
    corpusId: int | None = Field(default=None, description="Semantic Scholar numeric corpus ID")
    externalIds: dict[str, Any] | None = Field(
        default=None, description="Other identifiers, e.g. DOI, ArXiv, PubMed, ACL, DBLP"
    )
    url: str | None = Field(default=None, description="Paper page on semanticscholar.org")
    title: str | None = Field(default=None, description="Paper title")
    abstract: str | None = Field(
        default=None, description="Abstract; omitted when the publisher does not allow it to be shared"
    )
    venue: str | None = Field(default=None, description="Publication venue name")
    publicationVenue: dict[str, Any] | str | None = Field(
        default=None, description="Structured venue record (the recommendations API returns only its ID)"
    )
    year: int | None = Field(default=None, description="Publication year")
    referenceCount: int | None = Field(default=None, description="Number of papers this paper cites")
    citationCount: int | None = Field(default=None, description="Number of papers citing this paper")
    influentialCitationCount: int | None = Field(
        default=None, description="Citations judged highly influential"
    )
    isOpenAccess: bool | None = Field(default=None, description="Whether the paper is open access")
    openAccessPdf: dict[str, Any] | None = Field(
        default=None, description="Open-access PDF link, status and license"
    )
    fieldsOfStudy: list[str] | None = Field(default=None, description="High-level fields of study")
    s2FieldsOfStudy: list[dict[str, Any]] | None = Field(
        default=None, description="Fields of study with their source"
    )
    publicationTypes: list[str] | None = Field(
        default=None, description="e.g. JournalArticle, Review, Conference"
    )
    publicationDate: str | None = Field(default=None, description="Publication date, YYYY-MM-DD")
    journal: dict[str, Any] | None = Field(default=None, description="Journal name, volume and pages")
    citationStyles: dict[str, Any] | None = Field(
        default=None, description="Formatted citations; `bibtex` holds a BibTeX entry"
    )
    authors: list[AuthorRef] | None = Field(default=None, description="Authors, in order")
    authorsTruncated: bool | None = Field(
        default=None, description="True when `authors` was cut short; use get_paper_authors for the full list"
    )
    tldr: dict[str, Any] | None = Field(
        default=None, description="Machine-generated one-sentence summary (`text`)"
    )
    matchScore: float | None = Field(default=None, description="Title-match score (match_paper_title only)")


class Author(_Record):
    """An author profile. Only the requested fields are present."""

    authorId: str | None = Field(default=None, description="Semantic Scholar author ID")
    externalIds: dict[str, Any] | None = Field(
        default=None, description="Other identifiers, e.g. ORCID, DBLP"
    )
    url: str | None = Field(default=None, description="Author page on semanticscholar.org")
    name: str | None = Field(default=None, description="Author name")
    affiliations: list[str] | None = Field(default=None, description="Affiliations")
    homepage: str | None = Field(default=None, description="Author homepage")
    paperCount: int | None = Field(default=None, description="Number of papers")
    citationCount: int | None = Field(default=None, description="Total citations")
    hIndex: int | None = Field(default=None, description="h-index")


class PaperSearchResult(BaseModel):
    """One page of relevance-ranked paper search results."""

    total: int | None = Field(default=None, description="Approximate number of matching papers")
    offset: int = Field(description="Index of the first returned result")
    next: int | None = Field(
        default=None, description="Pass as `offset` to get the next page; absent on the last page"
    )
    papers: list[Paper] = Field(description="Matching papers, most relevant first")


class PaperBulkSearchResult(BaseModel):
    """The top of a sorted, boolean-query paper search."""

    total: int | None = Field(default=None, description="Estimated number of matching papers")
    returned: int = Field(description="Number of papers in `papers`")
    offset: int = Field(default=0, description="Index of the first returned paper within the current batch")
    next: int | None = Field(
        default=None,
        description="Pass as `offset` (same `cursor`) for the next page; absent at the end of a batch",
    )
    nextCursor: str | None = Field(
        default=None,
        description="Pass as `cursor` with `offset` 0 for the next batch of up to 1,000; absent when there is none",
    )
    papers: list[Paper] = Field(description="Matching papers in the requested sort order")


class PaperBatchResult(BaseModel):
    """Papers fetched by ID in one request."""

    papers: list[Paper] = Field(description="Papers that were found, in the order requested")
    notFound: list[str] = Field(description="Requested IDs that Semantic Scholar could not resolve")


class LinkedPaper(BaseModel):
    """A citation or reference edge together with the paper on its other end."""

    paper: Paper = Field(description="The citing paper (citations) or the cited paper (references)")
    isInfluential: bool | None = Field(
        default=None, description="Whether the citation is judged highly influential"
    )
    intents: list[str] | None = Field(
        default=None, description="Citation intents, e.g. background, methodology, result"
    )
    contexts: list[str] | None = Field(default=None, description="Sentences in which the citation appears")


class LinkedPapersResult(BaseModel):
    """One page of a paper's citations or references."""

    offset: int = Field(description="Index of the first returned item")
    next: int | None = Field(
        default=None, description="Pass as `offset` to get the next page; absent on the last page"
    )
    papers: list[LinkedPaper] = Field(description="Citing or cited papers")


class AuthorSearchResult(BaseModel):
    """One page of authors."""

    total: int | None = Field(default=None, description="Number of matching authors (author search only)")
    offset: int = Field(description="Index of the first returned author")
    next: int | None = Field(
        default=None, description="Pass as `offset` to get the next page; absent on the last page"
    )
    authors: list[Author] = Field(description="Authors")


class AuthorPapersResult(BaseModel):
    """One page of an author's papers."""

    offset: int = Field(description="Index of the first returned paper")
    next: int | None = Field(
        default=None, description="Pass as `offset` to get the next page; absent on the last page"
    )
    papers: list[Paper] = Field(description="Papers by the author")


class RecommendationResult(BaseModel):
    """Papers recommended from example papers."""

    papers: list[Paper] = Field(description="Recommended papers, best first")


class SnippetPaper(_Record):
    """The paper a text snippet was taken from."""

    corpusId: int | str | None = Field(
        default=None, description="Corpus ID; use as `CorpusId:<id>` with the paper tools"
    )
    title: str | None = Field(default=None, description="Paper title")
    authors: list[str | dict[str, Any]] | None = Field(default=None, description="Author names")
    openAccessInfo: dict[str, Any] | None = Field(default=None, description="License and open-access status")


class Snippet(BaseModel):
    """A passage of paper text matching a query."""

    score: float | None = Field(default=None, description="Relevance score")
    text: str | None = Field(default=None, description="The matching passage")
    snippetKind: str | None = Field(
        default=None, description="Where the text came from: title, abstract or body"
    )
    section: str | None = Field(default=None, description="Section heading, for body text")
    paper: SnippetPaper = Field(description="The source paper")


class SnippetSearchResult(BaseModel):
    """Text passages matching a query."""

    snippets: list[Snippet] = Field(description="Matching passages, best first")


class DatasetReleasesResult(BaseModel):
    """Available Semantic Scholar dataset releases."""

    total: int = Field(description="Number of releases that exist")
    latest: str | None = Field(default=None, description="ID of the most recent release")
    releases: list[str] = Field(description="Release IDs (date stamps), most recent first")


class DatasetSummary(BaseModel):
    """One dataset inside a release."""

    name: str = Field(description="Dataset name, e.g. papers, abstracts, citations")
    description: str | None = Field(default=None, description="What the dataset contains and its size")
    readme: str | None = Field(default=None, description="Documentation, schema and license terms")


class DatasetReleaseResult(BaseModel):
    """The datasets contained in one release."""

    releaseId: str | None = Field(default=None, description="Release ID (date stamp)")
    readme: str | None = Field(default=None, description="License and usage terms for the release")
    datasets: list[DatasetSummary] = Field(description="Datasets in the release")


class DatasetDownloadResult(BaseModel):
    """Download links for one dataset in one release."""

    name: str | None = Field(default=None, description="Dataset name")
    description: str | None = Field(default=None, description="What the dataset contains and its size")
    readme: str | None = Field(default=None, description="Documentation, schema and license terms")
    fileCount: int = Field(description="Total number of files in the dataset")
    offset: int = Field(description="Index of the first returned file URL")
    next: int | None = Field(
        default=None, description="Pass as `offset` to get more file URLs; absent when done"
    )
    files: list[str] = Field(
        description="Temporary pre-signed download URLs (gzipped JSON lines); they expire"
    )


class DatasetDiff(BaseModel):
    """Changes between two consecutive releases."""

    fromRelease: str | None = Field(default=None, description="Baseline release")
    toRelease: str | None = Field(default=None, description="Target release")
    updateFiles: list[str] = Field(description="Files of records to insert or replace, by primary key")
    deleteFiles: list[str] = Field(description="Files of records to delete")


class DatasetDiffsResult(BaseModel):
    """Incremental updates that bring a dataset from one release to another."""

    dataset: str | None = Field(default=None, description="Dataset name")
    startRelease: str | None = Field(default=None, description="Release currently held")
    endRelease: str | None = Field(default=None, description="Release being updated to")
    totalDiffs: int = Field(description="Number of diffs between the two releases")
    offset: int = Field(description="Index of the first returned diff")
    next: int | None = Field(default=None, description="Pass as `offset` to get more diffs; absent when done")
    diffs: list[DatasetDiff] = Field(description="Diffs to apply, in order")
