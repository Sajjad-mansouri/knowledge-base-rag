from pathlib import Path

import pytest

from knowledge_base_rag.documents.chunking import chunk_document
from knowledge_base_rag.documents.extraction import (
    ExtractedDocument,
    ExtractedPage,
    extract_docx,
)
from knowledge_base_rag.documents.normalization import normalize_document
from tests.evaluation.ground_truth import (
    ChunkSectionMatch,
    ChunkSpan,
    EvaluationChunk,
    EvaluationSection,
    SectionSpan,
    build_chunk_section_mapping,
    extract_sections,
    locate_chunk_spans,
    locate_section_spans,
    match_chunks_to_sections,
)


def test_extracts_level_two_sections() -> None:
    markdown = """\
# Document Title

Introduction text.

## First Section

First section content.

## Second Section

Second section content.
"""

    sections = extract_sections(markdown)

    assert sections == (
        EvaluationSection(
            title="First Section",
            content="First section content.",
        ),
        EvaluationSection(
            title="Second Section",
            content="Second section content.",
        ),
    )


def test_removes_numeric_prefix_from_section_titles() -> None:
    markdown = """\
## 1. Database Transactions

Transaction content.

## 2. ACID Properties

ACID content.

## 3. Isolation Levels

Isolation content.
"""

    sections = extract_sections(markdown)

    assert tuple(section.title for section in sections) == (
        "Database Transactions",
        "ACID Properties",
        "Isolation Levels",
    )


def test_preserves_subsection_content_without_heading_markers() -> None:
    markdown = """\
## ACID Properties

ACID describes four fundamental properties.

### Atomicity

All operations succeed or none are applied.

### Consistency

The database moves between valid states.
"""

    sections = extract_sections(markdown)

    assert len(sections) == 1
    assert sections[0].title == "ACID Properties"
    assert sections[0].content == (
        "ACID describes four fundamental properties. "
        "Atomicity "
        "All operations succeed or none are applied. "
        "Consistency "
        "The database moves between valid states."
    )


def test_removes_bullet_and_numbered_list_markers() -> None:
    markdown = """\
## Retry Strategies

A reliable retry strategy should:

- Retry transient errors.
- Limit the maximum number of attempts.
1. Use exponential backoff.
2. Start each retry with a fresh transaction.
"""

    sections = extract_sections(markdown)

    assert sections[0].content == (
        "A reliable retry strategy should: "
        "Retry transient errors. "
        "Limit the maximum number of attempts. "
        "Use exponential backoff. "
        "Start each retry with a fresh transaction."
    )


def test_ignores_content_before_first_section() -> None:
    markdown = """\
# Document Title

Content before the first section.

## First Section

Relevant content.
"""

    sections = extract_sections(markdown)

    assert sections == (
        EvaluationSection(
            title="First Section",
            content="Relevant content.",
        ),
    )


def test_returns_empty_tuple_when_no_sections_exist() -> None:
    markdown = """\
# Document Title

Some introductory content.
"""

    assert extract_sections(markdown) == ()


def test_preserves_empty_sections() -> None:
    markdown = """\
## Empty Section

## Non-empty Section

Some content.
"""

    sections = extract_sections(markdown)

    assert sections == (
        EvaluationSection(
            title="Empty Section",
            content="",
        ),
        EvaluationSection(
            title="Non-empty Section",
            content="Some content.",
        ),
    )


@pytest.mark.parametrize(
    "markdown",
    [
        "",
        "   ",
        "# Document Title",
    ],
)
def test_handles_empty_or_heading_only_documents(markdown: str) -> None:
    assert extract_sections(markdown) == ()


DOCUMENTS_DIR = Path(__file__).parent / "datasets" / "documents"


@pytest.mark.parametrize(
    ("filename", "expected_count"),
    [
        ("database_transactions.md", 8),
        ("distributed_systems.md", 12),
        ("redis_and_caching.md", 12),
    ],
)
def test_extracts_all_sections_from_evaluation_documents(
    filename: str,
    expected_count: int,
) -> None:
    markdown = (DOCUMENTS_DIR / filename).read_text(encoding="utf-8")

    sections = extract_sections(markdown)

    assert len(sections) == expected_count
    assert all(section.title and section.content for section in sections)
    assert len({section.title for section in sections}) == expected_count


def test_locates_section_spans() -> None:
    extracted_text = """\
First Section
First section content.

Second Section
Second section content.
"""

    sections = (
        EvaluationSection("First Section", "First section content."),
        EvaluationSection("Second Section", "Second section content."),
    )

    spans = locate_section_spans(extracted_text, sections)

    first_start = extracted_text.index("First Section")
    first_body_start = extracted_text.index("\n", first_start) + 1

    second_start = extracted_text.index("Second Section")
    second_body_start = extracted_text.index("\n", second_start) + 1

    assert spans == (
        SectionSpan(
            title="First Section",
            start=first_start,
            body_start=first_body_start,
            end=second_start,
        ),
        SectionSpan(
            title="Second Section",
            start=second_start,
            body_start=second_body_start,
            end=len(extracted_text),
        ),
    )


def test_returns_empty_tuple_when_no_sections_are_provided() -> None:
    assert locate_section_spans("Some extracted text.", ()) == ()


def test_raises_error_when_section_heading_is_missing() -> None:
    extracted_text = """\
First Section
First section content.
"""

    sections = (
        EvaluationSection("First Section", "First section content."),
        EvaluationSection("Missing Section", "Missing content."),
    )

    with pytest.raises(
        ValueError,
        match="Section heading not found in extracted text",
    ):
        locate_section_spans(extracted_text, sections)


@pytest.mark.parametrize(
    ("filename", "expected_count"),
    [
        ("database_transactions.docx", 8),
        ("distributed_systems.docx", 12),
        ("redis_and_caching.docx", 12),
    ],
)
def test_locates_all_sections_in_evaluation_documents(
    filename: str,
    expected_count: int,
) -> None:
    documents_dir = Path(__file__).parent / "datasets" / "documents"
    markdown_path = documents_dir / filename.replace(".docx", ".md")
    docx_path = documents_dir / filename

    sections = extract_sections(markdown_path.read_text(encoding="utf-8"))

    extracted = normalize_document(extract_docx(docx_path.read_bytes()))

    spans = locate_section_spans(extracted.full_text, sections)

    assert len(spans) == expected_count
    assert extracted.full_text[spans[0].start :].startswith(f"1. {spans[0].title}")
    assert spans[-1].end == len(extracted.full_text)
    assert all(span.start < span.body_start <= span.end for span in spans)
    for current, following in zip(spans, spans[1:], strict=False):
        assert current.start < current.body_start
        assert current.body_start <= current.end
        assert current.end == following.start

    assert all(span.start < span.end for span in spans)


class FakeTokenCounter:
    """Deterministic asynchronous token counter for evaluation tests."""

    async def count_tokens(self, text: str) -> int:
        return len(text.split())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename",
    [
        "database_transactions.docx",
        "distributed_systems.docx",
        "redis_and_caching.docx",
    ],
)
async def test_locates_all_chunks_in_evaluation_documents(
    filename: str,
) -> None:
    documents_dir = Path(__file__).parent / "datasets" / "documents"
    docx_path = documents_dir / filename

    extracted = normalize_document(extract_docx(docx_path.read_bytes()))

    chunks = await chunk_document(
        ExtractedDocument(
            pages=(
                ExtractedPage(
                    page_number=None,
                    text=extracted.full_text,
                ),
            )
        ),
        FakeTokenCounter(),
    )

    spans = locate_chunk_spans(extracted.full_text, chunks)

    assert len(spans) == len(chunks)

    for chunk, span in zip(chunks, spans, strict=True):
        assert span.chunk_index == chunk.chunk_index
        assert extracted.full_text[span.start : span.end] == chunk.content

    assert all(current.start < current.end for current in spans)

    for current, following in zip(spans, spans[1:], strict=False):
        assert current.start < following.start


def test_matches_chunks_using_minimum_section_body_coverage() -> None:
    section_spans = (
        SectionSpan(
            title="Database Transactions",
            start=0,
            body_start=21,
            end=121,
        ),
    )
    chunk_spans = (
        ChunkSpan(chunk_index=0, start=0, end=30),
        ChunkSpan(chunk_index=1, start=21, end=30),
        ChunkSpan(chunk_index=2, start=21, end=31),
    )

    matches = match_chunks_to_sections(section_spans, chunk_spans)

    assert matches == (
        ChunkSectionMatch(
            chunk_index=0,
            section_titles=(),
        ),
        ChunkSectionMatch(
            chunk_index=1,
            section_titles=(),
        ),
        ChunkSectionMatch(
            chunk_index=2,
            section_titles=("Database Transactions",),
        ),
    )


def test_matches_one_chunk_to_multiple_sections() -> None:
    section_spans = (
        SectionSpan(
            title="Database Transactions",
            start=0,
            body_start=21,
            end=71,
        ),
        SectionSpan(
            title="Isolation Levels",
            start=71,
            body_start=87,
            end=137,
        ),
    )
    chunk_spans = (ChunkSpan(chunk_index=0, start=21, end=137),)

    matches = match_chunks_to_sections(section_spans, chunk_spans)

    assert matches == (
        ChunkSectionMatch(
            chunk_index=0,
            section_titles=(
                "Database Transactions",
                "Isolation Levels",
            ),
        ),
    )


@pytest.mark.parametrize("minimum_coverage", [0, -0.1, 1.1])
def test_rejects_invalid_minimum_coverage(minimum_coverage: float) -> None:
    with pytest.raises(
        ValueError,
        match="Minimum coverage must be greater than 0 and at most 1",
    ):
        match_chunks_to_sections(
            section_spans=(),
            chunk_spans=(),
            minimum_coverage=minimum_coverage,
        )


def test_does_not_match_chunks_to_empty_sections() -> None:
    section_spans = (
        SectionSpan(
            title="Empty Section",
            start=0,
            body_start=14,
            end=14,
        ),
    )
    chunk_spans = (ChunkSpan(chunk_index=0, start=0, end=14),)

    matches = match_chunks_to_sections(section_spans, chunk_spans)

    assert matches == (
        ChunkSectionMatch(
            chunk_index=0,
            section_titles=(),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename",
    [
        "database_transactions.docx",
        "distributed_systems.docx",
        "redis_and_caching.docx",
    ],
)
async def test_matches_all_evaluation_sections_to_chunks(
    filename: str,
) -> None:
    documents_dir = Path(__file__).parent / "datasets" / "documents"
    markdown_path = documents_dir / filename.replace(".docx", ".md")
    docx_path = documents_dir / filename

    sections = extract_sections(markdown_path.read_text(encoding="utf-8"))
    extracted = normalize_document(extract_docx(docx_path.read_bytes()))

    chunks = await chunk_document(
        ExtractedDocument(
            pages=(
                ExtractedPage(
                    page_number=None,
                    text=extracted.full_text,
                ),
            )
        ),
        FakeTokenCounter(),
    )

    section_spans = locate_section_spans(extracted.full_text, sections)
    chunk_spans = locate_chunk_spans(extracted.full_text, chunks)

    matches = match_chunks_to_sections(section_spans, chunk_spans)

    matched_titles = {title for match in matches for title in match.section_titles}

    expected_titles = {section.title for section in sections}

    assert matched_titles == expected_titles


def test_builds_chunk_section_mapping() -> None:
    extracted_text = """\
First Section
First section content.

Second Section
Second section content.
"""

    sections = (
        EvaluationSection("First Section", "First section content."),
        EvaluationSection("Second Section", "Second section content."),
    )
    chunks = (
        EvaluationChunk(
            chunk_index=0,
            content="First Section\nFirst section content.",
        ),
        EvaluationChunk(
            chunk_index=1,
            content="Second Section\nSecond section content.",
        ),
    )

    mapping = build_chunk_section_mapping(
        extracted_text=extracted_text,
        sections=sections,
        chunks=chunks,
    )

    assert mapping == {
        0: ("First Section",),
        1: ("Second Section",),
    }


def test_maps_one_chunk_to_multiple_sections() -> None:
    extracted_text = """\
First Section
First section content.

Second Section
Second section content.
"""

    sections = (
        EvaluationSection("First Section", "First section content."),
        EvaluationSection("Second Section", "Second section content."),
    )
    chunks = (
        EvaluationChunk(
            chunk_index=0,
            content=extracted_text,
        ),
    )

    mapping = build_chunk_section_mapping(
        extracted_text=extracted_text,
        sections=sections,
        chunks=chunks,
    )

    assert mapping == {
        0: ("First Section", "Second Section"),
    }


def test_rejects_chunk_not_found_in_extracted_text() -> None:
    sections = (EvaluationSection("First Section", "First section content."),)
    chunks = (EvaluationChunk(chunk_index=0, content="Unknown chunk content."),)

    with pytest.raises(ValueError, match="Chunk content not found"):
        build_chunk_section_mapping(
            extracted_text="First Section\nFirst section content.",
            sections=sections,
            chunks=chunks,
        )


def test_locates_section_spans_with_numbered_headings() -> None:
    extracted_text = """\
Database Transactions and Concurrency
1. Database Transactions
Transaction content.
2. ACID Properties
ACID content.
3. Transaction Isolation Levels
Isolation content.
"""

    sections = (
        EvaluationSection(
            title="Database Transactions",
            content="Transaction content.",
        ),
        EvaluationSection(
            title="ACID Properties",
            content="ACID content.",
        ),
        EvaluationSection(
            title="Transaction Isolation Levels",
            content="Isolation content.",
        ),
    )

    spans = locate_section_spans(extracted_text, sections)

    assert tuple(span.title for span in spans) == (
        "Database Transactions",
        "ACID Properties",
        "Transaction Isolation Levels",
    )

    for span, expected_content in zip(
        spans,
        (
            "Transaction content.",
            "ACID content.",
            "Isolation content.",
        ),
        strict=True,
    ):
        assert extracted_text[span.body_start : span.end].strip() == (expected_content)
