import re
from dataclasses import dataclass
from uuid import UUID

from knowledge_base_rag.documents.chunking import DocumentChunk
from knowledge_base_rag.documents.normalization import normalize_text


@dataclass(frozen=True, slots=True)
class EvaluationSection:
    """A section extracted from a Markdown evaluation document."""

    title: str
    content: str


@dataclass(frozen=True, slots=True)
class SectionSpan:
    """Character offsets of a section within extracted document text."""

    title: str
    start: int
    body_start: int
    end: int


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    """Character offsets of a chunk within extracted document text."""

    chunk_index: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class EvaluationChunk:
    """A persisted document chunk used for retrieval evaluation."""

    chunk_index: int
    content: str
    chunk_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ChunkSectionMatch:
    """Sections whose content is represented in a document chunk."""

    chunk_index: int
    section_titles: tuple[str, ...]


SECTION_HEADING_PATTERN = re.compile(r"^##\s+(.+?)\s*$")
OTHER_HEADING_PATTERN = re.compile(r"^#{1,6}\s+")
LIST_MARKER_PATTERN = re.compile(r"^(?:[-*]\s+|\d+\.\s+)")


def extract_sections(markdown: str) -> tuple[EvaluationSection, ...]:
    """Extract level-two sections and their content from Markdown."""

    sections: list[EvaluationSection] = []
    current_title: str | None = None
    current_lines: list[str] = []

    def flush_section() -> None:
        if current_title is None:
            return

        content_lines = []

        for line in current_lines:
            stripped = line.strip()

            if not stripped:
                content_lines.append("")
                continue

            if OTHER_HEADING_PATTERN.match(stripped):
                stripped = OTHER_HEADING_PATTERN.sub("", stripped, count=1)
            else:
                stripped = LIST_MARKER_PATTERN.sub("", stripped, count=1)

            content_lines.append(stripped)

        content = normalize_text(" ".join(line for line in content_lines if line))

        sections.append(
            EvaluationSection(
                title=current_title,
                content=content,
            )
        )

    for line in markdown.splitlines():
        heading_match = SECTION_HEADING_PATTERN.match(line.strip())

        if heading_match:
            flush_section()
            current_title = re.sub(
                r"^\d+\.\s+",
                "",
                heading_match.group(1).strip(),
            )
            current_lines = []
            continue

        if current_title is not None:
            current_lines.append(line)

    flush_section()

    return tuple(sections)


def locate_section_spans(
    extracted_text: str,
    sections: tuple[EvaluationSection, ...],
) -> tuple[SectionSpan, ...]:
    """Locate section boundaries in normalized extracted document text."""

    spans: list[SectionSpan] = []
    search_position = 0

    for index, section in enumerate(sections):
        pattern = re.compile(
            rf"(?m)^[ \t]*(?:\d+\.\s+)?{re.escape(section.title)}[ \t]*$"
        )
        match = pattern.search(extracted_text, search_position)

        if match is None:
            raise ValueError(
                f"Section heading not found in extracted text: {section.title!r}"
            )

        next_start = len(extracted_text)

        if index + 1 < len(sections):
            next_section = sections[index + 1]
            next_pattern = re.compile(
                rf"(?m)^[ \t]*(?:\d+\.\s+)?{re.escape(next_section.title)}[ \t]*$"
            )
            next_match = next_pattern.search(extracted_text, match.end())

            if next_match is None:
                raise ValueError(
                    "Section heading not found in extracted text: "
                    f"{next_section.title!r}"
                )

            next_start = next_match.start()

        body_start = match.end()

        if body_start < len(extracted_text) and extracted_text[body_start] == "\n":
            body_start += 1

        spans.append(
            SectionSpan(
                title=section.title,
                start=match.start(),
                body_start=body_start,
                end=next_start,
            )
        )

        search_position = match.end()

    return tuple(spans)


def locate_chunk_spans(
    extracted_text: str,
    chunks: tuple[DocumentChunk, ...],
) -> tuple[ChunkSpan, ...]:
    """Locate chunk boundaries in normalized extracted document text."""

    spans: list[ChunkSpan] = []
    search_position = 0

    for chunk in chunks:
        start = extracted_text.find(chunk.content, search_position)

        if start == -1:
            raise ValueError(
                f"Chunk content not found in extracted text: "
                f"chunk_index={chunk.chunk_index}"
            )

        end = start + len(chunk.content)

        spans.append(
            ChunkSpan(
                chunk_index=chunk.chunk_index,
                start=start,
                end=end,
            )
        )

        search_position = start + 1

    return tuple(spans)


def match_chunks_to_sections(
    section_spans: tuple[SectionSpan, ...],
    chunk_spans: tuple[ChunkSpan, ...],
    minimum_coverage: float = 0.1,
) -> tuple[ChunkSectionMatch, ...]:
    """Match chunks to sections based on section-body coverage."""

    if not 0 < minimum_coverage <= 1:
        raise ValueError("Minimum coverage must be greater than 0 and at most 1.")

    matches: list[ChunkSectionMatch] = []

    for chunk in chunk_spans:
        matched_sections: list[str] = []

        for section in section_spans:
            body_length = section.end - section.body_start

            if body_length <= 0:
                continue

            overlap = max(
                0,
                min(chunk.end, section.end) - max(chunk.start, section.body_start),
            )
            coverage = overlap / body_length

            if coverage >= minimum_coverage:
                matched_sections.append(section.title)

        matches.append(
            ChunkSectionMatch(
                chunk_index=chunk.chunk_index,
                section_titles=tuple(matched_sections),
            )
        )

    return tuple(matches)


def build_chunk_section_mapping(
    extracted_text: str,
    sections: tuple[EvaluationSection, ...],
    chunks: tuple[EvaluationChunk, ...],
    minimum_coverage: float = 0.1,
) -> dict[int, tuple[str, ...]]:
    """Build a mapping from persisted chunk indexes to covered sections."""

    document_chunks = tuple(
        DocumentChunk(
            content=chunk.content,
            chunk_index=chunk.chunk_index,
            page_number=None,
            token_count=0,
        )
        for chunk in chunks
    )

    section_spans = locate_section_spans(extracted_text, sections)
    chunk_spans = locate_chunk_spans(extracted_text, document_chunks)

    matches = match_chunks_to_sections(
        section_spans=section_spans,
        chunk_spans=chunk_spans,
        minimum_coverage=minimum_coverage,
    )

    return {match.chunk_index: match.section_titles for match in matches}
