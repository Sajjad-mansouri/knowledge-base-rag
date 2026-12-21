import re
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

DOCUMENTS_DIR = Path(__file__).resolve().parents[1] / "datasets" / "documents"


def convert_markdown_to_docx(source_path: Path) -> Path:
    content = source_path.read_text(encoding="utf-8")
    document = Document()

    section = document.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    normal_style = document.styles["Normal"]
    normal_style.font.name = "Arial"
    normal_style.font.size = Pt(10)

    paragraph_lines: list[str] = []
    list_type: str | None = None

    def flush_paragraph() -> None:
        nonlocal paragraph_lines

        if paragraph_lines:
            text = " ".join(line.strip() for line in paragraph_lines)
            document.add_paragraph(text)
            paragraph_lines = []

    def flush_list() -> None:
        nonlocal list_type

        flush_paragraph()
        list_type = None

    for line in content.splitlines():
        stripped = line.strip()

        if not stripped:
            flush_list()
            continue

        heading_match = re.match(r"^(#{1,3})\s+(.+)$", stripped)

        if heading_match:
            flush_list()
            level = len(heading_match.group(1))
            document.add_heading(heading_match.group(2), level=level)
            continue

        bullet_match = re.match(r"^[-*]\s+(.+)$", stripped)
        numbered_match = re.match(r"^\d+\.\s+(.+)$", stripped)

        if bullet_match:
            flush_paragraph()
            list_type = "bullet"
            document.add_paragraph(
                bullet_match.group(1),
                style="List Bullet",
            )
            continue

        if numbered_match:
            flush_paragraph()
            list_type = "numbered"
            document.add_paragraph(
                numbered_match.group(1),
                style="List Number",
            )
            continue

        if list_type is not None:
            flush_list()

        paragraph_lines.append(stripped)

    flush_list()

    output_path = source_path.with_suffix(".docx")
    document.save(output_path)

    return output_path


def main() -> None:
    source_files = sorted(DOCUMENTS_DIR.glob("*.md"))

    if not source_files:
        raise SystemExit(f"No Markdown documents found in {DOCUMENTS_DIR}")

    for source_path in source_files:
        output_path = convert_markdown_to_docx(source_path)
        print(f"Created: {output_path.name}")


if __name__ == "__main__":
    main()
