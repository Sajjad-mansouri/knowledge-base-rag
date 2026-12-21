import json
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

MANIFEST_VERSION = 1


def load_manifest(path: Path) -> dict[str, UUID]:
    """Load and validate the evaluation document manifest."""

    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Evaluation manifest could not be read.") from exc

    if not isinstance(data, dict):
        raise ValueError("Evaluation manifest must be a JSON object.")

    if isinstance(data.get("version"), bool) or data.get("version") != MANIFEST_VERSION:
        raise ValueError("Unsupported evaluation manifest version.")

    documents = data.get("documents")

    if not isinstance(documents, dict):
        raise ValueError("Evaluation manifest documents must be an object.")

    result: dict[str, UUID] = {}

    for filename, document_id in documents.items():
        if (
            not isinstance(filename, str)
            or not filename.endswith(".docx")
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
        ):
            raise ValueError("Evaluation manifest contains an invalid filename.")

        if not isinstance(document_id, str):
            raise ValueError("Evaluation manifest contains an invalid document ID.")

        try:
            result[filename] = UUID(document_id)
        except ValueError as exc:
            raise ValueError(
                "Evaluation manifest contains an invalid document ID."
            ) from exc

    if len(set(result.values())) != len(result):
        raise ValueError("Evaluation manifest contains duplicate document IDs.")

    return result


def save_manifest(path: Path, documents: Mapping[str, UUID]) -> None:
    """Validate and atomically save the evaluation document manifest."""

    for filename, document_id in documents.items():
        if (
            not isinstance(filename, str)
            or not filename.endswith(".docx")
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
        ):
            raise ValueError("Evaluation manifest contains an invalid filename.")

        if not isinstance(document_id, UUID):
            raise ValueError("Evaluation manifest contains an invalid document ID.")

    if len(set(documents.values())) != len(documents):
        raise ValueError("Evaluation manifest contains duplicate document IDs.")

    data = {
        "version": MANIFEST_VERSION,
        "documents": {
            filename: str(document_id)
            for filename, document_id in sorted(documents.items())
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")

    try:
        temporary_path.write_text(
            json.dumps(data, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
