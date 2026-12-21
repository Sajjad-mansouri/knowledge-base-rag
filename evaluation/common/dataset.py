import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DATASET_VERSION = 1
DATASET_PATH = Path(__file__).resolve().parents[1] / "datasets" / "retrieval.json"

QuestionType = Literal["direct", "multi_hop", "unanswerable"]
QUESTION_TYPES = frozenset({"direct", "multi_hop", "unanswerable"})


@dataclass(frozen=True, slots=True)
class EvaluationQuestion:
    """A validated question from the retrieval evaluation dataset."""

    id: str
    question: str
    question_type: QuestionType
    expected_sections: tuple[str, ...]
    expected_documents: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """A validated retrieval evaluation dataset."""

    version: int
    description: str
    questions: tuple[EvaluationQuestion, ...]


def _require_non_empty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Dataset field {field!r} must be a non-empty string.")

    return value


def _require_string_list(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"Dataset field {field!r} must be a list.")

    items = tuple(_require_non_empty_string(item, field) for item in value)

    if len(set(items)) != len(items):
        raise ValueError(f"Dataset field {field!r} contains duplicate values.")

    return items


def _validate_document_filenames(
    filenames: tuple[str, ...],
) -> None:
    for filename in filenames:
        if (
            not filename.endswith(".md")
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
        ):
            raise ValueError("Dataset contains an invalid expected document filename.")


def _parse_question(data: object) -> EvaluationQuestion:
    if not isinstance(data, dict):
        raise ValueError("Each evaluation question must be a JSON object.")

    required_fields = {
        "id",
        "question",
        "type",
        "expected_sections",
        "expected_documents",
    }

    if set(data) != required_fields:
        raise ValueError("Evaluation question contains missing or unexpected fields.")

    question_id = _require_non_empty_string(data["id"], "id")
    question = _require_non_empty_string(data["question"], "question")
    question_type = data["type"]

    if not isinstance(question_type, str) or question_type not in QUESTION_TYPES:
        raise ValueError("Evaluation question contains an invalid type.")

    expected_sections = _require_string_list(
        data["expected_sections"],
        "expected_sections",
    )
    expected_documents = _require_string_list(
        data["expected_documents"],
        "expected_documents",
    )

    _validate_document_filenames(expected_documents)

    if question_type == "unanswerable":
        if expected_sections or expected_documents:
            raise ValueError(
                "Unanswerable questions must not define expected sections or documents."
            )
    elif not expected_sections or not expected_documents:
        raise ValueError(
            "Answerable questions must define expected sections and documents."
        )

    return EvaluationQuestion(
        id=question_id,
        question=question,
        question_type=question_type,
        expected_sections=expected_sections,
        expected_documents=expected_documents,
    )


def load_dataset(path: Path = DATASET_PATH) -> EvaluationDataset:
    """Load and validate a retrieval evaluation dataset."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Evaluation dataset could not be read.") from exc

    if not isinstance(data, dict):
        raise ValueError("Evaluation dataset must be a JSON object.")

    required_fields = {"version", "description", "questions"}

    if set(data) != required_fields:
        raise ValueError("Evaluation dataset contains missing or unexpected fields.")

    version = data["version"]

    if isinstance(version, bool) or version != DATASET_VERSION:
        raise ValueError("Unsupported evaluation dataset version.")

    description = _require_non_empty_string(
        data["description"],
        "description",
    )

    raw_questions = data["questions"]

    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError("Evaluation dataset must contain at least one question.")

    questions = tuple(_parse_question(item) for item in raw_questions)
    question_ids = [question.id for question in questions]

    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Evaluation dataset contains duplicate question IDs.")

    return EvaluationDataset(
        version=version,
        description=description,
        questions=questions,
    )
