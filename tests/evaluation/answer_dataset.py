import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tests.evaluation.dataset import EvaluationDataset

ANSWER_DATASET_VERSION = 1
ANSWER_DATASET_PATH = Path(__file__).parent / "datasets" / "answers.json"

ExpectedBehavior = Literal["answer", "abstain"]
EXPECTED_BEHAVIORS = frozenset({"answer", "abstain"})


@dataclass(frozen=True, slots=True)
class AnswerEvaluationCase:
    """A reference answer and evaluation expectations for one question."""

    question_id: str
    reference_answer: str | None
    required_facts: tuple[str, ...]
    expected_behavior: ExpectedBehavior
    expected_source_documents: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AnswerEvaluationDataset:
    """A validated answer evaluation dataset."""

    version: int
    description: str
    answers: tuple[AnswerEvaluationCase, ...]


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


def _validate_document_filenames(filenames: tuple[str, ...]) -> None:
    for filename in filenames:
        if (
            not filename.endswith(".md")
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
            or "\x00" in filename
        ):
            raise ValueError("Dataset contains an invalid expected document filename.")


def _parse_answer(data: object) -> AnswerEvaluationCase:
    if not isinstance(data, dict):
        raise ValueError("Each answer evaluation case must be a JSON object.")

    required_fields = {
        "question_id",
        "reference_answer",
        "required_facts",
        "expected_behavior",
        "expected_source_documents",
    }

    if set(data) != required_fields:
        raise ValueError(
            "Answer evaluation case contains missing or unexpected fields."
        )

    question_id = _require_non_empty_string(data["question_id"], "question_id")
    reference_answer = data["reference_answer"]
    expected_behavior = data["expected_behavior"]

    if expected_behavior not in EXPECTED_BEHAVIORS:
        raise ValueError(
            "Answer evaluation case contains an invalid expected behavior."
        )

    if expected_behavior == "answer":
        reference_answer = _require_non_empty_string(
            reference_answer,
            "reference_answer",
        )
    elif reference_answer is not None:
        raise ValueError("Abstention cases must not define a reference answer.")

    required_facts = _require_string_list(data["required_facts"], "required_facts")
    expected_source_documents = _require_string_list(
        data["expected_source_documents"],
        "expected_source_documents",
    )

    _validate_document_filenames(expected_source_documents)

    if expected_behavior == "answer":
        if not required_facts or not expected_source_documents:
            raise ValueError(
                "Answer cases must define required facts and expected source documents."
            )
    elif required_facts or expected_source_documents:
        raise ValueError(
            "Abstention cases must not define required facts or source documents."
        )

    return AnswerEvaluationCase(
        question_id=question_id,
        reference_answer=reference_answer,
        required_facts=required_facts,
        expected_behavior=expected_behavior,
        expected_source_documents=expected_source_documents,
    )


def load_answer_dataset(
    path: Path = ANSWER_DATASET_PATH,
) -> AnswerEvaluationDataset:
    """Load and validate an answer evaluation dataset."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Answer evaluation dataset could not be read.") from exc

    if not isinstance(data, dict):
        raise ValueError("Answer evaluation dataset must be a JSON object.")

    required_fields = {"version", "description", "answers"}

    if set(data) != required_fields:
        raise ValueError(
            "Answer evaluation dataset contains missing or unexpected fields."
        )

    version = data["version"]

    if isinstance(version, bool) or version != ANSWER_DATASET_VERSION:
        raise ValueError("Unsupported answer evaluation dataset version.")

    description = _require_non_empty_string(data["description"], "description")
    raw_answers = data["answers"]

    if not isinstance(raw_answers, list) or not raw_answers:
        raise ValueError("Answer evaluation dataset must contain at least one answer.")

    answers = tuple(_parse_answer(item) for item in raw_answers)
    question_ids = [answer.question_id for answer in answers]

    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Answer evaluation dataset contains duplicate question IDs.")

    return AnswerEvaluationDataset(
        version=version,
        description=description,
        answers=answers,
    )


def validate_answer_dataset_references(
    answer_dataset: AnswerEvaluationDataset,
    retrieval_dataset: EvaluationDataset,
) -> None:
    """Ensure every answer case references an existing retrieval question."""

    retrieval_question_ids = {question.id for question in retrieval_dataset.questions}

    for answer in answer_dataset.answers:
        if answer.question_id not in retrieval_question_ids:
            raise ValueError(
                f"Answer evaluation references unknown question ID: "
                f"{answer.question_id!r}."
            )
