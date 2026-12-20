import json
from pathlib import Path

import pytest

from tests.evaluation.answer_dataset import (
    ANSWER_DATASET_VERSION,
    AnswerEvaluationCase,
    load_answer_dataset,
    validate_answer_dataset_references,
)
from tests.evaluation.dataset import EvaluationDataset, load_dataset


def _valid_dataset() -> dict:
    return {
        "version": ANSWER_DATASET_VERSION,
        "description": "Backend Engineering Answer Evaluation Dataset",
        "answers": [
            {
                "question_id": "db_001",
                "reference_answer": "ACID consists of four properties.",
                "required_facts": ["Atomicity", "Consistency"],
                "expected_behavior": "answer",
                "expected_source_documents": ["database_transactions.md"],
            },
            {
                "question_id": "db_006",
                "reference_answer": None,
                "required_facts": [],
                "expected_behavior": "abstain",
                "expected_source_documents": [],
            },
        ],
    }


def _write_dataset(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "answers.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _load_matching_retrieval_dataset(
    question_ids: set[str],
) -> EvaluationDataset:
    dataset = load_dataset()

    return EvaluationDataset(
        version=dataset.version,
        description=dataset.description,
        questions=tuple(
            question for question in dataset.questions if question.id in question_ids
        ),
    )


def test_load_answer_dataset_returns_valid_dataset(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path, _valid_dataset())

    dataset = load_answer_dataset(path)

    assert dataset.version == ANSWER_DATASET_VERSION
    assert len(dataset.answers) == 2

    answer_case, abstain_case = dataset.answers

    assert answer_case == AnswerEvaluationCase(
        question_id="db_001",
        reference_answer="ACID consists of four properties.",
        required_facts=("Atomicity", "Consistency"),
        expected_behavior="answer",
        expected_source_documents=("database_transactions.md",),
    )
    assert abstain_case.expected_behavior == "abstain"
    assert abstain_case.reference_answer is None


def test_load_answer_dataset_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "answers.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(ValueError, match="could not be read"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"

    with pytest.raises(ValueError, match="could not be read"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_non_object_root(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path, [])

    with pytest.raises(ValueError, match="must be a JSON object"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_unexpected_top_level_fields(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["unexpected"] = True
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="missing or unexpected fields"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_unsupported_version(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["version"] = 2
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="Unsupported"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_empty_answers(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"] = []
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="at least one answer"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_duplicate_question_ids(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"].append(data["answers"][0])
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="duplicate question IDs"):
        load_answer_dataset(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("question_id", ""),
        ("question_id", "  "),
        ("expected_behavior", "unknown"),
        ("required_facts", "Atomicity"),
        ("expected_source_documents", "database_transactions.md"),
        ("reference_answer", ""),
    ],
)
def test_load_answer_dataset_rejects_invalid_case_fields(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    data = _valid_dataset()
    data["answers"][0][field] = value
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError):
        load_answer_dataset(path)


@pytest.mark.parametrize(
    "filename",
    [
        "../database_transactions.md",
        "folder/database_transactions.md",
        "folder\\database_transactions.md",
        "database_transactions.txt",
    ],
)
def test_load_answer_dataset_rejects_invalid_document_filename(
    tmp_path: Path,
    filename: str,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["expected_source_documents"] = [filename]
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="invalid expected document filename"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_answer_without_required_facts(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["required_facts"] = []
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="must define required facts"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_answer_without_source_documents(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["expected_source_documents"] = []
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="must define required facts"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_abstention_with_reference_answer(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][1]["reference_answer"] = "Some answer"
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="must not define a reference answer"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_abstention_with_required_facts(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][1]["required_facts"] = ["Some fact"]
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="must not define required facts"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_abstention_with_source_documents(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][1]["expected_source_documents"] = ["database_transactions.md"]
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="must not define required facts"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_duplicate_required_facts(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["required_facts"] = ["Atomicity", "Atomicity"]
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="duplicate values"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_duplicate_source_documents(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["expected_source_documents"] = [
        "database_transactions.md",
        "database_transactions.md",
    ]
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="duplicate values"):
        load_answer_dataset(path)


def test_load_answer_dataset_rejects_empty_document_filename(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["expected_source_documents"] = [""]
    path = _write_dataset(tmp_path, data)

    with pytest.raises(ValueError, match="must be a non-empty string"):
        load_answer_dataset(path)


def test_validate_answer_dataset_references_accepts_existing_question_ids(
    tmp_path: Path,
) -> None:
    answer_path = _write_dataset(tmp_path, _valid_dataset())
    answer_dataset = load_answer_dataset(answer_path)

    question_ids = {answer.question_id for answer in answer_dataset.answers}
    retrieval_dataset = _load_matching_retrieval_dataset(question_ids)

    validate_answer_dataset_references(answer_dataset, retrieval_dataset)


def test_validate_answer_dataset_references_rejects_unknown_question_id(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["question_id"] = "unknown_001"

    answer_path = _write_dataset(tmp_path, data)
    answer_dataset = load_answer_dataset(answer_path)

    question_ids = {answer.question_id for answer in answer_dataset.answers}
    retrieval_dataset = _load_matching_retrieval_dataset(question_ids)

    with pytest.raises(ValueError, match="unknown question ID"):
        validate_answer_dataset_references(answer_dataset, retrieval_dataset)


def test_validate_answer_dataset_references_rejects_missing_answer_question(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"] = data["answers"][:1]

    answer_path = _write_dataset(tmp_path, data)
    answer_dataset = load_answer_dataset(answer_path)
    retrieval_dataset = load_dataset()

    with pytest.raises(ValueError, match="missing question IDs"):
        validate_answer_dataset_references(answer_dataset, retrieval_dataset)


def test_validate_answer_dataset_references_rejects_behavior_mismatch(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["expected_behavior"] = "abstain"
    data["answers"][0]["reference_answer"] = None
    data["answers"][0]["required_facts"] = []
    data["answers"][0]["expected_source_documents"] = []

    answer_path = _write_dataset(tmp_path, data)
    answer_dataset = load_answer_dataset(answer_path)
    question_ids = {answer.question_id for answer in answer_dataset.answers}
    retrieval_dataset = _load_matching_retrieval_dataset(question_ids)

    with pytest.raises(ValueError, match="expected behavior mismatch"):
        validate_answer_dataset_references(answer_dataset, retrieval_dataset)


def test_validate_answer_dataset_references_rejects_document_mismatch(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["answers"][0]["expected_source_documents"] = ["distributed_systems.md"]

    answer_path = _write_dataset(tmp_path, data)
    answer_dataset = load_answer_dataset(answer_path)
    question_ids = {answer.question_id for answer in answer_dataset.answers}
    retrieval_dataset = _load_matching_retrieval_dataset(question_ids)

    with pytest.raises(ValueError, match="expected source documents mismatch"):
        validate_answer_dataset_references(answer_dataset, retrieval_dataset)
