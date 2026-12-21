import json
from pathlib import Path

import pytest

from evaluation.common.dataset import (
    DATASET_VERSION,
    EvaluationDataset,
    EvaluationQuestion,
    load_dataset,
)


def _write_dataset(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _valid_dataset() -> dict:
    return {
        "version": DATASET_VERSION,
        "description": "Test evaluation dataset",
        "questions": [
            {
                "id": "db_001",
                "question": "What are ACID properties?",
                "type": "direct",
                "expected_sections": ["ACID Properties"],
                "expected_documents": ["database_transactions.md"],
            },
            {
                "id": "db_002",
                "question": "How do deadlocks affect retries?",
                "type": "multi_hop",
                "expected_sections": [
                    "Database Deadlocks",
                    "Transaction Retry Strategies",
                ],
                "expected_documents": ["database_transactions.md"],
            },
            {
                "id": "db_003",
                "question": "What is an unrelated concept?",
                "type": "unanswerable",
                "expected_sections": [],
                "expected_documents": [],
            },
        ],
    }


def test_load_dataset_returns_validated_dataclasses(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path / "dataset.json", _valid_dataset())

    dataset = load_dataset(path)

    assert isinstance(dataset, EvaluationDataset)
    assert dataset.version == DATASET_VERSION
    assert dataset.description == "Test evaluation dataset"
    assert len(dataset.questions) == 3

    question = dataset.questions[0]

    assert isinstance(question, EvaluationQuestion)
    assert question.id == "db_001"
    assert question.question_type == "direct"
    assert question.expected_sections == ("ACID Properties",)
    assert question.expected_documents == ("database_transactions.md",)


def test_load_dataset_reads_actual_evaluation_dataset() -> None:
    dataset = load_dataset()

    assert dataset.version == DATASET_VERSION
    assert len(dataset.questions) == 28
    assert len({question.id for question in dataset.questions}) == 28

    question_types = {question.question_type for question in dataset.questions}

    assert question_types == {"direct", "multi_hop", "unanswerable"}

    assert (
        sum(question.question_type == "direct" for question in dataset.questions) == 18
    )

    assert (
        sum(question.question_type == "multi_hop" for question in dataset.questions)
        == 7
    )

    assert (
        sum(question.question_type == "unanswerable" for question in dataset.questions)
        == 3
    )


def test_load_dataset_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="could not be read"):
        load_dataset(tmp_path / "missing.json")


def test_load_dataset_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "dataset.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(ValueError, match="could not be read"):
        load_dataset(path)


@pytest.mark.parametrize(
    "data",
    [
        [],
        None,
        "dataset",
        123,
    ],
)
def test_load_dataset_rejects_non_object_root(
    tmp_path: Path,
    data: object,
) -> None:
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="JSON object"):
        load_dataset(path)


def test_load_dataset_rejects_missing_top_level_field(tmp_path: Path) -> None:
    data = _valid_dataset()
    del data["description"]
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="missing or unexpected"):
        load_dataset(path)


def test_load_dataset_rejects_unexpected_top_level_field(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["extra"] = "value"
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="missing or unexpected"):
        load_dataset(path)


@pytest.mark.parametrize("version", [2, 0, True, "1", None])
def test_load_dataset_rejects_unsupported_version(
    tmp_path: Path,
    version: object,
) -> None:
    data = _valid_dataset()
    data["version"] = version
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="version"):
        load_dataset(path)


@pytest.mark.parametrize("description", ["", " ", None, 123])
def test_load_dataset_rejects_invalid_description(
    tmp_path: Path,
    description: object,
) -> None:
    data = _valid_dataset()
    data["description"] = description
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="description"):
        load_dataset(path)


@pytest.mark.parametrize("questions", [[], None, {}, "questions"])
def test_load_dataset_rejects_invalid_questions(
    tmp_path: Path,
    questions: object,
) -> None:
    data = _valid_dataset()
    data["questions"] = questions
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="at least one question"):
        load_dataset(path)


def test_load_dataset_rejects_duplicate_question_ids(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["questions"].append(data["questions"][0])
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="duplicate question IDs"):
        load_dataset(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", ""),
        ("id", None),
        ("question", ""),
        ("question", " "),
        ("question", None),
        ("type", "unknown"),
        ("type", None),
        ("expected_sections", None),
        ("expected_documents", None),
    ],
)
def test_load_dataset_rejects_invalid_question_fields(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    data = _valid_dataset()
    data["questions"][0][field] = value
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError):
        load_dataset(path)


@pytest.mark.parametrize(
    "filename",
    [
        "../database_transactions.md",
        "folder/database_transactions.md",
        r"folder\database_transactions.md",
        "database_transactions.pdf",
        "database_transactions.md\x00",
    ],
)
def test_load_dataset_rejects_invalid_document_filename(
    tmp_path: Path,
    filename: str,
) -> None:
    data = _valid_dataset()
    data["questions"][0]["expected_documents"] = [filename]
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="filename"):
        load_dataset(path)


def test_load_dataset_rejects_duplicate_expected_sections(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["questions"][0]["expected_sections"] = [
        "ACID Properties",
        "ACID Properties",
    ]
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="duplicate values"):
        load_dataset(path)


@pytest.mark.parametrize(
    "field",
    ["expected_sections", "expected_documents"],
)
def test_load_dataset_rejects_empty_expected_values(
    tmp_path: Path,
    field: str,
) -> None:
    data = _valid_dataset()
    data["questions"][0][field] = [" "]
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="non-empty string"):
        load_dataset(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("expected_sections", ["ACID Properties"]),
        ("expected_documents", ["database_transactions.md"]),
    ],
)
def test_load_dataset_rejects_expectations_for_unanswerable_question(
    tmp_path: Path,
    field: str,
    value: list[str],
) -> None:
    data = _valid_dataset()
    data["questions"][2][field] = value
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="Unanswerable"):
        load_dataset(path)


@pytest.mark.parametrize(
    "field",
    ["expected_sections", "expected_documents"],
)
def test_load_dataset_rejects_missing_expectations_for_answerable_question(
    tmp_path: Path,
    field: str,
) -> None:
    data = _valid_dataset()
    data["questions"][0][field] = []
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="Answerable"):
        load_dataset(path)


def test_load_dataset_rejects_non_object_question(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["questions"][0] = "invalid"
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="JSON object"):
        load_dataset(path)


def test_load_dataset_rejects_extra_question_field(
    tmp_path: Path,
) -> None:
    data = _valid_dataset()
    data["questions"][0]["extra"] = "value"
    path = _write_dataset(tmp_path / "dataset.json", data)

    with pytest.raises(ValueError, match="missing or unexpected"):
        load_dataset(path)
