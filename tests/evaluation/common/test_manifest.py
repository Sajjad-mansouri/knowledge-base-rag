import json
from pathlib import Path
from uuid import uuid4

import pytest

from evaluation.common.manifest import (
    MANIFEST_VERSION,
    load_manifest,
    save_manifest,
)


def test_load_manifest_returns_empty_mapping_when_file_does_not_exist(
    tmp_path,
):
    assert load_manifest(tmp_path / "manifest.json") == {}


def test_save_and_load_manifest_round_trip(tmp_path):
    path = tmp_path / "manifest.json"
    documents = {
        "database_transactions.docx": uuid4(),
        "distributed_systems.docx": uuid4(),
    }

    save_manifest(path, documents)

    assert load_manifest(path) == documents


def test_save_manifest_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "manifest.json"

    save_manifest(path, {})

    assert path.is_file()
    assert load_manifest(path) == {}


def test_manifest_contains_expected_json_structure(tmp_path):
    path = tmp_path / "manifest.json"
    document_id = uuid4()

    save_manifest(path, {"database_transactions.docx": document_id})

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data == {
        "version": MANIFEST_VERSION,
        "documents": {
            "database_transactions.docx": str(document_id),
        },
    }


@pytest.mark.parametrize(
    "content",
    [
        "{invalid json",
        "[]",
        '{"version": 999, "documents": {}}',
        '{"version": 1, "documents": []}',
        '{"version": 1}',
        '{"version": 1, "documents": {"../outside.docx": "'
        '00000000-0000-0000-0000-000000000001"}}',
        '{"version": 1, "documents": {"document.docx": "invalid-uuid"}}',
        '{"version": 1, "documents": {"document.pdf": "'
        '00000000-0000-0000-0000-000000000001"}}',
        '{"version": 1, "documents": {"nested\\\\document.docx": "'
        '00000000-0000-0000-0000-000000000001"}}',
        '{"version": 1, "documents": {"document\\u0000.docx": "'
        '00000000-0000-0000-0000-000000000001"}}',
    ],
)
def test_load_manifest_rejects_invalid_content(tmp_path, content):
    path = tmp_path / "manifest.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        load_manifest(path)


def test_load_manifest_rejects_duplicate_document_ids(tmp_path):
    path = tmp_path / "manifest.json"
    document_id = str(uuid4())

    path.write_text(
        json.dumps(
            {
                "version": MANIFEST_VERSION,
                "documents": {
                    "first.docx": document_id,
                    "second.docx": document_id,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate document IDs"):
        load_manifest(path)


@pytest.mark.parametrize(
    "documents",
    [
        {"../outside.docx": uuid4()},
        {"document.pdf": uuid4()},
        {"document.docx": "not-a-uuid"},
        {"nested\\document.docx": uuid4()},
        {"document\x00.docx": uuid4()},
    ],
)
def test_save_manifest_rejects_invalid_documents(tmp_path, documents):
    with pytest.raises(ValueError):
        save_manifest(tmp_path / "manifest.json", documents)


def test_save_manifest_rejects_duplicate_document_ids(tmp_path):
    document_id = uuid4()

    with pytest.raises(ValueError, match="duplicate document IDs"):
        save_manifest(
            tmp_path / "manifest.json",
            {
                "first.docx": document_id,
                "second.docx": document_id,
            },
        )


def test_load_manifest_rejects_unreadable_file(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    path.write_text("{}", encoding="utf-8")

    def raise_permission_error(*args, **kwargs):
        raise PermissionError("Access denied")

    monkeypatch.setattr(Path, "read_text", raise_permission_error)

    with pytest.raises(ValueError, match="could not be read"):
        load_manifest(path)


def test_load_manifest_rejects_boolean_version(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(
        '{"version": true, "documents": {}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="version"):
        load_manifest(path)
