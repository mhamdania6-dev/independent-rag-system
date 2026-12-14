
"""Tests for HYRAG temporary session management."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.independent_rag.session_manager import SessionManager


class FakeIndex:
    def __init__(self):
        self.deleted_namespaces = []

    def delete(self, delete_all, namespace):
        self.deleted_namespaces.append(namespace)
        return {"success": True}

    def describe_index_stats(self):
        return {"namespaces": {}}


def test_create_session_generates_isolated_storage(tmp_path):
    manager = SessionManager(tmp_path)

    first = manager.create_session()
    second = manager.create_session()

    assert first["session_id"] != second["session_id"]
    assert first["namespace"] != second["namespace"]
    assert first["upload_dir"] != second["upload_dir"]

    assert first["namespace"].startswith("hyrag-session-")
    assert second["namespace"].startswith("hyrag-session-")

    assert Path(first["upload_dir"]).is_dir()
    assert Path(second["upload_dir"]).is_dir()


def test_session_registry_persists_across_manager_instances(tmp_path):
    first_manager = SessionManager(tmp_path)
    session = first_manager.create_session()

    second_manager = SessionManager(tmp_path)

    restored = second_manager.get_session(session["session_id"])

    assert restored is not None
    assert restored["namespace"] == session["namespace"]


def test_touch_session_updates_active_session(tmp_path):
    manager = SessionManager(tmp_path)
    session = manager.create_session()

    assert manager.touch_session(session["session_id"]) is True


def test_end_session_deletes_only_its_namespace_and_files(tmp_path):
    manager = SessionManager(tmp_path)
    index = FakeIndex()

    session = manager.create_session()
    upload_dir = Path(session["upload_dir"])

    (upload_dir / "private.pdf").write_bytes(b"temporary content")

    result = manager.end_session(session["session_id"], index)

    assert result is True
    assert not upload_dir.exists()

    assert index.deleted_namespaces == [
        session["namespace"]
    ]

    assert manager.get_session(session["session_id"]) is None


def test_end_session_does_not_delete_another_session(tmp_path):
    manager = SessionManager(tmp_path)
    index = FakeIndex()

    first = manager.create_session()
    second = manager.create_session()

    first_file = Path(first["upload_dir"]) / "first.pdf"
    second_file = Path(second["upload_dir"]) / "second.pdf"

    first_file.write_bytes(b"first")
    second_file.write_bytes(b"second")

    manager.end_session(first["session_id"], index)

    assert not first_file.exists()
    assert second_file.exists()

    assert index.deleted_namespaces == [first["namespace"]]


def test_invalid_session_id_is_rejected(tmp_path):
    manager = SessionManager(tmp_path)

    with pytest.raises(ValueError):
        manager.get_session("../documents")


def test_cleanup_failure_is_recorded_for_retry(tmp_path):
    manager = SessionManager(tmp_path)
    session = manager.create_session()

    class FailingIndex:
        def delete(self, **kwargs):
            raise RuntimeError("Simulated Pinecone failure")

    with pytest.raises(RuntimeError):
        manager.end_session(session["session_id"], FailingIndex())

    assert session["session_id"] in manager.get_pending_cleanup()
    assert Path(session["upload_dir"]).exists()


def test_session_upload_directory_symlink_is_rejected(tmp_path):
    manager = SessionManager(tmp_path)
    index = FakeIndex()

    first = manager.create_session()
    second = manager.create_session()

    first_dir = Path(first["upload_dir"])
    second_dir = Path(second["upload_dir"])

    protected_file = second_dir / "protected.pdf"
    protected_file.write_bytes(b"must remain untouched")

    first_dir.rmdir()

    try:
        first_dir.symlink_to(
            second_dir,
            target_is_directory=True,
        )
    except OSError as error:
        pytest.skip(f"Directory symlinks are unavailable: {error}")

    with pytest.raises(ValueError, match="symlink"):
        manager.end_session(first["session_id"], index)

    assert protected_file.exists()
    assert index.deleted_namespaces == []


def test_concurrent_same_page_requests_reuse_one_session(tmp_path):
    manager = SessionManager(tmp_path)
    index = FakeIndex()

    tab_id = "b" * 32
    page_instance_id = "c" * 32

    def start_session(_):
        return manager.start_page_session(
            tab_id,
            page_instance_id,
            index,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        sessions = list(executor.map(start_session, range(16)))

    session_ids = {
        session["session_id"]
        for session in sessions
    }

    assert len(session_ids) == 1

    session = manager.get_session(next(iter(session_ids)))

    assert session is not None
    assert session["status"] == "active"
    assert session["tab_id"] == tab_id
    assert session["page_instance_id"] == page_instance_id

    assert len(list(manager.upload_root.iterdir())) == 1
