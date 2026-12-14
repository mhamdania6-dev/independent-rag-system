
"""Tests for HYRAG browser refresh and session isolation."""

import pytest

from src.independent_rag.session_manager import SessionManager


TAB_A = "a" * 32
TAB_B = "b" * 32

PAGE_1 = "1" * 32
PAGE_2 = "2" * 32
PAGE_3 = "3" * 32


@pytest.fixture
def manager(tmp_path):
    """Create an isolated session manager for each test."""

    return SessionManager(tmp_path)


@pytest.fixture
def cleanup_mock(monkeypatch):
    """Mock Pinecone namespace deletion."""

    calls = []

    def fake_delete(index, namespace):
        calls.append(namespace)

    monkeypatch.setattr(
        "src.independent_rag.session_manager.delete_session_namespace",
        fake_delete,
    )

    return calls


def test_same_page_instance_reuses_session(
    manager,
    cleanup_mock,
):
    """Normal Streamlit reruns must not create new sessions."""

    index = object()

    first = manager.start_page_session(
        TAB_A,
        PAGE_1,
        index,
    )

    second = manager.start_page_session(
        TAB_A,
        PAGE_1,
        index,
    )

    assert first["session_id"] == second["session_id"]
    assert first["namespace"] == second["namespace"]
    assert cleanup_mock == []


def test_refresh_creates_new_session_and_cleans_previous(
    manager,
    cleanup_mock,
):
    """A new page instance in the same tab must create a new session."""

    index = object()

    first = manager.start_page_session(
        TAB_A,
        PAGE_1,
        index,
    )

    first_upload_dir = first["upload_dir"]

    second = manager.start_page_session(
        TAB_A,
        PAGE_2,
        index,
    )

    assert first["session_id"] != second["session_id"]
    assert first["namespace"] != second["namespace"]

    assert manager.get_session(first["session_id"]) is None
    assert manager.get_session(second["session_id"]) is not None

    assert not manager._get_registered_session(
        first["session_id"]
    )["status"] == "active"

    assert not __import__("pathlib").Path(
        first_upload_dir
    ).exists()

    assert cleanup_mock == [first["namespace"]]


def test_refresh_does_not_affect_another_tab(
    manager,
    cleanup_mock,
):
    """Refreshing one tab must not terminate another tab's session."""

    index = object()

    tab_a_first = manager.start_page_session(
        TAB_A,
        PAGE_1,
        index,
    )

    tab_b_first = manager.start_page_session(
        TAB_B,
        PAGE_1,
        index,
    )

    tab_a_second = manager.start_page_session(
        TAB_A,
        PAGE_2,
        index,
    )

    assert tab_a_first["session_id"] != tab_a_second["session_id"]

    assert manager.get_session(
        tab_b_first["session_id"]
    ) is not None

    assert manager.get_session(
        tab_a_first["session_id"]
    ) is None

    assert cleanup_mock == [tab_a_first["namespace"]]


def test_failed_previous_cleanup_remains_pending(
    manager,
    monkeypatch,
):
    """A failed cleanup must not prevent creation of a fresh session."""

    def failing_delete(index, namespace):
        raise RuntimeError("Simulated Pinecone deletion failure")

    monkeypatch.setattr(
        "src.independent_rag.session_manager.delete_session_namespace",
        failing_delete,
    )

    index = object()

    first = manager.start_page_session(
        TAB_A,
        PAGE_1,
        index,
    )

    second = manager.start_page_session(
        TAB_A,
        PAGE_2,
        index,
    )

    assert first["session_id"] != second["session_id"]

    assert manager.get_session(
        second["session_id"]
    ) is not None

    assert first["session_id"] in manager.get_pending_cleanup()

    previous = manager._get_registered_session(
        first["session_id"]
    )

    assert previous["status"] == "ending"


def test_multiple_refreshes_create_distinct_sessions(
    manager,
    cleanup_mock,
):
    """Every new page instance must receive a different session ID."""

    index = object()

    first = manager.start_page_session(
        TAB_A,
        PAGE_1,
        index,
    )

    second = manager.start_page_session(
        TAB_A,
        PAGE_2,
        index,
    )

    third = manager.start_page_session(
        TAB_A,
        PAGE_3,
        index,
    )

    session_ids = {
        first["session_id"],
        second["session_id"],
        third["session_id"],
    }

    assert len(session_ids) == 3

    assert manager.get_session(
        third["session_id"]
    ) is not None

    assert manager.get_pending_cleanup() == []

    assert cleanup_mock == [
        first["namespace"],
        second["namespace"],
    ]
