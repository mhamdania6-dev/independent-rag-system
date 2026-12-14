"""Unit tests for Pinecone vector storage."""

from types import SimpleNamespace

import pytest

from src.independent_rag.ingestion.chunking import TextChunk
from src.independent_rag.vector_store import (
    delete_session_namespace,
    upsert_chunks,
)


VALID_SESSION_NAMESPACE = "hyrag-session-" + ("a" * 32)


def test_upsert_chunks_stores_pdf_page_metadata():
    captured = {}

    class FakeIndex:
        def upsert(self, vectors, namespace):
            captured["vectors"] = vectors
            captured["namespace"] = namespace
            return SimpleNamespace(upserted_count=len(vectors))

    chunks = [
        TextChunk(
            text="PDF page content",
            chunk_index=0,
            page_numbers=(2, 3),
        )
    ]

    result = upsert_chunks(
        index=FakeIndex(),
        chunks=chunks,
        vectors=[[0.1, 0.2, 0.3]],
        source="research.pdf",
        file_type="pdf",
        namespace="test-namespace",
        dimension=3,
        document_id="research-document",
    )

    metadata = captured["vectors"][0]["metadata"]

    assert result == 1
    assert captured["namespace"] == "test-namespace"
    assert metadata["source"] == "research.pdf"
    assert metadata["file_type"] == "pdf"
    assert metadata["page_numbers"] == ["2", "3"]


def test_upsert_txt_chunks_does_not_add_page_metadata():
    captured = {}

    class FakeIndex:
        def upsert(self, vectors, namespace):
            captured["vectors"] = vectors
            return SimpleNamespace(upserted_count=len(vectors))

    chunks = [
        TextChunk(
            text="Ordinary text content",
            chunk_index=0,
        )
    ]

    upsert_chunks(
        index=FakeIndex(),
        chunks=chunks,
        vectors=[[0.1, 0.2, 0.3]],
        source="notes.txt",
        file_type="txt",
        dimension=3,
    )

    metadata = captured["vectors"][0]["metadata"]

    assert "page_numbers" not in metadata


def test_delete_session_namespace_deletes_and_verifies_namespace():
    captured = {}

    class FakeIndex:
        def delete(self, delete_all, namespace):
            captured["delete_all"] = delete_all
            captured["namespace"] = namespace
            return "delete-requested"

        def describe_index_stats(self):
            return {"namespaces": {}}

    result = delete_session_namespace(
        index=FakeIndex(),
        namespace=VALID_SESSION_NAMESPACE,
    )

    assert result == "delete-requested"
    assert captured["delete_all"] is True
    assert captured["namespace"] == VALID_SESSION_NAMESPACE


def test_delete_session_namespace_waits_until_vectors_are_gone(
    monkeypatch,
):
    monkeypatch.setattr(
        "src.independent_rag.vector_store.time.sleep",
        lambda _: None,
    )

    class FakeIndex:
        def __init__(self):
            self.checks = 0

        def delete(self, delete_all, namespace):
            return "delete-requested"

        def describe_index_stats(self):
            self.checks += 1

            if self.checks < 3:
                return {
                    "namespaces": {
                        VALID_SESSION_NAMESPACE: {
                            "vector_count": 5
                        }
                    }
                }

            return {"namespaces": {}}

    index = FakeIndex()

    result = delete_session_namespace(
        index,
        VALID_SESSION_NAMESPACE,
    )

    assert result == "delete-requested"
    assert index.checks == 3


def test_delete_session_namespace_fails_if_vectors_remain(
    monkeypatch,
):
    monkeypatch.setattr(
        "src.independent_rag.vector_store.time.sleep",
        lambda _: None,
    )

    class FakeIndex:
        def delete(self, delete_all, namespace):
            return "delete-requested"

        def describe_index_stats(self):
            return {
                "namespaces": {
                    VALID_SESSION_NAMESPACE: {
                        "vector_count": 4
                    }
                }
            }

    with pytest.raises(RuntimeError, match="could not be verified"):
        delete_session_namespace(
            FakeIndex(),
            VALID_SESSION_NAMESPACE,
        )


@pytest.mark.parametrize(
    "namespace",
    [
        "documents",
        "midterm-pdf-chat",
        "default",
        "",
        "hyrag-session-",
        "hyrag-session-test123",
        "hyrag-session-" + ("A" * 32),
        "hyrag-session-" + ("g" * 32),
        "hyrag-session-" + ("a" * 31),
        "hyrag-session-" + ("a" * 33),
    ],
)
def test_delete_session_namespace_rejects_unowned_namespaces(namespace):
    class FakeIndex:
        def delete(self, **kwargs):
            pytest.fail("Pinecone deletion must not be called.")

    with pytest.raises(ValueError):
        delete_session_namespace(
            index=FakeIndex(),
            namespace=namespace,
        )


def test_delete_session_namespace_rejects_non_string_namespace():
    class FakeIndex:
        def delete(self, **kwargs):
            pytest.fail("Pinecone deletion must not be called.")

    with pytest.raises(TypeError):
        delete_session_namespace(
            index=FakeIndex(),
            namespace=None,
        )
