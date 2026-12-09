
"""Unit tests for Pinecone vector storage."""

from types import SimpleNamespace

from src.independent_rag.ingestion.chunking import TextChunk
from src.independent_rag.vector_store import upsert_chunks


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

    vectors = [[0.1, 0.2, 0.3]]

    result = upsert_chunks(
        index=FakeIndex(),
        chunks=chunks,
        vectors=vectors,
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
