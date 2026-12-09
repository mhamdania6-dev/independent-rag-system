"""Unit tests for the document ingestion pipeline."""
from src.independent_rag.ingestion.document_loader import (
    DocumentPage,
    LoadedDocument,
)
from types import SimpleNamespace

import pytest

from src.independent_rag.ingestion import pipeline


def test_document_ids_are_stable_and_unique(tmp_path):
    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"

    folder_a.mkdir()
    folder_b.mkdir()

    file_a = folder_a / "report.txt"
    file_b = folder_b / "report.txt"

    file_a.write_text("Document A", encoding="utf-8")
    file_b.write_text("Document B", encoding="utf-8")

    id_a = pipeline.create_document_id(file_a)
    id_b = pipeline.create_document_id(file_b)

    assert id_a == pipeline.create_document_id(file_a)
    assert id_a != id_b


def test_ingest_file_uses_mocked_services(tmp_path, monkeypatch):
    file = tmp_path / "sample.txt"
    file.write_text(
        "Retrieval augmented generation uses retrieved context.",
        encoding="utf-8",
    )

    settings = SimpleNamespace(embedding_dimension=3)

    def fake_embed_texts(texts, client, settings, task_type):
        assert task_type == "RETRIEVAL_DOCUMENT"
        return [[0.1, 0.2, 0.3] for _ in texts]

    def fake_upsert_chunks(**kwargs):
        assert kwargs["dimension"] == 3
        assert kwargs["document_id"]
        return len(kwargs["chunks"])

    monkeypatch.setattr(
        pipeline, "embed_texts", fake_embed_texts
    )
    monkeypatch.setattr(
        pipeline, "upsert_chunks", fake_upsert_chunks
    )

    result = pipeline.ingest_file(
        file_path=file,
        embedding_client=object(),
        index=object(),
        settings=settings,
        chunk_size=10,
        chunk_overlap=2,
    )

    assert result.source == "sample.txt"
    assert result.chunks_created > 0
    assert result.vectors_upserted == result.chunks_created
    assert len(result.document_id) == 64


def test_ingest_directory_finds_supported_files(tmp_path, monkeypatch):
    (tmp_path / "b.txt").write_text("Text B", encoding="utf-8")
    (tmp_path / "a.pdf").write_bytes(b"placeholder")
    (tmp_path / "notes.md").write_text("Ignore this", encoding="utf-8")

    processed_files = []

    def fake_ingest_file(**kwargs):
        path = kwargs["file_path"]
        processed_files.append(path.name)

        return pipeline.IngestionResult(
            source=path.name,
            document_id="test-id-" + path.stem,
            chunks_created=1,
            vectors_upserted=1,
        )

    monkeypatch.setattr(
        pipeline, "ingest_file", fake_ingest_file
    )

    results = pipeline.ingest_directory(
        directory=tmp_path,
        embedding_client=object(),
        index=object(),
        settings=SimpleNamespace(embedding_dimension=3),
    )

    assert processed_files == ["a.pdf", "b.txt"]
    assert len(results) == 2


def test_ingest_directory_rejects_missing_directory(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        pipeline.ingest_directory(
            directory=missing,
            embedding_client=None,
            index=None,
            settings=None,
        )
def test_ingest_pdf_preserves_page_numbers(tmp_path, monkeypatch):
    file = tmp_path / "research.pdf"
    file.write_bytes(b"mock pdf content")

    fake_document = LoadedDocument(
        text="one two three four",
        source="research.pdf",
        file_type="pdf",
        pages=(
            DocumentPage(1, "one two"),
            DocumentPage(2, "three four"),
        ),
    )

    monkeypatch.setattr(
        pipeline,
        "load_document",
        lambda _: fake_document,
    )

    settings = SimpleNamespace(embedding_dimension=3)

    captured = {}

    def fake_embed_texts(texts, client, settings, task_type):
        assert task_type == "RETRIEVAL_DOCUMENT"
        return [[0.1, 0.2, 0.3] for _ in texts]

    def fake_upsert_chunks(**kwargs):
        captured.update(kwargs)
        return len(kwargs["chunks"])

    monkeypatch.setattr(
        pipeline,
        "embed_texts",
        fake_embed_texts,
    )

    monkeypatch.setattr(
        pipeline,
        "upsert_chunks",
        fake_upsert_chunks,
    )

    result = pipeline.ingest_file(
        file_path=file,
        embedding_client=object(),
        index=object(),
        settings=settings,
        chunk_size=3,
        chunk_overlap=0,
    )

    assert result.source == "research.pdf"
    assert result.chunks_created == 2

    chunks = captured["chunks"]

    assert chunks[0].page_numbers == (1,)
    assert chunks[1].page_numbers == (2,)
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert captured["file_type"] == "pdf"