from types import SimpleNamespace

from src.independent_rag.ingestion import document_loader
"""Unit tests for document loading."""

import pytest

from src.independent_rag.ingestion.document_loader import load_document


def test_load_txt_document(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("This is a test document.", encoding="utf-8")

    document = load_document(file)

    assert document.text == "This is a test document."
    assert document.source == "sample.txt"
    assert document.file_type == "txt"


def test_missing_document_raises_error(tmp_path):
    file = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        load_document(file)


def test_unsupported_file_type_raises_error(tmp_path):
    file = tmp_path / "sample.docx"
    file.write_text("Test content", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(file)


def test_empty_document_raises_error(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("   ", encoding="utf-8")

    with pytest.raises(ValueError, match="No extractable text"):
        load_document(file)
def test_load_pdf_preserves_page_numbers(tmp_path, monkeypatch):
    file = tmp_path / "research.pdf"
    file.write_bytes(b"mock pdf content")

    fake_reader = SimpleNamespace(
        pages=[
            SimpleNamespace(
                extract_text=lambda: "First page content."
            ),
            SimpleNamespace(
                extract_text=lambda: "Second page content."
            ),
        ]
    )

    monkeypatch.setattr(
        document_loader,
        "PdfReader",
        lambda _: fake_reader,
    )

    document = load_document(file)

    assert document.file_type == "pdf"
    assert document.source == "research.pdf"
    assert document.text == (
        "First page content.\nSecond page content."
    )

    assert [
        (page.page_number, page.text)
        for page in document.pages
    ] == [
        (1, "First page content."),
        (2, "Second page content."),
    ]