
"""Unit tests for the text chunking module."""

import pytest

from src.independent_rag.ingestion.chunking import split_text


def test_empty_text_returns_empty_list():
    assert split_text("") == []
    assert split_text("   ") == []


def test_text_is_split_into_multiple_chunks():
    text = " ".join(f"word{i}" for i in range(100))

    chunks = split_text(
        text,
        chunk_size=20,
        chunk_overlap=5,
    )

    assert len(chunks) > 1


def test_chunk_overlap_is_preserved():
    text = " ".join(f"word{i}" for i in range(50))

    chunks = split_text(
        text,
        chunk_size=20,
        chunk_overlap=5,
    )

    assert chunks[0].text.split()[-5:] == chunks[1].text.split()[:5]


def test_chunk_indexes_are_sequential():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = split_text(text, chunk_size=20, chunk_overlap=5)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_invalid_chunk_size_raises_error():
    with pytest.raises(ValueError):
        split_text("Some text", chunk_size=0)


def test_invalid_overlap_raises_error():
    with pytest.raises(ValueError):
        split_text("Some text", chunk_size=10, chunk_overlap=10)
