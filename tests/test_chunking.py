
"""Unit tests for the text chunking module."""

import pytest

from src.independent_rag.ingestion.chunking import (
    split_pages,
    split_text,
)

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

def test_split_pages_keeps_pages_separate():
    pages = [
        (1, "one two three"),
        (2, "four five six"),
    ]

    chunks = split_pages(
        pages,
        chunk_size=4,
        chunk_overlap=0,
    )

    assert len(chunks) == 2

    assert chunks[0].text == "one two three"
    assert chunks[0].page_numbers == (1,)

    assert chunks[1].text == "four five six"
    assert chunks[1].page_numbers == (2,)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1]



def test_split_pages_preserves_overlap_within_page():
    pages = [
        (1, "one two three four five six seven eight"),
        (2, "nine ten"),
    ]

    chunks = split_pages(
        pages,
        chunk_size=4,
        chunk_overlap=2,
    )

    assert len(chunks) == 4

    assert chunks[0].text == "one two three four"
    assert chunks[0].page_numbers == (1,)

    assert chunks[1].text == "three four five six"
    assert chunks[1].page_numbers == (1,)

    assert chunks[2].text == "five six seven eight"
    assert chunks[2].page_numbers == (1,)

    assert chunks[3].text == "nine ten"
    assert chunks[3].page_numbers == (2,)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3]


def test_split_pages_handles_empty_pages():
    pages = [
        (1, ""),
        (2, "one two three"),
        (3, "   "),
    ]

    chunks = split_pages(
        pages,
        chunk_size=10,
        chunk_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].page_numbers == (2,)