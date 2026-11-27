"""Text chunking utilities for document ingestion."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """A text segment with its position in the original document."""

    text: str
    chunk_index: int


def split_text(
    text: str,
    chunk_size: int = 250,
    chunk_overlap: int = 40,
) -> list[TextChunk]:
    """Split text into overlapping word-based chunks."""

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    words = text.split()
    chunks = []
    start = 0
    chunk_index = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunk_text = " ".join(words[start:end])

        chunks.append(
            TextChunk(
                text=chunk_text,
                chunk_index=chunk_index,
            )
        )

        if end == len(words):
            break

        start = end - chunk_overlap
        chunk_index += 1

    return chunks
