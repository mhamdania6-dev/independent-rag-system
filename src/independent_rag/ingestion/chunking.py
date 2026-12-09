"""Text chunking utilities for document ingestion."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """A text segment with its position and source pages."""

    text: str
    chunk_index: int
    page_numbers: tuple[int, ...] = ()


def _validate_chunk_settings(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def _create_chunks(
    words: list[str],
    word_page_numbers: list[int] | None,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """Create overlapping chunks and retain their page references."""

    if not words:
        return []

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])

        page_numbers = ()

        if word_page_numbers is not None:
            page_numbers = tuple(
                dict.fromkeys(word_page_numbers[start:end])
            )

        chunks.append(
            TextChunk(
                text=chunk_text,
                chunk_index=chunk_index,
                page_numbers=page_numbers,
            )
        )

        if end == len(words):
            break

        start = end - chunk_overlap
        chunk_index += 1

    return chunks


def split_text(
    text: str,
    chunk_size: int = 250,
    chunk_overlap: int = 40,
) -> list[TextChunk]:
    """Split ordinary text into overlapping word-based chunks."""

    if not text or not text.strip():
        return []

    _validate_chunk_settings(chunk_size, chunk_overlap)

    words = text.split()

    return _create_chunks(
        words=words,
        word_page_numbers=None,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )



def split_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 250,
    chunk_overlap: int = 40,
) -> list[TextChunk]:
    """Split PDF pages independently while preserving page references."""

    _validate_chunk_settings(chunk_size, chunk_overlap)

    all_chunks = []
    next_chunk_index = 0

    for page_number, page_text in pages:
        if not page_text or not page_text.strip():
            continue

        page_chunks = split_text(
            text=page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk in page_chunks:
            all_chunks.append(
                TextChunk(
                    text=chunk.text,
                    chunk_index=next_chunk_index,
                    page_numbers=(page_number,),
                )
            )
            next_chunk_index += 1

    return all_chunks
