
"""Pinecone vector storage and semantic search utilities."""

from math import isfinite
from pathlib import Path

from pinecone import Pinecone

from src.independent_rag.config import Settings
from src.independent_rag.ingestion.chunking import TextChunk


DEFAULT_NAMESPACE = "documents"


def connect_to_index(settings: Settings):
    """Connect to the configured, ready Pinecone index."""

    pc = Pinecone(api_key=settings.pinecone_api_key)
    details = pc.describe_index(settings.pinecone_index_name)

    if not details.status.ready:
        raise RuntimeError("Pinecone index is not ready.")

    if details.dimension != settings.embedding_dimension:
        raise ValueError(
            f"Index dimension is {details.dimension}; "
            f"expected {settings.embedding_dimension}."
        )

    return pc.Index(host=details.host)


def upsert_chunks(
    index,
    chunks: list[TextChunk],
    vectors: list[list[float]],
    source: str,
    file_type: str,
    namespace: str = DEFAULT_NAMESPACE,
    dimension: int = 768,
    document_id: str | None = None,
) -> int:
    """Store document chunks and their embeddings in Pinecone."""

    if len(chunks) != len(vectors):
        raise ValueError("Chunk count and vector count must match.")

    if not chunks:
        return 0

    records = []
    record_prefix = document_id or Path(source).name

    for chunk, vector in zip(chunks, vectors):
        if not chunk.text.strip():
            raise ValueError("Chunk text cannot be empty.")

        if len(vector) != dimension:
            raise ValueError(
                f"Each vector must have {dimension} dimensions."
            )

        if not all(isfinite(value) for value in vector):
            raise ValueError("Vector contains non-finite values.")

        record_id = (
            f"{record_prefix}::chunk::{chunk.chunk_index:05d}"
        )

        metadata = {
            "text": chunk.text,
            "source": Path(source).name,
            "file_type": file_type,
            "chunk_index": chunk.chunk_index,
        }

        if document_id:
            metadata["document_id"] = document_id

        if chunk.page_numbers:
            metadata["page_numbers"] = [
                str(page_number)
                for page_number in chunk.page_numbers
            ]

        records.append(
            {
                "id": record_id,
                "values": vector,
                "metadata": metadata,
            }
        )

    response = index.upsert(
        vectors=records,
        namespace=namespace,
    )

    return response.upserted_count


def search_similar(
    index,
    query_vector: list[float],
    top_k: int = 3,
    namespace: str = DEFAULT_NAMESPACE,
    dimension: int = 768,
):
    """Find document chunks most similar to a query embedding."""

    if len(query_vector) != dimension:
        raise ValueError(
            f"Query vector must have {dimension} dimensions."
        )

    if not all(isfinite(value) for value in query_vector):
        raise ValueError("Query vector contains non-finite values.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    return index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
    )
