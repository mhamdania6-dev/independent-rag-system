"""End-to-end retrieval and grounded answer generation."""

from dataclasses import dataclass
from math import isfinite

from src.independent_rag.config import Settings
from src.independent_rag.embeddings import embed_texts
from src.independent_rag.generation.answer_generator import generate_answer
from src.independent_rag.vector_store import DEFAULT_NAMESPACE, search_similar


@dataclass(frozen=True)
class RetrievedSource:
    source: str
    score: float
    chunk_index: int | None
    document_id: str | None


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    sources: list[RetrievedSource]


def ask_question(
    question: str,
    embedding_client,
    llm_client,
    index,
    settings: Settings,
    top_k: int = 3,
    namespace: str = DEFAULT_NAMESPACE,
    similarity_threshold: float | None = None,
) -> RAGResponse:
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if similarity_threshold is None:
        similarity_threshold = getattr(
            settings, "similarity_threshold", 0.60
        )

    if (
        not isfinite(similarity_threshold)
        or not -1.0 <= similarity_threshold <= 1.0
    ):
        raise ValueError(
            "similarity_threshold must be between -1.0 and 1.0."
        )

    query_vector = embed_texts(
        [question],
        embedding_client,
        settings,
        task_type="RETRIEVAL_QUERY",
    )[0]

    results = search_similar(
        index=index,
        query_vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        dimension=settings.embedding_dimension,
    )

    retrieved_chunks = []
    source_labels = []
    sources = []

    for match in results.matches:
        score = float(match.score)

        if score < similarity_threshold:
            continue

        metadata = match.metadata or {}
        chunk_text = metadata.get("text")

        if not chunk_text or not chunk_text.strip():
            continue

        source_name = metadata.get("source", "Unknown")
        chunk_index = metadata.get("chunk_index")

        retrieved_chunks.append(chunk_text)

        source_labels.append(
            f"[SOURCE: {source_name} | CHUNK: {chunk_index}]"
        )

        sources.append(
            RetrievedSource(
                source=source_name,
                score=score,
                chunk_index=chunk_index,
                document_id=metadata.get("document_id"),
            )
        )

    answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        client=llm_client,
        settings=settings,
        source_labels=source_labels,
    )

    return RAGResponse(
        question=question,
        answer=answer,
        sources=sources,
    )
