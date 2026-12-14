"""End-to-end retrieval and grounded answer generation."""

import re
from dataclasses import dataclass
from math import isfinite

from src.independent_rag.assistant_profile import get_profile_answer
from src.independent_rag.config import Settings
from src.independent_rag.embeddings import embed_texts
from src.independent_rag.generation.answer_generator import (
    generate_answer,
    resolve_document_question,
)
from src.independent_rag.vector_store import DEFAULT_NAMESPACE, search_similar


@dataclass(frozen=True)
class RetrievedSource:
    source: str
    score: float
    chunk_index: int | None
    document_id: str | None
    page_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    sources: list[RetrievedSource]


def _parse_page_numbers(metadata: dict) -> tuple[int, ...]:
    """Read valid page numbers from Pinecone metadata."""

    raw_pages = metadata.get("page_numbers", [])

    if not isinstance(raw_pages, (list, tuple)):
        return ()

    page_numbers = []

    for page in raw_pages:
        try:
            page_number = int(page)
        except (TypeError, ValueError):
            continue

        if page_number > 0 and page_number not in page_numbers:
            page_numbers.append(page_number)

    return tuple(page_numbers)


def _extract_cited_sources(answer: str) -> set[tuple]:
    """Extract document citations from supported citation formats."""

    if not isinstance(answer, str) or not answer.strip():
        return set()

    citation_pattern = re.compile(
        r"\[([^\[\]\n]+)\]"
        r"|【([^【】\n]+)】"
        r"|\(([^()\n]+)\)"
    )

    details_pattern = re.compile(
        r"^(?:SOURCE:\s*)?"
        r"(?P<source>[^|]+?)"
        r"(?:\s*\|\s*PAGES:\s*(?P<pages>\d+(?:\s*,\s*\d+)*))?"
        r"(?:\s*\|\s*CHUNK:\s*(?P<chunk>\d+))?"
        r"\s*$",
        re.IGNORECASE,
    )

    citations = set()

    for match in citation_pattern.finditer(answer):
        citation_text = next(
            (group for group in match.groups() if group is not None),
            "",
        ).strip()

        details = details_pattern.fullmatch(citation_text)

        if not details:
            continue

        source = details.group("source").strip()

        if not source.lower().endswith((".pdf", ".txt")):
            continue

        raw_pages = details.group("pages")
        raw_chunk = details.group("chunk")

        pages = ()

        if raw_pages:
            pages = tuple(
                int(page.strip())
                for page in raw_pages.split(",")
            )

        chunk_index = (
            int(raw_chunk)
            if raw_chunk is not None
            else None
        )

        citations.add((source, pages, chunk_index))

    return citations


def _match_cited_sources(
    cited_labels: set[tuple],
    sources: list[RetrievedSource],
) -> list[RetrievedSource]:
    """Match model citations only against sources actually retrieved."""

    cited_sources = []

    for cited_name, cited_pages, cited_chunk in cited_labels:
        matching_sources = [
            source
            for source in sources
            if source.source.casefold() == cited_name.casefold()
        ]

        for source in matching_sources:

            # If the citation specifies a chunk, it must match exactly.
            if (
                cited_chunk is not None
                and source.chunk_index != cited_chunk
            ):
                continue

            # A citation may reference some pages from a retrieved chunk.
            if cited_pages:
                if not source.page_numbers:
                    continue

                if not set(cited_pages).issubset(set(source.page_numbers)):
                    continue

            # Filename-only citations identify the document, but not
            # a particular chunk. Include retrieved matches for that file.
            if source not in cited_sources:
                cited_sources.append(source)

    return cited_sources


def ask_question(
    question: str,
    embedding_client,
    llm_client,
    index,
    settings: Settings,
    top_k: int = 3,
    namespace: str = DEFAULT_NAMESPACE,
    similarity_threshold: float | None = None,
    conversation_history: list[dict] | None = None,
) -> RAGResponse:
    """Retrieve relevant document chunks and generate a grounded answer."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    profile_answer = get_profile_answer(question)

    if profile_answer is not None:
        return RAGResponse(
            question=question,
            answer=profile_answer,
            sources=[],
        )

    if similarity_threshold is None:
        similarity_threshold = getattr(
            settings,
            "similarity_threshold",
            0.60,
        )

    if (
        not isfinite(similarity_threshold)
        or not -1.0 <= similarity_threshold <= 1.0
    ):
        raise ValueError(
            "similarity_threshold must be between -1.0 and 1.0."
        )

    # Resolve references such as "it", "that", and "what about rabbit"
    # before embedding the retrieval query.
    retrieval_query = resolve_document_question(
        question=question,
        client=llm_client,
        settings=settings,
        conversation_history=conversation_history,
    )

    query_vector = embed_texts(
        [retrieval_query],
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

        if not isinstance(chunk_text, str) or not chunk_text.strip():
            continue

        source_name = metadata.get("source", "Unknown")
        chunk_index = metadata.get("chunk_index")
        page_numbers = _parse_page_numbers(metadata)

        retrieved_chunks.append(chunk_text)

        if page_numbers:
            pages_text = ", ".join(
                str(page) for page in page_numbers
            )

            source_label = (
                f"[SOURCE: {source_name} | "
                f"PAGES: {pages_text} | "
                f"CHUNK: {chunk_index}]"
            )
        else:
            source_label = (
                f"[SOURCE: {source_name} | CHUNK: {chunk_index}]"
            )

        source_labels.append(source_label)

        sources.append(
            RetrievedSource(
                source=source_name,
                score=score,
                chunk_index=chunk_index,
                document_id=metadata.get("document_id"),
                page_numbers=page_numbers,
            )
        )

    answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        client=llm_client,
        settings=settings,
        source_labels=source_labels,
        conversation_history=conversation_history,
    )

    cited_labels = _extract_cited_sources(answer)

    cited_sources = _match_cited_sources(
        cited_labels=cited_labels,
        sources=sources,
    )

    return RAGResponse(
        question=question,
        answer=answer,
        sources=cited_sources,
    )
