
"""Batch document ingestion for the independent RAG system."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from src.independent_rag.config import Settings
from src.independent_rag.embeddings import embed_texts
from src.independent_rag.ingestion.chunking import split_pages, split_text
from src.independent_rag.ingestion.document_loader import load_document
from src.independent_rag.vector_store import (
    DEFAULT_NAMESPACE,
    upsert_chunks,
)


SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


@dataclass(frozen=True)
class IngestionResult:
    """Summary of one successfully ingested document."""

    source: str
    document_id: str
    chunks_created: int
    vectors_upserted: int


def create_document_id(file_path: str | Path) -> str:
    """Create a stable ID from a document's resolved filesystem path."""

    normalized_path = str(Path(file_path).resolve()).casefold()
    return sha256(normalized_path.encode("utf-8")).hexdigest()


def ingest_file(
    file_path: str | Path,
    embedding_client,
    index,
    settings: Settings,
    chunk_size: int = 250,
    chunk_overlap: int = 40,
    namespace: str = DEFAULT_NAMESPACE,
) -> IngestionResult:
    """Load, chunk, embed, and store one document."""

    path = Path(file_path)

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {path.suffix}. "
            "Supported formats are .txt and .pdf."
        )

    document = load_document(path)

    if document.file_type == "pdf":
        chunks = split_pages(
            pages=[
                (page.page_number, page.text)
                for page in document.pages
            ],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    else:
        chunks = split_text(
            document.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    if not chunks:
        raise ValueError(f"No text chunks created for {path.name}.")

    vectors = embed_texts(
        [chunk.text for chunk in chunks],
        embedding_client,
        settings,
        task_type="RETRIEVAL_DOCUMENT",
    )

    document_id = create_document_id(path)

    vectors_upserted = upsert_chunks(
        index=index,
        chunks=chunks,
        vectors=vectors,
        source=str(path),
        file_type=document.file_type,
        namespace=namespace,
        dimension=settings.embedding_dimension,
        document_id=document_id,
    )

    return IngestionResult(
        source=document.source,
        document_id=document_id,
        chunks_created=len(chunks),
        vectors_upserted=vectors_upserted,
    )


def ingest_directory(
    directory: str | Path,
    embedding_client,
    index,
    settings: Settings,
    chunk_size: int = 250,
    chunk_overlap: int = 40,
    namespace: str = DEFAULT_NAMESPACE,
) -> list[IngestionResult]:
    """Ingest all supported documents directly inside a directory."""

    folder = Path(directory)

    if not folder.exists():
        raise FileNotFoundError(f"Directory not found: {folder}")

    if not folder.is_dir():
        raise ValueError(f"Expected a directory: {folder}")

    document_paths = sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    results = []

    for path in document_paths:
        result = ingest_file(
            file_path=path,
            embedding_client=embedding_client,
            index=index,
            settings=settings,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            namespace=namespace,
        )
        results.append(result)

    return results
