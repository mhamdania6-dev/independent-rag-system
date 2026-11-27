"""Gemini embedding generation utilities."""

from google import genai
from google.genai import types

from src.independent_rag.config import Settings


def create_embedding_client(settings: Settings) -> genai.Client:
    """Create an authenticated Gemini API client."""

    return genai.Client(api_key=settings.google_api_key)


def embed_texts(
    texts: list[str],
    client: genai.Client,
    settings: Settings,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """Convert text inputs into Gemini embedding vectors."""

    if not texts:
        return []

    if task_type not in {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"}:
        raise ValueError("Unsupported embedding task type.")

    if any(not text.strip() for text in texts):
        raise ValueError("Input texts cannot contain empty strings.")

    response = client.models.embed_content(
        model=settings.embedding_model,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=settings.embedding_dimension,
        ),
    )

    if not response.embeddings:
        raise RuntimeError("Gemini returned no embeddings.")

    vectors = [
        embedding.values
        for embedding in response.embeddings
    ]

    if len(vectors) != len(texts):
        raise RuntimeError("Embedding count does not match input count.")

    for index, vector in enumerate(vectors):
        if len(vector) != settings.embedding_dimension:
            raise RuntimeError(
                f"Embedding {index} has {len(vector)} dimensions; "
                f"expected {settings.embedding_dimension}."
            )

    return vectors
