"""Verify semantic retrieval across multiple ingested documents."""

from src.independent_rag.config import load_settings
from src.independent_rag.embeddings import (
    create_embedding_client,
    embed_texts,
)
from src.independent_rag.vector_store import (
    connect_to_index,
    search_similar,
)


def main():
    settings = load_settings()
    embedding_client = create_embedding_client(settings)
    index = connect_to_index(settings)

    questions = [
        "Which programming language is used in automation and artificial intelligence?",
        "What are the main stages of a Retrieval-Augmented Generation pipeline?",
    ]

    print("\n" + "=" * 60)
    print("MULTI-DOCUMENT SEMANTIC RETRIEVAL")
    print("=" * 60)

    for question in questions:
        query_vector = embed_texts(
            [question],
            embedding_client,
            settings,
            task_type="RETRIEVAL_QUERY",
        )[0]

        results = search_similar(
            index=index,
            query_vector=query_vector,
            top_k=3,
            namespace="documents",
            dimension=settings.embedding_dimension,
        )

        print("\nQUESTION:")
        print(question)
        print("\nRETRIEVED RESULTS:")

        for rank, match in enumerate(results.matches, start=1):
            metadata = match.metadata or {}

            print(f"\nResult {rank}")
            print("Source:", metadata.get("source", "Unknown"))
            print("Score:", round(match.score, 4))
            print("Text:", metadata.get("text", "No text found"))

    print("\n" + "=" * 60)
    print("RETRIEVAL VERIFICATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
