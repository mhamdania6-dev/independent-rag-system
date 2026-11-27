
"""Integration test for Pinecone semantic retrieval."""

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

    question = "What is Retrieval-Augmented Generation?"

    query_vectors = embed_texts(
        [question],
        embedding_client,
        settings,
        task_type="RETRIEVAL_QUERY",
    )

    results = search_similar(
        index=index,
        query_vector=query_vectors[0],
        top_k=3,
        namespace="documents",
    )

    print("\nSEMANTIC SEARCH RESULTS")
    print("Question:", question)

    for match in results.matches:
        print("\nID:", match.id)
        print("Score:", round(match.score, 4))
        print("Source:", match.metadata.get("source"))
        print("Retrieved text:", match.metadata.get("text"))


if __name__ == "__main__":
    main()
