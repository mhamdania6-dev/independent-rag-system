
"""End-to-end Retrieval-Augmented Generation test."""

from src.independent_rag.config import load_settings
from src.independent_rag.embeddings import (
    create_embedding_client,
    embed_texts,
)
from src.independent_rag.vector_store import (
    connect_to_index,
    search_similar,
)
from src.independent_rag.generation.answer_generator import (
    create_llm_client,
    generate_answer,
)


def main():
    settings = load_settings()

    question = "What is Retrieval-Augmented Generation?"

    # 1. Generate a query embedding.
    embedding_client = create_embedding_client(settings)

    query_vectors = embed_texts(
        [question],
        embedding_client,
        settings,
        task_type="RETRIEVAL_QUERY",
    )

    # 2. Retrieve relevant document chunks.
    index = connect_to_index(settings)

    results = search_similar(
        index=index,
        query_vector=query_vectors[0],
        top_k=3,
        namespace="documents",
    )

    retrieved_chunks = [
        match.metadata["text"]
        for match in results.matches
        if match.metadata and match.metadata.get("text")
    ]

    # 3. Generate a grounded answer.
    llm_client = create_llm_client(settings)

    answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        client=llm_client,
        settings=settings,
    )

    print("\n" + "=" * 55)
    print("INDEPENDENT RAG SYSTEM")
    print("=" * 55)

    print("\nQUESTION:")
    print(question)

    print("\nRETRIEVED DOCUMENTS:", len(retrieved_chunks))

    for match in results.matches:
        print(
            "Source:",
            match.metadata.get("source"),
            "| Score:",
            round(match.score, 4),
        )

    print("\nGENERATED ANSWER:")
    print(answer)

    print("\n" + "=" * 55)
    print("RAG PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()
