"""Real multi-document RAG integration test using Gemini, Pinecone, and Groq."""

from src.independent_rag.config import load_settings
from src.independent_rag.embeddings import create_embedding_client
from src.independent_rag.generation.answer_generator import create_llm_client
from src.independent_rag.retrieval.rag_engine import ask_question
from src.independent_rag.vector_store import connect_to_index


def main():
    settings = load_settings()

    embedding_client = create_embedding_client(settings)
    llm_client = create_llm_client(settings)
    index = connect_to_index(settings)

    questions = [
        "What is Python used for?",
        "What are the main stages of a RAG pipeline?",
    ]

    for number, question in enumerate(questions, start=1):
        print("\n" + "=" * 70)
        print(f"QUESTION {number}: {question}")
        print("=" * 70)

        response = ask_question(
            question=question,
            embedding_client=embedding_client,
            llm_client=llm_client,
            index=index,
            settings=settings,
            top_k=3,
        )

        print("\nANSWER:")
        print(response.answer)

        print("\nRETRIEVED SOURCES:")
        if not response.sources:
            print("No sources retrieved.")
        else:
            for source in response.sources:
                print(f"\nSource: {source.source}")
                print(f"Similarity score: {source.score:.4f}")
                print(f"Chunk index: {source.chunk_index}")
                print(f"Document ID: {source.document_id}")

    print("\n" + "=" * 70)
    print("MULTI-DOCUMENT RAG TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
