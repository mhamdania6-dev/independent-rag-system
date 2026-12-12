from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.independent_rag.retrieval.rag_engine import ask_question


@pytest.fixture
def fake_settings():
    return SimpleNamespace(embedding_dimension=768)


def test_ask_question_returns_answer_and_sources(fake_settings):
    fake_match = SimpleNamespace(
        metadata={
            "text": "Python is a general-purpose programming language.",
            "source": "python.txt",
            "chunk_index": 0,
            "document_id": "python-document-id",
        },
        score=0.85,
    )
    fake_results = SimpleNamespace(matches=[fake_match])

    with (
        patch(
            "src.independent_rag.retrieval.rag_engine.embed_texts",
            return_value=[[0.1] * 768],
        ) as mock_embed,
        patch(
            "src.independent_rag.retrieval.rag_engine.search_similar",
            return_value=fake_results,
        ) as mock_search,
        patch(
            "src.independent_rag.retrieval.rag_engine.generate_answer",
            return_value=(
    "Python is a general-purpose programming language. "
    "[SOURCE: python.txt | CHUNK: 0]"
),
        ) as mock_generate,
    ):
        response = ask_question(
            question="What is Python?",
            embedding_client=object(),
            llm_client=object(),
            index=object(),
            settings=fake_settings,
        )

    assert response.question == "What is Python?"
    assert response.answer.startswith("Python is")
    assert len(response.sources) == 1
    assert response.sources[0].source == "python.txt"
    assert response.sources[0].score == 0.85
    assert response.sources[0].document_id == "python-document-id"

    mock_embed.assert_called_once()
    mock_search.assert_called_once()
    mock_generate.assert_called_once()

    generated_arguments = mock_generate.call_args.kwargs

    assert generated_arguments["source_labels"] == [
        "[SOURCE: python.txt | CHUNK: 0]"
    ]

    assert generated_arguments["retrieved_chunks"] == [
        "Python is a general-purpose programming language."
    ]


def test_ask_question_handles_no_retrieved_results(fake_settings):
    fake_results = SimpleNamespace(matches=[])

    with (
        patch(
            "src.independent_rag.retrieval.rag_engine.embed_texts",
            return_value=[[0.1] * 768],
        ),
        patch(
            "src.independent_rag.retrieval.rag_engine.search_similar",
            return_value=fake_results,
        ),
        patch(
            "src.independent_rag.retrieval.rag_engine.generate_answer",
            return_value="I could not find relevant information in the documents.",
        ),
    ):
        response = ask_question(
            question="What is quantum computing?",
            embedding_client=object(),
            llm_client=object(),
            index=object(),
            settings=fake_settings,
        )

    assert response.sources == []
    assert "could not find relevant information" in response.answer


def test_empty_question_is_rejected(fake_settings):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        ask_question(
            question="   ",
            embedding_client=object(),
            llm_client=object(),
            index=object(),
            settings=fake_settings,
        )

def test_ask_question_returns_pdf_page_citations(fake_settings):
    fake_match = SimpleNamespace(
        metadata={
            "text": "RAG retrieves relevant document context.",
            "source": "research.pdf",
            "chunk_index": 4,
            "document_id": "research-document-id",
            "page_numbers": ["2", "3"],
        },
        score=0.91,
    )

    fake_results = SimpleNamespace(matches=[fake_match])

    with (
        patch(
            "src.independent_rag.retrieval.rag_engine.embed_texts",
            return_value=[[0.1] * 768],
        ),
        patch(
            "src.independent_rag.retrieval.rag_engine.search_similar",
            return_value=fake_results,
        ),
        patch(
            "src.independent_rag.retrieval.rag_engine.generate_answer",
            return_value=(
    "RAG retrieves relevant context. "
    "[SOURCE: research.pdf | PAGES: 2, 3 | CHUNK: 4]"
),
        ) as mock_generate,
    ):
        response = ask_question(
            question="What does RAG do?",
            embedding_client=object(),
            llm_client=object(),
            index=object(),
            settings=fake_settings,
        )

    assert response.sources[0].page_numbers == (2, 3)

    assert mock_generate.call_args.kwargs["source_labels"] == [
        "[SOURCE: research.pdf | PAGES: 2, 3 | CHUNK: 4]"
    ]

def test_ask_question_handles_old_vectors_without_page_metadata(
    fake_settings,
):
    fake_match = SimpleNamespace(
        metadata={
            "text": "Python is a programming language.",
            "source": "python.txt",
            "chunk_index": 0,
            "document_id": "python-document-id",
        },
        score=0.85,
    )

    fake_results = SimpleNamespace(matches=[fake_match])

    with (
        patch(
            "src.independent_rag.retrieval.rag_engine.embed_texts",
            return_value=[[0.1] * 768],
        ),
        patch(
            "src.independent_rag.retrieval.rag_engine.search_similar",
            return_value=fake_results,
        ),
        patch(
            "src.independent_rag.retrieval.rag_engine.generate_answer",
            return_value=(
    "Python is a programming language. "
    "[SOURCE: python.txt | CHUNK: 0]"
),
        ) as mock_generate,
    ):
        response = ask_question(
            question="What is Python?",
            embedding_client=object(),
            llm_client=object(),
            index=object(),
            settings=fake_settings,
        )

    assert response.sources[0].page_numbers == ()

    assert mock_generate.call_args.kwargs["source_labels"] == [
        "[SOURCE: python.txt | CHUNK: 0]"
    ]
