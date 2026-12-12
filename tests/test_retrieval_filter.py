from types import SimpleNamespace

import pytest

from src.independent_rag.retrieval import rag_engine


def test_low_similarity_results_are_filtered(monkeypatch):
    matches = [
        SimpleNamespace(
            score=0.85,
            metadata={
                "text": "Python is used for AI and automation.",
                "source": "python.txt",
                "chunk_index": 0,
                "document_id": "python-id",
            },
        ),
        SimpleNamespace(
            score=0.45,
            metadata={
                "text": "Unrelated content.",
                "source": "other.txt",
                "chunk_index": 0,
                "document_id": "other-id",
            },
        ),
    ]

    monkeypatch.setattr(
        rag_engine,
        "embed_texts",
        lambda *args, **kwargs: [[0.1, 0.2]],
    )
    monkeypatch.setattr(
        rag_engine,
        "search_similar",
        lambda **kwargs: SimpleNamespace(matches=matches),
    )

    captured = {}

    def fake_generate_answer(**kwargs):
        captured["chunks"] = kwargs["retrieved_chunks"]
        return (
    "Python is used for AI and automation. "
    "[SOURCE: python.txt | CHUNK: 0]"
)

    monkeypatch.setattr(
        rag_engine,
        "generate_answer",
        fake_generate_answer,
    )

    response = rag_engine.ask_question(
        question="What is Python used for?",
        embedding_client=None,
        llm_client=None,
        index=None,
        settings=SimpleNamespace(embedding_dimension=768),
        similarity_threshold=0.60,
    )

    assert len(response.sources) == 1
    assert response.sources[0].source == "python.txt"
    assert captured["chunks"] == [
        "Python is used for AI and automation."
    ]


def test_all_low_similarity_results_are_filtered(monkeypatch):
    matches = [
        SimpleNamespace(
            score=0.30,
            metadata={
                "text": "Unrelated information.",
                "source": "other.txt",
                "chunk_index": 0,
            },
        )
    ]

    monkeypatch.setattr(
        rag_engine,
        "embed_texts",
        lambda *args, **kwargs: [[0.1, 0.2]],
    )
    monkeypatch.setattr(
        rag_engine,
        "search_similar",
        lambda **kwargs: SimpleNamespace(matches=matches),
    )

    captured = {}

    def fake_generate_answer(**kwargs):
        captured["chunks"] = kwargs["retrieved_chunks"]
        return "No relevant information found."

    monkeypatch.setattr(
        rag_engine,
        "generate_answer",
        fake_generate_answer,
    )

    response = rag_engine.ask_question(
        question="Explain an unrelated topic.",
        embedding_client=None,
        llm_client=None,
        index=None,
        settings=SimpleNamespace(embedding_dimension=768),
        similarity_threshold=0.60,
    )

    assert response.sources == []
    assert captured["chunks"] == []
    assert response.answer == "No relevant information found."


@pytest.mark.parametrize("threshold", [-1.1, 1.1, float("inf"), float("nan")])
def test_invalid_similarity_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="similarity_threshold"):
        rag_engine.ask_question(
            question="What is Python?",
            embedding_client=None,
            llm_client=None,
            index=None,
            settings=None,
            similarity_threshold=threshold,
        )
