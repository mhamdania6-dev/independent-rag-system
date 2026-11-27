"""Unit tests for answer generation behavior."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.independent_rag.generation.answer_generator import generate_answer


def test_empty_context_does_not_call_llm():
    answer = generate_answer(
        question="What is RAG?",
        retrieved_chunks=[],
        client=None,
        settings=None,
    )

    assert answer == (
        "I could not find relevant information in the documents."
    )


def test_empty_question_is_rejected():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        generate_answer(
            question="   ",
            retrieved_chunks=["RAG combines retrieval with generation."],
            client=None,
            settings=None,
        )


def test_answer_generation_includes_source_labels():
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "Python is used for automation. "
                        "[SOURCE: python.txt | CHUNK: 0]"
                    )
                )
            )
        ]
    )

    settings = SimpleNamespace(llm_model="test-model")

    answer = generate_answer(
        question="What is Python used for?",
        retrieved_chunks=[
            "Python is used for automation and data analysis."
        ],
        source_labels=["[SOURCE: python.txt | CHUNK: 0]"],
        client=client,
        settings=settings,
    )

    assert "[SOURCE: python.txt | CHUNK: 0]" in answer
    assert "Sources:" in answer
    assert answer.endswith(
        "Sources:\n[SOURCE: python.txt | CHUNK: 0]"
    )

    call_arguments = client.chat.completions.create.call_args.kwargs
    user_message = call_arguments["messages"][1]["content"]

    assert "[SOURCE: python.txt | CHUNK: 0]" in user_message
    assert "Python is used for automation" in user_message


def test_source_label_count_must_match_chunk_count():
    with pytest.raises(ValueError, match="source label"):
        generate_answer(
            question="What is Python?",
            retrieved_chunks=["Python is a programming language."],
            source_labels=[],
            client=None,
            settings=None,
        )
