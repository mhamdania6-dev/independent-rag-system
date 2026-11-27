"""Grounded answer generation using the Groq API."""

from groq import Groq

from src.independent_rag.config import Settings


def create_llm_client(settings: Settings) -> Groq:
    """Create an authenticated Groq client."""

    return Groq(api_key=settings.groq_api_key)


def generate_answer(
    question: str,
    retrieved_chunks: list[str],
    client: Groq,
    settings: Settings,
    source_labels: list[str] | None = None,
) -> str:
    """Generate an answer grounded in retrieved document context."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:
        return "I could not find relevant information in the documents."

    if source_labels is None:
        source_labels = [
            f"[SOURCE: Document {i + 1}]"
            for i in range(len(retrieved_chunks))
        ]

    if len(source_labels) != len(retrieved_chunks):
        raise ValueError(
            "Each retrieved chunk must have exactly one source label."
        )

    context_parts = []

    for label, chunk in zip(source_labels, retrieved_chunks):
        context_parts.append(
            f"{label}\n{chunk}"
        )

    context = "\n\n".join(context_parts)

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a document-grounded question-answering "
                    "assistant. Answer using only the supplied context. "
                    "Do not invent facts or introduce unsupported claims. "
                    "Cite supporting information using the exact source "
                    "labels provided in the context. Never invent, modify, "
                    "or cite a source label that was not provided. "
                    "If the context does not contain enough information, "
                    "clearly state that the available documents do not "
                    "provide enough information."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"DOCUMENT CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}\n\n"
                    "Provide a clear and direct answer. Include the "
                    "relevant source labels as citations."
                ),
            },
        ],
        temperature=0.2,
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("Groq returned an empty answer.")

    formatted_sources = "\n".join(source_labels)

    return (
        f"{answer.strip()}\n\n"
        f"Sources:\n{formatted_sources}"
    )
