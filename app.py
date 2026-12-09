
"""Streamlit PDF chat application for the Independent RAG System."""

import hashlib
import re
from pathlib import Path

import streamlit as st

from src.independent_rag.config import load_settings
from src.independent_rag.embeddings import create_embedding_client
from src.independent_rag.generation.answer_generator import (
    create_llm_client,
)
from src.independent_rag.ingestion.pipeline import (
    create_document_id,
    ingest_file,
)
from src.independent_rag.retrieval.rag_engine import ask_question
from src.independent_rag.vector_store import connect_to_index


PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

# Keep the midterm project separate from the original documents namespace.
PINECONE_NAMESPACE = "midterm-pdf-chat"


st.set_page_config(
    page_title="PDF Chat | Independent RAG",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource
def initialize_rag():
    """Initialize and cache the RAG clients and Pinecone connection."""

    settings = load_settings()
    embedding_client = create_embedding_client(settings)
    llm_client = create_llm_client(settings)
    index = connect_to_index(settings)

    return settings, embedding_client, llm_client, index


def save_uploaded_pdf(uploaded_file):
    """Save a PDF safely using a content-hash directory."""

    file_bytes = uploaded_file.getvalue()
    content_hash = hashlib.sha256(file_bytes).hexdigest()

    original_name = Path(uploaded_file.name).name
    safe_name = re.sub(
        r"[^A-Za-z0-9._-]",
        "_",
        original_name,
    )

    if not safe_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    document_dir = UPLOAD_DIR / content_hash
    document_dir.mkdir(parents=True, exist_ok=True)

    file_path = document_dir / safe_name

    if not file_path.exists():
        file_path.write_bytes(file_bytes)

    return file_path


def initialize_session_state():
    """Create session-state values once per user session."""

    if "ingested_docs" not in st.session_state:
        st.session_state.ingested_docs = {}

    if "messages" not in st.session_state:
        st.session_state.messages = []


def process_uploads(uploaded_files, embedding_client, index, settings):
    """Ingest newly uploaded PDFs without repeating session work."""

    for uploaded_file in uploaded_files:
        try:
            file_path = save_uploaded_pdf(uploaded_file)
            document_id = create_document_id(file_path)

            if document_id in st.session_state.ingested_docs:
                continue

            with st.spinner(f"Processing {uploaded_file.name}..."):
                result = ingest_file(
                    file_path=file_path,
                    embedding_client=embedding_client,
                    index=index,
                    settings=settings,
                    namespace=PINECONE_NAMESPACE,
                )

            st.session_state.ingested_docs[document_id] = {
                "name": uploaded_file.name,
                "chunks": result.chunks_created,
                "vectors": result.vectors_upserted,
            }

            st.success(
                f"{uploaded_file.name}: "
                f"{result.chunks_created} chunks indexed."
            )

        except Exception as exc:
            st.error(
                f"Could not process {uploaded_file.name}: {exc}"
            )


def display_sources(sources):
    """Display retrieved filenames and exact PDF page references."""

    if not sources:
        st.caption("No relevant document sources were retrieved.")
        return

    with st.expander("View retrieved sources"):
        for number, source in enumerate(sources, start=1):
            st.markdown(f"**{number}. {source.source}**")

            if source.page_numbers:
                pages = ", ".join(
                    str(page) for page in source.page_numbers
                )
                st.caption(f"PDF pages: {pages}")
            else:
                st.caption("Page number unavailable.")

            st.caption(
                f"Chunk: {source.chunk_index} | "
                f"Similarity: {source.score:.3f}"
            )


def main():
    initialize_session_state()

    st.title("📄 Chat with Your PDFs")
    st.write(
        "Upload PDF documents and ask questions. "
        "Answers are generated using retrieved document content."
    )

    st.info(
        "Your uploaded documents are processed in a separate "
        "Pinecone namespace for this midterm project."
    )

    try:
        settings, embedding_client, llm_client, index = (
            initialize_rag()
        )
    except Exception as exc:
        st.error(f"Could not initialize the RAG system: {exc}")
        st.stop()

    st.sidebar.header("Document Upload")

    uploaded_files = st.sidebar.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        process_uploads(
            uploaded_files,
            embedding_client,
            index,
            settings,
        )

    st.sidebar.divider()
    st.sidebar.subheader("Indexed Documents")

    if st.session_state.ingested_docs:
        for document in st.session_state.ingested_docs.values():
            st.sidebar.markdown(f"📄 **{document['name']}**")
            st.sidebar.caption(
                f"{document['chunks']} chunks | "
                f"{document['vectors']} vectors"
            )
    else:
        st.sidebar.caption("No documents indexed in this session.")

    st.divider()
    st.subheader("Ask a question")

    # Restore previous conversation messages.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                display_sources(message.get("sources", []))

    question = st.chat_input(
        "Ask something about your uploaded PDFs..."
    )

    if question:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your documents..."):
                    response = ask_question(
                        question=question,
                        embedding_client=embedding_client,
                        llm_client=llm_client,
                        index=index,
                        settings=settings,
                        top_k=5,
                        namespace=PINECONE_NAMESPACE,
                    )

                st.markdown(response.answer)
                display_sources(response.sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "sources": response.sources,
                    }
                )

            except Exception as exc:
                error_message = (
                    "An error occurred while answering your question. "
                    "Please check the application configuration."
                )

                st.error(error_message)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "sources": [],
                    }
                )


if __name__ == "__main__":
    main()
