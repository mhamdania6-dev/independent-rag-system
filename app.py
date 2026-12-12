"""Streamlit PDF chat application for HYRAG."""

import hashlib
import re
from pathlib import Path

import streamlit as st

from src.independent_rag.assistant_profile import (
    APPLICATION_NAME,
    APPLICATION_TAGLINE,
    ASSISTANT_NAME,
    WELCOME_MESSAGE,
    get_profile_answer,
)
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

PINECONE_NAMESPACE = "midterm-pdf-chat"

def inject_custom_css():
    """Apply HYRAG's premium interface styling."""

    st.markdown(
        """
        <style>
        @import url(
            'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
        );

        :root {
            --hyrag-bg: #0b1020;
            --hyrag-surface: #111a2e;
            --hyrag-card: #151f35;
            --hyrag-border: rgba(148, 163, 184, 0.15);
            --hyrag-text: #e5e7eb;
            --hyrag-muted: #94a3b8;
            --hyrag-accent: #818cf8;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(
                    ellipse at 50% 0%,
                    rgba(79, 70, 229, 0.13),
                    transparent 45%
                ),
                var(--hyrag-bg);
            color: var(--hyrag-text);
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebar"] {
            background: #0e1729;
            border-right: 1px solid var(--hyrag-border);
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.5rem;
        }

        .block-container {
            max-width: 1100px;
            padding-top: 2.5rem;
            padding-bottom: 6rem;
        }

        h1, h2, h3 {
            letter-spacing: -0.04em;
            font-weight: 700 !important;
        }

        [data-testid="stChatMessage"] {
            background: rgba(21, 31, 53, 0.72);
            border: 1px solid var(--hyrag-border);
            border-radius: 18px;
            padding: 1rem;
            margin-bottom: 1rem;
        }

        [data-testid="stChatInput"] {
            border: 1px solid rgba(129, 140, 248, 0.35);
            border-radius: 16px;
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: var(--hyrag-accent);
            box-shadow: 0 0 0 2px rgba(129, 140, 248, 0.12);
        }

        .stButton > button {
            border-radius: 12px;
            border: 1px solid var(--hyrag-border);
            min-height: 42px;
            font-weight: 600;
            transition: all 0.2s ease;
        }

        .stButton > button:hover {
            border-color: var(--hyrag-accent);
            color: var(--hyrag-accent);
        }

        [data-testid="stFileUploader"] {
            background: rgba(21, 31, 53, 0.6);
            border: 1px dashed rgba(129, 140, 248, 0.4);
            border-radius: 16px;
            padding: 0.5rem;
        }

        [data-testid="stExpander"] {
            border: 1px solid var(--hyrag-border);
            border-radius: 12px;
        }

        [data-testid="stAlert"] {
            border-radius: 12px;
        }

        @media (max-width: 768px) {
            .block-container {
                padding: 1.2rem 1rem 5rem;
            }

            h1 {
                font-size: 1.8rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

# Keep the midterm project separate from the original documents namespace.
PINECONE_NAMESPACE = "midterm-pdf-chat"


st.set_page_config(
    page_title=f"{APPLICATION_NAME} | AI Knowledge Assistant",
    page_icon="✨",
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

    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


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

        except Exception:
            st.error(
                f"Could not process {uploaded_file.name}. "
                "Please check the PDF and application configuration."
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
    """Run the HYRAG Streamlit application."""

    initialize_session_state()

    inject_custom_css()

def inject_custom_css():
    """Apply HYRAG's premium dark SaaS interface."""

    st.markdown(
        """
        <style>
        @import url(
            'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
        );

        :root {
            --bg: #0B1020;
            --sidebar: #0E1729;
            --surface: #111A2E;
            --card: #17233B;
            --border: rgba(148, 163, 184, 0.16);
            --text: #E5E7EB;
            --muted: #94A3B8;
            --accent: #818CF8;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: var(--bg);
            color: var(--text);
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebar"] {
            background: var(--sidebar);
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] * {
            color: var(--text);
        }

        .block-container {
            max-width: 1050px;
            padding-top: 2.5rem;
            padding-bottom: 7rem;
        }

        h1, h2, h3 {
            color: var(--text) !important;
            font-weight: 700 !important;
            letter-spacing: -0.035em;
        }

        p, label, span, li {
            color: var(--text);
        }

        [data-testid="stCaptionContainer"] p {
            color: var(--muted) !important;
        }

        [data-testid="stChatMessage"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1.1rem;
            margin-bottom: 1rem;
        }

        [data-testid="stChatInput"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: var(--accent);
            box-shadow: 0 0 0 1px var(--accent);
        }

        [data-testid="stChatInput"] textarea {
            color: var(--text) !important;
        }

        [data-testid="stBottom"] {
            background: var(--bg);
        }

        [data-testid="stBottom"] > div {
            background: var(--bg);
        }

        [data-testid="stFileUploader"] {
            background: var(--surface);
            border: 1px dashed rgba(129, 140, 248, 0.45);
            border-radius: 14px;
            padding: 12px;
        }

        [data-testid="stFileUploader"] section {
            background: var(--surface) !important;
            border: none !important;
        }

        [data-testid="stFileUploader"] button {
            background: var(--card) !important;
            color: var(--text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 9px !important;
        }

        .stButton > button {
            background: var(--surface);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 11px;
            min-height: 44px;
            font-weight: 600;
            transition: all 0.2s ease;
        }

        .stButton > button:hover {
            border-color: var(--accent);
            color: var(--accent);
            background: var(--card);
        }

        [data-testid="stAlert"] {
            border-radius: 12px;
        }

        [data-testid="stExpander"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
        }

        hr {
            border-color: var(--border);
        }

        @media (max-width: 768px) {
            .block-container {
                padding: 1.2rem 1rem 5rem;
            }

            h1 {
                font-size: 1.8rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Start a new conversation without deleting indexed documents.
    if st.sidebar.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.title(APPLICATION_NAME)
    st.caption(APPLICATION_TAGLINE)

    st.markdown(
        f"**{ASSISTANT_NAME}** · AI Knowledge Assistant"
    )

    st.write(
        "Chat with your documents, explore information, "
        "and get answers grounded in your uploaded PDFs."
    )

    st.info(
        "Your uploaded documents are processed in a separate "
        "Pinecone namespace for this midterm project."
    )

    # Initialize RAG components.
    try:
        settings, embedding_client, llm_client, index = (
            initialize_rag()
        )
    except Exception:
        st.error(
            "Could not initialize the RAG system. "
            "Please check your application configuration."
        )
        st.stop()

    # Document upload section.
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

    # Indexed documents section.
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

    # Welcome screen.
    if (
        not st.session_state.messages
        and not st.session_state.pending_question
    ):
        st.divider()

        st.markdown(
            "<h1 style='text-align:center;'>"
            "What would you like to explore?"
            "</h1>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"<p style='text-align:center; font-size:18px;'>"
            f"{WELCOME_MESSAGE}"
            f"</p>",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button(
                "Summarize my documents",
                use_container_width=True,
            ):
                st.session_state.pending_question = (
                    "Please summarize my uploaded documents."
                )
                st.rerun()

        with col2:
            if st.button(
                "Find important information",
                use_container_width=True,
            ):
                st.session_state.pending_question = (
                    "What are the most important points in my documents?"
                )
                st.rerun()

        col3, col4 = st.columns(2)

        with col3:
            if st.button(
                "Explain a topic",
                use_container_width=True,
            ):
                st.session_state.pending_question = (
                    "Explain the main topics covered in my documents."
                )
                st.rerun()

        with col4:
            if st.button(
                "Compare documents",
                use_container_width=True,
            ):
                st.session_state.pending_question = (
                    "Compare the key information across my uploaded documents."
                )
                st.rerun()

    else:
        st.divider()

    # Restore previous conversation messages.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                if message.get(
                    "show_sources",
                    bool(message.get("sources")),
                ):
                    display_sources(message.get("sources", []))

    # Chat input.
    question = st.chat_input("Message HYVON...")

    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    # Process a new question.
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
                is_profile_question = (
                    get_profile_answer(question) is not None
                )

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

                if not is_profile_question:
                    display_sources(response.sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "sources": response.sources,
                        "show_sources": not is_profile_question,
                    }
                )

            except ValueError as exc:
                error_message = str(exc)
                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "sources": [],
                        "show_sources": False,
                    }
                )

            except Exception:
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
                        "show_sources": False,
                    }
                )


if __name__ == "__main__":
    main()
