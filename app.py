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
    build_assistant_guide,
    get_profile_answer,
)
from src.independent_rag.browser_session import (
    get_browser_tab_identity,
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
from src.independent_rag.intent_router import classify_intent
from src.independent_rag.retrieval.rag_engine import ask_question
from src.independent_rag.session_manager import SessionManager
from src.independent_rag.vector_store import connect_to_index


# ---------------------------------------------------------
# APPLICATION CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

MIN_INTENT_CONFIDENCE = 0.65

st.set_page_config(
    page_title=f"{APPLICATION_NAME} | AI Knowledge Assistant",
    page_icon="✨",
    layout="wide",
)


# ---------------------------------------------------------
# RESPONSE TEMPLATES
# ---------------------------------------------------------

GREETING_RESPONSE = (
    "Hello! I'm HYVON, the AI Knowledge Assistant inside HYRAG. "
    "I can help you understand and search your uploaded documents, "
    "or explain HYVON, HYRAG, and HYVOURA."
)

OUT_OF_SCOPE_RESPONSE = (
    "I'm designed specifically to assist with HYVON, HYRAG, "
    "HYVOURA, and information contained in your uploaded documents. "
    "I can't assist with unrelated general-knowledge questions. "
    "You can ask me about my role, how HYRAG works, HYVOURA's "
    "verified information, or your uploaded PDFs."
)

CLARIFICATION_RESPONSE = (
    "I couldn't confidently identify what you're asking. "
    "Could you clarify whether your question is about HYVON, "
    "HYRAG, HYVOURA, or information in an uploaded document?"
)

NO_DOCUMENTS_RESPONSE = (
    "I don't have any uploaded documents to search yet. "
    "Please upload a PDF using the Document Upload section, "
    "then ask your question again."
)

LOW_CONFIDENCE_RESPONSE = (
    "I'm not sufficiently confident about the intent of your "
    "message to provide a reliable response. Please rephrase "
    "your question or clarify its context."
)


# ---------------------------------------------------------
# INTERFACE STYLING
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# RAG AND SESSION-MANAGER INITIALIZATION
# ---------------------------------------------------------

@st.cache_resource
def initialize_rag():
    """Initialize and cache the RAG clients and Pinecone connection."""

    settings = load_settings()
    embedding_client = create_embedding_client(settings)
    llm_client = create_llm_client(settings)
    index = connect_to_index(settings)

    return settings, embedding_client, llm_client, index


@st.cache_resource
def initialize_session_manager():
    """Initialize one shared session registry manager."""

    return SessionManager(PROJECT_ROOT)


# ---------------------------------------------------------
# BROWSER SESSION INITIALIZATION
# ---------------------------------------------------------


def initialize_browser_session(session_manager, index):
    """
    Resolve the current browser page to its own temporary session.

    The browser tab ID remains stable across refreshes.
    The page-instance ID changes on a full page reload.

    Pending cleanup is retried once for each newly created
    browser session.
    """

    try:
        identity = get_browser_tab_identity()

    except Exception:
        st.error(
            "HYRAG could not read the browser session identity. "
            "Please reload the page. If the issue continues, "
            "check browser storage permissions."
        )
        st.stop()

    if identity is None:
        st.info("Preparing your temporary browser session...")
        st.stop()

    try:
        session = session_manager.start_page_session(
            tab_id=identity["tab_id"],
            page_instance_id=identity["page_instance_id"],
            index=index,
        )

        session_id = session["session_id"]
        namespace = session["namespace"]
        upload_dir = Path(session["upload_dir"])

        if not session_id or not namespace:
            raise RuntimeError(
                "The session registry returned incomplete session data."
            )

        # Retry pending cleanup once for this newly created session.
        retry_key = "hyrag_cleanup_retry_session_id"

        if st.session_state.get(retry_key) != session_id:
            st.session_state[retry_key] = session_id

            try:
                cleanup_results = (
                    session_manager.retry_pending_cleanup(index)
                )

                if any(
                    not cleaned
                    for cleaned in cleanup_results.values()
                ):
                    st.warning(
                        "Some previous temporary sessions are still "
                        "awaiting cleanup. HYRAG will keep the current "
                        "session isolated."
                    )

            except Exception:
                st.warning(
                    "Previous session cleanup could not be retried. "
                    "Your current session remains available."
                )

        session_manager.touch_session(session_id)

        return {
            "session_id": session_id,
            "namespace": namespace,
            "upload_dir": upload_dir,
        }

    except Exception:
        st.error(
            "HYRAG could not initialize your temporary browser session. "
            "Please reload the page. Your existing shared Pinecone "
            "namespaces have not been changed by this application flow."
        )
        st.stop()

def initialize_session_state(session_id):
    """
    Initialize conversation state for the current browser session.

    A new session ID resets the chat and document tracking.
    Normal Streamlit reruns preserve the current state.
    """

    current_session_id = st.session_state.get("hyrag_session_id")

    if current_session_id != session_id:
        st.session_state.hyrag_session_id = session_id
        st.session_state.ingested_docs = {}
        st.session_state.messages = []
        st.session_state.pending_question = None

    else:
        if "ingested_docs" not in st.session_state:
            st.session_state.ingested_docs = {}

        if "messages" not in st.session_state:
            st.session_state.messages = []

        if "pending_question" not in st.session_state:
            st.session_state.pending_question = None


# ---------------------------------------------------------
# DOCUMENT MANAGEMENT
# ---------------------------------------------------------

def save_uploaded_pdf(uploaded_file, upload_dir):
    """Save a PDF inside the current session's upload directory."""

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

    session_upload_dir = Path(upload_dir)
    document_dir = session_upload_dir / content_hash

    document_dir.mkdir(parents=True, exist_ok=True)

    file_path = document_dir / safe_name

    if not file_path.exists():
        file_path.write_bytes(file_bytes)

    return file_path


def process_uploads(
    uploaded_files,
    embedding_client,
    index,
    settings,
    session,
):
    """Ingest PDFs into the current browser session's namespace."""

    for uploaded_file in uploaded_files:
        try:
            file_path = save_uploaded_pdf(
                uploaded_file,
                session["upload_dir"],
            )

            document_id = create_document_id(file_path)

            if document_id in st.session_state.ingested_docs:
                continue

            with st.spinner(
                f"Processing {uploaded_file.name}..."
            ):
                result = ingest_file(
                    file_path=file_path,
                    embedding_client=embedding_client,
                    index=index,
                    settings=settings,
                    namespace=session["namespace"],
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


# ---------------------------------------------------------
# SOURCE DISPLAY
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

def render_sidebar(
    embedding_client,
    index,
    settings,
    session,
):
    """Render document upload and indexed-document information."""

    if st.sidebar.button(
        "+ New Chat",
        use_container_width=True,
    ):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.sidebar.divider()
    st.sidebar.header("Document Upload")

    uploaded_files = st.sidebar.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_uploader_{session['session_id']}",
    )

    if uploaded_files:
        process_uploads(
            uploaded_files,
            embedding_client,
            index,
            settings,
            session,
        )

    st.sidebar.divider()
    st.sidebar.subheader("Indexed Documents")

    if st.session_state.ingested_docs:
        for document in st.session_state.ingested_docs.values():
            st.sidebar.markdown(
                f"📄 **{document['name']}**"
            )

            st.sidebar.caption(
                f"{document['chunks']} chunks | "
                f"{document['vectors']} vectors"
            )

    else:
        st.sidebar.caption(
            "No documents indexed in this session."
        )


# ---------------------------------------------------------
# WELCOME SCREEN
# ---------------------------------------------------------

def render_welcome_screen():
    """Display the initial HYRAG welcome screen and suggestions."""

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


# ---------------------------------------------------------
# CHAT DISPLAY
# ---------------------------------------------------------

def render_chat_history():
    """Display previous conversation messages and their sources."""

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                if message.get(
                    "show_sources",
                    bool(message.get("sources")),
                ):
                    display_sources(
                        message.get("sources", [])
                    )


# ---------------------------------------------------------
# INTENT-BASED RESPONSE GENERATION
# ---------------------------------------------------------

def generate_profile_response(question, llm_client, settings):
    """
    Generate an answer using trusted assistant-profile information only.

    Uploaded documents and general knowledge are not supplied to this
    generation path.
    """

    direct_answer = get_profile_answer(question)

    if direct_answer:
        return direct_answer

    trusted_guide = build_assistant_guide()

    completion = llm_client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are HYVON, the AI Knowledge Assistant inside "
                    "HYRAG, developed by HYVOURA.\n\n"
                    "Answer questions about your identity, role, work, "
                    "capabilities, HYRAG, and HYVOURA using ONLY the "
                    "trusted profile information below.\n\n"
                    "Do not use general knowledge, assumptions, or "
                    "uploaded documents. Do not invent company services, "
                    "achievements, addresses, contact details, or claims. "
                    "If the requested information is not present, say "
                    "that the information is not available in your "
                    "verified profile.\n\n"
                    "Keep the answer professional, clear, and concise.\n\n"
                    f"TRUSTED PROFILE:\n{trusted_guide}"
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        temperature=0.1,
        max_tokens=500,
    )

    answer = completion.choices[0].message.content

    if not answer or not answer.strip():
        raise ValueError("The profile response was empty.")

    return answer.strip()


# ---------------------------------------------------------
# QUESTION PROCESSING
# ---------------------------------------------------------

def process_question(
    question,
    embedding_client,
    llm_client,
    index,
    settings,
    session,
):
    """Classify the question and execute only its permitted response path."""

    question = question.strip()

    if not question:
        return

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
            # The current question is excluded from history because it
            # is already passed separately to the classifier.
            conversation_history = st.session_state.messages[:-1]

            with st.spinner("Understanding your question..."):
                intent_result = classify_intent(
                    question=question,
                    client=llm_client,
                    settings=settings,
                    conversation_history=conversation_history,
                )

            intent = intent_result.intent
            confidence = intent_result.confidence

            # Fail closed when classification is uncertain.
            if confidence < MIN_INTENT_CONFIDENCE:
                answer = LOW_CONFIDENCE_RESPONSE
                sources = []
                show_sources = False

            elif intent == "greeting":
                answer = GREETING_RESPONSE
                sources = []
                show_sources = False

            elif intent == "assistant_profile":
                with st.spinner("Preparing a verified response..."):
                    answer = generate_profile_response(
                        question=question,
                        llm_client=llm_client,
                        settings=settings,
                    )

                sources = []
                show_sources = False

            elif intent == "document_question":
                if not st.session_state.ingested_docs:
                    answer = NO_DOCUMENTS_RESPONSE
                    sources = []
                    show_sources = False

                else:
                    with st.spinner("Searching your documents..."):
                        response = ask_question(
                            question=question,
                            embedding_client=embedding_client,
                            llm_client=llm_client,
                            index=index,
                            settings=settings,
                            top_k=5,
                            namespace=session["namespace"],
                        )

                    answer = response.answer
                    sources = response.sources
                    show_sources = True

            elif intent == "out_of_scope":
                answer = OUT_OF_SCOPE_RESPONSE
                sources = []
                show_sources = False

            else:
                # Includes the clarification intent and any unexpected
                # intent value. Never fall through to document retrieval.
                answer = CLARIFICATION_RESPONSE
                sources = []
                show_sources = False

            st.markdown(answer)

            if show_sources:
                display_sources(sources)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "show_sources": show_sources,
                    "intent": intent,
                    "intent_confidence": confidence,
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
                "I couldn't process your request reliably. "
                "Please try again. If the issue continues, "
                "check the application configuration."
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


# ---------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------

def main():
    """Run the HYRAG Streamlit application."""

    inject_custom_css()

    st.title(APPLICATION_NAME)
    st.caption(APPLICATION_TAGLINE)

    st.markdown(
        f"**{ASSISTANT_NAME}** · AI Knowledge Assistant"
    )

    st.write(
        "Chat with your documents, explore information, "
        "and get answers grounded in your uploaded PDFs."
    )

    # -----------------------------------------------------
    # 1. Initialize shared RAG infrastructure.
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # 2. Initialize the browser-specific session.
    # -----------------------------------------------------

    try:
        session_manager = initialize_session_manager()

        session = initialize_browser_session(
            session_manager=session_manager,
            index=index,
        )

    except Exception:
        st.error(
            "Could not initialize your temporary browser session. "
            "Please reload the page."
        )
        st.stop()

    # -----------------------------------------------------
    # 3. Initialize state for this session ID.
    # -----------------------------------------------------

    initialize_session_state(session["session_id"])

    # -----------------------------------------------------
    # 4. Explain temporary document isolation.
    # -----------------------------------------------------

    st.info(
        "Your uploaded PDFs, conversation, and document vectors "
        "are isolated to this temporary browser session. "
        "Refreshing the page starts a new session."
    )

    # -----------------------------------------------------
    # 5. Render sidebar.
    # -----------------------------------------------------

    render_sidebar(
        embedding_client=embedding_client,
        index=index,
        settings=settings,
        session=session,
    )

    # -----------------------------------------------------
    # 6. Welcome screen or conversation divider.
    # -----------------------------------------------------

    if (
        not st.session_state.messages
        and not st.session_state.pending_question
    ):
        render_welcome_screen()

    else:
        st.divider()

    # -----------------------------------------------------
    # 7. Previous conversation.
    # -----------------------------------------------------

    render_chat_history()

    # -----------------------------------------------------
    # 8. Chat input.
    # -----------------------------------------------------

    question = st.chat_input("Message HYVON...")

    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    if question:
        process_question(
            question=question,
            embedding_client=embedding_client,
            llm_client=llm_client,
            index=index,
            settings=settings,
            session=session,
        )


if __name__ == "__main__":
    main()
