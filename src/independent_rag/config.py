"""Central configuration for the independent RAG system."""

import os
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)


def get_setting(name: str, default: str | None = None) -> str | None:
    """Read a setting from environment variables or Streamlit Secrets."""

    value = os.getenv(name)

    if value:
        return value

    try:
        import streamlit as st

        value = st.secrets.get(name, default)
        return str(value) if value is not None else default
    except Exception:
        return default


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    google_api_key: str
    groq_api_key: str
    pinecone_api_key: str

    pinecone_index_name: str
    pinecone_cloud: str
    pinecone_region: str

    embedding_model: str
    embedding_dimension: int

    llm_model: str

    similarity_threshold: float = 0.60


def load_settings() -> Settings:
    """Load and validate application settings."""

    required_variables = [
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "PINECONE_API_KEY",
    ]

    values = {name: get_setting(name) for name in required_variables}

    missing = [
        name for name, value in values.items()
        if not value or value.strip().startswith("your_")
    ]

    if missing:
        raise ValueError(
            "Missing or placeholder API credentials: "
            + ", ".join(missing)
            + ". Configure them in .env or Streamlit Secrets."
        )

    try:
        dimension = int(get_setting("EMBEDDING_DIMENSION", "768"))
    except ValueError as exc:
        raise ValueError(
            "EMBEDDING_DIMENSION must be an integer."
        ) from exc

    if dimension <= 0:
        raise ValueError("EMBEDDING_DIMENSION must be positive.")

    try:
        threshold = float(get_setting("SIMILARITY_THRESHOLD", "0.60"))
    except ValueError as exc:
        raise ValueError(
            "SIMILARITY_THRESHOLD must be a number."
        ) from exc

    if not isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError(
            "SIMILARITY_THRESHOLD must be between -1.0 and 1.0."
        )

    return Settings(
        google_api_key=values["GOOGLE_API_KEY"],
        groq_api_key=values["GROQ_API_KEY"],
        pinecone_api_key=values["PINECONE_API_KEY"],
        pinecone_index_name=get_setting(
            "PINECONE_INDEX_NAME", "independent-rag-index"
        ),
        pinecone_cloud=get_setting("PINECONE_CLOUD", "aws"),
        pinecone_region=get_setting("PINECONE_REGION", "us-east-1"),
        embedding_model=get_setting(
            "EMBEDDING_MODEL", "gemini-embedding-001"
        ),
        embedding_dimension=dimension,
        llm_model=get_setting(
            "LLM_MODEL", "openai/gpt-oss-20b"
        ),
        similarity_threshold=threshold,
    )
