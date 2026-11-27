import pytest

from src.independent_rag.config import load_settings


def set_required_credentials(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")


def test_default_similarity_threshold(monkeypatch):
    set_required_credentials(monkeypatch)
    monkeypatch.delenv("SIMILARITY_THRESHOLD", raising=False)

    settings = load_settings()

    assert settings.similarity_threshold == 0.60


def test_custom_similarity_threshold(monkeypatch):
    set_required_credentials(monkeypatch)
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.75")

    settings = load_settings()

    assert settings.similarity_threshold == 0.75


@pytest.mark.parametrize(
    "value",
    ["invalid", "1.5", "-1.5", "nan", "inf"],
)
def test_invalid_similarity_threshold_is_rejected(monkeypatch, value):
    set_required_credentials(monkeypatch)
    monkeypatch.setenv("SIMILARITY_THRESHOLD", value)

    with pytest.raises(ValueError, match="SIMILARITY_THRESHOLD"):
        load_settings()
