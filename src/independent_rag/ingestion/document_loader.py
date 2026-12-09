"""Document loading utilities for TXT and PDF files."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentPage:
    """Represents extracted text from one PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """Represents extracted document content and its source."""

    text: str
    source: str
    file_type: str
    pages: tuple[DocumentPage, ...] = ()


def load_document(file_path: str | Path) -> LoadedDocument:
    """Load text from a supported document."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    suffix = path.suffix.lower()
    pages = ()

    if suffix == ".txt":
        text = path.read_text(encoding="utf-8")

    elif suffix == ".pdf":
        reader = PdfReader(str(path))

        extracted_pages = tuple(
            DocumentPage(
                page_number=page_number,
                text=page.extract_text() or "",
            )
            for page_number, page in enumerate(reader.pages, start=1)
        )

        pages = extracted_pages
        text = "\n".join(page.text for page in pages)

    else:
        raise ValueError(
            f"Unsupported file type: {suffix}. "
            "Supported formats are .txt and .pdf."
        )

    if not text.strip():
        raise ValueError(
            f"No extractable text found in document: {path.name}"
        )

    return LoadedDocument(
        text=text,
        source=path.name,
        file_type=suffix.lstrip("."),
        pages=pages,
    )