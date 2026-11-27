# Independent RAG System

An independent Retrieval-Augmented Generation (RAG) system built with Python, Google Gemini embeddings, Pinecone vector database, and Groq-powered language models.

The project demonstrates a modular RAG architecture that loads documents, splits them into chunks, generates embeddings, stores vectors, retrieves relevant context, and generates answers grounded in retrieved documents.

> **Project status:** Initial development release. Core ingestion, retrieval, answer generation, and integration testing are implemented. A user interface and CLI are not yet available.

## Features

- **Document loading:** Supports `.txt` and `.pdf` files.
- **Text chunking:** Splits documents into manageable overlapping chunks.
- **Embedding generation:** Uses Google's `gemini-embedding-001` model.
- **Vector storage:** Stores and searches embeddings using Pinecone.
- **Batch ingestion:** Processes multiple supported documents from a directory.
- **Semantic retrieval:** Finds relevant document chunks using vector similarity.
- **Grounded answer generation:** Uses Groq to generate answers from retrieved context.
- **Source references:** Includes source names and chunk identifiers in generated responses.
- **Similarity filtering:** Filters retrieved results using a configurable similarity threshold.
- **Automated tests:** Includes unit tests and real-service integration scripts.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Embedding model | Google Gemini `gemini-embedding-001` |
| LLM provider | Groq |
| LLM model | `openai/gpt-oss-20b` |
| Vector database | Pinecone |
| PDF processing | pypdf |
| Environment configuration | python-dotenv |
| Testing | pytest |

## Architecture

The system follows this workflow:

1. Load documents from `.txt` or `.pdf` files.
2. Split document text into chunks.
3. Generate embeddings for each chunk.
4. Store vectors and metadata in Pinecone.
5. Convert a user's question into an embedding.
6. Retrieve the most relevant document chunks.
7. Filter results using the similarity threshold.
8. Send retrieved context to the Groq language model.
9. Generate an answer with source references.

## Project Structure

```text
independent-rag-system/
│
├── data/
│   └── .gitkeep
│
├── docs/
│
├── src/
│   └── independent_rag/
│       ├── ingestion/
│       │   ├── document_loader.py
│       │   ├── chunking.py
│       │   └── pipeline.py
│       │
│       ├── retrieval/
│       │   └── rag_engine.py
│       │
│       ├── generation/
│       │   └── answer_generator.py
│       │
│       ├── config.py
│       ├── embeddings.py
│       └── vector_store.py
│
├── tests/
│   ├── test_answer_generator.py
│   ├── test_chunking.py
│   ├── test_config.py
│   ├── test_document_loader.py
│   ├── test_ingestion_pipeline.py
│   ├── test_rag_engine.py
│   ├── test_rag_pipeline.py
│   ├── test_retrieval_filter.py
│   ├── test_vector_search.py
│   ├── check_multi_document_retrieval.py
│   └── run_multi_document_rag.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.12
- Google Gemini API key
- Groq API key
- Pinecone API key
- A Pinecone index configured with:
  - Dimension: `768`
  - Metric: `cosine`
  - Cloud: `aws`
  - Region: `us-east-1`

The Pinecone index name must match the value configured in your environment.

## Installation

Clone the repository:

```powershell
git clone <YOUR_REPOSITORY_URL>
cd independent-rag-system
```

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Environment Configuration

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` locally and replace the placeholder values with your own API credentials.

Example configuration:

```dotenv
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key

PINECONE_INDEX_NAME=independent-rag-index
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIMENSION=768
LLM_MODEL=openai/gpt-oss-20b

SIMILARITY_THRESHOLD=0.60
```

**Security:** Never commit your `.env` file or publish API credentials.

## Document Ingestion

The ingestion pipeline supports `.txt` and `.pdf` documents.

It provides:

- `ingest_file()` to process an individual document.
- `ingest_directory()` to process supported files directly inside a directory.

The ingestion workflow loads each document, creates chunks, generates document embeddings, and upserts vectors with metadata into Pinecone.

The default namespace is `documents`.

Document identifiers are generated using the resolved file path. Moving a document can therefore produce a different identifier.

## Running Tests

Run the automated test suite:

```powershell
python -m pytest -q
```

Run Python compilation checks:

```powershell
python -m compileall -q src\independent_rag tests
```

## Integration Testing

The project includes scripts that connect to the configured external services.

Verify multi-document semantic retrieval:

```powershell
python -m tests.check_multi_document_retrieval
```

Run the end-to-end RAG integration test:

```powershell
python -m tests.run_multi_document_rag
```

The integration test uses Gemini for query embeddings, Pinecone for vector retrieval, and Groq for answer generation.

These scripts expect relevant document vectors to already exist in the configured Pinecone index and namespace.

Unlike mocked unit tests, integration tests require working API credentials, network access, and a correctly configured Pinecone index. External API usage may be subject to provider limits.

## Source References

Generated responses include source labels identifying the retrieved document and chunk.

The system also returns retrieval metadata, including:

- Source filename or path
- Similarity score
- Chunk index
- Document ID, when available

Source references improve traceability, but they do not independently guarantee that every generated statement is fully supported by the retrieved content.

## Current Limitations

- No graphical user interface.
- No command-line application for interactive questions.
- Supports TXT and PDF document ingestion.
- Directory ingestion processes files directly inside the selected directory, not recursively.
- Documents must be ingested before they can be retrieved.
- Existing vectors are not automatically removed when source documents are changed or moved.
- Answer quality depends on document quality, retrieval relevance, and the language model.

## Future Development

Planned improvements include:

- User-friendly interface.
- Interactive document upload and question answering.
- Improved document management.
- Retrieval evaluation and quality metrics.
- More advanced retrieval strategies.
- Deployment and production-readiness improvements.

## Learning Objectives

This project is an independent practical implementation of core Generative AI engineering concepts:

- Embedding models
- Vector databases
- Semantic search
- Document chunking
- Retrieval-Augmented Generation
- Context-grounded LLM responses
- Source traceability
- Modular Python architecture
- Automated and integration testing

---

**Built as an independent Generative AI engineering practice project.**