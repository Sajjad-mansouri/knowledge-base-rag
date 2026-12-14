# Knowledge Base RAG API

A document-based Retrieval-Augmented Generation (RAG) backend built with FastAPI. The project aims to let users upload documents, ask questions about their content, and receive context-grounded answers with source citations.

> **Project status:** Under active development. The initial project foundation is being implemented.

## Planned Features

- PDF and DOCX document uploads
- Document validation and secure local storage
- Text extraction and normalization
- Token-based text chunking with overlap
- Embedding generation through a provider-based architecture
- Vector storage and similarity search using PostgreSQL and pgvector
- Context-aware question answering
- Source citations with document and page references
- Conversation and message management
- Automated unit, integration, API, and end-to-end tests

## Technology Stack

- **Language:** Python 3.11+
- **API Framework:** FastAPI
- **Validation and Configuration:** Pydantic v2, Pydantic Settings
- **Database:** PostgreSQL
- **Vector Search:** pgvector
- **ORM:** SQLAlchemy 2.x
- **Migrations:** Alembic
- **AI Provider:** Google Gemini
- **Testing:** Pytest, HTTPX
- **Code Quality:** Ruff, pre-commit
- **Package and Environment Management:** uv
- **Containerization:** Docker, Docker Compose

## Architecture

The application follows a Modular Monolith architecture with clear separation of responsibilities.

Planned high-level components:

- **API Layer:** HTTP endpoints and request/response handling
- **Core:** Application configuration and shared infrastructure
- **Document Processing:** Extraction, normalization, and chunking
- **Storage:** File and database persistence
- **Embedding:** Provider-independent embedding interfaces
- **Retrieval:** Vector similarity search and context selection
- **RAG Pipeline:** Context construction, LLM interaction, and citation handling
- **Conversation:** Conversation and message management

## Project Structure

```text
knowledge-base-rag/
├── src/
│   └── knowledge_base_rag/
│       ├── core/
│       │   ├── __init__.py
│       │   └── config.py
│       ├── __init__.py
│       └── main.py
├── tests/
│   ├── api/
│   │   └── test_health.py
│   └── unit/
│       └── test_config.py
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
└── uv.lock
```

The structure will evolve as implementation progresses.

## Getting Started

### Prerequisites

- Python 3.11+
- uv

### Installation

Clone the repository:

```bash
git clone <repository-url>
cd knowledge-base-rag
```

Install dependencies:

```bash
uv sync --all-groups
```

Create your local environment file:

```bash
cp .env.example .env
```

### Run the API

```bash
uv run uvicorn knowledge_base_rag.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

## Configuration

Application settings are managed through Pydantic Settings.

Environment variables can be defined in a local `.env` file. Refer to `.env.example` for the available configuration options.

Never commit real credentials or secret environment variables.

## Testing

Run the test suite:

```bash
uv run pytest -v
```

Run Ruff checks:

```bash
uv run ruff check .
uv run ruff format --check .
```

Run pre-commit hooks:

```bash
uv run pre-commit run --all-files
```

Tests are organized by type:

- `tests/unit/`
- `tests/integration/`
- `tests/api/`
- `tests/e2e/`

## Development Roadmap

The project is being developed incrementally:

1. Project foundation
2. Database and storage infrastructure
3. Document upload and management
4. Document processing and chunking
5. Embedding generation and vector storage
6. Retrieval engine
7. RAG pipeline
8. API and conversation management
9. Evaluation and reliability
10. Docker and documentation
11. Final portfolio review

## Scope

The initial version focuses on a practical document-based RAG backend.

Frontend development, OCR, GraphRAG, multi-agent workflows, and distributed task processing are outside the initial project scope.

## License

License information will be added when the project is ready for publication.