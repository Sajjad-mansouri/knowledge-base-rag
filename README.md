# Knowledge Base RAG API

A document-based Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **PostgreSQL**, **pgvector**, and **Google Gemini**.

The application allows users to upload PDF and DOCX documents, process their content, organize documents into conversations, and ask questions that are answered using retrieved document context and source references.

> **Project status:** Core API, document processing, embedding generation, vector retrieval, RAG pipeline, conversation management, and evaluation infrastructure are implemented. Docker Compose currently provides the PostgreSQL infrastructure.

## Features

### Document Management

- PDF and DOCX document uploads
- File type, content, and size validation
- Secure local filesystem storage
- PDF and DOCX text extraction
- Text normalization and token-based chunking
- Configurable chunk overlap
- Document processing status management
- SHA-256 document checksums
- Protection against invalid and oversized DOCX archives

### Embeddings and Retrieval

- Provider-based embedding architecture
- Google Gemini embedding integration
- PostgreSQL vector storage with pgvector
- Cosine similarity search
- Conversation-scoped document retrieval
- Configurable retrieval limits
- Filtering by document processing status

### RAG Pipeline

- Context-aware question answering
- Token-budget-aware context construction
- Google Gemini generation integration
- Source references in generated responses
- Abstention when relevant context is unavailable
- Separation between retrieval, context construction, and generation

### Conversation Management

- Conversation creation and management
- Conversation title updates
- Document attachment and detachment
- Multiple conversations can reference the same document
- Conversation message history
- Conversation-based chat endpoint
- Idempotent document attachment

### Evaluation

Four independent evaluation pipelines are implemented:

| Evaluation | Purpose |
|---|---|
| Retrieval | Measures document retrieval quality |
| Answers | Evaluates answer correctness and response behavior |
| Semantic | Evaluates semantic answer quality using an LLM judge |
| Latency | Measures retrieval, context-building, generation, and end-to-end latency |

Evaluation uses a dedicated PostgreSQL database and isolated local storage.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| API Framework | FastAPI |
| Validation | Pydantic v2 |
| Configuration | Pydantic Settings |
| Database | PostgreSQL 17 |
| Vector Search | pgvector |
| ORM | SQLAlchemy 2.x |
| Database Driver | asyncpg |
| Migrations | Alembic |
| AI Provider | Google Gemini |
| PDF Extraction | pypdf |
| DOCX Extraction | python-docx |
| Testing | pytest, pytest-asyncio, HTTPX |
| Code Quality | Ruff, pre-commit |
| Package Management | uv |
| Database Infrastructure | Docker Compose |

## Architecture

The application follows a **Modular Monolith** architecture with separated responsibilities.

### Main Modules

- **API:** FastAPI routes, request validation, and response handling.
- **Core:** Application configuration, database infrastructure, and shared components.
- **Documents:** Upload, validation, extraction, chunking, and processing.
- **Storage:** Local filesystem storage.
- **Embeddings:** Embedding provider interfaces and Gemini implementation.
- **Retrieval:** Vector similarity search and retrieval services.
- **Generation:** Context construction, token counting, and response generation.
- **Conversations:** Conversation, document association, and message management.
- **Models:** SQLAlchemy database models.

### Data and Processing Flow

1. A client uploads a PDF or DOCX document.
2. The application validates and stores the original file.
3. The document processing service extracts and normalizes its text.
4. The text is divided into overlapping chunks.
5. Gemini generates embeddings for the chunks.
6. Chunks and embeddings are persisted in PostgreSQL with pgvector.
7. Documents are attached to conversations.
8. A user submits a question through the conversation chat endpoint.
9. The retrieval service searches the eligible documents associated with that conversation.
10. The context builder constructs a token-budget-aware context.
11. Gemini generates an answer using the retrieved context.
12. The API returns the answer and its source references.

Document processing is synchronous. Files are stored locally, while document metadata, chunks, embeddings, conversations, and messages are persisted in PostgreSQL.

## Project Structure

```text
knowledge-base-rag/
├── evaluation/
│   ├── answers/
│   ├── common/
│   ├── datasets/
│   │   └── documents/
│   ├── latency/
│   ├── retrieval/
│   ├── semantic/
│   └── tools/
├── migrations/
│   └── versions/
├── src/
│   └── knowledge_base_rag/
│       ├── api/
│       │   └── v1/
│       ├── conversations/
│       ├── core/
│       ├── documents/
│       ├── embeddings/
│       ├── generation/
│       ├── models/
│       ├── retrieval/
│       └── storage/
├── tests/
│   ├── api/
│   ├── evaluation/
│   ├── integration/
│   └── unit/
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── alembic.ini
├── compose.yaml
├── pyproject.toml
├── README.md
└── uv.lock
```

Local environment files, virtual environments, caches, uploaded documents, and generated evaluation results are excluded from version control.

## Getting Started

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Docker Engine
- Docker Compose
- A Google Gemini API key

### 1. Clone the Repository

```bash
git clone <repository-url>
cd knowledge-base-rag
```

### 2. Install Dependencies

Install the project and all development dependencies:

```bash
uv sync --all-groups
```

### 3. Configure Environment Variables

Create a local environment file:

```bash
cp .env.example .env
```

Edit `.env` and configure the required credentials.

Important variables include:

```dotenv
GEMINI_API_KEY=your-gemini-api-key

POSTGRES_DB=knowledge_base
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=your-secure-password

DATABASE_HOST=127.0.0.1
DATABASE_PORT=5432
DATABASE_NAME=knowledge_base
DATABASE_USER=rag_user
DATABASE_PASSWORD=your-secure-password
```

Use matching PostgreSQL credentials for the Compose service and the application database connection.

The Compose service requires `POSTGRES_PASSWORD` to be set.

The application accepts `DATABASE_PASSWORD` or `POSTGRES_PASSWORD` as its database password setting.

Never commit real credentials or secret environment variables.

### 4. Start PostgreSQL

Start the PostgreSQL service:

```bash
sudo docker compose up -d db
```

The Compose configuration uses the `pgvector/pgvector:pg17` image.

The database service includes:

- PostgreSQL 17 with pgvector
- A persistent Docker named volume
- A health check using `pg_isready`
- Localhost-only port binding

Check the service status:

```bash
sudo docker compose ps
```

### 5. Apply Database Migrations

After PostgreSQL is ready, apply the application migrations:

```bash
uv run alembic upgrade head
```

Check the current migration revision:

```bash
uv run alembic current
```

### 6. Run the API

Start the development server:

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

OpenAPI schema:

```text
http://127.0.0.1:8000/openapi.json
```

### 7. Health Check

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

## API Reference

All application endpoints use the `/api/v1` prefix.

### Health

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health check |

### Documents

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/documents` | Upload a document |
| POST | `/api/v1/documents/{document_id}/process` | Process an uploaded document |

Supported document formats:

- PDF
- DOCX

### Conversations

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/conversations` | Create a conversation |
| GET | `/api/v1/conversations` | List conversations |
| GET | `/api/v1/conversations/{conversation_id}` | Get a conversation |
| PATCH | `/api/v1/conversations/{conversation_id}` | Update a conversation |
| POST | `/api/v1/conversations/{conversation_id}/documents` | Attach a document |
| GET | `/api/v1/conversations/{conversation_id}/documents` | List attached documents |
| DELETE | `/api/v1/conversations/{conversation_id}/documents/{document_id}` | Detach a document |
| POST | `/api/v1/conversations/{conversation_id}/messages` | Create a user message |
| GET | `/api/v1/conversations/{conversation_id}/messages` | List conversation messages |
| POST | `/api/v1/conversations/{conversation_id}/chat` | Submit a question and receive a RAG response |

### Conversation Document Scope

Document retrieval is scoped to the documents attached to the requested conversation.

Only documents with a `ready` processing status are eligible for retrieval.

Detaching a document removes its conversation association; it does not delete the underlying document.

## Configuration Reference

Application configuration is managed through Pydantic Settings and loaded from environment variables and the local `.env` file.

Refer to `.env.example` for the complete list of available variables.

| Variable | Description |
|---|---|
| `APP_NAME` | Application name |
| `APP_VERSION` | Application version |
| `APP_DESCRIPTION` | Application description |
| `ENVIRONMENT` | Application environment |
| `DEBUG` | Debug mode |
| `GEMINI_API_KEY` | Google Gemini API key |
| `GEMINI_GENERATION_MODEL` | Gemini generation model |
| `GEMINI_GENERATION_TEMPERATURE` | Generation temperature |
| `GEMINI_GENERATION_MAX_OUTPUT_TOKENS` | Maximum generation output tokens |
| `GEMINI_JUDGE_MODEL` | Semantic evaluation judge model |
| `GEMINI_JUDGE_TEMPERATURE` | Judge temperature |
| `GEMINI_JUDGE_MAX_OUTPUT_TOKENS` | Maximum judge output tokens |
| `RAG_MAX_CONTEXT_TOKENS` | Maximum RAG context token budget |
| `POSTGRES_DB` | PostgreSQL database created by Docker Compose |
| `POSTGRES_USER` | PostgreSQL user created by Docker Compose |
| `POSTGRES_PASSWORD` | PostgreSQL password required by Docker Compose |
| `POSTGRES_PORT` | Host port exposed by Docker Compose |
| `DATABASE_HOST` | Application database host |
| `DATABASE_PORT` | Application database port |
| `DATABASE_NAME` | Application database name |
| `DATABASE_USER` | Application database username |
| `DATABASE_PASSWORD` | Application database password |
| `MAX_UPLOAD_SIZE_BYTES` | Maximum document upload size |
| `MAX_DOCX_ARCHIVE_FILES` | Maximum number of files in a DOCX archive |
| `MAX_DOCX_UNCOMPRESSED_SIZE_BYTES` | Maximum uncompressed DOCX archive size |

## Testing

The test suite includes unit, integration, and API tests.

Run the complete test suite:

```bash
uv run pytest -v
```

Run individual test groups:

```bash
uv run pytest tests/unit -v
uv run pytest tests/integration -v
uv run pytest tests/api -v
```

### Code Quality

Run Ruff lint checks:

```bash
uv run ruff check .
```

Check formatting:

```bash
uv run ruff format --check .
```

Run pre-commit hooks:

```bash
uv run pre-commit run --all-files
```

### Database Migration Validation

Check whether model changes require new migrations:

```bash
uv run alembic check
```

## Evaluation

The evaluation framework provides separate pipelines for retrieval quality, answer quality, semantic evaluation, and latency.

All evaluation commands should be executed from the project root.

### Evaluation Datasets

Evaluation datasets are located in:

```text
evaluation/datasets/
├── answers.json
├── retrieval.json
└── documents/
```

The document loader uses the DOCX files in `evaluation/datasets/documents/`.

### Evaluation Database

Evaluation operations use a dedicated PostgreSQL database:

`knowledge_base_eval`

This database is separate from the main application database.

Create the evaluation database inside the running PostgreSQL container:

```bash
sudo docker compose exec db sh -c 'createdb -U "$POSTGRES_USER" knowledge_base_eval'
### Evaluation Storage

Evaluation documents, manifests, and generated results are stored under:

```text
storage/evaluation/
├── manifest.json
└── results/
```

The loader validates document checksums and storage paths and reuses valid previously loaded documents.

### 1. Retrieval Evaluation

Measures retrieval quality using:

- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Hit Rate@K
- Section Coverage@K

Run:

```bash
uv run python -m evaluation.retrieval.run
```

### 2. Answer Evaluation

Evaluates generated answers using:

- Behavior Accuracy
- Mean Correctness
- Source Document Accuracy
- Abstention Accuracy

Results are saved to:

```text
storage/evaluation/results/answers.json
```

Run:

```bash
uv run python -m evaluation.answers.run
```

### 3. Semantic Evaluation

Uses a Gemini-based judge to evaluate semantic answer quality.

The semantic pipeline consumes persisted answer evaluation results. Therefore, run answer evaluation before semantic evaluation.

The pipeline supports checkpoint-based resumption.

Results are saved to:

```text
storage/evaluation/results/semantic_answers.json
```

Run:

```bash
uv run python -m evaluation.semantic.run
```

### 4. Latency Evaluation

Measures the performance of:

- Retrieval
- Context building
- Generation
- End-to-end RAG execution

Reports mean, median, P95, and P99 latency.

Results are saved to:

```text
storage/evaluation/results/latency.json
```

Run:

```bash
uv run python -m evaluation.latency.run
```

## Docker

Docker Compose currently manages the PostgreSQL database infrastructure only.

The FastAPI application runs directly in the local Python environment.

Start PostgreSQL:

```bash
sudo docker compose up -d db
```

Check running services:

```bash
sudo docker compose ps
```

Stop the Compose services:

```bash
sudo docker compose down
```

PostgreSQL data is stored in a named Docker volume and persists across normal container shutdowns.

**Warning:** Removing the named volume deletes the persisted PostgreSQL data.

## Scope and Limitations

The initial architecture intentionally focuses on a modular, synchronous, document-based RAG backend.

The following capabilities are outside the current project scope:

- Frontend development
- OCR
- GraphRAG
- Multi-agent workflows
- Redis and Celery
- Kubernetes
- Microservices
- Distributed document processing

The current implementation uses:

- Local filesystem storage
- PostgreSQL and pgvector
- Synchronous document processing
- Google Gemini for embedding and generation

## License

License information will be added when the project is ready for publication.
