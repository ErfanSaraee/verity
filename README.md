# Corrective RAG Backend (`crag-pgvector`)

**Asynchronous Corrective & Self-Reflective RAG backend** built with `FastAPI`, `LangGraph`, `PostgreSQL` (`pgvector` HNSW + Full-Text Search RRF reranking), `Celery`/`Redis` background indexing, and `FastMCP`.

`Python 3.11+` · `FastAPI` · `LangGraph` · `PostgreSQL (pgvector)` · `SQLAlchemy 2.0 (Async)` · `Celery` · `Redis` · `FastMCP` · `Docker Compose`

---

## Scope: What This Is (and Is Not)

This repository is a reference backend implementation exploring non-blocking document ingestion, hybrid vector/lexical reranking inside PostgreSQL, and a bounded LangGraph query-rewrite + grounding-audit workflow.

- **What is implemented end-to-end:**
  - **Idempotent Async Ingestion (`app/api/v1/endpoints.py`, `app/worker/`):** Deduplicates document submissions via SHA-256 `content_hash` (`unique=True`), returns `202 Accepted`, and dispatches chunking (`800` chars / `150` overlap via `RecursiveCharacterTextSplitter`), `OpenAIEmbeddings` with `tenacity` retries, and `pgvector` persistence to Celery workers (`task_acks_late=True`, `worker_prefetch_multiplier=1`, exponential backoff). Automatically falls back to inline async ingestion if the Celery/Redis broker is unreachable.
  - **PostgreSQL `pgvector` HNSW + FTS RRF Reranking (`app/services/hybrid_retriever.py`):** Stores `Vector(1536)` embeddings with an HNSW cosine index (`m=16`, `ef_construction=64`). At query time, fetches a vector candidate pool (`max(top_k * 3, 15)` by cosine distance), computes PostgreSQL `to_tsvector`/`ts_rank_cd` lexical scores on that pool, and reranks via weighted Reciprocal Rank Fusion (`0.7` vector / `0.3` keyword, `k=60`).
  - **5-Node Stateful LangGraph Pipeline (`app/agents/rag_graph.py`):** Runs `retrieve -> grade_documents -> [rewrite_query (up to 2 retries) | generate_answer] -> check_hallucination` using Pydantic v2 structured outputs (`DocumentRelevanceGrade`, `QueryOptimization`, `HallucinationGrade`).
  - **FastMCP Server (`app/mcp_server.py`):** Exposes `search_knowledge_base` and `ask_corrective_rag_agent` over MCP.
- **Explicit boundaries & offline fallback behavior:**
  - **Grounding audit flags rather than retries:** `check_hallucination_node` sets `is_grounded: bool` on the response so callers can inspect or gate ungrounded answers; it does **not** loop back to regenerate.
  - **PDF extraction runs in the API handler:** `POST /api/v1/documents/upload-pdf` extracts text via `pypdf.PdfReader` before enqueueing chunking and embedding to Celery.
  - **Offline fallback is for plumbing/tests only:** Without a live `OPENAI_API_KEY`, embeddings fall back to deterministic `SHA-512` unit vectors (not semantically meaningful), relevance grading keeps retrieved candidates heuristically, and generation returns an excerpt of the top chunk.
  - **Unit/API test scope:** The 5 `pytest` tests in `tests/test_api_and_rag.py` verify hashing, chunking, fallback vector normalization, `/health`, and `/api/v1/rag/query` schema validation (with `corrective_rag_agent.execute` mocked) without requiring a live PostgreSQL or Redis instance.

---

## Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients"]
        REST["REST API Clients (HTTP/JSON)"]
        MCPClient["MCP Clients (FastMCP)"]
    end

    subgraph Gateway["FastAPI & FastMCP Layer"]
        FastAPI["FastAPI Async API (/api/v1)\n(SHA-256 dedup + pypdf text extraction)"]
        MCPServer["FastMCP Server (app/mcp_server.py)\n(search_knowledge_base, ask_corrective_rag_agent)"]
    end

    subgraph Ingestion["Async Ingestion (Celery + Redis, inline fallback)"]
        Redis[("Redis Broker & Backend")]
        Celery["Celery Worker\n(acks_late, prefetch=1, retries)"]
        Embedder["RecursiveCharacterTextSplitter\n+ OpenAIEmbeddings (Tenacity)"]
    end

    subgraph Storage["PostgreSQL + pgvector"]
        DB[("documents & document_chunks\npgvector HNSW (1536d) + to_tsvector / ts_rank_cd")]
    end

    subgraph Graph["5-Node LangGraph Corrective RAG (app/agents/rag_graph.py)"]
        Retrieve["1. Retrieve\n(Vector top-3k + FTS weighted RRF)"]
        Grade["2. Grade Chunks\n(DocumentRelevanceGrade)"]
        Rewrite["3. Rewrite Query\n(QueryOptimization, max 2 retries)"]
        Generate["4. Generate Answer\n(Citations: filename#chunk_index)"]
        Audit["5. Grounding Audit\n(HallucinationGrade -> is_grounded)"]
    end

    REST --> FastAPI
    MCPClient --> MCPServer
    FastAPI -- "202 Accepted" --> Redis --> Celery --> Embedder --> DB
    FastAPI --> Retrieve
    MCPServer --> Retrieve
    Retrieve <--> DB
    Retrieve --> Grade
    Grade -- "Relevant chunks found" --> Generate
    Grade -- "Empty & retries < 2" --> Rewrite --> Retrieve
    Generate --> Audit
```

---

## Retrieval & Graph Details

### Weighted RRF Reranking (`app/services/hybrid_retriever.py`)
For the top `max(top_k * 3, 15)` vector candidates ordered by `pgvector` cosine distance, each candidate receives an independent vector rank (`rank_vec`) and PostgreSQL `ts_rank_cd` rank (`rank_lex`), fused with configurable weights (`HYBRID_VECTOR_WEIGHT=0.7`, `HYBRID_KEYWORD_WEIGHT=0.3`, `k=60`):

$$\text{RRF}(d) = \frac{w_{\text{vec}}}{k + \text{rank}_{\text{vec}}(d)} + \frac{w_{\text{lex}}}{k + \text{rank}_{\text{lex}}(d)}$$

### Configurable Defaults (`app/core/config.py`)
- **LLM & Embeddings:** `gpt-4o-mini` (`temperature=0.0`), `text-embedding-3-small` (`1536` dims)
- **Chunking & Retrieval:** `CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`, `TOP_K_RETRIEVAL=5`, `MAX_REWRITE_RETRIES=2`
- **Database Init:** `init_db()` runs `CREATE EXTENSION IF NOT EXISTS vector;` and `Base.metadata.create_all` on non-testing startup; `alembic/env.py` is wired to `settings.SYNC_DATABASE_URL` for generating migrations.

---

## Repository Structure

```text
crag-pgvector/
├── alembic/
│   └── env.py                      # Alembic environment wired to SYNC_DATABASE_URL
├── app/
│   ├── agents/
│   │   ├── prompts.py              # Grader, Rewriter, Generator & Hallucination Auditor prompts
│   │   ├── rag_graph.py            # 5-node LangGraph StateGraph workflow
│   │   └── state.py                # AgentGraphState TypedDict
│   ├── api/v1/endpoints.py         # /documents/ingest, /documents/upload-pdf, /documents/{id}, /rag/query
│   ├── core/                       # Pydantic v2 Settings & structured logging
│   ├── db/session.py               # Async SQLAlchemy 2.0 engine (pool_size=10, max_overflow=20)
│   ├── models/document.py          # Document & DocumentChunk ORM models (pgvector HNSW)
│   ├── schemas/rag.py              # API contracts & Structured Output Pydantic models
│   ├── services/
│   │   ├── embedding_service.py    # Recursive chunker, OpenAIEmbeddings (Tenacity) & offline hash fallback
│   │   └── hybrid_retriever.py     # SHA-256 hashing, chunk persistence & weighted RRF search
│   ├── worker/
│   │   ├── celery_app.py           # Celery queue settings (acks_late, prefetch=1)
│   │   └── tasks.py                # ingest_document_task with retry backoff/jitter
│   ├── main.py                     # FastAPI entrypoint, lifespan init & /health
│   └── mcp_server.py               # FastMCP server (2 tools)
├── tests/test_api_and_rag.py       # 5 isolated pytest tests (unit + mocked API)
├── alembic.ini
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Quickstart

### Option 1: Full Stack via Docker Compose (PostgreSQL + pgvector, Redis, API, Celery Worker)

```bash
git clone [https://github.com/ErfanSaraee/crag-pgvector.git](https://github.com/ErfanSaraee/crag-pgvector.git)
cd crag-pgvector
cp .env.example .env
# Optional: set OPENAI_API_KEY in .env for live OpenAI embeddings and LangGraph grading/generation

docker compose up --build -d
```

- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`
- **Health Check:** `http://localhost:8000/health`

### Option 2: Local Isolated Test Suite & FastMCP Server

```bash
uv venv --python 3.11
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

uv pip install -r requirements.txt

# Run the 5 isolated unit/API tests (no PostgreSQL, Redis, or API key required):
uv run pytest -v

# Start the FastMCP server (requires configured PostgreSQL for live tool calls):
uv run python -m app.mcp_server
```

---

## API & FastMCP Reference

| Interface | Method / Decorator | Route / Tool | Behavior |
| :--- | :--- | :--- | :--- |
| **REST** | `POST` | `/api/v1/documents/ingest` | Returns `202 Accepted`; SHA-256 idempotent dispatch to Celery (with inline fallback) |
| **REST** | `POST` | `/api/v1/documents/upload-pdf` | Extracts PDF text via `pypdf` and dispatches through the same ingestion flow |
| **REST** | `GET` | `/api/v1/documents/{document_id}` | Polls document status (`PENDING`, `PROCESSING`, `COMPLETED`, `FAILED`) |
| **REST** | `POST` | `/api/v1/rag/query` | Executes the 5-node LangGraph Corrective RAG pipeline |
| **REST** | `GET` | `/health` | Returns readiness status and active LLM/embedding model names |
| **FastMCP** | `@mcp.tool()` | `search_knowledge_base` | Runs weighted RRF hybrid retrieval (`top_k`: `1–20`) |
| **FastMCP** | `@mcp.tool()` | `ask_corrective_rag_agent` | Runs the full LangGraph Corrective RAG pipeline |

### Example Request

```bash
curl -X POST "http://localhost:8000/api/v1/rag/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does the backend combine vector similarity and keyword search?",
    "top_k": 5
  }'
```

---

## Known Limitations & Path to Production

- **True two-branch hybrid recall + GIN index:** `hybrid_search` currently retrieves candidates via `pgvector` cosine distance first and scores `ts_rank_cd` on that candidate set. Adding a stored `tsvector` column with a `GIN` index and executing independent vector + lexical top-k CTEs fused via `FULL OUTER JOIN` RRF would prevent lexical-only exact matches from being missed.
- **Cross-encoder reranking & eval harness:** Production 2026 RAG stacks typically pair hybrid RRF with a cross-encoder reranker (e.g., BGE reranker) and golden-set regression evaluations (faithfulness, context recall) plus OpenTelemetry node-level tracing.
- **Ingestion transaction boundary & graph compilation:** Committing the `Document` row before calling `ingest_document_task.delay()` eliminates a potential race condition with fast Celery workers; compiling the `StateGraph` once at startup (passing `AsyncSession` via `RunnableConfig`) avoids per-request graph recompilation.
- **API security & migrations:** Adding authentication/RBAC, strict CORS origins (replacing `allow_origins=["*"]`), request rate limiting, and versioned Alembic migration scripts are required before multi-tenant deployment.

---

## Author

**Erfan Saraee** — AI Engineer · B.Sc. Computer Science @ Iran University of Science and Technology (IUST)  
[LinkedIn](https://www.linkedin.com/in/erfan-saraee) · [GitHub](https://github.com/ErfanSaraee) · [erfansaraee4102@gmail.com](mailto:erfansaraee4102@gmail.com)
