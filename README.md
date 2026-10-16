# 🧠 Enterprise Corrective Agentic RAG Backend

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL_pgvector-316192?style=for-the-badge&logo=postgresql&logoColor=white)
![Celery](https://img.shields.io/badge/Celery-37814A?style=for-the-badge&logo=celery&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![MCP](https://img.shields.io/badge/FastMCP-Model_Context_Protocol-000000?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker_Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

A production-grade, asynchronous **Corrective & Self-Reflective Agentic RAG (CRAG)** backend engineered to solve the core failure modes of naive RAG pipelines: **blocking I/O during document ingestion**, **low recall from single-modality vector search**, and **LLM hallucinations caused by irrelevant retrieved context**.

---

## 🏗️ System Architecture & Engineering Highlights

### 1. End-to-End Architecture Flow

```mermaid
flowchart TB
    subgraph ClientLayer["Client & Integration Layer"]
        REST["REST API Clients (HTTP/JSON)"]
        MCPClient["MCP Hosts (Claude Desktop / Cursor / AI Agents)"]
    end

    subgraph APILayer["FastAPI & FastMCP Gateway"]
        FastAPI["FastAPI Async Endpoints (/api/v1)"]
        MCPServer["FastMCP Server (Tools & Context)"]
    end

    subgraph AsyncWorker["Asynchronous Ingestion Pipeline"]
        RedisQueue[("Redis Message Broker")]
        Celery["Celery Worker Pool (acks_late, prefetch=1)"]
        Splitter["Semantic Text Splitter & Resilient Embedder"]
    end

    subgraph StorageLayer["Hybrid Persistence Layer (PostgreSQL 16)"]
        PGVector[("pgvector (HNSW Cosine Index)")]
        FTS[("PostgreSQL Full-Text Search (tsvector)")]
    end

    subgraph AgenticGraph["LangGraph Stateful Corrective RAG Engine"]
        Retrieve["1. Hybrid Retriever Node (RRF Fusion)"]
        Grade["2. Document Grader Node (Structured Output)"]
        Rewrite["3. Query Rewriter Node (Self-Correction)"]
        Generate["4. Grounded Answer Generator"]
        Audit["5. Hallucination Auditor (Self-Reflection)"]
    end

    REST --> FastAPI
    MCPClient --> MCPServer
    FastAPI -- "202 Accepted (SHA-256 Idempotent)" --> RedisQueue
    RedisQueue --> Celery
    Celery --> Splitter
    Splitter --> PGVector
    Splitter --> FTS

    FastAPI --> Retrieve
    MCPServer --> Retrieve
    Retrieve <--> PGVector
    Retrieve <--> FTS
    Retrieve --> Grade
    Grade -- "Relevant Chunks Found" --> Generate
    Grade -- "No Relevant Chunks (Retries < Max)" --> Rewrite
    Rewrite -- "Optimized Technical Query" --> Retrieve
    Generate --> Audit
```

---

### 2. Core Technical Capabilities

* **Non-Blocking Document Ingestion (`FastAPI` + `Celery` + `Redis`):**
  * Implements **SHA-256 content-hash deduplication** for idempotent document submissions (preventing redundant OpenAI embedding costs).
  * Offloads heavy PDF extraction, recursive semantic chunking, and batch embedding calls to background **Celery** workers configured with `task_acks_late=True` and `worker_prefetch_multiplier=1`, immediately returning `HTTP 202 Accepted`.
* **Hybrid Retrieval with Reciprocal Rank Fusion (`pgvector` + `PostgreSQL FTS`):**
  * Combines dense semantic similarity (**`pgvector` HNSW index** with `vector_cosine_ops`) and lexical keyword matching (**PostgreSQL `to_tsvector` & `ts_rank_cd`**).
  * Fuses candidate rankings using weighted **Reciprocal Rank Fusion (RRF)**:
    $$\text{RRF}(d) = \frac{w_{\text{vec}}}{k + \text{rank}_{\text{vec}}(d)} + \frac{w_{\text{lex}}}{k + \text{rank}_{\text{lex}}(d)}$$
* **Stateful Corrective & Self-Reflective RAG (`LangGraph` + `Pydantic v2`):**
  * **Relevance Grader Node:** Evaluates every retrieved chunk using LLM **Structured Outputs** (`DocumentRelevanceGrade`) to filter out retrieval noise before generation.
  * **Self-Correcting Query Rewriter Loop:** Dynamically rewrites ambiguous queries when retrieved chunks fail relevance grading, cycling back to hybrid retrieval up to `MAX_REWRITE_RETRIES`.
  * **Hallucination Reflection Auditor:** Audits generated responses against source chunks (`HallucinationGrade`) to guarantee strict factual grounding.
* **Model Context Protocol (`FastMCP`) Integration:**
  * Exposes `search_knowledge_base` and `ask_corrective_rag_agent` as standardized MCP tools (`app/mcp_server.py`) for seamless plug-and-play usage with external autonomous agents.

---

## 📂 Repository Structure

```text
enterprise-agentic-rag/
├── alembic/
│   └── env.py                      # Dynamic Alembic migration environment
├── app/
│   ├── agents/
│   │   ├── prompts.py              # System prompts for Grader, Rewriter, Generator & Auditor
│   │   ├── rag_graph.py            # Stateful LangGraph Corrective RAG state machine
│   │   └── state.py                # TypedDict graph state definition
│   ├── api/v1/
│   │   └── endpoints.py            # REST endpoints (JSON ingest, PDF upload, status, RAG query)
│   ├── core/
│   │   ├── config.py               # Centralized Pydantic v2 Settings
│   │   └── logging.py              # Structured application & worker logging
│   ├── db/
│   │   └── session.py              # SQLAlchemy 2.0 AsyncEngine & transactional session dependency
│   ├── models/
│   │   └── document.py             # ORM models with pgvector Vector(1536) and HNSW indexing
│   ├── schemas/
│   │   └── rag.py                  # API contracts & LLM Structured Output schemas
│   ├── services/
│   │   ├── embedding_service.py    # Recursive chunker + Tenacity retry-enabled embeddings
│   │   └── hybrid_retriever.py     # Hybrid search (pgvector + Full-Text RRF) & chunk persistence
│   ├── worker/
│   │   ├── celery_app.py           # Production Celery queue configuration
│   │   └── tasks.py                # Background document ingestion task with exponential backoff
│   ├── main.py                     # FastAPI application entrypoint & lifespan manager
│   └── mcp_server.py               # FastMCP server exposing RAG tools to external agents
├── tests/
│   └── test_api_and_rag.py         # Automated Pytest suite (unit + async API tests)
├── .env.example
├── alembic.ini
├── docker-compose.yml              # Multi-container orchestration (API, Worker, pgvector, Redis)
├── Dockerfile                      # Hardened non-root Python 3.11 container image
├── pyproject.toml                  # Modern Python packaging, Ruff, and Pytest configuration
└── requirements.txt
```

---

## 🚀 Quickstart

### Option 1: Full Stack via Docker Compose (Recommended)

1. **Clone the repository and configure environment variables:**
   ```bash
   git clone [https://github.com/ErfanSaraee/enterprise-agentic-rag.git](https://github.com/ErfanSaraee/enterprise-agentic-rag.git)
   cd enterprise-agentic-rag
   cp .env.example .env
   ```
   *(Optional: Set your `OPENAI_API_KEY` inside `.env`. If omitted, the system automatically falls back to deterministic local embeddings and heuristic grading for offline testing).*

2. **Build and launch all services (`PostgreSQL + pgvector`, `Redis`, `FastAPI`, `Celery Worker`):**
   ```bash
   docker compose up --build -d
   ```

3. **Explore Interactive OpenAPI Documentation:**
   * Swagger UI: `http://localhost:8000/docs`
   * ReDoc: `http://localhost:8000/redoc`
   * Healthcheck: `http://localhost:8000/health`

---

### Option 2: Local Development & Running Tests (`uv` or `pip`)

1. **Create virtual environment and install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the automated `pytest` test suite:**
   ```bash
   pytest -v
   ```

3. **Run the FastMCP Server for AI Agent Integration:**
   ```bash
   python -m app.mcp_server
   ```

---

## 📡 API Reference & Usage Examples

| Method | Endpoint | Status | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/documents/ingest` | `202 Accepted` | Queue raw text/markdown for idempotent background chunking & indexing |
| `POST` | `/api/v1/documents/upload-pdf` | `202 Accepted` | Extract text from PDF and dispatch to Celery ingestion pipeline |
| `GET` | `/api/v1/documents/{document_id}` | `200 OK` | Poll document ingestion status (`PENDING`, `PROCESSING`, `COMPLETED`, `FAILED`) |
| `POST` | `/api/v1/rag/query` | `200 OK` | Execute the Stateful LangGraph Corrective RAG workflow |
| `GET` | `/health` | `200 OK` | Service readiness and active model configuration check |

### Example: Querying the Corrective RAG Agent

```bash
curl -X POST "http://localhost:8000/api/v1/rag/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does the backend combine vector similarity and keyword search?",
    "top_k": 5
  }'
```

**Sample Structured Response:**
```json
{
  "original_query": "How does the backend combine vector similarity and keyword search?",
  "final_query": "How does the backend combine vector similarity and keyword search?",
  "answer": "Based on [architecture_spec.md#chunk_0], the system combines dense cosine similarity via pgvector (HNSW index) with PostgreSQL lexical full-text search (ts_rank_cd) using weighted Reciprocal Rank Fusion (RRF).",
  "is_grounded": true,
  "rewrite_count": 0,
  "sources": [
    {
      "chunk_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "document_id": "8b92f110-1234-4c88-9a11-7e552d11bb01",
      "filename": "architecture_spec.md",
      "chunk_index": 0,
      "content": "The retrieval engine uses pgvector HNSW indexing alongside PostgreSQL Full-Text Search, fusing results via Reciprocal Rank Fusion (RRF)...",
      "vector_score": 0.9142,
      "keyword_score": 0.482,
      "rrf_score": 0.016393
    }
  ]
}
```

---

## 👨‍💻 Author

**Erfan Saraee**  
Computer Science Student @ **Iran University of Science and Technology (IUST)**  
AI Backend Engineer | Agentic AI & LLM Systems  

- **LinkedIn:** [linkedin.com/in/erfan-saraee](https://www.linkedin.com/in/erfan-saraee)
- **GitHub:** [github.com/ErfanSaraee](https://github.com/ErfanSaraee)
- **Email:** [erfansaraee4102@gmail.com](mailto:erfansaraee4102@gmail.com)