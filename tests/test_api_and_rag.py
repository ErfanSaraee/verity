"""Automated test suite covering chunking, embeddings, RRF retrieval, and FastAPI endpoints."""

import math
import uuid
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.main import app
from app.schemas.rag import RAGQueryResponse, RetrievedChunkSchema
from app.services.embedding_service import embedding_service
from app.services.hybrid_retriever import hybrid_retriever

settings.APP_ENV = "testing"


def test_content_hash_is_deterministic_and_idempotent() -> None:
    """Verify SHA-256 content hashing ignores leading/trailing whitespace."""
    h1 = hybrid_retriever.compute_content_hash(
        "  Agentic RAG with LangGraph  ")
    h2 = hybrid_retriever.compute_content_hash("Agentic RAG with LangGraph")
    assert h1 == h2
    assert len(h1) == 64


def test_semantic_text_splitter_respects_chunk_limits() -> None:
    """Verify RecursiveCharacterTextSplitter produces valid overlapping chunks."""
    sample_doc = (
        "FastAPI and LangGraph enable stateful multi-agent workflows.\n\n"
        "PostgreSQL with pgvector supports HNSW indexing for fast cosine similarity search.\n\n"
        "Celery and Redis decouple heavy document embedding tasks from HTTP event loops."
    ) * 10

    chunks = embedding_service.split_text(sample_doc)
    assert len(chunks) >= 2
    assert all(len(c) <= settings.CHUNK_SIZE for c in chunks)


@pytest.mark.asyncio
async def test_fallback_embedding_produces_normalized_unit_vector() -> None:
    """Ensure fallback embedding generator outputs normalized vectors of exact dimension."""
    vec = await embedding_service.embed_query("Hybrid search with Reciprocal Rank Fusion")
    assert len(vec) == settings.EMBEDDING_DIMENSIONS
    norm = math.sqrt(sum(x * x for x in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-4)


@pytest.mark.asyncio
async def test_healthcheck_endpoint() -> None:
    """Verify the /health diagnostic endpoint returns HTTP 200 and service metadata."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "llm_model" in data


@pytest.mark.asyncio
async def test_rag_query_endpoint_with_mocked_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify POST /api/v1/rag/query validates schema and returns structured agent output."""
    mock_chunk = RetrievedChunkSchema(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="system_architecture.md",
        chunk_index=0,
        content="The system uses PostgreSQL pgvector with HNSW indexing and RRF hybrid search.",
        vector_score=0.912,
        keyword_score=0.45,
        rrf_score=0.016393,
    )
    mock_response = RAGQueryResponse(
        original_query="How does indexing work?",
        final_query="How does indexing work?",
        answer="Based on [system_architecture.md#chunk_0], it uses pgvector HNSW and RRF.",
        is_grounded=True,
        rewrite_count=0,
        sources=[mock_chunk],
    )

    monkeypatch.setattr(
        "app.api.v1.endpoints.corrective_rag_agent.execute",
        AsyncMock(return_value=mock_response),
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/rag/query",
            json={"query": "How does indexing work?", "top_k": 3},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["is_grounded"] is True
    assert len(body["sources"]) == 1
    assert body["sources"][0]["filename"] == "system_architecture.md"
