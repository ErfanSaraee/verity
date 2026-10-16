"""Pydantic v2 schemas for REST API validation and LLM Structured Outputs."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.document import IngestionStatus


# =====================================================================
# 1. REST API Request / Response Schemas
# =====================================================================
class DocumentIngestRequest(BaseModel):
    """Payload for ingesting raw text or markdown documents directly."""

    filename: str = Field(..., min_length=1, max_length=255,
                          examples=["architecture_spec.md"])
    content: str = Field(..., min_length=20,
                         description="Raw document text to chunk and index.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentStatusResponse(BaseModel):
    """Response returned after queuing a document or polling its ingestion status."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    status: IngestionStatus
    celery_task_id: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class RetrievedChunkSchema(BaseModel):
    """Schema representing a single retrieved chunk with hybrid relevance score."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    content: str
    vector_score: float = Field(...,
                                description="Cosine similarity score (0 to 1).")
    keyword_score: float = Field(...,
                                 description="Full-text keyword rank score.")
    rrf_score: float = Field(...,
                             description="Combined Reciprocal Rank Fusion score.")


class RAGQueryRequest(BaseModel):
    """User query payload for the Corrective Agentic RAG workflow."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        examples=["How does the system handle asynchronous document ingestion?"],
    )
    top_k: int = Field(default=5, ge=1, le=20)


class RAGQueryResponse(BaseModel):
    """Final response returned by the LangGraph Agentic RAG pipeline."""

    original_query: str
    final_query: str
    answer: str
    is_grounded: bool = Field(
        ..., description="True if passed hallucination check against retrieved context."
    )
    rewrite_count: int = Field(
        default=0, description="Number of times the agent rewrote the query."
    )
    sources: list[RetrievedChunkSchema] = Field(default_factory=list)


# =====================================================================
# 2. LangGraph Agentic Structured Output Schemas (Function Calling)
# =====================================================================
class DocumentRelevanceGrade(BaseModel):
    """Structured output for the Document Grader Node in LangGraph."""

    binary_score: Literal["yes", "no"] = Field(
        ...,
        description="Whether the retrieved document chunk is relevant to the user question ('yes' or 'no').",
    )
    reasoning: str = Field(
        ...,
        description="Brief 1-sentence justification for the relevance grade.",
    )


class QueryOptimization(BaseModel):
    """Structured output for the Query Rewriter Node in LangGraph."""

    rewritten_query: str = Field(
        ...,
        description="An improved, search-optimized version of the user question for vector and keyword retrieval.",
    )


class HallucinationGrade(BaseModel):
    """Structured output for the Self-Reflection / Hallucination Grader Node."""

    is_grounded: Literal["yes", "no"] = Field(
        ...,
        description="'yes' if the generated answer is strictly supported by the retrieved facts, 'no' if it contains hallucinations.",
    )
    explanation: str = Field(
        ...,
        description="Explanation of whether the answer is grounded in the provided context.",
    )
