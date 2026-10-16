"""TypedDict state schema for the Stateful Corrective RAG LangGraph workflow."""

from typing import TypedDict

from app.schemas.rag import RetrievedChunkSchema


class AgentGraphState(TypedDict, total=False):
    """State container passed and mutated across LangGraph execution nodes."""

    original_query: str
    current_query: str
    top_k: int
    retrieved_chunks: list[RetrievedChunkSchema]
    filtered_chunks: list[RetrievedChunkSchema]
    rewrite_count: int
    answer: str
    is_grounded: bool
