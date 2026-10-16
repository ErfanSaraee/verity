"""Model Context Protocol (MCP) server exposing Hybrid Search and Corrective RAG tools via FastMCP."""

from typing import Any

from fastmcp import FastMCP

from app.agents.rag_graph import corrective_rag_agent
from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.services.hybrid_retriever import hybrid_retriever

mcp = FastMCP(
    name=settings.APP_NAME,
    instructions=(
        "Enterprise Agentic RAG MCP Server. Provides hybrid pgvector + full-text retrieval "
        "and self-reflective LangGraph question answering over indexed technical documents."
    ),
)


@mcp.tool()
async def search_knowledge_base(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    Perform hybrid semantic + keyword search (RRF) across indexed enterprise documents.

    Args:
        query: Search query string.
        top_k: Maximum number of relevant chunks to return (1-20).
    """
    async with AsyncSessionLocal() as session:
        chunks = await hybrid_retriever.hybrid_search(
            session=session,
            query=query,
            top_k=min(max(top_k, 1), 20),
        )
        return [chunk.model_dump(mode="json") for chunk in chunks]


@mcp.tool()
async def ask_corrective_rag_agent(question: str, top_k: int = 5) -> dict[str, Any]:
    """
    Execute the full LangGraph Corrective RAG workflow (Retrieve, Grade, Rewrite, Verify Grounding).

    Args:
        question: Complex technical question to answer from the knowledge base.
        top_k: Number of chunks to retrieve per search iteration.
    """
    async with AsyncSessionLocal() as session:
        response = await corrective_rag_agent.execute(
            session=session,
            query=question,
            top_k=top_k,
        )
        return response.model_dump(mode="json")


if __name__ == "__main__":
    mcp.run()
