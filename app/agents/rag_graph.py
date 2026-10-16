"""Stateful Corrective & Self-Reflective RAG workflow built with LangGraph."""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.prompts import (
    ANSWER_GENERATOR_SYSTEM_PROMPT,
    DOCUMENT_GRADER_SYSTEM_PROMPT,
    HALLUCINATION_GRADER_SYSTEM_PROMPT,
    QUERY_REWRITER_SYSTEM_PROMPT,
)
from app.agents.state import AgentGraphState
from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.rag import (
    DocumentRelevanceGrade,
    HallucinationGrade,
    QueryOptimization,
    RAGQueryResponse,
    RetrievedChunkSchema,
)
from app.services.hybrid_retriever import hybrid_retriever

logger = get_logger(__name__)


class CorrectiveRAGAgent:
    """
    Encapsulates the LangGraph state machine for Corrective RAG (CRAG):
    Retrieve -> Grade Chunks -> (Conditional Rewrite Loop) -> Generate -> Verify Grounding.
    """

    def __init__(self) -> None:
        self._llm: ChatOpenAI | None = None
        if settings.OPENAI_API_KEY and not settings.OPENAI_API_KEY.startswith("sk-placeholder"):
            self._llm = ChatOpenAI(
                model=settings.LLM_MODEL_NAME,
                temperature=settings.LLM_TEMPERATURE,
                api_key=settings.OPENAI_API_KEY,  # type: ignore[arg-type]
            )

    async def execute(
        self,
        session: AsyncSession,
        query: str,
        top_k: int = settings.TOP_K_RETRIEVAL,
    ) -> RAGQueryResponse:
        """Compile and run the stateful LangGraph workflow for a given user query."""

        # --- Node 1: Hybrid Retrieval ---
        async def retrieve_node(state: AgentGraphState) -> AgentGraphState:
            search_query = state["current_query"]
            k = state.get("top_k", settings.TOP_K_RETRIEVAL)
            logger.info(
                "LangGraph [retrieve_node]: Searching for '%s' (top_k=%d)", search_query, k)

            chunks = await hybrid_retriever.hybrid_search(
                session=session,
                query=search_query,
                top_k=k,
            )
            return {"retrieved_chunks": chunks}

        # --- Node 2: Document Relevance Grader (Structured Output) ---
        async def grade_documents_node(state: AgentGraphState) -> AgentGraphState:
            query_text = state["current_query"]
            candidates = state.get("retrieved_chunks", [])
            logger.info(
                "LangGraph [grade_documents_node]: Evaluating %d chunks...", len(candidates))

            if not candidates:
                return {"filtered_chunks": []}

            if self._llm is None:
                # Deterministic heuristic grader when running without live OpenAI key
                query_terms = {w.lower()
                               for w in query_text.split() if len(w) > 2}
                filtered = [
                    c for c in candidates
                    if any(term in c.content.lower() for term in query_terms) or c.rrf_score > 0
                ]
                return {"filtered_chunks": filtered or candidates[:2]}

            structured_grader = self._llm.with_structured_output(
                DocumentRelevanceGrade)
            relevant_chunks: list[RetrievedChunkSchema] = []

            for chunk in candidates:
                grade_result: DocumentRelevanceGrade = await structured_grader.ainvoke(  # type: ignore[assignment]
                    [
                        SystemMessage(content=DOCUMENT_GRADER_SYSTEM_PROMPT),
                        HumanMessage(
                            content=f"User Question: {query_text}\n\nRetrieved Chunk:\n{chunk.content}"
                        ),
                    ]
                )
                if grade_result.binary_score == "yes":
                    relevant_chunks.append(chunk)

            logger.info(
                "LangGraph [grade_documents_node]: %d/%d chunks passed relevance check.",
                len(relevant_chunks),
                len(candidates),
            )
            return {"filtered_chunks": relevant_chunks}

        # --- Node 3: Query Rewriter (Self-Correction Loop) ---
        async def rewrite_query_node(state: AgentGraphState) -> AgentGraphState:
            current_q = state["current_query"]
            retries = state.get("rewrite_count", 0) + 1
            logger.info(
                "LangGraph [rewrite_query_node]: Rewriting query (attempt %d)...", retries)

            if self._llm is None:
                optimized = f"{current_q} architecture implementation details"
                return {"current_query": optimized, "rewrite_count": retries}

            structured_rewriter = self._llm.with_structured_output(
                QueryOptimization)
            optimization: QueryOptimization = await structured_rewriter.ainvoke(  # type: ignore[assignment]
                [
                    SystemMessage(content=QUERY_REWRITER_SYSTEM_PROMPT),
                    HumanMessage(content=f"Initial Query: {current_q}"),
                ]
            )
            return {
                "current_query": optimization.rewritten_query,
                "rewrite_count": retries,
            }

        # --- Node 4: Grounded Answer Generator ---
        async def generate_answer_node(state: AgentGraphState) -> AgentGraphState:
            question = state["original_query"]
            context_chunks = state.get("filtered_chunks", [])

            if not context_chunks:
                return {
                    "answer": (
                        "I could not find relevant information in the indexed documents "
                        "to answer your question accurately."
                    ),
                    "is_grounded": True,
                }

            formatted_context = "\n\n---\n\n".join(
                f"Source [{c.filename}#chunk_{c.chunk_index}] (RRF={c.rrf_score}):\n{c.content}"
                for c in context_chunks
            )

            if self._llm is None:
                top_source = context_chunks[0]
                synthesized = (
                    f"Based on [{top_source.filename}#chunk_{top_source.chunk_index}]: "
                    f"{top_source.content[:400]}"
                )
                return {"answer": synthesized}

            response = await self._llm.ainvoke(
                [
                    SystemMessage(content=ANSWER_GENERATOR_SYSTEM_PROMPT),
                    HumanMessage(
                        content=f"Context Chunks:\n{formatted_context}\n\nQuestion: {question}"
                    ),
                ]
            )
            return {"answer": str(response.content)}

        # --- Node 5: Hallucination & Grounding Verifier (Self-Reflection) ---
        async def check_hallucination_node(state: AgentGraphState) -> AgentGraphState:
            context_chunks = state.get("filtered_chunks", [])
            generated_answer = state.get("answer", "")

            if not context_chunks or self._llm is None:
                return {"is_grounded": True}

            formatted_context = "\n\n".join(c.content for c in context_chunks)
            structured_auditor = self._llm.with_structured_output(
                HallucinationGrade)
            audit: HallucinationGrade = await structured_auditor.ainvoke(  # type: ignore[assignment]
                [
                    SystemMessage(content=HALLUCINATION_GRADER_SYSTEM_PROMPT),
                    HumanMessage(
                        content=f"Retrieved Facts:\n{formatted_context}\n\nGenerated Answer:\n{generated_answer}"
                    ),
                ]
            )
            is_valid = audit.is_grounded == "yes"
            logger.info(
                "LangGraph [check_hallucination_node]: is_grounded=%s", is_valid)
            return {"is_grounded": is_valid}

        # --- Conditional Edge Router ---
        def decide_to_generate_or_rewrite(
            state: AgentGraphState,
        ) -> Literal["generate_answer", "rewrite_query"]:
            filtered = state.get("filtered_chunks", [])
            retries = state.get("rewrite_count", 0)

            if not filtered and retries < settings.MAX_REWRITE_RETRIES:
                return "rewrite_query"
            return "generate_answer"

        # --- Assemble the StateGraph ---
        workflow = StateGraph(AgentGraphState)

        workflow.add_node("retrieve", retrieve_node)
        workflow.add_node("grade_documents", grade_documents_node)
        workflow.add_node("rewrite_query", rewrite_query_node)
        workflow.add_node("generate_answer", generate_answer_node)
        workflow.add_node("check_hallucination", check_hallucination_node)

        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            decide_to_generate_or_rewrite,
            {
                "rewrite_query": "rewrite_query",
                "generate_answer": "generate_answer",
            },
        )
        workflow.add_edge("rewrite_query", "retrieve")
        workflow.add_edge("generate_answer", "check_hallucination")
        workflow.add_edge("check_hallucination", END)

        compiled_graph = workflow.compile()

        initial_state: AgentGraphState = {
            "original_query": query,
            "current_query": query,
            "top_k": top_k,
            "retrieved_chunks": [],
            "filtered_chunks": [],
            "rewrite_count": 0,
            "answer": "",
            "is_grounded": False,
        }

        final_state = await compiled_graph.ainvoke(initial_state)

        return RAGQueryResponse(
            original_query=query,
            final_query=final_state.get("current_query", query),
            answer=final_state.get("answer", ""),
            is_grounded=final_state.get("is_grounded", False),
            rewrite_count=final_state.get("rewrite_count", 0),
            sources=final_state.get("filtered_chunks", []),
        )


corrective_rag_agent = CorrectiveRAGAgent()
