"""Hybrid Search Engine combining pgvector Cosine Similarity and PostgreSQL Full-Text Search via RRF."""

import hashlib
import uuid

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import get_logger
from app.models.document import Document, DocumentChunk, IngestionStatus
from app.schemas.rag import RetrievedChunkSchema
from app.services.embedding_service import embedding_service

logger = get_logger(__name__)


class HybridRetrieverService:
    """Service managing document ingestion and Reciprocal Rank Fusion (RRF) hybrid retrieval."""

    @staticmethod
    def compute_content_hash(content: str) -> str:
        """Compute SHA-256 hash of content to guarantee idempotent document ingestion."""
        return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()

    async def process_and_store_chunks(
        self,
        session: AsyncSession,
        document_id: uuid.UUID,
        raw_content: str,
    ) -> int:
        """Chunk document text, generate batch embeddings, and persist into pgvector."""
        stmt = select(Document).where(Document.id == document_id)
        result = await session.execute(stmt)
        document = result.scalar_one_or_none()

        if not document:
            raise ValueError(f"Document with ID {document_id} not found.")

        try:
            document.status = IngestionStatus.PROCESSING
            await session.flush()

            text_chunks = embedding_service.split_text(raw_content)
            if not text_chunks:
                raise ValueError("Document produced zero valid text chunks.")

            vectors = await embedding_service.embed_documents(text_chunks)

            chunk_Wait_objects = [
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=idx,
                    content=chunk_text,
                    chunk_metadata={"char_length": len(chunk_text)},
                    embedding=vector,
                )
                for idx, (chunk_text, vector) in enumerate(
                    zip(text_chunks, vectors, strict=True)
                )
            ]

            session.add_all(chunk_Wait_objects)
            document.status = IngestionStatus.COMPLETED
            document.error_message = None
            await session.commit()

            logger.info(
                "Successfully indexed %d chunks for document '%s' (%s).",
                len(chunk_Wait_objects),
                document.filename,
                document.id,
            )
            return len(chunk_Wait_objects)

        except Exception as exc:
            logger.exception(
                "Failed to ingest document %s: %s", document_id, exc)
            document.status = IngestionStatus.FAILED
            document.error_message = str(exc)
            await session.commit()
            raise

    async def hybrid_search(
        self,
        session: AsyncSession,
        query: str,
        top_k: int = settings.TOP_K_RETRIEVAL,
        rrf_k: int = 60,
    ) -> list[RetrievedChunkSchema]:
        """
        Execute Hybrid Search combining Dense Vector Similarity (pgvector) and
        Lexical Full-Text Search (PostgreSQL tsvector) fused via Reciprocal Rank Fusion (RRF).
        """
        query_vector = await embedding_service.embed_query(query)

        # 1. Cosine Similarity via pgvector: 1 - cosine_distance
        cosine_distance = DocumentChunk.embedding.cosine_distance(query_vector)
        vector_similarity = (1.0 - cosine_distance).label("vector_score")

        # 2. Full-Text Lexical Score via PostgreSQL ts_rank_cd
        ts_vector = func.to_tsvector("english", DocumentChunk.content)
        ts_query = func.plainto_tsquery("english", query)
        keyword_rank = func.ts_rank_cd(
            ts_vector, ts_query).label("keyword_score")

        # Fetch candidate pool (top_k * 3) to perform accurate in-memory RRF fusion
        candidate_limit = max(top_k * 3, 15)

        stmt = (
            select(
                DocumentChunk.id.label("chunk_id"),
                DocumentChunk.document_id,
                Document.filename,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                vector_similarity,
                keyword_rank,
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.status == IngestionStatus.COMPLETED)
            .order_by(cosine_distance.asc())
            .limit(candidate_limit)
        )

        result = await session.execute(stmt)
        rows = result.all()

        if not rows:
            return []

        # Rank candidates independently by Vector Score and Keyword Score
        sorted_by_vec = sorted(rows, key=lambda r: float(
            r.vector_score), reverse=True)
        sorted_by_kw = sorted(rows, key=lambda r: float(
            r.keyword_score), reverse=True)

        vec_ranks = {row.chunk_id: rank + 1 for rank,
                     row in enumerate(sorted_by_vec)}
        kw_ranks = {row.chunk_id: rank + 1 for rank,
                    row in enumerate(sorted_by_kw)}

        # Compute weighted Reciprocal Rank Fusion (RRF) score for each candidate
        fused_results: list[RetrievedChunkSchema] = []
        for row in rows:
            v_rank = vec_ranks[row.chunk_id]
            k_rank = kw_ranks[row.chunk_id]

            rrf_score = (
                settings.HYBRID_VECTOR_WEIGHT / (rrf_k + v_rank)
                + settings.HYBRID_KEYWORD_WEIGHT / (rrf_k + k_rank)
            )

            fused_results.append(
                RetrievedChunkSchema(
                    chunk_id=row.chunk_id,
                    document_id=row.document_id,
                    filename=row.filename,
                    chunk_index=row.chunk_index,
                    content=row.content,
                    vector_score=round(max(0.0, float(row.vector_score)), 4),
                    keyword_score=round(float(row.keyword_score), 4),
                    rrf_score=round(rrf_score, 6),
                )
            )

        # Sort by final fused RRF score descending and return top_k
        fused_results.sort(key=lambda item: item.rrf_score, reverse=True)
        return fused_results[:top_k]


hybrid_retriever = HybridRetrieverService()
