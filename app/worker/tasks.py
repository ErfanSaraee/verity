"""Background Celery tasks for asynchronous document chunking and vector indexing."""

import asyncio
import uuid
from typing import Any

from celery import Task

from app.core.logging import get_logger, setup_logging
from app.db.session import AsyncSessionLocal
from app.services.hybrid_retriever import hybrid_retriever
from app.worker.celery_app import celery_app

setup_logging()
logger = get_logger(__name__)


async def _execute_async_ingestion(document_id: uuid.UUID, raw_content: str) -> int:
    """Internal coroutine that opens an isolated AsyncSession and indexes the document."""
    async with AsyncSessionLocal() as session:
        return await hybrid_retriever.process_and_store_chunks(
            session=session,
            document_id=document_id,
            raw_content=raw_content,
        )


@celery_app.task(
    bind=True,
    name="app.worker.tasks.ingest_document_task",
    max_retries=3,
    default_retry_delay=5,
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    retry_jitter=True,
)
def ingest_document_task(
    self: Task,
    document_id_str: str,
    raw_content: str,
) -> dict[str, Any]:
    """
    Celery background task that splits a raw document into chunks, computes embeddings,
    and stores them in PostgreSQL (pgvector).
    """
    document_id = uuid.UUID(document_id_str)
    logger.info(
        "Worker picked up ingestion task [%s] for document_id=%s",
        self.request.id,
        document_id,
    )

    try:
        chunks_indexed = asyncio.run(
            _execute_async_ingestion(
                document_id=document_id, raw_content=raw_content)
        )
        logger.info(
            "Task [%s] completed successfully: %d chunks indexed.",
            self.request.id,
            chunks_indexed,
        )
        return {
            "status": "COMPLETED",
            "document_id": document_id_str,
            "chunks_indexed": chunks_indexed,
        }
    except Exception as exc:
        logger.error(
            "Task [%s] failed for document %s: %s",
            self.request.id,
            document_id,
            exc,
        )
        raise
