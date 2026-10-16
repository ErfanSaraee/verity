"""FastAPI v1 endpoints for asynchronous document ingestion and Corrective Agentic RAG."""

import io
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.rag_graph import corrective_rag_agent
from app.core.logging import get_logger
from app.db.session import get_db_session
from app.models.document import Document, IngestionStatus
from app.schemas.rag import (
    DocumentIngestRequest,
    DocumentStatusResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from app.services.hybrid_retriever import hybrid_retriever
from app.worker.tasks import ingest_document_task

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/documents/ingest",
    response_model=DocumentStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a text or markdown document for asynchronous background indexing",
)
async def ingest_document(
    payload: DocumentIngestRequest,
    session: AsyncSession = Depends(get_db_session),
) -> Document:
    """
    Register a document with idempotent SHA-256 deduplication and dispatch
    chunking + vector embedding to a Celery background worker.
    """
    content_hash = hybrid_retriever.compute_content_hash(payload.content)

    # Idempotency check: return existing document if identical content was already submitted
    existing_stmt = select(Document).where(
        Document.content_hash == content_hash)
    existing_result = await session.execute(existing_stmt)
    existing_doc = existing_result.scalar_one_or_none()

    if existing_doc is not None:
        logger.info("Idempotent hit for document '%s' (id=%s)",
                    payload.filename, existing_doc.id)
        return existing_doc

    new_doc = Document(
        filename=payload.filename,
        content_hash=content_hash,
        status=IngestionStatus.PENDING,
        doc_metadata=payload.metadata,
    )
    session.add(new_doc)
    await session.flush()

    # Dispatch heavy chunking & embedding workload to Celery + Redis
    try:
        async_task = ingest_document_task.delay(
            str(new_doc.id), payload.content)
        new_doc.celery_task_id = async_task.id
    except Exception as exc:
        logger.warning(
            "Celery broker unreachable (%s); falling back to inline async ingestion.", exc
        )
        await hybrid_retriever.process_and_store_chunks(
            session=session,
            document_id=new_doc.id,
            raw_content=payload.content,
        )

    await session.commit()
    await session.refresh(new_doc)
    return new_doc


@router.post(
    "/documents/upload-pdf",
    response_model=DocumentStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and extract text from a PDF file for asynchronous RAG indexing",
)
async def upload_pdf_document(
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_db_session),
) -> Document:
    """Extract text from an uploaded PDF file and dispatch it to the ingestion pipeline."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files (.pdf) are supported on this endpoint.",
        )

    raw_bytes = await file.read()
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        extracted_pages = [page.extract_text() or "" for page in reader.pages]
        full_text = "\n\n".join(extracted_pages).strip()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse PDF file: {exc}",
        ) from exc

    if len(full_text) < 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Extracted PDF text is too short or empty.",
        )

    ingest_request = DocumentIngestRequest(
        filename=file.filename,
        content=full_text,
        metadata={"page_count": len(reader.pages), "source_type": "pdf"},
    )
    return await ingest_document(payload=ingest_request, session=session)


@router.get(
    "/documents/{document_id}",
    response_model=DocumentStatusResponse,
    summary="Poll the ingestion status of a queued document",
)
async def get_document_status(
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> Document:
    """Retrieve the current ingestion lifecycle state (PENDING, PROCESSING, COMPLETED, FAILED)."""
    stmt = select(Document).where(Document.id == document_id)
    result = await session.execute(stmt)
    document = result.scalar_one_or_none()

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )
    return document


@router.post(
    "/rag/query",
    response_model=RAGQueryResponse,
    summary="Execute the Stateful Corrective Agentic RAG workflow",
)
async def query_agentic_rag(
    payload: RAGQueryRequest,
    session: AsyncSession = Depends(get_db_session),
) -> RAGQueryResponse:
    """
    Run the LangGraph Corrective RAG state machine:
    Hybrid Search (pgvector + FTS RRF) -> Document Grading -> Query Rewriting -> Grounded Generation.
    """
    return await corrective_rag_agent.execute(
        session=session,
        query=payload.query,
        top_k=payload.top_k,
    )
