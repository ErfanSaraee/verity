"""FastAPI application entrypoint with async lifespan management and health diagnostics."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.endpoints import router as api_v1_router
from app.core.config import settings
from app.core.logging import get_logger, setup_logging
from app.db.session import engine, init_db

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage startup initialization and graceful shutdown of database connections."""
    logger.info("Starting %s in '%s' mode...",
                settings.APP_NAME, settings.APP_ENV)
    if settings.APP_ENV != "testing":
        try:
            await init_db()
        except Exception as exc:
            logger.warning(
                "Database initialization skipped or deferred: %s", exc)
    yield
    logger.info("Shutting down %s and disposing async DB pool...",
                settings.APP_NAME)
    await engine.dispose()


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "Production-grade Corrective & Self-Reflective Agentic RAG Backend powered by "
        "FastAPI, LangGraph, PostgreSQL (pgvector), Hybrid Search (RRF), Celery, Redis, and FastMCP."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_v1_router, prefix=settings.API_V1_PREFIX, tags=[
                   "Agentic RAG & Documents"])


@app.get("/health", tags=["Diagnostics"], summary="Service healthcheck endpoint")
async def healthcheck() -> dict[str, Any]:
    """Return service readiness status and active configuration metadata."""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "llm_model": settings.LLM_MODEL_NAME,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
    }
