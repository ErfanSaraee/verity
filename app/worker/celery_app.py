"""Celery application instance and production queue configuration."""

from celery import Celery

from app.core.config import settings

celery_app = Celery(
    "enterprise_rag_worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.worker.tasks"],
)

# Senior production tuning for heavy I/O and LLM embedding workloads
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,              # Acknowledge only after task succeeds
    worker_prefetch_multiplier=1,     # Prevent worker starvation on large documents
    broker_connection_retry_on_startup=True,
    result_expires=3600,              # Clean up task metadata in Redis after 1 hour
)
