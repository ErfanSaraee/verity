"""Document chunking and resilient vector embedding generation service."""

import hashlib
import math

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Handles semantic text splitting and fault-tolerant dense vector embeddings."""

    def __init__(self) -> None:
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        self._embeddings_client: OpenAIEmbeddings | None = None

        # Only initialize real OpenAI client if a valid-looking API key is provided
        if settings.OPENAI_API_KEY and not settings.OPENAI_API_KEY.startswith("sk-placeholder"):
            self._embeddings_client = OpenAIEmbeddings(
                model=settings.EMBEDDING_MODEL_NAME,
                api_key=settings.OPENAI_API_KEY,  # type: ignore[arg-type]
                dimensions=settings.EMBEDDING_DIMENSIONS,
            )

    def split_text(self, text: str) -> list[str]:
        """Split raw document content into overlapping semantic chunks."""
        cleaned_text = text.strip()
        if not cleaned_text:
            return []
        chunks = self.text_splitter.split_text(cleaned_text)
        logger.info("Split document into %d semantic chunks.", len(chunks))
        return chunks

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings for a batch of text chunks with automatic retries."""
        if not texts:
            return []

        if self._embeddings_client is not None:
            logger.debug("Requesting OpenAI embeddings for %d chunks...", len(texts))
            return await self._embeddings_client.aembed_documents(texts)

        logger.warning(
            "Using deterministic local fallback embeddings (OPENAI_API_KEY not configured)."
        )
        return [self._deterministic_fallback_embedding(t) for t in texts]

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def embed_query(self, query: str) -> list[float]:
        """Generate a vector embedding for a single search query."""
        if self._embeddings_client is not None:
            return await self._embeddings_client.aembed_query(query)

        return self._deterministic_fallback_embedding(query)

    @staticmethod
    def _deterministic_fallback_embedding(text: str) -> list[float]:
        """Generate a normalized unit vector deterministically from text hash for testing/offline mode."""
        dim = settings.EMBEDDING_DIMENSIONS
        digest = hashlib.sha512(text.encode("utf-8")).digest()
        raw_values = [
            ((digest[i % len(digest)] / 255.0) * 2.0 - 1.0)
            for i in range(dim)
        ]
        norm = math.sqrt(sum(v * v for v in raw_values)) or 1.0
        return [v / norm for v in raw_values]


embedding_service = EmbeddingService()