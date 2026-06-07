from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings

_BATCH_SIZE = 100


class EmbedderService:
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            embeddings = await self._embed_with_retry(batch)
            all_embeddings.extend(embeddings)
        return all_embeddings

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    async def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(
            model=settings.openai_embedding_model,
            input=texts,
        )
        # Response items are ordered by index
        return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
