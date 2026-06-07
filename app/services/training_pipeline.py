import logging
import uuid

import psycopg2.extensions

from app.db.connection import get_connection
from app.schemas.train import PerUrlResult, TrainResult
from app.services.chunker import ChunkerService
from app.services.crawler import CrawlerService
from app.services.embedder import EmbedderService
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


class TrainingPipelineService:
    def __init__(self) -> None:
        self._crawler = CrawlerService()
        self._chunker = ChunkerService()
        self._embedder = EmbedderService()
        self._vector_store = VectorStoreService()

    async def run(self, job_id: str, urls: list[str]) -> None:
        logger.info("Job %s picked up — processing %d URL(s)", job_id, len(urls))
        conn = get_connection()
        try:
            self._update_job(conn, job_id, status="running")
            result = await self._execute(conn, urls)
            logger.info("Job %s completed: %d pages, %d chunks", job_id, result.pages_scraped, result.chunks_stored)
            self._update_job(conn, job_id, status="completed", result=result.model_dump())
        except Exception as exc:
            logger.exception("Training job %s failed", job_id)
            conn.rollback()
            self._update_job(conn, job_id, status="failed", error=str(exc))
        finally:
            conn.close()

    async def _execute(self, conn: psycopg2.extensions.connection, urls: list[str]) -> TrainResult:
        crawl_results = await self._crawler.crawl(urls)

        per_url: list[PerUrlResult] = []
        total_chunks = 0
        skipped = 0

        for crawl_result in crawl_results:
            if not crawl_result.success:
                logger.error("Crawl failed for %s: %s", crawl_result.url, crawl_result.error)
                per_url.append(PerUrlResult(url=crawl_result.url, status="failed", error=crawl_result.error))
                continue

            try:
                chunks = self._chunker.chunk(crawl_result.markdown)
                if not chunks:
                    logger.warning("No chunks produced for %s", crawl_result.url)
                    per_url.append(PerUrlResult(url=crawl_result.url, status="success", chunks=0, skipped=False))
                    continue

                title_prefix = f"{crawl_result.title}\n\n" if crawl_result.title else ""
                embeddings = await self._embedder.embed_batch([title_prefix + c.content for c in chunks])
                upsert = self._vector_store.upsert_document(
                    conn=conn,
                    url=crawl_result.url,
                    title=crawl_result.title,
                    markdown=crawl_result.markdown,
                    chunks=chunks,
                    embeddings=embeddings,
                )

                if upsert.skipped:
                    skipped += 1
                    logger.info("Skipped unchanged: %s", crawl_result.url)
                    per_url.append(PerUrlResult(url=crawl_result.url, status="success", chunks=0, skipped=True))
                else:
                    total_chunks += upsert.chunks_stored
                    logger.info("Stored %d chunks for %s", upsert.chunks_stored, crawl_result.url)
                    per_url.append(PerUrlResult(url=crawl_result.url, status="success", chunks=upsert.chunks_stored, skipped=False))
            except Exception:
                logger.exception("Failed to process %s", crawl_result.url)
                conn.rollback()
                per_url.append(PerUrlResult(url=crawl_result.url, status="failed", error="See server logs"))

        pages_scraped = sum(1 for r in per_url if r.status == "success" and not r.skipped)
        return TrainResult(
            pages_scraped=pages_scraped,
            chunks_stored=total_chunks,
            skipped_unchanged=skipped,
            per_url=per_url,
        )

    @staticmethod
    def _update_job(conn: psycopg2.extensions.connection, job_id: str, status: str, result: dict | None = None, error: str | None = None) -> None:
        with conn.cursor() as cur:
            if result is not None:
                import json
                cur.execute(
                    "UPDATE training_jobs SET status = %s, result = %s, updated_at = NOW() WHERE id = %s",
                    (status, json.dumps(result), job_id),
                )
            elif error is not None:
                cur.execute(
                    "UPDATE training_jobs SET status = %s, error = %s, updated_at = NOW() WHERE id = %s",
                    (status, error, job_id),
                )
            else:
                cur.execute(
                    "UPDATE training_jobs SET status = %s, updated_at = NOW() WHERE id = %s",
                    (status, job_id),
                )
        conn.commit()
