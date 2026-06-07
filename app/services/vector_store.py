import hashlib
import logging
import uuid
from dataclasses import dataclass

import psycopg2.extensions
from psycopg2.extras import RealDictCursor

from app.config import settings
from app.services.chunker import ChunkData

logger = logging.getLogger(__name__)


@dataclass
class UpsertResult:
    document_id: str
    chunks_stored: int
    skipped: bool


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    url: str
    title: str | None
    content: str
    relevance_score: float


class VectorStoreService:
    @staticmethod
    def compute_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def upsert_document(
        self,
        conn: psycopg2.extensions.connection,
        url: str,
        title: str | None,
        markdown: str,
        chunks: list[ChunkData],
        embeddings: list[list[float]],
    ) -> UpsertResult:
        content_hash = self.compute_hash(markdown)

        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT id, content_hash FROM documents WHERE url = %s FOR UPDATE",
                (url,),
            )
            existing = cur.fetchone()

            if existing:
                if existing["content_hash"] == content_hash:
                    return UpsertResult(document_id=str(existing["id"]), chunks_stored=0, skipped=True)
                cur.execute("DELETE FROM chunks WHERE document_id = %s", (str(existing["id"]),))
                cur.execute(
                    "UPDATE documents SET content_hash = %s, title = %s, updated_at = NOW() WHERE id = %s",
                    (content_hash, title, str(existing["id"])),
                )
                doc_id = str(existing["id"])
            else:
                doc_id = str(uuid.uuid4())
                cur.execute(
                    "INSERT INTO documents (id, url, title, content_hash, metadata) VALUES (%s, %s, %s, %s, '{}'::jsonb)",
                    (doc_id, url, title, content_hash),
                )

            for chunk, embedding in zip(chunks, embeddings):
                cur.execute(
                    """
                    INSERT INTO chunks (id, document_id, chunk_index, content, token_count, embedding, search_vector, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s::vector, to_tsvector('english', %s), '{}'::jsonb)
                    """,
                    (str(uuid.uuid4()), doc_id, chunk.index, chunk.content, chunk.token_count, str(embedding), f"{title or ''} {chunk.content}"),
                )

        conn.commit()
        return UpsertResult(document_id=doc_id, chunks_stored=len(chunks), skipped=False)

    def similarity_search(
        self,
        conn: psycopg2.extensions.connection,
        query: str,
        query_embedding: list[float],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or settings.default_top_k

        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT
                    c.id        AS chunk_id,
                    c.document_id,
                    d.url,
                    d.title,
                    c.content,
                    (1 - (c.embedding <=> %s::vector)) * 0.7
                        + COALESCE(ts_rank(c.search_vector, plainto_tsquery('english', %s)), 0) * 0.3 AS score
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                ORDER BY score DESC
                LIMIT %s
                """,
                (str(query_embedding), query, k),
            )
            rows = cur.fetchall()

        logger.info("Similarity search returned %d row(s)", len(rows))
        return [
            RetrievedChunk(
                chunk_id=str(row["chunk_id"]),
                document_id=str(row["document_id"]),
                url=row["url"],
                title=row["title"],
                content=row["content"],
                relevance_score=float(row["score"]),
            )
            for row in rows
        ]
