from collections.abc import Generator

import psycopg2.extensions

from app.db.connection import get_connection
from app.services.chunker import ChunkerService
from app.services.crawler import CrawlerService
from app.services.embedder import EmbedderService
from app.services.llm import LLMService
from app.services.vector_store import VectorStoreService


def get_db() -> Generator[psycopg2.extensions.connection, None, None]:
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


def get_crawler() -> CrawlerService:
    return CrawlerService()


def get_chunker() -> ChunkerService:
    return ChunkerService()


def get_embedder() -> EmbedderService:
    return EmbedderService()


def get_vector_store() -> VectorStoreService:
    return VectorStoreService()


def get_llm() -> LLMService:
    return LLMService()
