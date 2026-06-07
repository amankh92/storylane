import uuid
from datetime import datetime

from pydantic import BaseModel


class DocumentSummary(BaseModel):
    id: uuid.UUID
    url: str
    title: str | None
    chunk_count: int
    updated_at: datetime


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]
    total: int


class ChunkDetail(BaseModel):
    id: uuid.UUID
    chunk_index: int
    content: str
    token_count: int | None


class DocumentDetailResponse(BaseModel):
    id: uuid.UUID
    url: str
    title: str | None
    content_hash: str
    updated_at: datetime
    chunks: list[ChunkDetail]


class KBResetResponse(BaseModel):
    deleted_documents: int
    deleted_chunks: int
