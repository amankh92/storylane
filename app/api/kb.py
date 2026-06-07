import uuid

import psycopg2.extensions
from fastapi import APIRouter, Depends, HTTPException, Response
from psycopg2.extras import RealDictCursor

from app.dependencies import get_db
from app.schemas.kb import (
    ChunkDetail,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    KBResetResponse,
)

router = APIRouter()


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(conn: psycopg2.extensions.connection = Depends(get_db)) -> DocumentListResponse:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""
            SELECT d.id, d.url, d.title, d.updated_at, COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.updated_at DESC
        """)
        rows = cur.fetchall()

    docs = [
        DocumentSummary(id=row["id"], url=row["url"], title=row["title"],
                        chunk_count=row["chunk_count"], updated_at=row["updated_at"])
        for row in rows
    ]
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse)
def get_document(document_id: uuid.UUID, conn: psycopg2.extensions.connection = Depends(get_db)) -> DocumentDetailResponse:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT * FROM documents WHERE id = %s", (str(document_id),))
        doc = cur.fetchone()
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found")

        cur.execute(
            "SELECT id, chunk_index, content, token_count FROM chunks WHERE document_id = %s ORDER BY chunk_index",
            (str(document_id),),
        )
        chunks = [ChunkDetail(**row) for row in cur.fetchall()]

    return DocumentDetailResponse(
        id=doc["id"], url=doc["url"], title=doc["title"],
        content_hash=doc["content_hash"], updated_at=doc["updated_at"], chunks=chunks,
    )


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, conn: psycopg2.extensions.connection = Depends(get_db)) -> Response:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM documents WHERE id = %s", (str(document_id),))
        if cur.fetchone() is None:
            raise HTTPException(status_code=404, detail="Document not found")
        cur.execute("DELETE FROM documents WHERE id = %s", (str(document_id),))
    conn.commit()
    return Response(status_code=204)


@router.delete("", response_model=KBResetResponse)
def reset_kb(conn: psycopg2.extensions.connection = Depends(get_db)) -> KBResetResponse:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM chunks")
        deleted_chunks = cur.rowcount
        cur.execute("DELETE FROM documents")
        deleted_documents = cur.rowcount
    conn.commit()
    return KBResetResponse(deleted_documents=deleted_documents, deleted_chunks=deleted_chunks)
