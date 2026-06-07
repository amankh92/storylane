import psycopg2.extensions
from fastapi import APIRouter, Depends

from app.dependencies import get_db, get_embedder, get_llm, get_vector_store
from app.schemas.query import QueryRequest, QueryResponse, SourceReference
from app.services.embedder import EmbedderService
from app.services.llm import LLMService
from app.services.vector_store import VectorStoreService

router = APIRouter()


@router.post("", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    conn: psycopg2.extensions.connection = Depends(get_db),
    embedder: EmbedderService = Depends(get_embedder),
    vector_store: VectorStoreService = Depends(get_vector_store),
    llm: LLMService = Depends(get_llm),
) -> QueryResponse:
    [query_embedding] = await embedder.embed_batch([request.question])
    chunks = vector_store.similarity_search(conn, request.question, query_embedding)
    answer_result = await llm.generate_answer(request.question, chunks)

    sources = [
        SourceReference(
            url=chunk.url,
            title=chunk.title,
            chunk_excerpt=chunk.content[:300],
            relevance_score=round(chunk.relevance_score, 4),
        )
        for chunk in chunks
    ]

    return QueryResponse(
        answer=answer_result.answer,
        sources=sources,
        follow_up_questions=answer_result.follow_up_questions,
    )
