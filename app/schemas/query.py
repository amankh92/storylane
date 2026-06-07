from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str


class SourceReference(BaseModel):
    url: str
    title: str | None
    chunk_excerpt: str
    relevance_score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    follow_up_questions: list[str]
