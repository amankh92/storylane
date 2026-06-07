import json
from dataclasses import dataclass

from openai import AsyncOpenAI

from app.config import settings
from app.services.vector_store import RetrievedChunk

_SYSTEM = (
    "You are a helpful assistant that answers questions about a website's content. "
    "Answer using ONLY the provided context. If the context does not contain enough "
    "information to answer, say so clearly. "
    "Give thorough, detailed answers — explain concepts fully, include relevant examples or details from the context, and cover all aspects of the question. "
    "Do not truncate or summarise unnecessarily.\n\n"
    "Respond with a JSON object in this exact format:\n"
    '{"answer": "...", "follow_up_questions": ["...", "...", "..."]}'
)


@dataclass
class AnswerResult:
    answer: str
    follow_up_questions: list[str]


class LLMService:
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> AnswerResult:
        context = self._format_context(chunks)

        response = await self._client.chat.completions.create(
            model=settings.openai_chat_model,
            max_tokens=2048,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )

        raw = response.choices[0].message.content or "{}"
        try:
            data = json.loads(raw)
            answer = data.get("answer", "")
            follow_ups = [str(q) for q in data.get("follow_up_questions", [])[:3]]
        except (json.JSONDecodeError, AttributeError):
            answer = raw
            follow_ups = []

        return AnswerResult(answer=answer, follow_up_questions=follow_ups)

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.url
            if chunk.title:
                source = f"{chunk.title} ({chunk.url})"
            parts.append(f"[{i}] Source: {source}\n{chunk.content}")
        return "\n\n".join(parts)
