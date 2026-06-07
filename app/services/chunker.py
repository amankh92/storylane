import logging
from dataclasses import dataclass

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)

_tokenizer = tiktoken.get_encoding("cl100k_base")


def _tiktoken_len(text: str) -> int:
    return len(_tokenizer.encode(text))


@dataclass
class ChunkData:
    content: str
    token_count: int
    index: int


class ChunkerService:
    def __init__(self) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_max_tokens,
            chunk_overlap=settings.chunk_overlap_tokens,
            length_function=_tiktoken_len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, text: str) -> list[ChunkData]:
        if not text.strip():
            return []
        texts = self._splitter.split_text(text)
        chunks = [
            ChunkData(content=t, token_count=_tiktoken_len(t), index=i)
            for i, t in enumerate(texts)
            if t.strip()
        ]
        logger.info("Produced %d chunks", len(chunks))
        return chunks
