import uuid
from datetime import datetime

from pydantic import BaseModel, HttpUrl, field_validator  # noqa: F401


class TrainRequest(BaseModel):
    urls: list[HttpUrl]

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, v: list[HttpUrl]) -> list[HttpUrl]:
        if not v:
            raise ValueError("At least one URL is required")
        return v


class TrainResponse(BaseModel):
    job_id: uuid.UUID
    status: str
    message: str


class PerUrlResult(BaseModel):
    url: str
    status: str
    chunks: int = 0
    skipped: bool = False
    error: str | None = None


class TrainResult(BaseModel):
    pages_scraped: int
    chunks_stored: int
    skipped_unchanged: int
    per_url: list[PerUrlResult]


class JobStatusResponse(BaseModel):
    job_id: uuid.UUID
    status: str
    created_at: datetime
    updated_at: datetime
    result: TrainResult | None = None
    error: str | None = None
