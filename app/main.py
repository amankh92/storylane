import logging
from contextlib import asynccontextmanager

import psycopg2
from fastapi import FastAPI

from app.config import settings
from app.db.connection import get_connection
from app.api import kb, query, train

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    conn = get_connection()
    conn.close()
    yield


app = FastAPI(title="Storylane Chat Backend", version=settings.app_version, lifespan=lifespan)

app.include_router(train.router, prefix="/train", tags=["training"])
app.include_router(query.router, prefix="/query", tags=["query"])
app.include_router(kb.router, prefix="/kb", tags=["knowledge-base"])


@app.get("/health", tags=["health"])
def health():
    try:
        conn = get_connection()
        conn.close()
        db_status = "connected"
    except Exception:
        db_status = "disconnected"
    return {"status": "ok", "db": db_status, "version": settings.app_version}
