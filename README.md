# Storylane Chat Backend

LLM-powered RAG (Retrieval-Augmented Generation) backend that ingests website content and answers visitor questions in real-time.

---

## How It Works

1. **Training** — Submit URLs. The service crawls each page plus same-domain child links, splits the content into chunks, embeds each chunk using OpenAI, and stores the vectors in PostgreSQL via pgvector.
2. **Querying** — Submit a question. The service embeds the question, runs hybrid search (vector similarity + BM25 full-text) against stored chunks, and passes the top results to an LLM to generate a grounded answer with follow-up question suggestions.

---

## Tech Stack

| Layer | Choice |
|---|---|
| Framework | FastAPI + uvicorn |
| Database | PostgreSQL 16 + pgvector extension |
| DB Driver | psycopg2 (raw SQL, no ORM) |
| Crawler | Crawl4AI (Playwright-based, handles JS-rendered pages) |
| Chunking | langchain-text-splitters — RecursiveCharacterTextSplitter |
| Tokenizer | tiktoken (cl100k_base) |
| Embeddings | OpenAI text-embedding-3-small (1536 dimensions) |
| LLM | OpenAI gpt-4o-mini |
| Search | Hybrid — pgvector cosine similarity (70%) + PostgreSQL BM25 full-text (30%) |
| Config | pydantic-settings |

---

## Dependencies

| Package | Purpose |
|---|---|
| `fastapi` + `uvicorn` | HTTP framework and ASGI server |
| `psycopg2-binary` | PostgreSQL driver |
| `crawl4ai` | Async web crawler with JS rendering (Playwright) |
| `langchain-text-splitters` | Token-aware recursive text chunking |
| `tiktoken` | Token counting for chunk size enforcement |
| `openai` | Embeddings (text-embedding-3-small) and chat (gpt-4o-mini) |
| `tenacity` | Exponential backoff retry for OpenAI API calls |
| `pydantic-settings` | Type-safe environment variable configuration from .env |

---

## Setup

### Prerequisites

- Docker
- Python 3.13
- OpenAI API key

### 1. Start the database

```bash
docker compose up -d db
```

Uses the official `pgvector/pgvector:pg16` image — pgvector extension pre-installed.

### 2. Install dependencies

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Install Crawl4AI browser binaries (one-time)

```bash
crawl4ai-setup
```

### 4. Configure environment

```bash
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

### 5. Initialise the database

```bash
python init_db.py
```

Creates all tables, enables the `vector` extension, and builds HNSW (embeddings) and GIN (full-text) indexes. To reset, drop existing tables first then re-run.

### 6. Start the server

```bash
python -m uvicorn app.main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs`

---

## API Reference

### `POST /train` — Ingest URLs

Crawls the provided URLs and ingests their content into the knowledge base. Returns a `job_id` immediately (202 Accepted); all crawling and embedding runs in the background.

**Request:**
```json
{
  "urls": ["https://example.com/docs"]
}
```

Each seed URL is crawled along with same-domain links found on the page (up to 50 per seed). Content is chunked, embedded with the page title prepended for richer context, and stored. Re-submitting a URL with unchanged content (SHA-256 hash check) skips re-embedding entirely.

**Response `202`:**
```json
{ "job_id": "550e8400-...", "status": "pending", "message": "Training job queued" }
```

> **Why async?** Crawling + embedding a site with 50 child pages can take 30–120 seconds — a synchronous response would time out most HTTP clients. The full ingestion summary is available via `GET /train/{job_id}` once complete.

---

### `GET /train/{job_id}` — Poll Job Status

```json
{
  "job_id": "550e8400-...",
  "status": "completed",
  "result": {
    "pages_scraped": 8,
    "chunks_stored": 124,
    "skipped_unchanged": 2,
    "per_url": [
      { "url": "https://example.com/docs", "status": "success", "chunks": 18, "skipped": false },
      { "url": "https://example.com/old", "status": "success", "chunks": 0, "skipped": true },
      { "url": "https://example.com/404", "status": "failed", "error": "HTTP 404" }
    ]
  }
}
```

Status: `pending` → `running` → `completed` / `failed`

---

### `POST /query` — Ask a Question

**Request:**
```json
{ "question": "How do I embed a demo on my website?" }
```

**Response:**
```json
{
  "answer": "To embed a demo, insert the following script tag into your HTML...",
  "sources": [
    {
      "url": "https://example.com/docs/embed",
      "title": "Embedding Demos",
      "chunk_excerpt": "The embed snippet can be placed in any HTML page...",
      "relevance_score": 0.91
    }
  ],
  "follow_up_questions": [
    "Can I customise the embed appearance?",
    "Which domains are supported for embedding?",
    "How do I track embed analytics?"
  ]
}
```

The answer is grounded strictly to retrieved context. If the knowledge base has no relevant content, the model says so.

---

### Knowledge Base Management

| Method | Endpoint | Description |
|---|---|---|
| GET | `/kb/documents` | List all ingested documents with chunk counts |
| GET | `/kb/documents/{id}` | Document detail with all chunk content |
| DELETE | `/kb/documents/{id}` | Remove one document and its chunks |
| DELETE | `/kb` | Reset entire knowledge base |

---

### `GET /health`

```json
{ "status": "ok", "db": "connected", "version": "1.0.0" }
```

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql://storylane:storylane_dev@localhost:5432/storylane` | PostgreSQL connection string |
| `OPENAI_API_KEY` | — | Required |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model |
| `MAX_CRAWL_CONCURRENCY` | `5` | Max simultaneous Playwright browser instances |
| `MAX_LINKS_PER_PAGE` | `50` | Max child links followed per seed URL |
| `DEFAULT_TOP_K` | `5` | Chunks retrieved per query |
| `CHUNK_MAX_TOKENS` | `1536` | Max tokens per chunk |
| `CHUNK_OVERLAP_TOKENS` | `200` | Token overlap between consecutive chunks |

---

## Architecture

```
POST /train  ──▶  TrainingPipelineService     (FastAPI BackgroundTask)
                    ├── CrawlerService        Crawl4AI — seed + child URLs
                    ├── ChunkerService        RecursiveCharacterTextSplitter
                    ├── EmbedderService       OpenAI — title-prefixed chunks
                    └── VectorStoreService    psycopg2 — %s::vector insert, SHA-256 dedup

POST /query  ──▶  EmbedderService            embed the question
             ──▶  VectorStoreService          0.7 × cosine + 0.3 × BM25 ts_rank
             ──▶  LLMService                  gpt-4o-mini — answer + follow-up questions
```

### Design decisions

- **Hybrid search** — pure vector search misses exact keyword matches; pure BM25 misses paraphrases. Combining both using PostgreSQL's built-in `tsvector`/`ts_rank` requires no external search engine.
- **Title-prefixed embeddings** — prepending the page title to each chunk before embedding gives the model richer context, improving retrieval relevance across chunks from the same page.
