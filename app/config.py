from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql://storylane:storylane_dev@localhost:5432/storylane"

    # OpenAI
    openai_api_key: str
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"
    embedding_dimension: int = 1536

    # Crawling
    max_crawl_concurrency: int = 5
    max_links_per_page: int = 50

    # Retrieval
    default_top_k: int = 5

    # Chunking
    chunk_max_tokens: int = 1536
    chunk_overlap_tokens: int = 200

    # App
    app_version: str = "1.0.0"


settings = Settings()
