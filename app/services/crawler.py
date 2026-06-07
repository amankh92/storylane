import asyncio
import logging
from dataclasses import dataclass, field
from urllib.parse import urlparse

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

from app.config import settings

logger = logging.getLogger(__name__)

_SKIP_EXTENSIONS = {
    ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".pdf", ".zip", ".tar", ".gz",
    ".css", ".js", ".woff", ".woff2", ".ttf", ".eot",
    ".mp4", ".mp3", ".avi", ".mov",
}


def _is_crawlable(url: str) -> bool:
    path = urlparse(url).path.lower().split("?")[0]
    return not any(path.endswith(ext) for ext in _SKIP_EXTENSIONS)


@dataclass
class CrawlResult:
    url: str
    markdown: str
    title: str | None
    status_code: int
    links: list[str] = field(default_factory=list)  # same-domain links found on this page
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.markdown)


class CrawlerService:
    def __init__(self) -> None:
        self._run_config = CrawlerRunConfig(
            markdown_generator=DefaultMarkdownGenerator(),
            exclude_external_links=True,
            exclude_social_media_links=True,
            delay_before_return_html=1,
            semaphore_count=1,
            log_console=False,
        )
        self._browser_config = BrowserConfig(headless=True, verbose=False)

    async def crawl(self, urls: list[str]) -> list[CrawlResult]:
        crawlable_seeds = [u for u in urls if _is_crawlable(u)]
        if len(crawlable_seeds) < len(urls):
            logger.info("Skipped %d non-HTML seed URLs", len(urls) - len(crawlable_seeds))

        async with AsyncWebCrawler(config=self._browser_config) as crawler:
            logger.info("Crawling %d seed URL(s)", len(crawlable_seeds))
            seed_results = await self._crawl_urls(crawler, crawlable_seeds)

            seed_urls_set = {self._normalize(u) for u in crawlable_seeds}
            seen: set[str] = set(seed_urls_set)
            unique_discovered: list[str] = []

            for result in seed_results:
                if result.success:
                    for link in result.links:
                        norm = self._normalize(link)
                        if norm not in seen and _is_crawlable(link):
                            seen.add(norm)
                            unique_discovered.append(link)
                            if len(unique_discovered) >= settings.max_links_per_page:
                                break

            if unique_discovered:
                logger.info("Discovered %d child link(s) to crawl", len(unique_discovered))
                deep_results = await self._crawl_urls(crawler, unique_discovered)
            else:
                logger.info("No child links discovered")
                deep_results = []

            return seed_results + deep_results

    async def _crawl_urls(self, crawler: AsyncWebCrawler, urls: list[str]) -> list[CrawlResult]:
        tasks = [self._crawl_one(crawler, url) for url in urls]
        return list(await asyncio.gather(*tasks))

    async def _crawl_one(self, crawler: AsyncWebCrawler, url: str) -> CrawlResult:
        logger.info("Crawling: %s", url)
        try:
            result = await crawler.arun(url=url, config=self._run_config)
            if not result.success:
                logger.warning("Crawl failed for %s: %s", url, result.error_message)
                return CrawlResult(url=url, markdown="", title=None, status_code=result.status_code or 0,
                                   error=f"Crawl failed: {result.error_message}")

            raw = result.markdown
            markdown = raw.raw_markdown if hasattr(raw, "raw_markdown") else (str(raw) if raw else "")
            title = result.metadata.get("title") if result.metadata else None

            base_domain = urlparse(url).netloc
            links: list[str] = []
            for link_info in (result.links or {}).get("internal", []):
                href = link_info.get("href", "").split("#")[0].strip()
                if href and urlparse(href).netloc == base_domain:
                    links.append(href)

            logger.info("Crawled %s — %d chars, %d internal links", url, len(markdown), len(links))
            return CrawlResult(url=url, markdown=markdown, title=title,
                               status_code=result.status_code or 200, links=links)
        except Exception:
            logger.exception("Exception while crawling %s", url)
            return CrawlResult(url=url, markdown="", title=None, status_code=0, error="See server logs")

    @staticmethod
    def _normalize(url: str) -> str:
        return url.rstrip("/").lower()
