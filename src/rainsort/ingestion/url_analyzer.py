"""URL analyzer for extracting metadata with Trafilatura."""

import asyncio
import random
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import httpx
import trafilatura
from trafilatura import bare_extraction

from rainsort.models.bookmark import Bookmark, BookmarkMetadata, BookmarkStatus
from rainsort.utils.config import Settings
from rainsort.utils.progress import ProgressTracker


@dataclass
class MetadataResult:
    """Result of metadata extraction."""

    url: str
    metadata: BookmarkMetadata
    success: bool
    error: Optional[str] = None


class URLAnalyzer:
    """Async URL analyzer for extracting bookmark metadata."""

    def __init__(
        self,
        settings: Settings,
        progress: Optional[ProgressTracker] = None,
    ):
        self.settings = settings
        self.progress = progress
        self.max_concurrent = settings.max_concurrent_requests
        self.timeout = settings.request_timeout
        self.retry_count = settings.request_retry_count
        self._semaphore: Optional[asyncio.Semaphore] = None

    async def analyze_batch(self, bookmarks: list[Bookmark]) -> list[MetadataResult]:
        """Analyze a batch of bookmarks asynchronously."""
        self._semaphore = asyncio.Semaphore(self.max_concurrent)

        tasks = [self._analyze_single(bm) for bm in bookmarks]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Convert exceptions to error results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(
                    MetadataResult(
                        url=bookmarks[i].url,
                        metadata=BookmarkMetadata(
                            status=BookmarkStatus.BROKEN,
                            error=str(result),
                            extracted_at=datetime.now(),
                        ),
                        success=False,
                        error=str(result),
                    )
                )
            else:
                processed_results.append(result)

        return processed_results

    async def _analyze_single(self, bookmark: Bookmark) -> MetadataResult:
        """Analyze a single bookmark with rate limiting."""
        async with self._semaphore:
            # Add jitter to avoid patterns
            await asyncio.sleep(0.05 + random.random() * 0.05)

            # Try multiple approaches
            metadata = await self._fetch_and_extract(bookmark.url)

            return MetadataResult(
                url=bookmark.url,
                metadata=metadata,
                success=metadata.status == BookmarkStatus.VALID,
                error=metadata.error,
            )

    async def _fetch_and_extract(self, url: str) -> BookmarkMetadata:
        """Fetch URL and extract metadata."""
        if not url or not url.startswith(("http://", "https://")):
            return BookmarkMetadata(
                status=BookmarkStatus.BROKEN,
                error="Invalid URL format",
                extracted_at=datetime.now(),
            )

        for attempt in range(self.retry_count):
            try:
                # Use httpx for async HTTP
                metadata = await self._async_fetch(url)
                if metadata.status == BookmarkStatus.VALID:
                    return metadata
            except Exception as e:
                if attempt == self.retry_count - 1:
                    return BookmarkMetadata(
                        status=BookmarkStatus.BROKEN,
                        error=str(e),
                        extracted_at=datetime.now(),
                    )
                await asyncio.sleep(0.5 * (attempt + 1))

        return BookmarkMetadata(
            status=BookmarkStatus.UNKNOWN,
            error="Max retries exceeded",
            extracted_at=datetime.now(),
        )

    async def _async_fetch(self, url: str) -> BookmarkMetadata:
        """Async fetch with httpx and trafilatura extraction."""
        async with httpx.AsyncClient(
            timeout=self.timeout,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            },
        ) as client:
            try:
                # Download with size limit
                response = await client.get(url)
                if response.status_code >= 400:
                    return BookmarkMetadata(
                        status=BookmarkStatus.BROKEN,
                        error=f"HTTP {response.status_code}",
                        extracted_at=datetime.now(),
                    )

                # Limit content size for speed
                content = response.text[:50000]  # 50KB max

                # Extract metadata with trafilatura
                result = bare_extraction(
                    content,
                    only_with_metadata=False,
                    include_comments=False,
                    include_tables=False,
                    include_images=False,
                    include_links=False,
                    include_formatting=False,
                    with_metadata=True,
                )

                if result:
                    return BookmarkMetadata(
                        status=BookmarkStatus.VALID,
                        title=result.get("title"),
                        description=result.get("description"),
                        author=result.get("author"),
                        categories=list(result.get("categories", [])) if result.get("categories") else [],
                        tags=self._clean_tags(result.get("tags", [])),
                        language=result.get("language"),
                        extracted_at=datetime.now(),
                    )

                # Fallback: extract from title/excerpt
                return self._extract_from_html(content, url)

            except httpx.TimeoutException:
                return BookmarkMetadata(
                    status=BookmarkStatus.BROKEN,
                    error="Timeout",
                    extracted_at=datetime.now(),
                )
            except Exception as e:
                return BookmarkMetadata(
                    status=BookmarkStatus.BROKEN,
                    error=str(e),
                    extracted_at=datetime.now(),
                )

    def _extract_from_html(self, html: str, url: str) -> BookmarkMetadata:
        """Fallback: extract metadata from raw HTML."""
        # Try to extract title
        title_match = re.search(r"<title[^>]*>([^<]+)</title>", html, re.IGNORECASE)
        title = title_match.group(1).strip() if title_match else None

        # Try meta description
        desc_match = re.search(
            r'<meta[^>]*name=["\']description["\'][^>]*content=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        description = desc_match.group(1).strip() if desc_match else None

        # Try og:title
        og_match = re.search(
            r'<meta[^>]*property=["\']og:title["\'][^>]*content=["\']([^"\']+)["\']',
            html,
            re.IGNORECASE,
        )
        og_title = og_match.group(1).strip() if og_match else None

        return BookmarkMetadata(
            status=BookmarkStatus.VALID,
            title=og_title or title,
            description=description,
            extracted_at=datetime.now(),
        )

    def _clean_tags(self, tags: list | str) -> list[str]:
        """Clean and deduplicate tags."""
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        elif isinstance(tags, list):
            tags = [str(t).strip() for t in tags if str(t).strip()]
        else:
            return []

        # Filter blacklist
        blacklist = set(self.settings.tag_blacklist)
        return [t.lower() for t in tags if t.lower() not in blacklist]

    def apply_metadata_to_bookmarks(
        self,
        bookmarks: list[Bookmark],
        results: list[MetadataResult],
    ) -> list[Bookmark]:
        """Apply extracted metadata to bookmarks."""
        result_map = {r.url: r for r in results}

        for bookmark in bookmarks:
            if bookmark.url in result_map:
                result = result_map[bookmark.url]
                bookmark.metadata = result.metadata
                bookmark.is_broken = result.metadata.status == BookmarkStatus.BROKEN
                bookmark.is_processed = True

        return bookmarks

    def get_broken_urls(self, results: list[MetadataResult]) -> list[str]:
        """Get list of broken URLs."""
        return [r.url for r in results if not r.success]

    def get_success_rate(self, results: list[MetadataResult]) -> float:
        """Get success rate of extraction."""
        if not results:
            return 0.0
        successful = sum(1 for r in results if r.success)
        return successful / len(results)


async def analyze_urls(
    bookmarks: list[Bookmark],
    settings: Settings,
    progress: Optional[ProgressTracker] = None,
) -> list[Bookmark]:
    """Convenience function to analyze URLs."""
    analyzer = URLAnalyzer(settings, progress)

    if progress:
        progress.add_task("url_analysis", len(bookmarks), "Analyzing URLs...")

    results = await analyzer.analyze_batch(bookmarks)

    if progress:
        success_rate = analyzer.get_success_rate(results)
        broken_count = len(analyzer.get_broken_urls(results))
        progress.update_stats(
            processed=len(bookmarks),
            broken=broken_count,
        )
        progress.complete_task("url_analysis")
        progress.print_info(f"Success rate: {success_rate:.1%}")

    return analyzer.apply_metadata_to_bookmarks(bookmarks, results)


# Synchronous wrapper for CLI
def analyze_urls_sync(
    bookmarks: list[Bookmark],
    settings: Settings,
    progress: Optional[ProgressTracker] = None,
) -> list[Bookmark]:
    """Synchronous wrapper for URL analysis."""
    return asyncio.run(analyze_urls(bookmarks, settings, progress))