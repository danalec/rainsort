"""CSV loader using Polars for fast bookmark ingestion."""

from pathlib import Path
from typing import Iterator, Optional

import polars as pl
import tldextract
from rich.console import Console

from rainsort.models.bookmark import Bookmark, BookmarkBatch
from rainsort.utils.cache import CacheManager
from rainsort.utils.progress import ProgressTracker


class CSVLoader:
    """Fast CSV loader for bookmarks using Polars."""

    def __init__(
        self,
        csv_path: Path,
        batch_size: int = 1000,
        cache_manager: Optional[CacheManager] = None,
    ):
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.cache = cache_manager
        self.console = Console()
        self._extractor = tldextract.TLDExtract(suffix_list_urls=())
        self._df: Optional[pl.DataFrame] = None
        self._total_count: int = 0

    def load(self) -> pl.DataFrame:
        """Load CSV file into Polars DataFrame."""
        self.console.print(f"[blue]Loading CSV from:[/blue] {self.csv_path}")

        # Read CSV with Polars (much faster than pandas)
        self._df = pl.read_csv(
            self.csv_path,
            infer_schema_length=10000,  # Infer schema from more rows
            null_values=["", "null", "None"],
            try_parse_dates=False,  # We'll handle dates manually
        )

        self._total_count = len(self._df)
        self.console.print(f"[green]Loaded {self._total_count} bookmarks[/green]")

        return self._df

    def parse_bookmarks(self, df: Optional[pl.DataFrame] = None) -> Iterator[Bookmark]:
        """Parse DataFrame into Bookmark objects."""
        if df is None:
            if self._df is None:
                self._df = self.load()
            df = self._df

        # Process rows efficiently
        for row in df.iter_rows(named=True):
            bookmark = self._row_to_bookmark(row)
            yield bookmark

    def parse_bookmarks_batch(self, batch_id: int = 0) -> Iterator[BookmarkBatch]:
        """Parse bookmarks in batches for efficient processing."""
        if self._df is None:
            self._df = self.load()

        bookmarks = []
        current_batch_id = batch_id

        for bookmark in self.parse_bookmarks():
            bookmarks.append(bookmark)
            if len(bookmarks) >= self.batch_size:
                yield BookmarkBatch(
                    bookmarks=bookmarks,
                    batch_id=current_batch_id,
                    total_count=self._total_count,
                )
                bookmarks = []
                current_batch_id += 1

        # Yield remaining bookmarks
        if bookmarks:
            yield BookmarkBatch(
                bookmarks=bookmarks,
                batch_id=current_batch_id,
                total_count=self._total_count,
            )

    def _row_to_bookmark(self, row: dict) -> Bookmark:
        """Convert CSV row to Bookmark model."""
        # Extract domain information
        url = row.get("url", "")
        domain_info = self._extract_domain(url)

        # Parse created date
        created_str = row.get("created", "")
        created = self._parse_datetime(created_str)

        # Parse tags
        tags_raw = row.get("tags", "")
        tags = self._parse_tags(tags_raw)

        # Parse highlights (if present as JSON-like string)
        highlights = self._parse_highlights(row.get("highlights", ""))

        return Bookmark(
            id=row.get("id", 0),
            title=row.get("title", "") or "",
            url=url,
            folder=row.get("folder") if row.get("folder") else None,
            tags=tags,
            created=created,
            note=row.get("note") if row.get("note") else None,
            excerpt=row.get("excerpt") if row.get("excerpt") else None,
            cover=row.get("cover") if row.get("cover") else None,
            highlights=highlights,
            favorite=row.get("favorite", False) if row.get("favorite") else False,
            domain=domain_info.domain,
            subdomain=domain_info.subdomain,
            suffix=domain_info.suffix,
        )

    def _extract_domain(self, url: str) -> tldextract.ExtractResult:
        """Extract domain components from URL."""
        if not url:
            # Return empty result with all required fields
            return tldextract.ExtractResult(subdomain="", domain="", suffix="", registry_suffix="", is_private=False)
        try:
            # TLDExtract is callable directly in newer versions
            return self._extractor(url)
        except Exception:
            return tldextract.ExtractResult(subdomain="", domain="", suffix="", registry_suffix="", is_private=False)

    def _parse_datetime(self, dt_str: str) -> "datetime":
        """Parse ISO 8601 datetime string."""
        from datetime import datetime

        if not dt_str:
            return datetime.now()

        # Handle various ISO formats
        try:
            # Remove Z suffix and milliseconds
            clean_str = dt_str.replace("Z", "").replace("z", "")
            if "." in clean_str:
                # Remove milliseconds
                clean_str = clean_str.split(".")[0]
            return datetime.fromisoformat(clean_str)
        except ValueError:
            return datetime.now()

    def _parse_tags(self, tags_str: str) -> list[str]:
        """Parse comma-separated tags."""
        if not tags_str or tags_str == "null":
            return []
        return [t.strip() for t in tags_str.split(",") if t.strip()]

    def _parse_highlights(self, highlights_str: str) -> list[str]:
        """Parse highlights (stored as JSON-like or empty)."""
        if not highlights_str or highlights_str == "null":
            return []
        # Simple parsing - could be enhanced for full JSON parsing
        return [highlights_str] if highlights_str.strip() else []

    def get_stats(self) -> dict:
        """Get statistics about loaded bookmarks."""
        if self._df is None:
            return {"total": 0}

        stats = {
            "total": len(self._df),
            "folders": self._df.select(pl.col("folder").n_unique()).item(),
            "has_tags": self._df.filter(pl.col("tags").is_not_null() & (pl.col("tags") != "")).height,
            "has_excerpt": self._df.filter(pl.col("excerpt").is_not_null() & (pl.col("excerpt") != "")).height,
            "favorites": self._df.filter(pl.col("favorite") == True).height,
        }

        # Folder distribution
        folder_counts = self._df.group_by("folder").agg(pl.len().alias("count")).sort("count", descending=True)
        stats["folder_distribution"] = dict(folder_counts.iter_rows())

        return stats

    def filter_by_folder(self, folder: str) -> pl.DataFrame:
        """Filter bookmarks by folder."""
        if self._df is None:
            self._df = self.load()
        return self._df.filter(pl.col("folder") == folder)

    def filter_unprocessed(self) -> pl.DataFrame:
        """Filter to only unprocessed bookmarks."""
        if self._df is None:
            self._df = self.load()

        if self.cache is None:
            return self._df

        # Get unprocessed IDs from cache
        all_ids = self._df.select(pl.col("id")).to_list()
        unprocessed_ids = self.cache.get_unprocessed_ids(all_ids)

        return self._df.filter(pl.col("id").is_in(unprocessed_ids))

    def sample(self, n: int = 100) -> pl.DataFrame:
        """Get a random sample of bookmarks."""
        if self._df is None:
            self._df = self.load()
        return self._df.sample(n, seed=42)

    def export_sample(self, output_path: Path, n: int = 1000) -> None:
        """Export a sample for testing."""
        sample_df = self.sample(n)
        sample_df.write_csv(output_path)
        self.console.print(f"[green]Exported {n} sample bookmarks to {output_path}[/green]")

    def get_unique_domains(self, limit: int = 100) -> list[str]:
        """Get unique domains for analysis."""
        if self._df is None:
            self._df = self.load()

        # Extract domains from URLs
        domains_df = self._df.select(pl.col("url")).unique()
        domains = []
        for row in domains_df.iter_rows(named=True):
            url = row["url"]
            domain_info = self._extract_domain(url)
            full_domain = f"{domain_info.domain}.{domain_info.suffix}"
            if full_domain and full_domain not in domains:
                domains.append(full_domain)

        return domains[:limit]


def load_bookmarks_from_csv(
    csv_path: Path,
    batch_size: int = 1000,
    cache: Optional[CacheManager] = None,
    progress: Optional[ProgressTracker] = None,
) -> list[BookmarkBatch]:
    """Convenience function to load all bookmarks as batches."""
    loader = CSVLoader(csv_path, batch_size, cache)
    batches = list(loader.parse_bookmarks_batch())
    if progress:
        progress.print_info(f"Loaded {len(batches)} batches")
    return batches