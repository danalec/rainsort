"""Cache management for incremental processing."""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from rainsort.models.bookmark import Bookmark, BookmarkMetadata, BookmarkStatus


class CacheManager:
    """SQLite-based cache for bookmark processing state."""

    def __init__(self, cache_dir: Path, expire_days: int = 30):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = cache_dir / "bookmark_cache.db"
        self.expire_days = expire_days
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite database with WAL mode for better concurrency."""
        with sqlite3.connect(self.db_path) as conn:
            # Enable WAL mode for better concurrent access
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")  # 5 second timeout for locked DB

            conn.executescript("""
                CREATE TABLE IF NOT EXISTS bookmarks (
                    id INTEGER PRIMARY KEY,
                    url TEXT UNIQUE NOT NULL,
                    data TEXT NOT NULL,
                    metadata TEXT,
                    embedding_hash TEXT,
                    processed_at TEXT,
                    synced_at TEXT
                );

                CREATE TABLE IF NOT EXISTS metadata_cache (
                    url TEXT PRIMARY KEY,
                    metadata TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_bookmarks_processed
                    ON bookmarks(processed_at);

                CREATE INDEX IF NOT EXISTS idx_metadata_fetched
                    ON metadata_cache(fetched_at);
            """)

    def save_bookmark(self, bookmark: Bookmark) -> None:
        """Save bookmark state to cache."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO bookmarks
                (id, url, data, metadata, embedding_hash, processed_at, synced_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bookmark.id,
                    bookmark.url,
                    bookmark.model_dump_json(),
                    bookmark.metadata.model_dump_json() if bookmark.metadata else None,
                    self._hash_embedding(bookmark.content_embedding),
                    datetime.now().isoformat() if bookmark.is_processed else None,
                    datetime.now().isoformat() if bookmark.needs_sync else None,
                ),
            )

    def load_bookmark(self, bookmark_id: int) -> Optional[Bookmark]:
        """Load bookmark from cache."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT data FROM bookmarks WHERE id = ?", (bookmark_id,)
            ).fetchone()
            if row:
                return Bookmark.model_validate_json(row[0])
        return None

    def load_by_url(self, url: str) -> Optional[Bookmark]:
        """Load bookmark by URL."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT data FROM bookmarks WHERE url = ?", (url,)
            ).fetchone()
            if row:
                return Bookmark.model_validate_json(row[0])
        return None

    def save_metadata(self, url: str, metadata: BookmarkMetadata) -> None:
        """Save URL metadata to cache."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO metadata_cache
                (url, metadata, fetched_at)
                VALUES (?, ?, ?)
                """,
                (url, metadata.model_dump_json(), datetime.now().isoformat()),
            )

    def load_metadata(self, url: str) -> Optional[BookmarkMetadata]:
        """Load cached metadata for URL."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT metadata, fetched_at FROM metadata_cache WHERE url = ?",
                (url,),
            ).fetchone()
            if row:
                metadata_json, fetched_at = row
                # Check expiration
                fetched_time = datetime.fromisoformat(fetched_at)
                if datetime.now() - fetched_time > timedelta(days=self.expire_days):
                    return None  # Expired
                return BookmarkMetadata.model_validate_json(metadata_json)
        return None

    def is_processed(self, bookmark_id: int) -> bool:
        """Check if bookmark has been processed."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT processed_at FROM bookmarks WHERE id = ?",
                (bookmark_id,),
            ).fetchone()
            return row is not None and row[0] is not None

    def is_synced(self, bookmark_id: int) -> bool:
        """Check if bookmark has been synced to API."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT synced_at FROM bookmarks WHERE id = ?",
                (bookmark_id,),
            ).fetchone()
            return row is not None and row[0] is not None

    def get_stats(self) -> dict:
        """Get cache statistics."""
        with sqlite3.connect(self.db_path) as conn:
            total_bookmarks = conn.execute("SELECT COUNT(*) FROM bookmarks").fetchone()[0]
            processed = conn.execute(
                "SELECT COUNT(*) FROM bookmarks WHERE processed_at IS NOT NULL"
            ).fetchone()[0]
            synced = conn.execute(
                "SELECT COUNT(*) FROM bookmarks WHERE synced_at IS NOT NULL"
            ).fetchone()[0]
            metadata_cached = conn.execute("SELECT COUNT(*) FROM metadata_cache").fetchone()[0]

        return {
            "total_bookmarks_cached": total_bookmarks,
            "processed": processed,
            "synced": synced,
            "metadata_cached": metadata_cached,
        }

    def clear_expired(self) -> int:
        """Clear expired metadata entries."""
        cutoff = datetime.now() - timedelta(days=self.expire_days)
        with sqlite3.connect(self.db_path) as conn:
            deleted = conn.execute(
                "DELETE FROM metadata_cache WHERE fetched_at < ?",
                (cutoff.isoformat(),),
            ).rowcount
        return deleted

    def clear_all(self) -> None:
        """Clear all cache data."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM bookmarks")
            conn.execute("DELETE FROM metadata_cache")

    def _hash_embedding(self, embedding: Optional[list[float]]) -> Optional[str]:
        """Create hash of embedding for comparison."""
        if embedding is None:
            return None
        # Simple hash based on first few values and length
        return f"{len(embedding)}:{embedding[0] if embedding else 0:.4f}"

    def save_batch(self, bookmarks: list[Bookmark]) -> None:
        """Save multiple bookmarks at once using batch insert."""
        if not bookmarks:
            return

        now = datetime.now().isoformat()
        rows = [
            (
                bookmark.id,
                bookmark.url,
                bookmark.model_dump_json(),
                bookmark.metadata.model_dump_json() if bookmark.metadata else None,
                self._hash_embedding(bookmark.content_embedding),
                now if bookmark.is_processed else None,
                now if bookmark.needs_sync else None,
            )
            for bookmark in bookmarks
        ]

        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO bookmarks
                (id, url, data, metadata, embedding_hash, processed_at, synced_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get_unprocessed_ids(self, all_ids: list[int]) -> list[int]:
        """Filter out already processed IDs."""
        with sqlite3.connect(self.db_path) as conn:
            processed_ids = set(
                row[0]
                for row in conn.execute(
                    "SELECT id FROM bookmarks WHERE processed_at IS NOT NULL"
                )
            )
        return [id for id in all_ids if id not in processed_ids]

    def export_progress_report(self, output_path: Path) -> None:
        """Export progress report as JSON."""
        stats = self.get_stats()
        report = {
            "generated_at": datetime.now().isoformat(),
            "cache_stats": stats,
            "cache_dir": str(self.cache_dir),
            "expire_days": self.expire_days,
        }
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")