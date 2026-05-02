"""Bookmark data models using Pydantic."""

from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator


class BookmarkStatus(str, Enum):
    """Status of bookmark URL."""

    VALID = "valid"
    BROKEN = "broken"
    UNKNOWN = "unknown"
    PENDING = "pending"


class BookmarkMetadata(BaseModel):
    """Metadata extracted from URL content."""

    status: BookmarkStatus = BookmarkStatus.PENDING
    title: Optional[str] = None
    description: Optional[str] = None
    author: Optional[str] = None
    categories: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    language: Optional[str] = None
    extracted_at: Optional[datetime] = None
    error: Optional[str] = None


class Bookmark(BaseModel):
    """Complete bookmark model with all fields."""

    # Core fields from CSV
    id: int
    title: str
    url: str
    folder: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    created: datetime
    note: Optional[str] = None
    excerpt: Optional[str] = None
    cover: Optional[str] = None
    highlights: list[str] = Field(default_factory=list)
    favorite: bool = False

    # Derived/processed fields
    domain: Optional[str] = None
    subdomain: Optional[str] = None
    suffix: Optional[str] = None

    # Processing results
    metadata: Optional[BookmarkMetadata] = None
    content_embedding: Optional[list[float]] = None
    cluster_id: Optional[int] = None

    # Suggestions
    suggested_collection: Optional[str] = None
    suggested_collection_id: Optional[int] = None
    suggested_tags: list[str] = Field(default_factory=list)
    confidence: float = 0.0

    # Status flags
    is_broken: bool = False
    is_processed: bool = False
    needs_sync: bool = False

    @field_validator("tags", mode="before")
    @classmethod
    def parse_tags(cls, v: str | list[str] | None) -> list[str]:
        """Parse tags from CSV format (comma-separated string) or list."""
        if v is None:
            return []
        if isinstance(v, list):
            return [t.strip() for t in v if t.strip()]
        if isinstance(v, str):
            if not v.strip():
                return []
            # Handle comma-separated tags
            return [t.strip() for t in v.split(",") if t.strip()]
        return []

    @field_validator("created", mode="before")
    @classmethod
    def parse_created(cls, v: str | datetime) -> datetime:
        """Parse ISO 8601 datetime string with robust handling."""
        if isinstance(v, datetime):
            return v
        if isinstance(v, str):
            try:
                # Normalize: replace Z suffix with +00:00
                v_clean = v.rstrip("Z")
                if v_clean.endswith("+00:00"):
                    v_clean = v_clean[:-6]

                # Handle milliseconds: truncate to microseconds (6 digits)
                if "." in v_clean:
                    base, frac_and_tz = v_clean.split(".", 1)
                    # Extract timezone if present
                    tz = ""
                    for sep in ["+", "-"]:
                        if sep in frac_and_tz and frac_and_tz.count(sep) > 0:
                            idx = frac_and_tz.rfind(sep)
                            tz = frac_and_tz[idx:]
                            frac_and_tz = frac_and_tz[:idx]
                            break
                    # Truncate fractional seconds to 6 digits
                    frac = frac_and_tz[:6]
                    v_clean = f"{base}.{frac}{tz}"

                return datetime.fromisoformat(v_clean)
            except ValueError:
                # Last resort: try basic ISO format without milliseconds
                try:
                    return datetime.fromisoformat(v.split(".")[0].replace("Z", ""))
                except ValueError:
                    return datetime.now()
        return datetime.now()

    @field_validator("folder", mode="before")
    @classmethod
    def clean_folder(cls, v: str | None) -> Optional[str]:
        """Clean folder path."""
        if v is None or not v.strip():
            return None
        return v.strip()

    def get_text_for_embedding(self) -> str:
        """Create text representation for embedding."""
        parts = []

        # Title is most important
        if self.title:
            parts.append(self.title)

        # Excerpt provides context
        if self.excerpt:
            parts.append(self.excerpt[:500])

        # Note if available
        if self.note:
            parts.append(self.note[:200])

        # Domain context
        if self.domain:
            parts.append(f"domain:{self.domain}")

        # Existing tags
        if self.tags:
            parts.append(f"tags:{','.join(self.tags[:5])}")

        return " | ".join(parts)

    def get_embedding_array(self) -> Optional[np.ndarray]:
        """Get embedding as numpy array."""
        if self.content_embedding is None:
            return None
        return np.array(self.content_embedding, dtype=np.float32)

    def set_embedding(self, embedding: np.ndarray) -> None:
        """Set embedding from numpy array."""
        self.content_embedding = embedding.tolist()

    @property
    def has_metadata(self) -> bool:
        """Check if metadata has been extracted."""
        return self.metadata is not None and self.metadata.status != BookmarkStatus.PENDING

    @property
    def has_embedding(self) -> bool:
        """Check if embedding has been generated."""
        return self.content_embedding is not None

    @property
    def is_classified(self) -> bool:
        """Check if bookmark has been classified."""
        return self.suggested_collection is not None and self.confidence > 0

    @property
    def domain_full(self) -> Optional[str]:
        """Get full domain (subdomain + domain + suffix)."""
        if self.domain is None:
            return None
        parts = [self.subdomain, self.domain, self.suffix]
        return ".".join(p for p in parts if p)

    def has_actual_changes(self) -> bool:
        """Check if bookmark has actual changes to sync (suggested differs from current)."""
        # Check collection change
        if self.suggested_collection is not None:
            # Normalize folder name for comparison
            current_folder = (self.folder or "").strip().lower()
            suggested = self.suggested_collection.strip().lower()
            if current_folder != suggested:
                return True

        # Check tag changes (only if suggested_tags is not empty)
        if self.suggested_tags:
            current_tags = set(t.strip().lower() for t in self.tags if t.strip())
            suggested_tags = set(t.strip().lower() for t in self.suggested_tags if t.strip())
            # Only consider it a change if suggested tags are different from current
            if suggested_tags != current_tags:
                return True

        # Check broken status (only if newly detected as broken)
        if self.is_broken:
            return True

        return False


class BookmarkBatch(BaseModel):
    """Batch of bookmarks for processing."""

    bookmarks: list[Bookmark]
    batch_id: int
    total_count: int
    processed_count: int = 0

    @property
    def embeddings_array(self) -> Optional[np.ndarray]:
        """Get all embeddings as numpy array."""
        embeddings = [b.get_embedding_array() for b in self.bookmarks if b.has_embedding]
        if not embeddings:
            return None
        return np.stack(embeddings)

    def get_unprocessed(self) -> list[Bookmark]:
        """Get bookmarks that haven't been processed."""
        return [b for b in self.bookmarks if not b.is_processed]

    def get_broken(self) -> list[Bookmark]:
        """Get bookmarks with broken URLs."""
        return [b for b in self.bookmarks if b.is_broken]

    def get_needs_sync(self) -> list[Bookmark]:
        """Get bookmarks that need API sync."""
        return [b for b in self.bookmarks if b.needs_sync]