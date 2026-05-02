"""Configuration management using Pydantic Settings."""

from pathlib import Path
from typing import Optional

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_prefix="BOOKMARK_ORG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Configuration
    raindrop_api_token: Optional[str] = None
    raindrop_api_base_url: str = "https://api.raindrop.io/rest/v1"
    raindrop_rate_limit: int = Field(default=120, description="Requests per minute")

    # Processing Configuration
    batch_size: int = Field(default=1000, description="Number of bookmarks per batch")
    max_concurrent_requests: int = Field(default=50, description="Max concurrent HTTP requests")
    request_timeout: int = Field(default=10, description="HTTP request timeout in seconds")
    request_retry_count: int = Field(default=3, description="Number of retries for failed requests")

    # Embedding Configuration
    embedding_model: str = Field(default="all-MiniLM-L6-v2", description="Sentence transformer model")
    embedding_batch_size: int = Field(default=64, description="Batch size for embedding")
    embedding_device: str = Field(default="cpu", description="Device for embedding (cpu/cuda)")

    # Classification Configuration
    num_clusters: int = Field(default=50, description="Number of clusters for initial grouping")
    min_confidence: float = Field(default=0.3, description="Minimum confidence for classification")
    zero_shot_model: str = Field(default="facebook/bart-large-mnli", description="Zero-shot model")

    # Tagging Configuration
    max_tags: int = Field(default=5, description="Maximum tags per bookmark")
    tag_blacklist: list[str] = Field(
        default_factory=lambda: ["ifttt", "feedly", "soundcloud", "overlookedtracks"],
        description="Tags to filter out",
    )

    # Cache Configuration
    cache_dir: Path = Field(default=Path("data/cache"), description="Cache directory")
    cache_enabled: bool = Field(default=True, description="Enable caching")
    cache_expire_days: int = Field(default=30, description="Cache expiration in days")

    # Output Configuration
    output_dir: Path = Field(default=Path("output"), description="Output directory")
    dry_run: bool = Field(default=False, description="Don't apply changes to API")
    verbose: bool = Field(default=True, description="Verbose output")

    # Collection Configuration
    preserve_existing_folders: bool = Field(default=False, description="Keep existing folder structure")
    target_collection_structure: str = Field(default="suggested", description="Collection structure to use")

    @field_validator("cache_dir", "output_dir", mode="before")
    @classmethod
    def ensure_path(cls, v: str | Path) -> Path:
        """Convert string to Path."""
        if isinstance(v, str):
            return Path(v)
        return v

    @field_validator("raindrop_api_token", mode="before")
    @classmethod
    def validate_token(cls, v: Optional[str]) -> Optional[str]:
        """Validate API token format."""
        if v is not None and len(v) < 10:
            raise ValueError("API token seems too short")
        return v


def get_settings(config_file: Optional[Path] = None) -> Settings:
    """Load settings from config file or environment."""
    if config_file and config_file.exists():
        with open(config_file, encoding="utf-8") as f:
            config_data = yaml.safe_load(f) or {}
        return Settings(**config_data)
    return Settings()


def save_settings_template(output_path: Path) -> None:
    """Save a template config file."""
    template = """# Rainsort Configuration
# Copy this file to config.yaml and customize

# API Configuration (required for sync)
raindrop_api_token: null  # Set via env var BOOKMARK_ORG_RAINDROP_API_TOKEN or here

# Processing Configuration
batch_size: 1000
max_concurrent_requests: 50
request_timeout: 10
request_retry_count: 3

# Embedding Configuration
embedding_model: "all-MiniLM-L6-v2"
embedding_batch_size: 64
embedding_device: "cpu"  # Change to "cuda" if GPU available

# Classification Configuration
num_clusters: 50
min_confidence: 0.3
zero_shot_model: "facebook/bart-large-mnli"

# Tagging Configuration
max_tags: 5
tag_blacklist:
  - "ifttt"
  - "feedly"
  - "soundcloud"
  - "overlookedtracks"

# Cache Configuration
cache_dir: "data/cache"
cache_enabled: true
cache_expire_days: 30

# Output Configuration
output_dir: "output"
dry_run: true  # Set to false to apply changes
verbose: true

# Collection Configuration
preserve_existing_folders: false
target_collection_structure: "suggested"
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(template, encoding="utf-8")