"""Collection data models using Pydantic."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class CollectionView(str, Enum):
    """Display view type for collections."""

    LIST = "list"
    SIMPLE = "simple"
    GRID = "grid"
    MASONRY = "masonry"


class Collection(BaseModel):
    """Collection model matching Raindrop.io structure."""

    id: int
    title: str
    parent_id: Optional[int] = None
    count: int = 0
    created: Optional[str] = None
    last_update: Optional[str] = None
    color: Optional[str] = None
    cover: Optional[list[str]] = Field(default_factory=list)
    view: CollectionView = CollectionView.LIST
    public: bool = False
    expanded: bool = False
    sort: int = 0

    # Derived fields
    path: str = ""  # Full path like "knowledge/programming/python"
    level: int = 0
    children: list["Collection"] = Field(default_factory=list)

    # For classification
    keywords: list[str] = Field(default_factory=list)
    embedding_centroid: Optional[list[float]] = None

    @property
    def is_root(self) -> bool:
        """Check if this is a root collection."""
        return self.parent_id is None

    @property
    def is_system(self) -> bool:
        """Check if this is a system collection."""
        return self.id in {-1, -99}

    @property
    def full_title(self) -> str:
        """Get full title with path."""
        if self.path:
            return f"{self.path}/{self.title}"
        return self.title

    def add_child(self, child: "Collection") -> None:
        """Add a child collection."""
        child.parent_id = self.id
        child.level = self.level + 1
        child.path = f"{self.path}/{self.title}" if self.path else self.title
        self.children.append(child)


class CollectionTree(BaseModel):
    """Tree structure of all collections."""

    collections: list[Collection] = Field(default_factory=list)
    root_collections: list[Collection] = Field(default_factory=list)

    def build_tree(self, raw_collections: list[Collection]) -> None:
        """Build tree structure from flat list."""
        # Create lookup by ID
        lookup: dict[int, Collection] = {}
        for c in raw_collections:
            lookup[c.id] = c

        # Build parent-child relationships
        self.root_collections = []
        for c in raw_collections:
            if c.parent_id is None:
                c.level = 0
                c.path = ""
                self.root_collections.append(c)
            elif c.parent_id in lookup:
                lookup[c.parent_id].add_child(c)

        self.collections = raw_collections

    def find_by_id(self, id: int) -> Optional[Collection]:
        """Find collection by ID."""
        for c in self.collections:
            if c.id == id:
                return c
        return None

    def find_by_path(self, path: str) -> Optional[Collection]:
        """Find collection by path."""
        for c in self.collections:
            if c.full_title == path:
                return c
        return None

    def find_by_title(self, title: str) -> list[Collection]:
        """Find collections matching title."""
        return [c for c in self.collections if c.title.lower() == title.lower()]

    def get_all_paths(self) -> list[str]:
        """Get all collection paths."""
        return [c.full_title for c in self.collections]

    def suggest_collection_for_keywords(self, keywords: list[str]) -> Optional[Collection]:
        """Find best matching collection for keywords."""
        best_match: Optional[Collection] = None
        best_score = 0

        for collection in self.collections:
            if not collection.keywords:
                continue
            # Simple keyword overlap scoring
            overlap = len(set(keywords) & set(collection.keywords))
            if overlap > best_score:
                best_score = overlap
                best_match = collection

        return best_match


@dataclass
class CollectionSuggestion:
    """Suggested collection for a bookmark."""

    collection_id: int
    collection_title: str
    confidence: float
    reasoning: str
    keywords_matched: list[str]


# Predefined collection structure suggestions
SUGGESTED_COLLECTIONS = {
    # Technology & Programming
    "programming": {
        "keywords": ["github", "code", "programming", "software", "api", "developer", "repo"],
        "children": {
            "languages": ["python", "rust", "go", "golang", "javascript", "typescript", "java", "kotlin"],
            "web-dev": ["react", "vue", "angular", "svelte", "nextjs", "nodejs", "frontend", "backend"],
            "tools": ["docker", "kubernetes", "git", "cli", "tool", "utility"],
        },
    },
    "ai-ml": {
        "keywords": ["machine learning", "ai", "neural", "model", "training", "llm", "gpt", "transformer"],
        "children": {
            "models": ["huggingface", "pytorch", "tensorflow", "onnx"],
            "nlp": ["nlp", "text", "language", "translation"],
            "vision": ["image", "vision", "cv", "computer vision"],
        },
    },
    "security": {
        "keywords": ["security", "hacking", "vulnerability", "pentest", "cybersecurity", "privacy", "encryption"],
        "children": {},
    },

    # Science & Research
    "research-papers": {
        "keywords": ["arxiv", "paper", "research", "study", "academic", "citation"],
        "children": {},
    },
    "mathematics": {
        "keywords": ["math", "algorithm", "computation", "statistics", "probability"],
        "children": {},
    },
    "science": {
        "keywords": ["physics", "biology", "chemistry", "science", "scientific"],
        "children": {},
    },

    # Media & Entertainment
    "music": {
        "keywords": ["soundcloud", "music", "audio", "podcast", "artist", "band", "song", "album"],
        "children": {
            "electronic": ["electronic", "techno", "house", "edm", "dubstep"],
            "hiphop": ["hiphop", "rap", "hip-hop"],
            "jazz": ["jazz", "soul", "rnb"],
            "rock": ["rock", "metal", "punk"],
        },
    },
    "videos": {
        "keywords": ["youtube", "video", "streaming", "tutorial", "watch"],
        "children": {},
    },

    # Finance & Business
    "trading": {
        "keywords": ["trading", "stock", "crypto", "investment", "finance", "tradingview", "ninjatrader"],
        "children": {},
    },
    "business": {
        "keywords": ["startup", "business", "entrepreneur", "company", "venture"],
        "children": {},
    },

    # Learning
    "courses": {
        "keywords": ["course", "tutorial", "learn", "education", "training", "class"],
        "children": {},
    },
    "documentation": {
        "keywords": ["docs", "documentation", "reference", "guide", "manual"],
        "children": {},
    },

    # Tools & Resources
    "tools": {
        "keywords": ["tool", "utility", "software", "app", "application"],
        "children": {},
    },
    "hardware": {
        "keywords": ["hardware", "device", "electronics", "iot", "raspberry", "arduino"],
        "children": {},
    },

    # Archive
    "social-media": {
        "keywords": ["twitter", "x.com", "reddit", "social", "mastodon", "threads"],
        "children": {},
    },
    "articles": {
        "keywords": ["article", "blog", "post", "news", "medium", "substack"],
        "children": {},
    },
    "reference": {
        "keywords": ["reference", "cheatsheet", "resource", "list", "awesome"],
        "children": {},
    },

    # Uncategorized
    "uncategorized": {
        "keywords": [],
        "children": {},
    },
    "broken-links": {
        "keywords": [],
        "children": {},
    },
}


def build_collection_tree_from_suggestions() -> CollectionTree:
    """Build a CollectionTree from SUGGESTED_COLLECTIONS."""
    collections = []
    id_counter = 1

    for parent_title, parent_data in SUGGESTED_COLLECTIONS.items():
        parent = Collection(
            id=id_counter,
            title=parent_title,
            keywords=parent_data["keywords"],
            level=0,
        )
        collections.append(parent)
        id_counter += 1

        for child_title, child_keywords in parent_data.get("children", {}).items():
            child = Collection(
                id=id_counter,
                title=child_title,
                keywords=child_keywords,
                parent_id=parent.id,
                level=1,
                path=parent_title,
            )
            parent.children.append(child)
            collections.append(child)
            id_counter += 1

    tree = CollectionTree()
    tree.collections = collections
    tree.root_collections = [c for c in collections if c.is_root]
    return tree