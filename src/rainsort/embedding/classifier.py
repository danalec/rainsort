"""Bookmark classifier using clustering and embedding similarity."""

from collections import Counter
from typing import Optional, TYPE_CHECKING

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from rich.console import Console

from rainsort.models.bookmark import Bookmark
from rainsort.models.collection import (
    Collection,
    CollectionTree,
    CollectionSuggestion,
    SUGGESTED_COLLECTIONS,
    build_collection_tree_from_suggestions,
)
from rainsort.utils.config import Settings
from rainsort.utils.progress import ProgressTracker

if TYPE_CHECKING:
    from rainsort.embedding.encoder import EmbeddingEncoder

# Default embedding dimension for all-MiniLM-L6-v2
DEFAULT_EMBEDDING_DIM = 384


class BookmarkClassifier:
    """Classify bookmarks into collections using embeddings and similarity."""

    def __init__(
        self,
        settings: Settings,
        progress: Optional[ProgressTracker] = None,
        encoder: Optional["EmbeddingEncoder"] = None,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    ):
        self.settings = settings
        self.progress = progress
        self.console = Console()
        self.encoder = encoder
        self._embedding_dim = embedding_dim
        self._collection_tree: Optional[CollectionTree] = None
        self._collection_embeddings: Optional[np.ndarray] = None
        self._collection_names: Optional[list[str]] = None

    def _compute_collection_embeddings(self) -> None:
        """Compute embedding centroids for each collection based on keywords."""
        if self.encoder is None:
            return
        
        if self._collection_embeddings is not None:
            return
        
        self._collection_names = list(SUGGESTED_COLLECTIONS.keys())
        
        # Create representative text for each collection from keywords
        collection_texts = []
        for name in self._collection_names:
            keywords = SUGGESTED_COLLECTIONS.get(name, {}).get("keywords", [])
            description = SUGGESTED_COLLECTIONS.get(name, {}).get("description", "")
            text = f"{name}: {description} {', '.join(keywords)}"
            collection_texts.append(text)
        
        # Compute embeddings for all collections using encode_texts
        self.console.print("[blue]Computing collection embeddings...[/blue]")
        self._collection_embeddings = self.encoder.encode_texts(collection_texts)
        
        # Normalize for cosine similarity
        norms = np.linalg.norm(self._collection_embeddings, axis=1, keepdims=True)
        self._collection_embeddings = self._collection_embeddings / np.maximum(norms, 1e-8)
        
        self.console.print(f"[dim]Computed embeddings for {len(self._collection_names)} collections[/dim]")

    def load_collection_tree(self) -> CollectionTree:
        """Load collection tree from suggestions."""
        if self._collection_tree is None:
            self._collection_tree = build_collection_tree_from_suggestions()
        return self._collection_tree

    def cluster_bookmarks(
        self,
        bookmarks: list[Bookmark],
        n_clusters: Optional[int] = None,
    ) -> np.ndarray:
        """Cluster bookmarks using K-means."""
        if self.progress:
            self.progress.add_task("clustering", len(bookmarks), "Clustering bookmarks...")

        # Filter bookmarks with embeddings first
        valid_bookmarks = [bm for bm in bookmarks if bm.has_embedding]

        # Check for empty case BEFORE stacking
        if len(valid_bookmarks) == 0:
            self.console.print("[red]No embeddings available for clustering[/red]")
            if self.progress:
                self.progress.complete_task("clustering")
            return np.array([])

        # Now safe to stack - we know there's at least one embedding
        embeddings = np.stack([bm.get_embedding_array() for bm in valid_bookmarks])

        # Determine optimal clusters if not specified
        n_clusters = n_clusters or self.settings.num_clusters
        n_clusters = min(n_clusters, len(embeddings))

        # Perform clustering
        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10,
        )
        labels = kmeans.fit_predict(embeddings)

        # Compute silhouette score for quality
        if len(embeddings) > n_clusters:
            score = silhouette_score(embeddings, labels)
            self.console.print(f"[dim]Clustering silhouette score: {score:.3f}[/dim]")

        # Assign cluster IDs to bookmarks
        for i, bookmark in enumerate(valid_bookmarks):
            bookmark.cluster_id = labels[i]

        if self.progress:
            self.progress.complete_task("clustering")

        return labels

    def classify_bookmarks(
        self,
        bookmarks: list[Bookmark],
    ) -> list[Bookmark]:
        """Classify all bookmarks into collections using embedding similarity."""
        if self.progress:
            self.progress.add_task("classification", len(bookmarks), "Classifying bookmarks...")

        # Compute collection embeddings if encoder available
        if self.encoder is not None:
            self._compute_collection_embeddings()

        # First, cluster bookmarks
        labels = self.cluster_bookmarks(bookmarks)

        # Group by cluster and compute cluster centroids
        cluster_groups: dict[int, list[Bookmark]] = {}
        cluster_centroids: dict[int, np.ndarray] = {}
        
        for bm in bookmarks:
            if bm.cluster_id is not None:
                if bm.cluster_id not in cluster_groups:
                    cluster_groups[bm.cluster_id] = []
                    cluster_centroids[bm.cluster_id] = np.zeros(self._embedding_dim)
                cluster_groups[bm.cluster_id].append(bm)
                if bm.has_embedding:
                    cluster_centroids[bm.cluster_id] += bm.get_embedding_array()

        # Normalize centroids
        for cluster_id in cluster_centroids:
            count = len([bm for bm in cluster_groups[cluster_id] if bm.has_embedding])
            if count > 0:
                cluster_centroids[cluster_id] /= count
                norm = np.linalg.norm(cluster_centroids[cluster_id])
                if norm > 0:
                    cluster_centroids[cluster_id] /= norm

        # Classify each cluster using embedding similarity
        cluster_suggestions: dict[int, CollectionSuggestion] = {}
        tree = self.load_collection_tree()

        if self._collection_embeddings is not None:
            self.console.print(f"[blue]Classifying {len(cluster_groups)} clusters using similarity...[/blue]")
            
            for cluster_id, centroid in cluster_centroids.items():
                # Compute cosine similarity with all collections
                similarities = np.dot(self._collection_embeddings, centroid)
                
                best_idx = np.argmax(similarities)
                best_collection = self._collection_names[best_idx]
                confidence = similarities[best_idx]
                
                collections = tree.find_by_title(best_collection)
                collection_id = collections[0].id if collections else -1
                
                cluster_bookmarks = cluster_groups[cluster_id]
                sample_text = " ".join([bm.title for bm in cluster_bookmarks[:10] if bm.title])
                keywords = SUGGESTED_COLLECTIONS.get(best_collection, {}).get("keywords", [])
                matched = [kw for kw in keywords if kw.lower() in sample_text.lower()]
                
                cluster_suggestions[cluster_id] = CollectionSuggestion(
                    collection_id=collection_id,
                    collection_title=best_collection,
                    confidence=float(confidence),
                    reasoning=f"Embedding similarity: {confidence:.2f}",
                    keywords_matched=matched,
                )
        else:
            for cluster_id in cluster_groups:
                cluster_suggestions[cluster_id] = CollectionSuggestion(
                    collection_id=-1,
                    collection_title="uncategorized",
                    confidence=0.0,
                    reasoning="No encoder available",
                    keywords_matched=[],
                )

        # Apply suggestions to all bookmarks
        for cluster_id, suggestion in cluster_suggestions.items():
            for bm in cluster_groups[cluster_id]:
                bm.suggested_collection = suggestion.collection_title
                bm.suggested_collection_id = suggestion.collection_id
                bm.confidence = suggestion.confidence

        if self.progress:
            classified_count = len([bm for bm in bookmarks if bm.is_classified])
            self.progress.update_stats(classified=classified_count)
            self.progress.complete_task("classification")

        return bookmarks

    def classify_single(
        self,
        bookmark: Bookmark,
    ) -> CollectionSuggestion:
        """Classify a single bookmark using similarity."""
        if not bookmark.has_embedding or self._collection_embeddings is None:
            return CollectionSuggestion(
                collection_id=-1,
                collection_title="uncategorized",
                confidence=0.0,
                reasoning="No embedding available",
                keywords_matched=[],
            )

        # Compute similarity
        embedding = bookmark.get_embedding_array()
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding /= norm
        
        similarities = np.dot(self._collection_embeddings, embedding)
        best_idx = np.argmax(similarities)
        best_collection = self._collection_names[best_idx]
        confidence = similarities[best_idx]

        tree = self.load_collection_tree()
        collections = tree.find_by_title(best_collection)
        collection_id = collections[0].id if collections else -1

        keywords = SUGGESTED_COLLECTIONS.get(best_collection, {}).get("keywords", [])
        text = bookmark.get_text_for_embedding()
        matched = [kw for kw in keywords if kw.lower() in text.lower()]

        return CollectionSuggestion(
            collection_id=collection_id,
            collection_title=best_collection,
            confidence=float(confidence),
            reasoning=f"Embedding similarity: {confidence:.2f}",
            keywords_matched=matched,
        )

    def get_classification_stats(
        self,
        bookmarks: list[Bookmark],
    ) -> dict:
        """Get statistics about classification."""
        classified = [bm for bm in bookmarks if bm.is_classified]
        unclassified = [bm for bm in bookmarks if not bm.is_classified]

        collection_counts = Counter(bm.suggested_collection for bm in classified)

        return {
            "total": len(bookmarks),
            "classified": len(classified),
            "unclassified": len(unclassified),
            "avg_confidence": np.mean([bm.confidence for bm in classified]) if classified else 0,
            "collection_distribution": dict(collection_counts),
            "clusters_used": len(set(bm.cluster_id for bm in bookmarks if bm.cluster_id is not None)),
        }

    def refine_classification(
        self,
        bookmarks: list[Bookmark],
        min_confidence: float = 0.3,
    ) -> list[Bookmark]:
        """Refine classification by moving low-confidence items to uncategorized."""
        for bm in bookmarks:
            if bm.confidence < min_confidence:
                bm.suggested_collection = "uncategorized"
                bm.suggested_collection_id = -1
        return bookmarks

    def print_classification_summary(
        self,
        bookmarks: list[Bookmark],
    ) -> None:
        """Print classification summary."""
        stats = self.get_classification_stats(bookmarks)

        from rich.table import Table
        table = Table(title="Classification Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Total Bookmarks", str(stats["total"]))
        table.add_row("Classified", str(stats["classified"]))
        table.add_row("Unclassified", str(stats["unclassified"]))
        table.add_row("Avg Confidence", f"{stats['avg_confidence']:.2f}")
        table.add_row("Clusters Used", str(stats["clusters_used"]))

        self.console.print(table)

        dist_table = Table(title="Collection Distribution")
        dist_table.add_column("Collection", style="cyan")
        dist_table.add_column("Count", style="green")

        for collection, count in sorted(
            stats["collection_distribution"].items(),
            key=lambda x: x[1],
            reverse=True,
        ):
            dist_table.add_row(collection, str(count))

        self.console.print(dist_table)


def classify_bookmarks_batch(
    bookmarks: list[Bookmark],
    settings: Settings,
    progress: Optional[ProgressTracker] = None,
    encoder: Optional["EmbeddingEncoder"] = None,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
) -> list[Bookmark]:
    """Convenience function to classify bookmarks."""
    classifier = BookmarkClassifier(settings, progress, encoder, embedding_dim)
    classified = classifier.classify_bookmarks(bookmarks)
    return classifier.refine_classification(classified, settings.min_confidence)