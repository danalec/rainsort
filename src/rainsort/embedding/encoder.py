"""Embedding encoder using SentenceTransformer."""

from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from rich.console import Console

from rainsort.models.bookmark import Bookmark
from rainsort.utils.config import Settings
from rainsort.utils.progress import ProgressTracker


class EmbeddingEncoder:
    """Encode bookmarks into semantic embeddings."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 64,
        progress: Optional[ProgressTracker] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.progress = progress
        self.console = Console()
        self._model: Optional[SentenceTransformer] = None

    def load_model(self) -> SentenceTransformer:
        """Load the sentence transformer model."""
        if self._model is None:
            self.console.print(f"[blue]Loading embedding model:[/blue] {self.model_name}")
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            self.console.print(f"[green]Model loaded successfully[/green]")
            # Print model info
            self.console.print(f"[dim]Embedding dimension: {self._model.get_sentence_embedding_dimension()}[/dim]")
        return self._model

    def encode_bookmarks(
        self,
        bookmarks: list[Bookmark],
        show_progress: bool = True,
    ) -> np.ndarray:
        """Encode all bookmarks into embeddings."""
        model = self.load_model()

        # Create text representations
        texts = [bm.get_text_for_embedding() for bm in bookmarks]

        if self.progress:
            self.progress.add_task("embedding", len(texts), "Generating embeddings...")

        # Encode in batches
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        if self.progress:
            self.progress.complete_task("embedding")

        return embeddings

    def encode_batch(self, bookmarks: list[Bookmark]) -> np.ndarray:
        """Encode a batch of bookmarks."""
        model = self.load_model()
        texts = [bm.get_text_for_embedding() for bm in bookmarks]
        return model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def encode_single(self, bookmark: Bookmark) -> np.ndarray:
        """Encode a single bookmark."""
        model = self.load_model()
        text = bookmark.get_text_for_embedding()
        return model.encode(text, normalize_embeddings=True, convert_to_numpy=True)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode raw texts."""
        model = self.load_model()
        return model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def apply_embeddings_to_bookmarks(
        self,
        bookmarks: list[Bookmark],
        embeddings: np.ndarray,
    ) -> list[Bookmark]:
        """Apply embeddings to bookmarks."""
        for i, bookmark in enumerate(bookmarks):
            if i < len(embeddings):
                bookmark.set_embedding(embeddings[i])
        return bookmarks

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """Compute cosine similarity between embeddings."""
        # Already normalized, dot product = cosine similarity
        return float(np.dot(embedding1, embedding2))

    def find_similar_bookmarks(
        self,
        target: Bookmark,
        candidates: list[Bookmark],
        top_k: int = 10,
    ) -> list[tuple[Bookmark, float]]:
        """Find most similar bookmarks to target."""
        if not target.has_embedding:
            return []

        target_embedding = target.get_embedding_array()

        similarities = []
        for candidate in candidates:
            if candidate.has_embedding and candidate.id != target.id:
                sim = self.compute_similarity(target_embedding, candidate.get_embedding_array())
                similarities.append((candidate, sim))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    def get_collection_centroids(
        self,
        bookmarks_by_collection: dict[str, list[Bookmark]],
    ) -> dict[str, np.ndarray]:
        """Compute centroid embeddings for each collection."""
        centroids = {}
        for collection_name, bookmarks in bookmarks_by_collection.items():
            embeddings = [bm.get_embedding_array() for bm in bookmarks if bm.has_embedding]
            if embeddings:
                centroid = np.mean(embeddings, axis=0)
                # Normalize centroid
                centroid = centroid / np.linalg.norm(centroid)
                centroids[collection_name] = centroid
        return centroids

    def save_embeddings(
        self,
        bookmarks: list[Bookmark],
        output_path: Path,
    ) -> None:
        """Save embeddings to file."""
        embeddings = np.stack([bm.get_embedding_array() for bm in bookmarks if bm.has_embedding])
        ids = [bm.id for bm in bookmarks if bm.has_embedding]
        np.savez(output_path, embeddings=embeddings, ids=ids)
        self.console.print(f"[green]Saved {len(ids)} embeddings to {output_path}[/green]")

    def load_embeddings(
        self,
        output_path: Path,
    ) -> dict[int, np.ndarray]:
        """Load embeddings from file."""
        data = np.load(output_path)
        ids = data["ids"]
        embeddings = data["embeddings"]
        return {int(id): embeddings[i] for i, id in enumerate(ids)}

    def get_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        model = self.load_model()
        return model.get_sentence_embedding_dimension()


def encode_bookmarks_batch(
    bookmarks: list[Bookmark],
    settings: Settings,
    progress: Optional[ProgressTracker] = None,
) -> tuple[list[Bookmark], EmbeddingEncoder]:
    """Convenience function to encode bookmarks. Returns (bookmarks, encoder)."""
    encoder = EmbeddingEncoder(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        progress=progress,
    )

    embeddings = encoder.encode_bookmarks(bookmarks)
    bookmarks = encoder.apply_embeddings_to_bookmarks(bookmarks, embeddings)
    return bookmarks, encoder