"""Embedding module for encoding and classification."""

from .encoder import EmbeddingEncoder
from .classifier import BookmarkClassifier

__all__ = ["EmbeddingEncoder", "BookmarkClassifier"]