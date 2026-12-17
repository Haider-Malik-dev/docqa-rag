from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from fastembed import TextEmbedding


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed.

    The model is loaded on first use, not at construction, so commands that
    never embed anything (like `/health`) don't pay for it. The first call
    downloads the model files (about 67 MB for bge-small) into fastembed's cache.
    """

    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 32):
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name, cache_dir=self._cache_dir)
        return self._model

    # passage_embed / query_embed let models that encode queries and documents
    # differently do so. For bge-small-en-v1.5 fastembed treats them the same.
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._get_model().passage_embed(list(texts), batch_size=self._batch_size)
        return np.asarray(list(vectors), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vectors = self._get_model().query_embed(text)
        return np.asarray(next(iter(vectors)), dtype=np.float32)
