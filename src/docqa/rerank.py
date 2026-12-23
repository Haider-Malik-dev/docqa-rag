from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker(Protocol):
    model_name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class FastEmbedReranker:
    """Cross-encoder relevance scores via fastembed's ONNX `TextCrossEncoder`.

    A cross-encoder reads the query and a passage together through one transformer
    instead of comparing two separately computed vectors. That is usually more
    accurate and much slower than a dot product, so it only rescores a short
    candidate list. Scores are unbounded logits: higher means more relevant.

    Like the embedder, the model is loaded on first use. The first call downloads
    it (about 90 MB for ms-marco-MiniLM-L-6-v2) into fastembed's cache.
    """

    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 32):
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._model: TextCrossEncoder | None = None

    def _get_model(self) -> TextCrossEncoder:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name, cache_dir=self._cache_dir)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._get_model().rerank(query, list(texts), batch_size=self._batch_size)
        return [float(s) for s in scores]
