from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# Questions whose best chunk has a lower cosine similarity than this are refused
# before the model is called. The value was picked by looking at
# eval/questions.jsonl with bge-small-en-v1.5 (see the README's evaluation section);
# cosine scales differ between embedding models, so it only applies to that model.
DEFAULT_MIN_SIMILARITY = 0.65


def default_min_similarity(embed_model: str) -> float:
    """The gate threshold for an embedding model, or 0 (off) if it hasn't been tuned."""
    return DEFAULT_MIN_SIMILARITY if embed_model == DEFAULT_EMBED_MODEL else 0.0


@dataclass(frozen=True)
class Settings:
    index_dir: Path = Path(".docqa_index")
    embed_model: str = DEFAULT_EMBED_MODEL
    embed_cache_dir: str | None = None
    rerank_model: str = DEFAULT_RERANK_MODEL
    docs_root: Path = Path(".")
    chunk_size: int = 800
    chunk_overlap: int = 150
    min_similarity: float = 0.0

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        embed_model = os.getenv("DOCQA_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        min_similarity = os.getenv("DOCQA_MIN_SIMILARITY")
        return cls(
            index_dir=Path(os.getenv("DOCQA_INDEX_DIR", ".docqa_index")),
            embed_model=embed_model,
            embed_cache_dir=os.getenv("FASTEMBED_CACHE_PATH") or None,
            rerank_model=os.getenv("DOCQA_RERANK_MODEL", DEFAULT_RERANK_MODEL),
            docs_root=Path(os.getenv("DOCQA_DOCS_ROOT", ".")),
            min_similarity=(
                float(min_similarity) if min_similarity else default_min_similarity(embed_model)
            ),
        )
