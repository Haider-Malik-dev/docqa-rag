from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class Settings:
    index_dir: Path = Path(".docqa_index")
    embed_model: str = DEFAULT_EMBED_MODEL
    embed_cache_dir: str | None = None
    docs_root: Path = Path(".")
    chunk_size: int = 800
    chunk_overlap: int = 150

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        return cls(
            index_dir=Path(os.getenv("DOCQA_INDEX_DIR", ".docqa_index")),
            embed_model=os.getenv("DOCQA_EMBED_MODEL", DEFAULT_EMBED_MODEL),
            embed_cache_dir=os.getenv("FASTEMBED_CACHE_PATH") or None,
            docs_root=Path(os.getenv("DOCQA_DOCS_ROOT", ".")),
        )
