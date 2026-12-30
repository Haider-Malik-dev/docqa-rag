"""HTTP API. Run with: uvicorn docqa.api:create_app --factory"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from docqa import __version__
from docqa.config import Settings
from docqa.embeddings import Embedder, FastEmbedEmbedder
from docqa.index import DocumentIndex, IndexDamagedError, IndexMismatchError, index_directory
from docqa.llm import LLM, LLMError
from docqa.models import Answer, RetrievalMode
from docqa.qa import answer_question
from docqa.rerank import FastEmbedReranker, Reranker

log = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    path: str = Field(description="Folder to index, relative to DOCQA_DOCS_ROOT.")


class IngestResponse(BaseModel):
    files: int
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "hybrid"


@dataclass
class _State:
    settings: Settings
    embedder: Embedder
    reranker: Reranker
    llm: LLM | None
    index: DocumentIndex | None = None
    ingest_lock: Lock = field(default_factory=Lock)

    def get_llm(self) -> LLM:
        # Created on first use so the API can start (and /health works)
        # without credentials.
        if self.llm is None:
            self.llm = LLM()
        return self.llm


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    reranker: Reranker | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    embedder = embedder or FastEmbedEmbedder(settings.embed_model, settings.embed_cache_dir)
    # Loaded on the first "rerank" request, not at startup.
    reranker = reranker or FastEmbedReranker(settings.rerank_model, settings.embed_cache_dir)
    state = _State(settings=settings, embedder=embedder, reranker=reranker, llm=llm)
    state.index = _try_load_index(settings.index_dir, embedder, reranker)

    app = FastAPI(title="docqa", version=__version__)

    # Plain `def` endpoints: FastAPI runs them in a thread pool, which is what we
    # want for blocking work like embedding and the synchronous Anthropic client.
    @app.get("/health")
    def health() -> dict[str, object]:
        index = state.index
        return {
            "status": "ok",
            "index_loaded": index is not None,
            "chunks": len(index) if index else 0,
            "sources": index.sources if index else [],
        }

    @app.post("/ingest")
    def ingest(request: IngestRequest) -> IngestResponse:
        folder = _resolve_inside(settings.docs_root, request.path)
        with state.ingest_lock:
            index = index_directory(
                folder,
                state.embedder,
                settings.chunk_size,
                settings.chunk_overlap,
                reranker=state.reranker,
                previous=state.index,
            )
            if len(index) == 0:
                raise HTTPException(422, "No .pdf, .docx, .md or .txt files with text found there.")
            index.save(settings.index_dir)
            # Swapping the reference is atomic, so in-flight /ask requests keep
            # using the old index until they finish.
            state.index = index
        return IngestResponse(files=len(index.sources), chunks=len(index))

    @app.post("/ask")
    def ask(request: AskRequest) -> Answer:
        index = state.index
        if index is None:
            raise HTTPException(503, "No index loaded. POST /ingest first.")
        try:
            return answer_question(
                request.question,
                index,
                state.get_llm(),
                k=request.k,
                mode=request.mode,
                min_similarity=settings.min_similarity,
            )
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from exc

    return app


def _try_load_index(
    directory: Path, embedder: Embedder, reranker: Reranker
) -> DocumentIndex | None:
    try:
        return DocumentIndex.load(directory, embedder, reranker)
    except FileNotFoundError:
        return None
    except (IndexDamagedError, IndexMismatchError) as exc:
        log.warning("Ignoring existing index: %s", exc)
        return None


def _resolve_inside(root: Path, relative: str) -> Path:
    # The API reads from the server's disk, so refuse anything outside the
    # configured root (`../..`, absolute paths, symlinks pointing elsewhere).
    root = root.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise HTTPException(400, "Path must be inside DOCQA_DOCS_ROOT.")
    if not target.is_dir():
        raise HTTPException(404, f"Folder not found: {relative}")
    return target
