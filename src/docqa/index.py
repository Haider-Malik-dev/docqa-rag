from __future__ import annotations

import contextlib
import json
import os
import re
import time
import unicodedata
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from docqa.chunking import chunk_pages
from docqa.embeddings import Embedder
from docqa.loaders import load_directory
from docqa.models import Chunk, RetrievalMode, SearchResult
from docqa.rerank import Reranker

CHUNKS_FILE = "chunks.json"
# Indexes saved before vectors files had an id in their name use plain vectors.npy.
OLD_VECTORS_FILE = "vectors.npy"
_INDEX_FILE = re.compile(r"vectors(-[0-9a-f]{8})?\.npy|chunks-[0-9a-f]{8}\.tmp")
# A file this old that chunks.json doesn't name was left by an ingest that was stopped.
LEFTOVER_SECONDS = 3600

# 60 is the constant from the original RRF paper (Cormack et al., 2009); it damps
# the advantage of rank 1 over rank 2 so neither retriever dominates.
RRF_K = 60
HYBRID_CANDIDATES = 50
MIN_IDF = 0.01
# The cross-encoder rescores this many hybrid results. Every eval question already
# has its answer file in the hybrid top 5, so 20 leaves room without making each
# query score dozens of passages on a CPU.
RERANK_CANDIDATES = 20

# Runs of letters and digits in any script. The vowel signs of Hindi, Bengali, Thai and
# other scripts are marks, which \w leaves out, so they are listed: a word goes on after one.
_MARKS = "".join(c for c in map(chr, range(0x300, 0x2000)) if unicodedata.category(c)[0] == "M")
_TOKEN = re.compile(rf"[^\W_]+(?:[{_MARKS}]+[^\W_]*)*")
# Arabic and Urdu short vowels and the stretching bar: optional, and left out of most text.
_OPTIONAL = dict.fromkeys([*range(0x64B, 0x653), 0x670, 0x640])
# Invisible characters inside a word: where it may be broken, and how its letters join.
_OPTIONAL |= dict.fromkeys([0xAD, 0x200C, 0x200D, 0x2060, 0xFEFF])
# A word cut in two at the end of a line, as in most PDFs with narrow columns.
_HYPHENATED = re.compile(r"([^\W\d_]+)[-\u2010]\s+([^\W\d_]+)")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it me my of on "
    "or should that the this to was what when where which who why will with you your".split()
)


class IndexMismatchError(RuntimeError):
    pass


class IndexDamagedError(RuntimeError):
    pass


def tokenize(text: str) -> list[str]:
    # NFKC gives a word the same characters however it was stored: PDFs often hold "office"
    # with a single "ffi" ligature, and macOS writes "é" as "e" plus an accent.
    text = unicodedata.normalize("NFKC", text).translate(_OPTIONAL).lower()
    tokens = [t for t in _TOKEN.findall(text) if t not in _STOPWORDS]
    # "reimburse-" and "ment" are also "reimbursement", but "well-" and "known" are two words.
    # Nothing in the text says which it is, so the halves stay and the joined word is added.
    return tokens + [first + second for first, second in _HYPHENATED.findall(text)]


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def _build_bm25(tokens: list[list[str]]) -> BM25Okapi | None:
    # BM25Okapi divides by the number of distinct terms, so it needs at least one.
    if not any(tokens):
        return None
    bm25 = BM25Okapi(tokens)
    # Okapi's idf is zero or less for a term in at least half of the chunks. BM25Okapi
    # raises negative values to a share of the average idf, but with one or two chunks the
    # average isn't positive either. A score has to be above 0 to count as a match.
    for term, idf in bm25.idf.items():
        if idf <= 0:
            bm25.idf[term] = MIN_IDF
    return bm25


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = RRF_K
) -> list[tuple[int, float]]:
    """Merge ranked lists of ids using only their ranks, not their scores.

    Cosine similarities and BM25 scores live on different scales, so adding
    them directly would need tuning. RRF sidesteps that.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)


class DocumentIndex:
    """Chunks, their unit-length embeddings, and a BM25 index over the same chunks.

    Dense search is a single matrix-vector product. That's fine up to a few
    hundred thousand chunks; beyond that you'd want an ANN library.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        embedder: Embedder,
        reranker: Reranker | None = None,
    ):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        self.vectors = normalize(vectors)
        self.embedder = embedder
        self.reranker = reranker
        self._bm25 = _build_bm25([tokenize(c.text) for c in chunks])
        # The files each text is in, in index order without repeats.
        self._files_with: dict[str, dict[str, None]] = {}
        for chunk in chunks:
            self._files_with.setdefault(chunk.text, {})[chunk.source] = None
        self._last_query: tuple[str, np.ndarray] | None = None
        # How many chunks `build` took from a previous index instead of embedding them.
        self.reused = 0

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        embedder: Embedder,
        reranker: Reranker | None = None,
        previous: DocumentIndex | None = None,
    ) -> DocumentIndex:
        """Embed the chunks, taking vectors from `previous` where the text is the same."""
        if not chunks:
            return cls([], np.zeros((0, 0), dtype=np.float32), embedder, reranker)
        known: dict[str, np.ndarray] = {}
        if previous is not None and previous.embedder.model_name == embedder.model_name:
            known = {c.text: v for c, v in zip(previous.chunks, previous.vectors, strict=True)}
        new = list(dict.fromkeys(c.text for c in chunks if c.text not in known))
        reused = sum(c.text in known for c in chunks)
        if new:
            known.update(zip(new, embedder.embed_documents(new), strict=True))
        index = cls(chunks, np.stack([known[c.text] for c in chunks]), embedder, reranker)
        index.reused = reused
        return index

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def search(self, query: str, k: int = 5, mode: RetrievalMode = "hybrid") -> list[SearchResult]:
        if not self.chunks or k <= 0:
            return []
        if mode == "dense":
            ranking = self._dense_ranking(query)
        elif mode == "bm25":
            ranking = self._bm25_ranking(query)
        elif mode == "hybrid":
            ranking = self._hybrid_ranking(query)
        elif mode == "rerank":
            ranking = self._reranked(query)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode!r}")
        return [self._result(i, score) for i, score in self._distinct(ranking, k)]

    def _distinct(
        self, ranking: Iterable[tuple[int, float]], limit: int
    ) -> list[tuple[int, float]]:
        """The first `limit` chunks with different texts.

        A folder often holds the same document twice ("policy.pdf" and "policy (1).pdf"). The
        copies score the same, so they would take up places that other passages could have.
        """
        first: dict[str, tuple[int, float]] = {}
        for i, score in ranking:
            if len(first) == limit:
                break
            first.setdefault(self.chunks[i].text, (i, score))
        return list(first.values())

    def _result(self, i: int, score: float) -> SearchResult:
        chunk = self.chunks[i]
        others = [name for name in self._files_with[chunk.text] if name != chunk.source]
        return SearchResult(chunk=chunk, score=score, also_in=others)

    def best_similarity(self, query: str) -> float:
        """Cosine similarity between the query and its closest chunk (0 if empty).

        Unlike RRF or BM25 scores, this is on a fixed scale for a given embedding
        model, so it can be compared against a threshold to decide whether the
        documents cover the question at all.
        """
        if not self.chunks:
            return 0.0
        return float(np.max(self.vectors @ self._query_vector(query)))

    def _query_vector(self, query: str) -> np.ndarray:
        # The answerability check and the search that follows embed the same
        # question; keep the last one so that happens once.
        cached = self._last_query
        if cached is not None and cached[0] == query:
            return cached[1]
        vector = normalize(self.embedder.embed_query(query))
        self._last_query = (query, vector)
        return vector

    def _dense_ranking(self, query: str) -> list[tuple[int, float]]:
        scores = self.vectors @ self._query_vector(query)
        order = np.argsort(-scores, kind="stable")
        return [(int(i), float(scores[i])) for i in order]

    def _hybrid_ranking(self, query: str) -> list[tuple[int, float]]:
        dense = [i for i, _ in self._dense_ranking(query)[:HYBRID_CANDIDATES]]
        sparse = [i for i, _ in self._bm25_ranking(query)[:HYBRID_CANDIDATES]]
        return reciprocal_rank_fusion([dense, sparse])

    def _reranked(self, query: str) -> list[tuple[int, float]]:
        if self.reranker is None:
            raise ValueError("Retrieval mode 'rerank' needs a reranker; none is configured.")
        candidates = [i for i, _ in self._distinct(self._hybrid_ranking(query), RERANK_CANDIDATES)]
        scores = self.reranker.score(query, [self.chunks[i].text for i in candidates])
        # Stable sort, so ties keep their hybrid order.
        return sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])

    def _bm25_ranking(self, query: str) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores, kind="stable")
        # Chunks sharing no terms with the query score 0; they aren't matches.
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        # chunks.json names the vectors file it belongs to and is replaced last, in one step,
        # so a save that is interrupted leaves the previous index as it was. Every save has
        # its own file names, so two at once don't write to each other's files.
        save_id = uuid.uuid4().hex[:8]
        vectors_file = f"vectors-{save_id}.npy"
        np.save(directory / vectors_file, self.vectors)
        payload = {
            "embedding_model": self.embedder.model_name,
            "vectors": vectors_file,
            "chunks": [c.model_dump() for c in self.chunks],
        }
        unfinished = directory / f"chunks-{save_id}.tmp"
        unfinished.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        replaced = _vectors_in_use(directory)
        _replace(unfinished, directory / CHUNKS_FILE)
        # A newer vectors file that isn't ours can belong to a save that is still running.
        too_old = time.time() - LEFTOVER_SECONDS
        for path in directory.iterdir():
            if path.name == vectors_file or not _INDEX_FILE.fullmatch(path.name):
                continue
            # Windows won't delete a file that is being read; the next save gets another go.
            with contextlib.suppress(OSError):
                if path.name == replaced or path.stat().st_mtime < too_old:
                    path.unlink()

    @classmethod
    def load(
        cls, directory: Path, embedder: Embedder, reranker: Reranker | None = None
    ) -> DocumentIndex:
        directory = Path(directory)
        chunks_path = directory / CHUNKS_FILE
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"No index found in {directory}. Run `docqa ingest <folder>` first."
            )
        try:
            payload, vectors = _read_files(directory)
            built_with = payload["embedding_model"]
            chunks = [Chunk.model_validate(c) for c in payload["chunks"]]
            if len(chunks) != len(vectors):
                raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
            raise IndexDamagedError(
                f"The index in {directory} is damaged. Re-run `docqa ingest`."
            ) from exc
        # Query vectors from a different model live in a different space, so
        # searching would silently return nonsense rather than fail.
        if built_with != embedder.model_name:
            raise IndexMismatchError(
                f"Index was built with {built_with!r} but the current "
                f"embedder is {embedder.model_name!r}. Re-run `docqa ingest`."
            )
        return cls(chunks, vectors, embedder, reranker)


def _vectors_in_use(directory: Path) -> str | None:
    """The vectors file chunks.json names, or None if there is no readable chunks.json."""
    try:
        payload = json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
        return payload.get("vectors", OLD_VECTORS_FILE)
    except (OSError, ValueError, AttributeError):
        return None


def _replace(source: Path, target: Path) -> None:
    # Windows refuses while another process has the target open, which is what loading the
    # index does for a moment.
    for wait in (0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            time.sleep(wait)
    os.replace(source, target)


def _read_files(directory: Path) -> tuple[dict[str, Any], np.ndarray]:
    """Read chunks.json and the vectors file it names.

    An ingest in another process can replace the index between the two reads and delete the
    file chunks.json named a moment ago. Reading both again gives the new pair.
    """
    for _ in range(4):
        with contextlib.suppress(OSError):
            return _read_pair(directory)
        time.sleep(0.05)
    return _read_pair(directory)


def _read_pair(directory: Path) -> tuple[dict[str, Any], np.ndarray]:
    payload = json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
    return payload, np.load(directory / payload.get("vectors", OLD_VECTORS_FILE))


def index_directory(
    root: Path,
    embedder: Embedder,
    chunk_size: int = 800,
    overlap: int = 150,
    reranker: Reranker | None = None,
    previous: DocumentIndex | None = None,
) -> DocumentIndex:
    pages = load_directory(root)
    return DocumentIndex.build(
        chunk_pages(pages, chunk_size, overlap), embedder, reranker, previous
    )
