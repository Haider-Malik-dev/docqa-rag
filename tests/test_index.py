import json
import os

import numpy as np
import pytest

from docqa.index import (
    RERANK_CANDIDATES,
    DocumentIndex,
    IndexDamagedError,
    IndexMismatchError,
    index_directory,
    normalize,
    reciprocal_rank_fusion,
    tokenize,
)
from docqa.models import Chunk
from tests.fakes import HashingEmbedder, OverlapReranker

CHUNKS = [
    Chunk(
        chunk_id="leave.md#0",
        source="leave.md",
        text="Full-time employees get 25 days of annual leave per year.",
    ),
    Chunk(
        chunk_id="expenses.md#0",
        source="expenses.md",
        text="Meals are covered up to 60 EUR per day when travelling for work.",
    ),
    Chunk(
        chunk_id="oncall.md#0",
        source="oncall.md",
        page=2,
        text="A SEV1 page must be acknowledged within 5 minutes by the primary.",
    ),
]


@pytest.fixture
def index():
    return DocumentIndex.build(CHUNKS, HashingEmbedder())


@pytest.fixture
def reranked_index():
    return DocumentIndex.build(CHUNKS, HashingEmbedder(), reranker=OverlapReranker())


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "rerank"])
def test_each_mode_ranks_the_obvious_chunk_first(reranked_index, mode):
    results = reranked_index.search(
        "how many days of annual leave do employees get", k=3, mode=mode
    )
    assert results[0].chunk.chunk_id == "leave.md#0"


class _PreferChunk:
    """A reranker that scores one chunk's text highest, whatever the query."""

    model_name = "test/prefer"

    def __init__(self, text: str):
        self.text = text

    def score(self, query, texts):
        return [1.0 if t == self.text else 0.0 for t in texts]


def test_rerank_orders_by_reranker_score_and_reports_it():
    target = CHUNKS[2]
    index = DocumentIndex.build(CHUNKS, HashingEmbedder(), reranker=_PreferChunk(target.text))

    results = index.search("annual leave per year", k=3, mode="rerank")

    assert results[0].chunk.chunk_id == target.chunk_id
    assert results[0].score == 1.0
    # Ties keep the hybrid order, which puts the leave chunk first among the rest.
    assert results[1].chunk.chunk_id == "leave.md#0"


def test_rerank_only_scores_the_top_candidates():
    chunks = [
        Chunk(chunk_id=f"f.md#{i}", source="f.md", text=f"policy number {i} about leave")
        for i in range(RERANK_CANDIDATES + 15)
    ]
    reranker = OverlapReranker()
    index = DocumentIndex.build(chunks, HashingEmbedder(), reranker=reranker)

    results = index.search("leave policy", k=5, mode="rerank")

    assert len(results) == 5
    ((_, scored),) = reranker.calls
    assert len(scored) == RERANK_CANDIDATES


def test_rerank_without_a_reranker_raises(index):
    with pytest.raises(ValueError, match="reranker"):
        index.search("leave", mode="rerank")


def test_best_similarity_is_the_top_dense_score(index):
    query = "how many days of annual leave do employees get"
    top = index.search(query, k=1, mode="dense")[0]
    assert index.best_similarity(query) == pytest.approx(top.score)
    assert index.best_similarity(CHUNKS[1].text) == pytest.approx(1.0)
    assert index.best_similarity("zebra giraffe") < index.best_similarity(query)


def test_best_similarity_on_empty_index_is_zero():
    assert DocumentIndex.build([], HashingEmbedder()).best_similarity("anything") == 0.0


def test_gate_and_search_embed_the_query_once():
    calls = []

    class CountingEmbedder(HashingEmbedder):
        def embed_query(self, text):
            calls.append(text)
            return super().embed_query(text)

    index = DocumentIndex.build(CHUNKS, CountingEmbedder())
    index.best_similarity("meals per day")
    index.search("meals per day", mode="hybrid")
    index.search("annual leave", mode="dense")
    assert calls == ["meals per day", "annual leave"]


def test_bm25_only_returns_chunks_sharing_a_term(index):
    results = index.search("SEV1 acknowledged", k=3, mode="bm25")
    assert [r.chunk.chunk_id for r in results] == ["oncall.md#0"]


def test_documents_in_other_scripts_can_be_indexed_and_searched():
    # Only a-z and 0-9 used to count as words, so an all-Cyrillic folder had no terms at
    # all and building the BM25 index failed with a ZeroDivisionError.
    texts = ["Отпуск составляет двадцать пять дней.", "Больничный оплачивается полностью."]
    chunks = [Chunk(chunk_id=f"hr.md#{i}", source="hr.md", text=t) for i, t in enumerate(texts)]
    built = DocumentIndex.build([*chunks, *CHUNKS], HashingEmbedder())

    results = built.search("сколько дней отпуск", mode="bm25")
    assert [r.chunk.chunk_id for r in results] == ["hr.md#0"]
    assert len(DocumentIndex.build(chunks, HashingEmbedder())) == 2


def test_accented_words_are_not_split():
    assert tokenize("Café résumé, SEV1!") == ["café", "résumé", "sev1"]


def test_chunks_without_any_words_can_be_indexed():
    built = DocumentIndex.build(
        [Chunk(chunk_id="a.md#0", source="a.md", text="--- * ---")], HashingEmbedder()
    )
    assert built.search("anything", mode="bm25") == []


@pytest.mark.parametrize(
    ("in_document", "in_query"),
    [
        ("The o\ufb03ce \ufb01le", "office"),  # ligatures, common in text taken from PDFs
        ("Cafe\u0301 allowance", "Caf\u00e9"),  # an accent stored as a separate character
        ("\u0627\u0650\u0633 \u0633\u0627\u0644", "\u0627\u0633"),  # Urdu with a short vowel
        ("Room \uff12\uff13", "23"),  # full-width digits
        ("Ask for reimburse-\nment", "reimbursement"),  # cut at the end of a line in a PDF
        ("On a well-\nknown rate", "known"),  # a real hyphen that fell at the end of a line
        ("re\u00adimburse\u00adment", "reimbursement"),  # soft hyphens, from web pages
        ("\u0645\u06cc\u200c\u0631\u0648\u0645", "\u0645\u06cc\u0631\u0648\u0645"),  # a joiner
    ],
)
def test_bm25_matches_a_word_stored_in_another_way(in_document, in_query):
    chunks = [
        Chunk(chunk_id="a.md#0", source="a.md", text=in_document),
        Chunk(chunk_id="b.md#0", source="b.md", text="Laptops are encrypted."),
    ]
    results = DocumentIndex.build(chunks, HashingEmbedder()).search(in_query, mode="bm25")
    assert [r.chunk.source for r in results] == ["a.md"]


def test_words_are_not_cut_at_their_vowel_signs():
    # Hindi for "holiday" used to come out as three single letters, so nearly every Hindi
    # text matched every other.
    assert tokenize("छुट्टी नीति") == ["छुट्टी", "नीति"]


@pytest.mark.parametrize("size", [1, 2])
def test_bm25_finds_matches_in_a_very_small_index(size):
    # With one or two chunks, Okapi's idf is zero or negative for every term, and the
    # matching chunk used to be dropped as a non-match.
    built = DocumentIndex.build(CHUNKS[:size], HashingEmbedder())
    results = built.search("annual leave", mode="bm25")
    assert [r.chunk.chunk_id for r in results] == ["leave.md#0"]
    assert built.search("parking", mode="bm25") == []


def test_bm25_with_only_stopwords_returns_nothing(index):
    assert index.search("what is the", mode="bm25") == []


def test_k_limits_results(index):
    assert len(index.search("leave", k=1, mode="dense")) == 1


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "rerank"])
def test_copies_of_a_file_take_up_one_place(mode):
    # With policy.md, policy (1).md and old/policy.md in the folder, the top three used to be
    # the same passage three times, and the model never saw the next best one.
    meals = "Meals are covered up to 60 EUR per day."
    names = ["old/policy.md", "policy (1).md", "policy.md"]
    chunks = [Chunk(chunk_id=f"{name}#0", source=name, text=meals) for name in names]
    more = Chunk(
        chunk_id="trips.md#0", source="trips.md", text="Meals with clients need a receipt."
    )
    reranker = OverlapReranker()
    built = DocumentIndex.build([*chunks, more, CHUNKS[0]], HashingEmbedder(), reranker)

    first, second = built.search("meals covered per day", k=2, mode=mode)

    assert (first.chunk.source, first.also_in) == ("old/policy.md", ["policy (1).md", "policy.md"])
    assert (second.chunk.source, second.also_in) == ("trips.md", [])
    for _, texts in reranker.calls:
        assert texts.count(meals) == 1


def test_unknown_mode_raises(index):
    with pytest.raises(ValueError):
        index.search("leave", mode="magic")  # type: ignore[arg-type]


def test_empty_index_returns_no_results():
    empty = DocumentIndex.build([], HashingEmbedder())
    assert len(empty) == 0
    assert empty.search("anything") == []


def test_rrf_rewards_items_ranked_well_by_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1]])
    assert [item for item, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_normalize_handles_zero_vectors():
    out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out, [[0.6, 0.8], [0.0, 0.0]])


def test_save_and_load_round_trip(index, tmp_path):
    index.save(tmp_path / "idx")
    loaded = DocumentIndex.load(tmp_path / "idx", HashingEmbedder())

    assert loaded.chunks == index.chunks
    assert np.allclose(loaded.vectors, index.vectors)
    before = [r.chunk.chunk_id for r in index.search("meals per day", mode="hybrid")]
    after = [r.chunk.chunk_id for r in loaded.search("meals per day", mode="hybrid")]
    assert before == after


def test_load_with_different_embedding_model_fails(index, tmp_path):
    index.save(tmp_path)
    other = HashingEmbedder()
    other.model_name = "some/other-model"
    with pytest.raises(IndexMismatchError):
        DocumentIndex.load(tmp_path, other)


def test_load_missing_index_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="docqa ingest"):
        DocumentIndex.load(tmp_path, HashingEmbedder())


def test_an_interrupted_save_keeps_the_previous_index(index, tmp_path, monkeypatch):
    # The vectors used to be overwritten first, so stopping before chunks.json was written
    # left new vectors next to old chunks: with equal counts, every search result was wrong.
    index.save(tmp_path)
    newer = DocumentIndex.build(CHUNKS[::-1], HashingEmbedder())

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("docqa.index.json.dumps", interrupted)
        with pytest.raises(KeyboardInterrupt):
            newer.save(tmp_path)

    loaded = DocumentIndex.load(tmp_path, HashingEmbedder())
    assert loaded.chunks == index.chunks
    assert loaded.search("annual leave", mode="dense")[0].chunk.source == "leave.md"


def test_saving_again_leaves_one_vectors_file(index, tmp_path):
    index.save(tmp_path)
    index.save(tmp_path)
    assert len(list(tmp_path.iterdir())) == 2


def test_two_ingests_at_once_leave_a_working_index(index, tmp_path, monkeypatch):
    # Each save used to delete every vectors file but its own, including the one the other
    # ingest had just put in chunks.json.
    other = DocumentIndex.build(CHUNKS[::-1], HashingEmbedder())
    replace = os.replace

    def replace_then_other_saves(source, target):
        replace(source, target)
        monkeypatch.setattr("docqa.index.os.replace", replace)
        other.save(tmp_path)

    monkeypatch.setattr("docqa.index.os.replace", replace_then_other_saves)
    index.save(tmp_path)

    assert DocumentIndex.load(tmp_path, HashingEmbedder()).chunks == other.chunks


def test_an_ingest_that_finishes_while_the_index_is_loading_is_not_damage(
    index, tmp_path, monkeypatch
):
    other = DocumentIndex.build(CHUNKS[::-1], HashingEmbedder())
    index.save(tmp_path)
    load = np.load

    def other_saves_then_load(path):
        monkeypatch.setattr("docqa.index.np.load", load)
        other.save(tmp_path)
        return load(path)

    monkeypatch.setattr("docqa.index.np.load", other_saves_then_load)
    assert DocumentIndex.load(tmp_path, HashingEmbedder()).chunks == other.chunks


def test_files_of_a_stopped_ingest_are_removed_once_they_are_old(index, tmp_path):
    running, stopped = tmp_path / "vectors-aaaaaaaa.npy", tmp_path / "vectors-bbbbbbbb.npy"
    for path in (running, stopped, tmp_path / "chunks-bbbbbbbb.tmp"):
        path.write_bytes(b"unfinished")
        if path != running:
            os.utime(path, (0, 0))

    index.save(tmp_path)

    left = {p.name for p in tmp_path.iterdir()}
    assert running.name in left
    assert not any("bbbbbbbb" in name for name in left)


def test_an_index_saved_before_vectors_files_had_ids_still_loads(index, tmp_path):
    np.save(tmp_path / "vectors.npy", index.vectors)
    payload = {
        "embedding_model": "test/hashing",
        "chunks": [c.model_dump() for c in index.chunks],
    }
    (tmp_path / "chunks.json").write_text(json.dumps(payload), encoding="utf-8")

    loaded = DocumentIndex.load(tmp_path, HashingEmbedder())
    assert loaded.chunks == index.chunks

    loaded.save(tmp_path)
    assert not (tmp_path / "vectors.npy").exists()


@pytest.mark.parametrize("damage", ["cut off", "no vectors", "empty vectors", "fewer chunks"])
def test_a_damaged_index_is_reported(index, tmp_path, damage):
    index.save(tmp_path)
    chunks_path = tmp_path / "chunks.json"
    text = chunks_path.read_text(encoding="utf-8")
    if damage == "cut off":
        chunks_path.write_text(text[: len(text) // 2], encoding="utf-8")
    elif damage == "no vectors":
        next(tmp_path.glob("*.npy")).unlink()
    elif damage == "empty vectors":
        next(tmp_path.glob("*.npy")).write_bytes(b"")
    else:
        payload = json.loads(text)
        payload["chunks"].pop()
        chunks_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(IndexDamagedError, match="docqa ingest"):
        DocumentIndex.load(tmp_path, HashingEmbedder())


class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded: list[str] = []

    def embed_documents(self, texts):
        self.embedded.extend(texts)
        return super().embed_documents(texts)


def test_reindexing_embeds_only_new_text(tmp_path):
    (tmp_path / "a.md").write_text("Laptops are encrypted.", encoding="utf-8")
    (tmp_path / "b.md").write_text("The office opens at nine.", encoding="utf-8")
    (tmp_path / "c.md").write_text("Meals are covered.", encoding="utf-8")
    first = index_directory(tmp_path, HashingEmbedder())

    (tmp_path / "a.md").rename(tmp_path / "laptops.md")
    (tmp_path / "b.md").write_text("The office opens at ten.", encoding="utf-8")
    (tmp_path / "c.md").unlink()
    embedder = CountingEmbedder()
    second = index_directory(tmp_path, embedder, previous=first)

    assert embedder.embedded == ["The office opens at ten."]
    assert second.reused == 1
    # Same index as one built from nothing: moved, edited and deleted files included.
    fresh = index_directory(tmp_path, HashingEmbedder())
    assert second.chunks == fresh.chunks
    assert np.allclose(second.vectors, fresh.vectors)


def test_reindexing_with_another_embedding_model_reuses_nothing(index):
    embedder = CountingEmbedder()
    embedder.model_name = "some/other-model"
    built = DocumentIndex.build(CHUNKS, embedder, previous=index)
    assert len(embedder.embedded) == len(CHUNKS)
    assert built.reused == 0


def test_index_directory_end_to_end(tmp_path):
    (tmp_path / "a.md").write_text("Laptops are encrypted.\n\nLock your screen.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("The office opens at nine.", encoding="utf-8")

    built = index_directory(tmp_path, HashingEmbedder(), chunk_size=200, overlap=0)

    assert built.sources == ["a.md", "b.txt"]
    assert built.search("when does the office open", k=1)[0].chunk.source == "b.txt"
