import itertools

import pytest

from docqa.chunking import chunk_pages, split_text
from docqa.models import Page


def test_short_text_is_one_chunk():
    assert split_text("Just one line.", chunk_size=100, overlap=10) == ["Just one line."]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n\n  ", chunk_size=100, overlap=10) == []


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Paragraph {i} has a few words in it." for i in range(50))
    chunks = split_text(text, chunk_size=120, overlap=30)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


def test_paragraph_breaks_are_kept():
    text = "First paragraph.\n\nSecond paragraph."
    assert split_text(text, chunk_size=200, overlap=0) == [text]


def test_long_paragraph_splits_on_sentences():
    sentences = [f"Sentence number {i} is here." for i in range(20)]
    chunks = split_text(" ".join(sentences), chunk_size=100, overlap=0)
    for chunk in chunks:
        assert chunk.endswith(".")
        assert chunk.startswith("Sentence")


def test_overlap_repeats_trailing_sentence():
    text = "Alpha is first. Bravo is second. Charlie is third. Delta is fourth."
    chunks = split_text(text, chunk_size=40, overlap=20)
    assert len(chunks) >= 2
    # The last sentence of each chunk opens the next one.
    for prev, nxt in itertools.pairwise(chunks):
        last_sentence = prev.split(". ")[-1]
        assert nxt.startswith(last_sentence.rstrip("."))


def test_no_overlap_means_no_repeated_text():
    text = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
    chunks = split_text(text, chunk_size=30, overlap=0)
    assert " ".join(chunks) == text


def test_very_long_word_is_cut():
    chunks = split_text("x" * 250, chunk_size=100, overlap=0)
    assert [len(c) for c in chunks] == [100, 100, 50]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", chunk_size=size, overlap=overlap)


def test_chunk_pages_keeps_metadata_and_numbers_per_source():
    pages = [
        Page(source="a.pdf", page=1, text="Page one text."),
        Page(source="a.pdf", page=2, text="Page two text."),
        Page(source="b.md", text="Markdown text."),
    ]
    chunks = chunk_pages(pages, chunk_size=100, overlap=0)
    assert [(c.chunk_id, c.source, c.page) for c in chunks] == [
        ("a.pdf#0", "a.pdf", 1),
        ("a.pdf#1", "a.pdf", 2),
        ("b.md#0", "b.md", None),
    ]
    assert chunks[1].location == "a.pdf, page 2"
    assert chunks[2].location == "b.md"
