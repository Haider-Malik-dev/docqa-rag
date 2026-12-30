from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from docqa.models import Chunk, Page

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
# A full stop needs a space after it, or "3.5" and "example.com" would be cut. The Urdu,
# Hindi, Chinese and Japanese marks end a sentence with or without one.
_SENTENCE_END = re.compile(
    r"((?<=[.!?])\s+|(?<=[\u06d4\u061f\u0964\u0965\u3002\uff01\uff1f])\s*(?=\S))"
)


class _Unit(NamedTuple):
    text: str
    # What stood between this piece of text and the one before it.
    gap: str


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into chunks of at most `chunk_size` characters.

    Sentences are the smallest unit we pack, so a chunk never ends mid-sentence
    unless a single sentence is longer than `chunk_size`. Paragraph breaks are
    kept in the output. Each chunk after the first starts with the last few
    sentences of the previous one (up to `overlap` characters) so a fact that
    straddles a boundary still appears whole in at least one chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[str] = []
    current: list[_Unit] = []
    for unit in _units(text, chunk_size):
        if current and len(_join([*current, unit])) > chunk_size:
            chunks.append(_join(current))
            current = _tail(current, overlap, chunk_size - len(unit.text) - 2)
        current.append(unit)
    if current:
        chunks.append(_join(current))
    return chunks


def chunk_pages(pages: Iterable[Page], chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    per_source: dict[str, int] = {}
    for page in pages:
        for text in split_text(page.text, chunk_size, overlap):
            n = per_source.get(page.source, 0)
            per_source[page.source] = n + 1
            chunks.append(
                Chunk(
                    chunk_id=f"{page.source}#{n}",
                    source=page.source,
                    page=page.page,
                    text=text,
                )
            )
    return chunks


def _units(text: str, max_len: int) -> Iterator[_Unit]:
    for paragraph in _PARAGRAPH_BREAK.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        gap = "\n\n"
        # The pattern is one group, so sentences alternate with the space between them.
        parts = _SENTENCE_END.split(paragraph)
        for sentence, space in zip(parts[::2], [*parts[1::2], ""], strict=True):
            for piece in _split_long(sentence, max_len):
                yield _Unit(piece, gap)
                gap = " "
            gap = " " if space else ""


def _split_long(sentence: str, max_len: int) -> Iterator[str]:
    if len(sentence) <= max_len:
        yield sentence
        return
    piece = ""
    for word in sentence.split():
        # A single token longer than max_len (a URL, a hash) has to be cut.
        while len(word) > max_len:
            if piece:
                yield piece
                piece = ""
            yield word[:max_len]
            word = word[max_len:]
        if piece and len(piece) + 1 + len(word) > max_len:
            yield piece
            piece = word
        else:
            piece = f"{piece} {word}" if piece else word
    if piece:
        yield piece


def _tail(units: list[_Unit], overlap: int, room: int) -> list[_Unit]:
    budget = min(overlap, room)
    tail: list[_Unit] = []
    for unit in reversed(units):
        if len(_join([unit, *tail])) > budget:
            break
        tail.insert(0, unit)
    return tail


def _join(units: list[_Unit]) -> str:
    parts: list[str] = []
    for i, unit in enumerate(units):
        if i > 0:
            parts.append(unit.gap)
        parts.append(unit.text)
    return "".join(parts)
