from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["dense", "bm25", "hybrid", "rerank"]


class Page(BaseModel):
    """Text of one page (PDF) or one whole file (Word / Markdown / plain text)."""

    source: str
    page: int | None = None
    text: str


class Chunk(BaseModel):
    chunk_id: str
    source: str
    page: int | None = None
    text: str

    @property
    def location(self) -> str:
        return self.source if self.page is None else f"{self.source}, page {self.page}"


class SearchResult(BaseModel):
    chunk: Chunk
    score: float
    # Other files that hold exactly the same passage.
    also_in: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    passage: int
    source: str
    page: int | None
    chunk_id: str
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    supported: bool
    citations: list[Citation] = Field(default_factory=list)


class ModelAnswer(BaseModel):
    """The JSON shape we ask Claude to return."""

    supported: bool = Field(
        description="True only if the passages contain enough information to answer."
    )
    answer: str = Field(description="The answer, or a short note on what is missing.")
    citations: list[int] = Field(description="Numbers of the passages that support the answer.")
