"""Retrieval evaluation: does the right document show up near the top?

This measures retrieval only, at the document level. A hit means any chunk
from the expected file is in the top k. It says nothing about answer quality.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from docqa.index import DocumentIndex
from docqa.models import RetrievalMode

MRR_DEPTH = 10


class EvalQuestion(BaseModel):
    question: str
    expected_source: str


class EvalReport(BaseModel):
    mode: RetrievalMode
    questions: int
    hit_at_1: float
    hit_at_5: float
    mrr: float
    misses: list[str]


def load_questions(path: Path) -> list[EvalQuestion]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]


def first_relevant_rank(sources: Sequence[str], expected: str) -> int | None:
    for rank, source in enumerate(sources, start=1):
        if source == expected:
            return rank
    return None


def evaluate(
    index: DocumentIndex, questions: Sequence[EvalQuestion], mode: RetrievalMode
) -> EvalReport:
    if not questions:
        raise ValueError("No questions to evaluate")

    hits_1 = hits_5 = 0
    reciprocal_ranks = 0.0
    misses: list[str] = []
    for q in questions:
        results = index.search(q.question, k=MRR_DEPTH, mode=mode)
        rank = first_relevant_rank([r.chunk.source for r in results], q.expected_source)
        if rank is None:
            misses.append(q.question)
            continue
        hits_1 += rank == 1
        hits_5 += rank <= 5
        reciprocal_ranks += 1.0 / rank
        if rank > 5:
            misses.append(q.question)

    n = len(questions)
    return EvalReport(
        mode=mode,
        questions=n,
        hit_at_1=hits_1 / n,
        hit_at_5=hits_5 / n,
        mrr=reciprocal_ranks / n,
        misses=misses,
    )
