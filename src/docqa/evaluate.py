"""Retrieval evaluation: does the right document show up near the top, and does the
answerability gate refuse the questions the documents don't cover?

Retrieval is measured at the document level on answerable questions only: a hit
means any chunk from the expected file is in the top k. The gate is measured on
both kinds of question. Neither says anything about answer quality.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from difflib import get_close_matches
from pathlib import Path

from pydantic import BaseModel, ValidationError, model_validator

from docqa.index import DocumentIndex
from docqa.models import RetrievalMode, SearchResult

MRR_DEPTH = 10


class EvalQuestion(BaseModel):
    question: str
    expected_source: str | None = None
    # Questions the documents don't answer are marked "answerable": false and have
    # no expected_source. They only count towards the gate, not retrieval scores.
    answerable: bool = True

    @model_validator(mode="after")
    def _label_matches_answerable(self) -> EvalQuestion:
        if self.answerable and not self.expected_source:
            raise ValueError(f"Answerable question needs an expected_source: {self.question!r}")
        if not self.answerable and self.expected_source:
            raise ValueError(f"Unanswerable question has an expected_source: {self.question!r}")
        return self


class EvalReport(BaseModel):
    mode: RetrievalMode
    questions: int
    hit_at_1: float
    hit_at_5: float
    mrr: float
    ms_per_query: float
    misses: list[str]


class GateReport(BaseModel):
    min_similarity: float
    answerable: int
    unanswerable: int
    caught: int
    wrongly_refused: int
    # (question, best similarity) for each mistake, for --show-misses.
    refused: list[tuple[str, float]]
    let_through: list[tuple[str, float]]
    answerable_scores: list[float]
    unanswerable_scores: list[float]


class QuestionFileError(ValueError):
    pass


def load_questions(path: Path) -> list[EvalQuestion]:
    questions: list[EvalQuestion] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            questions.append(EvalQuestion.model_validate_json(line))
        except ValidationError as exc:
            reason = exc.errors()[0]["msg"]
            raise QuestionFileError(f"{path}, line {number}: {reason}") from exc
    return questions


def check_questions(questions: Sequence[EvalQuestion], index: DocumentIndex) -> None:
    """Raise if the questions can't be scored against this index.

    A question whose file isn't there can never be a hit. Counted as a miss, a typing
    mistake in a label would look like bad retrieval.
    """
    if not any(q.answerable for q in questions):
        raise QuestionFileError("No answerable questions, so there is nothing to score.")
    indexed = index.sources
    wanted = dict.fromkeys(q.expected_source or "" for q in questions if q.answerable)
    missing = [source for source in wanted if source not in indexed]
    if not missing:
        return
    lines = [f"{len(missing)} of the {len(wanted)} files the questions expect aren't in the index:"]
    for source in missing:
        close = get_close_matches(source, indexed, n=1)
        lines.append(f"  {source}" + (f" (is that {close[0]}?)" if close else ""))
    raise QuestionFileError("\n".join(lines))


def first_relevant_rank(results: Sequence[SearchResult], expected: str) -> int | None:
    for rank, result in enumerate(results, start=1):
        if expected == result.chunk.source or expected in result.also_in:
            return rank
    return None


def evaluate(
    index: DocumentIndex, questions: Sequence[EvalQuestion], mode: RetrievalMode
) -> EvalReport:
    answerable = [q for q in questions if q.answerable]
    if not answerable:
        raise ValueError("No answerable questions to evaluate")

    # The first search loads the embedding (or reranking) model; keep that out of
    # the per-query timing.
    index.search(answerable[0].question, k=1, mode=mode)

    hits_1 = hits_5 = 0
    reciprocal_ranks = 0.0
    misses: list[str] = []
    elapsed = 0.0
    for q in answerable:
        start = time.perf_counter()
        results = index.search(q.question, k=MRR_DEPTH, mode=mode)
        elapsed += time.perf_counter() - start
        rank = first_relevant_rank(results, q.expected_source or "")
        if rank is None:
            misses.append(q.question)
            continue
        hits_1 += rank == 1
        hits_5 += rank <= 5
        reciprocal_ranks += 1.0 / rank
        if rank > 5:
            misses.append(q.question)

    n = len(answerable)
    return EvalReport(
        mode=mode,
        questions=n,
        hit_at_1=hits_1 / n,
        hit_at_5=hits_5 / n,
        mrr=reciprocal_ranks / n,
        ms_per_query=1000 * elapsed / n,
        misses=misses,
    )


def evaluate_gate(
    index: DocumentIndex, questions: Sequence[EvalQuestion], min_similarity: float
) -> GateReport:
    """Count unanswerable questions the threshold refuses and answerable ones it wrongly refuses.

    The gate uses the best dense similarity, which doesn't depend on the retrieval
    mode, so there is one result rather than one per mode.
    """
    if not questions:
        raise ValueError("No questions to evaluate")
    answerable_scores: list[float] = []
    unanswerable_scores: list[float] = []
    refused: list[tuple[str, float]] = []
    let_through: list[tuple[str, float]] = []
    for q in questions:
        score = index.best_similarity(q.question)
        passes = score >= min_similarity
        if q.answerable:
            answerable_scores.append(score)
            if not passes:
                refused.append((q.question, score))
        else:
            unanswerable_scores.append(score)
            if passes:
                let_through.append((q.question, score))
    return GateReport(
        min_similarity=min_similarity,
        answerable=len(answerable_scores),
        unanswerable=len(unanswerable_scores),
        caught=len(unanswerable_scores) - len(let_through),
        wrongly_refused=len(refused),
        refused=refused,
        let_through=let_through,
        answerable_scores=answerable_scores,
        unanswerable_scores=unanswerable_scores,
    )
