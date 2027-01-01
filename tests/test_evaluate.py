from pathlib import Path

import pytest
from pydantic import ValidationError

from docqa.evaluate import (
    EvalQuestion,
    QuestionFileError,
    check_questions,
    evaluate,
    evaluate_gate,
    first_relevant_rank,
    load_questions,
)
from docqa.index import DocumentIndex
from docqa.models import Chunk, SearchResult
from tests.fakes import HashingEmbedder

REPO = Path(__file__).resolve().parents[1]
CHUNKS = [
    Chunk(chunk_id="pets.md#0", source="pets.md", text="Dogs are allowed in the office."),
    Chunk(chunk_id="food.md#0", source="food.md", text="Lunch is provided on Fridays."),
    Chunk(chunk_id="cars.md#0", source="cars.md", text="Parking is free for staff."),
]


def test_first_relevant_rank():
    results = [
        SearchResult(chunk=CHUNKS[0], score=3),
        SearchResult(chunk=CHUNKS[1], score=2, also_in=["food (1).md"]),
        SearchResult(chunk=CHUNKS[1], score=1),
    ]
    assert first_relevant_rank(results, "food.md") == 2
    assert first_relevant_rank(results, "food (1).md") == 2
    assert first_relevant_rank(results, "z.md") is None


def test_load_questions_skips_blank_lines(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        '{"question": "Q1?", "expected_source": "a.md"}\n\n'
        '{"question": "Q2?", "expected_source": "b.md"}\n',
        encoding="utf-8",
    )
    questions = load_questions(path)
    assert [q.expected_source for q in questions] == ["a.md", "b.md"]


def test_load_questions_reads_unanswerable_questions(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('{"question": "Pension?", "answerable": false}\n', encoding="utf-8")
    (question,) = load_questions(path)
    assert not question.answerable
    assert question.expected_source is None


def test_a_bad_line_in_the_question_file_is_named(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('\n{"question": "Q1?", "expected_source": "a.md"}\n{"question": "Q2?"}\n')
    with pytest.raises(QuestionFileError, match=r"q\.jsonl, line 3: .*expected_source"):
        load_questions(path)


def test_a_label_for_a_file_that_is_not_indexed_is_an_error_and_not_a_miss():
    # "Pets.md" for pets.md used to lower hit@1, hit@5 and MRR without a word.
    index = DocumentIndex.build(CHUNKS, HashingEmbedder())
    good = EvalQuestion(question="Are dogs allowed?", expected_source="pets.md")
    typo = EvalQuestion(question="Can I bring my dog?", expected_source="Pets.md")
    check_questions([good], index)

    with pytest.raises(QuestionFileError, match="1 of the 2 files") as error:
        check_questions([good, typo], index)

    assert "Pets.md (is that pets.md?)" in str(error.value)


def test_answerable_question_needs_a_source():
    with pytest.raises(ValidationError, match="expected_source"):
        EvalQuestion(question="Q?")


def test_unanswerable_question_cannot_have_a_source():
    with pytest.raises(ValidationError, match="expected_source"):
        EvalQuestion(question="Q?", expected_source="a.md", answerable=False)


def test_shipped_question_set_is_consistent():
    questions = load_questions(REPO / "eval" / "questions.jsonl")
    docs = {p.name for p in (REPO / "examples" / "docs").iterdir()}

    assert sum(not q.answerable for q in questions) == 10
    assert {q.expected_source for q in questions if q.answerable} <= docs
    assert len({q.question for q in questions}) == len(questions)


def test_evaluate_computes_hit_rates_and_mrr():
    index = DocumentIndex.build(CHUNKS, HashingEmbedder())
    questions = [
        EvalQuestion(question="Can I bring dogs to the office?", expected_source="pets.md"),
        EvalQuestion(question="Is lunch provided on Fridays?", expected_source="food.md"),
        EvalQuestion(question="Is lunch provided on Fridays?", expected_source="pets.md"),
        # Unanswerable questions don't count towards retrieval scores.
        EvalQuestion(question="Is there a gym?", answerable=False),
    ]

    report = evaluate(index, questions, mode="bm25")

    # Third question: pets.md shares no terms with it, so BM25 never returns it.
    assert report.hit_at_1 == pytest.approx(2 / 3)
    assert report.hit_at_5 == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx(2 / 3)
    assert report.questions == 3
    assert report.misses == ["Is lunch provided on Fridays?"]
    assert report.ms_per_query >= 0


def test_evaluate_rejects_empty_question_list():
    index = DocumentIndex.build([], HashingEmbedder())
    with pytest.raises(ValueError):
        evaluate(index, [], mode="dense")
    with pytest.raises(ValueError):
        evaluate(index, [EvalQuestion(question="Gym?", answerable=False)], mode="dense")


def test_gate_counts_caught_and_wrongly_refused_questions():
    index = DocumentIndex.build(CHUNKS, HashingEmbedder())
    answerable_close = EvalQuestion(
        question="Dogs are allowed in the office?", expected_source="pets.md"
    )
    answerable_far = EvalQuestion(question="Can staff park for free?", expected_source="cars.md")
    unanswerable = EvalQuestion(question="Is there a pension scheme?", answerable=False)
    questions = [answerable_close, answerable_far, unanswerable]
    scores = {q.question: index.best_similarity(q.question) for q in questions}
    # Threshold between the two answerable questions' scores, so the far one is refused.
    threshold = (scores[answerable_close.question] + scores[answerable_far.question]) / 2
    assert scores[unanswerable.question] < threshold < scores[answerable_close.question]

    gate = evaluate_gate(index, questions, threshold)

    assert (gate.answerable, gate.unanswerable) == (2, 1)
    assert gate.caught == 1
    assert gate.wrongly_refused == 1
    assert gate.refused == [
        (answerable_far.question, pytest.approx(scores[answerable_far.question]))
    ]
    assert gate.let_through == []


def test_gate_with_zero_threshold_refuses_nothing():
    index = DocumentIndex.build(CHUNKS, HashingEmbedder())
    questions = [EvalQuestion(question="Is there a pension scheme?", answerable=False)]
    gate = evaluate_gate(index, questions, 0.0)
    assert gate.caught == 0
    assert [q for q, _ in gate.let_through] == ["Is there a pension scheme?"]
