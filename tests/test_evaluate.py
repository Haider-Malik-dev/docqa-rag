import pytest

from docqa.evaluate import EvalQuestion, evaluate, first_relevant_rank, load_questions
from docqa.index import DocumentIndex
from docqa.models import Chunk
from tests.fakes import HashingEmbedder


def test_first_relevant_rank():
    assert first_relevant_rank(["a.md", "b.md", "b.md"], "b.md") == 2
    assert first_relevant_rank(["a.md"], "z.md") is None


def test_load_questions_skips_blank_lines(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        '{"question": "Q1?", "expected_source": "a.md"}\n\n'
        '{"question": "Q2?", "expected_source": "b.md"}\n',
        encoding="utf-8",
    )
    questions = load_questions(path)
    assert [q.expected_source for q in questions] == ["a.md", "b.md"]


def test_evaluate_computes_hit_rates_and_mrr():
    chunks = [
        Chunk(chunk_id="pets.md#0", source="pets.md", text="Dogs are allowed in the office."),
        Chunk(chunk_id="food.md#0", source="food.md", text="Lunch is provided on Fridays."),
        Chunk(chunk_id="cars.md#0", source="cars.md", text="Parking is free for staff."),
    ]
    index = DocumentIndex.build(chunks, HashingEmbedder())
    questions = [
        EvalQuestion(question="Can I bring dogs to the office?", expected_source="pets.md"),
        EvalQuestion(question="Is lunch provided on Fridays?", expected_source="food.md"),
        EvalQuestion(question="Is lunch provided on Fridays?", expected_source="pets.md"),
    ]

    report = evaluate(index, questions, mode="bm25")

    # Third question: pets.md shares no terms with it, so BM25 never returns it.
    assert report.hit_at_1 == pytest.approx(2 / 3)
    assert report.hit_at_5 == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx(2 / 3)
    assert report.misses == ["Is lunch provided on Fridays?"]


def test_evaluate_rejects_empty_question_list():
    index = DocumentIndex.build([], HashingEmbedder())
    with pytest.raises(ValueError):
        evaluate(index, [], mode="dense")
