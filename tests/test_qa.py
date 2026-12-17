import pytest

from docqa.index import DocumentIndex, index_directory
from docqa.llm import LLM
from docqa.models import Chunk, ModelAnswer, SearchResult
from docqa.qa import NO_ANSWER, answer_question, build_prompt, resolve_citations
from tests.fakes import FakeAnthropic, HashingEmbedder, fake_reply

RESULTS = [
    SearchResult(
        chunk=Chunk(chunk_id="leave.md#0", source="leave.md", text="25 days of leave."),
        score=0.9,
    ),
    SearchResult(
        chunk=Chunk(
            chunk_id="expenses.pdf#1", source="expenses.pdf", page=2, text="Meals: 60 EUR."
        ),
        score=0.5,
    ),
]


def test_prompt_numbers_passages_with_their_location():
    prompt = build_prompt("How much leave?", RESULTS)
    assert '<passage number="1" source="leave.md">\n25 days of leave.\n</passage>' in prompt
    assert '<passage number="2" source="expenses.pdf, page 2">' in prompt
    assert prompt.endswith("Question: How much leave?")


def test_citations_map_back_to_file_and_page():
    reply = ModelAnswer(supported=True, answer="60 EUR per day.", citations=[2])
    answer = resolve_citations("Meal limit?", reply, RESULTS)

    assert answer.supported
    assert answer.answer == "60 EUR per day."
    (citation,) = answer.citations
    assert (citation.passage, citation.source, citation.page) == (2, "expenses.pdf", 2)
    assert citation.chunk_id == "expenses.pdf#1"
    assert citation.snippet == "Meals: 60 EUR."


def test_out_of_range_and_duplicate_citations_are_dropped():
    reply = ModelAnswer(supported=True, answer="x", citations=[1, 1, 0, 7])
    answer = resolve_citations("q", reply, RESULTS)
    assert [c.passage for c in answer.citations] == [1]


def test_unsupported_reply_gives_fixed_message_and_no_citations():
    reply = ModelAnswer(supported=False, answer="The passages don't mention pets.", citations=[1])
    answer = resolve_citations("Can I bring my dog?", reply, RESULTS)
    assert not answer.supported
    assert answer.answer == NO_ANSWER
    assert answer.citations == []


def test_answer_without_valid_citations_is_treated_as_unsupported():
    reply = ModelAnswer(supported=True, answer="Probably yes.", citations=[9])
    answer = resolve_citations("q", reply, RESULTS)
    assert not answer.supported
    assert answer.answer == NO_ANSWER


def test_long_snippets_are_truncated():
    long_chunk = Chunk(chunk_id="a#0", source="a.md", text="word " * 100)
    reply = ModelAnswer(supported=True, answer="x", citations=[1])
    answer = resolve_citations("q", reply, [SearchResult(chunk=long_chunk, score=1.0)])
    assert len(answer.citations[0].snippet) == 200
    assert answer.citations[0].snippet.endswith("...")


def test_end_to_end_with_fake_client(handbook):
    index = index_directory(handbook, HashingEmbedder(), chunk_size=300, overlap=0)
    client = FakeAnthropic(
        fake_reply({"supported": True, "answer": "60 EUR per day.", "citations": [1]})
    )

    answer = answer_question("What is the meal limit per day?", index, LLM(client=client), k=2)

    sent = client.calls[0]["messages"][0]["content"]
    assert "Meals are covered up to 60 EUR per day" in sent
    assert answer.supported
    assert answer.citations[0].source == "expenses.pdf"
    assert answer.citations[0].page == 2


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_no_retrieved_passages_means_no_model_call(mode):
    client = FakeAnthropic()
    empty = DocumentIndex.build([], HashingEmbedder())

    answer = answer_question("Anything?", empty, LLM(client=client), mode=mode)

    assert answer.answer == NO_ANSWER
    assert client.calls == []
