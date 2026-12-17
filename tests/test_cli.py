import json

import pytest
from typer.testing import CliRunner

from docqa import cli
from docqa.llm import LLM
from tests.fakes import FakeAnthropic, HashingEmbedder, fake_reply

runner = CliRunner()


@pytest.fixture(autouse=True)
def _hashing_embedder(monkeypatch):
    monkeypatch.setattr(cli, "make_embedder", lambda settings: HashingEmbedder())


@pytest.fixture
def index_dir(tmp_path, handbook):
    target = tmp_path / "index"
    result = runner.invoke(cli.app, ["ingest", str(handbook), "--index-dir", str(target)])
    assert result.exit_code == 0, result.output
    assert "Indexed 3 files" in result.output
    return target


def test_search_prints_ranked_passages(index_dir):
    result = runner.invoke(
        cli.app, ["search", "SEV1 page", "--index-dir", str(index_dir), "--mode", "bm25", "-k", "1"]
    )
    assert result.exit_code == 0, result.output
    assert result.output.startswith("1. oncall.md")


def test_ask_prints_answer_and_sources(index_dir, monkeypatch):
    fake = FakeAnthropic(
        fake_reply({"supported": True, "answer": "60 EUR per day.", "citations": [1]})
    )
    monkeypatch.setattr(cli, "LLM", lambda: LLM(client=fake))

    result = runner.invoke(
        cli.app, ["ask", "How much are meals covered per day?", "--index-dir", str(index_dir)]
    )

    assert result.exit_code == 0, result.output
    assert "60 EUR per day." in result.output
    assert "[1] expenses.pdf, page 2" in result.output


def test_ask_json_output(index_dir, monkeypatch):
    fake = FakeAnthropic(fake_reply({"supported": False, "answer": "", "citations": []}))
    monkeypatch.setattr(cli, "LLM", lambda: LLM(client=fake))

    result = runner.invoke(cli.app, ["ask", "Pets?", "--index-dir", str(index_dir), "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["supported"] is False


def test_eval_reports_all_modes(index_dir, tmp_path):
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        '{"question": "How fast must a SEV1 page be acknowledged?", '
        '"expected_source": "oncall.md"}\n',
        encoding="utf-8",
    )
    result = runner.invoke(
        cli.app, ["eval", "--questions", str(questions), "--index-dir", str(index_dir)]
    )
    assert result.exit_code == 0, result.output
    for mode in ("dense", "bm25", "hybrid"):
        assert f"\n{mode}" in result.output


def test_commands_fail_cleanly_without_an_index(tmp_path):
    result = runner.invoke(cli.app, ["search", "anything", "--index-dir", str(tmp_path / "none")])
    assert result.exit_code == 1
    assert "docqa ingest" in result.output


def test_ingest_of_folder_without_documents_fails(tmp_path):
    (tmp_path / "empty").mkdir()
    result = runner.invoke(cli.app, ["ingest", str(tmp_path / "empty")])
    assert result.exit_code == 1
    assert "No .pdf, .md or .txt files" in result.output
