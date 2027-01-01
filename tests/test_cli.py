import io
import json
import sys

import pytest
from typer.testing import CliRunner

from docqa import cli
from docqa.llm import LLM
from tests.fakes import FakeAnthropic, HashingEmbedder, OverlapReranker, fake_reply

runner = CliRunner()


@pytest.fixture(autouse=True)
def _offline_models(monkeypatch):
    monkeypatch.setattr(cli, "make_embedder", lambda settings: HashingEmbedder())
    monkeypatch.setattr(cli, "make_reranker", lambda settings: OverlapReranker())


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


def test_search_names_the_other_files_with_the_same_text(tmp_path, handbook):
    (handbook / "oncall (1).md").write_bytes((handbook / "oncall.md").read_bytes())
    target = str(tmp_path / "index")
    runner.invoke(cli.app, ["ingest", str(handbook), "--index-dir", target])
    result = runner.invoke(
        cli.app, ["search", "SEV1 page", "--index-dir", target, "--mode", "bm25"]
    )
    assert result.output.count("SEV1") == 1
    assert "1. oncall (1).md" in result.output
    assert "same text in oncall.md" in result.output


def test_redirected_output_is_utf8(tmp_path, handbook, monkeypatch):
    # On Windows, `docqa search ... > out.txt` gives Python a cp1252 stdout, which used to
    # crash on the first passage with a character outside that code page.
    (handbook / "lodz.md").write_text("Office in Łódź: Monday → Friday.", encoding="utf-8")
    target = str(tmp_path / "index")
    runner.invoke(cli.app, ["ingest", str(handbook), "--index-dir", target])
    written = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(written, encoding="cp1252"))

    cli.app(["search", "Łódź office", "--index-dir", target, "-k", "1"], standalone_mode=False)

    sys.stdout.flush()
    assert "Office in Łódź: Monday → Friday." in written.getvalue().decode("utf-8")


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
    for mode in ("dense", "bm25", "hybrid", "rerank"):
        assert f"\n{mode}" in result.output
    assert "reranker: test/overlap" in result.output
    # No unanswerable questions in the file, so there is nothing to report for the gate.
    assert "answerability gate" not in result.output


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (
            '{"question": "SEV1?", "expected_source": "on-call.md"}',
            "on-call.md (is that oncall.md?)",
        ),
        ('{"question": "Pension?", "answerable": false}', "No answerable questions"),
        ('{"question": "SEV1?"', "q.jsonl, line 1"),
    ],
)
def test_eval_explains_a_question_file_it_cannot_score(index_dir, tmp_path, line, message):
    questions = tmp_path / "q.jsonl"
    questions.write_text(line + "\n", encoding="utf-8")
    result = runner.invoke(
        cli.app, ["eval", "--questions", str(questions), "--index-dir", str(index_dir)]
    )
    assert result.exit_code == 1
    assert message in result.output
    assert "hit@1" not in result.output


def test_eval_reports_the_gate(index_dir, tmp_path):
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        '{"question": "How fast must a SEV1 page be acknowledged?", '
        '"expected_source": "oncall.md"}\n'
        '{"question": "Is there a staff pension scheme?", "answerable": false}\n',
        encoding="utf-8",
    )
    result = runner.invoke(
        cli.app,
        [
            "eval",
            "--questions",
            str(questions),
            "--index-dir",
            str(index_dir),
            "--min-similarity",
            "2",
            "--show-misses",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "2 questions (1 answerable, 1 unanswerable)" in result.output
    # Cosine similarity never exceeds 1, so a threshold of 2 refuses everything.
    assert "unanswerable caught         1/1" in result.output
    assert "answerable wrongly refused  1/1" in result.output
    assert "[gate] refused answerable" in result.output


def test_ask_refuses_below_the_configured_threshold(index_dir, monkeypatch):
    fake = FakeAnthropic()
    monkeypatch.setattr(cli, "LLM", lambda: LLM(client=fake))
    monkeypatch.setenv("DOCQA_MIN_SIMILARITY", "2")

    result = runner.invoke(cli.app, ["ask", "Pets?", "--index-dir", str(index_dir)])

    assert result.exit_code == 0, result.output
    assert "couldn't find an answer" in result.output
    assert fake.calls == []


def test_commands_fail_cleanly_without_an_index(tmp_path):
    result = runner.invoke(cli.app, ["search", "anything", "--index-dir", str(tmp_path / "none")])
    assert result.exit_code == 1
    assert "docqa ingest" in result.output


def test_ingest_of_folder_without_documents_fails(tmp_path):
    (tmp_path / "empty").mkdir()
    result = runner.invoke(cli.app, ["ingest", str(tmp_path / "empty")])
    assert result.exit_code == 1
    assert "No .pdf, .docx, .md or .txt files" in result.output


def test_ingest_explains_a_chunk_size_below_the_overlap(tmp_path, handbook):
    # 120 is allowed for --chunk-size, but the default overlap is 150.
    target = tmp_path / "index"
    args = ["ingest", str(handbook), "--index-dir", str(target), "--chunk-size", "120"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 1
    assert "--overlap (150) must be smaller than --chunk-size (120)" in result.output

    assert runner.invoke(cli.app, [*args, "--overlap", "20"]).exit_code == 0


def test_ingest_again_reports_unchanged_chunks(index_dir, handbook):
    args = ["ingest", str(handbook), "--index-dir", str(index_dir)]
    again = runner.invoke(cli.app, args)
    assert again.exit_code == 0, again.output
    assert "chunks were unchanged and not embedded again" in again.output

    rebuilt = runner.invoke(cli.app, [*args, "--rebuild"])
    assert rebuilt.exit_code == 0, rebuilt.output
    assert "unchanged" not in rebuilt.output


def test_ingest_replaces_a_damaged_index(index_dir, handbook):
    (index_dir / "chunks.json").write_text("{", encoding="utf-8")
    result = runner.invoke(cli.app, ["ingest", str(handbook), "--index-dir", str(index_dir)])
    assert result.exit_code == 0, result.output
    assert "Indexed 3 files" in result.output
