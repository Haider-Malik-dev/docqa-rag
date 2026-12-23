import pytest

from tests.fakes import write_pdf


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # A developer's .env or shell shouldn't change what the tests see.
    for name in (
        "LLM_MODEL",
        "DOCQA_INDEX_DIR",
        "DOCQA_EMBED_MODEL",
        "DOCQA_RERANK_MODEL",
        "DOCQA_DOCS_ROOT",
        "DOCQA_MIN_SIMILARITY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("docqa.config.load_dotenv", lambda: None)


@pytest.fixture
def handbook(tmp_path):
    """A tiny document folder: two Markdown files and one PDF."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text(
        "# Leave\n\nFull-time employees get 25 days of annual leave per year.\n\n"
        "Unused days can be carried over until 31 March.",
        encoding="utf-8",
    )
    (docs / "oncall.md").write_text(
        "# On-call\n\nA SEV1 page must be acknowledged within 5 minutes.",
        encoding="utf-8",
    )
    write_pdf(
        docs / "expenses.pdf",
        ["Expenses policy overview", "Meals are covered up to 60 EUR per day when travelling."],
    )
    return docs
