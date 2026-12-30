import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from docqa.api import create_app
from docqa.config import Settings
from docqa.llm import LLM
from tests.fakes import FakeAnthropic, HashingEmbedder, OverlapReranker, fake_reply


@pytest.fixture
def settings(tmp_path, handbook):
    return Settings(index_dir=tmp_path / "index", docs_root=handbook.parent)


def make_client(settings, fake=None):
    app = create_app(
        settings,
        embedder=HashingEmbedder(),
        llm=LLM(client=fake or FakeAnthropic()),
        reranker=OverlapReranker(),
    )
    return TestClient(app)


def test_health_before_ingest(settings):
    response = make_client(settings).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "index_loaded": False, "chunks": 0, "sources": []}


def test_ask_before_ingest_is_503(settings):
    response = make_client(settings).post("/ask", json={"question": "Hi?"})
    assert response.status_code == 503


def test_ingest_then_ask(settings):
    fake = FakeAnthropic(
        fake_reply({"supported": True, "answer": "Within 5 minutes.", "citations": [1]})
    )
    client = make_client(settings, fake)

    ingested = client.post("/ingest", json={"path": "docs"})
    assert ingested.status_code == 200
    assert ingested.json()["files"] == 3

    response = client.post("/ask", json={"question": "How fast must a SEV1 be acknowledged?"})
    assert response.status_code == 200
    body = response.json()
    assert body["supported"] is True
    assert body["citations"][0]["source"] == "oncall.md"


def test_ask_with_rerank_mode(settings):
    fake = FakeAnthropic(
        fake_reply({"supported": True, "answer": "Within 5 minutes.", "citations": [1]})
    )
    client = make_client(settings, fake)
    client.post("/ingest", json={"path": "docs"})

    response = client.post(
        "/ask", json={"question": "How fast must a SEV1 be acknowledged?", "mode": "rerank"}
    )

    assert response.status_code == 200
    assert response.json()["citations"][0]["source"] == "oncall.md"


def test_ask_below_threshold_skips_the_model(tmp_path, handbook):
    settings = Settings(index_dir=tmp_path / "index", docs_root=handbook.parent, min_similarity=2.0)
    fake = FakeAnthropic()
    client = make_client(settings, fake)
    client.post("/ingest", json={"path": "docs"})

    response = client.post("/ask", json={"question": "How much annual leave?"})

    assert response.status_code == 200
    assert response.json()["supported"] is False
    assert fake.calls == []


def test_ingesting_again_embeds_only_new_text(settings, handbook):
    embedder = HashingEmbedder()
    client = TestClient(create_app(settings, embedder=embedder, llm=LLM(client=FakeAnthropic())))
    client.post("/ingest", json={"path": "docs"})
    (handbook / "pets.md").write_text("Dogs are welcome on Fridays.", encoding="utf-8")
    embedded = []
    embed = embedder.embed_documents
    embedder.embed_documents = lambda texts: embedded.extend(texts) or embed(texts)

    assert client.post("/ingest", json={"path": "docs"}).json()["files"] == 4

    assert embedded == ["Dogs are welcome on Fridays."]


def test_index_survives_restart(settings):
    make_client(settings).post("/ingest", json={"path": "docs"})
    health = make_client(settings).get("/health").json()
    assert health["index_loaded"] is True
    assert health["sources"] == ["expenses.pdf", "leave.md", "oncall.md"]


def test_starts_with_a_damaged_index_and_can_rebuild_it(settings):
    make_client(settings).post("/ingest", json={"path": "docs"})
    (settings.index_dir / "chunks.json").write_text('{"embedding_model": "te', encoding="utf-8")

    client = make_client(settings)
    assert client.get("/health").json()["index_loaded"] is False
    assert client.post("/ingest", json={"path": "docs"}).status_code == 200


@pytest.mark.parametrize("path", ["..", "../..", "/etc", "docs/../../"])
def test_ingest_refuses_paths_outside_root(settings, path):
    response = make_client(settings).post("/ingest", json={"path": path})
    assert response.status_code == 400


def test_ingest_missing_folder_is_404(settings):
    response = make_client(settings).post("/ingest", json={"path": "nope"})
    assert response.status_code == 404


def test_ingest_folder_without_documents_is_422(settings, handbook):
    (handbook / "empty").mkdir()
    response = make_client(settings).post("/ingest", json={"path": "docs/empty"})
    assert response.status_code == 422


def test_ask_validates_input(settings):
    client = make_client(settings)
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "q", "mode": "magic"}).status_code == 422
    assert client.post("/ask", json={"question": "q", "k": 0}).status_code == 422


def test_llm_failure_is_502(settings):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    fake = FakeAnthropic(error=anthropic.APIConnectionError(request=request))
    client = make_client(settings, fake)
    client.post("/ingest", json={"path": "docs"})

    response = client.post("/ask", json={"question": "How much annual leave?"})

    assert response.status_code == 502
    assert "Anthropic" in response.json()["detail"]
