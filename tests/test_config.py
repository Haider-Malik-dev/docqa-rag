import pytest

from docqa.config import DEFAULT_EMBED_MODEL, DEFAULT_MIN_SIMILARITY, Settings


def test_gate_threshold_defaults_to_the_tuned_value_for_the_default_model():
    settings = Settings.from_env()
    assert settings.embed_model == DEFAULT_EMBED_MODEL
    assert settings.min_similarity == DEFAULT_MIN_SIMILARITY


def test_gate_is_off_by_default_for_other_embedding_models(monkeypatch):
    # Cosine similarities from another model are on a different scale.
    monkeypatch.setenv("DOCQA_EMBED_MODEL", "some/other-model")
    assert Settings.from_env().min_similarity == 0.0


@pytest.mark.parametrize(("value", "expected"), [("0.4", 0.4), ("0", 0.0)])
def test_gate_threshold_from_env(monkeypatch, value, expected):
    monkeypatch.setenv("DOCQA_MIN_SIMILARITY", value)
    assert Settings.from_env().min_similarity == expected


def test_rerank_model_from_env(monkeypatch):
    monkeypatch.setenv("DOCQA_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2")
    assert Settings.from_env().rerank_model == "Xenova/ms-marco-MiniLM-L-12-v2"
