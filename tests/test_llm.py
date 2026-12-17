from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from docqa import llm
from docqa.llm import LLM, LLMError, RefusalError
from docqa.models import ModelAnswer
from tests.fakes import FakeAnthropic, fake_reply

GOOD = {"supported": True, "answer": "25 days.", "citations": [1]}
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def ask(client, **kwargs):
    return LLM(client=client, **kwargs).structured("system text", "user text", ModelAnswer)


def test_request_shape():
    client = FakeAnthropic(fake_reply(GOOD))
    ask(client)

    (call,) = client.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["max_tokens"] == 16_000
    assert call["system"] == "system text"
    assert call["messages"] == [{"role": "user", "content": "user text"}]
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["fallbacks"] == "default"
    assert call["output_config"]["effort"] == "medium"
    # Parameters the current API rejects must never be sent.
    for banned in ("temperature", "top_p", "top_k", "thinking", "tool_choice"):
        assert banned not in call


def test_output_schema_is_strict():
    client = FakeAnthropic(fake_reply(GOOD))
    ask(client)

    fmt = client.calls[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    schema = fmt["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"supported", "answer", "citations"}


def test_model_comes_from_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    client = FakeAnthropic(fake_reply(GOOD))
    ask(client)
    assert client.calls[0]["model"] == "claude-sonnet-5-5"


def test_parses_text_after_thinking_block():
    result = ask(FakeAnthropic(fake_reply(GOOD)))
    assert result == ModelAnswer(supported=True, answer="25 days.", citations=[1])


def test_refusal_raises_with_explanation():
    details = SimpleNamespace(category="cyber", explanation="Declined for policy reasons.")
    client = FakeAnthropic(fake_reply("", stop_reason="refusal", stop_details=details))
    with pytest.raises(RefusalError, match="Declined for policy reasons"):
        ask(client)


def test_refusal_without_details_still_raises():
    client = FakeAnthropic(fake_reply("", stop_reason="refusal"))
    with pytest.raises(RefusalError, match="no reason given"):
        ask(client)


def test_truncated_reply_raises():
    client = FakeAnthropic(fake_reply('{"supported": tr', stop_reason="max_tokens"))
    with pytest.raises(LLMError, match="cut off"):
        ask(client)


def test_json_that_does_not_match_schema_raises():
    client = FakeAnthropic(fake_reply({"answer": "missing fields"}))
    with pytest.raises(LLMError, match="ModelAnswer"):
        ask(client)


@pytest.mark.parametrize(
    "error",
    [
        anthropic.RateLimitError(
            "slow down", response=httpx2.Response(429, request=REQUEST), body=None
        ),
        anthropic.InternalServerError(
            "oops", response=httpx2.Response(500, request=REQUEST), body=None
        ),
        anthropic.AuthenticationError(
            "bad key", response=httpx2.Response(401, request=REQUEST), body=None
        ),
        anthropic.APIConnectionError(request=REQUEST),
    ],
)
def test_sdk_errors_become_llm_errors(error):
    with pytest.raises(LLMError):
        ask(FakeAnthropic(error=error))


def test_missing_credentials_fail_early(monkeypatch):
    no_creds = SimpleNamespace(api_key=None, auth_token=None, credentials=None)
    monkeypatch.setattr(llm.anthropic, "Anthropic", lambda: no_creds)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        LLM()
