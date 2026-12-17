"""The only module that calls the Anthropic API.

Everything else depends on `LLM.structured`, so tests can swap in a fake
client and check exactly what would have been sent.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Literal, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
MAX_TOKENS = 16_000
# If the requested model declines for policy reasons, the API re-runs the same
# request on a fallback model inside the same call instead of just stopping.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

Effort = Literal["low", "medium", "high"]
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """A model call failed in a way the user should see as a message, not a traceback."""


class RefusalError(LLMError):
    pass


class LLM:
    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str | None = None,
        effort: Effort = "medium",
    ):
        if client is None:
            client = anthropic.Anthropic()
            # The SDK only notices missing credentials once a request is made,
            # and then as a bare TypeError. Fail early with a clearer message.
            if not (client.api_key or client.auth_token or client.credentials):
                raise LLMError(
                    "No Anthropic credentials found. Set ANTHROPIC_API_KEY (see .env.example)."
                )
        self._client = client
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        self.effort = effort

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        """Ask for a reply that matches `schema`'s JSON schema and validate it.

        We use `create` with `output_config.format` rather than the SDK's
        `parse` helper because `parse` validates the JSON while building the
        response object, so a refusal or a truncated reply surfaces as a
        validation error before we get to look at `stop_reason`.
        """
        try:
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={
                    "effort": self.effort,
                    "format": {
                        "type": "json_schema",
                        "schema": anthropic.transform_schema(schema),
                    },
                },
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        # The SDK has already retried connection errors, 429s and 5xx by now.
        except anthropic.AuthenticationError as exc:
            raise LLMError("The Anthropic API rejected the credentials.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Rate limited by the Anthropic API. Try again shortly.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API.") from exc

        text = _reply_text(response)
        try:
            return schema.model_validate_json(text)
        except ValidationError as exc:
            raise LLMError(f"The model's reply didn't match the {schema.__name__} schema.") from exc


def _reply_text(response: Any) -> str:
    if response.stop_reason == "refusal":
        details = response.stop_details
        reason = details and (details.explanation or details.category)
        raise RefusalError(f"The model declined to answer: {reason or 'no reason given'}")
    if response.stop_reason in ("max_tokens", "model_context_window_exceeded"):
        raise LLMError(f"The reply was cut off ({response.stop_reason}).")
    if response.stop_reason != "end_turn":
        raise LLMError(f"Unexpected stop_reason: {response.stop_reason!r}")

    if any(block.type == "fallback" for block in response.content):
        log.info("Request was served by fallback model %s", response.model)
    # Thinking blocks come before the text, so pick text blocks by type.
    texts = [block.text for block in response.content if block.type == "text"]
    if not texts:
        raise LLMError("The model's reply contained no text.")
    return "".join(texts)
