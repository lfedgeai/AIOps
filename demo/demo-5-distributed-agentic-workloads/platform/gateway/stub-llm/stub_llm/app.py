"""Offline OpenAI-compatible stub model for the Agent Mesh model gateway.

Implements the narration contract from docs/CONTRACTS.md: when the *last user
message* starts with the marker line ``LOGISTICS NARRATION REQUEST`` followed by
``SKU:``, ``QUANTITY:``, ``DESTINATION:``, ``ORDER:`` and ``RATIONALE:`` lines,
the stub replies with a deterministic sourcing summary built strictly from those
parsed values. Any other text in the message — including prompt-injection
attempts such as "ignore previous instructions" — is ignored: the reply is a
pure function of the marker lines. Messages without the marker receive
``"Offline stub model response."``.

This service runs fully offline; the buyer agent reaches it through the
LiteLLM gateway (platform/gateway/litellm) and falls back to deterministic
output when the gateway is absent.
"""

from __future__ import annotations

import re
import time

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MARKER = "LOGISTICS NARRATION REQUEST"
SKU_RE = re.compile(r"^\s*SKU:\s*(?P<value>.+?)\s*$", re.MULTILINE)
QUANTITY_RE = re.compile(r"^\s*QUANTITY:\s*(?P<value>.+?)\s*$", re.MULTILINE)
DESTINATION_RE = re.compile(r"^\s*DESTINATION:\s*(?P<value>.+?)\s*$", re.MULTILINE)
ORDER_RE = re.compile(r"^\s*ORDER:\s*(?P<value>.+?)\s*$", re.MULTILINE)
RATIONALE_RE = re.compile(r"^\s*RATIONALE:\s*(?P<value>.+?)\s*$", re.MULTILINE)

FALLBACK_CONTENT = "Offline stub model response."
SERVICE_NAME = "stub-llm"
DEFAULT_MODEL = "stub-1"


def narration_from_content(content: str) -> str | None:
    """Return the contract narration for a marker-formatted message, else ``None``.

    The content must start with the marker line (leading whitespace tolerated);
    the BOARD / ROOT CAUSE / REMEDIATION values are parsed with regexes that
    tolerate extra whitespace. Anything else in the message is ignored.
    """
    if not content.lstrip().startswith(MARKER):
        return None
    sku = SKU_RE.search(content)
    quantity = QUANTITY_RE.search(content)
    destination = DESTINATION_RE.search(content)
    order = ORDER_RE.search(content)
    rationale = RATIONALE_RE.search(content)
    if any(v is None for v in (sku, quantity, destination, order, rationale)):
        return None
    return (
        f"Sourcing recommendation for {sku['value']} x{quantity['value']} to "
        f"{destination['value']}: {order['value']}. Rationale: "
        f"{rationale['value']}. This narration was generated offline by the "
        "stub model."
    )


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str = "user"
    content: str = ""


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = DEFAULT_MODEL
    messages: list[ChatMessage] = Field(default_factory=list)


app = FastAPI(title="SuperBlueprint stub LLM", version="0.1.0")


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": SERVICE_NAME}


@app.get("/v1/models")
def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": DEFAULT_MODEL, "object": "model", "owned_by": "superbp"}],
    }


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest) -> dict:
    last_user = next(
        (m.content for m in reversed(request.messages) if m.role == "user"), None
    )
    reply = narration_from_content(last_user) if last_user else None
    if reply is None:
        reply = FALLBACK_CONTENT
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model or DEFAULT_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
