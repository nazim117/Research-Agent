# LLM client — provider-agnostic chat completion.
#
# Two backends are supported:
#   ollama            — local Ollama HTTP server (default; zero cloud egress)
#   openai_compatible — any OpenAI-compatible /chat/completions endpoint
#                       (GitHub Models, DeepSeek, OpenAI, etc.) configured via
#                       OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL env vars
#
# Provider is fixed at deploy time via LLM_PROVIDER.  End users cannot override
# which model sees their data — that decision belongs to the admin who deploys
# the service.

import dataclasses
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import httpx
from fastapi import HTTPException

from config import settings

log = logging.getLogger(__name__)

# ─── Result types ──────────────────────────────────────────────────────────────

@dataclass
class TokenUsage:
    """Token counts for one completion, normalised to OpenAI field names."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_dict(cls, d: dict | None) -> "TokenUsage":
        d = d or {}
        return cls(
            prompt_tokens=d.get("prompt_tokens", 0),
            completion_tokens=d.get("completion_tokens", 0),
            total_tokens=d.get("total_tokens", 0),
        )


@dataclass
class LLMResult:
    """A completion's reply text plus the tokens it cost.

    truncated is True when the model stopped because it hit the output-token
    cap (finish_reason "length"), so the text may end mid-sentence.
    """
    text: str
    usage: TokenUsage = dataclasses.field(default_factory=TokenUsage)
    truncated: bool = False
    # What a reasoning model thought before the reply, "" for other models.  To
    # show the user only: it is no part of the answer and never goes back to the model.
    thinking: str = ""


# Some servers leave the thinking in the text, in front of the reply.  Mistral's
# models write [THINK] where most others write <think>.
_THINK_TAG = re.compile(r"\s*(?:<think>(.*?)(?:</think>|\Z)|\[THINK\](.*?)(?:\[/THINK\]|\Z))", re.DOTALL)


def _split_thinking(message: dict) -> tuple[str, str]:
    """(reply, thinking) from a provider's message, whichever way it sends them:
    Ollama "thinking", DeepSeek "reasoning_content", Groq and OpenRouter
    "reasoning".  A model that doesn't think sends none of them."""
    reply = message.get("content") or ""      # null when the cap ran out first
    thinking = next((t for key in ("thinking", "reasoning_content", "reasoning")
                     if isinstance(t := message.get(key), str) and t.strip()), "")
    if not thinking and (tag := _THINK_TAG.match(reply)):
        thinking, reply = tag[1] or tag[2] or "", reply[tag.end():].lstrip()
    return reply, thinking.strip()


# ─── Agent replies ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _AgentReply:
    schema: dict | None     # the JSON the reply must be, or None for plain text


_agent_reply: ContextVar[_AgentReply | None] = ContextVar("agent_reply", default=None)


@contextmanager
def agent_reply(schema: dict | None = None) -> Iterator[None]:
    """Marks the LLM calls made inside as replies in the agent loop.

    Ollama then writes only JSON that fits `schema` (its structured outputs),
    and at most OLLAMA_AGENT_MAX_TOKENS.  openai_compatible ignores both: not
    every provider behind it supports schemas, and it has LLM_MAX_TOKENS.

    A context variable instead of an argument, because the loop gets its LLM as
    a plain messages-in function that others wrap (deep research's budget, the
    evals, the tests).
    """
    token = _agent_reply.set(_AgentReply(schema))
    try:
        yield
    finally:
        _agent_reply.reset(token)


# ─── Backend implementations ──────────────────────────────────────────────────

async def _chat_ollama(messages: list[dict]) -> LLMResult:
    """Call Ollama /api/chat.

    Inside agent_reply(), the reply is limited in form and length.  One that
    hits the limit is asked for again, once: without thinking, which is what
    usually runs on, and with twice the room, so a long answer still fits.
    """
    options = {"num_ctx": settings.ollama_num_ctx} if settings.ollama_num_ctx else {}
    payload = {
        "model": settings.ollama_chat_model,
        "messages": messages,
        "stream": False,
        # By default Ollama drops the oldest messages without a word when they
        # don't fit, so an agent loop would lose the question and the first
        # search results.  An error is better.
        "truncate": False,
        "shift": False,
        "options": options,
    }
    wanted = _agent_reply.get()
    if wanted is not None and wanted.schema is not None:
        payload["format"] = wanted.schema
    cap = settings.ollama_agent_max_tokens if wanted is not None else 0
    if cap <= 0:
        reply = await _post_ollama(payload)
        if reply.truncated and not reply.text:
            raise _out_of_context()
        return reply

    first = await _post_ollama({**payload, "options": {**options, "num_predict": cap}})
    if not first.truncated:
        return first
    log.warning("Ollama reply cut off after %s tokens, trying once more without thinking",
                first.usage.completion_tokens)
    second = await _post_ollama(
        {**payload, "options": {**options, "num_predict": 2 * cap}, "think": False}
    )
    if second.truncated and second.usage.completion_tokens < 2 * cap:
        raise _out_of_context()       # it wasn't the cap that stopped it
    if second.truncated:
        raise HTTPException(
            502,
            f"{settings.ollama_chat_model} did not finish its reply within {cap} tokens, nor "
            f"within {2 * cap} without thinking.  If it needs more room, raise "
            "OLLAMA_AGENT_MAX_TOKENS.",
        )
    a, b = first.usage, second.usage
    return dataclasses.replace(second, usage=TokenUsage(
        a.prompt_tokens + b.prompt_tokens,
        a.completion_tokens + b.completion_tokens,
        a.total_tokens + b.total_tokens,
    ))


def _out_of_context() -> HTTPException:
    return HTTPException(
        502,
        f"{settings.ollama_chat_model} ran out of context before it finished its reply. "
        f"Raise OLLAMA_NUM_CTX (now {settings.ollama_num_ctx}), which takes more memory.",
    )


async def _post_ollama(payload: dict) -> LLMResult:
    """One /api/chat request.  truncated is True when the model was stopped
    before it was done.

    Ollama returns token counts as prompt_eval_count / eval_count.
    We normalise these to the OpenAI field names so callers see a uniform shape.
    """
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
            r = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
    except httpx.TimeoutException as exc:
        raise HTTPException(
            504,
            f"Ollama did not answer within {settings.llm_timeout_s:g}s. "
            "Large local models may need a larger LLM_TIMEOUT_S.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            502, f"Cannot reach Ollama at {settings.ollama_base_url}: {exc}"
        ) from exc
    if r.status_code != 200 and "context" in r.text.lower():
        # "the prompt is longer than the context length", "Context size has been exceeded"
        raise HTTPException(
            502,
            f"The conversation and its sources are too long for {settings.ollama_chat_model}. "
            f"Raise OLLAMA_NUM_CTX (now {settings.ollama_num_ctx}), which takes more memory.",
        )
    if r.status_code != 200:
        raise HTTPException(502, f"Ollama returned {r.status_code}: {r.text}")

    body = r.json()
    reply, thinking = _split_thinking(body["message"])

    # Ollama nests token counts at the top level of the response.
    # prompt_eval_count is the number of tokens in the input (prompt + history).
    # eval_count is the number of tokens generated by the model (completion).
    usage = {
        "prompt_tokens": body.get("prompt_eval_count", 0),
        "completion_tokens": body.get("eval_count", 0),
        "total_tokens": body.get("prompt_eval_count", 0) + body.get("eval_count", 0),
    }
    return LLMResult(reply, TokenUsage.from_dict(usage), body.get("done_reason") == "length", thinking)


async def _chat_openai_compatible(messages: list[dict]) -> LLMResult:
    """Call any OpenAI-compatible /chat/completions endpoint.

    The usage is the API's own; truncated is True when the output-token cap was hit.
    """
    payload = {
        "model": settings.openai_model,
        "messages": messages,
    }
    # LLM_MAX_TOKENS=0 sends no cap, leaving the provider's default in charge.
    if settings.llm_max_tokens > 0:
        payload["max_tokens"] = settings.llm_max_tokens
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    label = settings.openai_provider_label
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
            r = await client.post(
                f"{settings.openai_base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(
            504,
            f"{label} did not answer within {settings.llm_timeout_s:g}s. "
            "Long or reasoning-heavy replies may need a larger LLM_TIMEOUT_S.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, f"Cannot reach {label}: {exc}") from exc
    if r.status_code != 200:
        raise HTTPException(502, f"{label} returned {r.status_code}: {r.text}")

    body = r.json()
    choice = body["choices"][0]
    reply, thinking = _split_thinking(choice["message"])
    truncated = choice.get("finish_reason") == "length"
    if truncated and not reply:
        # The whole budget went on reasoning.  Returning "" would look like a
        # model that chose to say nothing; say what actually happened.
        raise HTTPException(
            502,
            f"{label} used all {settings.llm_max_tokens} output tokens before "
            "writing a reply (reasoning models spend tokens thinking first). "
            "Raise LLM_MAX_TOKENS.",
        )
    if truncated:
        log.warning("LLM reply cut off at the %s-token cap", settings.llm_max_tokens)

    # The usage field is always present in conformant OpenAI-compatible APIs.
    # We default to 0 for any missing subfield rather than crashing so that
    # non-standard providers that omit usage don't break the request.
    raw_usage = body.get("usage") or {}
    usage = {
        "prompt_tokens": raw_usage.get("prompt_tokens", 0),
        "completion_tokens": raw_usage.get("completion_tokens", 0),
        "total_tokens": raw_usage.get("total_tokens", 0),
    }
    return LLMResult(reply, TokenUsage.from_dict(usage), truncated, thinking)


# ─── Dispatcher ───────────────────────────────────────────────────────────────

async def chat_with_usage(messages: list[dict]) -> LLMResult:
    """Route a chat completion to the backend fixed in LLM_PROVIDER.

    Args:
        messages: Full conversation history as {"role", "content"} dicts.
                  The entire history must be sent — LLMs are stateless.

    Returns:
        LLMResult with the assistant reply and its token usage.

    Raises:
        HTTPException(500): Unknown LLM_PROVIDER value (config bug).
        HTTPException(502): Backend unreachable or returned an error.
    """
    p = settings.llm_provider
    if p == "ollama":
        return await _chat_ollama(messages)
    if p == "openai_compatible":
        return await _chat_openai_compatible(messages)
    raise HTTPException(
        500,
        f"Unknown LLM_PROVIDER {p!r}. Valid options: ollama, openai_compatible. "
        "Fix the LLM_PROVIDER env var and restart.",
    )


async def chat(messages: list[dict]) -> str:
    """Like chat_with_usage, but returns only the reply text.

    Kept for callers that don't care about token counts (briefing,
    flashcards, transcript extraction, standup).
    """
    return (await chat_with_usage(messages)).text


# ─── Startup validation ────────────────────────────────────────────────────────

def validate_llm_config() -> None:
    """Fail fast at startup if the LLM config is incomplete.

    Called from the FastAPI lifespan hook before the server begins accepting
    requests.  Raises RuntimeError with a clear message so the admin knows
    exactly which env var is missing.
    """
    p = settings.llm_provider
    if p == "ollama":
        if not settings.ollama_chat_model:
            raise RuntimeError(
                "OLLAMA_CHAT_MODEL must not be empty when LLM_PROVIDER=ollama"
            )
    elif p == "openai_compatible":
        for field in ("openai_base_url", "openai_api_key", "openai_model"):
            if not getattr(settings, field):
                raise RuntimeError(
                    f"{field.upper()} must be set when LLM_PROVIDER=openai_compatible"
                )
    else:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER {p!r}. Valid options: ollama, openai_compatible"
        )
