# A judge LLM that is not the answering LLM.
#
# Why: a model grading its own family's answers tends to be too kind to
# them (self-preference bias), and it shares the same blind spots.  So the
# eval can send judge calls (faithfulness, behavior) to a different model,
# set with JUDGE_* env vars (or .env), while the answers still come from the
# app's own LLM_PROVIDER.  Nothing here touches the running app: /chat and
# /research never read these settings.
#
#   JUDGE_PROVIDER=ollama              # or openai_compatible; empty = judge with the answering LLM
#   JUDGE_MODEL=qwen3:8b
#   JUDGE_BASE_URL=                    # default for ollama: OLLAMA_BASE_URL
#   JUDGE_API_KEY=                     # openai_compatible only
#
# The judge always runs at temperature 0: a grader should give the same
# verdict for the same answer, otherwise score changes between runs are
# partly the judge's dice, not the change you made.

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx
from fastapi import HTTPException
from pydantic_settings import BaseSettings, SettingsConfigDict

from config import Settings, settings
from llm import LLMResult, TokenUsage

PROVIDERS = ("ollama", "openai_compatible")


class JudgeSettings(BaseSettings):
    provider: str = ""          # "" = no separate judge
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    label: str = ""             # shown in run files; default "<provider>:<model>"
    # USD per million tokens.  0 + 0 is read as "free" for ollama and as
    # "unknown" for a cloud API, the same rule as the answer cost.
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0
    max_tokens: int = 2048      # a verdict is short; caps a runaway reply
    timeout_s: float = 180.0    # local models on a small GPU are slow
    # Ollama only.  Reasoning models (Qwen3, DeepSeek-R1) think before they
    # answer by default: on an 8 GB GPU that is many seconds per verdict.  Off
    # by default; JUDGE_THINK=true to test whether thinking makes the judge
    # agree with you more.  Models that can't think ignore it.
    think: bool = False

    model_config = SettingsConfigDict(
        env_prefix="JUDGE_",
        env_file=Settings.model_config["env_file"],
        extra="ignore",
    )


@dataclass
class Judge:
    llm: Callable[[list[dict]], Awaitable[LLMResult]]
    label: str
    input_price_per_million: float
    output_price_per_million: float
    prices_known: bool


def load_judge(js: JudgeSettings | None = None) -> Judge | None:
    """The separate judge the JUDGE_* settings describe, or None if unset."""
    js = js or JudgeSettings()
    if not js.provider:
        return None
    if js.provider not in PROVIDERS:
        raise ValueError(f"JUDGE_PROVIDER={js.provider!r}: use one of {', '.join(PROVIDERS)}")
    if not js.model:
        raise ValueError("JUDGE_MODEL must be set when JUDGE_PROVIDER is set")
    if js.provider == "openai_compatible":
        missing = [n for n in ("base_url", "api_key") if not getattr(js, n)]
        if missing:
            raise ValueError(
                "JUDGE_PROVIDER=openai_compatible needs "
                + " and ".join(f"JUDGE_{n.upper()}" for n in missing)
            )
    unpriced = js.input_price_per_million == 0 and js.output_price_per_million == 0
    return Judge(
        llm=_ollama(js) if js.provider == "ollama" else _openai_compatible(js),
        label=js.label or f"{js.provider}:{js.model}",
        input_price_per_million=js.input_price_per_million,
        output_price_per_million=js.output_price_per_million,
        prices_known=not (unpriced and js.provider != "ollama"),
    )


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Drop <think>…</think> blocks some models write before their answer.

    The verdict parsers look for the first {...} in the reply, and reasoning
    text can contain braces of its own.
    """
    return _THINK.sub("", text).strip()


def _ollama(js: JudgeSettings):
    base = js.base_url or settings.ollama_base_url

    async def call(messages: list[dict]) -> LLMResult:
        payload: dict = {
            "model": js.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
            "think": js.think,
        }
        body = await _post(f"{base}/api/chat", payload, {}, js.timeout_s, f"judge ollama:{js.model}")
        prompt, completion = body.get("prompt_eval_count", 0), body.get("eval_count", 0)
        return LLMResult(
            text=strip_thinking(body["message"]["content"] or ""),
            usage=TokenUsage(prompt, completion, prompt + completion),
        )

    return call


def _openai_compatible(js: JudgeSettings):
    async def call(messages: list[dict]) -> LLMResult:
        payload: dict = {"model": js.model, "messages": messages, "temperature": 0}
        if js.max_tokens > 0:
            payload["max_tokens"] = js.max_tokens
        headers = {"Authorization": f"Bearer {js.api_key}", "Content-Type": "application/json"}
        body = await _post(
            f"{js.base_url.rstrip('/')}/chat/completions", payload, headers, js.timeout_s,
            f"judge {js.label or js.model}",
        )
        choice = body["choices"][0]
        return LLMResult(
            text=strip_thinking(choice["message"].get("content") or ""),
            usage=TokenUsage.from_dict(body.get("usage")),
            truncated=choice.get("finish_reason") == "length",
        )

    return call


async def _post(url: str, payload: dict, headers: dict, timeout: float, who: str) -> dict:
    # Errors become HTTPException, like llm.py's, because the judge functions
    # in metrics.py turn exactly that into a recorded judge error instead of
    # crashing the whole run.
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(url, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, f"{who} did not answer within {timeout:g}s (JUDGE_TIMEOUT_S)") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, f"cannot reach {who} at {url}: {exc}") from exc
    if r.status_code != 200:
        raise HTTPException(502, f"{who} returned {r.status_code}: {r.text[:500]}")
    return r.json()
