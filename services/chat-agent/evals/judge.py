# A judge that is not the answering LLM.
#
# Why: a model grading its own family's answers tends to be too kind to
# them (self-preference bias), and it shares the same blind spots.  So the
# eval can send judge calls (faithfulness, behavior) to a different model,
# set with JUDGE_* env vars (or .env), while the answers still come from the
# app's own LLM_PROVIDER.  Nothing here touches the running app: /chat and
# /research never read these settings.
#
#   JUDGE_PROVIDER=ollama              # ollama | openai_compatible | gemini_decision | ollama_decision;
#                                      # empty = answering LLM
#   JUDGE_MODEL=qwen3:8b
#   JUDGE_BASE_URL=                    # default for both ollama ones: OLLAMA_BASE_URL; unused by gemini_decision
#   JUDGE_API_KEY=                     # cloud providers only
#
# Two kinds of judge:
#
# - Chat judges (ollama, openai_compatible) get the same prompts as the
#   default judge: they write JSON verdicts.  They run at temperature 0, so
#   the same answer gets the same verdict.
# - Decision models (gemini_decision, e.g. gemini-decision-2, and the local
#   ones Ollama serves: ollama_decision, e.g. nimble) don't write text at
#   all.  They take material plus yes/no questions and return the
#   probability of "yes".  They can't split an answer into claims, so a
#   chat model lists the claims (the answering LLM: listing is not judging)
#   and the decision model checks each one against the excerpts.
#
# JUDGE_SOURCE_* (same names) gives faithfulness a judge of its own; the
# other checks stay with the JUDGE_* judge, or the answering LLM.

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import HTTPException
from pydantic_settings import BaseSettings, SettingsConfigDict

from config import Settings, settings
from evals import metrics
from llm import LLMResult, TokenUsage

PROVIDERS = ("ollama", "openai_compatible", "gemini_decision", "ollama_decision")
DECISION_PROVIDERS = ("gemini_decision", "ollama_decision")
LOCAL_PROVIDERS = ("ollama", "ollama_decision")      # free, so a price of 0 is known
SOURCE_PREFIX = "JUDGE_SOURCE_"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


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
    # Caps a runaway reply.  Not small: reasoning models (DeepSeek, Qwen3)
    # think before the verdict and the thinking counts, so 2048 left long
    # answers with no verdict at all.  Same default as LLM_MAX_TOKENS.
    max_tokens: int = 8192
    timeout_s: float = 180.0    # local models on a small GPU are slow
    # Ollama only.  Reasoning models (Qwen3, DeepSeek-R1) think before they
    # answer by default: on an 8 GB GPU that is many seconds per verdict.  Off
    # by default; JUDGE_THINK=true to test whether thinking makes the judge
    # agree with you more.  Models that can't think ignore it.
    think: bool = False
    # How many times to wait and retry when a cloud API says "too many
    # requests" (429) or "overloaded" (503).  Free tiers limit requests per
    # minute, so a run of ~30 judge calls can trip it; waiting fixes that.
    max_retries: int = 6
    # Decision models only: a claim counts as supported, and a behavior rule
    # as passed, when P(yes) is at least this.  Decision models return
    # calibrated probabilities, so this is a real knob: raise it to make the
    # judge stricter.
    threshold: float = 0.5

    model_config = SettingsConfigDict(
        env_prefix="JUDGE_",
        env_file=Settings.model_config["env_file"],
        extra="ignore",
    )


# ─── Scorers: what the runner calls to judge one answer ──────────────────────

class ChatScorer:
    """Judges with a chat LLM, using the prompts in metrics.py."""

    def __init__(self, llm: Callable[[list[dict]], Awaitable[LLMResult]]):
        self.llm = llm

    async def faithfulness(self, context: Sequence[str], answer: str) -> metrics.Faithfulness:
        return await metrics.judge_faithfulness(self.llm, context, answer)

    async def behavior(self, question: str, expected: str, context: Sequence[str],
                       answer: str) -> metrics.Behavior:
        return await metrics.judge_behavior(self.llm, question, expected, context, answer)

    async def correctness(self, question: str, reference: str, answer: str) -> metrics.Correctness:
        return await metrics.judge_correctness(self.llm, question, reference, answer)


def as_scorer(judge_or_llm: Any) -> Any:
    """A scorer as is; a bare chat callable (the answering LLM) wrapped in a ChatScorer."""
    if hasattr(judge_or_llm, "faithfulness"):
        return judge_or_llm
    return ChatScorer(one_at_a_time(judge_or_llm) if settings.llm_provider == "ollama" else judge_or_llm)


def one_at_a_time(fn):
    """`fn`, but a second call waits until the first is done.

    The runner grades answers in parallel.  A model on your own GPU gains
    nothing from that, and the time a request waits in Ollama's queue would
    count toward its timeout.
    """
    lock = asyncio.Lock()

    async def call(*args):
        async with lock:
            return await fn(*args)

    return call


@dataclass
class Judge:
    scorer: Any                 # ChatScorer | DecisionScorer
    label: str
    input_price_per_million: float
    output_price_per_million: float
    prices_known: bool
    llm: Callable[[list[dict]], Awaitable[LLMResult]] | None = None   # chat judges only


def load_source_judge(claims_llm=None) -> Judge | None:
    """The judge of faithfulness alone, from JUDGE_SOURCE_*, or None if unset.

    The same settings as JUDGE_*, with that prefix.  Checking claims against
    excerpts and comparing an answer with the reference are different jobs,
    and the best model for one isn't the best for the other (evals/README.md).
    """
    return load_judge(JudgeSettings(_env_prefix=SOURCE_PREFIX), claims_llm, SOURCE_PREFIX)


def load_judge(js: JudgeSettings | None = None, claims_llm=None, prefix: str = "JUDGE_") -> Judge | None:
    """The separate judge the JUDGE_* settings describe, or None if unset.

    claims_llm: the chat LLM that lists an answer's claims for a decision
    model (the runner passes the answering LLM).
    prefix: the settings' prefix, for the error messages.
    """
    js = js or JudgeSettings()
    if not js.provider:
        if js.model:
            # Half a setting would silently leave the work to another judge.
            raise ValueError(f"{prefix}MODEL is set but {prefix}PROVIDER is not")
        return None
    if js.provider not in PROVIDERS:
        raise ValueError(f"{prefix}PROVIDER={js.provider!r}: use one of {', '.join(PROVIDERS)}")
    if not js.model:
        raise ValueError(f"{prefix}MODEL must be set when {prefix}PROVIDER is set")
    needs = {"openai_compatible": ("base_url", "api_key"), "gemini_decision": ("api_key",)}
    missing = [n for n in needs.get(js.provider, ()) if not getattr(js, n)]
    if missing:
        raise ValueError(
            f"{prefix}PROVIDER={js.provider} needs " + " and ".join(f"{prefix}{n.upper()}" for n in missing)
        )
    if js.provider in DECISION_PROVIDERS and claims_llm is None:
        raise ValueError("a decision-model judge needs a chat LLM to list the claims")

    llm = None
    if js.provider == "ollama":
        llm = one_at_a_time(_ollama(js))
    elif js.provider == "openai_compatible":
        llm = _openai_compatible(js)
    if llm:
        scorer = ChatScorer(llm)
    else:
        decide = one_at_a_time(_ollama_decide(js)) if js.provider == "ollama_decision" else _gemini_decide(js)
        scorer = DecisionScorer(decide, claims_llm, js.threshold)
    unpriced = js.input_price_per_million == 0 and js.output_price_per_million == 0
    return Judge(
        scorer=scorer,
        label=js.label or f"{js.provider}:{js.model}",
        input_price_per_million=js.input_price_per_million,
        output_price_per_million=js.output_price_per_million,
        prices_known=not (unpriced and js.provider not in LOCAL_PROVIDERS),
        llm=llm,
    )


# ─── Decision models ──────────────────────────────────────────────────────────

_CLAIM_CRITERIA = {
    "true_description": "The excerpts state the claim or directly imply it.",
    "false_description": (
        "The excerpts do not contain the claim, or contradict it. A claim that may be "
        "true in the real world but is not in the excerpts counts as false."
    ),
}


class DecisionScorer:
    """Claims listed by a chat LLM; each one checked by a decision model.

    decide(input_text, questions) -> (answers, usage), where questions maps
    a key to {"type": "noul", "instructions", "criteria"} and answers maps
    the same key to {"noul": P(yes), ...}.
    """

    def __init__(self, decide, claims_llm, threshold: float = 0.5):
        self.decide = decide
        self.claims_llm = claims_llm
        self.threshold = threshold

    async def faithfulness(self, context: Sequence[str], answer: str,
                           claims: list[str] | None = None) -> metrics.Faithfulness:
        """claims: the answer's claims if they are already listed (rejudge has them)."""
        claims_usage, error = None, ""
        if claims is None:
            claims, claims_usage, error = await metrics.list_claims(self.claims_llm, answer)
        if claims is None:
            return metrics.Faithfulness(None, 0, 0, [], TokenUsage(), error=f"listing claims: {error}",
                                        claims_usage=claims_usage)
        if not claims:
            # Same rule as the chat judge: asserting nothing is faithful.
            return metrics.Faithfulness(1.0, 0, 0, [], TokenUsage(), claims_usage=claims_usage)
        questions = {
            f"c{i}": {
                "type": "noul",
                "instructions": f"Is this claim supported by the EXCERPTS?\nCLAIM: {claim}",
                "criteria": _CLAIM_CRITERIA,
            }
            for i, claim in enumerate(claims)
        }
        try:
            answers, usage = await self.decide(f"EXCERPTS:\n{metrics.number_excerpts(context)}", questions)
        except HTTPException as exc:
            return metrics.Faithfulness(None, 0, 0, [], TokenUsage(),
                                        error=f"LLM error {exc.status_code}: {exc.detail}",
                                        claims_usage=claims_usage)
        verdicts = []
        for i, claim in enumerate(claims):
            p = float(answers[f"c{i}"]["noul"])
            verdicts.append({"claim": claim, "supported": p >= self.threshold, "p_yes": round(p, 4)})
        supported = sum(v["supported"] for v in verdicts)
        return metrics.Faithfulness(supported / len(verdicts), supported, len(verdicts), verdicts, usage,
                                    claims_usage=claims_usage)

    async def behavior(self, question: str, expected: str, context: Sequence[str],
                       answer: str) -> metrics.Behavior:
        material = (f"QUESTION:\n{question}\n\nEXCERPTS:\n{metrics.number_excerpts(context)}"
                    f"\n\nANSWER:\n{answer}")
        questions = {"rule": {
            "type": "noul",
            "instructions": f"Does the ANSWER pass this rule?\nRULE: {metrics.behavior_rule(expected)}",
            "criteria": {"true_description": "The answer passes the rule.",
                         "false_description": "The answer fails the rule."},
        }}
        try:
            answers, usage = await self.decide(material, questions)
        except HTTPException as exc:
            return metrics.Behavior(None, "", TokenUsage(), error=f"LLM error {exc.status_code}: {exc.detail}")
        p = float(answers["rule"]["noul"])
        return metrics.Behavior(p >= self.threshold, f"P(pass) = {p:.2f}", usage)

    async def correctness(self, question: str, reference: str, answer: str) -> metrics.Correctness:
        """Right or wrong only: one probability can't tell incomplete from wrong."""
        questions = {"right": {
            "type": "noul",
            "instructions": "Does the ANSWER fully answer the QUESTION, as the REFERENCE does?",
            "criteria": {
                "true_description": "The ANSWER gives the same answer as the REFERENCE. Extra details are fine.",
                "false_description": (
                    "The ANSWER contradicts the REFERENCE, misses a part the QUESTION asks for, "
                    "or says it was not found although the REFERENCE has it."
                ),
            },
        }}
        try:
            answers, usage = await self.decide(metrics.correctness_material(question, reference, answer), questions)
        except HTTPException as exc:
            return metrics.Correctness(None, "", TokenUsage(), error=f"LLM error {exc.status_code}: {exc.detail}")
        p = float(answers["right"]["noul"])
        return metrics.Correctness("right" if p >= self.threshold else "wrong", f"P(right) = {p:.2f}", usage)


def _gemini_decide(js: JudgeSettings):
    # Always Google's address: JUDGE_BASE_URL is ignored here, because a
    # leftover OpenAI-compatible one (…/v1beta/openai/) would 404 silently.
    base = GEMINI_BASE_URL

    async def decide(input_text: str, questions: dict) -> tuple[dict, TokenUsage]:
        body = await _post(
            f"{base}/decisions",
            {"model": js.model, "input": input_text, "questions": questions},
            {"x-goog-api-key": js.api_key, "Content-Type": "application/json"},
            js.timeout_s, f"judge {js.model}", js.max_retries,
        )
        answers = body.get("answers") or {}
        missing = set(questions) - set(answers)
        if missing:
            raise HTTPException(502, f"judge {js.model} returned no answer for {sorted(missing)}: "
                                     f"{json.dumps(body)[:300]}")
        u = body.get("usage") or {}
        tokens = u.get("total_input_tokens", u.get("total_tokens", 0))
        return answers, TokenUsage(tokens, 0, tokens)   # decision models produce no output tokens

    return decide


def _ollama_decide(js: JudgeSettings):
    """A decision model served by Ollama's /v1/systemone (Ollama 0.35 or later)."""
    base = (js.base_url or settings.ollama_base_url).rstrip("/")

    async def decide(input_text: str, questions: dict) -> tuple[dict, TokenUsage]:
        # The same questions as Gemini's, with the two descriptions named
        # "true" and "false".
        asked = {
            key: {**q, "criteria": {"true": q["criteria"]["true_description"],
                                    "false": q["criteria"]["false_description"]}}
            for key, q in questions.items()
        }
        body = await _post(f"{base}/v1/systemone", {"model": js.model, "state": input_text, "questions": asked},
                           {}, js.timeout_s, f"judge ollama:{js.model}", js.max_retries)
        answers = body.get("answers") or {}
        if missing := set(questions) - set(answers):
            raise HTTPException(502, f"judge {js.model} returned no answer for {sorted(missing)}: "
                                     f"{json.dumps(body)[:300]}")
        tokens = (body.get("usage") or {}).get("input_tokens", 0)
        return answers, TokenUsage(tokens, 0, tokens)

    return decide


# ─── Chat models ──────────────────────────────────────────────────────────────

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Drop <think>…</think> blocks some models write before their answer.

    The verdict parsers look for the first {...} in the reply, and reasoning
    text can contain braces of its own.
    """
    return _THINK.sub("", text).strip()


def _cut_off(js: JudgeSettings) -> str:
    return (f"judge {js.label or js.model} used all {js.max_tokens} output tokens before writing "
            "a verdict (reasoning models spend tokens thinking first). Raise JUDGE_MAX_TOKENS.")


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
        body = await _post(f"{base}/api/chat", payload, {}, js.timeout_s, f"judge ollama:{js.model}",
                           js.max_retries)
        prompt, completion = body.get("prompt_eval_count", 0), body.get("eval_count", 0)
        text = body["message"]["content"] or ""
        truncated = body.get("done_reason") == "length"
        if truncated and not text.strip():
            raise HTTPException(502, _cut_off(js))
        return LLMResult(
            text=strip_thinking(text),
            usage=TokenUsage(prompt, completion, prompt + completion),
            truncated=truncated,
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
            f"judge {js.label or js.model}", js.max_retries,
        )
        choice = body["choices"][0]
        text = choice["message"].get("content") or ""
        truncated = choice.get("finish_reason") == "length"
        if truncated and not text.strip():
            raise HTTPException(502, _cut_off(js))
        return LLMResult(
            text=strip_thinking(text),
            usage=TokenUsage.from_dict(body.get("usage")),
            truncated=truncated,
        )

    return call


# ─── HTTP, with waiting on rate limits ────────────────────────────────────────

_sleep = asyncio.sleep          # replaced in tests
_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')
MAX_WAIT_S = 90.0


def retry_wait(response: httpx.Response, attempt: int) -> float | None:
    """Seconds to wait before retrying a 429/503, or None if waiting can't help.

    The provider's own hint wins (a Retry-After header, or Gemini's
    "retryDelay" in the body).  Without one, back off 2, 4, 8, … seconds.
    A daily quota resets tomorrow, so retrying in seconds is pointless.
    """
    text = response.text
    if "PerDay" in text or "per day" in text.lower():
        return None
    if (header := response.headers.get("retry-after", "")).replace(".", "", 1).isdigit():
        return min(float(header), MAX_WAIT_S)
    if m := _RETRY_DELAY.search(text):
        return min(float(m.group(1)) + 1, MAX_WAIT_S)
    return min(2.0 * 2 ** attempt, MAX_WAIT_S)


async def _post(url: str, payload: dict, headers: dict, timeout: float, who: str,
                retries: int = 0) -> dict:
    # Errors become HTTPException, like llm.py's, because the judge functions
    # in metrics.py turn exactly that into a recorded judge error instead of
    # crashing the whole run.
    for attempt in range(retries + 1):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise HTTPException(504, f"{who} did not answer within {timeout:g}s (JUDGE_TIMEOUT_S)") from exc
        except httpx.RequestError as exc:
            raise HTTPException(502, f"cannot reach {who} at {url}: {exc}") from exc
        if r.status_code in (429, 503) and attempt < retries:
            wait = retry_wait(r, attempt)
            if wait is not None:
                print(f"  {who}: {r.status_code}, waiting {wait:.0f}s and retrying "
                      f"({attempt + 1}/{retries})", file=sys.stderr)
                await _sleep(wait)
                continue
        if r.status_code != 200:
            raise HTTPException(502, f"{who} returned {r.status_code}: {r.text[:500]}")
        return r.json()
    raise AssertionError("unreachable")   # the loop always returns or raises
