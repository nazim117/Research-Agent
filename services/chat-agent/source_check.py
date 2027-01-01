# Does an answer stick to its sources?  Behind the dashboard's "Check sources"
# button, and shared with the evals (evals/judge.py), so that what the evals
# measure is what the button does.
#
# Two models, because neither can do it alone:
#   1. The chat LLM lists the answer's factual claims.
#   2. A decision model served by Ollama (Nimble) says for each claim how
#      likely it is that the excerpts support it.  It writes no text, so it
#      can't list claims itself.  Cutting the answer into sentences in code
#      instead caught 1 of 4 bad answers, against 3 (evals/README.md).
#
# "Not found in the sources" is not "wrong": a conclusion the model drew from
# the excerpts is often flagged too.  Callers must word it that way.

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import httpx
from fastapi import HTTPException

from config import settings
from llm import LLMResult, TokenUsage
from weekdays import with_weekdays

logger = logging.getLogger(__name__)

# How many claims to list per answer.  Too low and a long answer's claims
# don't all fit: if a dropped one is the false one, a bad answer passes by
# luck.  The cap only exists to stop a runaway reply.
MAX_CLAIMS = 15

# How much of the conversation the check sees: what the answering model saw.
EARLIER_MESSAGES = 6
EARLIER_CHARS = 2000

# A claim counts as found when P(supported) is at least this.
THRESHOLD = 0.5

# Added to a parse error when the reply hit the output-token cap: the JSON was
# cut off mid-way, so the fix is a higher limit, not a different prompt.
CUT_NOTE = " (reply cut off by the output-token limit: raise JUDGE_MAX_TOKENS or LLM_MAX_TOKENS)"

_CLAIMS_SYSTEM = (
    "Split the ANSWER into its individual factual claims. Ignore citation markers "
    "like [1]. A statement that the documents do not contain the answer is not a "
    "factual claim; leave it out. Each claim must stand on its own (name the thing "
    f"it is about). List every claim, at most {MAX_CLAIMS}, each under 20 words. Do not judge them.\n\n"
    "Reply with JSON only, no other text, in exactly this shape:\n"
    '{"claims": ["<claim>", "<claim>"]}\n'
    'If the answer makes no factual claims, reply {"claims": []}.'
)

_CLAIM_CRITERIA = {
    "true_description": "The excerpts state the claim or directly imply it.",
    "false_description": (
        "The excerpts do not contain the claim, or contradict it. A claim that may be "
        "true in the real world but is not in the excerpts counts as false."
    ),
}

# Where a claim was found.  "conversation": only in earlier messages.  The user
# may have said it, or an earlier reply that was wrong, so it isn't a source.
Found = Literal["sources", "conversation", "nowhere"]

ChatLLM = Callable[[list[dict]], Awaitable[LLMResult]]


class TooLong(Exception):
    """The question doesn't fit in the decision model's context."""


class CheckFailed(Exception):
    """The check could not be done; the message is for the user."""


@dataclass
class ClaimVerdict:
    claim: str
    found: Found


@dataclass
class SourceCheck:
    claims: list[ClaimVerdict] = field(default_factory=list)


# ─── The pieces shared with the evals ─────────────────────────────────────────

def add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
    )


def number_excerpts(context_texts: Sequence[str]) -> str:
    """The excerpts as every judge sees them: "[1] text", blank-line separated,
    with the weekdays that the answering model was given too."""
    return "\n\n".join(f"[{i + 1}] {with_weekdays(t)}" for i, t in enumerate(context_texts)) or "(none)"


async def list_claims(llm: ChatLLM, answer: str, attempts: int = 2) -> tuple[list[str] | None, TokenUsage, str]:
    """The answer's factual claims, listed by a chat LLM.

    Returns (claims, usage, error); claims is None when no usable reply came
    back.
    """
    messages = [
        {"role": "system", "content": _CLAIMS_SYSTEM},
        {"role": "user", "content": f"ANSWER:\n{answer}"},
    ]
    usage = TokenUsage()
    error = ""
    for _ in range(attempts):
        try:
            result = await llm(messages)
        except HTTPException as exc:
            error = f"LLM error {exc.status_code}: {exc.detail}"
            continue
        usage = add_usage(usage, result.usage)
        try:
            match = re.search(r"\{.*\}", result.text, re.DOTALL)
            if not match:
                raise ValueError("no JSON object in reply")
            claims = json.loads(match.group(0)).get("claims")
            if not isinstance(claims, list):
                raise ValueError("reply has no 'claims' list")  # noqa: TRY004
            return [str(c).strip() for c in claims if str(c).strip()], usage, ""
        except (ValueError, json.JSONDecodeError) as exc:
            error = f"{exc}: {result.text[:200]!r}" + CUT_NOTE * result.truncated
    return None, usage, error


def claim_questions(claims: Sequence[str]) -> dict:
    """One yes/no question per claim, keyed c0, c1, …"""
    return {
        f"c{i}": {
            "type": "noul",
            "instructions": f"Is this claim supported by the EXCERPTS?\nCLAIM: {claim}",
            "criteria": _CLAIM_CRITERIA,
        }
        for i, claim in enumerate(claims)
    }


def excerpts_text(context: Sequence[str]) -> str:
    return f"EXCERPTS:\n{number_excerpts(context)}"


def ollama_request(model: str, text: str, questions: dict) -> dict:
    """The body for Ollama's /v1/systemone, which names the two criteria "true" and "false"."""
    return {
        "model": model,
        "state": text,
        "questions": {
            key: {**q, "criteria": {"true": q["criteria"]["true_description"],
                                    "false": q["criteria"]["false_description"]}}
            for key, q in questions.items()
        },
    }


# ─── The button ───────────────────────────────────────────────────────────────

async def check_answer(answer: str, passages: Sequence[tuple[str, str]], earlier: Sequence[dict],
                       llm: ChatLLM) -> SourceCheck:
    """Check each claim of `answer` against what the model was given.

    passages: (source label, text) of every citation
    earlier:  the messages before the answer, {"role", "content"}, oldest
              first.  An answer may repeat what the user said, or be about an
              earlier reply; without these, such claims look made up.
    Raises CheckFailed with a message for the user.
    """
    claims, _, error = await list_claims(llm, answer)
    if claims is None:
        logger.warning("source check: listing claims failed: %s", error)
        raise CheckFailed("The language model couldn't list the answer's claims.")
    if not claims:
        return SourceCheck()
    try:
        # One limit for the whole check: splitting a long answer's claims can
        # take many requests, and someone is waiting.
        async with asyncio.timeout(settings.source_check_timeout_s):
            in_sources = await _supported([f"source: {source}\n{text}" for source, text in passages], claims)
            # Asked apart, and only about the rest.  In one list with the
            # passages, an earlier wrong reply made the same false claim count
            # as found, and made true claims it contradicts fail.
            rest = [c for c, yes in zip(claims, in_sources, strict=True) if not yes]
            said = [f"{m['role']}: {m['content'][:EARLIER_CHARS]}" for m in earlier[-EARLIER_MESSAGES:]]
            in_chat = await _supported(said, rest) if rest and said else []
    except TooLong as exc:
        raise CheckFailed("The answer and its sources are too long to check.") from exc
    except TimeoutError as exc:
        raise CheckFailed(f"{settings.source_check_model} took too long to answer.") from exc
    only_said = {c for c, yes in zip(rest, in_chat, strict=False) if yes}
    return SourceCheck([
        ClaimVerdict(c, "sources" if yes else "conversation" if c in only_said else "nowhere")
        for c, yes in zip(claims, in_sources, strict=True)
    ])


async def _supported(excerpts: Sequence[str], claims: Sequence[str]) -> list[bool]:
    """Per claim.  All in one request; if that is too long, in halves."""
    try:
        answers = await _ask_ollama(excerpts_text(excerpts), claim_questions(claims))
    except TooLong:
        if len(claims) == 1:
            raise
        middle = len(claims) // 2
        return await _supported(excerpts, claims[:middle]) + await _supported(excerpts, claims[middle:])
    return [float(answers[f"c{i}"]["noul"]) >= THRESHOLD for i in range(len(claims))]


async def _ask_ollama(text: str, questions: dict) -> dict:
    model = settings.source_check_model
    url = f"{settings.ollama_base_url.rstrip('/')}/v1/systemone"
    try:
        async with httpx.AsyncClient(timeout=settings.source_check_timeout_s) as client:
            r = await client.post(url, json=ollama_request(model, text, questions))
    except httpx.TimeoutException as exc:
        raise CheckFailed(f"{model} took too long to answer.") from exc
    except httpx.RequestError as exc:
        raise CheckFailed(f"Ollama isn't running, so {model} can't check this.") from exc
    if r.status_code == 404:
        raise CheckFailed(f"{model} isn't installed. Run: ollama pull {model}")
    if r.status_code != 200:
        # "the prompt is longer than the context length", "Context size has been exceeded"
        if "context" in r.text.lower():
            raise TooLong
        logger.warning("source check: Ollama returned %s: %s", r.status_code, r.text[:500])
        raise CheckFailed(f"{model} returned an error ({r.status_code}).")
    answers = r.json().get("answers") or {}
    if set(questions) - set(answers):
        raise CheckFailed(f"{model} didn't answer for every claim.")
    return answers
