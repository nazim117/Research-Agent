# Scoring functions.  Everything here is pure (no I/O) except judge_faithfulness,
# which calls an LLM, so the retrieval metrics are easy to unit-test.
#
# Retrieval metrics (need only the ranked chunks, no LLM):
#   recall@k   Of the passages that answer the question, what fraction appear
#              in the top k chunks?  "Did the answer make it into the prompt?"
#   MRR        Mean reciprocal rank: 1 / (position of the first relevant
#              chunk), averaged over questions.  1.0 = always first, 0.5 =
#              usually second.  "How high up is the first useful chunk?"
#
# Generation metric (needs an answer and a judge LLM):
#   faithfulness  Fraction of the answer's claims that the retrieved context
#                 supports.  Low faithfulness = the model is making things up
#                 (or using outside knowledge) instead of reading the chunks.
#
# Cost: tokens in and out, times a per-million-token price from the config.

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from fastapi import HTTPException

from evals.dataset import ExpectedPassage, normalize
from llm import LLMResult, TokenUsage

# A chunk counts as "containing" a passage when it shares a contiguous run of
# text with it at least this long, as a fraction of the SHORTER of the two.
#
# Why not just `passage in chunk`?  Because chunk size is one of the things we
# want to compare.  With 200-character chunks, a 300-character passage never
# fits in one chunk, so a strict containment rule would score small chunks as
# useless when they are not.  Measuring against the shorter text means:
#   - a big chunk that contains the whole passage           → 1.0, match
#   - a small chunk that lies entirely inside the passage   → 1.0, match
#   - a chunk that only grazes the first or last few words  → small, no match
# 0.5 is a judgment call; it is saved with every run so runs stay comparable.
MATCH_THRESHOLD = 0.5

# ...and the shared run must also be at least this many characters (or the
# whole passage, if the passage is shorter).  Without this floor, the ratio
# above would let a tiny leftover chunk — chunk_text's last piece can be a few
# characters long — score 1.0 just by sitting inside a passage, which would
# flatter small-chunk configs.
MIN_MATCH_CHARS = 40


def _longest_shared_run(a: str, b: str) -> int:
    """Length of the longest piece of text that appears in both a and b."""
    if not a or not b:
        return 0
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size


def overlap_ratio(passage: str, chunk: str) -> float:
    """Longest shared run of text, divided by the length of the shorter text."""
    a, b = normalize(passage), normalize(chunk)
    if not a or not b:
        return 0.0
    return _longest_shared_run(a, b) / min(len(a), len(b))


def chunk_matches(
    passage: ExpectedPassage,
    chunk_source: str,
    chunk_text: str,
    threshold: float = MATCH_THRESHOLD,
) -> bool:
    """True if this retrieved chunk carries (enough of) this expected passage."""
    if chunk_source != passage.source:
        return False
    a, b = normalize(passage.text), normalize(chunk_text)
    if not a or not b:
        return False
    run = _longest_shared_run(a, b)
    return run / min(len(a), len(b)) >= threshold and run >= min(len(a), MIN_MATCH_CHARS)


@dataclass
class RankedChunk:
    """The two fields of a retrieved chunk that scoring needs."""
    source: str
    text: str


def relevance(
    expected: Sequence[ExpectedPassage],
    ranked: Sequence[RankedChunk],
    threshold: float = MATCH_THRESHOLD,
) -> list[set[int]]:
    """For each ranked chunk, the indexes of the expected passages it matches.

    Computed once per question; recall@k and MRR are then cheap lookups.
    """
    return [
        {i for i, p in enumerate(expected) if chunk_matches(p, c.source, c.text, threshold)}
        for c in ranked
    ]


def recall_at_k(rel: list[set[int]], n_expected: int, k: int) -> float:
    """Fraction of expected passages found anywhere in the top k chunks.

    Counted per PASSAGE, not per chunk: if two chunks both carry passage 0,
    it still counts once.  Otherwise overlapping chunks could push recall
    above what was actually found.
    """
    if n_expected == 0:
        raise ValueError("recall is undefined for a question with no expected passages")
    found: set[int] = set().union(*rel[:k]) if rel[:k] else set()
    return len(found) / n_expected


def reciprocal_rank(rel: list[set[int]]) -> float:
    """1 / rank of the first chunk that matches any expected passage; 0 if none."""
    for rank, hits in enumerate(rel, start=1):
        if hits:
            return 1.0 / rank
    return 0.0


def mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


# ─── Cost ─────────────────────────────────────────────────────────────────────

def cost_usd(usage: TokenUsage, input_per_million: float, output_per_million: float) -> float:
    return (
        usage.prompt_tokens * input_per_million
        + usage.completion_tokens * output_per_million
    ) / 1_000_000


def add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
    )


# ─── Faithfulness (LLM as judge) ──────────────────────────────────────────────

_JUDGE_SYSTEM = (
    "You check whether an answer is supported by a set of source excerpts. "
    "Split the ANSWER into its individual factual claims. For each claim, decide "
    "whether the EXCERPTS state or directly imply it. Ignore citation markers like "
    "[1]. A statement that the excerpts do not contain the answer is not a factual "
    "claim; leave it out. List at most 8 claims, each under 15 words. Do not "
    "explain your reasoning.\n\n"
    "Reply with JSON only, no other text, in exactly this shape:\n"
    '{"claims": [{"claim": "<short claim>", "supported": true}]}\n'
    'If the answer makes no factual claims, reply {"claims": []}.'
)


@dataclass
class Faithfulness:
    score: float | None          # supported / total; None if the judge's reply was unusable
    supported: int
    total: int
    claims: list[dict]           # the judge's per-claim verdicts, kept for reading later
    usage: TokenUsage
    error: str | None = None


def parse_judge_reply(text: str) -> list[dict]:
    """Pull the claims list out of the judge's reply.

    Small local models often wrap JSON in prose or ``` fences, so take the
    outermost {...} rather than requiring the reply to be pure JSON.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in judge reply")
    data = json.loads(match.group(0))
    claims = data.get("claims")
    if not isinstance(claims, list):
        raise ValueError("judge reply has no 'claims' list")  # noqa: TRY004 — bad data, not a bad type
    return [c for c in claims if isinstance(c, dict) and "supported" in c]


async def judge_faithfulness(
    llm: Callable[[list[dict]], Awaitable[LLMResult]],
    context_texts: Sequence[str],
    answer: str,
    attempts: int = 2,
) -> Faithfulness:
    """Ask a judge LLM which of the answer's claims the context supports.

    An answer with no claims (e.g. "the documents don't say") scores 1.0: it
    asserted nothing unsupported.  That is what we want for unanswerable
    questions.
    """
    excerpts = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(context_texts)) or "(none)"
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user", "content": f"EXCERPTS:\n{excerpts}\n\nANSWER:\n{answer}"},
    ]
    # Ask up to `attempts` times.  A judge reply can be unusable for reasons
    # that have nothing to do with the answer: prose instead of JSON, or (with
    # reasoning models) a cut-off reply when LLM_MAX_TOKENS is set too low for
    # the thinking plus the JSON.  One retry fixes most of these; what
    # still fails is recorded as an error rather than guessed at.
    usage = TokenUsage()
    error = ""
    for _ in range(attempts):
        try:
            result = await llm(messages)
        except HTTPException as exc:
            # llm.py raises for a timeout, an unreachable provider, or a reply
            # left empty by the token cap.  One failed judge call must not
            # abort a whole (paid) eval run: count it as a failed attempt.
            error = f"LLM error {exc.status_code}: {exc.detail}"
            continue
        usage = add_usage(usage, result.usage)
        try:
            claims = parse_judge_reply(result.text)
            break
        except (ValueError, json.JSONDecodeError) as exc:
            error = f"{exc}: {result.text[:200]!r}"
    else:
        return Faithfulness(None, 0, 0, [], usage, error=error)

    supported = sum(1 for c in claims if c.get("supported") is True)
    total = len(claims)
    score = supported / total if total else 1.0
    return Faithfulness(score, supported, total, claims, usage)
