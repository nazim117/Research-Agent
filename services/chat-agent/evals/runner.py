# Run one config over one dataset and produce a scored, saveable record.
#
# For each run:
#   1. Ingest the dataset's documents into a FRESH project id, using the
#      config's chunker.  Chunk size is set at ingest time, so comparing chunk
#      sizes means re-ingesting; a throwaway project keeps each run's chunks
#      separate from every other run and from real user data (all reads and
#      writes are filtered by project_id — see CLAUDE.md "Project isolation").
#   2. For each question, call the retriever directly and score the ranked
#      chunks against the labeled passages (recall@k, MRR).
#   3. Optionally build the real /chat prompt from those chunks, generate an
#      answer, and have a judge LLM score its faithfulness.
#   4. Delete the throwaway project's vectors, even if something failed.
#
# What it deliberately does NOT call: chat_pipeline.retrieve / run_chat.
# Those also read conversation history and memory, and run_chat's save()
# writes the turn into memory.  An eval must not depend on whatever chats
# happened before it, and must not leave its questions behind in memory.
# So the runner reuses the pieces that matter — the Retriever, the pure
# build_prompt (exactly the prompt production sends), and the LLM call —
# and skips the stateful ones.

from __future__ import annotations

import json
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException

import agent
import rag
from chat_pipeline import ChatContext, build_prompt
from config import settings
from evals import metrics
from evals.dataset import Dataset, load_dataset
from evals.run_config import RunConfig, build_chunker, build_retriever
from llm import LLMResult, TokenUsage

EVAL_SESSION = "eval"   # build_prompt needs a session id; nothing is stored under it


@dataclass
class RunnerDeps:
    vstore: Any                                            # vectors.VectorStore
    llm: Callable[[list[dict]], Awaitable[LLMResult]]      # answers
    judge_llm: Callable[[list[dict]], Awaitable[LLMResult]] | None = None  # defaults to llm


async def run_eval(cfg: RunConfig, deps: RunnerDeps, dataset: Dataset | None = None) -> dict:
    """Run `cfg` end to end and return the run record (see save_run)."""
    ds = dataset or load_dataset(cfg.dataset)
    project_id = f"eval-{uuid.uuid4()}"
    chunker = build_chunker(cfg)
    retriever = build_retriever(cfg, deps.vstore)
    judge_llm = deps.judge_llm or deps.llm

    started = time.perf_counter()
    rows: list[dict] = []
    try:
        chunks_indexed = 0
        for doc in ds.documents:
            chunks_indexed += await rag.ingest(project_id, doc.source, doc.text, deps.vstore, chunker)

        for q in ds.questions:
            rows.append(await _run_question(cfg, q, project_id, retriever, deps.llm, judge_llm))
    finally:
        await deps.vstore.delete_by_project(settings.qdrant_docs_collection, project_id)

    return {
        "run_id": _run_id(cfg.name),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "project_id": project_id,   # the throwaway project (already deleted)
        "config": cfg.to_dict(),
        "dataset": {
            "name": ds.name,
            "path": cfg.dataset,
            "fingerprint": ds.fingerprint,
            "questions": len(ds.questions),
            "documents": len(ds.documents),
        },
        "match_threshold": metrics.MATCH_THRESHOLD,
        "min_match_chars": metrics.MIN_MATCH_CHARS,
        "llm": _llm_label() if cfg.generate else None,
        "summary": summarize(
            cfg, rows, chunks_indexed, time.perf_counter() - started,
            prices_known=_prices_known(cfg),
        ),
        "questions": rows,
    }


async def _run_question(cfg, q, project_id, retriever, llm, judge_llm) -> dict:
    t0 = time.perf_counter()
    chunks = await retriever.retrieve(project_id, q.question)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    ranked = [metrics.RankedChunk(c.source, c.text) for c in chunks]
    rel = metrics.relevance(q.expected, ranked)

    row: dict = {
        "id": q.id,
        "question": q.question,
        "answerable": q.answerable,
        "retrieved": [
            {
                "rank": i + 1,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "score": round(c.score, 4),
                "matches": sorted(rel[i]),   # indexes into the question's expected passages
            }
            for i, c in enumerate(chunks)
        ],
        "retrieval_ms": round(retrieval_ms, 1),
    }
    if q.answerable:
        row["recall"] = {str(k): metrics.recall_at_k(rel, len(q.expected), k) for k in cfg.recall_ks}
        row["reciprocal_rank"] = metrics.reciprocal_rank(rel)

    if cfg.mode == "agent":
        await _agent_answer(cfg, q, project_id, retriever, llm, judge_llm, row)
    elif cfg.generate:
        # Same prompt production builds, with no history or memory: only the
        # top_k retrieved chunks, exactly as /chat would see them.
        prompt_chunks = chunks[: cfg.top_k]
        prompt = build_prompt(
            q.question, EVAL_SESSION,
            ChatContext(recent=[], memory_hits=[], doc_chunks=prompt_chunks),
        )
        t0 = time.perf_counter()
        try:
            result = await llm(prompt.messages)
        except HTTPException as exc:
            # One failed LLM call (timeout, provider down, reply eaten by the
            # token cap) is recorded on its question; the run carries on.
            result = LLMResult("")
            row["answer_error"] = f"LLM error {exc.status_code}: {exc.detail}"
        row["generation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        row["answer"] = result.text
        row["reference_answer"] = q.reference_answer
        row["usage_answer"] = asdict(result.usage)

        if cfg.judge and "answer_error" in row:
            row["faithfulness"] = {
                "score": None, "supported": 0, "total": 0, "claims": [],
                "error": "no answer to judge",
            }
            row["usage_judge"] = asdict(TokenUsage())
        elif cfg.judge:
            # Judge against the chunks the model actually saw (build_prompt
            # drops duplicate texts, so do the same here).
            seen: list[str] = []
            for c in prompt_chunks:
                if c.text not in seen:
                    seen.append(c.text)
            f = await metrics.judge_faithfulness(judge_llm, seen, result.text)
            row["faithfulness"] = {
                "score": f.score, "supported": f.supported, "total": f.total,
                "claims": f.claims, "error": f.error,
            }
            row["usage_judge"] = asdict(f.usage)
    return row


async def _agent_answer(cfg, q, project_id, retriever, llm, judge_llm, row: dict) -> None:
    """Answer with the /research loop and score it into `row`.

    The agent's search tool returns top_k chunks per query, like production's
    RAG_TOP_K, but the agent may search several times.  So it is judged
    against every chunk it saw, and agent_recall is recall over all of them
    together.  agent_recall is not rank-based, so it is not directly
    comparable with recall@k; it says whether the agent ever found the
    passages, however many searches it took.
    """
    async def search(query: str):
        return (await retriever.retrieve(project_id, query))[: cfg.top_k]

    limits = agent.AgentLimits(
        max_steps=cfg.agent_max_steps,
        max_tokens=cfg.agent_max_tokens,
        input_price_per_million=cfg.input_price_per_million,
        output_price_per_million=cfg.output_price_per_million,
    )
    t0 = time.perf_counter()
    result = await agent.run_agent(q.question, [agent.document_search_tool(search)], llm, limits)
    row["generation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    row["answer"] = result.answer
    row["reference_answer"] = q.reference_answer
    row["usage_answer"] = asdict(result.usage)
    row["stop_reason"] = result.stop_reason
    row["agent_steps"] = [
        {"tool": s.tool, "args": s.args, "error": s.error} for s in result.steps
    ]
    row["agent_seen"] = [{"source": c.source, "chunk_index": c.chunk_index} for c in result.citations]
    if q.answerable:
        seen = [metrics.RankedChunk(c.source, c.text) for c in result.citations]
        rel = metrics.relevance(q.expected, seen)
        row["agent_recall"] = metrics.recall_at_k(rel, len(q.expected), len(seen) or 1)
    if result.stop_reason != "answered":
        error = next((s.error for s in reversed(result.steps) if s.error), "")
        row["answer_error"] = f"agent stopped ({result.stop_reason}): {error}"

    if not cfg.judge:
        return
    if "answer_error" in row:
        # An empty answer makes no claims, which the judge would score 1.0.
        row["faithfulness"] = {
            "score": None, "supported": 0, "total": 0, "claims": [],
            "error": "no answer to judge",
        }
        row["usage_judge"] = asdict(TokenUsage())
        return
    f = await metrics.judge_faithfulness(judge_llm, [c.text for c in result.citations], result.answer)
    row["faithfulness"] = {
        "score": f.score, "supported": f.supported, "total": f.total,
        "claims": f.claims, "error": f.error,
    }
    row["usage_judge"] = asdict(f.usage)


def summarize(
    cfg: RunConfig,
    rows: list[dict],
    chunks_indexed: int,
    seconds: float,
    prices_known: bool = True,
) -> dict:
    """Average the per-question scores into one row of numbers per run.

    recall and MRR average only answerable questions (they are undefined
    when there is nothing to find).  Faithfulness averages every question
    the judge scored, including unanswerable ones.
    """
    answerable = [r for r in rows if r["answerable"]]
    summary: dict = {
        "questions": len(rows),
        "answerable": len(answerable),
        "chunks_indexed": chunks_indexed,
        # Embedding calls are local (TEI) and free, but counted so a switch to
        # a paid embedding API can be priced later.
        "embedding_calls": chunks_indexed + len(rows),
        "mrr": metrics.mean([r["reciprocal_rank"] for r in answerable]),
        "mean_retrieval_ms": metrics.mean([r["retrieval_ms"] for r in rows]),
        "seconds": round(seconds, 1),
    }
    for k in cfg.recall_ks:
        summary[f"recall@{k}"] = metrics.mean([r["recall"][str(k)] for r in answerable])

    def cost(usage: TokenUsage) -> float | None:
        # A paid API with no prices in the config would otherwise report $0,
        # which reads as "free" rather than "unknown".  Report None instead;
        # the token counts are still saved, so cost can be worked out later.
        if not prices_known:
            return None
        return metrics.cost_usd(usage, cfg.input_price_per_million, cfg.output_price_per_million)

    if (cfg.generate or cfg.judge) and not prices_known:
        summary["cost_note"] = (
            "prices not set: add input/output_price_per_million to the config for this provider"
        )
    if cfg.generate:
        answer_usage = _sum_usage(rows, "usage_answer")
        summary["mean_generation_ms"] = metrics.mean([r["generation_ms"] for r in rows])
        summary["answer_errors"] = sum(1 for r in rows if "answer_error" in r)
        summary["tokens_answer"] = asdict(answer_usage)
        summary["cost_answer_usd"] = cost(answer_usage)
        summary["cost_per_question_usd"] = (
            summary["cost_answer_usd"] / len(rows) if summary["cost_answer_usd"] is not None else None
        )
    if cfg.mode == "agent":
        summary["mean_steps"] = metrics.mean([len(r["agent_steps"]) for r in rows])
        summary["mean_searches"] = metrics.mean(
            [sum(1 for s in r["agent_steps"] if s["tool"]) for r in rows]
        )
        summary["agent_recall"] = metrics.mean([r["agent_recall"] for r in answerable])
        reasons: dict[str, int] = {}
        for r in rows:
            reasons[r["stop_reason"]] = reasons.get(r["stop_reason"], 0) + 1
        summary["stop_reasons"] = reasons
    if cfg.judge:
        scored = [r["faithfulness"]["score"] for r in rows if r["faithfulness"]["score"] is not None]
        judge_usage = _sum_usage(rows, "usage_judge")
        summary["faithfulness"] = metrics.mean(scored)
        summary["judge_errors"] = len(rows) - len(scored)
        summary["tokens_judge"] = asdict(judge_usage)
        # Kept apart from the answer cost: the judge is an eval expense, not
        # something a user's question would cost in production.
        summary["cost_judge_usd"] = cost(judge_usage)
    return summary


def save_run(record: dict, runs_dir: str | Path) -> Path:
    """Write the record to runs_dir/<run_id>.json and return the path.

    Runs are local artifacts: *.json is gitignored, so they never end up in
    a commit by accident.  Keep the ones you want to compare against.
    """
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{record['run_id']}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def _sum_usage(rows: list[dict], key: str) -> TokenUsage:
    total = TokenUsage()
    for r in rows:
        if key in r:
            total = metrics.add_usage(total, TokenUsage.from_dict(r[key]))
    return total


def _run_id(name: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name)
    return f"{stamp}_{safe}"


def _git_commit() -> str | None:
    """The commit the code was at, so a score can be traced to the code that produced it."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
            cwd=Path(__file__).parent,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _prices_known(cfg: RunConfig) -> bool:
    """False when the LLM is a paid API but the config has no prices for it."""
    unpriced = cfg.input_price_per_million == 0 and cfg.output_price_per_million == 0
    return not (unpriced and settings.llm_provider != "ollama")


def _llm_label() -> str:
    if settings.llm_provider == "ollama":
        return f"ollama:{settings.ollama_chat_model}"
    return f"{settings.openai_provider_label}:{settings.openai_model}"
