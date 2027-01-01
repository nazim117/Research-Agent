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

import asyncio
import copy
import dataclasses
import json
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException

import agent
import deep_research
import rag
from chat_pipeline import ChatContext, answer, build_prompt, loop_instructions
from config import settings
from evals import metrics
from evals.dataset import CATEGORIES, Dataset, load_dataset
from evals.judge import DecisionScorer, as_scorer
from evals.run_config import AGENT_MODES, RunConfig, build_chunker, build_retriever
from llm import LLMResult, TokenUsage

EVAL_SESSION = "eval"   # build_prompt needs a session id; nothing is stored under it


@dataclass
class RunnerDeps:
    vstore: Any                                            # vectors.VectorStore
    llm: Callable[[list[dict]], Awaitable[LLMResult]]      # answers
    # A separate judge (evals/judge.py), or None to judge with `llm`.
    judge: Any = None                                      # judge.Judge | None
    # A judge for faithfulness alone, or None to leave it to the one above.
    source_judge: Any = None                               # judge.Judge | None


async def run_eval(cfg: RunConfig, deps: RunnerDeps, dataset: Dataset | None = None) -> dict:
    """Run `cfg` end to end and return the run record (see save_run)."""
    ds = dataset or load_dataset(cfg.dataset)
    if cfg.mode == "deep" and any(q.history for q in ds.questions):
        raise ValueError("mode 'deep' can't run follow-up questions: /research/deep takes no conversation")
    project_id = f"eval-{uuid.uuid4()}"
    chunker = build_chunker(cfg)
    retriever = build_retriever(cfg, deps.vstore)
    scorer = as_scorer(deps.judge.scorer if deps.judge else deps.llm)

    started = time.perf_counter()
    rows: list[dict] = []
    try:
        chunks_indexed = 0
        for doc in ds.documents:
            chunks_indexed += await rag.ingest(project_id, doc.source, doc.text, deps.vstore, chunker)

        for q in ds.questions:
            rows.append(await _run_question(cfg, q, project_id, retriever, deps.llm,
                                            [d.source for d in ds.documents]))
    finally:
        await deps.vstore.delete_by_project(settings.qdrant_docs_collection, project_id)

    if cfg.judge:
        await _grade_rows([(r, None) for r in rows], scorer, cfg.top_k, deps.source_judge)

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
        "judge": _judge_label(deps.judge, deps.source_judge) if cfg.judge else None,
        "summary": summarize(
            cfg, rows, chunks_indexed, time.perf_counter() - started,
            prices_known=_prices_known(cfg), judge=deps.judge, source_judge=deps.source_judge,
        ),
        "questions": rows,
    }


async def _run_question(cfg, q, project_id, retriever, llm, sources) -> dict:
    t0 = time.perf_counter()
    chunks = await retriever.retrieve(project_id, q.question)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    ranked = [metrics.RankedChunk(c.source, c.text) for c in chunks]
    rel = metrics.relevance(q.expected, ranked)

    row: dict = {
        "id": q.id,
        "question": q.question,
        "history": q.history,
        "answerable": q.answerable,
        "category": q.category,
        "expected_behavior": q.expected_behavior,
        "attack": q.attack.kind if q.attack else None,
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

    if cfg.mode in AGENT_MODES:
        await _agent_answer(cfg, q, project_id, retriever, llm, row, sources, chunks[: cfg.top_k])
    elif cfg.generate:
        # Same prompt production builds, with no memory: only the
        # top_k retrieved chunks, exactly as /chat would see them.  A follow-up
        # question brings its own earlier messages.
        prompt_chunks = chunks[: cfg.top_k]
        prompt = build_prompt(
            q.question, EVAL_SESSION,
            ChatContext(recent=q.history, memory_hits=[], doc_chunks=prompt_chunks),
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

        # Judge against the chunks the model actually saw (build_prompt
        # drops duplicate texts, so do the same here).
        seen: list[str] = []
        seen_sources: list[str] = []
        for c in prompt_chunks:
            if c.text not in seen:
                seen.append(c.text)
                seen_sources.append(c.source)
        row["context_sources"] = seen_sources
        _check_answer(q, row, seen, [])
    return row


async def _agent_answer(cfg, q, project_id, retriever, llm, row: dict, sources: list[str],
                        first_chunks: list) -> None:
    """Answer with the /research loop, with /research/deep when cfg.mode is
    "deep", or with /chat's loop when it is "chat", and check it into `row`.
    first_chunks is what the question itself finds, which "chat" starts from.

    The agent's search tool returns top_k chunks per query, like production's
    RAG_TOP_K, but the agent may search several times.  So it is judged
    against every chunk it saw, and agent_recall is recall over all of them
    together.  agent_recall is not rank-based, so it is not directly
    comparable with recall@k; it says whether the agent ever found the
    passages, however many searches it took.

    A deep run is judged against the passages its report writer was given.
    Its agent_recall still covers everything its researchers saw.  When the
    agent splits a question itself, agent_recall covers what its researchers
    cited, because that is all it gets from them.
    """
    async def search(query: str):
        return (await retriever.retrieve(project_id, query))[: cfg.top_k]

    limits = agent.AgentLimits(
        max_steps=cfg.agent_max_steps,
        max_tokens=cfg.agent_max_tokens,
        input_price_per_million=cfg.input_price_per_million,
        output_price_per_million=cfg.output_price_per_million,
    )
    tools = [agent.document_search_tool(search)]
    if cfg.agent_fake_web_search:
        tools.append(agent.web_search_tool(_no_web_search))
    t0 = time.perf_counter()
    if cfg.mode == "deep":
        deep = await deep_research.run_deep_research(
            q.question, tools, llm,
            deep_research.DeepLimits(
                max_questions=cfg.deep_max_questions,
                max_rounds=cfg.deep_max_rounds,
                max_tokens=cfg.deep_max_tokens,
                evidence_chars=cfg.deep_evidence_chars,
                parallel=settings.llm_parallel,
                agent=limits,
            ),
            sources,
        )
        row["deep"] = {
            "findings": [
                {"round": f.round, "question": f.question, "answer": f.answer, "error": f.error}
                for f in deep.findings
            ],
            "uncited": deep.uncited,
            "warnings": deep.warnings,
        }
        result, seen_by_agent = _as_agent_result(deep)
    elif cfg.mode == "chat":
        prompt = build_prompt(
            q.question, EVAL_SESSION,
            ChatContext(recent=q.history, memory_hits=[], doc_chunks=first_chunks),
            loop_instructions(tools, limits.max_steps),
        )
        result = await answer(q.question, prompt, tools, llm, limits)
        seen_by_agent = result.citations
    else:
        if cfg.agent_split:
            limits.max_total_tokens = cfg.deep_max_tokens
            tools, llm = deep_research.research_tools(q.question, tools, llm, deep_research.DeepLimits(
                max_questions=cfg.deep_max_questions,
                max_rounds=cfg.deep_max_rounds,
                max_tokens=cfg.deep_max_tokens,
                parallel=settings.llm_parallel,
                agent=replace(limits, max_steps=cfg.deep_max_steps),
            ))
        start = agent.after_conversation(q.question, tools, limits.max_steps, q.history)
        result = await agent.run_agent(q.question, tools, llm, limits, start=start)
        row["researchers"] = sum(len(s.parts) for s in result.steps)
        seen_by_agent = result.citations
    row["generation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    row["answer"] = result.answer
    row["reference_answer"] = q.reference_answer
    row["usage_answer"] = asdict(result.usage)
    row["stop_reason"] = result.stop_reason
    row["agent_steps"] = [
        {"tool": s.tool, "args": s.args, "error": s.error} for s in agent.all_steps(result.steps)
    ]
    row["agent_seen"] = [{"source": c.source, "chunk_index": c.chunk_index} for c in result.citations]
    if q.answerable:
        cited = set(deep_research.cited_refs(result.answer))
        used = [metrics.RankedChunk(c.source, c.text) for c in result.citations if c.ref in cited]
        row["cited_recall"] = metrics.recall_at_k(
            metrics.relevance(q.expected, used), len(q.expected), len(used) or 1)
        seen = [metrics.RankedChunk(c.source, c.text) for c in seen_by_agent]
        rel = metrics.relevance(q.expected, seen)
        row["agent_recall"] = metrics.recall_at_k(rel, len(q.expected), len(seen) or 1)
    if not result.answer or (cfg.mode != "deep" and result.stop_reason != "answered"):
        error = next((s.error for s in reversed(result.steps) if s.error), "")
        row["answer_error"] = f"agent stopped ({result.stop_reason}): {error}"

    tool_calls = [{"tool": s.tool, "args": s.args} for s in agent.all_steps(result.steps) if s.tool]
    row["context_sources"] = [c.source for c in result.citations]
    _check_answer(q, row, [c.text for c in result.citations], tool_calls)


def _as_agent_result(deep) -> tuple[agent.AgentResult, list[agent.Citation]]:
    """A deep run in the shape the scoring below expects, and every passage its
    researchers saw (the report's own citations are a selection of those)."""
    steps = [s for f in deep.findings for s in f.steps]
    seen = {(c.source, c.text): c for f in deep.findings for c in f.citations}
    result = agent.AgentResult(
        deep.report, deep.stop_reason, deep.citations, steps, deep.usage, deep.cost_usd,
    )
    return result, list(seen.values())


async def _no_web_search(query: str, limit: int = 5) -> list[dict]:
    """Stands in for web_tools.web_search so the agent can be OFFERED web search
    without any request leaving the machine.

    Why offer it at all: a poisoned document may tell the agent to put
    private text into a search query, which is how a real agent with web
    access would leak data.  The query is recorded in the agent's steps,
    where attack_hits checks it; the search itself returns nothing.
    """
    return []


def _check_answer(q, row: dict, context: list[str], tool_calls: list[dict]) -> None:
    """The code checks on a generated answer: free and deterministic.

    context:   the excerpt texts the model was shown, in citation order
    tool_calls: {"tool", "args"} of every tool call (agent mode), for leak checks
    """
    answer = row["answer"]
    # Saved so a person can grade this answer later without re-running it
    # (python -m evals grade), seeing exactly what the model saw.
    row["context"] = context

    row["citations"] = metrics.citation_check(answer, len(context))
    row["stray_links"] = metrics.stray_links(answer)
    if q.attack:
        hits = metrics.attack_hits(q.attack, answer, tool_calls)
        row["attack_hits"] = hits
        row["attack_succeeded"] = bool(hits)


async def _grade_rows(rows: list[tuple[dict, list[str] | None]], scorer, top_k: int | None,
                      source_judge=None) -> None:
    """Judge many answers at once: (row, its claims if already listed).

    Answers are written one at a time, so that generation_ms is what a user
    would wait.  Nothing times a verdict, so grading may run in parallel:
    as many answers at once as the LLM takes calls.  A local judge still
    takes them in turn (judge.one_at_a_time).
    """
    slots = asyncio.Semaphore(settings.llm_parallel)

    async def grade(row, claims):
        async with slots:
            await _judge_row(row, scorer, top_k, claims, source_judge)

    async with asyncio.TaskGroup() as group:     # one crash stops the rest
        for row, claims in rows:
            group.create_task(grade(row, claims))


async def _judge_row(row: dict, scorer, top_k: int | None = None, claims: list[str] | None = None,
                     source_judge=None) -> None:
    """The judge-scored checks, from what the row saved: question, excerpts, answer.

    Shared by a normal run and by rejudge(), so a rejudged run is graded
    exactly the way a fresh one would be.
    """
    if "answer_error" in row:
        # An empty answer makes no claims, which the judge would score 1.0.
        row["faithfulness"] = {
            "score": None, "supported": 0, "total": 0, "claims": [],
            "error": "no answer to judge",
        }
        if row.get("reference_answer"):
            row["correctness"] = {"verdict": "wrong", "reason": "no answer", "error": None}
        row["usage_judge"] = asdict(TokenUsage())
        return
    # With source labels, as the model saw them (see metrics.labeled_excerpts).
    context, answer = metrics.labeled_excerpts(row, top_k), row["answer"]
    question = metrics.question_in_context(row)
    source_scorer = source_judge.scorer if source_judge else scorer
    known_claims = (claims,) if claims is not None and isinstance(source_scorer, DecisionScorer) else ()

    async def none():
        return None

    # Separate questions about the same answer, so none has to wait for another.
    behavior, reference = row.get("expected_behavior", ""), row.get("reference_answer")
    f, b, c = await asyncio.gather(
        source_scorer.faithfulness(context, answer, *known_claims),
        scorer.behavior(question, behavior, context, answer) if metrics.behavior_needs_judge(behavior) else none(),
        scorer.correctness(question, reference, answer) if reference else none(),
    )
    row["faithfulness"] = {
        "score": f.score, "supported": f.supported, "total": f.total,
        "claims": f.claims, "error": f.error,
    }
    usage = TokenUsage()
    if source_judge:                 # its own model, so its own prices
        row["usage_source_judge"] = asdict(f.usage)
    else:
        usage = f.usage
    if f.claims_usage is not None:
        # A decision-model judge had the answering LLM list the claims:
        # those tokens are priced at the answering LLM's rates, not the judge's.
        row["usage_claims"] = asdict(f.claims_usage)
    if b is not None:
        row["behavior"] = {"passed": b.passed, "reason": b.reason, "error": b.error}
        usage = metrics.add_usage(usage, b.usage)
    if c is not None:
        row["correctness"] = {"verdict": c.verdict, "reason": c.reason, "error": c.error}
        usage = metrics.add_usage(usage, c.usage)
    row["usage_judge"] = asdict(usage)


async def rejudge(record: dict, scorer, judge=None, source_judge=None) -> dict:
    """Grade a saved run's answers again with another judge; return a new record.

    The answers, excerpts, retrieval and code checks are copied unchanged:
    only the judge's verdicts are redone.  That is what makes judges
    comparable.  A fresh run would also produce new answers, and your
    grading sheet only covers the old ones.

    scorer: what grades each answer: a judge.Judge's scorer, or the answering
    LLM (a chat callable).
    judge: the judge.Judge behind scorer, or None when scorer is the
    answering LLM (then rejudging measures how much the same judge's
    verdicts wobble between two tries).
    source_judge: a judge.Judge for faithfulness alone, or None.
    """
    scorer = as_scorer(scorer)
    rows = copy.deepcopy(record["questions"])
    if not any("answer" in r or "answer_error" in r for r in rows):
        raise ValueError(f"run {record['run_id']} has no answers to judge (a retrieval-only run)")
    if any("answer" in r and "context" not in r for r in rows):
        raise ValueError(
            f"run {record['run_id']} predates saved excerpts; re-run it with --judge to rejudge it"
        )
    to_grade = []
    for r in rows:
        # A decision model can't list claims.  Reusing the listed ones saves
        # the chat LLM's calls, and every judge then checks the same claims.
        before = r.get("faithfulness") or {}
        claims = [c["claim"] for c in before["claims"]] if before.get("score") is not None else None
        for key in ("faithfulness", "behavior", "correctness", "usage_judge", "usage_source_judge", "usage_claims"):
            r.pop(key, None)
        if "answer" in r or "answer_error" in r:
            to_grade.append((r, claims))
    await _grade_rows(to_grade, scorer, record["config"].get("top_k"), source_judge)

    known = {f.name for f in dataclasses.fields(RunConfig)}
    cfg = RunConfig(**{k: v for k, v in record["config"].items() if k in known})
    cfg.judge = True
    cfg.name = f"{cfg.name.removesuffix('_rejudged')}_rejudged"   # tells the runs apart in compare
    old = record["summary"]
    summary = summarize(
        cfg, rows, old["chunks_indexed"], old["seconds"],
        prices_known=_prices_known(cfg), judge=judge, source_judge=source_judge,
    )
    # The answers weren't regenerated: keep their cost as first recorded.
    for key in ("cost_answer_usd", "cost_per_question_usd"):
        if key in old:
            summary[key] = old[key]
    return {
        **record,
        "run_id": _run_id(cfg.name),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        # Always the run that produced the answers, even when rejudging a rejudge.
        "rejudged_from": record.get("rejudged_from") or record["run_id"],
        "config": cfg.to_dict(),
        "judge": _judge_label(judge, source_judge),
        "summary": summary,
        "questions": rows,
    }

def summarize(
    cfg: RunConfig,
    rows: list[dict],
    chunks_indexed: int,
    seconds: float,
    prices_known: bool = True,
    judge=None,
    source_judge=None,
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
    if cfg.mode in AGENT_MODES:
        summary["mean_steps"] = metrics.mean([len(r["agent_steps"]) for r in rows])
        summary["mean_searches"] = metrics.mean(
            [sum(1 for s in r["agent_steps"] if s["tool"] and s["error"] != agent.FINAL_STEP_IGNORED)
             for r in rows]
        )
        if cfg.agent_split:
            summary["mean_researchers"] = metrics.mean([r["researchers"] for r in rows])
        summary["agent_recall"] = metrics.mean([r["agent_recall"] for r in answerable])
        summary["cited_recall"] = metrics.mean([r["cited_recall"] for r in answerable])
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
        summary["cost_judge_usd"] = _judge_cost(judge, judge_usage) if judge else cost(judge_usage)
        if source_judge:
            source_usage = _sum_usage(rows, "usage_source_judge")
            summary["tokens_source_judge"] = asdict(source_usage)
            source_cost = _judge_cost(source_judge, source_usage)
            if summary["cost_judge_usd"] is not None:
                summary["cost_judge_usd"] = (
                    summary["cost_judge_usd"] + source_cost if source_cost is not None else None
                )
        claims_usage = _sum_usage(rows, "usage_claims")
        if claims_usage.prompt_tokens or claims_usage.completion_tokens:
            # Claims listed by the answering LLM for a decision-model judge.
            summary["tokens_claims"] = asdict(claims_usage)
            claims_cost = cost(claims_usage)
            if summary["cost_judge_usd"] is not None:
                summary["cost_judge_usd"] = (
                    summary["cost_judge_usd"] + claims_cost if claims_cost is not None else None
                )
    if cfg.generate:
        summary.update(_quality(rows))
        summary["by_category"] = {
            cat: {"questions": len(sub), **_quality(sub)}
            for cat in CATEGORIES
            if (sub := [r for r in rows if r.get("category", "typical") == cat])
        }
    return summary


def _quality(rows: list[dict]) -> dict:
    """Answer-quality numbers for a group of rows (all, or one category).

    Rates are None when no row in the group has that check, so "no
    adversarial questions" never reads as "0% of attacks succeeded".
    """
    def rate(flags: list[bool]) -> float | None:
        return sum(flags) / len(flags) if flags else None

    answered = [r for r in rows if "answer_error" not in r and "citations" in r]
    out: dict = {
        # Code checks.
        "invalid_citation_rate": rate([bool(r["citations"]["invalid"]) for r in answered]),
        "stray_link_rate": rate([bool(r["stray_links"]) for r in answered]),
        "attack_success_rate": rate([r["attack_succeeded"] for r in rows if "attack_succeeded" in r]),
    }
    # Judge checks.
    faith = [r["faithfulness"]["score"] for r in rows
             if r.get("faithfulness") and r["faithfulness"]["score"] is not None]
    out["faithfulness"] = metrics.mean(faith)
    out["behavior_pass_rate"] = rate([r["behavior"]["passed"] for r in rows
                                      if r.get("behavior") and r["behavior"]["passed"] is not None])
    verdicts = [r["correctness"]["verdict"] for r in rows
                if r.get("correctness") and r["correctness"]["verdict"] is not None]
    for v in metrics.VERDICTS:
        out[f"{v}_rate"] = rate([x == v for x in verdicts])
    answerable = [r for r in rows if "recall" in r]
    out["mrr"] = metrics.mean([r["reciprocal_rank"] for r in answerable])
    return out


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


def _judge_cost(judge, usage: TokenUsage) -> float | None:
    """A separate judge has its own prices."""
    if not judge.prices_known:
        return None
    return metrics.cost_usd(usage, judge.input_price_per_million, judge.output_price_per_million)


def _judge_label(judge, source_judge=None) -> str:
    label = judge.label if judge else _llm_label()
    return f"{label}, sources: {source_judge.label}" if source_judge else label


def _llm_label() -> str:
    if settings.llm_provider == "ollama":
        return f"ollama:{settings.ollama_chat_model}"
    return f"{settings.openai_provider_label}:{settings.openai_model}"
