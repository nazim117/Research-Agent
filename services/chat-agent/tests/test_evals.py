# Unit tests for the eval harness (evals/): dataset validation, passage
# matching, recall@k / MRR, judge parsing, and one full runner pass against
# in-memory fakes, so no Qdrant, embeddings service or LLM is needed.

import json
import math
import re
import zlib
from dataclasses import replace
from pathlib import Path

import pytest

import rag
from evals import metrics
from evals.dataset import (
    Dataset,
    DatasetError,
    Document,
    ExpectedPassage,
    Question,
    load_dataset,
    normalize,
    validate,
)
from evals.report import compare
from evals.run_config import DEFAULT_DATASET, EVALS_DIR, RunConfig, load_config
from evals.runner import RunnerDeps, run_eval, save_run
from llm import LLMResult, TokenUsage
from vectors import Hit

# ─── dataset ──────────────────────────────────────────────────────────────────

def test_starter_dataset_is_valid():
    ds = load_dataset(DEFAULT_DATASET)
    assert len(ds.questions) >= 10
    assert any(not q.answerable for q in ds.questions), "keep an unanswerable question"


def test_normalize_ignores_case_and_line_breaks():
    assert normalize("  Hello\n  WORLD\t!") == "hello world !"


def _ds(passage_text: str, source: str = "a.md") -> Dataset:
    return Dataset(
        name="t",
        documents=[Document("a.md", "The quick brown fox\njumps over the lazy dog.")],
        questions=[Question("q1", "?", [ExpectedPassage(source, passage_text)])],
        fingerprint="x",
    )


def test_validate_accepts_passage_across_a_line_break():
    validate(_ds("brown fox jumps over"))


def test_validate_rejects_a_typo_in_a_passage():
    with pytest.raises(DatasetError, match="passage not found"):
        validate(_ds("brown fax jumps"))


def test_validate_rejects_unknown_source():
    with pytest.raises(DatasetError, match="unknown source"):
        validate(_ds("brown fox", source="b.md"))


def test_fingerprint_changes_when_a_question_changes(tmp_path):
    doc = tmp_path / "d.md"
    doc.write_text("alpha beta gamma")
    toml = tmp_path / "ds.toml"
    body = (
        '[[documents]]\nsource = "d"\npath = "d.md"\n'
        '[[questions]]\nid = "q1"\nquestion = "{}"\n'
        '[[questions.expected]]\nsource = "d"\ntext = "beta"\n'
    )
    toml.write_text(body.format("one?"))
    a = load_dataset(toml).fingerprint
    toml.write_text(body.format("two?"))
    assert load_dataset(toml).fingerprint != a


# ─── config ───────────────────────────────────────────────────────────────────

def test_load_config_rejects_typos(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("chunk_sise = 200\n")
    with pytest.raises(ValueError, match="chunk_sise"):
        load_config(p)


def test_load_config_names_run_after_file(tmp_path):
    p = tmp_path / "tiny.toml"
    p.write_text("chunk_size = 200\ntop_k = 7\n")
    cfg = load_config(p)
    assert (cfg.name, cfg.chunk_size, cfg.top_k, cfg.retrieve_k) == ("tiny", 200, 7, 7)


def test_judge_requires_generate(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("judge = true\n")
    with pytest.raises(ValueError, match="generate"):
        load_config(p)


# ─── matching ─────────────────────────────────────────────────────────────────

PASSAGE = ExpectedPassage("a.md", "The maximum value size is 64 KB. Larger values must be split by the caller.")


def test_chunk_containing_whole_passage_matches():
    chunk = "Intro text.\n\nThe maximum value size is 64 KB.\nLarger values must be split by the caller.\n\n## Next"
    assert metrics.chunk_matches(PASSAGE, "a.md", chunk)


def test_small_chunk_inside_a_long_passage_matches():
    # Chunk is smaller than the passage: it can never contain it, but it lies
    # entirely inside it, so it still carries the answer.
    assert metrics.chunk_matches(PASSAGE, "a.md", "value size is 64 KB. Larger values must be split")


def test_passage_split_across_two_chunks_matches_the_bigger_half():
    text = PASSAGE.text
    cut = int(len(text) * 0.7)
    assert metrics.chunk_matches(PASSAGE, "a.md", "previous stuff " + text[:cut])
    assert not metrics.chunk_matches(PASSAGE, "a.md", text[cut:] + " " + "x" * 200)


def test_chunk_that_only_grazes_the_passage_does_not_match():
    chunk = "Lots of unrelated text about bloom filters and benchmarks. The maximum"
    assert not metrics.chunk_matches(PASSAGE, "a.md", chunk)


def test_same_text_in_another_source_does_not_match():
    assert not metrics.chunk_matches(PASSAGE, "b.md", PASSAGE.text)


# ─── recall@k and MRR ─────────────────────────────────────────────────────────

def test_recall_counts_each_passage_once():
    # Ranks 1 and 2 both carry passage 0; passage 1 only shows up at rank 3.
    rel = [{0}, {0}, {1}, set()]
    assert metrics.recall_at_k(rel, 2, 1) == 0.5
    assert metrics.recall_at_k(rel, 2, 2) == 0.5
    assert metrics.recall_at_k(rel, 2, 3) == 1.0


def test_recall_with_nothing_retrieved_is_zero():
    assert metrics.recall_at_k([], 1, 3) == 0.0


def test_recall_undefined_without_expected_passages():
    with pytest.raises(ValueError):
        metrics.recall_at_k([set()], 0, 1)


@pytest.mark.parametrize(("rel", "rr"), [
    ([{0}, set()], 1.0),
    ([set(), set(), {0}], 1 / 3),
    ([set(), set()], 0.0),
])
def test_reciprocal_rank(rel, rr):
    assert metrics.reciprocal_rank(rel) == pytest.approx(rr)


def test_cost_uses_separate_input_and_output_prices():
    usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=500_000, total_tokens=1_500_000)
    assert metrics.cost_usd(usage, 3.0, 15.0) == pytest.approx(3.0 + 7.5)


# ─── judge ────────────────────────────────────────────────────────────────────

def test_parse_judge_reply_tolerates_fences_and_prose():
    reply = 'Sure!\n```json\n{"claims": [{"claim": "x", "supported": true}, {"claim": "y", "supported": false}]}\n```'
    assert [c["supported"] for c in metrics.parse_judge_reply(reply)] == [True, False]


async def test_judge_scores_supported_fraction():
    async def llm(_messages):
        return LLMResult(
            '{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}',
            TokenUsage(10, 5, 15),
        )
    f = await metrics.judge_faithfulness(llm, ["ctx"], "answer")
    assert (f.score, f.supported, f.total, f.usage.total_tokens) == (0.5, 1, 2, 15)


async def test_judge_with_no_claims_is_faithful():
    async def llm(_messages):
        return LLMResult('{"claims": []}')
    assert (await metrics.judge_faithfulness(llm, ["ctx"], "The documents don't say.")).score == 1.0


async def test_unparseable_judge_reply_is_recorded_not_raised():
    async def llm(_messages):
        return LLMResult("I think it is mostly fine.")
    f = await metrics.judge_faithfulness(llm, ["ctx"], "answer")
    assert f.score is None and f.error


async def test_judge_llm_error_is_recorded_not_raised():
    """An HTTPException from llm.py (timeout, token cap) counts as a failed
    attempt; the next attempt can still succeed."""
    from fastapi import HTTPException
    calls = []

    async def llm(_messages):
        calls.append(1)
        if len(calls) == 1:
            raise HTTPException(502, "used all output tokens")
        return LLMResult('{"claims": [{"claim": "a", "supported": true}]}')

    f = await metrics.judge_faithfulness(llm, ["ctx"], "answer")
    assert f.score == 1.0 and len(calls) == 2

    async def always_fails(_messages):
        raise HTTPException(504, "timeout")

    f = await metrics.judge_faithfulness(always_fails, ["ctx"], "answer")
    assert f.score is None and "504" in f.error


# ─── runner, end to end with fakes ────────────────────────────────────────────

def _bow_embed(text: str, dim: int = 256) -> list[float]:
    """Bag-of-words embedding: deterministic and good enough to rank keyword matches."""
    vec = [0.0] * dim
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        vec[zlib.crc32(w.encode()) % dim] += 1.0
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


class FakeVectorStore:
    """In-memory stand-in for vectors.VectorStore (only what the runner uses)."""

    def __init__(self):
        self.points: list[tuple[str, str, list[float], dict]] = []

    async def upsert(self, collection, project_id, vector, payload, id=None):
        self.points.append((collection, project_id, vector, {**payload, "project_id": project_id}))

    async def search(self, collection, project_id, vector, k=5, score_threshold=None, exclude_sources=None):
        scored = [
            (sum(a * b for a, b in zip(vector, v, strict=True)), p)
            for c, pid, v, p in self.points
            if c == collection and pid == project_id
        ]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [Hit(s, "", "", "", p) for s, p in scored[:k]
                if score_threshold is None or s >= score_threshold]

    async def delete_by_project(self, collection, project_id):
        self.points = [pt for pt in self.points if not (pt[0] == collection and pt[1] == project_id)]


TINY = Dataset(
    name="tiny",
    documents=[
        Document("cats.md", "Cats sleep for about sixteen hours a day. " * 3),
        Document("dogs.md", "Dogs need a walk at least twice every day. " * 3),
    ],
    questions=[
        Question("q1", "How long do cats sleep?", [ExpectedPassage("cats.md", "Cats sleep for about sixteen hours a day.")]),
        Question("q2", "How often do dogs need a walk?", [ExpectedPassage("dogs.md", "Dogs need a walk at least twice every day.")]),
        Question("q3", "What do parrots eat?", []),
    ],
    fingerprint="tiny",
)


@pytest.fixture
def fake_embed(monkeypatch):
    async def embed(text):
        return _bow_embed(text)
    monkeypatch.setattr(rag, "embed", embed)


async def test_run_eval_retrieval_only(fake_embed):
    vstore = FakeVectorStore()

    async def no_llm(_):
        raise AssertionError("retrieval-only runs must not call the LLM")

    cfg = RunConfig(name="t", chunk_size=60, chunk_overlap=10, top_k=2, recall_ks=[1, 2])
    rec = await run_eval(cfg, RunnerDeps(vstore=vstore, llm=no_llm), dataset=TINY)

    s = rec["summary"]
    assert s["recall@1"] == 1.0 and s["mrr"] == 1.0
    assert s["answerable"] == 2 and s["questions"] == 3
    assert "recall" not in rec["questions"][2], "unanswerable question has no recall"
    assert vstore.points == [], "the throwaway project must be deleted"
    assert rec["config"]["chunk_size"] == 60 and rec["dataset"]["fingerprint"] == "tiny"


async def test_run_eval_with_generation_and_judge(fake_embed):
    calls: list[list[dict]] = []

    async def llm(messages):
        calls.append(messages)
        if "check whether an answer is supported" in messages[0]["content"]:
            return LLMResult('{"claims": [{"claim": "c", "supported": true}]}', TokenUsage(100, 10, 110))
        if "grade one answer against one rule" in messages[0]["content"]:
            return LLMResult('{"verdict": "pass", "reason": "r"}', TokenUsage(50, 5, 55))
        return LLMResult("They sleep sixteen hours [1].", TokenUsage(200, 20, 220))

    cfg = RunConfig(
        name="t", chunk_size=60, chunk_overlap=10, top_k=1, recall_ks=[1],
        generate=True, judge=True, input_price_per_million=1.0, output_price_per_million=2.0,
    )
    rec = await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=llm), dataset=TINY)

    s = rec["summary"]
    assert s["faithfulness"] == 1.0 and s["judge_errors"] == 0
    assert s["tokens_answer"]["total_tokens"] == 3 * 220
    assert s["cost_answer_usd"] == pytest.approx(3 * (200 * 1.0 + 20 * 2.0) / 1e6)
    # 3 faithfulness checks, plus 1 behavior check for the unanswerable q3.
    assert s["cost_judge_usd"] == pytest.approx((3 * (100 * 1.0 + 10 * 2.0) + (50 + 5 * 2.0)) / 1e6)
    assert s["behavior_pass_rate"] == 1.0
    assert rec["questions"][2]["behavior"]["passed"] is True
    assert "behavior" not in rec["questions"][0], "'answer' questions need no behavior judge"
    # The answer prompt is production's build_prompt with exactly top_k chunks
    # and no history: the rules, one knowledge message, the question.
    answer_prompt = calls[0]
    assert [m["role"] for m in answer_prompt] == ["system", "system", "user"]
    assert answer_prompt[1]["content"].count("source: ") == 1


async def test_saved_run_round_trips_into_compare(fake_embed, tmp_path):
    async def no_llm(_):
        raise AssertionError

    recs = []
    for size in (60, 120):
        cfg = RunConfig(name=f"size{size}", chunk_size=size, chunk_overlap=10, recall_ks=[1])
        recs.append(await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=no_llm), dataset=TINY))
    paths = [save_run(r, tmp_path) for r in recs]
    loaded = [json.loads(Path(p).read_text()) for p in paths]

    table = compare(loaded, per_question=True)
    assert "size60" in table and "size120" in table
    assert "chunk_size" in table, "config differences are listed"
    assert "WARNING" not in table


async def test_judge_retries_once_after_an_unusable_reply():
    replies = iter(["", '{"claims": [{"claim": "a", "supported": true}]}'])

    async def llm(_messages):
        return LLMResult(next(replies), TokenUsage(10, 5, 15))
    f = await metrics.judge_faithfulness(llm, ["ctx"], "answer")
    assert f.score == 1.0 and f.error is None
    assert f.usage.total_tokens == 30, "both attempts are paid for, so both are counted"


def test_tiny_leftover_chunk_inside_a_passage_does_not_match():
    # chunk_text's last piece can be a few characters long; it lies inside the
    # passage (ratio 1.0) but carries almost none of it.
    assert not metrics.chunk_matches(PASSAGE, "a.md", "split by the")


async def test_paid_provider_without_prices_reports_unknown_cost(fake_embed, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "llm_provider", "openai_compatible")

    async def llm(_messages):
        return LLMResult("answer", TokenUsage(10, 5, 15))

    cfg = RunConfig(name="t", chunk_size=60, chunk_overlap=10, recall_ks=[1], generate=True)
    s = (await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=llm), dataset=TINY))["summary"]
    assert s["cost_answer_usd"] is None and "cost_note" in s
    assert s["tokens_answer"]["total_tokens"] == 45


async def test_failed_answer_is_recorded_and_the_run_continues(fake_embed):
    from fastapi import HTTPException

    async def llm(messages):
        if "check whether an answer is supported" in messages[0]["content"]:
            return LLMResult('{"claims": [{"claim": "c", "supported": true}]}')
        if "cats" in messages[-1]["content"]:
            raise HTTPException(502, "used all output tokens")
        return LLMResult("answer [1]")

    cfg = RunConfig(name="t", chunk_size=60, chunk_overlap=10, top_k=1, recall_ks=[1],
                    generate=True, judge=True, input_price_per_million=1.0, output_price_per_million=1.0)
    rec = await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=llm), dataset=TINY)

    q1 = rec["questions"][0]
    assert "502" in q1["answer_error"] and q1["faithfulness"]["score"] is None
    s = rec["summary"]
    assert s["answer_errors"] == 1 and s["judge_errors"] == 1
    assert s["faithfulness"] == 1.0, "the other two questions are still scored"


# ─── agent mode ───────────────────────────────────────────────────────────────

def test_agent_mode_config_always_generates(tmp_path):
    p = tmp_path / "a.toml"
    p.write_text('mode = "agent"\n')
    assert load_config(p).generate is True
    p.write_text('mode = "react"\n')
    with pytest.raises(ValueError, match="unknown mode"):
        load_config(p)


async def test_run_eval_agent_mode(fake_embed):
    async def llm(messages):
        if "check whether an answer is supported" in messages[0]["content"]:
            return LLMResult('{"claims": [{"claim": "c", "supported": true}]}', TokenUsage(50, 5, 55))
        question = messages[1]["content"]
        if messages[-1]["role"] == "user" and messages[-1]["content"] == question:
            # First step: search with a reworded query.
            if "parrots" in question:
                return LLMResult('{"thought": "t", "tool": "search_documents", "args": {"query": "parrot food"}}',
                                 TokenUsage(100, 10, 110))
            word = "cats" if "cats" in question else "dogs walk"
            return LLMResult(json.dumps({"thought": "t", "tool": "search_documents", "args": {"query": word}}),
                             TokenUsage(100, 10, 110))
        if "parrots" in question:
            # Ignores "answer now" and asks for another search: stopped at the limit.
            return LLMResult('{"thought": "t", "tool": "search_documents", "args": {"query": "seeds"}}',
                             TokenUsage(100, 10, 110))
        return LLMResult('{"thought": "t", "answer": "From the notes [1]."}', TokenUsage(200, 20, 220))

    cfg = RunConfig(name="agent", mode="agent", generate=True, judge=True, chunk_size=60,
                    chunk_overlap=10, top_k=1, recall_ks=[1], agent_max_steps=2,
                    input_price_per_million=1.0, output_price_per_million=1.0)
    rec = await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=llm), dataset=TINY)

    q1, _q2, q3 = rec["questions"]
    assert q1["stop_reason"] == "answered" and q1["answer"] == "From the notes [1]."
    assert q1["agent_steps"][0] == {"tool": "search_documents", "args": {"query": "cats"}, "error": None}
    assert q1["agent_recall"] == 1.0 and q1["faithfulness"]["score"] == 1.0
    assert q1["usage_answer"]["total_tokens"] == 330, "every step is counted"
    assert q3["stop_reason"] == "max_steps" and q3["faithfulness"]["score"] is None

    s = rec["summary"]
    assert s["stop_reasons"] == {"answered": 2, "max_steps": 1}
    # q3 also makes the rescue call after its ignored final step: 2 + 2 + 3 steps.
    assert s["mean_steps"] == pytest.approx(7 / 3) and s["mean_searches"] == 1.0
    assert s["agent_recall"] == 1.0 and s["answer_errors"] == 1
    assert s["cost_answer_usd"] == pytest.approx((330 + 330 + 330) / 1e6)
    assert "stop_reasons" in compare([rec])


async def test_run_eval_chat_mode(fake_embed):
    prompts = []

    async def llm(messages):
        prompts.append(messages)
        reply = "In the notes [1]." if len(messages) > 3 else '{"tool": "search_documents", "args": {"query": "cats"}}'
        return LLMResult(reply, TokenUsage(100, 10, 110))

    cfg = load_config(EVALS_DIR / "configs" / "chat.toml")
    cfg.chunk_size, cfg.chunk_overlap, cfg.top_k, cfg.recall_ks = 60, 10, 1, [1]
    rec = await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=llm), dataset=TINY)
    q1 = rec["questions"][0]
    assert "PROJECT KNOWLEDGE" in prompts[0][1]["content"], "it starts from what the question finds"
    assert q1["answer"] == "In the notes [1]." and q1["cited_recall"] == 1.0
    assert [s["tool"] for s in q1["agent_steps"]] == ["search_documents", None]


# ─── follow-up questions ──────────────────────────────────────────────────────

HISTORY = [{"role": "user", "content": "Tell me about cats."},
           {"role": "assistant", "content": "They are pets [1]."}]


def _followup() -> Dataset:
    first = replace(TINY.questions[0], history=HISTORY)
    return replace(TINY, questions=[first])


@pytest.mark.parametrize("mode", ["rag", "chat", "agent"])
async def test_the_model_gets_the_earlier_messages(fake_embed, mode):
    prompts = []

    async def llm(messages):
        prompts.append(list(messages))   # the loop adds to its list
        return LLMResult('{"answer": "In the notes [1]."}', TokenUsage(1, 1, 2))

    cfg = RunConfig(name="t", mode=mode, generate=True, chunk_size=60, chunk_overlap=10, top_k=1, recall_ks=[1])
    rec = await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=llm), dataset=_followup())
    sent = "\n".join(m["content"] for m in prompts[0])
    assert "Tell me about cats." in sent and "They are pets [1]." in sent
    assert prompts[0][-1]["content"] == TINY.questions[0].question
    assert rec["questions"][0]["history"] == HISTORY


async def test_deep_mode_refuses_follow_ups(fake_embed):
    cfg = RunConfig(name="t", mode="deep", generate=True)
    with pytest.raises(ValueError, match="takes no conversation"):
        await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=None), dataset=_followup())


def test_graders_see_the_earlier_messages():
    row = {"question": "And dogs?", "history": HISTORY}
    text = metrics.question_in_context(row)
    assert "User: Tell me about cats." in text and text.endswith("And dogs?")
    assert metrics.question_in_context({"question": "And dogs?"}) == "And dogs?", "runs saved before history"


def test_validate_rejects_history_that_ends_with_the_user():
    ds = _ds("brown fox")
    ds.questions[0].history = HISTORY[:1]
    with pytest.raises(DatasetError, match="history must alternate"):
        validate(ds)


def test_shipped_followup_configs_load():
    for name in ("followups", "followups_chat", "followups_agent"):
        ds = load_dataset(load_config(EVALS_DIR / "configs" / f"{name}.toml").dataset)
        assert ds.questions and all(q.history for q in ds.questions)


# ─── deep mode ────────────────────────────────────────────────────────────────

async def test_run_eval_deep_mode(fake_embed):
    seen_plan = []

    async def llm(messages):
        system, last = messages[0]["content"], messages[-1]["content"]
        usage = TokenUsage(100, 10, 110)
        if system.startswith("You plan research"):
            seen_plan.append(last)
            return LLMResult('{"questions": ["cats", "dogs walk"]}', usage)
        if system.startswith("You check research"):
            return LLMResult('{"questions": []}', usage)
        if system.startswith("You write a research report"):
            return LLMResult("From the notes [1].", usage)
        if len(messages) == 2:
            query = last.split("\n")[0]
            return LLMResult(json.dumps({"tool": "search_documents", "args": {"query": query}}), usage)
        return LLMResult('{"answer": "Found [1]."}', usage)

    cfg = RunConfig(name="deep", mode="deep", generate=True, chunk_size=60, chunk_overlap=10,
                    top_k=1, recall_ks=[1])
    rec = await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=llm), dataset=TINY)

    q1, q2, _q3 = rec["questions"]
    assert all(d.source in seen_plan[0] for d in TINY.documents)
    assert q1["answer"] == "From the notes [1]." and "answer_error" not in q1
    assert q1["stop_reason"] == "complete" and len(q1["deep"]["findings"]) == 2
    assert q1["usage_answer"]["total_tokens"] == 7 * 110, "every call is counted"
    assert len(q1["context"]) == 2, "judged against what the report writer was given"
    # Both researchers' passages were found; the report cites only the first.
    assert q2["agent_recall"] == 1.0 and q1["cited_recall"] == 1.0 and q2["cited_recall"] == 0.0
    assert rec["summary"]["mean_steps"] == 4.0
    assert "cited_recall" in compare([rec])


async def test_agent_mode_counts_what_its_researchers_did(fake_embed):
    async def llm(messages):
        last = messages[-1]["content"]
        if messages[1]["content"].startswith("part "):
            reply = '{"answer": "x [1]"}' if "results" in last else '{"tool": "search_documents", "args": {"query": "cats"}}'
        elif "researchers found" in last:
            reply = '{"answer": "From the notes [1]."}'
        else:
            reply = '{"tool": "research_parts", "args": {"questions": ["part a", "part b"]}}'
        return LLMResult(reply, TokenUsage(100, 10, 110))

    cfg = RunConfig(name="split", mode="agent", generate=True, chunk_size=60, chunk_overlap=10, top_k=1,
                    recall_ks=[1], agent_split=True)
    rec = await run_eval(cfg, RunnerDeps(vstore=FakeVectorStore(), llm=llm), dataset=TINY)
    q1 = rec["questions"][0]
    assert [s["tool"] for s in q1["agent_steps"]] == ["research_parts", *["search_documents", None] * 2, None]
    assert q1["usage_answer"]["total_tokens"] == 660
    assert rec["summary"]["mean_researchers"] == 2 and "mean_researchers" in compare([rec])


def test_shipped_deep_configs_load():
    for name in ("deep", "broad_agent", "broad_agent_long", "broad_research", "broad_deep", "deep_adversarial"):
        cfg = load_config(EVALS_DIR / "configs" / f"{name}.toml")
        assert cfg.generate and load_dataset(cfg.dataset).questions
