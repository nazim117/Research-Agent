# A decision-model judge (Gemini Decision), and waiting out rate limits.
# No network: httpx and the LLMs are faked.

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

from evals import judge as judge_mod
from evals import metrics
from evals.judge import DecisionScorer, JudgeSettings, load_judge, retry_wait
from evals.runner import RunConfig, summarize
from llm import LLMResult, TokenUsage


def _js(**kw):
    return JudgeSettings(_env_file=None, **kw)


def _claims_llm(claims):
    async def llm(messages):
        return LLMResult(text=json.dumps({"claims": claims}), usage=TokenUsage(50, 10, 60))
    return llm


def _decide(p_by_key):
    calls = []

    async def decide(input_text, questions):
        calls.append((input_text, questions))
        return {k: {"type": "noul", "noul": p_by_key[k]} for k in questions}, TokenUsage(100, 0, 100)
    decide.calls = calls
    return decide


# ─── settings ─────────────────────────────────────────────────────────────────

def test_decision_judge_needs_a_key_and_a_claims_llm():
    with pytest.raises(ValueError, match="JUDGE_API_KEY"):
        load_judge(_js(provider="gemini_decision", model="gemini-decision-2"), claims_llm=_claims_llm([]))
    with pytest.raises(ValueError, match="list the claims"):
        load_judge(_js(provider="gemini_decision", model="gemini-decision-2", api_key="k"))
    j = load_judge(_js(provider="gemini_decision", model="gemini-decision-2", api_key="k"),
                   claims_llm=_claims_llm([]))
    assert isinstance(j.scorer, DecisionScorer) and j.llm is None


async def test_decision_request_matches_the_api():
    response = MagicMock(status_code=200)
    response.json.return_value = {"answers": {"c0": {"noul": 0.9}}, "usage": {"total_input_tokens": 42}}
    client = AsyncMock()
    client.post.return_value = response
    client.__aenter__.return_value = client
    js = _js(provider="gemini_decision", model="gemini-decision-2", api_key="k",
             base_url="https://generativelanguage.googleapis.com/v1beta/openai/")   # ignored
    with patch("evals.judge.httpx.AsyncClient", return_value=client):
        answers, usage = await judge_mod._gemini_decide(js)("EXCERPTS", {"c0": {"type": "noul"}})
    url = client.post.call_args.args[0]
    kwargs = client.post.call_args.kwargs
    assert url == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert kwargs["headers"]["x-goog-api-key"] == "k"
    assert kwargs["json"] == {"model": "gemini-decision-2", "input": "EXCERPTS",
                              "questions": {"c0": {"type": "noul"}}}
    assert answers["c0"]["noul"] == 0.9 and usage == TokenUsage(42, 0, 42)


def _ollama_js(**kw):
    return _js(provider="ollama_decision", model="nimble", base_url="http://ollama:11434", **kw)


_YES_NO = {"type": "noul", "instructions": "ok?", "criteria": {"true_description": "T", "false_description": "F"}}


async def test_ollama_decision_request_matches_the_api():
    post = AsyncMock(return_value={"answers": {"c0": {"type": "noul", "noul": 0.9}}, "usage": {"input_tokens": 42}})
    with patch("evals.judge._post", post):
        answers, usage = await judge_mod._ollama_decide(_ollama_js())("STATE", {"c0": _YES_NO})
    url, payload = post.call_args.args[:2]
    assert url == "http://ollama:11434/v1/systemone"
    assert payload == {"model": "nimble", "state": "STATE", "questions": {
        "c0": {"type": "noul", "instructions": "ok?", "criteria": {"true": "T", "false": "F"}}}}
    assert answers["c0"]["noul"] == 0.9 and usage == TokenUsage(42, 0, 42)


async def test_text_the_model_would_cut_off_is_an_error_not_a_verdict():
    post = AsyncMock()
    with patch("evals.judge._post", post), pytest.raises(HTTPException, match="too long for judge nimble"):
        await judge_mod._ollama_decide(_ollama_js(max_input_tokens=512))("x" * 4000, {"c0": _YES_NO})
    post.assert_not_called()


async def test_ollama_decision_answers_must_cover_every_question():
    with patch("evals.judge._post", AsyncMock(return_value={"answers": {}})), \
            pytest.raises(HTTPException, match="no answer for"):
        await judge_mod._ollama_decide(_ollama_js())("STATE", {"c0": _YES_NO})


def test_ollama_decision_needs_no_key_and_is_free():
    j = load_judge(_ollama_js(), claims_llm=_claims_llm([]))
    assert isinstance(j.scorer, DecisionScorer) and j.prices_known


async def test_rejudge_reuses_the_listed_claims():
    from evals.runner import rejudge

    async def no_llm(messages):
        raise AssertionError("the claims were already listed")

    record = {
        "run_id": "r1", "config": {"name": "chat", "top_k": 1}, "summary": {"chunks_indexed": 1, "seconds": 1.0},
        "questions": [{"id": "q1", "question": "?", "answerable": False, "retrieval_ms": 1.0,
                       "expected_behavior": "answer", "answer": "A [1]", "context": ["text"], "retrieved": [],
                       "faithfulness": {"score": 1.0, "supported": 2, "total": 2, "error": None, "claims": [
                           {"claim": "one", "supported": True}, {"claim": "two", "supported": True}]}}],
    }
    new = await rejudge(record, DecisionScorer(_decide({"c0": 0.9, "c1": 0.1}), no_llm))
    f = new["questions"][0]["faithfulness"]
    assert [(c["claim"], c["supported"]) for c in f["claims"]] == [("one", True), ("two", False)]


# ─── scoring ──────────────────────────────────────────────────────────────────

async def test_each_claim_is_one_yes_no_question_against_the_excerpts():
    decide = _decide({"c0": 0.97, "c1": 0.5, "c2": 0.02})
    scorer = DecisionScorer(decide, _claims_llm(["A", "B", "C"]), threshold=0.5)
    f = await scorer.faithfulness(["first excerpt", "second"], "answer")
    assert [c["supported"] for c in f.claims] == [True, True, False]   # 0.5 is on the line: passes
    assert f.score == pytest.approx(2 / 3)
    input_text, questions = decide.calls[0]
    assert input_text == "EXCERPTS:\n[1] first excerpt\n\n[2] second"
    assert set(questions) == {"c0", "c1", "c2"} and "CLAIM: B" in questions["c1"]["instructions"]
    assert questions["c0"]["criteria"]["false_description"]
    # Claim listing is the answering LLM's cost; the decision model's is the judge's.
    assert f.claims_usage == TokenUsage(50, 10, 60) and f.usage == TokenUsage(100, 0, 100)


async def test_threshold_makes_the_judge_stricter():
    scorer = DecisionScorer(_decide({"c0": 0.7}), _claims_llm(["A"]), threshold=0.8)
    assert (await scorer.faithfulness(["x"], "a")).score == 0.0


async def test_no_claims_is_faithful_and_skips_the_decision_call():
    decide = _decide({})
    f = await DecisionScorer(decide, _claims_llm([]), 0.5).faithfulness(["x"], "The documents don't say.")
    assert f.score == 1.0 and not decide.calls


async def test_failures_are_recorded_not_raised():
    async def broken_llm(messages):
        return LLMResult(text="no json here", usage=TokenUsage())
    f = await DecisionScorer(_decide({}), broken_llm, 0.5).faithfulness(["x"], "a")
    assert f.score is None and f.error.startswith("listing claims")

    async def down(input_text, questions):
        raise HTTPException(502, "judge returned 404")
    f = await DecisionScorer(down, _claims_llm(["A"]), 0.5).faithfulness(["x"], "a")
    assert f.score is None and "404" in f.error
    b = await DecisionScorer(down, None, 0.5).behavior("q", "correct_premise", ["x"], "a")
    assert b.passed is None and "404" in b.error


async def test_behavior_is_one_question_with_the_rule():
    decide = _decide({"rule": 0.2})
    b = await DecisionScorer(decide, None, 0.5).behavior("q?", "correct_premise", ["x"], "a")
    assert b.passed is False and "0.20" in b.reason
    assert metrics.behavior_rule("correct_premise") in decide.calls[0][1]["rule"]["instructions"]


def test_claim_tokens_are_priced_at_the_answering_llm_rates():
    rows = [{"answerable": False, "retrieval_ms": 1.0, "faithfulness": {"score": 1.0},
             "usage_judge": {"prompt_tokens": 1_000_000},
             "usage_claims": {"prompt_tokens": 1_000_000}}]
    judge = load_judge(_js(provider="gemini_decision", model="m", api_key="k", input_price_per_million=0.1),
                       claims_llm=_claims_llm([]))
    cfg = RunConfig(name="r", generate=False, judge=True,
                    input_price_per_million=2.0, output_price_per_million=0.0)
    s = summarize(cfg, rows, 1, 1.0, prices_known=True, judge=judge)
    assert s["tokens_claims"]["prompt_tokens"] == 1_000_000
    assert s["cost_judge_usd"] == pytest.approx(0.1 + 2.0)


# ─── waiting on rate limits ───────────────────────────────────────────────────

def _resp(status, text="", headers=None):
    return httpx.Response(status, text=text, headers=headers or {})


def test_retry_wait_follows_the_providers_hint():
    assert retry_wait(_resp(429, headers={"retry-after": "7"}), 0) == 7
    assert retry_wait(_resp(429, '{"retryDelay": "12s"}'), 0) == 13
    assert retry_wait(_resp(429), 0) == 2 and retry_wait(_resp(429), 2) == 8
    assert retry_wait(_resp(429, headers={"retry-after": "9999"}), 0) == judge_mod.MAX_WAIT_S


def test_a_daily_quota_is_not_retried():
    assert retry_wait(_resp(429, "Quota exceeded for metric: ...RequestsPerDay..."), 0) is None


async def test_post_waits_and_retries_then_gives_up(monkeypatch):
    waits = []

    async def fake_sleep(s):
        waits.append(s)
    monkeypatch.setattr(judge_mod, "_sleep", fake_sleep)

    ok = MagicMock(status_code=200)
    ok.json.return_value = {"fine": True}
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.post.side_effect = [_resp(429), _resp(503), ok]
    with patch("evals.judge.httpx.AsyncClient", return_value=client):
        assert await judge_mod._post("u", {}, {}, 1, "judge", retries=3) == {"fine": True}
    assert waits == [2, 4]

    client.post.side_effect = [_resp(429)] * 3
    with patch("evals.judge.httpx.AsyncClient", return_value=client), \
            pytest.raises(HTTPException, match="429"):
        await judge_mod._post("u", {}, {}, 1, "judge", retries=2)


# ─── source labels on the judge's excerpts ────────────────────────────────────

def test_labeled_excerpts_use_saved_sources():
    row = {"context": ["a", "b"], "context_sources": ["x.md", "y.md"]}
    assert metrics.labeled_excerpts(row) == ["source: x.md\na", "source: y.md\nb"]


def test_labeled_excerpts_rebuild_older_runs():
    plain = {"context": ["a", "b"], "retrieved": [{"source": "x.md"}, {"source": "y.md"}, {"source": "z.md"}]}
    assert metrics.labeled_excerpts(plain, top_k=2) == ["source: x.md\na", "source: y.md\nb"]
    agent_row = {"context": ["a"], "agent_seen": [{"source": "x.md", "chunk_index": 0}]}
    assert metrics.labeled_excerpts(agent_row) == ["source: x.md\na"]


def test_labeled_excerpts_never_guess_a_label():
    # A duplicate chunk text was dropped, so 3 retrieved chunks gave 2 excerpts:
    # which label goes with which is unknown, so no labels at all.
    row = {"context": ["a", "b"], "retrieved": [{"source": "x"}, {"source": "y"}, {"source": "z"}]}
    assert metrics.labeled_excerpts(row, top_k=3) == ["a", "b"]
    assert metrics.labeled_excerpts({"context": ["a"]}) == ["a"]


async def test_rejudge_shows_the_judge_the_source_labels():
    from evals.runner import rejudge
    seen = []

    class Scorer:
        async def faithfulness(self, context, answer):
            seen.extend(context)
            return metrics.Faithfulness(1.0, 0, 0, [], TokenUsage())

        async def behavior(self, *a):
            raise AssertionError("not needed")

    record = {
        "run_id": "r1", "config": {"name": "baseline", "top_k": 1},
        "summary": {"chunks_indexed": 1, "seconds": 1.0},
        "questions": [{"id": "q1", "question": "?", "answerable": False, "retrieval_ms": 1.0,
                       "expected_behavior": "answer", "answer": "A [1]", "context": ["text"],
                       "retrieved": [{"source": "meeting-2026-03-04.md"}]}],
    }
    await rejudge(record, Scorer())
    assert seen == ["source: meeting-2026-03-04.md\ntext"]


def test_judge_prompts_leave_room_for_long_answers():
    # A cap of 8 dropped q07's false 9th claim once, passing a bad answer.
    assert metrics.MAX_CLAIMS >= 15
    for prompt in (metrics._JUDGE_SYSTEM, metrics._CLAIMS_SYSTEM):
        assert f"at most {metrics.MAX_CLAIMS}" in prompt and "at most 8" not in prompt


# ─── a judge reply cut off by the token limit says so ─────────────────────────

async def test_empty_cut_off_judge_reply_names_the_limit():
    response = MagicMock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
    client = AsyncMock()
    client.post.return_value = response
    client.__aenter__.return_value = client
    judge = load_judge(_js(provider="openai_compatible", model="m", base_url="https://x", api_key="k"))
    with patch("evals.judge.httpx.AsyncClient", return_value=client):
        f = await metrics.judge_faithfulness(judge.llm, ["ctx"], "answer")
    assert f.score is None and "JUDGE_MAX_TOKENS" in f.error and "8192" in f.error


async def test_half_written_json_says_it_was_cut_off():
    async def llm(messages):
        return LLMResult(text='{"claims": [{"claim": "x", "supp', usage=TokenUsage(), truncated=True)
    f = await metrics.judge_faithfulness(llm, ["ctx"], "answer")
    assert f.score is None and "cut off" in f.error


def test_default_gate_fails_on_a_real_faithfulness_slide():
    from evals.gate import evaluate, failed, load_gate
    from evals.run_config import EVALS_DIR
    checks = load_gate(EVALS_DIR / "gates" / "default.toml")
    faith = [c for c in checks if c.metric == "faithfulness"]
    assert {c.tier for c in faith} == {"fail", "warn"}

    def record(score):
        return {"run_id": "r", "dataset": {"name": "meadow"},
                "config": {"name": "r"}, "summary": {"faithfulness": score}}
    only = [c for c in checks if c.metric == "faithfulness"]
    assert not failed(evaluate(record(0.94), only))     # today's baseline passes
    assert failed(evaluate(record(0.80), only))         # a real slide fails
