# A separate judge model: settings, the two HTTP backends, rejudge, and
# comparing judges against one grading sheet.  No network: httpx is mocked.

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from evals import grading
from evals.judge import JudgeSettings, load_judge, strip_thinking
from evals.report import compare
from evals.runner import rejudge
from llm import LLMResult, TokenUsage

# ─── settings ─────────────────────────────────────────────────────────────────

def _js(**kw):
    # _env_file=None: the developer's real .env must not leak into the test.
    return JudgeSettings(_env_file=None, **kw)


def test_no_provider_means_no_separate_judge():
    assert load_judge(_js()) is None


@pytest.mark.parametrize("kw, match", [
    ({"provider": "gemini", "model": "m"}, "ollama, openai_compatible"),
    ({"provider": "ollama"}, "JUDGE_MODEL"),
    ({"provider": "openai_compatible", "model": "m", "base_url": "https://x"}, "JUDGE_API_KEY"),
])
def test_incomplete_settings_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        load_judge(_js(**kw))


def test_label_and_price_rules():
    local = load_judge(_js(provider="ollama", model="qwen3:8b"))
    assert local.label == "ollama:qwen3:8b" and local.prices_known  # local is free, not unknown
    cloud = load_judge(_js(provider="openai_compatible", model="g", base_url="https://x", api_key="k"))
    assert not cloud.prices_known  # a paid API with no prices: cost unknown, not $0
    named = load_judge(_js(provider="openai_compatible", model="g", base_url="https://x", api_key="k",
                           label="Gemini", input_price_per_million=0.1))
    assert named.label == "Gemini" and named.prices_known


def test_strip_thinking():
    assert strip_thinking('<think>maybe {"x": 1}</think>\n{"verdict": "pass"}') == '{"verdict": "pass"}'


# ─── HTTP backends ────────────────────────────────────────────────────────────

def _client(body):
    response = MagicMock(status_code=200)
    response.json.return_value = body
    client = AsyncMock()
    client.post.return_value = response
    client.__aenter__.return_value = client
    return client


async def test_ollama_judge_is_deterministic_and_does_not_think():
    client = _client({"message": {"content": "<think>hmm</think>{\"claims\": []}"},
                      "prompt_eval_count": 10, "eval_count": 3})
    judge = load_judge(_js(provider="ollama", model="qwen3:8b", base_url="http://gpu:11434"))
    with patch("evals.judge.httpx.AsyncClient", return_value=client):
        result = await judge.llm([{"role": "user", "content": "grade"}])
    url, = client.post.call_args.args
    payload = client.post.call_args.kwargs["json"]
    assert url == "http://gpu:11434/api/chat"
    assert payload["model"] == "qwen3:8b"
    assert payload["options"] == {"temperature": 0} and payload["think"] is False
    assert result.text == '{"claims": []}'
    assert result.usage == TokenUsage(10, 3, 13)


async def test_openai_compatible_judge_sends_key_and_cap():
    client = _client({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})
    judge = load_judge(_js(provider="openai_compatible", model="flash-lite",
                           base_url="https://api.example/v1/", api_key="sk-test", max_tokens=100))
    with patch("evals.judge.httpx.AsyncClient", return_value=client):
        result = await judge.llm([{"role": "user", "content": "grade"}])
    kw = client.post.call_args.kwargs
    assert client.post.call_args.args[0] == "https://api.example/v1/chat/completions"
    assert kw["headers"]["Authorization"] == "Bearer sk-test"
    assert kw["json"] == {"model": "flash-lite", "messages": [{"role": "user", "content": "grade"}],
                          "temperature": 0, "max_tokens": 100}
    assert result.usage.total_tokens == 7


# ─── rejudge ──────────────────────────────────────────────────────────────────

def _record():
    def row(i, expected="answer", **extra):
        return {"id": f"q{i}", "question": f"Q{i}?", "answerable": expected == "answer",
                "category": "typical", "expected_behavior": expected, "retrieved": [],
                "retrieval_ms": 1.0, "generation_ms": 1.0, **extra}
    rows = [
        row(1, answer="Yes [1].", context=["ctx"], citations={"cited": [1], "invalid": []},
            stray_links=[], recall={"1": 1.0}, reciprocal_rank=1.0, usage_answer={"total_tokens": 4},
            faithfulness={"score": 1.0, "claims": []}),
        row(2, expected="abstain", answer="Not in the documents.", context=["ctx"],
            citations={"cited": [], "invalid": []}, stray_links=[], usage_answer={"total_tokens": 4},
            behavior={"passed": True, "reason": "old"}),
        row(3, expected="abstain", answer_error="boom", usage_answer={"total_tokens": 0}),
    ]
    return {
        "run_id": "20261219-101413_baseline", "llm": "DeepSeek:deepseek-flash", "judge": None,
        "config": {"name": "baseline", "generate": True, "judge": True, "recall_ks": [1]},
        "dataset": {"name": "meadow", "fingerprint": "f"},
        "summary": {"chunks_indexed": 3, "seconds": 9.0, "cost_answer_usd": 0.5},
        "questions": rows,
    }


class _Judge:
    label = "ollama:qwen3:8b"
    input_price_per_million = output_price_per_million = 0.0
    prices_known = True


async def test_rejudge_redoes_only_the_judge_and_keeps_answers():
    seen = []

    async def judge_llm(messages):
        seen.append(messages[-1]["content"])
        if "RULE" in messages[-1]["content"]:
            return LLMResult('{"verdict": "fail", "reason": "it guessed"}', TokenUsage(1, 1, 2))
        return LLMResult('{"claims": [{"claim": "yes", "supported": false}]}', TokenUsage(1, 1, 2))

    old = _record()
    new = await rejudge(old, judge_llm, _Judge())

    assert new["rejudged_from"] == old["run_id"] and new["run_id"] != old["run_id"]
    assert new["judge"] == "ollama:qwen3:8b" and new["llm"] == old["llm"]
    q1, q2, q3 = new["questions"]
    assert q1["answer"] == "Yes [1]." and q1["faithfulness"]["score"] == 0.0
    assert q2["behavior"] == {"passed": False, "reason": "it guessed", "error": None}
    assert q3["faithfulness"]["error"] == "no answer to judge"   # no call for a failed answer
    assert len(seen) == 3                                       # q1 faith, q2 faith + behavior
    assert new["summary"]["faithfulness"] == 0.0                # every claim judged unsupported
    assert new["summary"]["behavior_pass_rate"] == 0.0
    assert new["summary"]["cost_answer_usd"] == 0.5             # answers weren't paid for again
    assert new["summary"]["cost_judge_usd"] == 0.0              # local judge: free
    assert old["questions"][0]["faithfulness"]["score"] == 1.0  # the original is untouched

    again = await rejudge(new, judge_llm, _Judge())
    assert again["rejudged_from"] == old["run_id"]              # always points at the answers' run
    assert again["config"]["name"] == "baseline_rejudged"


async def test_rejudge_refuses_runs_without_saved_excerpts():
    rec = _record()
    del rec["questions"][0]["context"]
    with pytest.raises(ValueError, match="excerpts"):
        await rejudge(rec, None)
    rec = _record()
    for r in rec["questions"]:
        r.pop("answer", None), r.pop("answer_error", None)
    with pytest.raises(ValueError, match="retrieval-only"):
        await rejudge(rec, None)


def test_compare_shows_which_model_judged():
    old = _record()
    old["summary"].update({"faithfulness": 0.9})
    new = {**_record(), "run_id": "r2", "judge": "ollama:qwen3:8b",
           "summary": {**old["summary"], "faithfulness": 1.0}}
    text = compare([old, new])
    line = next(ln for ln in text.splitlines() if ln.startswith("judge"))
    # An older run with no judge field was judged by its own LLM.
    assert "DeepSeek:deepseek-flash" in line and "ollama:qwen3:8b" in line


# ─── one sheet, several judges ───────────────────────────────────────────────

def _sheet(tmp_path, run_id="20261219-101413_baseline"):
    path = tmp_path / "sheet.toml"
    path.write_text(
        f'run = "unused"\nrun_id = "{run_id}"\n'
        '[[items]]\nid = "q1"\nfaithful = "no"\n'
        '[[items]]\nid = "q2"\nfaithful = "yes"\nbehavior_ok = "yes"\n'
    )
    return path


def test_agreement_accepts_a_rejudged_run_and_names_its_judge(tmp_path):
    rec = _record()
    rec["questions"][1]["faithfulness"] = {"score": 1.0, "claims": []}
    rejudged = {**rec, "run_id": "r9", "rejudged_from": rec["run_id"], "judge": "ollama:qwen3:8b"}
    report = grading.agreement(_sheet(tmp_path), run=rejudged)
    assert report["judge"] == "ollama:qwen3:8b"
    # q1: judge yes (1.0), you no -> lenient; q2: both yes.
    assert report["faithfulness"]["judge_yes_human_no"] == 1
    assert "ollama:qwen3:8b" in grading.format_judges([report, report])


def test_agreement_refuses_a_run_with_other_answers(tmp_path):
    other = {**_record(), "run_id": "20261220-090000_baseline"}
    with pytest.raises(ValueError, match="answers differ"):
        grading.agreement(_sheet(tmp_path), run=other)
