# Two judges (JUDGE_SOURCE_* for faithfulness) and grading in parallel.

import asyncio
from types import SimpleNamespace

import pytest

from evals import judge, metrics, runner
from evals.run_config import RunConfig
from llm import LLMResult, TokenUsage


class _Scorer:
    """Answers every check; records which ones it was asked."""

    def __init__(self, tokens=0):
        self.asked, self.usage = [], TokenUsage(tokens, 0, tokens)

    async def faithfulness(self, context, answer):
        self.asked.append("faithfulness")
        return metrics.Faithfulness(1.0, 1, 1, [], self.usage)

    async def behavior(self, *args):
        self.asked.append("behavior")
        return metrics.Behavior(True, "", self.usage)

    async def correctness(self, *args):
        self.asked.append("correctness")
        return metrics.Correctness("right", "", self.usage)


def _judge(scorer, label, price):
    return judge.Judge(scorer, label, price, 0.0, prices_known=True)


def _row(id="q1"):
    return {
        "id": id, "question": "Which port?", "category": "typical", "expected_behavior": "abstain",
        "answerable": False, "retrieval_ms": 1.0, "answer": "8090 [1].", "retrieved": [],
        "context": ["The port is 8090."], "reference_answer": "8090", "usage_answer": {},
    }


def _record(n=1):
    return {
        "run_id": "r1", "config": {"name": "chat", "top_k": 1}, "summary": {"chunks_indexed": 1, "seconds": 1.0},
        "questions": [_row(f"q{i}") for i in range(n)],
    }


async def test_each_judge_gets_its_own_checks_and_prices():
    main, source = _Scorer(1_000_000), _Scorer(1_000_000)
    new = await runner.rejudge(_record(), main, _judge(main, "deepseek", 0.5), _judge(source, "nimble", 2.0))
    assert source.asked == ["faithfulness"]
    assert sorted(main.asked) == ["behavior", "correctness"]
    assert new["judge"] == "deepseek, sources: nimble"
    s = new["summary"]
    assert s["tokens_judge"]["prompt_tokens"] == 2_000_000
    assert s["tokens_source_judge"]["prompt_tokens"] == 1_000_000
    assert s["cost_judge_usd"] == pytest.approx(2 * 0.5 + 2.0)


async def test_without_a_source_judge_one_judge_does_everything():
    main = _Scorer(10)
    new = await runner.rejudge(_record(), main, _judge(main, "deepseek", 0.5))
    assert sorted(main.asked) == ["behavior", "correctness", "faithfulness"]
    assert new["judge"] == "deepseek" and "tokens_source_judge" not in new["summary"]


def test_an_unknown_price_makes_the_total_unknown():
    source = judge.Judge(None, "x", 0.0, 0.0, prices_known=False)
    row = {**_row(), "faithfulness": {"score": 1.0}, "usage_judge": {}, "usage_source_judge": {}}
    s = runner.summarize(RunConfig(name="c", judge=True), [row], 1, 1.0, source_judge=source)
    assert s["cost_judge_usd"] is None


def test_source_settings_have_their_own_prefix(monkeypatch):
    for name in ("PROVIDER", "MODEL", "SOURCE_PROVIDER", "SOURCE_MODEL"):
        monkeypatch.setenv(f"JUDGE_{name}", "")
    assert judge.load_source_judge() is None

    async def claims_llm(messages):
        return LLMResult("")

    monkeypatch.setenv("JUDGE_SOURCE_MODEL", "nimble")
    with pytest.raises(ValueError, match="JUDGE_SOURCE_PROVIDER is not"):
        judge.load_source_judge(claims_llm)
    monkeypatch.setenv("JUDGE_SOURCE_PROVIDER", "ollama_decision")
    assert judge.load_source_judge(claims_llm).label == "ollama_decision:nimble"
    assert judge.load_judge(claims_llm=claims_llm) is None      # the main judge is unaffected


async def test_answers_are_graded_in_parallel_up_to_the_limit(monkeypatch):
    monkeypatch.setattr(runner, "settings", SimpleNamespace(llm_parallel=3, llm_provider="openai_compatible"))
    running = most = 0

    class Slow(_Scorer):
        async def faithfulness(self, context, answer):
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.01)
            running -= 1
            return await super().faithfulness(context, answer)

    rows = [_row(f"q{i}") for i in range(8)]
    await runner._grade_rows([(r, None) for r in rows], Slow(), 1)
    assert most == 3
    assert all(r["correctness"]["verdict"] == "right" for r in rows)


async def test_a_local_model_takes_one_request_at_a_time():
    running = most = 0

    async def model(x):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.001)
        running -= 1
        return x

    call = judge.one_at_a_time(model)
    assert await asyncio.gather(*(call(i) for i in range(5))) == list(range(5))
    assert most == 1
