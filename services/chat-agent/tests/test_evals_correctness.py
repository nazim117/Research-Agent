# Unit tests for the correctness check: each answer compared with the dataset's
# reference answer by an LLM judge, and where that verdict ends up.

import copy
import tomllib

from fastapi import HTTPException

from config import settings
from evals import gate, grading, judge, metrics, report, runner
from evals.dataset import load_dataset
from evals.run_config import EVALS_DIR, load_config
from llm import LLMResult, TokenUsage


def _llm(*replies, seen=None):
    queue = list(replies)

    async def llm(messages):
        if seen is not None:
            seen.append(messages)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(reply, TokenUsage(10, 5))
    return llm


def _reply(verdict):
    return f'{{"reason": "because", "verdict": "{verdict}"}}'


async def test_judge_sees_question_reference_and_answer():
    seen = []
    c = await metrics.judge_correctness(_llm(_reply("Wrong"), seen=seen), "Which port?", "8090", "Not found.")
    assert (c.verdict, c.reason, c.error) == ("wrong", "because", None)
    assert all(part in seen[0][1]["content"] for part in ("Which port?", "8090", "Not found."))


async def test_unusable_replies_are_retried_then_recorded():
    c = await metrics.judge_correctness(_llm(_reply("maybe"), _reply("right")), "q", "ref", "a")
    assert c.verdict == "right" and c.usage.prompt_tokens == 20
    c = await metrics.judge_correctness(_llm("no json", HTTPException(502, "down")), "q", "ref", "a")
    assert c.verdict is None and "502" in c.error


async def test_decision_judge_asks_one_question():
    async def decide(material, questions):
        assert "REFERENCE:\n8090" in material and list(questions) == ["right"]
        return {"right": {"noul": 0.4}}, TokenUsage(7, 0)

    c = await judge.DecisionScorer(decide, _llm(), 0.5).correctness("q", "8090", "8080")
    assert (c.verdict, c.reason) == ("wrong", "P(right) = 0.40")


def _row(id="q1", **kw):
    return {
        "id": id, "question": "Which port?", "category": "typical", "expected": [], "answer": "8090 [1].",
        "retrieved": [], "context": ["The port is 8090."], "reference_answer": "8090", **kw,
    }


CLAIMS = '{"claims": [{"claim": "port 8090", "supported": true}]}'


async def test_only_questions_with_a_reference_are_compared():
    row = _row()
    await runner._judge_row(row, judge.ChatScorer(_llm(CLAIMS, _reply("right"))))
    assert row["correctness"] == {"verdict": "right", "reason": "because", "error": None}
    assert row["usage_judge"]["prompt_tokens"] == 20
    row = _row(reference_answer="")
    await runner._judge_row(row, judge.ChatScorer(_llm(CLAIMS)))
    assert "correctness" not in row


async def test_no_answer_counts_as_wrong_without_asking_the_judge():
    row = _row(answer="", answer_error="LLM error 502")
    await runner._judge_row(row, judge.ChatScorer(_llm()))
    assert row["correctness"]["verdict"] == "wrong"


def _verdicts(*verdicts):
    return [_row(f"q{i}", correctness={"verdict": v, "reason": "", "error": None}) for i, v in enumerate(verdicts)]


def test_rates_leave_out_unusable_verdicts():
    out = runner._quality(_verdicts("right", "right", "incomplete", "wrong", None))
    assert (out["right_rate"], out["incomplete_rate"], out["wrong_rate"]) == (0.5, 0.25, 0.25)
    assert runner._quality([_row()])["right_rate"] is None


def test_report_flags_answers_that_are_not_right():
    flags = [report._flags(r) for r in _verdicts("right", "incomplete", "wrong")]
    assert "!" not in flags[0] and "!incomplete" in flags[1] and "!wrong" in flags[2]


def test_right_rate_is_a_judge_metric_and_only_warns():
    assert "right_rate" in gate.JUDGE_METRICS
    checks = tomllib.loads((EVALS_DIR / "gates" / "default.toml").read_text(encoding="utf-8"))["check"]
    assert {c["tier"] for c in checks if c["metric"] == "right_rate"} == {"warn"}


def test_your_grade_is_compared_with_the_judges(tmp_path):
    rows = _verdicts("right", "incomplete")
    for r in rows:
        r["faithfulness"] = {"score": 1.0, "claims": [], "error": None}
    record = {"run_id": "r1", "config": {"name": "chat", "top_k": 3}, "dataset": {"name": "d"}, "questions": rows}
    text = grading.make_sheet(copy.deepcopy(record), "r1.json")
    assert 'reference = "8090"' in text and "incomplete" not in text.split("[[items]]", 1)[1]
    path = tmp_path / "sheet.toml"
    path.write_text(text.replace('correct = ""', 'correct = "yes"').replace('faithful = ""', 'faithful = "yes"'))
    result = grading.agreement(path, run=record)["correctness"]
    assert result["agreement"] == 0.5


def test_long_documents_dataset_and_piece_size_configs_load():
    ds = load_dataset(EVALS_DIR / "datasets" / "longdocs" / "dataset.toml")
    assert all(q.reference_answer for q in ds.questions)
    assert max(len(d.text) for d in ds.documents) > 100_000
    chars = {n: (c := load_config(EVALS_DIR / "configs" / f"{n}.toml")).chunk_size * c.top_k
             for n in ("chat", "chat_500", "chat_top6", "chat_large", "chat_xlarge")}
    assert chars["chat_top6"] == chars["chat_large"] == 2 * chars["chat_500"]
    assert chars["chat"] == chars["chat_xlarge"] == 4 * chars["chat_500"]


def test_chat_config_matches_the_apps_defaults():
    app = {name: field.default for name, field in type(settings).model_fields.items()}
    cfg = load_config(EVALS_DIR / "configs" / "chat.toml")
    assert (cfg.chunk_size, cfg.chunk_overlap, cfg.top_k, cfg.agent_max_steps) == (
        app["rag_chunk_size"], app["rag_chunk_overlap"], app["rag_top_k"], app["chat_max_steps"])
