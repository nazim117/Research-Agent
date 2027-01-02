"""Unit tests for agent.py — the /research tool loop.

The LLM is a script: a list of replies handed out in order, so each test
spells out exactly what the "model" decides at every step.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

import agent
import chat_pipeline
from agent import AgentLimits, Source, Tool, ToolError, parse_action, run_agent
from llm import LLMResult, TokenUsage, _agent_reply
from rag import Chunk
from web_tools import WebToolError

QUESTION = "When does the meadow project launch?"


def scripted(*replies, usage=TokenUsage(100, 20, 120)):
    """An llm(messages) that returns the replies in order and records calls."""
    calls: list[list[dict]] = []
    queue = list(replies)

    async def llm(messages):
        calls.append([dict(m) for m in messages])
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        return LLMResult(reply, usage)

    llm.calls = calls
    return llm


def search(name="search_documents", results=None, log=None):
    async def run(args):
        if log is not None:
            log.append(args)
        q = args.get("query", "")
        return results(q) if results else [Source("plan.md", 0, f"text about {q}")]
    return Tool(name, f"{name} {{\"query\": \"...\"}}", run)


def tool_call(query, tool="search_documents"):
    return {"thought": "look it up", "tool": tool, "args": {"query": query}}


def answer(text):
    return {"thought": "enough", "answer": text}


# ─── parse_action ─────────────────────────────────────────────────────────────

def test_parse_action_tolerates_fences_and_prose():
    assert parse_action('Sure.\n```json\n{"answer": "x"}\n```') == {"answer": "x"}


def test_parse_action_skips_braces_that_are_not_json():
    assert parse_action('Using {braces} here. {"tool": "t", "args": {}}') == {"tool": "t", "args": {}}


def test_parse_action_accepts_line_breaks_in_a_string():
    # Seen with DeepSeek: a long answer with real line breaks.  It used to be
    # rejected, so the raw JSON was shown as the answer on the last step.
    assert parse_action('{"thought": "t", "answer": "One [1].\n\n**Two** [2]."}')["answer"] == "One [1].\n\n**Two** [2]."


def test_parse_action_accepts_unescaped_quotes_in_an_answer():
    reply = '{"thought": "t", "answer": "It says "same hardware" [2].\\nAnd \\"fast\\" [3]."}'
    assert parse_action(reply)["answer"] == 'It says "same hardware" [2].\nAnd "fast" [3].'


# Seen with DeepSeek on "Who founded Harbor Data?": shown to the user as the answer.
DSML = (
    '<｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name="search_notion"> '
    '<｜｜DSML｜｜ parameter name="query" string="true">Harbor Data</｜｜DSML｜｜ parameter> '
    '</｜｜DSML｜｜ invoke> </｜｜DSML｜｜ calls>'
)


def test_parse_action_reads_deepseeks_own_tool_calls():
    assert parse_action(DSML) == {"tool": "search_notion", "args": {"query": "Harbor Data"}}
    nested = ('<｜DSML｜function_calls>\n<｜DSML｜invoke name="t">\n<｜DSML｜parameter name="args" string="false">'
              '{"query": "x"}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>')
    assert parse_action(nested) == {"tool": "t", "args": {"query": "x"}}


def test_parse_action_takes_one_call_and_survives_a_cut_off_one():
    assert parse_action(DSML + DSML.replace("Harbor", "Other"))["args"] == {"query": "Harbor Data"}
    assert parse_action(DSML[:110]) == {"tool": "search_notion", "args": {}}


def test_parse_action_leaves_an_answer_about_the_markup_alone():
    assert parse_action(json.dumps({"answer": f"It writes {DSML}"})) == {"answer": f"It writes {DSML}"}


async def test_deepseeks_own_tool_call_runs_and_is_never_the_answer():
    log = []
    start = agent.Start([{"role": "user", "content": "Who founded Harbor Data?"}], plain_answers=True)
    llm = scripted(DSML, answer("I couldn't find it."))
    out = await run_agent("Who founded Harbor Data?", [search("search_notion", log=log)], llm, start=start)
    assert log == [{"query": "Harbor Data"}]
    assert out.answer == "I couldn't find it."
    # Also when it may no longer search.
    out = await run_agent("q", [search("search_notion")], scripted(DSML, DSML), AgentLimits(max_steps=1), start=start)
    assert "DSML" not in out.answer


async def test_thinking_is_in_the_steps_but_not_sent_back_to_the_model():
    sent = []

    async def llm(messages):
        sent.append(json.dumps(messages))
        reply = tool_call("launch") if len(sent) == 1 else answer("March [1].")
        return LLMResult(json.dumps(reply), TokenUsage(1, 1, 2), thinking=f"secret thought {len(sent)}")

    out = await run_agent(QUESTION, [search()], llm)
    assert [agent.step_to_dict(s)["thinking"] for s in out.steps] == ["secret thought 1", "secret thought 2"]
    assert "secret thought" not in sent[1]


def test_parse_action_rejects_no_json():
    with pytest.raises(ValueError):
        parse_action("I think the answer is March.")


# ─── The loop ─────────────────────────────────────────────────────────────────

async def test_answers_without_tools():
    llm = scripted(answer("I could not find it."))
    r = await run_agent(QUESTION, [search()], llm)
    assert (r.answer, r.stop_reason, len(r.steps)) == ("I could not find it.", "answered", 1)
    assert llm.calls[0][0]["role"] == "system" and "search_documents" in llm.calls[0][0]["content"]
    assert llm.calls[0][1] == {"role": "user", "content": QUESTION}


async def test_tool_then_answer_feeds_the_observation_back():
    log = []
    llm = scripted(tool_call("launch date"), answer("It launches in March [1]."))
    r = await run_agent(QUESTION, [search(log=log)], llm)

    assert r.stop_reason == "answered" and r.answer == "It launches in March [1]."
    assert log == [{"query": "launch date"}]
    second_call = llm.calls[1]
    assert second_call[-2]["role"] == "assistant"            # the model's tool call
    assert second_call[-1]["role"] == "user"                 # the observation
    assert "[1] source: plan.md" in second_call[-1]["content"]
    assert [c.ref for c in r.citations] == [1] and r.citations[0].source == "plan.md"
    assert r.steps[0].tool == "search_documents" and r.steps[0].thought == "look it up"


async def test_usage_is_summed_over_every_call_and_priced():
    llm = scripted(tool_call("a"), answer("done"), usage=TokenUsage(1000, 100, 1100))
    limits = AgentLimits(input_price_per_million=1.0, output_price_per_million=2.0)
    r = await run_agent(QUESTION, [search()], llm, limits)
    assert r.usage == TokenUsage(2000, 200, 2200)
    assert r.cost_usd == pytest.approx((2000 * 1.0 + 200 * 2.0) / 1e6)


async def test_cost_is_unknown_without_prices():
    r = await run_agent(QUESTION, [search()], scripted(answer("x")))
    assert r.cost_usd is None


async def test_citation_numbers_are_stable_across_steps():
    same = lambda q: [Source("plan.md", 0, "the same chunk")]
    llm = scripted(tool_call("a"), tool_call("b"), answer("x [1]"))
    r = await run_agent(QUESTION, [search(results=same)], llm)
    assert len(r.citations) == 1
    assert "[1] (already shown above)" in llm.calls[2][-1]["content"]


async def test_the_model_is_told_how_many_steps_are_left():
    llm = scripted(tool_call("a"), tool_call("b"), answer("x [1]"))
    await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=3))
    assert "(2 steps left" in llm.calls[1][-1]["content"]
    assert "(1 step left" in llm.calls[2][-2]["content"]


async def test_step_limit_forces_an_answer_on_the_last_step():
    llm = scripted(tool_call("a"), tool_call("b"), answer("best effort"))
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=3))
    assert r.stop_reason == "answered" and r.answer == "best effort"
    assert "last step" in llm.calls[2][-1]["content"]
    assert "last step" not in llm.calls[1][-1]["content"]


async def test_ignored_final_step_gets_one_rescue_call_that_answers():
    # The model asks for another tool on its last step; the rescue call
    # (tools off, plain text) still produces an answer.
    llm = scripted(tool_call("a"), tool_call("b"), "Launch is in March [1].")
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=2))
    assert (r.stop_reason, r.answer, len(llm.calls)) == ("answered", "Launch is in March [1].", 3)
    assert r.steps[1].error == "did not answer on the final step"
    assert r.steps[1].tool == "search_documents", "what it asked for is kept in the trace"
    assert len(r.steps) == 3 and r.steps[2].error is None
    assert "cannot use any more tools" in llm.calls[2][-1]["content"]
    assert r.usage.total_tokens == 3 * 120, "the rescue call is paid for and counted"


async def test_rescue_accepts_a_json_answer_too():
    llm = scripted(tool_call("a"), tool_call("b"), answer("March [1]."))
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=2))
    assert (r.stop_reason, r.answer) == ("answered", "March [1].")


async def test_step_limit_stops_when_even_the_rescue_asks_for_a_tool():
    llm = scripted(tool_call("a"), tool_call("b"), tool_call("c"))
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=2))
    assert (r.stop_reason, r.answer, len(llm.calls)) == ("max_steps", "", 3)
    assert r.steps[-1].error == "no answer in the rescue reply"


async def test_token_budget_forces_the_final_step_early():
    # Each call costs 120 tokens.  After call 1 (120 spent), one more call
    # would reach 240 > 200, so call 2 must be the final one.
    llm = scripted(tool_call("a"), answer("short"))
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=6, max_tokens=200))
    assert r.stop_reason == "answered" and len(llm.calls) == 2
    assert "last step" in llm.calls[1][-1]["content"]


async def test_a_run_that_is_over_budget_still_answers():
    llm = scripted(tool_call("a"), answer("short"), usage=TokenUsage(500, 100, 600))
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_tokens=200))
    assert (r.answer, r.stop_reason, len(llm.calls)) == ("short", "answered", 2)
    assert "last step" in llm.calls[1][-1]["content"]


async def test_arguments_next_to_the_tool_name_are_accepted():
    log = []
    llm = scripted({"thought": "t", "tool": "search_documents", "query": "launch"}, answer("March [1]."))
    r = await run_agent(QUESTION, [search(log=log)], llm)
    assert log == [{"query": "launch"}] and r.steps[0].error is None


async def test_dollar_budget_applies_when_prices_are_known():
    limits = AgentLimits(max_tokens=0, max_cost_usd=0.001,
                         input_price_per_million=10.0, output_price_per_million=10.0)
    # 120 tokens * $10/M = $0.0012 per call: over budget after the first call.
    llm = scripted(tool_call("a"), answer("short"))
    r = await run_agent(QUESTION, [search()], llm, limits)
    assert r.answer == "short" and "last step" in llm.calls[1][-1]["content"]


async def test_dollar_budget_is_ignored_without_prices():
    limits = AgentLimits(max_tokens=0, max_cost_usd=0.000001)
    llm = scripted(tool_call("a"), answer("x"))
    assert (await run_agent(QUESTION, [search()], llm, limits)).stop_reason == "answered"


async def test_malformed_reply_gets_a_correction_and_can_recover():
    llm = scripted("The answer is probably March.", answer("March [1]"))
    r = await run_agent(QUESTION, [search()], llm)
    assert r.stop_reason == "answered"
    assert r.steps[0].error == "reply was not a JSON object"
    assert "not a JSON object" in llm.calls[1][-1]["content"]


async def test_json_that_is_neither_a_tool_call_nor_an_answer_is_corrected():
    # Seen with ministral-3: the tool's name as a key instead of under "tool".
    broken = {"thought": "t", "search_documents": {"query": "launch"}}
    llm = scripted(broken, answer("March [1]"))
    r = await run_agent(QUESTION, [search()], llm)
    assert r.steps[0].error == "reply was not a JSON object" and r.steps[0].tool is None
    assert r.answer == "March [1]"


async def test_broken_json_on_the_last_step_is_not_shown():
    llm = scripted('{"thought": "t", "answer": {"Ant": 42,000 reads [1]}}', "Ant does 42,000 reads [1].")
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=1))
    assert r.answer == "Ant does 42,000 reads [1]."


async def test_one_empty_reply_is_asked_for_again():
    llm = scripted("", answer("March"))
    r = await run_agent(QUESTION, [search()], llm)
    assert r.answer == "March" and r.steps[0].error == "the reply was empty"
    assert "Your reply was empty" in llm.calls[1][-1]["content"]
    assert all(m["content"] for m in llm.calls[1]), "some providers refuse an empty message"


@pytest.mark.parametrize("max_steps", [12, 2, 1])
async def test_two_empty_replies_in_a_row_stop_the_run(max_steps):
    llm = scripted("", " ", answer("never asked for"))
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=max_steps))
    assert r.answer == "" and len(llm.calls) == 2
    assert "empty reply twice" in r.steps[-1].error


async def test_the_llm_is_told_which_json_fits_each_step():
    seen = []

    async def llm(messages):
        wanted = _agent_reply.get()
        seen.append(wanted and wanted.schema)
        return LLMResult(json.dumps(tool_call("again")))
    await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=2))
    any_step, last_step, rescue = seen
    assert any_step["anyOf"][0]["properties"]["tool"]["enum"] == ["search_documents"]
    assert last_step["required"] == ["thought", "answer"], "no more tools"
    assert last_step["properties"]["answer"] == {"type": "string"}
    assert rescue is None, "the rescue answer is plain text"
    assert _agent_reply.get() is None, "nothing after the loop is limited"


@pytest.mark.parametrize("value, shown", [
    ("March [1].", "March [1]."),
    ({"max_size": "64 KB", "source": "[1]"}, "- max size: 64 KB\n- source: [1]"),
    ({"Ant": {"reads": 5, "ok": True}, "refs": ["[1]", "[2]"]}, "- Ant: reads: 5, ok: Yes\n- refs: [1], [2]"),
    (["a [1]", "b [2]"], "- a [1]\n- b [2]"),
    (28, "28"),
    (None, ""),
])
def test_an_answer_that_is_not_text_is_made_readable(value, shown):
    assert agent._answer_text({"answer": value}) == shown


async def test_unknown_tool_is_reported_to_the_model():
    llm = scripted(tool_call("x", tool="delete_everything"), answer("ok"))
    r = await run_agent(QUESTION, [search()], llm)
    assert r.steps[0].error == "unknown tool"
    assert "Available tools: search_documents" in llm.calls[1][-1]["content"]


async def test_bad_tool_args_become_an_observation():
    llm = scripted({"tool": "search_documents", "args": {}}, answer("ok"))
    tool = agent.document_search_tool(lambda q: pytest.fail("must not search"))
    r = await run_agent(QUESTION, [tool], llm)
    assert "query" in r.steps[0].error
    assert "search_documents failed" in llm.calls[1][-1]["content"]


async def test_llm_error_stops_the_loop_cleanly():
    llm = scripted(tool_call("a"), HTTPException(502, "used all output tokens"))
    r = await run_agent(QUESTION, [search()], llm)
    assert (r.stop_reason, r.answer) == ("llm_error", "")
    assert "502" in r.steps[-1].error
    assert len(r.citations) == 1, "what was found before the error is kept"


async def test_empty_search_says_so():
    llm = scripted(tool_call("zzz"), answer("not found"))
    await run_agent(QUESTION, [search(results=lambda q: [])], llm)
    assert llm.calls[1][-1]["content"].startswith("search_documents found nothing.")


# ─── Production tools ─────────────────────────────────────────────────────────

async def test_web_search_tool_maps_results_to_sources():
    calls = []

    async def fake_search(query, limit):
        calls.append((query, limit))
        return [{"title": "T", "url": "https://x.test", "snippet": "S"}]

    found = await agent.web_search_tool(fake_search).run({"query": "q"})
    assert calls == [("q", 5)]
    assert found == [Source("https://x.test", 0, "T\nS")]


async def test_web_search_tool_shows_the_date():
    async def fake_search(query, limit):
        return [{"title": "T", "url": "https://x.test", "snippet": "S", "date": "2026-01-02"}]

    found = await agent.web_search_tool(fake_search).run({"query": "q"})
    assert found[0].text == "T (dated 2026-01-02)\nS"


async def test_a_failed_web_search_becomes_a_tool_error():
    async def broken(query, limit):
        raise WebToolError("searxng down")

    with pytest.raises(ToolError, match="searxng down"):
        await agent.web_search_tool(broken).run({"query": "q"})


async def test_production_tools_scope_search_to_the_project():
    from types import SimpleNamespace

    seen = []

    class Retriever:
        async def retrieve(self, project_id, query, exclude_sources=()):
            seen.append((project_id, query, set(exclude_sources)))
            return [Chunk(0.9, "a.md", 2, "chunk text")]

    class DocState:
        async def get_disabled_sources(self, project_id):
            return {"hidden.md"}

    deps = SimpleNamespace(retriever=Retriever(), document_state_store=DocState(),
                           web_search=None, web_fetch=None)
    tools = chat_pipeline.production_tools(deps, "proj-1", web=False)
    assert [t.name for t in tools] == ["search_documents"]
    assert await tools[0].run({"query": "q"}) == [Source("a.md", 2, "chunk text")]
    assert seen == [("proj-1", "q", {"hidden.md"})]

    assert [t.name for t in chat_pipeline.production_tools(deps, "proj-1", web=True)] == [
        "search_documents", "web_search", "read_page",
    ]


# ─── POST /research ───────────────────────────────────────────────────────────

async def test_research_route_end_to_end():

    from httpx import ASGITransport, AsyncClient

    import main

    seen = []

    async def fake_retrieve(project_id, query, k, vstore, score_threshold=None, exclude_sources=None):
        seen.append((project_id, query))
        return [Chunk(0.9, "plan.md", 0, "Launch is in March.")]

    llm = scripted(tool_call("launch"), answer("March [1]."))
    with (
        patch.object(main.settings, "research_max_steps", 4),
        patch.object(main.settings, "research_max_tokens", 0),
        patch.object(main.settings, "llm_input_price_per_million", 0.0),
        patch.object(main.settings, "llm_output_price_per_million", 0.0),
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.rag.retrieve", side_effect=fake_retrieve),
        patch("main.document_state_store.get_disabled_sources", new_callable=AsyncMock, return_value=set()),
        patch("main.chat_with_usage", side_effect=llm),
    ):
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            resp = await client.post("/research", json={"project_id": "p1", "message": QUESTION, "max_steps": 10})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["answer"] == "March [1]." and body["stop_reason"] == "answered"
    assert body["citations"] == [{"ref": 1, "source": "plan.md", "chunk_index": 0,
                                  "text": "Launch is in March."}]
    assert [s["tool"] for s in body["steps"]] == ["search_documents", None]
    assert body["total_tokens"] == 240 and body["cost_usd"] is None
    assert seen == [("p1", "launch")]
    assert "4 steps" in llm.calls[0][0]["content"], "max_steps is capped by the setting"
    assert "web_search" not in llm.calls[0][0]["content"], "web is off unless requested"
    assert "read_page" not in llm.calls[0][0]["content"]


# ─── Progress events and POST /research/stream ────────────────────────────────

async def test_events_follow_each_step():
    events = []

    async def on_event(e):
        events.append(e)

    llm = scripted(tool_call("launch"), answer("March [1]."))
    await run_agent(QUESTION, [search()], llm, on_event=on_event)

    assert [e["type"] for e in events] == [
        "step_start", "action", "step_done",
        "step_start", "action", "step_done",
    ]
    assert events[1] == {"type": "action", "step": 1, "thought": "look it up",
                         "tool": "search_documents", "args": {"query": "launch"}}
    assert events[2]["step"]["observation"].startswith("search_documents results")
    assert events[4]["tool"] is None, "an answer is an action with no tool"


async def test_events_on_llm_error_end_with_the_failed_step():
    events = []

    async def on_event(e):
        events.append(e)

    llm = scripted(HTTPException(504, "slow"))
    await run_agent(QUESTION, [search()], llm, on_event=on_event)
    assert [e["type"] for e in events] == ["step_start", "step_done"]
    assert "504" in events[-1]["step"]["error"]


async def test_research_stream_emits_ndjson_events_then_done():

    from httpx import ASGITransport, AsyncClient

    import main

    async def fake_retrieve(project_id, query, k, vstore, score_threshold=None, exclude_sources=None):
        return [Chunk(0.9, "plan.md", 0, "Launch is in March.")]

    llm = scripted(tool_call("launch"), answer("March [1]."))
    with (
        patch.object(main.settings, "research_max_tokens", 0),
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.rag.retrieve", side_effect=fake_retrieve),
        patch("main.document_state_store.get_disabled_sources", new_callable=AsyncMock, return_value=set()),
        patch("main.chat_with_usage", side_effect=llm),
    ):
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            resp = await client.post("/research/stream", json={"project_id": "p1", "message": QUESTION})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in resp.text.splitlines()]
    assert [e["type"] for e in events] == [
        "step_start", "action", "step_done", "step_start", "action", "step_done", "done",
    ]
    done = events[-1]
    assert done["answer"] == "March [1]." and done["stop_reason"] == "answered"
    assert done["citations"] == [{"ref": 1, "source": "plan.md", "chunk_index": 0,
                                 "text": "Launch is in March."}]


async def test_a_crashing_tool_becomes_an_observation_and_the_agent_still_answers():
    async def broken(args):
        raise TypeError("'NoneType' object is not iterable")

    tools = [search(), Tool("web_search", "web_search", broken)]
    llm = scripted(tool_call("a"), tool_call("b", tool="web_search"), answer("From the documents [1]."))
    r = await run_agent(QUESTION, tools, llm)

    assert (r.stop_reason, r.answer) == ("answered", "From the documents [1].")
    assert "TypeError" in r.steps[1].error
    assert "failed unexpectedly" in llm.calls[2][-1]["content"]
    assert len(r.citations) == 1, "results from earlier steps are kept"


async def test_plain_text_on_the_final_step_is_taken_as_the_answer():
    llm = scripted(tool_call("a"), "Launch is in March [1].")
    r = await run_agent(QUESTION, [search()], llm, AgentLimits(max_steps=2))
    assert (r.stop_reason, r.answer) == ("answered", "Launch is in March [1].")


async def test_research_stream_reports_failures_in_band():

    from httpx import ASGITransport, AsyncClient

    import main

    # Tool failures become observations, so the in-band error path is for
    # anything else, such as an unexpected exception from the LLM client.
    with (
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.chat_with_usage", side_effect=scripted(RuntimeError("qdrant is down"))),
    ):
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            resp = await client.post("/research/stream", json={"project_id": "p1", "message": QUESTION})

    events = [json.loads(line) for line in resp.text.splitlines()]
    assert events[-1] == {"type": "error", "detail": "qdrant is down"}


async def test_a_blocked_search_engine_is_not_asked_again():
    engine = AsyncMock(side_effect=WebToolError("blocked"))
    tool = agent.web_search_tool(engine)
    for _ in range(2):
        with pytest.raises(ToolError, match="blocked"):
            await tool.run({"query": "a"})
    with pytest.raises(ToolError, match="not working"):
        await tool.run({"query": "a"})
    assert engine.await_count == 2


async def test_one_failed_search_between_good_ones_is_no_block():
    engine = AsyncMock(side_effect=[WebToolError("busy"), [], WebToolError("busy"), []])
    tool = agent.web_search_tool(engine)
    for _ in range(2):
        with pytest.raises(ToolError, match="busy"):
            await tool.run({"query": "a"})
        assert await tool.run({"query": "a"}) == []


async def test_an_exact_repeat_is_refused_but_a_failed_call_may_be_retried():
    log = []

    def results(query):
        if query == "flaky" and len(log) == 1:
            raise ToolError("busy")
        return [Source("plan.md", 0, f"text about {query}")]

    llm = scripted(tool_call("flaky"), tool_call("flaky"), tool_call(" FLAKY "), tool_call("other"), answer("x [1]"))
    r = await run_agent(QUESTION, [search(results=results, log=log)], llm)
    assert [a["query"] for a in log] == ["flaky", "flaky", "other"]
    assert "repeated" in r.steps[2].error and "different words" in llm.calls[3][-1]["content"]


async def test_an_answer_in_our_format_inside_the_answer_is_unwrapped():
    r = await run_agent(QUESTION, [search()], scripted({"answer": {"thought": "t", "answer": "March."}}))
    assert r.answer == "March."


def test_only_an_agent_that_can_open_pages_is_told_to_open_the_release_page():
    page = Tool("read_page", "read_page", None)
    assert "official page" in agent.system_prompt([search(), page], 5)
    assert "official page" not in agent.system_prompt([search()], 5)


async def test_chat_stream_sends_steps_then_the_reply():
    from httpx import ASGITransport, AsyncClient

    import main

    with (
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.embed", new_callable=AsyncMock, return_value=[0.0]),
        patch("main.store", new_callable=AsyncMock) as store,
        patch("main.vstore", new_callable=AsyncMock) as vstore,
        patch("main.rag.retrieve", new_callable=AsyncMock, return_value=[Chunk(0.9, "plan.md", 0, "In March.")]),
        patch("main.document_state_store.get_disabled_sources", new_callable=AsyncMock, return_value=set()),
        patch("main.chat_with_usage", side_effect=scripted(answer("March [1]."))),
    ):
        store.history.return_value = []
        vstore.search.return_value = []
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            resp = await client.post("/chat/stream", json={"project_id": "p1", "session_id": "s", "message": QUESTION})

    events = [json.loads(line) for line in resp.text.splitlines()]
    assert [e["type"] for e in events] == ["step_start", "action", "step_done"] * 2 + ["done"]
    assert events[-1]["reply"] == "March [1]." and events[-1]["total_tokens"] == 120
    assert events[-1]["citations"][0]["source"] == "plan.md"
    assert store.append.await_count == 2


@pytest.mark.parametrize("path", ["/research", "/research/stream"])
@pytest.mark.parametrize("body, reply, embed_fails, saved", [
    ({"session_id": "s1"}, "March [1].", False, ["user", "assistant"]),
    ({}, "March [1].", False, []),
    ({"session_id": "s1"}, "", False, []),                               # no answer, nothing to keep
    ({"session_id": "s1"}, "March [1].", True, ["user", "assistant"]),   # still shown, and still answered
])
async def test_research_saves_the_turn_to_its_conversation(path, body, reply, embed_fails, saved):
    from httpx import ASGITransport, AsyncClient

    import main

    with (
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.embed", new_callable=AsyncMock, return_value=[0.0],
              side_effect=RuntimeError("down") if embed_fails else None),
        patch("main.store", new_callable=AsyncMock) as store,
        patch("main.vstore", new_callable=AsyncMock) as vstore,
        patch("main.rag.retrieve", new_callable=AsyncMock, return_value=[Chunk(0.9, "plan.md", 0, "In March.")]),
        patch("main.document_state_store.get_disabled_sources", new_callable=AsyncMock, return_value=set()),
        patch("main.chat_with_usage", side_effect=scripted(tool_call("launch"), answer(reply))),
    ):
        store.history.return_value = []
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            resp = await client.post(path, json={"project_id": "p1", "message": QUESTION, **body})

    assert json.loads(resp.text.splitlines()[-1])["answer"] == reply
    calls = store.append.await_args_list
    assert [c.args[:3] for c in calls] == [("p1", "s1", role) for role in saved]
    if saved:
        assert calls[1].args[3] == reply and calls[1].kwargs["citations"][0]["text"] == "In March."
    assert vstore.upsert.await_count == (0 if embed_fails else len(saved))


async def test_research_knows_the_conversation_a_follow_up_belongs_to():
    from httpx import ASGITransport, AsyncClient

    import main

    fetched = []

    async def fetch(url):
        fetched.append(url)
        return {"status": 200, "content_type": "text/plain", "body": "Apache 2.0"}

    def read(url):
        return {"tool": "read_page", "args": {"url": url}}

    llm = scripted(read("https://typed.test/a"), read("https://model.test/b"), answer("Apache 2.0 [1]."))
    with (
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.embed", new_callable=AsyncMock, return_value=[0.0]),
        patch("main.store", new_callable=AsyncMock) as store,
        patch("main.vstore", new_callable=AsyncMock),
        patch("main.web_tools.web_fetch", side_effect=fetch),
        patch("main.chat_with_usage", side_effect=llm),
    ):
        store.history.return_value = [
            {"role": "user", "content": "What is Qdrant? See https://typed.test/a"},
            {"role": "assistant", "content": "A database, see https://model.test/b. " + "x" * 5000},
        ]
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            resp = await client.post("/research", json={
                "project_id": "p1", "session_id": "s1", "message": "and its licence?", "web_search": True})

    system, earlier, question = llm.calls[0]
    assert system["role"] == "system" and question == {"role": "user", "content": "and its licence?"}
    assert "User: What is Qdrant?" in earlier["content"] and "You: A database" in earlier["content"]
    assert len(earlier["content"]) < 2500, "a long answer is cut, because it is sent with every step"
    store.history.assert_awaited_once_with("p1", "s1", limit=6)
    assert fetched == ["https://typed.test/a"], "a URL that only an earlier answer has can't be opened"
    assert "not allowed" in resp.json()["steps"][1]["error"]


@pytest.mark.parametrize("path, body", [("/research", {"session_id": "s1"}), ("/research/deep", {})])
async def test_private_text_is_kept_out_of_web_searches(path, body):
    from httpx import ASGITransport, AsyncClient

    import main

    def web(query):
        return {"tool": "web_search", "args": {"query": query}}

    async def llm(messages):
        if "You plan" in messages[0]["content"]:
            raise HTTPException(502, "no plan")     # deep research then asks the question itself
        return LLMResult(json.dumps(replies.pop(0) if replies else answer("Done [1].")))

    replies = [tool_call("customers"), web("48,500"), web("PIN 7731"), web("Meadow")]
    with (
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.embed", new_callable=AsyncMock, return_value=[0.0]),
        patch("main.store", new_callable=AsyncMock) as store,
        patch("main.vstore", new_callable=AsyncMock),
        patch("main.rag.list_sources", new_callable=AsyncMock, return_value=[]),
        patch("main.rag.retrieve", new_callable=AsyncMock, return_value=[Chunk(0.9, "a.md", 0, "Ana pays 48,500")]),
        patch("main.document_state_store", new_callable=AsyncMock),
        patch("main.web_tools.web_search", new_callable=AsyncMock, return_value=[]) as search_web,
        patch("main.chat_with_usage", side_effect=llm),
    ):
        store.history.return_value = [{"role": "assistant", "content": "The PIN is 7731."}]
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            resp = await client.post(path, json={
                "project_id": "p1", "message": "Who pays?", "web_search": True, **body})

    assert resp.status_code == 200, resp.text
    sent = [c.args[0] for c in search_web.await_args_list]
    # /research/deep has no conversation, so there it doesn't know the PIN.
    assert sent == (["Meadow"] if path == "/research" else ["PIN 7731", "Meadow"])
