# "Check sources": the answer's claims against what the model was given.

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException
from httpx import ASGITransport

import main
import source_check
from llm import LLMResult, TokenUsage

REAL_CLIENT = httpx.AsyncClient
PASSAGES = [("notes.md", "The port is 8090.")]


def _llm(*claims):
    return AsyncMock(return_value=LLMResult(json.dumps({"claims": list(claims)}), TokenUsage(1, 1, 2)))


@pytest.fixture
def ollama(monkeypatch):
    """Stands in for Ollama: `reply(body)` gives the response; `asked` holds the bodies."""
    state = SimpleNamespace(asked=[], reply=lambda body: _answer(body, lambda q: 0.9))

    def handle(request):
        assert request.url.path == "/v1/systemone"
        body = json.loads(request.content)
        state.asked.append(body)
        return state.reply(body)

    monkeypatch.setattr(source_check.settings, "source_check_model", "nimble")
    monkeypatch.setattr(source_check.httpx, "AsyncClient",
                        lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(handle), **kw))
    return state


def _answer(body, chance):
    return httpx.Response(200, json={"answers": {
        k: {"noul": chance(q["instructions"])} for k, q in body["questions"].items()}})


async def test_each_claim_gets_its_own_verdict(ollama):
    ollama.reply = lambda body: _answer(body, lambda q: 0.9 if "8090" in q else 0.2)
    r = await source_check.check_answer("…", PASSAGES, [], _llm("port is 8090", "it runs on Windows"))
    assert [(c.claim, c.found) for c in r.claims] == [("port is 8090", True), ("it runs on Windows", False)]
    body = ollama.asked[0]
    assert body["model"] == "nimble" and "source: notes.md\nThe port is 8090." in body["state"]
    assert set(body["questions"]["c0"]["criteria"]) == {"true", "false"}


async def test_the_conversation_is_shown_but_an_old_answer_is_no_source(ollama):
    earlier = [{"role": "user", "content": f"old {i}"} for i in range(9)]
    earlier += [{"role": "assistant", "content": "It was 150,000."}, {"role": "user", "content": "I use Linux."}]
    await source_check.check_answer("…", PASSAGES, earlier, _llm("x"))
    state = ollama.asked[0]["state"]
    assert "said by the user in this conversation\nI use Linux." in state
    assert "not that it is true\nIt was 150,000." in state
    assert "old 5" in state and "old 4" not in state            # the last 6 only


async def test_too_long_is_split_then_given_up(ollama):
    too_long = httpx.Response(400, json={"error": "Context size has been exceeded."})
    ollama.reply = lambda b: too_long if len(b["questions"]) > 2 else _answer(
        b, lambda q: 0.9 if q.endswith("c") else 0.1)
    r = await source_check.check_answer("…", PASSAGES, [], _llm("a", "b", "c", "d", "e"))
    assert [(c.claim, c.found) for c in r.claims] == [(x, x == "c") for x in "abcde"]   # order kept
    ollama.reply = lambda b: too_long
    with pytest.raises(source_check.CheckFailed, match="too long"):
        await source_check.check_answer("…", PASSAGES, [], _llm("a", "b"))


@pytest.mark.parametrize(("response", "message"), [
    (httpx.Response(404, json={"error": "model not found"}), "ollama pull nimble"),
    (httpx.Response(500, text="boom"), "error \\(500\\)"),
    (httpx.Response(200, json={"answers": {}}), "every claim"),
    (httpx.ConnectError("refused"), "isn't running"),
    (httpx.ReadTimeout("slow"), "too long to answer"),
])
async def test_what_the_user_reads_when_it_fails(ollama, response, message):
    def reply(body):
        if isinstance(response, Exception):
            raise response
        return response
    ollama.reply = reply
    with pytest.raises(source_check.CheckFailed, match=message):
        await source_check.check_answer("…", PASSAGES, [], _llm("a"))


async def test_no_claims_needs_no_judge_and_no_list_is_a_failure(ollama):
    assert (await source_check.check_answer("I couldn't find it.", PASSAGES, [], _llm())).claims == []
    with pytest.raises(source_check.CheckFailed, match="list the answer's claims"):
        await source_check.check_answer("…", PASSAGES, [], AsyncMock(side_effect=HTTPException(502, "down")))
    assert ollama.asked == []


async def test_route(ollama, monkeypatch):
    monkeypatch.setattr(main, "_require_project", AsyncMock())
    monkeypatch.setattr(main, "chat_with_usage", _llm("port is 8090"))
    body = {"answer": "8090 [1].", "earlier": [{"role": "user", "content": "Which port?"}],
            "citations": [{"ref": 1, "source": "notes.md", "chunk_index": 0, "text": "The port is 8090."}]}
    async with REAL_CLIENT(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        assert (await client.get("/source-check")).json() == {"enabled": True}
        r = await client.post("/projects/p1/source-check", json=body)
        assert r.json() == {"checked": True, "reason": "", "claims": [{"claim": "port is 8090", "found": True}]}
        ollama.reply = lambda b: httpx.Response(404)
        r = await client.post("/projects/p1/source-check", json=body)
        assert r.status_code == 200 and r.json()["checked"] is False and "ollama pull" in r.json()["reason"]
        assert (await client.post("/projects/p1/source-check", json={**body, "citations": []})).status_code == 422
        monkeypatch.setattr(source_check.settings, "source_check_model", "")
        assert (await client.get("/source-check")).json() == {"enabled": False}
        assert (await client.post("/projects/p1/source-check", json=body)).json()["checked"] is False
