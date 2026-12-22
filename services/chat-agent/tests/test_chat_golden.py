# test_chat_golden.py — golden-snapshot test for POST /chat.
#
# Pins down *everything* observable about one rich /chat turn so that
# refactors of the route (e.g. splitting it into chat_pipeline.py) can prove
# they changed nothing a client or the LLM would notice:
#
#   (a) the exact messages list sent to the LLM,
#   (b) the response JSON,
#   (c) the ordered list of calls to the I/O seams (history, embed,
#       rag.retrieve, store.append, vstore.search, vstore.upsert, mcp, LLM).
#
# All I/O is faked — no Qdrant, embeddings service, LLM or mcp-server needed.
#
# The first run writes tests/fixtures/chat_golden.json; later runs compare
# against it.  To accept an intentional change, rerun with UPDATE_GOLDEN=1
# and review the snapshot diff before committing it.

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "chat_golden.json"

PROJECT_ID = "proj-golden"
SESSION_ID = "sess-golden"
MESSAGE = "What did we decide about the login bug, and is there a fix upstream?"

RECENT = [
    {"role": "user", "content": "Can you check the login bug notes?"},
    {"role": "assistant", "content": "I do not have access to your notes."},  # refusal → stripped
    {"role": "user", "content": "They are in notes.md."},
    {"role": "assistant", "content": "Got it — notes.md says the bug is in the session cookie."},
]

WEB_RESPONSE = {
    "results": [
        {"title": "Auth lib 2.1 release notes", "url": "https://example.com/auth-2-1",
         "snippet": "Fixes cookie expiry handling."},
        {"title": "Issue #42: login loop", "url": "https://example.com/issues/42",
         "snippet": "Closed by PR #57."},
    ]
}


def _vec(text: str) -> list[float]:
    """Deterministic fake embedding — lets the call log show which text a
    vector came from without storing 768 floats."""
    return [float(len(text)), float(sum(map(ord, text)) % 997)]


def _hits():
    from vectors import Hit
    return [
        # Duplicate of a recent-history message → dropped.
        Hit(score=0.95, session_id=SESSION_ID, role="user", content="They are in notes.md."),
        # Different session → dropped.
        Hit(score=0.9, session_id="other-session", role="user", content="Unrelated other chat."),
        # Prior assistant refusal → dropped.
        Hit(score=0.85, session_id=SESSION_ID, role="assistant",
            content="Sorry, I cannot access your project files."),
        # Survives.
        Hit(score=0.8, session_id=SESSION_ID, role="user",
            content="Last week we said the cookie TTL was too short."),
    ]


def _chunks():
    from rag import Chunk
    return [
        Chunk(score=0.92, source="notes.md", chunk_index=0,
              text="Decision: extend session cookie TTL to 24h."),
        # Same text from a re-ingest → deduplicated.
        Chunk(score=0.91, source="notes-copy.md", chunk_index=0,
              text="Decision: extend session cookie TTL to 24h."),
        Chunk(score=0.7, source="standup.md", chunk_index=3,
              text="Alex owns the login fix; ETA Friday."),
    ]


async def _run_turn():
    """Run one /chat turn with every seam faked. Returns (messages, response_json, calls)."""
    import main
    from llm import LLMResult, TokenUsage

    calls: list = []
    captured_messages: list = []

    async def fake_history(project_id, session_id, limit):
        calls.append(["store.history", project_id, session_id, limit])
        return [dict(m) for m in RECENT]

    async def fake_append(project_id, session_id, role, content, citations=None):
        calls.append(["store.append", project_id, session_id, role, content, citations])

    async def fake_embed(text):
        calls.append(["embed", text])
        return _vec(text)

    async def fake_search(collection, project_id, vector, k=5, score_threshold=None,
                          exclude_sources=None):
        calls.append(["vstore.search", collection, project_id, vector, k, score_threshold,
                      exclude_sources])
        return _hits()

    async def fake_upsert(collection, project_id, vector, payload):
        calls.append(["vstore.upsert", collection, project_id, vector, payload])

    async def fake_retrieve(project_id, query, k, vstore, score_threshold=None,
                            exclude_sources=None):
        calls.append(["rag.retrieve", project_id, query, k, score_threshold,
                      sorted(exclude_sources) if exclude_sources else exclude_sources])
        return _chunks()

    async def fake_mcp_call(name, args):
        calls.append(["mcp.call", name, args])
        return WEB_RESPONSE

    async def fake_llm(messages):
        calls.append(["llm", len(messages)])
        captured_messages.extend(json.loads(json.dumps(messages)))
        return LLMResult(
            text="We decided to extend the cookie TTL [1]; a fix shipped upstream [3].",
            usage=TokenUsage(prompt_tokens=321, completion_tokens=17, total_tokens=338),
        )

    with (
        patch.object(main.settings, "memory_search_k", 5),
        patch.object(main.settings, "memory_score_threshold", 0.5),
        patch.object(main.settings, "rag_score_threshold", 0.5),
        patch.object(main.settings, "qdrant_collection", "conversations"),
        patch.object(main.settings, "rag_top_k", 3),
        patch("main._require_project", new_callable=AsyncMock),
        patch("main.store.history", side_effect=fake_history),
        patch("main.store.append", side_effect=fake_append),
        patch("main.embed", side_effect=fake_embed),
        patch("main.vstore.search", side_effect=fake_search),
        patch("main.vstore.upsert", side_effect=fake_upsert),
        patch("main.rag.retrieve", side_effect=fake_retrieve),
        patch("main.document_state_store.get_disabled_sources",
              new_callable=AsyncMock, return_value={"old.md"}),
        patch("main.chat_with_usage", side_effect=fake_llm),
        patch("main._mcp") as mcp,
    ):
        mcp.call = AsyncMock(side_effect=fake_mcp_call)
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            resp = await client.post("/chat", json={
                "project_id": PROJECT_ID,
                "session_id": SESSION_ID,
                "message": MESSAGE,
                "web_search": True,
            })

    assert resp.status_code == 200, resp.text
    return captured_messages, resp.json(), calls


@pytest.mark.asyncio
async def test_chat_golden_snapshot():
    messages, response, calls = await _run_turn()
    actual = {"llm_messages": messages, "response": response, "calls": calls}

    if os.environ.get("UPDATE_GOLDEN") == "1" or not GOLDEN_PATH.exists():
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(json.dumps(actual, indent=2, ensure_ascii=False) + "\n")
        if os.environ.get("UPDATE_GOLDEN") == "1":
            pytest.skip("golden snapshot rewritten (UPDATE_GOLDEN=1)")
        return

    expected = json.loads(GOLDEN_PATH.read_text())
    assert actual["llm_messages"] == expected["llm_messages"], "LLM prompt changed"
    assert actual["response"] == expected["response"], "/chat response changed"
    assert actual["calls"] == expected["calls"], "I/O call order changed"
