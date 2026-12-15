# Unit tests for chat_pipeline.build_prompt (pure — no I/O, no fakes needed),
# run_chat's write ordering, and rag.FixedSizeChunker / DenseRetriever.

from unittest.mock import AsyncMock

import pytest

from chat_pipeline import (
    ChatContext,
    ChatDeps,
    PromptCitation,
    build_prompt,
    run_chat,
)
from llm import LLMResult
from rag import Chunk, DenseRetriever, FixedSizeChunker, chunk_text
from vectors import Hit

SESSION = "s1"


def _ctx(**kw) -> ChatContext:
    base = {"recent": [], "memory_hits": [], "doc_chunks": []}
    base.update(kw)
    return ChatContext(**base)


# ─── build_prompt ─────────────────────────────────────────────────────────────

def test_empty_context_is_just_the_user_message():
    p = build_prompt("hi", SESSION, _ctx())
    assert p.messages == [{"role": "user", "content": "hi"}]
    assert p.citations == []


def test_duplicate_chunks_are_deduplicated_and_numbered():
    chunks = [
        Chunk(0.9, "a.md", 0, "same text"),
        Chunk(0.8, "b.md", 0, "same text"),
        Chunk(0.7, "c.md", 2, "other text"),
    ]
    p = build_prompt("q", SESSION, _ctx(doc_chunks=chunks))
    assert p.citations == [
        PromptCitation(1, "a.md", 0),
        PromptCitation(2, "c.md", 2),
    ]
    assert p.doc_chunk_count == 2
    knowledge = p.messages[0]["content"]
    assert "[1] source: a.md (chunk 0)\nsame text" in knowledge
    assert "[2] source: c.md (chunk 2)\nother text" in knowledge
    assert "b.md" not in knowledge


def test_web_results_continue_citation_numbering():
    web = [{"title": "T", "url": "https://x.test", "snippet": "S"}]
    p = build_prompt("q", SESSION, _ctx(
        doc_chunks=[Chunk(0.9, "a.md", 0, "t")],
        web_results=web,
        web_search_requested=True,
    ))
    assert p.citations[-1] == PromptCitation(2, "https://x.test", 0)
    assert "[2] T — https://x.test\nS" in p.messages[1]["content"]


def test_web_search_error_note_only_when_requested():
    p = build_prompt("q", SESSION, _ctx(web_search_requested=True, web_search_error="boom"))
    assert "search failed: boom" in p.messages[0]["content"]

    p = build_prompt("q", SESSION, _ctx(web_search_requested=False, web_search_error="boom"))
    assert p.messages == [{"role": "user", "content": "q"}]


def test_memory_hits_filtered_by_session_duplicates_and_refusals():
    recent = [{"role": "user", "content": "already here"}]
    hits = [
        Hit(0.9, SESSION, "user", "already here"),
        Hit(0.9, "other", "user", "other session"),
        Hit(0.9, SESSION, "assistant", "I cannot access that."),
        Hit(0.9, SESSION, "user", "keep me"),
    ]
    p = build_prompt("q", SESSION, _ctx(recent=recent, memory_hits=hits))
    memory_block = p.messages[0]["content"]
    assert "- [user]: keep me" in memory_block
    assert "other session" not in memory_block
    assert "cannot access" not in memory_block
    assert p.memory_hit_count == 1


def test_refusals_stripped_from_recent_history_but_user_turns_kept():
    recent = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "I don't have access to your files."},
        {"role": "assistant", "content": "A useful answer."},
    ]
    p = build_prompt("q2", SESSION, _ctx(recent=recent))
    assert p.messages == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "A useful answer."},
        {"role": "user", "content": "q2"},
    ]
    assert p.recent_count == 2


def test_block_order_docs_web_memory_history_user():
    p = build_prompt("q", SESSION, _ctx(
        recent=[{"role": "user", "content": "earlier"}],
        memory_hits=[Hit(0.9, SESSION, "user", "remembered")],
        doc_chunks=[Chunk(0.9, "a.md", 0, "t")],
        web_results=[{"title": "T", "url": "u", "snippet": "s"}],
        web_search_requested=True,
    ))
    contents = [m["content"] for m in p.messages]
    assert "PROJECT KNOWLEDGE" in contents[0]
    assert "WEB SEARCH RESULTS" in contents[1]
    assert "remembered" in contents[2]
    assert contents[3:] == ["earlier", "q"]


def test_build_prompt_does_not_mutate_context():
    recent = [{"role": "user", "content": "earlier"}]
    ctx = _ctx(recent=recent)
    build_prompt("q", SESSION, ctx)
    assert ctx.recent == [{"role": "user", "content": "earlier"}]


# ─── run_chat write ordering ──────────────────────────────────────────────────

def _deps(llm) -> tuple[ChatDeps, list]:
    log: list = []
    store = AsyncMock()
    store.history.return_value = []
    store.append.side_effect = lambda *a: log.append(("append", a[2]))
    vstore = AsyncMock()
    vstore.search.return_value = []
    vstore.upsert.side_effect = lambda *a, **kw: log.append(("upsert", kw["payload"]["role"]))
    retriever = AsyncMock()
    retriever.retrieve.return_value = []
    doc_state = AsyncMock()
    doc_state.get_disabled_sources.return_value = set()
    deps = ChatDeps(
        store=store, vstore=vstore, embed=AsyncMock(return_value=[0.0]),
        retriever=retriever, llm=llm, mcp=AsyncMock(),
        document_state_store=doc_state, memory_collection="conversations",
        memory_k=5, memory_threshold=0.5,
    )
    return deps, log


@pytest.mark.asyncio
async def test_run_chat_saves_turn_after_llm():
    deps, log = _deps(AsyncMock(return_value=LLMResult(text="answer")))
    turn = await run_chat(deps, "p", SESSION, "q")
    assert turn.reply == "answer"
    assert log == [("append", "user"), ("upsert", "user"),
                   ("append", "assistant"), ("upsert", "assistant")]


@pytest.mark.asyncio
async def test_run_chat_writes_nothing_if_llm_fails():
    deps, log = _deps(AsyncMock(side_effect=RuntimeError("llm down")))
    with pytest.raises(RuntimeError):
        await run_chat(deps, "p", SESSION, "q")
    assert log == []


@pytest.mark.asyncio
async def test_run_chat_web_search_with_null_results():
    """mcp-server used to send "results": null when a search found nothing."""
    deps, _ = _deps(AsyncMock(return_value=LLMResult(text="answer")))
    deps.mcp.call.return_value = {"query": "q", "count": 0, "results": None}
    turn = await run_chat(deps, "p", SESSION, "q", web_search=True)
    assert turn.reply == "answer" and turn.context.web_results == []


# ─── FixedSizeChunker / DenseRetriever ────────────────────────────────────────

def test_fixed_size_chunker_matches_chunk_text():
    text = "abcdefghijklmnopqrstuvwxyz" * 3
    assert FixedSizeChunker(size=10, overlap=3).chunk(text) == chunk_text(text, 10, 3)


def test_fixed_size_chunker_overlap():
    chunks = FixedSizeChunker(size=10, overlap=3).chunk("abcdefghijklmno")
    assert chunks[0] == "abcdefghij"
    assert chunks[1].startswith("hij")


def test_fixed_size_chunker_defaults_match_legacy_defaults():
    text = "x" * 1234
    assert FixedSizeChunker().chunk(text) == chunk_text(text)


def test_fixed_size_chunker_empty_text():
    assert FixedSizeChunker().chunk("") == []


@pytest.mark.asyncio
async def test_dense_retriever_delegates_to_rag_retrieve(monkeypatch):
    import rag
    calls = []

    async def fake_retrieve(project_id, query, k, vstore, score_threshold=None,
                            exclude_sources=None):
        calls.append((project_id, query, k, vstore, score_threshold, exclude_sources))
        return []

    monkeypatch.setattr(rag, "retrieve", fake_retrieve)
    vs = object()
    await DenseRetriever(vstore=vs, k=4, score_threshold=0.6).retrieve(
        "p", "q", exclude_sources={"old.md"},
    )
    assert calls == [("p", "q", 4, vs, 0.6, {"old.md"})]
