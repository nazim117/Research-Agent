# Unit tests for chat_pipeline.build_prompt (pure — no I/O, no fakes needed),
# run_chat's write ordering, and rag.FixedSizeChunker / DenseRetriever.

from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from agent import AgentLimits
from chat_pipeline import (
    NOT_FOUND,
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

def test_without_sources_the_model_is_told_so_and_may_not_use_its_own_knowledge():
    # It used to get the bare question, so it answered from its training.
    p = build_prompt("hi", SESSION, _ctx())
    rules, nothing_found, user = p.messages
    assert "Never use what you know yourself" in rules["content"]
    assert "found nothing" in nothing_found["content"]
    assert user == {"role": "user", "content": "hi"}
    assert p.citations == []


def test_duplicate_chunks_are_deduplicated_and_numbered():
    chunks = [
        Chunk(0.9, "a.md", 0, "same text"),
        Chunk(0.8, "b.md", 0, "same text"),
        Chunk(0.7, "c.md", 2, "other text"),
    ]
    p = build_prompt("q", SESSION, _ctx(doc_chunks=chunks))
    assert p.citations == [
        PromptCitation(1, "a.md", 0, "same text"),
        PromptCitation(2, "c.md", 2, "other text"),
    ]
    assert p.doc_chunk_count == 2
    knowledge = p.messages[1]["content"]
    assert "[1] source: a.md\nsame text" in knowledge
    assert "[2] source: c.md\nother text" in knowledge
    assert "b.md" not in knowledge


def test_web_results_continue_citation_numbering():
    web = [{"title": "T", "url": "https://x.test", "snippet": "S"}]
    p = build_prompt("q", SESSION, _ctx(
        doc_chunks=[Chunk(0.9, "a.md", 0, "t")],
        web_results=web,
        web_search_requested=True,
    ))
    assert p.citations[-1] == PromptCitation(2, "https://x.test", 0, "T\nS")
    assert "[2] T — https://x.test\nS" in p.messages[2]["content"]


def test_web_search_error_note_only_when_requested():
    p = build_prompt("q", SESSION, _ctx(web_search_requested=True, web_search_error="boom"))
    assert "search failed: boom" in p.messages[2]["content"]

    p = build_prompt("q", SESSION, _ctx(web_search_requested=False, web_search_error="boom"))
    assert not any("boom" in m["content"] for m in p.messages)


def test_memory_hits_filtered_by_session_duplicates_and_refusals():
    recent = [{"role": "user", "content": "already here"}]
    hits = [
        Hit(0.9, SESSION, "user", "already here"),
        Hit(0.9, "other", "user", "other session"),
        Hit(0.9, SESSION, "assistant", "I cannot access that."),
        Hit(0.9, SESSION, "user", "keep me"),
    ]
    p = build_prompt("q", SESSION, _ctx(recent=recent, memory_hits=hits))
    memory_block = p.messages[2]["content"]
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
    assert p.messages[2:] == [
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
    rules, *contents = [m["content"] for m in p.messages]
    assert "Never use what you know yourself" in rules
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
    store.append.side_effect = lambda *a, **kw: log.append(("append", a[2]))
    vstore = AsyncMock()
    vstore.search.return_value = []
    vstore.upsert.side_effect = lambda *a, **kw: log.append(("upsert", kw["payload"]["role"]))
    retriever = AsyncMock()
    retriever.retrieve.return_value = []
    doc_state = AsyncMock()
    doc_state.get_disabled_sources.return_value = set()
    deps = ChatDeps(
        store=store, vstore=vstore, embed=AsyncMock(return_value=[0.0]),
        retriever=retriever, llm=llm, web_search=AsyncMock(), web_fetch=AsyncMock(),
        document_state_store=doc_state, memory_collection="conversations",
        memory_k=5, memory_threshold=0.5,
    )
    return deps, log


@pytest.mark.asyncio
async def test_run_chat_saves_turn_after_llm():
    deps, log = _deps(AsyncMock(return_value=LLMResult(text="answer")))
    turn = await run_chat(deps, "p", SESSION, "q")
    assert turn.reply == "answer"
    assert log == [("append", "user"), ("append", "assistant"),
                   ("upsert", "user"), ("upsert", "assistant")]


@pytest.mark.asyncio
async def test_run_chat_writes_nothing_if_llm_fails():
    deps, log = _deps(AsyncMock(side_effect=RuntimeError("llm down")))
    with pytest.raises(RuntimeError):
        await run_chat(deps, "p", SESSION, "q")
    assert log == []


# ─── the loop ─────────────────────────────────────────────────────────────────

def _script(*replies):
    calls = []

    async def llm(messages):
        calls.append([dict(m) for m in messages])
        reply = replies[len(calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(reply)
    llm.calls = calls
    return llm


def _search(query):
    return f'{{"thought": "t", "tool": "search_documents", "args": {{"query": "{query}"}}}}'


async def test_the_model_can_search_again_and_cite_both_searches():
    llm = _script(_search("release date"), '{"answer": "Ant in May [2], not March [1]."}')
    deps, log = _deps(llm)
    deps.retriever.retrieve.side_effect = [
        [Chunk(0.9, "a.md", 0, "Planned for March.")],
        [Chunk(0.9, "a.md", 0, "Planned for March."), Chunk(0.9, "b.md", 1, "Moved to May.")],
    ]
    events = []

    async def on_event(e):
        events.append(e)
    turn = await run_chat(deps, "p", SESSION, "and when?", on_event=on_event)

    assert [c.args[:2] for c in deps.retriever.retrieve.await_args_list] == [("p", "and when?"), ("p", "release date")]
    assert "[1] (already shown above)" in llm.calls[1][-1]["content"]
    assert turn.citations == [
        PromptCitation(1, "a.md", 0, "Planned for March."), PromptCitation(2, "b.md", 1, "Moved to May."),
    ]
    assert deps.store.append.await_args.kwargs["citations"][1]["text"] == "Moved to May."
    assert len(log) == 4, "only the question and the final answer are saved"
    done = [e["step"] for e in events if e["type"] == "step_done"]
    assert [(s["step"], s["tool"]) for s in done] == [(0, "search_documents"), (1, "search_documents"), (2, None)]
    assert "Planned for March." in done[0]["observation"]


async def test_searching_for_the_message_again_is_refused():
    llm = _script(_search("  When?"), *["I could not find that in your documents."] * 2)
    deps, _ = _deps(llm)
    turn = await run_chat(deps, "p", SESSION, "when?")
    assert deps.retriever.retrieve.await_count == 1
    assert turn.reply == "I could not find that in your documents."


async def test_the_model_never_gets_a_web_tool():
    llm = _script("Hello!", "Hello!")
    deps, _ = _deps(llm)
    await run_chat(deps, "p", SESSION, "hi")
    rules = llm.calls[0][0]["content"]
    assert "search_documents {" in rules and "web_search" not in rules and "read_page" not in rules


async def test_a_turn_without_an_answer_fails_and_saves_nothing():
    deps, log = _deps(_script(HTTPException(504, "slow")))
    with pytest.raises(HTTPException, match="504: slow"):
        await run_chat(deps, "p", SESSION, "q")
    assert log == []


@pytest.mark.parametrize("reply, expected", [
    ("Plain text.", "Plain text."),
    ('Use this: {"name": "x"}', 'Use this: {"name": "x"}'),     # JSON the user asked for
    ('{"thought": "t", "tool": "search_documents", "args": {"query": ', None),   # a broken tool call
])
async def test_which_replies_count_as_a_plain_answer(reply, expected):
    llm = _script(reply, '{"answer": "second try"}', '{"answer": "second try"}')
    deps, _ = _deps(llm)
    turn = await run_chat(deps, "p", SESSION, "q", limits=AgentLimits(max_steps=3))
    assert turn.result.steps[0].error == (None if expected else "reply was not a JSON object")
    assert turn.reply == "second try"


async def test_an_answer_without_sources_is_checked_once():
    # Seen with a small model: "The last release of Ant was in 2018", from memory.
    llm = _script('{"answer": "In 2018."}', _search("Ant release"), '{"answer": "In May [1]."}')
    deps, _ = _deps(llm)
    deps.retriever.retrieve.side_effect = [[], [Chunk(0.9, "a.md", 0, "Ant 3: May 2026.")]]
    turn = await run_chat(deps, "p", SESSION, "and its last release?")
    assert "No search has found anything" in llm.calls[1][-1]["content"]
    assert turn.reply == "In May [1]."

    llm = _script("In March.", "In March [1].")
    deps, _ = _deps(llm)
    deps.retriever.retrieve.return_value = [Chunk(0.9, "a.md", 0, "March.")]
    turn = await run_chat(deps, "p", SESSION, "when?")
    assert "cites no source" in llm.calls[1][-1]["content"] and turn.reply == "In March [1]."


async def test_an_answer_that_only_cites_made_up_sources_is_not_shown():
    deps, _ = _deps(_script("In 2018 [1].", "In 2018 [1]."))
    turn = await run_chat(deps, "p", SESSION, "when?")
    assert turn.reply == NOT_FOUND
    assert deps.store.append.await_args.args[-1] == NOT_FOUND


async def _answer_to(*replies, passages=2, max_steps=4):
    llm = _script(*replies)
    deps, _ = _deps(llm)
    deps.retriever.retrieve.return_value = [Chunk(0.9, f"{n}.md", 0, f"text {n}") for n in range(passages)]
    turn = await run_chat(deps, "p", SESSION, "q", limits=AgentLimits(max_steps=max_steps))
    return turn.reply, llm.calls


async def test_the_model_is_told_which_source_numbers_exist():
    # Seen with qwen3:8b: a right answer that cited [0].
    reply, calls = await _answer_to("20% [0].", "20% [1].")
    told = calls[1][-1]["content"]
    assert "cites [0]" in told and "numbered [1] to [2]" in told
    assert reply == "20% [1]."


async def test_one_made_up_number_among_real_ones_is_corrected_too():
    reply, calls = await _answer_to("A [1]. B [7].", "A [1].")
    assert "cites [7]" in calls[1][-1]["content"] and reply == "A [1]."


async def test_a_broken_retry_does_not_replace_the_first_answer():
    # Seen with ministral-3: "28 days", then a search written wrong, which
    # was shown to the user as the answer.
    broken = '{"thought": "t", "search_documents": {"query": "dates"}}'
    reply, calls = await _answer_to('{"answer": "28 days."}', broken, '{"answer": "28 days [1]."}')
    assert "Your earlier answer was:\n28 days." in calls[2][-1]["content"]
    assert reply == "28 days [1]."


async def test_the_first_answer_is_kept_only_if_it_cites_a_real_source():
    failed = HTTPException(504, "slow")
    reply, _ = await _answer_to("A [1]. B [7].", failed)
    assert reply == "A [1]. B [7]."
    for unsourced in ("28 days.", "28 days [7]."):
        with pytest.raises(HTTPException, match="slow"):
            await _answer_to(unsourced, failed)


async def test_two_empty_replies_end_the_turn_with_a_clear_message():
    # Seen with a thinking Ministral: its whole reply was in its thinking.
    with pytest.raises(HTTPException, match="empty reply twice"):
        await _answer_to("", "", "never asked for")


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
