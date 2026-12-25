# The POST /chat pipeline, split into four reusable steps.
#
#   retrieve(deps, ...)      → ChatContext   reads only: history, memory, docs, web
#   build_prompt(msg, ctx)   → Prompt        pure: no I/O, deterministic
#   generate(deps, prompt)   → LLMResult     one LLM call
#   save(deps, ...)                          the only step that writes memory
#
# run_chat() calls them in that order.  main.py's /chat route is a thin wrapper
# around run_chat(); an eval harness can call the steps individually (e.g.
# score retrieval without an LLM call, or replay prompts without writing to
# memory), and the /research agent (agent.py) runs retrieve_documents as a tool.
#
# Everything with I/O comes in through ChatDeps, so callers (and tests) choose
# the store, vector store, embedder, retriever, LLM and web tools.
#
# Project isolation: every read and write here is scoped by project_id — keep
# it that way for any new step (see CLAUDE.md, "Project isolation").

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from llm import LLMResult
from rag import Chunk, Retriever
from web_tools import WebToolError, dated_title

logger = logging.getLogger("uvicorn.error")


# ─── Dependencies ─────────────────────────────────────────────────────────────

@dataclass
class ChatDeps:
    """Everything the pipeline touches outside itself."""
    store: Any                                   # memory.ConversationStore
    vstore: Any                                  # vectors.VectorStore
    embed: Callable[[str], Awaitable[list[float]]]
    retriever: Retriever                         # e.g. rag.DenseRetriever
    llm: Callable[[list[dict]], Awaitable[LLMResult]]
    web_search: Callable[..., Awaitable[list[dict]]]  # web_tools.web_search
    web_fetch: Callable[[str], Awaitable[dict]]  # web_tools.web_fetch; /research only
    document_state_store: Any                    # document_state.DocumentStateStore
    memory_collection: str                       # Qdrant collection for conversation vectors
    memory_k: int                                # how many memory hits to fetch
    memory_threshold: float | None               # min score for a memory hit


# ─── Step 1: retrieve ─────────────────────────────────────────────────────────

@dataclass
class ChatContext:
    """Everything retrieved for one turn, before any filtering or prompt shaping."""
    recent: list[dict]                  # last few {"role","content"} messages, oldest first
    memory_hits: list                   # vectors.Hit from the conversations collection
    doc_chunks: list[Chunk]             # rag.Chunk from the documents collection
    web_results: list[dict] = field(default_factory=list)  # {"title","url","snippet"}, maybe "date"
    web_search_requested: bool = False  # the user turned web search on for this turn
    web_search_error: str | None = None  # set when the search was requested but failed
    query_vec: list[float] = field(default_factory=list)   # embedding of the user message


async def retrieve_documents(deps: ChatDeps, project_id: str, query: str) -> list[Chunk]:
    """Search this project's documents for `query`, skipping any source the
    user has toggled off.  The document half of retrieve(), on its own so the
    /research agent can run it as a tool with queries of its own choosing.
    """
    disabled_sources = await deps.document_state_store.get_disabled_sources(project_id)
    doc_chunks = await deps.retriever.retrieve(
        project_id, query, exclude_sources=disabled_sources,
    )
    logger.info(
        "RAG[%s]: retrieved %d doc chunks for query %r: %s",
        project_id,
        len(doc_chunks),
        query,
        [(c.source, c.chunk_index) for c in doc_chunks],
    )
    return doc_chunks


async def retrieve(
    deps: ChatDeps,
    project_id: str,
    session_id: str,
    message: str,
    web_search: bool,
) -> ChatContext:
    """Gather recent history, memory hits, doc chunks and (optionally) web
    results for one user message.  Reads only — nothing is written here.
    """
    # Recent history (last 6 messages = 3 turns, oldest first).
    recent = await deps.store.history(project_id, session_id, limit=6)

    # Embed + search the conversations collection for similar past messages,
    # filtered to this project only.
    query_vec = await deps.embed(message)
    hits = await deps.vstore.search(
        deps.memory_collection,
        project_id=project_id,
        vector=query_vec,
        k=deps.memory_k,
        score_threshold=deps.memory_threshold,
    )

    # Document chunks (RAG), same project filter.
    doc_chunks = await retrieve_documents(deps, project_id, message)

    # Web search, only if the user explicitly turned it on for this message.
    # This is user-triggered, not model-triggered — the LLM never decides to
    # search on its own — so the results are just another context block.
    web_results: list[dict] = []
    web_search_error: str | None = None
    if web_search:
        try:
            web_results = await deps.web_search(message, limit=5)
        except WebToolError as exc:
            # Degrade, don't fail the whole turn — the LLM can still answer
            # from RAG/memory/its own knowledge, just without live results.
            web_search_error = str(exc)

    return ChatContext(
        recent=recent,
        memory_hits=hits,
        doc_chunks=doc_chunks,
        web_results=web_results,
        web_search_requested=web_search,
        web_search_error=web_search_error,
        query_vec=query_vec,
    )


# ─── Step 2: build_prompt (pure) ──────────────────────────────────────────────

# Refusal filter — prevent prior LLM refusals from poisoning later prompts.
_REFUSAL_MARKERS = (
    "i do not have access",
    "i don't have access",
    "i cannot see",
    "i can't see",
    "i cannot access",
    "i can't access",
    "no access to your",
    "i'm unable to access",
    "i am unable to access",
    # Patterns from knowledge-base refusals (LLM denying data it actually has).
    "has not appeared in my knowledge",
    "not appeared in my knowledge",
    "still cannot write a comment",
    "cannot write a comment to",
    "not in my knowledge base",
    "hasn't appeared in",
    "has not appeared in",
    "cannot retrieve",
    "i cannot retrieve",
    "still not appeared",
)


def _looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _REFUSAL_MARKERS)


@dataclass
class PromptCitation:
    """One numbered source in the prompt. ref matches the [N] the model cites."""
    ref: int          # 1-based
    source: str       # source label, or a URL for web results
    chunk_index: int  # chunk position in the source document; 0 for web results
    text: str         # the passage the model saw; title + snippet for web results


@dataclass
class Prompt:
    """The messages to send to the LLM, plus what they cite."""
    messages: list[dict]
    citations: list[PromptCitation]
    # Counts after filtering/dedup — for logging and evals.
    doc_chunk_count: int = 0
    memory_hit_count: int = 0
    recent_count: int = 0


def build_prompt(message: str, session_id: str, ctx: ChatContext) -> Prompt:
    """Turn retrieved context into the LLM message list.  Pure: no I/O.

    Order: doc chunks → web results (or a search-failed note) → memory hits →
    recent history → the user message.  Doc chunks and web results share one
    citation numbering.
    """
    recent = ctx.recent

    # Deduplication for conversation hits: drop any hit already in recent history.
    # Also strip prior assistant refusals — when the model has previously claimed
    # "no access", those replies poison the next prompt by priming the model to
    # repeat its own pattern.  We drop them here so the updated system message
    # and retrieved chunks get a clean slate.
    recent_contents = {m["content"] for m in recent}
    unique_hits = [
        h
        for h in ctx.memory_hits
        if h.session_id == session_id
        and h.content not in recent_contents
        and not (h.role == "assistant" and _looks_like_refusal(h.content))
    ]

    # Apply the same refusal-filter to the recent SQLite history before
    # appending it to the prompt — this is the stronger contamination path.
    sanitized_recent = [
        m
        for m in recent
        if not (m["role"] == "assistant" and _looks_like_refusal(m["content"]))
    ]

    messages: list[dict] = []

    # Inject relevant document chunks first (highest priority context).
    # Deduplicate by text content — the same chunk may appear multiple times
    # if the same document was ingested more than once.
    seen_texts: set[str] = set()
    relevant_chunks = []
    for c in ctx.doc_chunks:
        if c.text not in seen_texts:
            seen_texts.add(c.text)
            relevant_chunks.append(c)

    web_results = ctx.web_results

    # Citations: ref is 1-based and matches the [N] numbers injected into the
    # prompt below. Web results continue the same numbering after doc chunks.
    citations = [
        PromptCitation(ref=i + 1, source=c.source, chunk_index=c.chunk_index, text=c.text)
        for i, c in enumerate(relevant_chunks)
    ] + [
        PromptCitation(
            ref=len(relevant_chunks) + i + 1,
            source=r["url"],
            chunk_index=0,
            text=f"{dated_title(r)}\n{r['snippet']}".strip(),
        )
        for i, r in enumerate(web_results)
    ]

    if relevant_chunks:
        # Number each chunk so the model can cite precisely (e.g. "[1]") rather
        # than copying the full source label — shorter and less error-prone.
        doc_lines = "\n\n".join(
            f"[{i + 1}] source: {c.source} (chunk {c.chunk_index})\n{c.text}"
            for i, c in enumerate(relevant_chunks)
        )
        messages.append(
            {
                "role": "system",
                "content": (
                    "You are the project brain for a local-first personal assistant. "
                    "The excerpts below were retrieved from THIS user's own knowledge "
                    "base — documents ingested into this project by the user "
                    "themselves. They are the authoritative source of truth for "
                    "this project.\n\n"
                    "Rules:\n"
                    "1. When the user asks about tasks, status, or content covered "
                    "   by these excerpts, answer FROM these excerpts. The chunks "
                    "   ARE the data — they are not pointers to an external system.\n"
                    "2. Cite by reference number, e.g. [1], when you use information "
                    "   from a chunk. You may also include the source label for "
                    "   clarity, e.g. [1][notes.md].\n"
                    "3. CRITICAL: If a chunk is present below, that information IS "
                    "   available to you. Do NOT claim it is missing, has not "
                    "   appeared, or that you cannot access it. Read the chunk and "
                    "   answer from it.\n"
                    "4. Never say 'it has not appeared in my knowledge base' or "
                    "   'I cannot retrieve' when the chunk is listed below.\n"
                    "5. If the excerpts truly do not contain the answer, say so "
                    "   plainly.\n\n"
                    "--- PROJECT KNOWLEDGE ---\n"
                    f"{doc_lines}\n"
                    "--- END PROJECT KNOWLEDGE ---"
                ),
            }
        )

    # Inject web search results, if the user asked for them.
    if web_results:
        web_lines = "\n\n".join(
            f"[{len(relevant_chunks) + i + 1}] {dated_title(r)} — {r['url']}\n{r['snippet']}"
            for i, r in enumerate(web_results)
        )
        messages.append(
            {
                "role": "system",
                "content": (
                    "The user turned on web search for this message. Live search results "
                    "are below — cite them by reference number, e.g. [N], the same way "
                    "you'd cite project knowledge.\n\n"
                    "--- WEB SEARCH RESULTS ---\n"
                    f"{web_lines}\n"
                    "--- END WEB SEARCH RESULTS ---"
                ),
            }
        )
    elif ctx.web_search_requested and ctx.web_search_error:
        messages.append(
            {
                "role": "system",
                "content": (
                    f"The user turned on web search for this message, but the search "
                    f"failed: {ctx.web_search_error}. Tell them the search didn't work, "
                    "then answer as best you can without it."
                ),
            }
        )

    # Then inject relevant past conversation messages.
    if unique_hits:
        context_lines = "\n".join(f"- [{h.role}]: {h.content}" for h in unique_hits)
        messages.append(
            {
                "role": "system",
                "content": (
                    "The following messages from earlier in this conversation may be "
                    "relevant to the user's current question:\n" + context_lines
                ),
            }
        )

    # Append sanitized recent history and the new user message.
    messages += sanitized_recent + [{"role": "user", "content": message}]

    return Prompt(
        messages=messages,
        citations=citations,
        doc_chunk_count=len(relevant_chunks),
        memory_hit_count=len(unique_hits),
        recent_count=len(sanitized_recent),
    )


# ─── Step 3: generate ─────────────────────────────────────────────────────────

async def generate(deps: ChatDeps, prompt: Prompt) -> LLMResult:
    """Send the prompt to the configured LLM (backend fixed at deploy time)."""
    return await deps.llm(prompt.messages)


# ─── Step 4: save ─────────────────────────────────────────────────────────────

async def save(
    deps: ChatDeps,
    project_id: str,
    session_id: str,
    message: str,
    query_vec: list[float],
    reply: str,
    citations: list[PromptCitation],
) -> None:
    """Persist the turn to conversation memory (SQLite + Qdrant).  Citations go
    to SQLite only, so a reloaded conversation can still show its passages.

    The ONLY place the pipeline writes memory.  Runs after the LLM call, so a
    failed LLM call leaves no half-saved turn behind.
    """
    await deps.store.append(project_id, session_id, "user", message)
    await deps.vstore.upsert(
        deps.memory_collection,
        project_id=project_id,
        vector=query_vec,
        payload={"session_id": session_id, "role": "user", "content": message},
    )

    await deps.store.append(
        project_id, session_id, "assistant", reply,
        citations=[asdict(c) for c in citations],
    )
    reply_vec = await deps.embed(reply)
    await deps.vstore.upsert(
        deps.memory_collection,
        project_id=project_id,
        vector=reply_vec,
        payload={"session_id": session_id, "role": "assistant", "content": reply},
    )


# ─── The whole turn ───────────────────────────────────────────────────────────

@dataclass
class ChatTurn:
    """Result of one /chat turn, with the intermediate steps kept for evals."""
    reply: str
    citations: list[PromptCitation]
    result: LLMResult
    context: ChatContext
    prompt: Prompt


async def run_chat(
    deps: ChatDeps,
    project_id: str,
    session_id: str,
    message: str,
    web_search: bool = False,
) -> ChatTurn:
    """retrieve → build_prompt → generate → save."""
    ctx = await retrieve(deps, project_id, session_id, message, web_search)
    prompt = build_prompt(message, session_id, ctx)

    logger.info(
        "LLM prompt for project=%s session=%s: %d messages, roles=%s, "
        "doc_chunks=%d, memory_hits=%d, recent=%d",
        project_id,
        session_id,
        len(prompt.messages),
        [m["role"] for m in prompt.messages],
        prompt.doc_chunk_count,
        prompt.memory_hit_count,
        prompt.recent_count,
    )
    logger.debug("LLM full messages: %s", prompt.messages)

    result = await generate(deps, prompt)
    logger.info(
        "LLM usage for project=%s session=%s: prompt=%d completion=%d total=%d tokens",
        project_id,
        session_id,
        result.usage.prompt_tokens,
        result.usage.completion_tokens,
        result.usage.total_tokens,
    )

    await save(deps, project_id, session_id, message, ctx.query_vec, result.text, prompt.citations)

    return ChatTurn(
        reply=result.text,
        citations=prompt.citations,
        result=result,
        context=ctx,
        prompt=prompt,
    )
