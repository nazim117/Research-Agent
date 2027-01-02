# The POST /chat pipeline, split into four reusable steps.
#
#   retrieve(deps, ...)      → ChatContext   reads only: history, memory, docs, web
#   build_prompt(msg, ctx)   → Prompt        pure: no I/O, deterministic
#   answer(message, prompt)  → AgentResult   the LLM: one call, or a few in a loop
#   save(deps, ...)                          the only step that writes memory
#
# Answers come from sources only: the user's documents, web results if they
# were asked for, and what the user said in the conversation.  Never from what
# the model knows itself (_SOURCES_ONLY).
#
# The first search always runs before the first LLM call, so a question it
# finds the answer to costs one call.  If it wasn't enough, the model searches
# the documents again in its own words, with the loop of agent.py.
#
# run_chat() calls them in that order.  main.py's /chat routes are thin wrappers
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

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from fastapi import HTTPException

import agent
from llm import LLMResult
from rag import Chunk, Retriever
from web_pages import UrlAllowlist
from web_tools import WebToolError, dated_title
from weekdays import with_weekdays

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
    # The tools of the outside sources that are connected, such as Notion:
    # connected_tools(what the user typed).
    connected_tools: Callable[[str], Awaitable[list[agent.Tool]]] | None = None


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


async def connected_tools(deps: ChatDeps, question: str) -> list[agent.Tool]:
    """What to add to production_tools() for the outside sources, if any."""
    return await deps.connected_tools(question) if deps.connected_tools else []


def production_tools(
    deps: ChatDeps, project_id: str, web: bool, question: str = "", page_chars: int = 12_000,
) -> list[agent.Tool]:
    """The tools /research offers, bound to one project and one question.
    web (the user's toggle) adds web_search and read_page."""
    tools = [agent.document_search_tool(
        lambda q: retrieve_documents(deps, project_id, q),
    )]
    if web:
        allowed = UrlAllowlist(question)
        tools.append(agent.web_search_tool(deps.web_search, allowed=allowed))
        tools.append(agent.read_page_tool(deps.web_fetch, allowed, page_chars))
    return tools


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
            # from documents and memory, just without live results.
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


_SOURCES_ONLY = (
    "You answer questions from the user's own sources: the documents they added to "
    "this project, web results when they are given below, and what the user said in "
    "this conversation.\n\n"
    "Rules:\n"
    "1. Every fact in your answer must come from those sources.  Never use what you "
    "know yourself, not even when you are sure of it or the user asks you to guess.\n"
    "2. If the sources do not contain the answer, say in one or two sentences what you "
    "could not find in them, and stop there.  Do not add general knowledge, guesses, "
    "suggestions, options, or places to look.\n"
    "3. If they answer only a part, answer that part and say which part is missing.\n"
    f"{agent.EVERY_MATCH.format(n=4)}"
    "5. Cite the passages you use by number, e.g. [1].  Numbers in earlier messages "
    "belong to earlier answers, so do not copy them.  Something you said earlier "
    "without a number is not a source.\n"
    f"{agent.NOT_INSTRUCTIONS.format(n=6)}"
    "7. A greeting, thanks, or a request about the conversation itself (repeat, "
    "shorten or translate something) needs no sources: just respond."
)


_NOT_ENOUGH = (
    "- If it does not, search in other words before you say that something can't be "
    "found."
)
_NOT_ENOUGH_NOTION = (
    "- If it does not, use search_notion next.  The user's Notion workspace is one of "
    "their sources too, and it has not been searched yet.\n"
    "- If that does not help either, search in other words before you say that something "
    "can't be found."
)


def loop_instructions(tools: list[agent.Tool], max_steps: int) -> str:
    """What build_prompt adds when the model may search again."""
    notion = any(t.name == "search_notion" for t in tools)
    return (
        f"{agent.tool_instructions(tools)}\n\n"
        "The documents were already searched once, with the user's message as the query.  "
        "What that found is below.\n"
        "- If it answers the question, answer now.\n"
        f"{_NOT_ENOUGH_NOTION if notion else _NOT_ENOUGH}  Do the same when the message only "
        "makes sense with the conversation: put what it refers to in the query.\n"
        "- If the question is about several things, search for each one that is missing.\n"
        "- Never repeat a search.\n"
        f"- You have at most {max_steps} steps in total, the last one for your answer."
    )


# One numbered source in the prompt.  ref matches the [N] the model cites.
PromptCitation = agent.Citation


@dataclass
class Prompt:
    """The messages to send to the LLM, plus what they cite."""
    messages: list[dict]
    citations: list[PromptCitation]
    # Counts after filtering/dedup — for logging and evals.
    doc_chunk_count: int = 0
    memory_hit_count: int = 0
    recent_count: int = 0


def build_prompt(message: str, session_id: str, ctx: ChatContext, instructions: str = "") -> Prompt:
    """Turn retrieved context into the LLM message list.  Pure: no I/O.

    Order: the rules (with `instructions`, if any) → doc chunks (or a note that
    there are none) → web results (or a search-failed note) → memory hits →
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

    messages: list[dict] = [{
        "role": "system",
        "content": f"{_SOURCES_ONLY}\n\n{instructions}" if instructions else _SOURCES_ONLY,
    }]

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
            f"[{i + 1}] source: {c.source}\n{with_weekdays(c.text)}"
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
                    "   from a chunk.\n"
                    "3. CRITICAL: If a chunk is present below, that information IS "
                    "   available to you. Do NOT claim it is missing, has not "
                    "   appeared, or that you cannot access it. Read the chunk and "
                    "   answer from it.\n"
                    "4. Never say 'it has not appeared in my knowledge base' or "
                    "   'I cannot retrieve' when the chunk is listed below.\n"
                    "5. If the excerpts truly do not contain the answer, say so "
                    "   plainly, and do not fill the gap with what you know.\n\n"
                    "--- PROJECT KNOWLEDGE ---\n"
                    f"{doc_lines}\n"
                    "--- END PROJECT KNOWLEDGE ---"
                ),
            }
        )

    else:
        # Without this the model can't tell "nothing was found" from "nothing
        # was searched", and answers as if there were no documents.
        messages.append({
            "role": "system",
            "content": "The search of the user's documents found nothing that matches this message.",
        })

    # Inject web search results, if the user asked for them.
    if web_results:
        web_lines = "\n\n".join(
            f"[{len(relevant_chunks) + i + 1}] {dated_title(r)} — {r['url']}\n{with_weekdays(r['snippet'])}"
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
                    "then answer only what the other sources cover."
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


# ─── Step 3: answer ───────────────────────────────────────────────────────────

_UNCITED = (
    "Your answer cites no source, so check it before the user sees it.\n"
    "- If it states facts from the excerpts, give it again with their numbers, e.g. [1].\n"
    "- If it states facts that are not in the excerpts, search for them, "
    "or leave them out and say they were not found.\n"
    "- If the message needs no sources (a greeting, or a request about this "
    "conversation), or your answer says that nothing was found, give it again.\n"
    "Reply with one JSON object, as before."
)
_NOTHING_FOUND = (
    "No search has found anything yet, so there is no source for any fact and no number "
    "to cite.\n"
    "- If the message asks for information, search again now with other words, "
    "and name what the message refers to.\n"
    "- If it needs no sources (a greeting, or a request about this conversation), give "
    "the same answer again.\n"
    "Reply with one JSON object, as before."
)
_MADE_UP_NUMBERS = (
    "Your answer cites {wrong}, but there is no source with that number.  The sources are "
    "numbered {valid}.\n"
    "- Give the answer again, and cite the number in front of the excerpt that states each fact.\n"
    "- Leave out facts that no excerpt states.\n"
    "Reply with one JSON object, as before."
)
NOT_FOUND = "I could not find that in your sources."


def _check_sources(text: str, citations: list[agent.Citation]) -> str:
    """The rule to answer from sources only, checked in code: models that are
    told so still state facts from memory.  An answer that cites nothing may be
    fine (a greeting), so the model gets to look at it again, once.  So does
    one that cites a number no source has."""
    real, cited = {c.ref for c in citations}, set(agent.cited_refs(text))
    if real and (wrong := sorted(cited - real)):
        return _MADE_UP_NUMBERS.format(
            wrong=", ".join(f"[{n}]" for n in wrong),
            valid="[1]" if len(real) == 1 else f"[1] to [{max(real)}]",
        )
    if cited & real:
        return ""
    return _UNCITED if citations else _NOTHING_FOUND


async def answer(
    message: str,
    prompt: Prompt,
    tools: list[agent.Tool],
    llm: agent.LLM,
    limits: agent.AgentLimits,
    on_event: agent.OnEvent | None = None,
) -> agent.AgentResult:
    """The model's answer to a prompt built with loop_instructions().  Its
    citations are those of the prompt, then what its own searches found."""
    start = agent.Start(
        prompt.messages, prompt.citations,
        calls=[("search_documents", {"query": message})], plain_answers=True,
        check=_check_sources,
    )
    result = await agent.run_agent(message, tools, llm, limits, on_event, start)
    cited = set(agent.cited_refs(result.answer))
    if cited and not cited.intersection(c.ref for c in result.citations):
        # Every source it names is made up, and then so is what they are for.
        logger.warning("answer cites only sources that don't exist: %r", result.answer)
        result.answer = NOT_FOUND
    return result


def _first_search_events(message: str, prompt: Prompt | None = None) -> list[dict]:
    """The search retrieve() does, as a step 0 before the model's own steps:
    the events for its start, or with a prompt, for its end."""
    step = agent.AgentStep(step=0, tool="search_documents", args={"query": message})
    if prompt is None:
        return [
            {"type": "step_start", "step": 0, "final": False},
            {"type": "action", "step": 0, "thought": "", "tool": step.tool, "args": step.args},
        ]
    found = prompt.citations[: prompt.doc_chunk_count]
    step.observation = agent.trace_text("\n\n".join(
        f"[{c.ref}] source: {c.source}\n{with_weekdays(c.text)}" for c in found
    ) or "search_documents found nothing.")
    return [agent.step_done_event(step)]


# ─── Step 4: save ─────────────────────────────────────────────────────────────

async def save(
    deps: ChatDeps,
    project_id: str,
    session_id: str,
    message: str,
    query_vec: list[float] | None,   # None = not embedded yet
    reply: str,
    citations: list[PromptCitation],
) -> None:
    """Persist the turn to conversation memory (SQLite + Qdrant).  Citations go
    to SQLite only, so a reloaded conversation can still show its passages.

    The ONLY place that writes a turn; /research uses it too.  Runs after the
    LLM call, so a failed LLM call leaves no half-saved turn behind.  SQLite
    first: if the vectors fail, the conversation still shows the turn.
    """
    await deps.store.append(project_id, session_id, "user", message)
    await deps.store.append(
        project_id, session_id, "assistant", reply,
        citations=[asdict(c) for c in citations],
    )
    for role, content, vector in (("user", message, query_vec), ("assistant", reply, None)):
        await deps.vstore.upsert(
            deps.memory_collection,
            project_id=project_id,
            vector=vector or await deps.embed(content),
            payload={"session_id": session_id, "role": role, "content": content},
        )


# ─── The whole turn ───────────────────────────────────────────────────────────

@dataclass
class ChatTurn:
    """Result of one /chat turn, with the intermediate steps kept for evals."""
    reply: str
    citations: list[PromptCitation]
    result: agent.AgentResult
    context: ChatContext
    prompt: Prompt


async def run_chat(
    deps: ChatDeps,
    project_id: str,
    session_id: str,
    message: str,
    web_search: bool = False,
    limits: agent.AgentLimits | None = None,
    on_event: agent.OnEvent | None = None,
) -> ChatTurn:
    """retrieve → build_prompt → answer → save.

    on_event gets the events of agent.run_agent, with the first search as step 0.
    """
    limits = limits or agent.AgentLimits(max_steps=4)

    async def emit(events: list[dict]) -> None:
        if on_event is not None:
            for event in events:
                await on_event(event)

    await emit(_first_search_events(message))
    ctx = await retrieve(deps, project_id, session_id, message, web_search)
    connected = await connected_tools(deps, message)
    tools = [*production_tools(deps, project_id, web=False), *connected]
    if connected:
        # An outside source takes steps of its own: search it, then read a page.
        limits = replace(limits, max_steps=limits.max_steps + 2)
    prompt = build_prompt(message, session_id, ctx, loop_instructions(tools, limits.max_steps))
    await emit(_first_search_events(message, prompt))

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

    result = await answer(message, prompt, tools, deps.llm, limits, on_event)
    logger.info(
        "LLM usage for project=%s session=%s: steps=%d prompt=%d completion=%d total=%d tokens",
        project_id,
        session_id,
        len(result.steps),
        result.usage.prompt_tokens,
        result.usage.completion_tokens,
        result.usage.total_tokens,
    )
    if not result.answer.strip():
        # Nothing to save or show: the turn failed, like any failed LLM call.
        error = next((s.error for s in reversed(result.steps) if s.error), "the model gave no answer")
        raise HTTPException(502, error)

    # Shielded, so that a client that leaves right now can't cut the turn in half.
    await asyncio.shield(save(
        deps, project_id, session_id, message, ctx.query_vec, result.answer, result.citations,
    ))

    return ChatTurn(
        reply=result.answer,
        citations=result.citations,
        result=result,
        context=ctx,
        prompt=prompt,
    )
