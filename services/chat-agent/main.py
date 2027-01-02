# FastAPI application entry point.
#
# This file does three things:
#   1. Defines the app lifespan (startup / shutdown hooks + schema checks).
#   2. Declares the Pydantic request/response models for the endpoints.
#   3. Registers the route handlers: /health, /config, /models, /projects
#      (plus per-project decisions, action items, risks, sources, history,
#      briefing, standup, flashcards), /ingest/*, /chat, /memory/search.
#
# Route handlers stay thin; business logic lives in per-concern modules.
# POST /chat is a wrapper around chat_pipeline.run_chat:
#   retrieve (history, memory, docs, web) → build_prompt (pure)
#          → generate (LLM) → save (SQLite + Qdrant memory)
# Every read and write is scoped by project_id.
#
# Main modules:
#   config.py        — read env vars once at startup
#   projects.py      — SQLite project store
#   memory.py        — SQLite conversation store (recent history, per project)
#   embeddings.py    — turn text into a 768-float vector via the TEI service
#   vectors.py       — store and search vectors in Qdrant, always filtered by project_id
#   rag.py           — chunk + ingest documents; retrieve relevant chunks (per project)
#   connections.py   — sign in to outside services over MCP; notion.py has its tools
#   chat_pipeline.py — the /chat steps, with I/O injected through ChatDeps
#   llm.py           — send a message list to the configured LLM backend, get a reply


import asyncio
import json
import logging
import os
import secrets
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request as StarletteRequest
from starlette.responses import Response as StarletteResponse

import agent
import briefing
import chat_pipeline
import deep_research
import env_config
import notion
import outbound
import rag
import source_check
import standup
import web_tools
from config import settings
from connections import (
    Connection,
    ConnectionFailed,
    SignInDeclined,
    token_store,
)
from document_state import DocumentStateStore
from embeddings import embed
from embeddings import get_model_info as get_embeddings_model_info
from extractors import extract_file, extract_url
from flashcards import FlashcardStore, generate_candidates, schedule_review
from health import check_detailed_health
from llm import chat, chat_with_usage, validate_llm_config
from memory import ConversationStore
from ollama_models import list_models, stream_pull
from projects import SCHEMA_VERSION, Project, ProjectStore
from request_context import new_request_id, set_request_id
from transcript import (
    TranscriptStore,
    extract_structured,
)
from vectors import VectorStore

logger = logging.getLogger("uvicorn.error")

project_store = ProjectStore(settings.sqlite_path)
store = ConversationStore(settings.sqlite_path)
vstore = VectorStore(url=settings.qdrant_url)
transcript_store = TranscriptStore(settings.sqlite_path)
document_state_store = DocumentStateStore(settings.sqlite_path)
flashcard_store = FlashcardStore(settings.sqlite_path)
notion_connection = Connection(
    "notion",
    notion.SERVER_URL,
    notion.READ_TOOLS,
    store=token_store(settings.sqlite_path),
    # The SDK fills in {issuer_hash}: which service the browser comes back from.
    redirect_uri=settings.public_base_url.rstrip("/") + "/connections/notion/{issuer_hash}/callback",
)

# nomic-embed-text always produces 768-dimensional vectors.
# This must match the dimension used when the Qdrant collections were created.
EMBED_DIM = 768

# Lifespan — startup initialisation + one-time schema wipe.

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure the projects + schema_version tables exist BEFORE we check the
    # version — otherwise current_version() would fail on a blank DB.
    await project_store.init()

    previous_version = await project_store.current_version()
    schema_mismatch = previous_version != SCHEMA_VERSION

    if schema_mismatch:
        # wipe rather than migrate.  This runs once when
        # upgrading from a pre-Step-5 DB (previous_version is None) and again
        # any future time we bump SCHEMA_VERSION.  Loud log line on purpose.
        logger.warning(
            "Schema version mismatch (stored=%r, code=%r) — wiping messages "
            "and Qdrant collections.  Project rows are preserved.",
            previous_version,
            SCHEMA_VERSION,
        )
        await store.reset()
        await vstore.reset_collection(settings.qdrant_collection, dim=EMBED_DIM)
        await vstore.reset_collection(settings.qdrant_docs_collection, dim=EMBED_DIM)
        await project_store.set_version(SCHEMA_VERSION)
    else:
        # Normal boot: just make sure everything is in place.  Idempotent.
        await store.init()
        await vstore.ensure_collection(settings.qdrant_collection, dim=EMBED_DIM)
        await vstore.ensure_collection(settings.qdrant_docs_collection, dim=EMBED_DIM)

    # TranscriptStore and DocumentStateStore tables are always safe to
    # create — no schema coupling to the version wipe above.
    await transcript_store.init()
    await document_state_store.init()
    await flashcard_store.init()

    # Fail fast if the LLM configuration is incomplete — better to refuse to
    # start than to discover a missing API key on the first real user request.
    validate_llm_config()

    yield
    # Shutdown: no explicit cleanup needed for either store.


app = FastAPI(title="chat-agent", lifespan=lifespan)

# CORS — allow the Chrome extension (and any localhost origin) to call this API.
#
# Why allow_origins=["*"]?
#   Chrome extension IDs look like chrome-extension://abcdef123456...  The ID
#   changes every time an unpacked extension is reloaded in developer mode, so
#   we cannot hard-code it.  Since this server only listens on localhost and is
#   never exposed to the internet, allowing all origins is safe.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_origin(request: Request) -> None:
    """Guard for routes that read or write credentials.

    CORSMiddleware above is wildcard-open (needed for the Chrome extension's
    ever-changing origin ID — see the comment above it), so it can't be used
    to gate sensitive routes. This is a narrower, explicit allowlist check
    instead: requests with no Origin header (server-to-server calls, curl,
    tests) are allowed through; only a present-but-unrecognized Origin is
    rejected.
    """
    origin = request.headers.get("origin")
    if not origin:
        return
    allowed_raw = os.environ.get("DASHBOARD_ORIGIN", "http://localhost:5173")
    allowed = {o.strip() for o in allowed_raw.split(",") if o.strip()}
    if origin not in allowed:
        raise HTTPException(status_code=403, detail="origin not allowed")


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Propagate or generate a per-request correlation id.

    Reads the incoming X-Request-ID header (so callers can set their own id,
    e.g. the Chrome extension could send one).  If absent, generates a UUID-4.
    The id is:
      1. Stored in a contextvar so structured log lines pick it up automatically.
      2. Echoed back in the X-Request-ID response header so callers can correlate
         their own logs with ours.
    """

    async def dispatch(
        self, request: StarletteRequest, call_next
    ) -> StarletteResponse:
        req_id = request.headers.get("X-Request-ID") or new_request_id()
        set_request_id(req_id)

        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response


app.add_middleware(RequestIdMiddleware)


# Project CRUD models
class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, description="Human-readable project name.")


class ProjectUpdateRequest(BaseModel):
    # Optional — callers send only what they want to change.
    name: str | None = None


class ProjectOut(BaseModel):
    id: str
    name: str
    created_at: str

    @field_validator("created_at", mode="before")
    @classmethod
    def _normalise_created_at(cls, v: str) -> str:
        # SQLite stores datetime('now') as "YYYY-MM-DD HH:MM:SS" (no T, no Z).
        # Convert to ISO 8601 with T separator and UTC Z suffix.
        if v and " " in v and "T" not in v:
            v = v.replace(" ", "T")
        if v and not v.endswith("Z"):
            v = v + "Z"
        return v


def _project_to_out(p: Project) -> ProjectOut:
    """Small helper — turning dataclass into pydantic one place."""
    return ProjectOut(
        id=p.id,
        name=p.name,
        created_at=p.created_at,
    )


# Chat / ingest models (all now require project_id)
class ChatRequest(BaseModel):
    project_id: str  # Which project brain owns this conversation.
    session_id: str  # Identifies which conversation inside the project.
    message: str  # The user's input text.
    web_search: bool = False  # User-triggered — the LLM never decides this itself.


class Citation(BaseModel):
    ref: int  # 1-based reference number matching [N] in the reply text.
    source: str  # The source label (e.g. "notes.md") — or a URL for web results.
    chunk_index: int  # Position of this chunk in the original document (0-based); 0 for web results.
    text: str  # The passage given to the LLM; title + snippet for web results.


class ResearchRequest(BaseModel):
    project_id: str
    message: str
    # The conversation this question is part of: its last messages tell what a
    # follow-up refers to, and the turn is saved to it.  Leave it out for a
    # question on its own, which is not saved.
    session_id: str | None = None
    # Offer the agent the web tools: web_search and read_page.  The user decides
    # whether the web is allowed; the agent decides whether to use it.
    web_search: bool = False
    # Lower the step limit for this request (cannot exceed RESEARCH_MAX_STEPS).
    max_steps: int | None = Field(default=None, ge=1)


class ResearchStep(BaseModel):
    step: int
    thought: str
    thinking: str = ""  # of a reasoning model; not checked against the sources
    tool: str | None
    args: dict
    observation: str
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    # The researchers this step sent out (tool "research_parts"), else empty.
    parts: list["ResearchPart"] = []


class ResearchPart(BaseModel):
    question: str
    answer: str  # "" when the researcher stopped without one (see error)
    error: str | None
    steps: list[ResearchStep]


class ResearchResponse(BaseModel):
    answer: str  # "" when the loop stopped without one (see stop_reason)
    stop_reason: str  # answered | max_steps | budget | llm_error
    citations: list[Citation]
    steps: list[ResearchStep]  # the trace: what the agent did at each step
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float | None  # null when LLM prices are not configured


class DeepResearchRequest(BaseModel):
    project_id: str
    message: str
    web_search: bool = False  # offer the researchers web_search and read_page
    # The budget for this run.  Leave out for the DEEP_RESEARCH_* setting, which
    # is also the most a request can ask for.
    max_tokens: int | None = Field(default=None, ge=10_000)
    max_cost_usd: float | None = Field(default=None, gt=0)
    max_rounds: int | None = Field(default=None, ge=1)


class DeepResearchFinding(BaseModel):
    question: str
    why: str  # why it was asked: the plan's reason, or the gap it fills
    round: int  # 1 = from the plan, 2 and up = follow-up
    answer: str  # "" when the researcher stopped without one (see error)
    error: str | None
    steps: list[ResearchStep]


class DeepResearchResponse(BaseModel):
    report: str  # Markdown; "" when stop_reason is "failed"
    stop_reason: str  # complete | nothing_new | search_failed | max_rounds | budget | llm_error | failed
    citations: list[Citation]  # for the [N] in the report and in the findings
    findings: list[DeepResearchFinding]
    uncited: list[str]  # parts of the report that cite no source
    warnings: list[str]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float | None  # null when LLM prices are not configured


class ChatResponse(BaseModel):
    reply: str  # The assistant's reply text.
    citations: list[Citation] = []  # Chunks the reply may have drawn from.


class HistoryMessageOut(BaseModel):
    role: str     # "user" or "assistant".
    content: str  # The message text.
    # Empty for user messages and for replies saved before citations were stored.
    citations: list[Citation] = []


class EarlierMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class SourceCheckRequest(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)
    # The messages before the answer, oldest first, its question included.
    earlier: list[EarlierMessage] = []


class CheckedClaim(BaseModel):
    claim: str
    found: source_check.Found  # "nowhere" isn't the same as wrong: it may be a conclusion.


class SourceCheckResponse(BaseModel):
    checked: bool
    reason: str = ""  # Why it couldn't be checked, for the user.
    claims: list[CheckedClaim] = []


class IngestRequest(BaseModel):
    project_id: str  # Which project brain to add this document to.
    source: str  # A label for the document — filename, URL, or any identifier.
    text: str  # The full document text to index.


class IngestResponse(BaseModel):
    chunks: int  # How many chunks were stored in Qdrant.


class IngestTranscriptRequest(BaseModel):
    project_id: str  # Which project brain owns this transcript.
    source: str  # Label for the meeting (e.g. "meeting-2026-05-12").
    text: str  # Raw transcript text.


class IngestTranscriptResponse(BaseModel):
    chunks: int  # RAG chunks stored in Qdrant.
    decisions: int  # Structured decisions extracted + stored.
    action_items: int  # Structured action items extracted + stored.
    risks: int  # Structured risks extracted + stored.


class DecisionOut(BaseModel):
    id: str
    source: str
    text: str
    created_at: str


class ActionItemOut(BaseModel):
    id: str
    source: str
    owner: str | None
    text: str
    due_date: str | None
    status: str
    created_at: str


class RiskOut(BaseModel):
    id: str
    source: str
    text: str
    created_at: str


class FlashcardOut(BaseModel):
    id: str
    source: str
    front: str
    back: str
    ease_factor: float
    interval_days: int
    repetitions: int
    due_at: str
    last_reviewed_at: str | None
    created_at: str


class FlashcardReviewRequest(BaseModel):
    quality: int = Field(..., ge=0, le=5, description="0=Again, 3=Hard, 4=Good, 5=Easy")


class FlashcardUpdateRequest(BaseModel):
    front: str = Field(..., min_length=1)
    back: str = Field(..., min_length=1)


class BriefActionOut(BaseModel):
    id: str
    text: str
    owner: str | None
    due_date: str | None
    status: str
    source: str


class BriefDecisionOut(BaseModel):
    id: str
    text: str
    source: str
    created_at: str


class BriefRiskOut(BaseModel):
    id: str
    text: str
    source: str
    created_at: str


class BriefingOut(BaseModel):
    summary: str
    open_actions: list[BriefActionOut]
    recent_decisions: list[BriefDecisionOut]
    active_risks: list[BriefRiskOut]
    generated_at: str


class StandupOut(BaseModel):
    summary: str
    done: list[str]
    today: list[str]
    blockers: list[str]
    generated_at: str


class SourceOut(BaseModel):
    source: str    # Label supplied at ingest time (e.g. "notes.md").
    chunks: int    # Number of Qdrant points stored under this source label.
    enabled: bool  # Whether this source is included in RAG retrieval.


class SetSourceEnabledRequest(BaseModel):
    enabled: bool


class MemoryHit(BaseModel):
    score: float  # Cosine similarity (0–1, higher = more similar).
    role: str  # 'user' or 'assistant'.
    content: str  # The original message text.
    session_id: str  # Which conversation the hit came from.


# Helpers
async def _require_project(project_id: str) -> Project:
    """Return the project, or raise 404.

    Every scoped endpoint starts by calling this so "unknown project" fails
    loudly rather than silently returning empty results.
    """
    project = await project_store.get(project_id)
    if project is None:
        raise HTTPException(
            status_code=404,
            detail=f"Project {project_id!r} not found.",
        )
    return project


# Routes — liveness
@app.get("/health")
async def health():
    """Liveness check.  Returns 200 OK when the service is running."""
    return {"status": "ok"}


# Routes — system health, models, config (dashboard Setup Wizard / Settings support)

@app.get("/health/detailed")
async def health_detailed():
    """Aggregate reachability for Ollama, Qdrant, embeddings, Docker, and web search.

    Each dependency is probed independently — one being down never masks or
    delays the others' status.  Docker and web search are optional.
    """
    return await check_detailed_health(settings)


@app.get("/models")
async def get_models():
    """List Ollama models already installed locally."""
    try:
        return await list_models(settings)
    except ConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class ModelPullRequest(BaseModel):
    name: str = Field(..., min_length=1)


@app.post("/models/pull")
async def post_models_pull(req: ModelPullRequest):
    """Stream an Ollama model pull's progress straight through to the caller
    as newline-delimited JSON, matching Ollama's own /api/pull response.
    """
    return StreamingResponse(
        stream_pull(settings, req.name),
        media_type="application/x-ndjson",
    )


@app.get("/config")
async def get_config():
    """Read-only effective LLM configuration.  Never includes secrets —
    openai_api_key is never serialized here.

    The embeddings model name is read live from the embeddings service's own
    /info endpoint (not a chat-agent-side constant) so it can never drift out
    of sync with what's actually configured there — and so it degrades to an
    error message instead of failing this whole route if that service is down.
    """
    try:
        embeddings_info = await get_embeddings_model_info()
        embeddings_model = embeddings_info.get("model_id")
        embeddings_error = None
    except HTTPException as exc:
        embeddings_model = None
        embeddings_error = str(exc.detail)

    return {
        "provider": settings.llm_provider,
        "ollama": {
            "chat_model": settings.ollama_chat_model,
            "base_url": settings.ollama_base_url,
        },
        "embeddings": {
            "model": embeddings_model,
            "error": embeddings_error,
        },
        "openai": {
            "model": settings.openai_model,
            "provider_label": settings.openai_provider_label,
            "base_url": settings.openai_base_url,
            "configured": bool(settings.openai_api_key),
        },
    }


class EnvVarUpdateRequest(BaseModel):
    value: str


@app.get("/config/env", dependencies=[Depends(_check_origin)])
async def get_config_env():
    """Env var state for the Settings UI's Advanced tab. Secrets are never
    returned in full — see env_config.list_env_vars.
    """
    return {"vars": env_config.list_env_vars()}


@app.put("/config/env/{key}", dependencies=[Depends(_check_origin)])
async def put_config_env(key: str, req: EnvVarUpdateRequest):
    """Write one of the env vars env_config allows; any other key is a 400."""
    try:
        env_config.set_env_var(key, req.value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "live": key in env_config.LIVE_KEYS}


@app.post("/config/web-search/test", dependencies=[Depends(_check_origin)])
async def post_web_search_test():
    """Run one real search with the saved settings, for Settings > Web search.

    Origin-checked like the settings themselves: with a paid engine, every
    call costs the user money.
    """
    try:
        results = await web_tools.web_search("latest space news", limit=3)
        label = web_tools.search_engine_label()
    except web_tools.WebToolError as exc:
        return {"ok": False, "message": str(exc)}
    if not results:
        return {"ok": False, "message": f"{label} answered, but found nothing."}
    return {"ok": True, "message": f"{label} works. First result: {results[0]['title']}"}


# Routes — Notion as an outside source (see connections.py)

# Ties the browser that started signing in to the one that comes back, so that
# nobody can make a user's browser finish a sign-in to somebody else's account.
# Cookies don't look at the port, so the one set through the dashboard's proxy
# also reaches the callback.
_SIGN_IN_COOKIE = "connect_session"


class ConnectionOut(BaseModel):
    state: str  # not_connected | connected | expired
    workspace: str | None  # the name of the Notion workspace, if known


class ConnectStartOut(BaseModel):
    url: str  # where the user approves the connection


@app.get("/connections/notion", response_model=ConnectionOut, dependencies=[Depends(_check_origin)])
async def get_notion_connection() -> ConnectionOut:
    status = await notion_connection.status()
    return ConnectionOut(state=status.state, workspace=status.workspace)


@app.post("/connections/notion/connect", response_model=ConnectStartOut, dependencies=[Depends(_check_origin)])
async def post_notion_connect(response: Response) -> ConnectStartOut:
    """Start signing in to Notion.  The dashboard opens the returned URL."""
    session_id = secrets.token_urlsafe(32)
    try:
        url = await notion_connection.start(session_id)
    except ConnectionFailed as exc:
        raise HTTPException(502, str(exc)) from exc
    # Lax: it must come along when Notion sends the browser back.
    response.set_cookie(
        _SIGN_IN_COOKIE, session_id, max_age=3600, httponly=True, samesite="lax",
        secure=settings.public_base_url.startswith("https://"),
    )
    return ConnectStartOut(url=url)


@app.get("/connections/notion/{issuer_hash}/callback", response_class=HTMLResponse)
async def get_notion_callback(issuer_hash: str, request: Request) -> HTMLResponse:
    """Where Notion sends the browser back to.  The SDK checks the URL."""
    title, status = "Notion is not connected", 400
    try:
        await notion_connection.finish(str(request.url), request.cookies.get(_SIGN_IN_COOKIE) or "none")
        title, status = "Notion is connected", 200
        text = "You can close this tab.  The assistant now uses Notion in every project."
    except SignInDeclined:
        text = "Access was not given.  You can start again from Settings > Notion."
    except ConnectionFailed:
        text = "Signing in did not work.  Start again from Settings > Notion."
    page = HTMLResponse(
        f"<!doctype html><meta charset=utf-8><title>{title}</title>"
        "<body style='font-family:system-ui;max-width:32rem;margin:15vh auto;padding:0 1rem;"
        f"color-scheme:dark light'><h1>{title}</h1><p>{text}</p>",
        status_code=status,
    )
    page.delete_cookie(_SIGN_IN_COOKIE)
    return page


@app.delete("/connections/notion", dependencies=[Depends(_check_origin)])
async def delete_notion_connection():
    """Forget the tokens."""
    await notion_connection.disconnect()
    return {"ok": True}


async def _connected_tools(question: str) -> list[agent.Tool]:
    """The Notion tools, in every project once Notion is connected.  With an
    expired sign-in they are still offered: their error tells what to do."""
    if (await notion_connection.status()).state == "not_connected":
        return []
    return notion.notion_tools(notion_connection, question, settings.research_page_chars)


# Routes — project CRUD
@app.post("/projects", response_model=ProjectOut)
async def post_projects(req: ProjectCreateRequest) -> ProjectOut:
    """Create a new project brain.

    The returned id is a UUID string — stable, safe to use in URLs/JSON.
    """
    try:
        project = await project_store.create(name=req.name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    logger.info("Created project %r (%s)", project.name, project.id)
    return _project_to_out(project)


@app.get("/projects", response_model=list[ProjectOut])
async def get_projects() -> list[ProjectOut]:
    """List all projects, newest first."""
    projects = await project_store.list()
    return [_project_to_out(p) for p in projects]


@app.patch("/projects/{project_id}", response_model=ProjectOut)
async def patch_project(project_id: str, req: ProjectUpdateRequest) -> ProjectOut:
    """Partial update — change name."""
    try:
        updated = await project_store.update(
            project_id,
            name=req.name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if updated is None:
        raise HTTPException(
            status_code=404, detail=f"Project {project_id!r} not found."
        )
    return _project_to_out(updated)


@app.delete("/projects/{project_id}")
async def delete_project(project_id: str):
    """Delete a project and cascade through all of its state.

    Cascade:
      - SQLite:  projects row + messages rows   (ProjectStore.delete)
      - Qdrant:  conversations + documents points tagged with project_id
    """
    # Do the vector deletes first.  If ProjectStore.delete() succeeded but the
    # Qdrant delete failed, we'd be left with orphan vectors filtered on a
    # project id that no longer exists — confusing but not dangerous.  Doing
    # Qdrant first means a failure there prevents the SQLite delete, and the
    # user can retry.
    await vstore.delete_by_project(settings.qdrant_collection, project_id)
    await vstore.delete_by_project(settings.qdrant_docs_collection, project_id)
    await transcript_store.delete_by_project(project_id)
    await document_state_store.delete_by_project(project_id)
    await flashcard_store.delete_by_project(project_id)

    deleted = await project_store.delete(project_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"Project {project_id!r} not found."
        )

    logger.info("Deleted project %s and all of its memory.", project_id)
    return {"deleted": True}


# Routes — chat + ingest + memory search (now project-scoped)
@app.post("/ingest", response_model=IngestResponse)
async def post_ingest(req: IngestRequest) -> IngestResponse:
    """Split a document into chunks, embed them, and store them in Qdrant
    under the given project.

    Args (JSON body):
        project_id: Which project brain owns this document.
        source:     A label for this document (e.g. a filename or URL).
        text:       The full document text.

    Returns:
        {"chunks": N} — the number of chunks stored.
    """
    await _require_project(req.project_id)
    n = await rag.ingest(req.project_id, req.source, req.text, vstore)
    return IngestResponse(chunks=n)


async def _process_transcript(
    project_id: str, source: str, text: str
) -> IngestTranscriptResponse:
    """Run the two-phase transcript pipeline and return the response model.

    Shared by /ingest/transcript, /ingest/file?kind=transcript, and
    /ingest/url?kind=transcript so they all behave identically.
    """
    # Phase 1 — delete old vector chunks for this source, then re-ingest.
    await vstore.delete_by_source(
        settings.qdrant_docs_collection, project_id, source
    )
    chunk_count = await rag.ingest(project_id, source, text, vstore)

    # Phase 2 — delete old structured rows, then re-extract.
    await transcript_store.delete_by_source(project_id, source)
    try:
        extracted = await extract_structured(text, chat)
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Structured extraction failed: {exc}",
        ) from exc

    counts = await transcript_store.save_extracted(project_id, source, extracted)
    logger.info(
        "Transcript[%s] source=%r: %d chunks, %d decisions, %d action_items, %d risks",
        project_id,
        source,
        chunk_count,
        counts["decisions"],
        counts["action_items"],
        counts["risks"],
    )
    return IngestTranscriptResponse(
        chunks=chunk_count,
        decisions=counts["decisions"],
        action_items=counts["action_items"],
        risks=counts["risks"],
    )


@app.post("/ingest/transcript", response_model=IngestTranscriptResponse)
async def post_ingest_transcript(
    req: IngestTranscriptRequest,
) -> IngestTranscriptResponse:
    """Pasted-text transcript ingest. See _process_transcript for behaviour."""
    await _require_project(req.project_id)
    return await _process_transcript(req.project_id, req.source, req.text)


@app.post("/ingest/file", response_model=IngestTranscriptResponse)
async def post_ingest_file(
    project_id: str = Form(...),
    kind: str = Form("document"),
    file: UploadFile = File(...),
) -> IngestTranscriptResponse:
    """Upload a file and ingest its extracted text.

    Form fields:
        project_id: Which project brain owns this content.
        kind:       "document" (chunk + embed only) or "transcript"
                    (also extract decisions / action items / risks).
        file:       The uploaded file. Source label is the original filename.

    Always returns IngestTranscriptResponse so the frontend gets a uniform
    shape; for documents the decisions / action_items / risks fields are 0.
    """
    await _require_project(project_id)
    if kind not in {"document", "transcript"}:
        raise HTTPException(400, f"Invalid kind: {kind!r}")

    data = await file.read()
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")

    text = extract_file(file.filename or "uploaded", data)
    source = file.filename or "uploaded-file"

    if kind == "transcript":
        return await _process_transcript(project_id, source, text)

    chunks = await rag.ingest(project_id, source, text, vstore)
    return IngestTranscriptResponse(
        chunks=chunks, decisions=0, action_items=0, risks=0
    )


class IngestUrlRequest(BaseModel):
    project_id: str
    url: str
    kind: str = "document"  # "document" or "transcript"


@app.post("/ingest/url", response_model=IngestTranscriptResponse)
async def post_ingest_url(req: IngestUrlRequest) -> IngestTranscriptResponse:
    """Fetch and ingest content at a URL.

    Routes by hostname:
        youtube.com / youtu.be   → captions via youtube-transcript-api
        *.wikipedia.org          → MediaWiki action API extract
        anything else            → trafilatura main-content extraction
    """
    await _require_project(req.project_id)
    if req.kind not in {"document", "transcript"}:
        raise HTTPException(400, f"Invalid kind: {req.kind!r}")

    source, text = extract_url(req.url)
    if not text.strip():
        raise HTTPException(400, f"No content extracted from {req.url!r}")

    if req.kind == "transcript":
        return await _process_transcript(req.project_id, source, text)

    chunks = await rag.ingest(req.project_id, source, text, vstore)
    return IngestTranscriptResponse(
        chunks=chunks, decisions=0, action_items=0, risks=0
    )


@app.get("/projects/{project_id}/decisions", response_model=list[DecisionOut])
async def get_decisions(project_id: str) -> list[DecisionOut]:
    """List all decisions extracted from transcripts for this project, newest first."""
    await _require_project(project_id)
    rows = await transcript_store.list_decisions(project_id)
    return [
        DecisionOut(id=r.id, source=r.source, text=r.text, created_at=r.created_at)
        for r in rows
    ]


@app.get("/projects/{project_id}/action-items", response_model=list[ActionItemOut])
async def get_action_items(
    project_id: str,
    status: str | None = Query(None, description="Filter by status: 'open' or 'done'."),
) -> list[ActionItemOut]:
    """List transcript action items. Pass ?status=open to see only open items."""
    await _require_project(project_id)
    if status and status not in ("open", "done"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status {status!r}. Use 'open' or 'done'.",
        )
    rows = await transcript_store.list_action_items(project_id, status=status)
    return [
        ActionItemOut(
            id=r.id,
            source=r.source,
            owner=r.owner,
            text=r.text,
            due_date=r.due_date,
            status=r.status,
            created_at=r.created_at,
        )
        for r in rows
    ]


@app.get("/projects/{project_id}/risks", response_model=list[RiskOut])
async def get_risks(project_id: str) -> list[RiskOut]:
    """List all risks extracted from transcripts for this project, newest first."""
    await _require_project(project_id)
    rows = await transcript_store.list_risks(project_id)
    return [
        RiskOut(id=r.id, source=r.source, text=r.text, created_at=r.created_at)
        for r in rows
    ]


def _flashcard_out(c) -> FlashcardOut:
    return FlashcardOut(
        id=c.id, source=c.source, front=c.front, back=c.back,
        ease_factor=c.ease_factor, interval_days=c.interval_days,
        repetitions=c.repetitions, due_at=c.due_at,
        last_reviewed_at=c.last_reviewed_at, created_at=c.created_at,
    )


@app.post(
    "/projects/{project_id}/sources/{source}/flashcards/generate",
    response_model=list[FlashcardOut],
)
async def generate_flashcards_for_source(project_id: str, source: str) -> list[FlashcardOut]:
    """Generate flashcards from an already-ingested source's full text.

    Additive only — re-running this for a source you've already generated
    cards for adds more candidates, it never touches or replaces existing
    cards (which may have real spaced-repetition progress). Remove a card
    you don't want via DELETE /flashcards/{id} instead.
    """
    await _require_project(project_id)
    chunks = await rag.retrieve_by_source(project_id, source, vstore)
    if not chunks:
        raise HTTPException(status_code=404, detail=f"No ingested content found for source {source!r}")
    text = "".join(c.text for c in sorted(chunks, key=lambda c: c.chunk_index))

    try:
        candidates = await generate_candidates(text, chat)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    created = await flashcard_store.save_generated(project_id, source, candidates)
    return [_flashcard_out(c) for c in created]


@app.get("/projects/{project_id}/flashcards", response_model=list[FlashcardOut])
async def list_flashcards(project_id: str) -> list[FlashcardOut]:
    """List all flashcards for a project, soonest-due first."""
    await _require_project(project_id)
    rows = await flashcard_store.list_by_project(project_id)
    return [_flashcard_out(c) for c in rows]


@app.post("/flashcards/{card_id}/review", response_model=FlashcardOut)
async def review_flashcard(card_id: str, req: FlashcardReviewRequest) -> FlashcardOut:
    """Record a review and reschedule the card's next due date via SM-2."""
    card = await flashcard_store.get(card_id)
    if not card:
        raise HTTPException(status_code=404, detail="Flashcard not found")
    fields = schedule_review(
        card.ease_factor, card.interval_days, card.repetitions, req.quality,
    )
    await flashcard_store.update_review(card_id, fields)
    updated = await flashcard_store.get(card_id)
    return _flashcard_out(updated)


@app.patch("/flashcards/{card_id}", response_model=FlashcardOut)
async def update_flashcard(card_id: str, req: FlashcardUpdateRequest) -> FlashcardOut:
    """Manually correct a generated card's front/back text."""
    card = await flashcard_store.get(card_id)
    if not card:
        raise HTTPException(status_code=404, detail="Flashcard not found")
    await flashcard_store.update_text(card_id, req.front, req.back)
    updated = await flashcard_store.get(card_id)
    return _flashcard_out(updated)


@app.delete("/flashcards/{card_id}")
async def delete_flashcard(card_id: str):
    card = await flashcard_store.get(card_id)
    if not card:
        raise HTTPException(status_code=404, detail="Flashcard not found")
    await flashcard_store.delete(card_id)
    return {"deleted": True}


@app.get("/projects/{project_id}/briefing", response_model=BriefingOut)
async def get_briefing(project_id: str) -> BriefingOut:
    """Return a concise status snapshot for the project: open actions, recent decisions, active risks, and an AI-generated summary."""
    await _require_project(project_id)

    b = await briefing.assemble_briefing(
        project_id=project_id,
        transcript_store=transcript_store,
        vector_store=vstore,
        chat_fn=chat,
    )

    return BriefingOut(
        summary=b.summary,
        open_actions=[
            BriefActionOut(
                id=a.id,
                text=a.text,
                owner=a.owner,
                due_date=a.due_date,
                status=a.status,
                source=a.source,
            )
            for a in b.open_actions
        ],
        recent_decisions=[
            BriefDecisionOut(
                id=d.id, text=d.text, source=d.source, created_at=d.created_at
            )
            for d in b.recent_decisions
        ],
        active_risks=[
            BriefRiskOut(id=r.id, text=r.text, source=r.source, created_at=r.created_at)
            for r in b.active_risks
        ],
        generated_at=b.generated_at,
    )


@app.get("/projects/{project_id}/standup", response_model=StandupOut)
async def get_standup(project_id: str) -> StandupOut:
    """Daily Yesterday/Today/Blockers standup for the project, scoped to the last 24h."""
    await _require_project(project_id)
    s = await standup.assemble_standup(
        project_id=project_id,
        transcript_store=transcript_store,
        chat_fn=chat,
    )
    return StandupOut(
        summary=s.summary,
        done=s.done,
        today=s.today,
        blockers=s.blockers,
        generated_at=s.generated_at,
    )


@app.get("/projects/{project_id}/sources", response_model=list[SourceOut])
async def list_sources(project_id: str) -> list[SourceOut]:
    """Return distinct ingested sources for a project with their chunk counts."""
    await _require_project(project_id)
    enabled_map = await document_state_store.get_enabled_map(project_id)
    summaries = await rag.list_sources(
        project_id=project_id, vstore=vstore, enabled_map=enabled_map
    )
    return [
        SourceOut(source=s.source, chunks=s.chunks, enabled=s.enabled)
        for s in summaries
    ]


@app.patch("/projects/{project_id}/sources/{source}")
async def set_source_enabled(
    project_id: str, source: str, req: SetSourceEnabledRequest
):
    """Toggle whether a document is included in RAG retrieval.

    Disabling a source keeps its chunks in Qdrant but excludes it from
    /chat retrieval — use DELETE to remove a document permanently instead.
    """
    await _require_project(project_id)
    await document_state_store.set_enabled(project_id, source, req.enabled)
    return {"source": source, "enabled": req.enabled}


@app.delete("/projects/{project_id}/sources/{source}")
async def delete_source(project_id: str, source: str):
    """Permanently delete one ingested document.

    Cascade:
      - Qdrant:  all chunks tagged with this project_id + source
      - SQLite:  any transcript-derived decisions/action_items/risks and any
                 generated flashcards for this source, and any stored
                 enabled/disabled state
    """
    await _require_project(project_id)
    await vstore.delete_by_source(settings.qdrant_docs_collection, project_id, source)
    await transcript_store.delete_by_source(project_id, source)
    await document_state_store.delete_by_source(project_id, source)
    await flashcard_store.delete_by_source(project_id, source)
    logger.info("Deleted source %r from project %s", source, project_id)
    return {"deleted": True}


@app.post("/chat", response_model=ChatResponse)
async def post_chat(req: ChatRequest) -> ChatResponse:
    """Answer one user message from the project's documents, this conversation
    and (if requested) web search, and save the turn.  The work happens in
    chat_pipeline.run_chat: retrieve → build_prompt → answer → save.
    """
    await _require_project(req.project_id)
    return _chat_response(await _run_chat(req))


@app.post("/chat/stream")
async def post_chat_stream(req: ChatRequest):
    """Same as /chat, but streams the steps as they happen, like
    /research/stream.  Step 0 is the search done before the model is asked.
    Closing the connection stops the turn, and then nothing of it is saved."""
    await _require_project(req.project_id)

    async def run(on_event: agent.OnEvent) -> dict:
        turn = await _run_chat(req, on_event)
        return {
            **_chat_response(turn).model_dump(),
            "stop_reason": turn.result.stop_reason,
            "total_tokens": turn.result.usage.total_tokens,
            "cost_usd": turn.result.cost_usd,
        }

    return _event_stream(run)


async def _run_chat(req: ChatRequest, on_event: agent.OnEvent | None = None) -> chat_pipeline.ChatTurn:
    return await chat_pipeline.run_chat(
        _chat_deps(),
        project_id=req.project_id,
        session_id=req.session_id,
        message=req.message,
        web_search=req.web_search,
        limits=agent.AgentLimits(
            max_steps=settings.chat_max_steps,
            max_tokens=settings.research_max_tokens,
            max_cost_usd=settings.research_max_cost_usd,
            input_price_per_million=settings.llm_input_price_per_million,
            output_price_per_million=settings.llm_output_price_per_million,
        ),
        on_event=on_event,
    )


def _chat_response(turn: chat_pipeline.ChatTurn) -> ChatResponse:
    return ChatResponse(
        reply=turn.reply,
        citations=[
            Citation(ref=c.ref, source=c.source, chunk_index=c.chunk_index, text=c.text)
            for c in turn.citations
        ],
    )


def _event_stream(run: Callable[[agent.OnEvent], Awaitable[dict]]) -> StreamingResponse:
    """Stream the events of run(on_event) as newline-delimited JSON, then what
    it returns as {"type": "done", ...}, or {"type": "error", "detail": ...}."""
    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def work() -> None:
        try:
            result = await run(queue.put)
            await queue.put({"type": "done", **result})
        except Exception as exc:  # the response has started, so report errors in-band
            logger.exception("event stream failed")
            await queue.put({"type": "error", "detail": str(getattr(exc, "detail", exc))})
        finally:
            await queue.put(None)

    async def lines():
        # The work runs as a separate task feeding the queue, so a slow
        # reader never blocks it.  If the client goes away (tab closed),
        # this generator is closed and the task is cancelled: no more LLM
        # calls are paid for an answer nobody will read.
        task = asyncio.create_task(work())
        try:
            while (event := await queue.get()) is not None:
                yield json.dumps(event) + "\n"
        finally:
            task.cancel()

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/research", response_model=ResearchResponse)
async def post_research(req: ResearchRequest) -> ResearchResponse:
    """Answer a question with the agent loop in agent.py: the model searches
    the project's documents (and the web, if allowed) as many times as it
    needs, within the step and budget limits, then answers.  For a question
    with many parts it can send out researchers, one per part.

    With a session_id it knows the last messages of that conversation, and the
    turn is saved to it.  Without one, it reads and saves nothing.
    """
    await _require_project(req.project_id)
    return _research_response(req, await _run_research(req))


@app.post("/research/stream")
async def post_research_stream(req: ResearchRequest):
    """Same as /research, but streams the agent's progress as it happens, as
    newline-delimited JSON (one event per line, like /models/pull):

      {"type": "step_start", "step": 1, "final": false}
      {"type": "action", "step": 1, "thought": "...", "tool": "search_documents", "args": {...}}
      {"type": "step_done", "step": {...}}
      ... more steps ...

    When a step splits the question up, the events of its researchers come
    before its step_done:

      {"type": "parts", "questions": ["...", "..."]}
      {"type": "step_start", ..., "part": 0}   any event above, "part" = which one
      {"type": "part_done", "part": 0, "error": null}

    The last line is

      {"type": "done", ...the same fields as the /research response...}

    or {"type": "error", "detail": "..."} as the last line if the run fails.
    The dashboard uses this to show the agent's thinking live.  Closing the
    connection stops the run: that is what its Stop button does.
    """
    await _require_project(req.project_id)

    async def run(on_event: agent.OnEvent) -> dict:
        return _research_response(req, await _run_research(req, on_event)).model_dump()

    return _event_stream(run)


async def _run_research(req: ResearchRequest, on_event: agent.OnEvent | None = None) -> agent.AgentResult:
    earlier = await store.history(req.project_id, req.session_id, limit=6) if req.session_id else []
    connected = await _connected_tools(_typed(req, earlier))
    tools, llm, limits = _research_setup(req, on_event, earlier, connected)
    start = agent.after_conversation(req.message, tools, limits.max_steps, earlier)
    result = await agent.run_agent(req.message, tools, llm, limits, on_event, start)
    await _save_research(req, result)
    return result


def _typed(req: ResearchRequest, earlier: Sequence[dict]) -> str:
    """What the user typed, which decides which URLs may be opened.  Never the
    earlier answers: a model wrote those."""
    return "\n".join([*(m["content"] for m in earlier if m["role"] == "user"), req.message])


def _research_setup(
    req: ResearchRequest, on_event: agent.OnEvent | None = None, earlier: Sequence[dict] = (),
    connected: Sequence[agent.Tool] = (),
):
    """(tools, llm, limits) for one /research request.  on_event is for the
    researchers it may send out; pass the same one to run_agent.  connected:
    the tools of outside sources."""
    max_steps = settings.research_max_steps
    if req.max_steps is not None:
        max_steps = min(req.max_steps, max_steps)
    limits = agent.AgentLimits(
        max_steps=max_steps,
        max_tokens=settings.research_max_tokens,
        max_total_tokens=settings.deep_research_max_tokens,
        max_cost_usd=settings.research_max_cost_usd,
        input_price_per_million=settings.llm_input_price_per_million,
        output_price_per_million=settings.llm_output_price_per_million,
    )
    tools = chat_pipeline.production_tools(
        _chat_deps(), req.project_id, web=req.web_search,
        question=_typed(req, earlier), page_chars=settings.research_page_chars,
    )
    tools = outbound.guard_web_search(
        [*tools, *connected], _typed(req, earlier), [m["content"] for m in earlier if m["role"] != "user"],
    )
    tools, llm = deep_research.research_tools(
        req.message, tools, chat_with_usage,
        deep_research.DeepLimits(
            max_questions=settings.deep_research_max_questions,
            max_rounds=settings.deep_research_max_rounds,
            max_tokens=settings.deep_research_max_tokens,
            max_cost_usd=settings.research_max_cost_usd,
            parallel=settings.llm_parallel,
            agent=_researcher_limits(),
        ),
        on_event,
    )
    return tools, llm, limits


async def _save_research(req: ResearchRequest, result: agent.AgentResult) -> None:
    """Save the turn like a chat turn.  A failure is only logged: the answer
    took minutes and money, so the user must still get it."""
    if not req.session_id or not result.answer.strip():
        return
    try:
        await asyncio.shield(chat_pipeline.save(
            _chat_deps(), req.project_id, req.session_id, req.message, None, result.answer, result.citations,
        ))
    except Exception:
        logger.exception("could not save the research turn")


def _researcher_limits() -> agent.AgentLimits:
    """The most one researcher may use, on /research and /research/deep."""
    return agent.AgentLimits(
        max_steps=settings.deep_research_max_steps,
        max_tokens=settings.research_max_tokens,
        input_price_per_million=settings.llm_input_price_per_million,
        output_price_per_million=settings.llm_output_price_per_million,
    )


def _research_response(req: ResearchRequest, result: agent.AgentResult) -> ResearchResponse:
    logger.info(
        "research[%s]: stop=%s steps=%d tokens=%d cost=%s",
        req.project_id, result.stop_reason, len(result.steps),
        result.usage.total_tokens, result.cost_usd,
    )
    return ResearchResponse(
        answer=result.answer,
        stop_reason=result.stop_reason,
        citations=[
            Citation(ref=c.ref, source=c.source, chunk_index=c.chunk_index, text=c.text)
            for c in result.citations
        ],
        steps=[ResearchStep(**agent.step_to_dict(s)) for s in result.steps],
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        total_tokens=result.usage.total_tokens,
        cost_usd=result.cost_usd,
    )


def _budget(requested: float | None, setting: float) -> float:
    """A request can lower a budget but not raise it.  A setting of 0 is no limit."""
    if requested is None:
        return setting
    return min(requested, setting) if setting else requested


@app.post("/research/deep", response_model=DeepResearchResponse)
async def post_deep_research(req: DeepResearchRequest) -> DeepResearchResponse:
    """Research a broad question and write a cited report (deep_research.py):
    plan, research the parts in parallel, check for gaps, write.

    Takes minutes rather than seconds, and answers only when it is done.
    Stateless: it reads no history and saves nothing.
    """
    await _require_project(req.project_id)

    researcher = _researcher_limits()
    if req.max_cost_usd is not None and not researcher.prices_known:
        # Ignoring it would mean spending without the limit the user asked for.
        raise HTTPException(
            400,
            "max_cost_usd needs LLM_INPUT_PRICE_PER_MILLION and LLM_OUTPUT_PRICE_PER_MILLION "
            "to be set.  Use max_tokens instead.",
        )
    limits = deep_research.DeepLimits(
        max_questions=settings.deep_research_max_questions,
        max_rounds=min(req.max_rounds or settings.deep_research_max_rounds, settings.deep_research_max_rounds),
        max_tokens=int(_budget(req.max_tokens, settings.deep_research_max_tokens)),
        max_cost_usd=_budget(req.max_cost_usd, settings.deep_research_max_cost_usd),
        parallel=settings.llm_parallel,
        evidence_chars=settings.deep_research_evidence_chars,
        agent=researcher,
    )
    # Built from the user's own message: it decides which URLs may be opened.
    tools = chat_pipeline.production_tools(
        _chat_deps(), req.project_id, web=req.web_search,
        question=req.message, page_chars=settings.research_page_chars,
    )
    tools = outbound.guard_web_search(tools, req.message)
    enabled_map = await document_state_store.get_enabled_map(req.project_id)
    sources = [
        s.source for s in await rag.list_sources(req.project_id, vstore, enabled_map=enabled_map) if s.enabled
    ]
    result = await deep_research.run_deep_research(req.message, tools, chat_with_usage, limits, sources)

    logger.info(
        "deep research[%s]: stop=%s findings=%d tokens=%d cost=%s",
        req.project_id, result.stop_reason, len(result.findings),
        result.usage.total_tokens, result.cost_usd,
    )
    return DeepResearchResponse(
        report=result.report,
        stop_reason=result.stop_reason,
        citations=[
            Citation(ref=c.ref, source=c.source, chunk_index=c.chunk_index, text=c.text)
            for c in result.citations
        ],
        findings=[
            DeepResearchFinding(
                question=f.question, why=f.why, round=f.round, answer=f.answer,
                error=f.error, steps=[ResearchStep(**agent.step_to_dict(s)) for s in f.steps],
            )
            for f in result.findings
        ],
        uncited=result.uncited,
        warnings=result.warnings,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        total_tokens=result.usage.total_tokens,
        cost_usd=result.cost_usd,
    )


def _chat_deps() -> chat_pipeline.ChatDeps:
    """Build the /chat pipeline's dependencies from this module's globals.

    Built per request (not once at import) so tests that patch main.embed,
    main.store, main.vstore, main.web_tools, main.chat_with_usage, etc. are seen.
    """
    return chat_pipeline.ChatDeps(
        store=store,
        vstore=vstore,
        embed=embed,
        retriever=rag.DenseRetriever(
            vstore=vstore,
            k=settings.rag_top_k,
            score_threshold=settings.rag_score_threshold,
        ),
        llm=chat_with_usage,
        web_search=web_tools.web_search,
        web_fetch=web_tools.web_fetch,
        document_state_store=document_state_store,
        memory_collection=settings.qdrant_collection,
        memory_k=settings.memory_search_k,
        memory_threshold=settings.memory_score_threshold,
        connected_tools=_connected_tools,
    )


@app.get("/projects/{project_id}/history", response_model=list[HistoryMessageOut])
async def get_history(
    project_id: str,
    session_id: str = Query("default", description="Which conversation within the project."),
    limit: int = Query(100, description="Max messages to return, oldest first."),
) -> list[HistoryMessageOut]:
    """Return persisted chat history for (project_id, session_id), oldest first.

    Lets the dashboard restore the conversation on page load instead of
    starting blank — messages are already durably stored in SQLite by
    /chat (store.append), this just exposes them for reading, along
    with the citations saved next to each assistant reply.
    """
    await _require_project(project_id)
    rows = await store.history_with_citations(project_id, session_id, limit=limit)
    return [HistoryMessageOut(**r) for r in rows]


@app.get("/source-check")
async def get_source_check() -> dict:
    """Whether the dashboard should offer "Check sources" (SOURCE_CHECK_MODEL is set)."""
    return {"enabled": bool(settings.source_check_model)}


@app.post("/projects/{project_id}/source-check", response_model=SourceCheckResponse)
async def post_source_check(project_id: str, req: SourceCheckRequest) -> SourceCheckResponse:
    """Check an answer's claims against the passages it was written from.

    The caller sends the answer and its citations as it got them: they hold
    the text the model read, so nothing is looked up, and nothing is saved.
    "Could not check" is a normal outcome (Ollama is off, the answer is too
    long), so it is a 200 with a reason, not an error.
    """
    await _require_project(project_id)
    if not settings.source_check_model:
        return SourceCheckResponse(checked=False, reason="Set SOURCE_CHECK_MODEL to check answers.")
    try:
        result = await source_check.check_answer(
            req.answer,
            [(c.source, c.text) for c in req.citations],
            [m.model_dump() for m in req.earlier],
            chat_with_usage,
        )
    except source_check.CheckFailed as exc:
        return SourceCheckResponse(checked=False, reason=str(exc))
    return SourceCheckResponse(
        checked=True, claims=[CheckedClaim(claim=c.claim, found=c.found) for c in result.claims],
    )


@app.get("/memory/search", response_model=list[MemoryHit])
async def memory_search(
    project_id: str = Query(..., description="Restrict search to this project."),
    q: str = Query(..., description="The text to search for in vector memory."),
    k: int = Query(5, ge=1, le=20, description="Number of results to return."),
) -> list[MemoryHit]:
    """Search conversation vector memory (within one project) for messages
    semantically similar to q.

    This is a debug / inspection endpoint — it lets you see what the agent
    would retrieve as context for a given query without making a full chat call.

    Example:
        GET /memory/search?project_id=<uuid>&q=what+is+my+name&k=3
    """
    await _require_project(project_id)

    vec = await embed(q)
    hits = await vstore.search(
        settings.qdrant_collection,
        project_id=project_id,
        vector=vec,
        k=k,
    )
    return [
        MemoryHit(
            score=h.score,
            role=h.role,
            content=h.content,
            session_id=h.session_id,
        )
        for h in hits
    ]
