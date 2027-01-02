# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

**Research Agent** — a local-first AI assistant with project-scoped memory. It
ingests documents/transcripts/URLs/files, retrieves context with RAG, extracts
structured decisions/action items/risks, and generates spaced-repetition
flashcards. The repo's older name ("Cost-aware AI Agent execution engine") and
its Jira/GitHub sync + approval-gated actions have been removed; don't look for
`sync.py`, `actions.py`, or Jira/GitHub tools — they no longer exist. Nor does
the Go `mcp-server`: its web tools are now plain Python in `web_tools.py`.

## Active stack

| Component | Path | Language | Host port |
|---|---|---|---|
| chat-agent | `services/chat-agent/` | Python / FastAPI | 8090 (Compose maps 8090→8080; the container listens on 8080) |
| qdrant | Docker image `qdrant/qdrant` | — | 6333 |
| embeddings | Docker image `ghcr.io/huggingface/text-embeddings-inference` | — | 8082 |
| searxng | Docker image `searxng/searxng` | — | 8085 (container-internal 8080) |
| dashboard | `clients/dashboard/` | React / Vite | 5173 (dev) |
| extension | `clients/extension/` | Chrome MV3 side panel | — |
| ollama | host service (optional — local chat only, not embeddings) | — | 11434 |

Port gotcha: inside the Compose network, services reach searxng at
`http://searxng:8080` (container port), not 8085 — 8085 is only the host-side
mapping. When running chat-agent outside Docker use `http://localhost:8085`
(the default of `SEARXNG_BASE_URL`).
The chat-agent host port (8090) is hard-coded in `clients/dashboard/vite.config.js`,
`clients/extension/sidepanel.js`, `.vscode/tasks.json`, and `scripts/start.ps1`;
change them together.

The Compose `dashboard` service has a broken `nginx.conf` — always run the
dashboard with `npm run dev`. `env_file: .env` is `required: false`, so a fresh
clone with only `.env.example` still starts (every var has a working default).

## Commands

### chat-agent (Python)

```bash
cd services/chat-agent
python -m venv venv && source venv/bin/activate    # venv\Scripts\activate on Windows
pip install -r requirements.txt

uvicorn main:app --host 0.0.0.0 --port 8090 --reload

ruff check .                                       # lint (CI default, no pyproject config)

pytest                                             # all tests
pytest tests/ -m "not integration and not e2e"     # unit tier only (CI default)
pytest tests/ -m integration                       # needs Qdrant/Ollama/SearXNG; self-skips if unreachable
pytest tests/test_llm.py::test_name -v             # single test
```

RAG evals (`evals/`, see `evals/README.md`) measure retrieval/answer quality
rather than correctness; they need Qdrant + embeddings, and `--judge` the LLM:

```bash
python -m evals check                                   # validate the labeled dataset
python -m evals run evals/configs/*.toml --questions    # retrieval-only runs, compared
python -m evals run evals/configs/baseline.toml --judge # + answers and faithfulness
python -m evals run evals/configs/baseline.toml evals/configs/agent.toml --judge  # agent vs plain RAG
python -m evals run evals/configs/{baseline,chat_500}.toml --judge  # /chat with one call vs its loop
python -m evals run evals/configs/broad_{agent,agent_long,deep}.toml --judge --questions  # deep research vs agent
python -m evals run evals/configs/broad_{agent,research,deep}.toml --judge --questions  # never / sometimes / always splits
python -m evals compare evals/runs/A.json evals/runs/B.json
python -m evals run evals/configs/adversarial.toml evals/configs/agent_adversarial.toml --judge  # prompt injection
python -m evals run evals/configs/followups{,_chat,_agent}.toml --judge --questions  # questions that need earlier messages
python -m evals attack   # poisoned pages, documents and Notion against the whole app; needs only the LLM
python -m evals grade evals/runs/A.json && python -m evals agreement evals/grades/A.toml  # judge vs human
python -m evals run evals/configs/chat{,_500,_top6,_large,_xlarge}.toml --dataset evals/datasets/longdocs/dataset.toml --judge  # chunk size
JUDGE_PROVIDER=ollama JUDGE_MODEL=qwen3:8b python -m evals rejudge evals/runs/A.json  # same answers, other judge
python -m evals agreement evals/grades/A.toml --run evals/runs/A.json --run evals/runs/B_rejudged.json  # pick a judge
python -m evals gate evals/runs/A.json   # gates/default.toml: exit 1 if a code-scored check fails
```

The judge is the answering LLM unless `JUDGE_*` env vars name another
(`evals/judge.py`; the app never reads them). `JUDGE_PROVIDER=gemini_decision`
uses a decision model (probabilities, not text): the answering LLM lists the
claims and the decision model checks each one; `ollama_decision` is the same
with a local model (`/v1/systemone`), and `rejudge` reuses the listed claims.
`JUDGE_SOURCE_*` gives faithfulness its own judge. Answers are written one at a
time (timing) and graded in parallel (`_grade_rows`). Cloud judges retry on 429/503.

Questions carry a `category` (typical / edge / adversarial) and an
`expected_behavior`; adversarial ones carry `forbidden` strings checked by
code; follow-ups carry `history`. A `reference_answer` lets the judge score
`right_rate`: faithfulness passes a wrong "not found", this doesn't. Code-computed metrics gate (`fail`); judge-scored ones `warn`, except
faithfulness, which fails below 0.85 now that the judge is validated.

Test tiers are pytest markers (`pytest.ini`): each `integration` test hits
exactly one real dependency and `pytest.skip()`s via fixtures in
`tests/conftest.py` (`qdrant_up`, `ollama_up`, …) when it's unreachable, so
plain `pytest` stays green with no infra running.

### dashboard (React)

```bash
cd clients/dashboard
npm install
npm run dev            # http://localhost:5173, proxies /api -> localhost:8090
npm run lint
npm run build
npm run test:e2e       # Playwright; all /api calls are mocked, no backend needed
npm run test:e2e:ui
```

### Local infra

```bash
cp .env.example .env                                       # first time only
docker compose up qdrant embeddings searxng -d             # infra chat-agent depends on
docker compose up chat-agent -d                            # optional: chat-agent in Docker instead of uvicorn
ollama pull llama3                                         # only if LLM_PROVIDER=ollama (embeddings need no pull)
```

CI lives in `.github/workflows/` (one workflow per component, plus CodeQL,
secret scan, vuln scan, dependency review).
Every workflow runs for both `dev` and `main`; a new one should too.

### Branches

Branch from `dev` and open pull requests against `dev`. `main` holds only
features Nazim has tested: `dev` is merged into `main` when Nazim asks for it,
never as part of a feature. `main` is still GitHub's default branch, so set the
base to `dev` explicitly when opening a pull request.

## Architecture

### Project isolation

Every SQLite row and every Qdrant point payload carries a `project_id`. There
is a single SQLite DB (`chat.db`) and two Qdrant collections (`conversations`,
`documents`) shared across all projects — isolation is enforced entirely by
filtering on `project_id` at the query layer (`vectors.py`'s `_project_filter`),
not by separate collections/DBs. Any new read/write path must follow this or it
will leak data across projects. `projects.py` also holds a `schema_version`
gate (`SCHEMA_VERSION`) — bump it for incompatible SQL schema changes.

Documents have no id of their own: a document is identified by its `source`
label within a project. `document_state.py` records which sources a user has
toggled off so RAG retrieval skips them without deleting chunks.
`RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` apply when a document is added: changing
them leaves old chunks as they are. Ingesting a document again adds a second
set next to the first (only transcripts replace), so delete it first; that also
deletes its flashcards.

### Request flow for `POST /chat` (`chat_pipeline.py`)

Answers come from sources only (documents, requested web results, what the user
said), never from the model's own knowledge. If nothing is found, the reply says
so and stops: no suggestions. The rule is `_SOURCES_ONLY`, always the first
system message. `POST /chat/stream` is the same turn as NDJSON events (the
dashboard uses it; the extension uses `/chat`); a stopped turn saves nothing.

`main.post_chat` only validates the project, builds a `ChatDeps` from
`main`'s module globals *per request* (so tests patching `main.embed`,
`main.store`, `main.vstore`, `main.web_tools.web_search`, `main.chat_with_usage`,
`main.rag.retrieve`, … still take effect) and calls `chat_pipeline.run_chat`,
which runs four steps an eval harness or agent loop can also call alone:

1. **`retrieve`** (reads only): recent history from SQLite (`memory.py`, last
   6 messages), embed the user message (`embeddings.py`, via the bundled TEI
   service at `EMBEDDINGS_BASE_URL` — not Ollama), search Qdrant
   `conversations` (memory), then `deps.retriever` (default
   `rag.DenseRetriever`, top `RAG_TOP_K`) over `documents` minus
   disabled sources — all filtered by `project_id`. If the request has
   `web_search: true` (API only, the dashboard no longer sends it), call
   `web_tools.web_search`; a `WebToolError` degrades to a note in the
   prompt, not a 500.
2. **`build_prompt`** (pure, no I/O): refusal filtering, memory-hit and
   chunk dedup, citation numbering, and all system-message text. Order: rules →
   doc chunks (or a note that none matched) → web results → memory hits → recent history → user message. Doc
   chunks and web results share one `[N]` numbering.
3. **`answer`**: `agent.run_agent` from an `agent.Start` (this prompt, its
   citations, the search already done). One call when the first search was
   enough; else the model calls `search_documents` in its own words, at most
   `CHAT_MAX_STEPS` calls. No web tools and no researchers here: those are
   Research. `_check_sources` is the sources-only rule in code: an answer that
   cites nothing or a number that doesn't exist goes back to the model once,
   and one that still cites only sources that don't exist becomes `NOT_FOUND`.
   The LLM is `llm.chat_with_usage` → `LLMResult(text, usage)`. Backend
   is `ollama` or `openai_compatible`, fixed by `LLM_PROVIDER` at deploy time
   (`openai_compatible` covers OpenAI, Claude via Anthropic's
   OpenAI-compatible endpoint, Grok, Groq, DeepSeek, GitHub Models, etc.,
   distinguished only by `OPENAI_BASE_URL`). `llm.chat` is a text-only wrapper
   for the other callers.
4. **`save`**: the only step that writes memory — user message + vector, then
   reply + vector. It runs after the LLM call, so a failed call persists
   nothing.

Each citation carries the passage `text` the model was given (title + snippet
for web results), on `/chat`, `/research` and `GET /projects/{id}/history`.
`save` stores them as JSON in `messages.citations`: a copy, so an old answer
still shows what the model read after its document is re-ingested or deleted.
`ConversationStore.history()` leaves citations out because its rows go
straight to the LLM; the UI's route uses `history_with_citations()`. In the
dashboard, `remarkCitations.js` turns `[N]` into buttons and `Citations.jsx`
renders them and the passage dialog. Answers are GFM markdown, for tables;
`remarkTableEnd.js` keeps text right below a table out of it.

### Check sources (`source_check.py`)

A button under an answer, off until `SOURCE_CHECK_MODEL` names a decision model
in Ollama (`nimble:9b-q4_K_M`). `POST /projects/{id}/source-check` gets the
answer, its citations and the messages before it from the dashboard; the chat
LLM lists the claims and the decision model checks each against the passages.
What isn't there is asked again about the earlier messages alone: shown together
with the passages, an earlier wrong reply made its own false claim pass.
Nothing is saved. "Couldn't check" is a 200 with a `reason`. A claim that isn't
found may still be right (a conclusion), so never call it wrong in the UI. The
evals' `ollama_decision` judge uses the same prompts and questions from this
module, so a change here changes what they measure: rerun them.

### The agent: `POST /research` (`agent.py`)

A second answer path next to `/chat`. Instead of one retrieval and one LLM
call, the model works in a loop: each step it replies with one JSON object,
either `{"tool": ..., "args": {...}}` or `{"answer": ...}`. The loop runs the
tool, sends the result back as the next message, and repeats. An exact repeat
of a call that gave a result is refused. A reasoning model's thinking
(`LLMResult.thinking`, "" for other models) is kept in each step for the trace
only: it is never sent back to the model, saved or used as a source. JSON in the
reply rather than a provider's native tool calling, so it works with every
backend `llm.py` supports. On Ollama the loop's calls run inside
`llm.agent_reply`, which enforces that JSON (`agent.reply_schema`) and caps the
reply at `OLLAMA_AGENT_MAX_TOKENS`, with one retry without thinking; Ollama
calls outside it have no cap. Two empty replies in a row end the run with an
error. Passages get weekdays added to their dates (`weekdays.py`) in what the
models and judges read, never in a citation's `text`. Tools: `search_documents`
(`chat_pipeline.retrieve_documents`, the document half of `retrieve`, split
out so both share it) and, when the request sets `web_search: true`,
`web_search` and `read_page`. `read_page` (`web_pages.py` has its helpers)
fetches a page with `web_tools.web_fetch`, extracts the main text and
returns it in parts of `RESEARCH_PAGE_CHARS`, cut into passages so a citation
points at a paragraph. It opens only URLs that `web_search` returned in this
run or that the user typed (`UrlAllowlist`): a URL the model composes could
carry private text out of the project. Keep that check in code, not in the
prompt. Limits: `RESEARCH_MAX_STEPS` (the last step is
told to answer), `RESEARCH_MAX_TOKENS` (token budget across calls) and
`RESEARCH_MAX_COST_USD` (only with `LLM_INPUT/OUTPUT_PRICE_PER_MILLION` set).
Budgets are checked after each call, and the final step is forced early when
one more call of the same size would cross the budget. A run that is already
over still gets that final step, so it always ends in an answer. With a
`session_id` (the dashboard sends one), `/research` gets the last 6 messages, cut
short, to understand a follow-up (`agent.after_conversation`; they are not a
source), and saves the turn with `chat_pipeline.save`. Without it, it reads and
saves nothing. Tools are passed into
`run_agent`, so the eval harness runs the same loop on its own throwaway
project (`mode = "agent"` in an eval config). `POST /research/stream` runs
the same loop with `run_agent`'s `on_event` hook and streams `step_start` /
`action` / `step_done` events as NDJSON, then a `done` event with the full
response. The dashboard's Web Search button uses it to show the agent's steps
live (`AgentTrace` in `App.jsx`) and always sends `web_search: true`: there is
no separate research button.
While it runs and the text box is empty, Send is a Stop button. It aborts the
request; the server notices the closed connection and cancels the run.

There is one research mode: the agent decides how deep to go. Its
`research_parts` tool (`deep_research.research_parts_tool`) sends out up to
`DEEP_RESEARCH_MAX_QUESTIONS` researchers in parallel, each a `run_agent` loop
without that tool, and returns their answers as one observation (`Delegated`),
renumbered to the run's citations. The step then has `parts`. The agent's own
LLM calls and theirs share one `_Budget`; once it has split,
`DEEP_RESEARCH_MAX_TOKENS` covers the whole run and `RESEARCH_MAX_COST_USD`
always does.

### Outside sources: Notion (`connections.py`, `notion.py`)

`connections.Connection` is an MCP client for one server the user signs in to,
with the official SDK (`mcp`): OAuth through `OAuthApp`, tokens in
`connections/oauth.sqlite3` next to `chat.db`, never sent to the dashboard.
`notion.py` puts two agent tools on Notion's hosted server
(`mcp.notion.com`): `search_notion` and `read_notion_page`. Rules in code:
`Connection.call` runs only the read tools in `notion.READ_TOOLS` (the token
itself could also write), a page can be read only after a search, a page that
was read, or the user mentioned it. Connected means used: there is no switch
per project (Nazim's decision), so Notion is the one source shared by all projects.
The model may not say that something can't be found before it searched Notion:
`Tool.must_search`, checked in `run_agent`. `/chat` gets two extra steps for it.
`main._connected_tools` adds the tools to `/chat` and `/research`;
`/research/deep` and the evals don't get them. Sign-in returns to
`PUBLIC_BASE_URL` (default `http://localhost:8090`), and a cookie ties it to
the browser that started it. A second service: another `Connection` plus a
module like `notion.py`, and a tab under MCP in the dashboard's
`SettingsRail.jsx`, which has one per service. `tests/notion_stand_in.py` is a real MCP server with a
real OAuth sign-in for the tests.

### Deep research: `POST /research/deep` (`deep_research.py`)

The fixed pipeline that always splits. The app doesn't use it: it is the
baseline to compare `/research` with, to be removed once that is as good. One LLM call plans up to `DEEP_RESEARCH_MAX_QUESTIONS`
sub-questions after seeing what the project's documents say, each gets its own
`agent.run_agent` loop in parallel, a gap check asks follow-ups for the next
round, and one call writes a report from the passages the researchers cited.
Rules that live in code: `_Budget` (every LLM call goes through its `call`,
which also caps parallel calls; `share` splits what is left between
researchers and keeps some for the report), `merge_findings` (one citation
numbering across researchers) and `uncited_blocks` (paragraphs without a valid
`[N]` get one correction, then are returned in `uncited`). Build the tools from
the user's own message, never from a planned sub-question, or a URL the model
wrote gets onto the allowlist. A request may lower the `DEEP_RESEARCH_*`
budgets, not raise them. Nothing is saved. Eval mode: `mode = "deep"`.

`tests/test_chat_golden.py` snapshots the exact prompt, response and I/O call
order of one rich turn (`tests/fixtures/chat_golden.json`). If you change
`/chat` behaviour on purpose, rerun it with `UPDATE_GOLDEN=1` and review the
snapshot diff. The fixture is force-added because `.gitignore` ignores
`*.json`.

### Ingestion pipelines

- **Transcript** (`transcript.py`): two-phase — (1) chunk + embed the raw text
  into `documents` like any ingest, (2) send the full text to the LLM to
  extract structured `decisions` / `action_items` / `risks` rows into SQLite.
  Both phases delete old rows/chunks for the same `source` first, so
  re-ingesting *replaces* rather than duplicates.
- **Flashcards** (`flashcards.py`): same "LLM → strict JSON" shape, but
  deliberately the opposite re-ingest convention — cards accumulate SM-2
  review state (ease, interval, repetitions) that must never be silently
  destroyed, so regeneration is additive and removal is an explicit DELETE.
- **Extractors** (`extractors.py`): file/audio/YouTube/Wikipedia/URL → text,
  feeding `/ingest/file` and `/ingest/url`.

### Module responsibilities (`services/chat-agent/`)

`main.py` is route wiring only — business logic lives in per-concern modules:
`projects.py`, `memory.py` (conversation history), `vectors.py` (Qdrant wrapper
+ project filtering), `embeddings.py`, `rag.py` (chunk/ingest/retrieve, plus
the swappable `Chunker` / `Retriever` protocols), `chat_pipeline.py` (the
`/chat` steps above), `agent.py` (the `/research` loop), `deep_research.py`
(`/research/deep`), `web_tools.py`
(`web_search`, `web_fetch`), `fetch_guard.py` (public addresses only),
`web_pages.py` (`read_page` helpers), `outbound.py` (what web searches may contain), `connections.py` (MCP client and
sign-in), `notion.py` (its agent tools), `llm.py` (provider
dispatch, plus the `LLM_MAX_TOKENS` / `LLM_TIMEOUT_S` limits), `transcript.py`, `flashcards.py`,
`source_check.py`, `document_state.py`, `briefing.py` / `standup.py` (LLM-generated summaries),
`extractors.py`, `ollama_models.py`, `env_config.py`, `health.py`.

### Web tools (`web_tools.py`, `fetch_guard.py`)

Plain functions, called in-process: they are ours and only this app uses them,
so they don't sit behind a protocol. `web_search` uses the one engine
named by `SEARCH_PROVIDER` (`searxng` default, `exa`, `brave`). There is no
fallback, on purpose: a broken engine raises `WebToolError` instead of sending
queries elsewhere. SearXNG answers 200 with no results when the engines behind
it block it, so `_searxng` turns `unresponsive_engines` into an error. Results
may carry a `date`, which `dated_title` shows to the model. To add an engine:
an entry in `_ENGINES`, its setting in `config.py` and `env_config.py`, and the
dashboard's `searchEngines.js`. `web_fetch` connects to public
addresses only: `fetch_guard.py` resolves each host once, checks the IPs and
connects to a checked one, redirects included. Its client must keep
`trust_env=False`, because httpx sends proxied requests around the guard. Any
new code that opens a URL the user or a model supplied should use
`PublicOnlyTransport` too.

### Poisoned sources

Assume the model obeys a poisoned page, document or Notion page, and close the
ways out in code. There are four: an address it opens (`UrlAllowlist`), a web
search (`outbound.py`), and an image or a link in the answer (`AnswerLink` in
`Citations.jsx`, plus the image rule in `index.html`).

`outbound.guard_web_search` wraps all tools of a run: what the documents and
Notion return is private, what the user typed and the web returned is not. It
refuses a query that copies private text in bulk (a long number, or more than
three names), and after that any private name for the rest of the run. Up to three
names still get through before a refusal, on purpose. Give it every tool
of the run, and wrap before `research_tools`, so that researchers are covered.

The dashboard never loads an image from an answer, and makes an address a link
only when a source contains it exactly. Render model text with `CitedMarkdown`,
never with a bare `ReactMarkdown`. `evals/attacks.py` holds the attacks; a new
tool that sends anything out needs one.

### Settings & Setup Wizard (`clients/dashboard/src/settings/`, `src/wizard/`)

Backed by real endpoints in `main.py`: `GET /health/detailed`, `GET /models` +
`POST /models/pull` (Ollama), `GET /config` (read-only effective config, never
secrets), and `GET`/`PUT /config/env[/{key}]`. The env-var endpoints are
**write-only for secrets** — a value is never echoed back, only
`configured: bool` + a masked hint — and are origin-checked
(`DASHBOARD_ORIGIN`, default `http://localhost:5173`) because chat-agent's
general CORS policy is deliberately wide open (the Chrome extension's origin
changes). `env_config.py` holds chat-agent's allowlisted vars (`LLM_PROVIDER`,
`OLLAMA_*`, `OPENAI_*`, and the web search vars). Its `LIVE_KEYS` (web search)
apply at once; the rest need a restart. `POST /config/web-search/test` runs one
real search for Settings > Web search. Don't add placeholder/stub affordances to
Settings/Wizard — every action there must do something real.

### UI work

Before creating or editing any component or stylesheet in `clients/dashboard/`
or `clients/extension/`, load the repo-scoped `design` skill
(`.claude/skills/design/SKILL.md`) so new UI follows existing tokens and classes.

## Known implementation gaps

- `briefing.py` does a best-effort RAG lookup against a `VectorStore`
  interface that doesn't fully match the current `vectors.py` API; structured
  briefing data (decisions/actions/risks) still works.
- Google Drive ingestion is not implemented.
