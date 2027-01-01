# load all runtime configuration from environment variables.
#
# pydantic-settings reads each field from the matching env var (case-insensitive).
# If a field has no default and the env var is missing, the import FAILS immediately
# with a clear error message.  That "fail fast" behaviour is intentional: we would
# rather crash at startup than discover a missing key on the first real request.
#
# How to set values:
#   - export LLM_PROVIDER=ollama   (shell)
#   - add LLM_PROVIDER=ollama to a .env file next to this service
#   - pass -e LLM_PROVIDER=ollama to docker run / docker compose

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# This file lives at services/chat-agent/config.py.
# __file__ is the absolute path to this file, so .parent gives services/chat-agent/
# and .parent.parent.parent gives the repo root where the shared .env lives.
# We check both locations so the service works whether you launch uvicorn from
# the service directory, the repo root, or inside Docker (env vars only, no file).
_THIS_DIR = Path(__file__).parent
_REPO_ROOT = _THIS_DIR.parent.parent


class Settings(BaseSettings):
    # ── LLM provider ──────────────────────────────────────────────────────────
    # Which backend handles chat completions.  Set once at deploy time by the admin.
    # Options: "ollama" (local, default) | "openai_compatible" (any OpenAI-compatible API)
    # End users cannot override this — use the env var or .env file.
    llm_provider: str = "ollama"

    # Ollama chat model — separate from the embedding model.
    # Must be pulled first: `ollama pull llama3`
    ollama_chat_model: str = "llama3"
    # Tokens the model can read and write in one call.  Ollama's own default is
    # 4,096 on a graphics card under 24 GB, which a search or two fills.  More
    # takes more memory, and what doesn't fit on the card runs slowly on the CPU.
    # 0 = Ollama's default.
    ollama_num_ctx: int = 8192

    # OpenAI-compatible backend (GitHub Models, DeepSeek, OpenAI, etc.)
    # All three must be set when LLM_PROVIDER=openai_compatible.
    # OPENAI_PROVIDER_LABEL is just a human-readable name used in error messages.
    openai_base_url: str = ""
    openai_api_key: str = ""
    openai_model: str = ""
    openai_provider_label: str = "openai-compatible"

    # Most output tokens one completion may produce.  Reasoning models
    # (DeepSeek in thinking mode, OpenAI o-series, ...) count their hidden
    # reasoning against this cap too, so a small value can be spent entirely
    # on thinking and leave an empty reply.  The old hard-coded 1024 did
    # exactly that.  0 means "send no cap" and use the provider's own default.
    # Applies to LLM_PROVIDER=openai_compatible; Ollama is sent no cap.
    llm_max_tokens: int = 8192

    # Seconds to wait for one completion.  More output (and reasoning) takes
    # longer to generate, so raising llm_max_tokens without raising this just
    # turns an empty reply into a timeout.  Applies to both backends.
    llm_timeout_s: float = 120.0

    # The same cap for one reply of the agent loop (/chat and /research) on
    # Ollama, hidden thinking included.  A small local model sometimes never
    # stops: it writes until its context is full and the call times out.  A
    # reply that hits the cap is asked for once more, without thinking and with
    # twice the room.  0 = no cap.  Other Ollama calls (transcripts,
    # flashcards, the deep research report, ...) are never capped.
    ollama_agent_max_tokens: int = 2000

    # Prices in USD per million tokens, for the /research agent's dollar
    # budget and cost report.  0 = unknown (the default): cost is reported as
    # null and only the token budget applies.  Set them to your provider's
    # current list prices.
    llm_input_price_per_million: float = 0.0
    llm_output_price_per_million: float = 0.0

    # /chat uses the same loop on the project's documents only.  A question the
    # first search answers takes one LLM call; this is the most it may take.
    # The token and dollar budgets below apply to it too.
    chat_max_steps: int = 4

    # /research agent limits (see agent.py).  research_max_steps caps the LLM
    # calls per question; research_max_tokens is a token budget across all of
    # them (0 = off); research_max_cost_usd is a dollar budget, applied only
    # when the prices above are set (0 = off).  When the agent splits a question
    # between researchers, the DEEP_RESEARCH_* limits below apply to the run.
    research_max_steps: int = 12
    research_max_tokens: int = 120_000
    research_max_cost_usd: float = 0.0
    # How much of a web page the agent's read_page tool returns at a time, in
    # characters (12,000 is about 3,000 tokens).  It can ask for the next part.
    research_page_chars: int = 12_000

    # Splitting a question between researchers (see deep_research.py): the
    # /research agent does it when it decides to, /research/deep always.  The
    # token budget covers the whole run; 0 = off.  Each researcher has one part
    # of the question, so it gets fewer steps than the /research agent.
    deep_research_max_steps: int = 6
    deep_research_max_tokens: int = 300_000
    deep_research_max_cost_usd: float = 0.0  # /research/deep only
    deep_research_max_rounds: int = 2       # times a run may split; 1 = no follow-up
    deep_research_max_questions: int = 8    # researchers per round; 1 = /research never splits
    # LLM calls at the same time.  Ollama always gets one: it queues the rest,
    # and the time spent in its queue counts towards LLM_TIMEOUT_S.
    deep_research_parallel: int = 3
    # Passages given to the report writer, in characters (48,000 is about
    # 12,000 tokens).  Lower it for a model with a small context window.
    deep_research_evidence_chars: int = 48_000

    # Path to the SQLite database file.  In Docker this is usually a mounted volume
    # (e.g. /data/chat.db) so the data survives container restarts.
    sqlite_path: str = "chat.db"

    # Port the uvicorn server listens on.
    port: int = 8084

    # Ollama (local chat model only — see EMBEDDINGS_BASE_URL below for embeddings).
    # Ollama runs on the host machine (or in its own container).
    # Default port is 11434; override with OLLAMA_BASE_URL if running elsewhere.
    ollama_base_url: str = "http://localhost:11434"

    # "Check sources" under an answer (see source_check.py): the decision model,
    # served by Ollama, that checks the answer's claims against its sources,
    # e.g. "nimble:9b-q4_K_M".  Empty = the dashboard doesn't offer the check.
    source_check_model: str = ""
    # For the whole check.  The first one also loads the model (5 to 30 s).
    source_check_timeout_s: float = 60.0

    # Embeddings — served by the bundled Text Embeddings Inference (TEI) container
    # (see docker-compose.yml's "embeddings" service), not Ollama. The model it
    # serves (BAAI/bge-base-en-v1.5, 768-dim) is fixed by that service's
    # own MODEL_ID and is not user-configurable — changing it would invalidate
    # every existing embedded document and conversation. Default port 8082 for
    # native dev; the docker-compose network resolves "embeddings" by name.
    embeddings_base_url: str = "http://localhost:8082"

    # Qdrant (vector database)
    # Qdrant runs as a Docker service (see docker-compose.yml).
    # Inside Docker Compose, use the service name: http://qdrant:6333
    # When running uvicorn locally, use: http://localhost:6333
    qdrant_url: str = "http://localhost:6333"

    # Name of the Qdrant collection that stores conversation message vectors.
    qdrant_collection: str = "conversations"

    # Name of the Qdrant collection that stores document chunk vectors.
    # Kept separate from conversations so document search and memory search
    # never cross-contaminate each other's results.
    qdrant_docs_collection: str = "documents"

    # How many semantically similar past messages to retrieve per request.
    # These are injected into the prompt as extra context for the LLM.
    memory_search_k: int = 5

    # Minimum cosine similarity for a document chunk to be injected into the
    # prompt. Below ~0.5 the docstring in vectors.py calls a match "unrelated" —
    # use that as the default cutoff so off-topic queries don't drag in
    # irrelevant chunks (e.g. "what is your name" pulling in Welcome.md at score 0).
    rag_score_threshold: float = 0.5

    # How many document chunks to retrieve per /chat request (before the
    # duplicate-text filter).  More chunks = more context but a longer prompt.
    # This and the chunk size below gave the most right answers of the five
    # settings compared in evals/README.md ("Long documents").
    rag_top_k: int = 6

    # Ingest-time chunking: maximum characters per chunk, and how many
    # characters each chunk repeats from the end of the previous one so a
    # sentence split across a boundary stays findable.  Changing these only
    # affects documents ingested afterwards.  To re-chunk an old one, delete it
    # and ingest it again (its flashcards are deleted with it).
    # Much longer doesn't help: the embedding model reads 512 tokens (about
    # 2,000 characters of plain English, fewer of code) and ignores the rest.
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 100

    # Same idea for conversation memory hits.
    memory_score_threshold: float = 0.5

    # Web search engine (see web_tools.py): "searxng" (bundled, no API key),
    # "exa" or "brave".  Only this one is used; there is no fallback.
    # Editable in the dashboard under Settings > Web search.
    # The bundled SearXNG is at http://localhost:8085 from the host and at
    # http://searxng:8080 from inside Docker Compose.
    search_provider: str = "searxng"
    searxng_base_url: str = "http://localhost:8085"
    exa_api_key: str = ""
    brave_search_api_key: str = ""

    # Where outside services such as Notion send the browser back to after the
    # user approved (see connections.py): this service, as the browser reaches it.
    # Must be https unless it is localhost.
    public_base_url: str = "http://localhost:8090"

    @property
    def llm_parallel(self) -> int:
        """How many LLM calls one deep research run may have in flight."""
        return 1 if self.llm_provider == "ollama" else self.deep_research_parallel

    # Check the repo-root .env first, then a local .env next to this file.
    # pydantic-settings reads them left-to-right; later files override earlier ones.
    # Missing files are silently skipped — env vars set in the shell always win.
    model_config = SettingsConfigDict(
        env_file=[str(_REPO_ROOT / ".env"), str(_THIS_DIR / ".env")],
        extra="ignore",
    )


# Module-level singleton.  Import this object everywhere:
#   from config import settings
#   print(settings.llm_provider)
settings = Settings()
