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
from typing import Literal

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

    # Prices in USD per million tokens, for the /research agent's dollar
    # budget and cost report.  0 = unknown (the default): cost is reported as
    # null and only the token budget applies.  Set them to your provider's
    # current list prices.
    llm_input_price_per_million: float = 0.0
    llm_output_price_per_million: float = 0.0

    # /research agent limits (see agent.py).  research_max_steps caps the LLM
    # calls per question; research_max_tokens is a token budget across all of
    # them (0 = off); research_max_cost_usd is a dollar budget, applied only
    # when the prices above are set (0 = off).
    research_max_steps: int = 6
    research_max_tokens: int = 60_000
    research_max_cost_usd: float = 0.0

    # Path to the SQLite database file.  In Docker this is usually a mounted volume
    # (e.g. /data/chat.db) so the data survives container restarts.
    sqlite_path: str = "chat.db"

    # Port the uvicorn server listens on.
    port: int = 8084

    # Ollama (local chat model only — see EMBEDDINGS_BASE_URL below for embeddings).
    # Ollama runs on the host machine (or in its own container).
    # Default port is 11434; override with OLLAMA_BASE_URL if running elsewhere.
    ollama_base_url: str = "http://localhost:11434"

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

    # How document chunks are found: "dense" (embeddings only) or "hybrid"
    # (embeddings plus BM25 keyword search; see rag.HybridRetriever).
    # Switching needs no re-ingest: both read the same stored chunks.  Dense is
    # the default because hybrid only wins on exact identifiers (error codes,
    # versions); see "Hybrid search vs embeddings only" in evals/README.md.
    rag_retriever: Literal["dense", "hybrid"] = "dense"

    # How many document chunks to retrieve per /chat request (before the
    # duplicate-text filter).  More chunks = more context but a longer prompt.
    rag_top_k: int = 3

    # Ingest-time chunking: maximum characters per chunk, and how many
    # characters each chunk repeats from the end of the previous one so a
    # sentence split across a boundary stays findable.  Changing these only
    # affects documents ingested afterwards — re-ingest to re-chunk old ones.
    rag_chunk_size: int = 500
    rag_chunk_overlap: int = 50

    # Same idea for conversation memory hits.
    memory_score_threshold: float = 0.5

    # MCP server — internal tool gateway.
    # The mcp-server (services/mcp-server, port 8083) proxies web search and
    # other outbound tool calls; the chat-agent never talks to those vendor
    # APIs directly.  Inside Docker Compose the service name "mcp-server"
    # resolves to the container; override with MCP_BASE_URL.
    mcp_base_url: str = "http://localhost:8083"
    mcp_timeout_s: float = 30.0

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
