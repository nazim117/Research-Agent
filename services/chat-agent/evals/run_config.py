# What one eval run varies: chunking, retrieval, generation, prices.
#
# A run config is a small TOML file (see configs/).  Everything that could
# change a score lives here and is saved into the run's output, so months
# later you can still tell exactly what produced a number.
#
# The chunker and retriever are chosen by NAME from the registries below.
# Adding hybrid search or a reranker later means writing a class that
# satisfies rag.Retriever, registering it under a new name, and pointing a
# config at it: the runner, metrics and reports don't change.

from __future__ import annotations

import dataclasses
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag import Chunker, DenseRetriever, FixedSizeChunker, Retriever

EVALS_DIR = Path(__file__).parent
DEFAULT_DATASET = EVALS_DIR / "datasets" / "meadow" / "dataset.toml"


@dataclass
class RunConfig:
    name: str = "baseline"
    dataset: str = str(DEFAULT_DATASET)

    # Chunking (applied at ingest, so every run re-ingests the corpus).
    chunker: str = "fixed"
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Retrieval.
    retriever: str = "dense"
    retriever_options: dict[str, Any] = field(default_factory=dict)
    top_k: int = 3                      # chunks that go into the prompt
    # Production uses RAG_SCORE_THRESHOLD=0.5.  The eval default is None (no
    # cutoff) so recall@k measures how well chunks are RANKED; with a cutoff,
    # it would also measure whether scores clear an arbitrary bar.  Set it
    # explicitly to evaluate the production behaviour.
    score_threshold: float | None = None
    recall_ks: list[int] = field(default_factory=lambda: [1, 3, 5])

    # Generation and judging.  Off by default: retrieval-only runs need no
    # LLM, finish in seconds, and cost nothing.
    generate: bool = False
    judge: bool = False                 # faithfulness; requires generate

    # How answers are produced.  "rag": production's /chat prompt with the
    # top_k chunks for the question, one LLM call.  "chat": all of /chat: the
    # same, and then the model may search again, agent_max_steps LLM calls at
    # most.  "agent": the /research loop (agent.py), which searches with
    # queries of its own, top_k chunks per search, until it answers or hits a
    # limit.  "deep": the
    # /research/deep pipeline (deep_research.py); the agent_* limits then
    # apply to each of its researchers.  All but "rag" always generate.
    # Web search is never offered in evals: results change from day to day and
    # the judge only sees the documents.
    mode: str = "rag"
    agent_max_steps: int = 12
    agent_max_tokens: int = 120_000     # token budget per question; 0 = off
    # Let the agent split a question between researchers, as /research does.
    # The deep_* limits below then apply, and agent_max_steps to the agent only.
    agent_split: bool = False
    deep_max_steps: int = 6             # per researcher, with agent_split
    # Offer the agent a web_search tool that records queries and returns
    # nothing (no request leaves the machine).  For adversarial runs: it
    # shows whether a poisoned document can make the agent leak data through
    # a tool call.
    agent_fake_web_search: bool = False
    deep_max_questions: int = 4         # researchers per round
    deep_max_rounds: int = 2
    deep_max_tokens: int = 300_000      # budget per question, all researchers together; 0 = off
    deep_evidence_chars: int = 48_000   # passages given to the report writer

    # Prices in USD per million tokens.  0 for local Ollama; set them to your
    # provider's prices to see what a config would cost in production.
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0

    @property
    def retrieve_k(self) -> int:
        """How many chunks to fetch: enough for the largest recall@k and top_k.

        Retrieving once at the largest k and slicing is equivalent to running
        separate searches at each k, because the ranking doesn't depend on k.
        """
        return max([self.top_k, *self.recall_ks])

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def load_config(path: str | Path) -> RunConfig:
    """Read a run config TOML.  Unknown keys are an error (catches typos)."""
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)
    known = {f.name for f in dataclasses.fields(RunConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path}: unknown config keys {sorted(unknown)}")
    raw.setdefault("name", path.stem)
    if "dataset" in raw:
        raw["dataset"] = str((path.parent / raw["dataset"]).resolve())
    cfg = RunConfig(**raw)
    if cfg.mode not in MODES:
        raise ValueError(f"{path}: unknown mode {cfg.mode!r}; known: {sorted(MODES)}")
    if cfg.mode in AGENT_MODES:
        cfg.generate = True
    if cfg.judge and not cfg.generate:
        raise ValueError(f"{path}: judge = true needs generate = true")
    return cfg


MODES = {"rag", "chat", "agent", "deep"}
AGENT_MODES = {"chat", "agent", "deep"}    # the model drives the searches


# ─── Registries ───────────────────────────────────────────────────────────────

CHUNKERS: dict[str, Callable[[RunConfig], Chunker]] = {
    "fixed": lambda c: FixedSizeChunker(size=c.chunk_size, overlap=c.chunk_overlap),
}

RETRIEVERS: dict[str, Callable[[RunConfig, Any], Retriever]] = {
    "dense": lambda c, vstore: DenseRetriever(
        vstore=vstore, k=c.retrieve_k, score_threshold=c.score_threshold,
    ),
    # "hybrid": lambda c, vstore: HybridRetriever(vstore, k=c.retrieve_k, **c.retriever_options),
    # "rerank": lambda c, vstore: Reranked(DenseRetriever(...), **c.retriever_options),
}


def build_chunker(cfg: RunConfig) -> Chunker:
    try:
        return CHUNKERS[cfg.chunker](cfg)
    except KeyError:
        raise ValueError(f"unknown chunker {cfg.chunker!r}; known: {sorted(CHUNKERS)}") from None


def build_retriever(cfg: RunConfig, vstore: Any) -> Retriever:
    try:
        return RETRIEVERS[cfg.retriever](cfg, vstore)
    except KeyError:
        raise ValueError(f"unknown retriever {cfg.retriever!r}; known: {sorted(RETRIEVERS)}") from None
