# Keyword scoring (bm25.py), rank fusion and rag.HybridRetriever, on fakes.

import pytest

import bm25
import rag
from config import Settings, settings
from rag import Chunk, DenseRetriever, HybridRetriever, fuse_rankings


def chunk(name: str, score: float = 0.0) -> Chunk:
    return Chunk(score=score, source=name, chunk_index=0, text=f"text of {name}")


# ─── tokenize ────────────────────────────────────────────────────────────────

def test_joined_words_yield_parts_and_whole():
    assert bm25.tokenize("ERR_4032") == ["err", "4032", "err_4032"]


def test_stopwords_possessives_and_plurals_are_normalised():
    assert bm25.tokenize("What are Priya's transactions?") == ["priya", "transaction"]


def test_sentence_punctuation_is_not_part_of_a_word():
    assert bm25.tokenize("Ship 1.4. Then rest.") == ["ship", "1", "4", "1.4", "rest"]


def test_non_english_text_is_tokenized():
    assert bm25.tokenize("Решение за базата") == ["решение", "за", "базата"]


# ─── rank ────────────────────────────────────────────────────────────────────

def test_exact_identifier_beats_lookalikes():
    texts = ["ERR_4023 means the disk is full", "ERR_4032 means the log is locked", "Other text"]
    assert bm25.rank("What is ERR_4032?", texts)[0].index == 1


def test_rare_word_outweighs_common_word():
    texts = ["server notes", "server setup", "server zebra", "zebra facts"] + ["server log"] * 5
    ranked = [m.index for m in bm25.rank("server zebra", texts)]
    assert ranked[:2] == [2, 3]


def test_coverage_is_the_share_of_the_query_found():
    full, partial = bm25.rank("alpha beta", ["alpha beta", "alpha only", "none"])
    assert full.coverage == pytest.approx(1.0)
    assert 0 < partial.coverage < 1


@pytest.mark.parametrize(("query", "texts"), [
    ("what is it", ["what is it"]),   # nothing but stopwords
    ("alpha", []),
    ("alpha", ["", "beta"]),
])
def test_no_match_gives_no_results(query, texts):
    assert bm25.rank(query, texts) == []


# ─── fuse_rankings ───────────────────────────────────────────────────────────

def test_found_by_both_beats_first_in_one():
    fused = fuse_rankings([[chunk("a"), chunk("both")], [chunk("b"), chunk("both")]], k=3)
    assert [c.source for c in fused] == ["both", "a", "b"]
    assert fused[0].score == pytest.approx(2 / (rag.RRF_K + 2))


def test_duplicate_chunk_in_one_list_counts_once():
    fused = fuse_rankings([[chunk("a"), chunk("a"), chunk("b")]], k=5)
    assert [(c.source, c.score) for c in fused] == [
        ("a", 1 / (rag.RRF_K + 1)), ("b", 1 / (rag.RRF_K + 2)),
    ]


def test_fusion_keeps_only_k():
    assert len(fuse_rankings([[chunk("a"), chunk("b"), chunk("c")]], k=2)) == 2


# ─── HybridRetriever ─────────────────────────────────────────────────────────

class FakeVectorStore:
    """Holds payloads per project and applies the filters it is given."""

    def __init__(self, projects: dict[str, list[dict]]):
        self.projects = projects

    async def scroll_payloads(self, collection, project_id, exclude_sources=None):
        assert collection == settings.qdrant_docs_collection
        return [p for p in self.projects.get(project_id, [])
                if p["source"] not in (exclude_sources or [])]


def payload(source: str, text: str) -> dict:
    return {"source": source, "chunk_index": 0, "text": text}


STORE = FakeVectorStore({
    "p": [
        payload("codes.md", "ERR_4032 means the log is locked"),
        payload("old.md", "ERR_4032 used to mean something else"),
        payload("lunch.md", "The team eats lunch at noon"),
    ],
    "other": [payload("secret.md", "ERR_4032 secret")],
})


@pytest.fixture
def dense(monkeypatch):
    """Replace embedding search with a fixed result; record its arguments."""
    calls = []

    async def fake(project_id, query, k, vstore, score_threshold=None, exclude_sources=None):
        calls.append({"project_id": project_id, "k": k, "score_threshold": score_threshold,
                      "exclude_sources": exclude_sources})
        return fake.result

    fake.result = []
    fake.calls = calls
    monkeypatch.setattr(rag, "retrieve", fake)
    return fake


async def test_keyword_match_is_found_when_embeddings_miss_it(dense):
    dense.result = [Chunk(0.6, "lunch.md", 0, "The team eats lunch at noon")]
    found = await HybridRetriever(STORE, k=3).retrieve("p", "What is ERR_4032?")
    assert {c.source for c in found} == {"codes.md", "old.md", "lunch.md"}


async def test_keyword_side_respects_project_and_disabled_sources(dense):
    found = await HybridRetriever(STORE, k=5).retrieve(
        "p", "ERR_4032", exclude_sources={"old.md"},
    )
    assert [c.source for c in found] == ["codes.md"]
    assert dense.calls[0]["project_id"] == "p"
    assert dense.calls[0]["exclude_sources"] == {"old.md"}


async def test_one_shared_everyday_word_is_not_a_match(dense):
    query = "Which team won the football championship yesterday?"
    assert await HybridRetriever(STORE).retrieve("p", query) == []
    assert await HybridRetriever(STORE, min_coverage=0).retrieve("p", query) != []


async def test_identifier_in_a_long_question_is_still_matched(dense):
    query = ("I keep getting ERR_4032 on my new laptop whenever I start the server "
             "after an upgrade, how do I fix that?")
    found = await HybridRetriever(STORE, min_coverage=0.9).retrieve("p", query)
    assert {c.source for c in found} == {"codes.md", "old.md"}


async def test_dense_side_gets_the_threshold_and_a_wider_pool(dense):
    await HybridRetriever(STORE, k=3, score_threshold=0.5, candidates=20).retrieve("p", "q")
    assert dense.calls[0]["k"] == 20
    assert dense.calls[0]["score_threshold"] == 0.5


# ─── RAG_RETRIEVER ───────────────────────────────────────────────────────────

@pytest.mark.parametrize(("name", "cls"), [("dense", DenseRetriever), ("hybrid", HybridRetriever)])
def test_setting_picks_the_retriever(monkeypatch, name, cls):
    monkeypatch.setattr(settings, "rag_retriever", name)
    retriever = rag.default_retriever(STORE)
    assert type(retriever) is cls
    assert (retriever.k, retriever.score_threshold) == (
        settings.rag_top_k, settings.rag_score_threshold,
    )


def test_unknown_retriever_fails_at_startup():
    with pytest.raises(ValueError, match="rag_retriever"):
        Settings(rag_retriever="hybird")
