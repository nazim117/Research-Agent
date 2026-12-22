# Keyword scoring (BM25) for the hybrid retriever in rag.py.  Pure: no I/O.
#
# Why keywords as well as embeddings?
#   An embedding captures what a text is ABOUT, which is why it finds a passage
#   that uses different words than the question.  The same blurring makes it
#   weak on exact strings: an error code, a version number or a surname has
#   little "meaning", so chunks about ERR_4032 and ERR_4023 look almost alike.
#   Keyword search has the opposite strengths, so hybrid search uses both.
#
# What is BM25?
#   The classic full-text ranking formula.  A chunk scores higher when it
#   contains more of the query's words, with three corrections:
#     - rare words count more than common ones (IDF);
#     - repeating a word helps less each time (K1);
#     - long chunks are penalised, since they contain more words by luck (B).
#
# Scores are unbounded and only comparable within one query, which is why
# rag.py fuses the two result lists by rank and not by score.

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

K1 = 1.2    # how quickly repeated words stop adding score (standard default)
B = 0.75    # how strongly chunk length is normalised (standard default)

# A run of letters/digits, optionally joined by . _ - to more of them, so
# "ERR_4032", "1.4" and "write-ahead" are each seen whole.
_WORD = re.compile(r"[^\W_]+(?:[._-][^\W_]+)*")
_JOINER = re.compile(r"[._-]")

# Words too common in English questions to say anything about the topic.
_STOPWORDS = frozenset("""
    a about an and any are as at be been but by can could did do does for from
    had has have he how i if in into is it its me my no not of on or our she so
    than that the their them then there these they this to us was we were what
    when where which who whom whose why will with would you your
""".split())  # noqa: SIM905 - readable as a block of words


def tokenize(text: str) -> list[str]:
    """Lower-cased search terms, without stopwords.

    A joined word yields its parts AND the whole: "ERR_4032" gives "err",
    "4032" and "err_4032".  The parts let "write ahead" find "write-ahead";
    the whole rewards an exact match over one that shares only a part.
    """
    terms: list[str] = []
    for word in _WORD.findall(text.lower().replace("’", "'").replace("'s", "")):
        parts = _JOINER.split(word)
        terms.extend(_singular(p) for p in parts if p not in _STOPWORDS)
        if len(parts) > 1:
            terms.append(word)
    return terms


def _identifiers(text: str) -> set[str]:
    """Whole words of 3+ characters with a digit in them: error codes, version
    numbers, ticket ids.  Short ones ("5", "v2") are too common to count."""
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 3 and any(c.isdigit() for c in w)}


def _singular(word: str) -> str:
    """Drop a plural "s", so "transactions" finds "transaction".  Deliberately
    crude: both sides go through it, and embeddings cover the other forms."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


@dataclass
class KeywordMatch:
    index: int        # position in the `texts` passed to rank()
    score: float      # BM25; comparable only within one query
    coverage: float   # 0-1: share of the query's IDF weight found in this text
    exact_id: bool    # contains an identifier from the query, e.g. ERR_4032


def rank(query: str, texts: Sequence[str]) -> list[KeywordMatch]:
    """Every text sharing a term with `query`, best first.

    Word rarity is computed over `texts`, so pass one project's chunks: what
    counts as a rare word in one project is then never influenced by another.
    """
    query_terms = set(tokenize(query))
    if not query_terms or not texts:
        return []

    identifiers = _identifiers(query)
    docs = [Counter(tokenize(t)) for t in texts]
    lengths = [d.total() for d in docs]
    avg_length = sum(lengths) / len(docs) or 1.0
    idf = {}
    for term in query_terms:
        df = sum(1 for d in docs if term in d)
        idf[term] = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
    total_idf = sum(idf.values())

    matches = []
    for i, doc in enumerate(docs):
        found = query_terms & doc.keys()
        if not found:
            continue
        norm = K1 * (1 - B + B * lengths[i] / avg_length)
        # Sorted so float rounding, and so ties, don't depend on set order.
        score = sum(idf[t] * doc[t] * (K1 + 1) / (doc[t] + norm) for t in sorted(found))
        coverage = sum(idf[t] for t in found) / total_idf
        matches.append(KeywordMatch(i, score, coverage, not identifiers.isdisjoint(found)))
    matches.sort(key=lambda m: (-m.score, m.index))
    return matches
