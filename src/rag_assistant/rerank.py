"""Reranking: a second, more careful pass over a first-stage retriever's candidates.

The usual retrieve-then-rerank split: a cheap retriever (BM25/dense/hybrid, already scored against
the whole corpus) returns a wider candidate pool, and a more expensive scorer - normally a trained
cross-encoder that reads the query and each candidate *together*, rather than comparing separately
computed vectors - reorders just that pool. The real thing (a cross-encoder model, e.g. from
sentence-transformers) needs a model download; this sandbox's network proxy blocks huggingface.co
(confirmed repeatedly across earlier days of this project), so :class:`OverlapReranker` below is
an offline stand-in that follows the same shape - score(query, chunk_text) - without needing one.
It is deliberately named and documented as a substitute, not presented as a real cross-encoder, so
swapping in a trained one later is a drop-in replacement behind the same ``Reranker`` protocol.

``OverlapReranker`` scores a query/chunk pair more precisely than plain BM25 by looking at the
pair jointly rather than through two separately-built corpus statistics: exact bigram phrase
matches (word order, which bag-of-words scoring ignores entirely) count far more than lone token
overlap, and a small coverage bonus rewards a chunk that touches more of the question's distinct
terms rather than repeating a few of them.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Protocol

from .retriever import Hit
from .text import tokenize


class Reranker(Protocol):
    def score(self, query: str, chunk_text: str) -> float:
        """Higher means a better match. Only relative order within one query matters."""
        ...


class OverlapReranker:
    """Lexical cross-encoder stand-in: token overlap, with a heavier weight on bigram phrase
    matches, since sharing an exact two-word phrase with the query is a much stronger signal than
    sharing either word alone - something a first-stage bag-of-words score can't distinguish.
    """

    def __init__(self, bigram_weight: float = 3.0, coverage_weight: float = 1.0) -> None:
        self.bigram_weight = bigram_weight
        self.coverage_weight = coverage_weight

    def score(self, query: str, chunk_text: str) -> float:
        query_tokens = tokenize(query)
        chunk_tokens = set(tokenize(chunk_text))
        if not query_tokens:
            return 0.0

        matched = [t for t in query_tokens if t in chunk_tokens]
        overlap_score = float(len(matched))

        query_bigrams = {f"{a}_{b}" for a, b in pairwise(query_tokens)}
        chunk_bigrams = {f"{a}_{b}" for a, b in pairwise(tokenize(chunk_text))}
        bigram_matches = len(query_bigrams & chunk_bigrams)

        coverage = len(set(matched)) / len(set(query_tokens))

        return overlap_score + self.bigram_weight * bigram_matches + self.coverage_weight * coverage


def rerank(query: str, hits: list[Hit], reranker: Reranker, top_n: int | None = None) -> list[Hit]:
    """Rescore ``hits`` (already-retrieved candidates, best-first from stage one) with
    ``reranker`` and return them best-first by the new score.

    ``top_n`` limits how many of the *incoming* candidates get reranked (the expensive step), not
    how many come back - pass the full candidate pool from stage one (wider than the final k you
    actually want) and a ``top_n`` only if that pool itself needs trimming before the rerank cost
    is paid. Every hit this function is given gets returned, just reordered and rescored; slicing
    down to a final k is the caller's job, same as with ``Retriever.search``.
    """
    candidates = hits[:top_n] if top_n is not None else hits
    rescored = [Hit(h.chunk, reranker.score(query, h.chunk.text)) for h in candidates]
    return sorted(rescored, key=lambda h: h.score, reverse=True)
