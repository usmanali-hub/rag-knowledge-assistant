"""Demonstrates caching's cost-control effect: run a batch of questions - some repeated, as real
FAQ-style traffic would be - through a ``CachedAnswerer`` wrapping a simulated paid ``LLMAnswerer``,
and report the hit rate and the API calls (and estimated cost) avoided.

The "LLM" here is a tiny stand-in that counts its own calls rather than a real paid API, so this
runs offline and deterministically like the rest of the project's demos; the point is the caching
behavior around it, not the completion quality, which ``CachedAnswerer`` is agnostic to anyway.
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.cache import CachedAnswerer
from rag_assistant.cli import make_embedder
from rag_assistant.generate import LLMAnswerer
from rag_assistant.refusal import guarded_answer
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]
COST_PER_CALL = 0.002  # illustrative: a small completion model's rough per-call cost in dollars


def run() -> None:
    chunks = load_corpus(ROOT / "data" / "corpus")
    # "lsa", not the default hashing embedder: DEFAULT_MIN_SCORE in refusal.py was measured
    # against lsa's dense scores (see refusal_threshold_experiment.py), so the refusal gate needs
    # the same embedder to behave as calibrated.
    retriever = Retriever(chunks, make_embedder("lsa", chunks))

    call_count = 0

    def fake_llm(prompt: str) -> str:
        nonlocal call_count
        call_count += 1
        return "A normalised vector has unit length. [chunking.md#0]"

    # A realistic FAQ-style traffic pattern: a handful of distinct questions, several repeated.
    traffic = [
        "Why normalise vectors to unit length?",
        "What is BM25?",
        "Why normalise vectors to unit length?",
        "How does hybrid search combine BM25 and dense retrieval?",
        "Why normalise vectors to unit length?",
        "What is BM25?",
        "Why normalise vectors to unit length?",
    ]

    answerer = CachedAnswerer(LLMAnswerer(fake_llm))
    for question in traffic:
        hits = retriever.search(question, k=3, mode="hybrid")
        dense_hits = retriever.search(question, 1, "dense")
        guarded_answer(question, hits, dense_hits, answerer)

    stats = answerer.stats
    print(f"questions asked: {len(traffic)}")
    print(f"actual LLM calls made: {call_count}")
    print(f"cache hits: {stats.hits}, misses: {stats.misses}, hit rate: {stats.hit_rate:.0%}")
    print(f"estimated cost avoided at ${COST_PER_CALL}/call: ${stats.estimated_savings(COST_PER_CALL):.4f}")
    assert call_count == stats.misses, "every real LLM call should correspond to exactly one cache miss"


if __name__ == "__main__":
    run()
