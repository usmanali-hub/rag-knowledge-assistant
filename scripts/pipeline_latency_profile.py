"""Time the retrieval *strategies* added after ``latency_benchmark.py`` was built: reranking,
MMR diversity, query rewriting, and the guarded-answer refusal gate on top of plain hybrid search.

``latency_benchmark.py`` times ``Retriever.search`` across bm25/dense/hybrid and corpus scale - it
answers "does mode choice or corpus size cost time?". It says nothing about the newer strategies
in ``cli.py``'s ``ask`` command (``--rerank``, ``--diverse``, ``--rewrite``), each of which wraps
or replaces that same ``search()`` call with extra work: reranking fetches a wider candidate pool
and rescores it, MMR does the same plus an O(k * candidate_k) selection loop, and query rewriting
multiplies the number of searches by the number of rewritten variants. This script answers the
different question: "what does each strategy cost on top of plain hybrid search, end to end,
including the guarded-answer refusal check every one of them also pays for?"

Run ``python scripts/pipeline_latency_profile.py``; the README quotes one run and says on what
machine.
"""

from __future__ import annotations

import argparse
import statistics
import time

from rag_assistant.cli import ROOT, make_embedder
from rag_assistant.evaluate import load_cases
from rag_assistant.generate import ExtractiveAnswerer
from rag_assistant.refusal import guarded_answer
from rag_assistant.rerank import OverlapReranker, rerank
from rag_assistant.retriever import Retriever, load_corpus

STRATEGIES = ("plain", "rerank", "diverse", "rewrite")


def percentiles(samples: list[float]) -> tuple[float, float]:
    ordered = sorted(samples)
    return statistics.median(ordered), ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def _run_strategy(retriever: Retriever, strategy: str, question: str, k: int, candidate_k: int) -> None:
    """One full end-to-end pass: retrieve with ``strategy``, then gate and answer, exactly as
    ``cli.py``'s ``ask`` command does for each ``--rerank``/``--diverse``/``--rewrite`` flag."""
    mode = "hybrid"
    if strategy == "diverse":
        hits = retriever.search_diverse(question, k, mode, candidate_k)
    elif strategy == "rerank":
        candidates = retriever.search(question, candidate_k, mode)
        hits = rerank(question, candidates, OverlapReranker())[:k]
    elif strategy == "rewrite":
        hits = retriever.search_rewritten(question, k, mode)
    else:
        hits = retriever.search(question, k, mode)
    dense_hits = retriever.search(question, 1, "dense")
    guarded_answer(question, hits, dense_hits, ExtractiveAnswerer())


def benchmark(
    embedder: str = "lsa", repeats: int = 5, k: int = 3, candidate_k: int = 10
) -> dict[str, tuple[float, float]]:
    """{strategy: (p50 ms, p95 ms)} over every labelled question, end to end, ``repeats`` times."""
    chunks = load_corpus(ROOT / "data" / "corpus")
    questions = [c["question"] for c in load_cases(ROOT / "evals" / "questions.json")]
    retriever = Retriever(chunks, make_embedder(embedder, chunks))
    for q in questions[:5]:  # warm-up: first LSA query pays one-off setup cost inside the embedder
        _run_strategy(retriever, "plain", q, k, candidate_k)
    results: dict[str, tuple[float, float]] = {}
    for strategy in STRATEGIES:
        samples = []
        for _ in range(repeats):
            for q in questions:
                t = time.perf_counter()
                _run_strategy(retriever, strategy, q, k, candidate_k)
                samples.append((time.perf_counter() - t) * 1000)
        results[strategy] = percentiles(samples)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", choices=["hashing", "lsa"], default="lsa")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=10)
    args = parser.parse_args()

    results = benchmark(args.embedder, args.repeats, args.k, args.candidate_k)
    plain_p50 = results["plain"][0]
    print(f"embedder: {args.embedder}, k={args.k}, candidate_k={args.candidate_k}\n")
    print("| strategy | p50 (ms) | p95 (ms) | vs. plain hybrid (p50) |\n|---|---|---|---|")
    for strategy, (p50, p95) in results.items():
        factor = "baseline" if strategy == "plain" else f"{p50 / plain_p50:.1f}x"
        print(f"| {strategy} | {p50:.2f} | {p95:.2f} | {factor} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
