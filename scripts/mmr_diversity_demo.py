"""Demonstrates MMR diversity retrieval: plain top-k vs. Retriever.search_diverse for a query
whose best-scoring candidates include two chunks of the *same* source document back to back.

Plain top-k retrieval doesn't know or care that two of its picks are two windows of one document
saying much the same thing; MMR's similarity penalty does, and should swap one of them out for a
candidate that covers different ground - at some cost to pure top-of-list relevance, which this
script also prints so the tradeoff is visible, not just asserted.
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def run() -> None:
    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks)
    query = "vector database for similarity search"

    print(f'Query: "{query}"\n')

    plain = retriever.search(query, k=4, mode="hybrid")
    print("Plain top-4 (by relevance alone):")
    for hit in plain:
        print(f"  {hit.score:.4f}  {hit.chunk.id:25s} source={hit.chunk.source}")
    plain_sources = [h.chunk.source for h in plain]
    print(f"  distinct source documents: {len(set(plain_sources))}/4")

    diverse = retriever.search_diverse(query, k=4, mode="hybrid", candidate_k=8, lambda_param=0.3)
    print("\nMMR-selected top-4 (lambda_param=0.3, favors diversity):")
    for hit in diverse:
        print(f"  {hit.score:.4f}  {hit.chunk.id:25s} source={hit.chunk.source}")
    diverse_sources = [h.chunk.source for h in diverse]
    print(f"  distinct source documents: {len(set(diverse_sources))}/4")


if __name__ == "__main__":
    run()
