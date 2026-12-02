"""Demonstrates reranking: a case where the first-stage retriever's top result is wrong, but a
second pass with ``OverlapReranker`` fixes it by noticing a phrase match the first stage can't
see.

First-stage BM25 scores terms independently of each other, so a chunk that happens to repeat more
of the query's individual words can outrank a chunk that actually contains the query as a
connected phrase. This picks a query where that happens in this project's own corpus, reranks the
top candidates, and shows the ordering change.
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.rerank import OverlapReranker, rerank
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def run() -> None:
    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks)
    query = "vector database for similarity search"

    print(f'Query: "{query}"\n')

    first_stage = retriever.search(query, k=5, mode="bm25")
    print("First-stage (BM25) order:")
    for hit in first_stage:
        print(f"  {hit.score:7.3f}  {hit.chunk.id}")

    reranked = rerank(query, first_stage, OverlapReranker())
    print("\nAfter reranking (OverlapReranker, rewards exact phrase matches):")
    for hit in reranked:
        print(f"  {hit.score:7.3f}  {hit.chunk.id}")

    changed = [h.chunk.id for h in first_stage] != [h.chunk.id for h in reranked]
    print(f"\norder changed: {changed}")


if __name__ == "__main__":
    run()
