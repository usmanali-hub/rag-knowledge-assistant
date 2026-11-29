"""Sweeps chunk size/overlap and reports retrieval quality at each setting.

`evaluate.compare_modes` already compares *retrieval modes* (bm25/dense/hybrid) at one fixed
chunk size. This script holds the mode fixed (hybrid, the strongest mode measured in README.md)
and instead varies how the corpus itself is chunked, to answer a different question: does a
bigger or smaller chunk window change whether the right passage gets retrieved at all?
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.embeddings import LSAEmbedder
from rag_assistant.evaluate import Case, evaluate, load_cases
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]

# (size, overlap) pairs. Overlap is kept at a fixed fraction of size (25%) at every setting, since
# comparing a tiny chunk with no overlap against a huge one with lots of overlap would conflate
# two variables into one sweep.
SETTINGS = [(20, 5), (40, 10), (80, 20), (160, 40), (320, 80)]


def run(
    settings: list[tuple[int, int]] = SETTINGS, k: int = 3
) -> list[dict[str, float | int]]:
    cases: list[Case] = load_cases(ROOT / "evals" / "questions.json")
    rows: list[dict[str, float | int]] = []
    for size, overlap in settings:
        chunks = load_corpus(ROOT / "data" / "corpus", size=size, overlap=overlap)
        embedder = LSAEmbedder.fit([c.text for c in chunks])
        retriever = Retriever(chunks, embedder=embedder)
        metrics = evaluate(
            lambda q, k, r=retriever: r.search(q, k, mode="hybrid"), cases, k=k
        )
        rows.append(
            {"size": size, "overlap": overlap, "num_chunks": len(chunks), **metrics}
        )
    return rows


def format_table(rows: list[dict[str, float | int]]) -> str:
    lines = ["| size | overlap | chunks | recall@3 | mrr |", "|---|---|---|---|---|"]
    for row in rows:
        lines.append(
            f"| {row['size']} | {row['overlap']} | {row['num_chunks']} | "
            f"{row['recall@3']:.3f} | {row['mrr']:.3f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_table(run()))
