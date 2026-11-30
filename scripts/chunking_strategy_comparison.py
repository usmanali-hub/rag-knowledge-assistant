"""Compares chunking strategies (words, characters, paragraphs, markdown sections) on the corpus.

While `chunk_size_experiment.py` varies the sliding word window size, this script compares
fundamentally distinct *strategies* for segmenting documents:
1. Fixed word window with overlap (`chunk_words`)
2. Fixed character window with overlap (`chunk_characters`)
3. Paragraph boundary segmentation (`chunk_paragraphs`)
4. Markdown section / header hierarchy segmentation (`chunk_markdown_sections`)

Measures chunk count, average word length, retrieval Recall@3, and MRR on the 50 labelled questions.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_assistant.embeddings import LSAEmbedder
from rag_assistant.evaluate import Case, evaluate, load_cases
from rag_assistant.loaders import iter_documents
from rag_assistant.retriever import Retriever
from rag_assistant.text import (
    Chunk,
    chunk_characters,
    chunk_markdown_sections,
    chunk_paragraphs,
    chunk_words,
)

ROOT = Path(__file__).resolve().parents[1]


def load_corpus_with_strategy(
    path: Path, chunk_fn: Callable[[str, str], list[Chunk]]
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for filename, text in iter_documents(path):
        doc_chunks = chunk_fn(text, filename)
        for c in doc_chunks:
            chunks.append(Chunk(source=c.source, index=len(chunks), text=c.text))
    return chunks


def run(k: int = 3) -> list[dict[str, str | float | int]]:
    cases: list[Case] = load_cases(ROOT / "evals" / "questions.json")
    corpus_dir = ROOT / "data" / "corpus"

    strategies: list[tuple[str, Callable[[str, str], list[Chunk]]]] = [
        ("Word window (80w, 20o)", lambda t, s: chunk_words(t, s, size=80, overlap=20)),
        ("Word window (40w, 10o)", lambda t, s: chunk_words(t, s, size=40, overlap=10)),
        ("Character window (400c, 80o)", lambda t, s: chunk_characters(t, s, size=400, overlap=80)),
        ("Paragraph-aware (120w max)", lambda t, s: chunk_paragraphs(t, s, max_words=120)),
        ("Markdown header-aware (150w max)", lambda t, s: chunk_markdown_sections(t, s, max_words=150)),
    ]

    results = []
    for name, fn in strategies:
        t0 = time.perf_counter()
        chunks = load_corpus_with_strategy(corpus_dir, fn)
        if not chunks:
            continue
        embedder = LSAEmbedder.fit([c.text for c in chunks])
        retriever = Retriever(chunks, embedder=embedder)
        metrics = evaluate(
            lambda q, top_k, r=retriever: r.search(q, top_k, mode="hybrid"),
            cases,
            k=k,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_words = sum(len(c.text.split()) for c in chunks) / len(chunks)
        recall_val = metrics.get(f"recall@{k}", 0.0)

        results.append(
            {
                "strategy": name,
                "chunks": len(chunks),
                "avg_words": round(avg_words, 1),
                f"recall@{k}": round(recall_val, 3),
                "mrr": round(metrics["mrr"], 3),
                "build_ms": round(elapsed_ms, 1),
            }
        )

    return results


def format_table(rows: list[dict[str, str | float | int]]) -> str:
    if not rows:
        return ""
    # Find recall key
    recall_key = next((k for k in rows[0] if k.startswith("recall@")), "recall@3")
    lines = [
        f"| strategy | chunks | avg words | {recall_key} | mrr | build (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['strategy']} | {r['chunks']} | {r['avg_words']} | "
            f"{r[recall_key]:.3f} | {r['mrr']:.3f} | {r['build_ms']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_table(run()))
