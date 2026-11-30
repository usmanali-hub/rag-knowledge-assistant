"""Compares NumpyVectorStore and FaissVectorStore on this project's own corpus: do they agree,
and at what speed, as the corpus is scaled up the same way latency_benchmark.py already does for
the whole retriever.

Both are exact (exhaustive) search, so the whole point of comparing them is not "which finds
better results" (they must find identical ones) but "what does a real vector database's API and
overhead look like against the simplest possible implementation, before the corpus is large enough
for FAISS's actual advantage - an approximate index - to matter".
"""

from __future__ import annotations

import time
from pathlib import Path

from rag_assistant.embeddings import LSAEmbedder
from rag_assistant.retriever import load_corpus
from rag_assistant.vector_store import FaissVectorStore, NumpyVectorStore

ROOT = Path(__file__).resolve().parents[1]


def scaled_texts(texts: list[str], factor: int) -> list[str]:
    return texts * factor


def benchmark(scale: int, repeats: int = 30) -> dict[str, float]:
    chunks = load_corpus(ROOT / "data" / "corpus")
    texts = scaled_texts([c.text for c in chunks], scale)
    embedder = LSAEmbedder.fit(texts)
    vectors = embedder.embed(texts)
    query_vector = embedder.embed(["how do I speed up retrieval"])[0]

    numpy_store = NumpyVectorStore()
    numpy_store.add(vectors)
    faiss_store = FaissVectorStore(dim=vectors.shape[1])
    faiss_store.add(vectors)

    def time_search(store: NumpyVectorStore | FaissVectorStore) -> float:
        start = time.perf_counter()
        for _ in range(repeats):
            store.search(query_vector, k=5)
        return (time.perf_counter() - start) / repeats * 1000  # ms per search

    numpy_result = numpy_store.search(query_vector, k=5)
    faiss_result = faiss_store.search(query_vector, k=5)
    agree = [i for i, _ in numpy_result] == [i for i, _ in faiss_result]

    return {
        "num_chunks": len(texts),
        "numpy_ms": time_search(numpy_store),
        "faiss_ms": time_search(faiss_store),
        "top5_agree": agree,
    }


if __name__ == "__main__":
    print("| chunks | numpy (ms) | faiss (ms) | top-5 agree |")
    print("|---|---|---|---|")
    for scale in (1, 10, 100):
        row = benchmark(scale)
        print(
            f"| {row['num_chunks']} | {row['numpy_ms']:.3f} | {row['faiss_ms']:.3f} | {row['top5_agree']} |"
        )
