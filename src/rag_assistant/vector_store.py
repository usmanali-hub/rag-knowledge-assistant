"""Pluggable vector stores behind one small interface.

``Retriever`` has always done dense search as a single in-memory matrix multiply - exact, but
O(n) per query, since every chunk vector is compared against the query every time. That is fine
at this project's scale (tens to low thousands of chunks; see latency_benchmark.py) and wrong to
assume stays fine forever: a real vector database (FAISS, Chroma, ...) exists specifically because
brute-force search stops being fast enough well before a corpus gets large. This module names that
brute-force approach as one implementation of a ``VectorStore`` interface, not the only one, and
adds a second, optional implementation backed by FAISS, so the tradeoff between them (no extra
dependency vs. an approximate/scalable index) is a choice this project can make explicitly instead
of one baked silently into ``Retriever``.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    def add(self, vectors: np.ndarray) -> None:
        """Index ``vectors`` (an (n, d) float array), in the order given. Ids are positional."""
        ...

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return up to k (id, score) pairs for the single query vector, best first."""
        ...


class NumpyVectorStore:
    """Exact brute-force search: one matrix-vector product against every stored vector.

    This is exactly what ``Retriever.search``'s dense mode already did before this module
    existed - extracted here as its own named, independently testable implementation, rather
    than left as an inline detail of the retriever.
    """

    def __init__(self) -> None:
        self._matrix: np.ndarray | None = None

    def add(self, vectors: np.ndarray) -> None:
        self._matrix = vectors

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self._matrix is None or len(self._matrix) == 0:
            return []
        scores = self._matrix @ query
        k = min(k, len(scores))
        # argpartition finds the top-k unordered in O(n) rather than fully sorting in O(n log n),
        # then the (small) top-k slice is sorted for a deterministic, best-first order.
        top = (
            np.argpartition(-scores, k - 1)[:k]
            if k < len(scores)
            else np.arange(len(scores))
        )
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top]


class FaissVectorStore:
    """Exact search via FAISS's ``IndexFlatIP`` (inner product over the same L2-normalised
    vectors every ``Embedder`` already produces, which makes inner product equal to cosine
    similarity). Flat means this is still an exhaustive, exact search like ``NumpyVectorStore`` -
    FAISS's real advantage only shows up with an approximate index (IVF, HNSW) at a scale this
    project's own corpus does not reach - but it is the natural first step before reaching for one,
    and gives a real library's API and import boundary to build against.

    Raises ``ImportError`` with an actionable message if ``faiss`` is not installed, rather than
    failing on an obscure attribute error deep inside a search call - this project's core install
    does not depend on FAISS, so this class is only reachable by code that explicitly opts in.
    """

    def __init__(self, dim: int) -> None:
        try:
            import faiss  # type: ignore[import-not-found]
        except (
            ImportError
        ) as exc:  # pragma: no cover - exercised only without the extra installed
            raise ImportError(
                "FaissVectorStore needs the 'faiss-cpu' package: pip install rag-knowledge-assistant[vectorstores]"
            ) from exc
        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray) -> None:
        self._index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self._index.ntotal == 0:
            return []
        k = min(k, self._index.ntotal)
        query_2d = np.ascontiguousarray(query, dtype="float32").reshape(1, -1)
        scores, ids = self._index.search(query_2d, k)
        return [
            (int(i), float(s))
            for i, s in zip(ids[0], scores[0], strict=True)
            if i != -1
        ]


class ChromaVectorStore:
    """Vector store backed by ChromaDB's in-memory ephemeral client.

    Uses an in-memory Chroma collection configured for cosine distance.
    Raises ``ImportError`` with an actionable message if ``chromadb`` is not installed.
    """

    def __init__(self, collection_name: str = "rag_knowledge_chunks") -> None:
        try:
            import chromadb  # type: ignore[import-not-found]
        except (
            ImportError
        ) as exc:  # pragma: no cover - exercised only without the extra installed
            raise ImportError(
                "ChromaVectorStore needs the 'chromadb' package: pip install rag-knowledge-assistant[vectorstores]"
            ) from exc
        self._chromadb = chromadb
        self._client = chromadb.EphemeralClient()
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        self._count = 0

    def add(self, vectors: np.ndarray) -> None:
        if len(vectors) == 0:
            return
        embeddings = np.ascontiguousarray(vectors, dtype="float32").tolist()
        ids = [str(self._count + i) for i in range(len(embeddings))]
        self._collection.add(ids=ids, embeddings=embeddings)
        self._count += len(embeddings)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self._count == 0:
            return []
        k = min(k, self._count)
        q = np.ascontiguousarray(query, dtype="float32").tolist()
        results = self._collection.query(query_embeddings=[q], n_results=k)
        ids = (results.get("ids") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        # Cosine similarity = 1.0 - cosine_distance in Chroma
        return [
            (int(idx), float(1.0 - dist))
            for idx, dist in zip(ids, distances, strict=True)
        ]

