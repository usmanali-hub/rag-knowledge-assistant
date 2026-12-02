import numpy as np
import pytest

from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.retriever import Retriever
from rag_assistant.text import Chunk
from rag_assistant.vector_store import NumpyVectorStore, VectorStore


def make_chunks():
    return [
        Chunk("a.md", 0, "cats sleep on warm windowsills all afternoon"),
        Chunk("b.md", 0, "dogs bark loudly at the mail carrier"),
        Chunk("c.md", 0, "cats and dogs are both popular pets"),
    ]


def test_default_store_is_numpy_and_dense_search_still_works():
    chunks = make_chunks()
    retriever = Retriever(chunks, HashingEmbedder())
    hits = retriever.search("cats sleeping", k=3, mode="dense")
    assert len(hits) == 3
    # The top hit for a cat-heavy query should be one of the cat-mentioning chunks.
    assert hits[0].chunk.source in {"a.md", "c.md"}


def test_passing_a_custom_vector_store_is_actually_used_for_dense_search():
    chunks = make_chunks()

    class RecordingStore:
        def __init__(self) -> None:
            self.added: np.ndarray | None = None
            self.searched = False

        def add(self, vectors: np.ndarray) -> None:
            self.added = vectors

        def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
            self.searched = True
            # Deliberately return a fixed, distinctive order unrelated to the real scores, so we
            # can tell the retriever actually used this store rather than falling back to numpy.
            return [(2, 9.0), (0, 5.0), (1, 1.0)][:k]

    store: VectorStore = RecordingStore()  # type: ignore[assignment]
    retriever = Retriever(chunks, HashingEmbedder(), vector_store=store)
    assert store.added is not None

    hits = retriever.search("anything", k=3, mode="dense")
    assert store.searched is True
    assert [h.chunk.source for h in hits] == ["c.md", "a.md", "b.md"]
    assert hits[0].score == 9.0


def test_hybrid_mode_also_routes_its_dense_leg_through_the_configured_store():
    chunks = make_chunks()
    calls: list[int] = []

    class RecordingStore:
        def add(self, vectors: np.ndarray) -> None:
            self._n = len(vectors)

        def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
            calls.append(k)
            return [(i, 1.0) for i in range(self._n)][:k]

    store: VectorStore = RecordingStore()  # type: ignore[assignment]
    retriever = Retriever(chunks, HashingEmbedder(), vector_store=store)
    retriever.search("cats dogs", k=2, mode="hybrid")
    # Hybrid needs every chunk's dense rank to fuse against BM25's, so it must ask the store for
    # a full ranking (len(chunks)) regardless of the k the caller wants back.
    assert calls == [len(chunks)]


def test_numpy_vector_store_used_directly_matches_retriever_dense_mode():
    chunks = make_chunks()
    embedder = HashingEmbedder()
    retriever = Retriever(chunks, embedder)

    store = NumpyVectorStore()
    store.add(embedder.embed([c.text for c in chunks]))
    query_vector = embedder.embed(["cats sleeping"])[0]
    direct = store.search(query_vector, k=3)

    hits = retriever.search("cats sleeping", k=3, mode="dense")
    assert [h.chunk.id for h in hits] == [chunks[i].id for i, _ in direct]
    assert [h.score for h in hits] == pytest.approx([s for _, s in direct])
