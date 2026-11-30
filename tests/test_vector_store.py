import numpy as np
import pytest

from rag_assistant.vector_store import (
    ChromaVectorStore,
    FaissVectorStore,
    NumpyVectorStore,
)

faiss = pytest.importorskip(
    "faiss", reason="faiss-cpu is an optional extra; see pyproject.toml"
)


def _random_unit_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, dim))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_numpy_store_finds_the_exact_match_as_top_result():
    vectors = _random_unit_vectors(20, 8)
    store = NumpyVectorStore()
    store.add(vectors)
    results = store.search(vectors[5], k=1)
    assert results[0][0] == 5
    assert results[0][1] == pytest.approx(
        1.0, abs=1e-6
    )  # cosine similarity with itself


def test_numpy_store_returns_at_most_k_results_best_first():
    vectors = _random_unit_vectors(10, 4)
    store = NumpyVectorStore()
    store.add(vectors)
    results = store.search(vectors[0], k=3)
    assert len(results) == 3
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_numpy_store_on_empty_index_returns_nothing():
    store = NumpyVectorStore()
    assert store.search(np.zeros(4), k=3) == []


def test_faiss_store_finds_the_exact_match_as_top_result():
    vectors = _random_unit_vectors(20, 8)
    store = FaissVectorStore(dim=8)
    store.add(vectors)
    results = store.search(vectors[5], k=1)
    assert results[0][0] == 5
    assert results[0][1] == pytest.approx(1.0, abs=1e-4)


def test_faiss_and_numpy_stores_agree_on_top_k_for_the_same_data():
    vectors = _random_unit_vectors(200, 16, seed=1)
    queries = _random_unit_vectors(10, 16, seed=2)

    numpy_store = NumpyVectorStore()
    numpy_store.add(vectors)
    faiss_store = FaissVectorStore(dim=16)
    faiss_store.add(vectors)

    for query in queries:
        numpy_ids = [i for i, _ in numpy_store.search(query, k=5)]
        faiss_ids = [i for i, _ in faiss_store.search(query, k=5)]
        assert (
            numpy_ids == faiss_ids
        )  # both are exact search, so the ranking must match exactly


def test_faiss_store_on_empty_index_returns_nothing():
    store = FaissVectorStore(dim=4)
    assert store.search(np.zeros(4), k=3) == []


def test_faiss_store_k_larger_than_index_size_returns_only_what_exists():
    vectors = _random_unit_vectors(3, 4)
    store = FaissVectorStore(dim=4)
    store.add(vectors)
    assert len(store.search(vectors[0], k=10)) == 3


def test_tied_scores_can_produce_different_but_equally_valid_orderings():
    # Duplicate vectors are genuinely tied; the two exact-search stores may break that tie
    # differently, but every score they return must still agree to float32 precision.
    vectors = np.repeat(
        _random_unit_vectors(5, 8), 4, axis=0
    )  # 20 vectors, 4 exact copies each
    query = vectors[0]

    numpy_store = NumpyVectorStore()
    numpy_store.add(vectors)
    faiss_store = FaissVectorStore(dim=8)
    faiss_store.add(vectors)

    numpy_scores = sorted(score for _, score in numpy_store.search(query, k=5))
    faiss_scores = sorted(score for _, score in faiss_store.search(query, k=5))
    assert numpy_scores == pytest.approx(faiss_scores, abs=1e-4)


def test_chroma_store_search_and_ranking():
    pytest.importorskip("chromadb", reason="chromadb is an optional extra")
    vectors = _random_unit_vectors(15, 8, seed=42)
    store = ChromaVectorStore(collection_name="test_ephemeral_collection")
    store.add(vectors)
    results = store.search(vectors[3], k=3)
    assert len(results) == 3
    # Top match should be the exact query vector
    assert results[0][0] == 3
    assert results[0][1] == pytest.approx(1.0, abs=1e-3)


def test_chroma_store_empty():
    pytest.importorskip("chromadb", reason="chromadb is an optional extra")
    store = ChromaVectorStore(collection_name="test_empty_collection")
    assert store.search(np.zeros(8), k=3) == []

