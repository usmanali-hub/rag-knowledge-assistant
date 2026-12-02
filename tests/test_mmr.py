import numpy as np
import pytest

from rag_assistant.mmr import maximal_marginal_relevance


def test_first_pick_is_always_the_most_relevant_candidate():
    relevance = np.array([0.2, 0.9, 0.5])
    vectors = np.eye(3)  # mutually orthogonal: no similarity penalty possible
    selected = maximal_marginal_relevance(relevance, vectors, k=1, lambda_param=0.5)
    assert selected == [1]


def test_lambda_one_ignores_diversity_and_matches_plain_relevance_order():
    relevance = np.array([0.1, 0.9, 0.5, 0.3])
    # Two near-identical vectors (0 and 1) so a diversity-aware pick would avoid taking both.
    vectors = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [-1.0, 0.0]])
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    selected = maximal_marginal_relevance(relevance, vectors, k=4, lambda_param=1.0)
    assert selected == list(np.argsort(-relevance))


def test_low_lambda_avoids_picking_two_near_duplicate_vectors_back_to_back():
    # Candidates 0 and 1 are near-duplicates (both relevant); candidate 2 is distinct but less
    # relevant. A diversity-aware pick should prefer 2 over the duplicate of 0 for the second slot.
    relevance = np.array([0.9, 0.85, 0.5])
    vectors = np.array([[1.0, 0.0], [0.98, 0.02], [0.0, 1.0]])
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    selected = maximal_marginal_relevance(relevance, vectors, k=2, lambda_param=0.3)
    assert selected[0] == 0
    assert selected[1] == 2


def test_k_larger_than_candidates_returns_every_candidate():
    relevance = np.array([0.1, 0.2])
    vectors = np.eye(2)
    selected = maximal_marginal_relevance(relevance, vectors, k=10, lambda_param=0.5)
    assert sorted(selected) == [0, 1]


def test_empty_candidates_returns_empty_list():
    assert maximal_marginal_relevance(np.array([]), np.zeros((0, 3)), k=5, lambda_param=0.5) == []


def test_k_zero_returns_empty_list():
    relevance = np.array([0.5, 0.6])
    vectors = np.eye(2)
    assert maximal_marginal_relevance(relevance, vectors, k=0, lambda_param=0.5) == []


def test_rejects_an_out_of_range_lambda():
    with pytest.raises(ValueError):
        maximal_marginal_relevance(np.array([0.5]), np.eye(1), k=1, lambda_param=1.5)
    with pytest.raises(ValueError):
        maximal_marginal_relevance(np.array([0.5]), np.eye(1), k=1, lambda_param=-0.1)


def test_selected_indices_are_never_repeated():
    relevance = np.random.default_rng(0).random(6)
    vectors = np.random.default_rng(1).normal(size=(6, 4))
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    selected = maximal_marginal_relevance(relevance, vectors, k=6, lambda_param=0.5)
    assert len(selected) == len(set(selected)) == 6
