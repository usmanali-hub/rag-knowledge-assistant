"""Maximal Marginal Relevance: picking a diverse set of results, not just the top-k by score.

Plain top-k retrieval can return k near-duplicate chunks - three windows of the same paragraph,
all scoring highest because they all genuinely match the query - which wastes the answer's limited
context budget on redundant text instead of covering the question from more than one angle. MMR
greedily builds the result set one item at a time: each pick balances its own relevance to the
query against how similar it is to items already chosen, so a second near-duplicate of an already
selected chunk gets penalised even if its raw relevance score is high.
"""

from __future__ import annotations

import numpy as np


def maximal_marginal_relevance(
    relevance: np.ndarray,
    vectors: np.ndarray,
    k: int,
    lambda_param: float = 0.5,
) -> list[int]:
    """Greedily select up to ``k`` indices from ``relevance``/``vectors`` by MMR.

    ``relevance[i]`` is how well candidate ``i`` matches the query (e.g. a retrieval score,
    rescaled to roughly the same range as the cosine similarities below - mixing an unbounded raw
    score with bounded similarity would let one term silently dominate). ``vectors`` are the
    candidates' embeddings (L2-normalised, so a plain dot product is cosine similarity), used only
    to measure similarity *between* candidates, never against the query.

    Each step scores every not-yet-picked candidate as
    ``lambda_param * relevance[i] - (1 - lambda_param) * max_similarity_to_already_picked``
    and takes the best. ``lambda_param=1.0`` ignores diversity entirely (same order as sorting by
    relevance alone); ``lambda_param=0.0`` ignores relevance entirely and just spreads picks apart.
    The first pick is always the single most relevant candidate, since there is nothing yet to be
    similar to. Time O(k * n) - each of the k steps scans the remaining candidates once.
    """
    if not 0.0 <= lambda_param <= 1.0:
        raise ValueError("lambda_param must be between 0 and 1")
    n = len(relevance)
    k = min(k, n)
    if n == 0 or k == 0:
        return []

    selected: list[int] = []
    remaining = set(range(n))
    # Similarity of every candidate to the closest one picked so far; starts at 0 (no picks yet
    # mean no penalty at all, and similarities are cosine values in [-1, 1] anyway) and only ever
    # increases as more items are selected. (Not -inf: with lambda_param=1.0 the diversity term's
    # weight is 0, and 0 * -inf is nan, which would silently break the "ignore diversity" case.)
    max_sim_to_selected = np.zeros(n)

    for _ in range(k):
        best_index, best_mmr = None, -np.inf
        for i in remaining:
            mmr = lambda_param * relevance[i] - (1 - lambda_param) * max_sim_to_selected[i]
            if mmr > best_mmr:
                best_index, best_mmr = i, mmr
        assert best_index is not None
        selected.append(best_index)
        remaining.remove(best_index)
        remaining_list = list(remaining)
        similarities = vectors[remaining_list] @ vectors[best_index] if remaining_list else np.array([])
        for idx, sim in zip(remaining_list, similarities, strict=True):
            max_sim_to_selected[idx] = max(max_sim_to_selected[idx], sim)

    return selected
