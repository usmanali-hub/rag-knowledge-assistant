from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.retriever import Retriever
from rag_assistant.text import Chunk


def make_retriever():
    # Three near-duplicate "caching" chunks plus one genuinely distinct "indexing" chunk, all of
    # which share enough vocabulary with the query to be candidates.
    chunks = [
        Chunk("a.md", 0, "caching reduces repeated computation cost for the system"),
        Chunk("b.md", 0, "caching helps reduce repeated computation cost significantly"),
        Chunk("c.md", 0, "caching lowers the cost of repeated computation work"),
        Chunk("d.md", 0, "indexing speeds up lookups in a large database system"),
    ]
    return Retriever(chunks, HashingEmbedder())


def test_search_diverse_returns_at_most_k_hits():
    retriever = make_retriever()
    hits = retriever.search_diverse("caching cost computation", k=2, candidate_k=4)
    assert len(hits) == 2


def test_search_diverse_with_full_diversity_weight_avoids_all_three_near_duplicates():
    retriever = make_retriever()
    # lambda_param near 0 prioritises spreading picks apart over raw relevance, so among four
    # candidates (three near-duplicates, one distinct) it shouldn't fill every slot with
    # duplicates of the same caching chunk.
    hits = retriever.search_diverse(
        "caching cost computation", k=3, candidate_k=4, lambda_param=0.1
    )
    sources = [h.chunk.source for h in hits]
    assert "d.md" in sources


def test_search_diverse_with_lambda_one_matches_plain_search_order():
    retriever = make_retriever()
    plain = retriever.search("caching cost computation", k=3, mode="hybrid")
    diverse = retriever.search_diverse(
        "caching cost computation", k=3, candidate_k=4, lambda_param=1.0, mode="hybrid"
    )
    assert [h.chunk.id for h in diverse] == [h.chunk.id for h in plain][:3]


def test_search_diverse_respects_a_metadata_filter():
    chunks = [
        Chunk("a.md", 0, "caching reduces cost", metadata={"category": "infra"}),
        Chunk("b.md", 0, "caching reduces cost too", metadata={"category": "llm"}),
    ]
    retriever = Retriever(chunks, HashingEmbedder())
    hits = retriever.search_diverse(
        "caching cost", k=2, candidate_k=2, metadata_filter={"category": "infra"}
    )
    assert all(h.chunk.metadata["category"] == "infra" for h in hits)


def test_search_diverse_on_empty_candidates_returns_empty_list():
    chunks = [Chunk("a.md", 0, "completely unrelated content", metadata={"category": "x"})]
    retriever = Retriever(chunks, HashingEmbedder())
    hits = retriever.search_diverse("query", k=3, metadata_filter={"category": "nope"})
    assert hits == []
