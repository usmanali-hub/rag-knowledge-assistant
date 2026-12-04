from pathlib import Path

from rag_assistant.cli import make_embedder
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def make_retriever():
    chunks = load_corpus(ROOT / "data" / "corpus")
    return Retriever(chunks, make_embedder("lsa", chunks))


def test_search_rewritten_finds_rag_basics_when_asked_with_the_abbreviation():
    retriever = make_retriever()
    hits = retriever.search_rewritten("what is rag", k=3)
    assert any(h.chunk.source == "rag-basics.md" for h in hits)


def test_search_rewritten_returns_at_most_k_hits():
    retriever = make_retriever()
    assert len(retriever.search_rewritten("what is rag", k=2)) == 2


def test_search_rewritten_on_a_plain_query_behaves_like_a_normal_search():
    retriever = make_retriever()
    plain = retriever.search("why normalise vectors to unit length", k=3, mode="hybrid")
    rewritten = retriever.search_rewritten("why normalise vectors to unit length", k=3)
    assert [h.chunk.id for h in plain] == [h.chunk.id for h in rewritten]


def test_search_rewritten_on_a_decomposed_query_covers_both_halves():
    retriever = make_retriever()
    hits = retriever.search_rewritten("explain caching and rate limits", k=10)
    sources = {h.chunk.source for h in hits}
    assert "caching.md" in sources
    assert "rate-limits.md" in sources


def test_search_rewritten_respects_a_metadata_filter():
    retriever = make_retriever()
    hits = retriever.search_rewritten(
        "what is rag", k=5, metadata_filter={"category": "nonexistent-category"}
    )
    assert hits == []
