import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "mmr_diversity_demo",
    Path(__file__).resolve().parents[1] / "scripts" / "mmr_diversity_demo.py",
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_and_shows_both_selections(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "Plain top-4" in out
    assert "MMR-selected top-4" in out


def test_the_demo_query_genuinely_has_redundant_top_candidates():
    # Guards the demo's own premise: plain top-k for this query should include two chunks of the
    # same source document, which is exactly the redundancy MMR is meant to catch.
    from rag_assistant.retriever import Retriever, load_corpus

    chunks = load_corpus(demo.ROOT / "data" / "corpus")
    retriever = Retriever(chunks)
    plain = retriever.search("vector database for similarity search", k=4, mode="hybrid")
    sources = [h.chunk.source for h in plain]
    assert len(set(sources)) < len(sources)


def test_mmr_selection_increases_distinct_source_coverage_for_this_query():
    from rag_assistant.retriever import Retriever, load_corpus

    chunks = load_corpus(demo.ROOT / "data" / "corpus")
    retriever = Retriever(chunks)
    query = "vector database for similarity search"
    plain = retriever.search(query, k=4, mode="hybrid")
    diverse = retriever.search_diverse(query, k=4, mode="hybrid", candidate_k=8, lambda_param=0.3)
    plain_distinct = len({h.chunk.source for h in plain})
    diverse_distinct = len({h.chunk.source for h in diverse})
    assert diverse_distinct >= plain_distinct
