import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "reranking_demo",
    Path(__file__).resolve().parents[1] / "scripts" / "reranking_demo.py",
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_and_shows_both_orderings(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "First-stage (BM25) order" in out
    assert "After reranking" in out
    assert "order changed: True" in out


def test_the_demo_query_genuinely_changes_order_between_stages():
    # Guards the demo's own premise, the same way test_metadata_filter_demo guards its query.
    from rag_assistant.rerank import OverlapReranker, rerank
    from rag_assistant.retriever import Retriever, load_corpus

    chunks = load_corpus(demo.ROOT / "data" / "corpus")
    retriever = Retriever(chunks)
    first_stage = retriever.search("vector database for similarity search", k=5, mode="bm25")
    reranked = rerank("vector database for similarity search", first_stage, OverlapReranker())
    assert [h.chunk.id for h in first_stage] != [h.chunk.id for h in reranked]
