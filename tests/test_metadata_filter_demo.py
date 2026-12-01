import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "metadata_filter_demo",
    Path(__file__).resolve().parents[1] / "scripts" / "metadata_filter_demo.py",
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)

from rag_assistant.retriever import Retriever, load_corpus


def test_the_query_genuinely_has_relevant_hits_in_both_categories():
    # Guards the demo's own premise: if the corpus ever changes such that this query stops
    # matching both categories, the demo would silently become a no-op worth noticing.
    chunks = load_corpus(demo.ROOT / "data" / "corpus")
    retriever = Retriever(chunks)
    hits = retriever.search("how does caching reduce cost", k=10, mode="bm25")
    categories = {hit.chunk.metadata.get("category") for hit in hits}
    assert "infra" in categories and "llm" in categories


def test_filtering_to_infra_returns_only_infra_chunks():
    chunks = load_corpus(demo.ROOT / "data" / "corpus")
    retriever = Retriever(chunks)
    hits = retriever.search(
        "how does caching reduce cost",
        k=5,
        mode="bm25",
        metadata_filter={"category": "infra"},
    )
    assert hits
    assert all(hit.chunk.metadata.get("category") == "infra" for hit in hits)


def test_run_executes_without_error(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "Unfiltered" in out
    assert "Filtered to category=infra" in out
    assert "Filtered to category=llm" in out
