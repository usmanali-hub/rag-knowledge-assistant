import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "pipeline_latency_profile", Path(__file__).resolve().parents[1] / "scripts" / "pipeline_latency_profile.py"
)
assert SPEC is not None and SPEC.loader is not None
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)


def test_percentiles_are_ordered_and_pick_the_median():
    p50, p95 = profile.percentiles([5.0, 1.0, 3.0, 2.0, 4.0])
    assert p50 == 3.0 and p95 == 5.0
    assert profile.percentiles([2.0]) == (2.0, 2.0)


def test_benchmark_reports_every_strategy_with_ordered_percentiles():
    results = profile.benchmark("hashing", repeats=1, k=3, candidate_k=10)
    assert set(results) == set(profile.STRATEGIES)
    assert all(p50 >= 0 and p95 >= p50 for p50, p95 in results.values())


def test_run_strategy_handles_every_strategy_without_raising():
    from rag_assistant.cli import ROOT, make_embedder
    from rag_assistant.retriever import Retriever, load_corpus

    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks, make_embedder("hashing", chunks))
    for strategy in profile.STRATEGIES:
        profile._run_strategy(retriever, strategy, "Why normalise vectors to unit length?", 3, 10)
