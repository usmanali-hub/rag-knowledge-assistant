import importlib.util
from pathlib import Path

# Imported by file path, not as a package: no scripts/__init__.py exists, and this repo's
# pytest config only puts "src" on pythonpath, not the repo root - `pytest -q` (what CI runs)
# relies on neither cwd nor the repo root being on sys.path, unlike `python -m pytest`, which adds
# cwd automatically. latency_benchmark.py's own test uses the same pattern for the same reason.
SPEC = importlib.util.spec_from_file_location(
    "chunking_strategy_comparison",
    Path(__file__).resolve().parents[1] / "scripts" / "chunking_strategy_comparison.py",
)
assert SPEC is not None and SPEC.loader is not None
chunking_strategy_comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(chunking_strategy_comparison)
format_table = chunking_strategy_comparison.format_table
run = chunking_strategy_comparison.run


def test_chunking_strategy_comparison_runs():
    rows = run(k=2)
    assert len(rows) >= 4
    strategies = {r["strategy"] for r in rows}
    assert any("Word window" in s for s in strategies)
    assert any("Paragraph" in s for s in strategies)
    assert any("Markdown" in s for s in strategies)

    for r in rows:
        assert r["chunks"] > 0
        assert r["avg_words"] > 0
        assert 0.0 <= r["recall@2"] <= 1.0
        assert 0.0 <= r["mrr"] <= 1.0

    table = format_table(rows)
    assert "| strategy | chunks |" in table
