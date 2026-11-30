from pathlib import Path

from scripts.chunking_strategy_comparison import format_table, run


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
